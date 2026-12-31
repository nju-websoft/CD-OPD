"""Exact causal scoring on the completed response, with bounded vocabulary memory."""
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint


class HFBackend:
    def __init__(self, model, *, score_chunk_tokens=128, forward_parameter_dtype=None,
                 gradient_checkpointing=False):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.score_chunk_tokens = score_chunk_tokens
        self.forward_parameter_dtype = forward_parameter_dtype
        self.gradient_checkpointing = gradient_checkpointing
        if getattr(model.config, "final_logit_softcapping", None):
            raise ValueError("Expected a Qwen3 linear language-model head")
        if gradient_checkpointing and (model.config.model_type != "qwen3"
                                       or model.base_model.has_sliding_layers):
            raise ValueError("Layer checkpointing requires the full-attention Qwen3 decoder")
        if score_chunk_tokens < 1:
            raise ValueError("Invalid vocabulary projection chunk size")

    def _forward_parameters(self):
        # Tied embedding/head parameters must share one differentiable BF16 view.
        # Rebuild after each update. AdamW, gradients and reductions stay in FP32.
        if self.forward_parameter_dtype is None:
            return None
        return {id(p): p.to(dtype=self.forward_parameter_dtype) for p in self.model.parameters()}

    @staticmethod
    def _forward(module, parameters, *args, **kwargs):
        if parameters is None:
            return module(*args, **kwargs)
        views = {name: parameters[id(p)] for name, p in module.named_parameters()}
        return torch.func.functional_call(module, views, args, kwargs, tie_weights=True)

    def _checkpointed_decoder(self, ids, parameters):
        # Re-enter each layer's functional_call during recomputation. Checkpointing
        # inside a temporary whole-model parameter swap would restore FP32 too early.
        from transformers.masking_utils import create_causal_mask

        decoder = self.model.base_model
        hidden = self._forward(decoder.embed_tokens, parameters, ids)
        cache_position = torch.arange(ids.shape[1], device=ids.device)
        positions = cache_position.unsqueeze(0)
        mask = create_causal_mask(config=decoder.config, input_embeds=hidden, attention_mask=None,
                                  cache_position=cache_position, past_key_values=None, position_ids=positions)
        rotary = decoder.rotary_emb(hidden, positions)
        for layer in decoder.layers:
            run = partial(self._forward, layer, parameters, attention_mask=mask,
                          position_embeddings=rotary, position_ids=positions,
                          cache_position=cache_position, use_cache=False)
            hidden = checkpoint(run, hidden, use_reentrant=False, preserve_rng_state=False)
        return self._forward(decoder.norm, parameters, hidden)

    def _states(self, prompt_ids, response_ids, parameters):
        if not prompt_ids or not response_ids:
            raise ValueError("Causal scoring requires a prompt and a response")
        # Hidden state at |x|-1 predicts z_1. The last response token is only a target.
        ids = torch.tensor([prompt_ids + response_ids[:-1]], device=self.device)
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            hidden = self._checkpointed_decoder(ids, parameters)
        else:
            hidden = self._forward(self.model.base_model, parameters, input_ids=ids,
                                   use_cache=False, return_dict=True).last_hidden_state
        return hidden[0, len(prompt_ids) - 1:]

    @torch.no_grad()
    def argmax_tokens(self, prompt_ids, proposal):
        """Teacher argmax at all causal prefixes of a proposed student block."""
        parameters = self._forward_parameters()
        hidden = self._states(prompt_ids, proposal, parameters)
        head = self.model.get_output_embeddings()
        predictions = [self._forward(head, parameters, h).argmax(-1)
                       for h in hidden.split(self.score_chunk_tokens)]
        return torch.cat(predictions).tolist()

    def log_probs(self, prompt_ids, response_ids, *, grad=False):
        with torch.set_grad_enabled(grad):
            parameters = self._forward_parameters()
            hidden = self._states(prompt_ids, response_ids, parameters)
            targets = torch.tensor(response_ids, device=self.device)
            head = self.model.get_output_embeddings()

            def project(states, tokens):
                logits = self._forward(head, parameters, states).float()
                return logits.log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1)

            values = []
            for start in range(0, len(response_ids), self.score_chunk_tokens):
                h = hidden[start:start + self.score_chunk_tokens]
                t = targets[start:start + self.score_chunk_tokens]
                if grad:
                    values.append(checkpoint(project, h, t, use_reentrant=False, preserve_rng_state=False))
                else:
                    values.append(project(h, t))
            return torch.cat(values)
