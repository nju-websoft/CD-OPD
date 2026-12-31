"""One full-batch CD-OPD update."""
from collections import defaultdict
from dataclasses import asdict

import torch
import torch.distributed as dist

from .losses import relay_token_losses
from .meta import (gradient_dot, normalize_weights, relative_advantages, segment_alignments,
                   task_policy_loss, weighted_token_sum)


class MetaHandoffUpdater:
    def __init__(self, student, teacher, optimizer, config, distributed=False):
        self.student, self.teacher, self.optimizer = student, teacher, optimizer
        self.config, self.distributed = config, distributed
        self.parameters = tuple(p for p in student.model.parameters() if p.requires_grad)
        if not self.parameters:
            raise ValueError("No trainable student parameters")
        self.device = self.parameters[0].device
        self.teacher_versions = tuple(p._version for p in teacher.model.parameters())
        self._check_teacher()
        optimized = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if sorted(optimized) != sorted(map(id, self.parameters)):
            raise ValueError("Optimizer must contain every trainable student parameter exactly once")

    def _check_teacher(self):
        if any(p.grad is not None or p.requires_grad for p in self.teacher.model.parameters()):
            raise ValueError("Teacher must be frozen and gradient-free")
        if self.teacher_versions != tuple(p._version for p in self.teacher.model.parameters()):
            raise RuntimeError("Frozen teacher changed during training")

    def _sum(self, value):
        x = torch.as_tensor(value, device=self.device, dtype=torch.float64).detach().clone()
        if self.distributed:
            dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    def _groups(self, handoff, tasks):
        """Each task group is local to one rank. Both question sets are global."""
        groups = defaultdict(list)
        for trace in handoff:
            trace.validate()
        for trace, reward in tasks:
            trace.validate()
            if trace.handoffs or trace.summary_spans or any(s != "student" for s in trace.sources):
                raise ValueError("Task responses must be student-only")
            if reward not in (0, 1):
                raise ValueError("Task rewards must be binary")
            groups[trace.question_id].append((trace, reward))
        for group in groups.values():
            if (len(group) != self.config.meta.task_samples
                    or any(item.prompt_ids != group[0][0].prompt_ids for item, _ in group)):
                raise ValueError("Task group must have R samples of the same prompt")
        local = ([trace.question_id for trace in handoff], list(groups))
        batches = [local]
        if self.distributed:
            batches = [None] * dist.get_world_size()
            dist.all_gather_object(batches, local)
        main = [qid for batch, _ in batches for qid in batch]
        task = [qid for _, batch in batches for qid in batch]
        if len(main) != self.config.handoff_batch_size or len(task) != self.config.meta.task_batch_size:
            raise ValueError("Global trajectory or task batch size does not match configuration")
        if len(set(main + task)) != len(main) + len(task):
            raise ValueError("Repeated or overlapping questions in the two global batches")
        return groups

    def _task_gradients(self, groups):
        """Return the task gradient without writing to optimizer buffers."""
        meta = self.config.meta
        count = meta.task_batch_size * meta.task_samples
        result = [torch.zeros_like(p) for p in self.parameters]
        informative, reward_sum = 0, 0
        for group in groups.values():
            rewards = torch.tensor([[float(r) for _, r in group]], dtype=torch.float64)
            advantages = relative_advantages(rewards)[0].tolist()
            informative += int(any(advantages))
            reward_sum += float(rewards.sum())
            for (trace, _), advantage in zip(group, advantages, strict=True):
                if advantage == 0:
                    continue
                lp = self.student.log_probs(trace.prompt_ids, trace.response_ids, grad=True)
                loss = task_policy_loss(lp, advantage) / count
                gradients = torch.autograd.grad(loss, self.parameters)
                for target, gradient in zip(result, gradients, strict=True):
                    target.add_(gradient.detach())
                del lp, loss, gradients, gradient
        if self.distributed:
            for tensor in result:
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tuple(result), {
            "task_responses": count,
            "task_informative_questions": int(self._sum(informative)),
            "task_reward_mean": float(self._sum(reward_sum)) / count,
            "task_gradient_norm": float(gradient_dot(result, result).sqrt()),
        }

    def _score(self, handoff, task_gradients, task_norm):
        """Re-score every actual token, including copies of T after the summaries."""
        scored, scores, lengths = [], [], []
        for trace in handoff:
            spans = trace.summary_spans
            teacher = self.teacher.log_probs(trace.prompt_ids, trace.response_ids).detach().to(self.device)
            need_segments = bool(spans) and task_norm > 0
            lp = self.student.log_probs(trace.prompt_ids, trace.response_ids, grad=need_segments)
            # No step has occurred. The detached values at theta are exactly pi_{theta_bar}.
            old = lp.detach()
            scored.append((trace, old, teacher))
            lengths.extend(span.end - span.start for span in spans)
            if need_segments:
                losses = relay_token_losses(lp, old, teacher, self.config.clip_ratio)
                values = segment_alignments(losses, spans, self.parameters, task_gradients)
                scores.append(values)
                del losses
            elif spans:
                # Exact short circuit of <g_i, 0>.
                scores.append(torch.zeros(len(spans), device=self.device, dtype=torch.float64))
            del lp
        lengths = torch.tensor(lengths, device=self.device, dtype=torch.float64)
        alignments = torch.cat(scores) if scores else torch.empty_like(lengths)
        return scored, alignments, lengths

    def update(self, handoff, tasks):
        if not handoff or not tasks:
            raise ValueError("Each rank needs main trajectories and independent task groups")
        groups = self._groups(handoff, tasks)
        self._check_teacher()
        versions = tuple(p._version for p in self.parameters)
        self.optimizer.zero_grad(set_to_none=True)
        task_gradients, metrics = self._task_gradients(groups)
        scored, alignments, lengths = self._score(handoff, task_gradients, metrics["task_gradient_norm"])
        del task_gradients
        normalized = normalize_weights(alignments, lengths, self.distributed)
        if versions != tuple(p._version for p in self.parameters) or any(p.grad is not None for p in self.parameters):
            raise RuntimeError("Student changed or task/segment gradients leaked before the final pass")

        # Divide by the global number of response tokens exactly once.
        count = int(self._sum(sum(len(trace.response_ids) for trace in handoff)))
        cursor, local_loss, audits = 0, 0.0, []
        for trace, old, teacher in scored:
            end = cursor + len(trace.summary_spans)
            weights = normalized.weights[cursor:end]
            lp = self.student.log_probs(trace.prompt_ids, trace.response_ids, grad=True)
            losses = relay_token_losses(lp, old, teacher, self.config.clip_ratio)
            loss = weighted_token_sum(losses, trace.summary_spans, weights) / count
            local_loss += float(loss.detach())
            loss.backward()
            audits.append({"question_id": trace.question_id, "segments": [
                {**asdict(span), "alignment": float(a), "weight": float(w)}
                for span, a, w in zip(trace.summary_spans, alignments[cursor:end], weights, strict=True)
            ]})
            cursor = end
            del lp, losses, loss
        if self.distributed:
            for p in self.parameters:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._check_teacher()
        metrics.update({
            "opd_loss": float(self._sum(local_loss)),
            "gradient_norm_before_clip": float(norm),
            "response_tokens": count,
            "digest_tokens": int(normalized.summary_tokens),
            "digest_segments": int(self._sum(len(lengths))),
            "takeovers": int(self._sum(sum(len(t.handoffs) for t in handoff))),
            "positive_alignment_segments": int(self._sum((alignments > 0).sum())),
            "digest_weighted_token_sum": float(self._sum((lengths * normalized.weights).sum())),
            "all_scores_zero": normalized.fallback,
            "student_optimizer_steps": 1,
            "teacher_optimizer_steps": 0,
        })
        return metrics, audits
