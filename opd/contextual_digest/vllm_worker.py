"""One isolated, single-GPU generation engine for the student or the frozen teacher."""
import argparse
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import threading
import time
import traceback


def generate(llm, requests, eos):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    params = []
    for req in requests:
        schema = req.get("schema")
        params.append(SamplingParams(
            max_tokens=req["max_tokens"], temperature=req["temperature"], top_p=1.0, top_k=-1,
            stop_token_ids=eos, seed=req.get("seed"), logprobs=req.get("logprobs"),
            structured_outputs=StructuredOutputsParams(json=schema) if schema is not None else None,
        ))
    results = llm.generate([{"prompt_token_ids": r["prompt_ids"]} for r in requests],
                           params, use_tqdm=False)
    outputs = []
    for request, result in zip(requests, results, strict=True):
        out = result.outputs[0]
        row = {"token_ids": list(out.token_ids)}
        k = request.get("logprobs")
        if k:
            # vLLM also reports the sampled action when it is outside the top K.
            row["topk"] = [[token for token, item in step.items()
                            if item.rank is not None and 1 <= item.rank <= k]
                           for step in out.logprobs]
        outputs.append(row)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    parent = os.getppid()

    def monitor():
        while True:
            time.sleep(2)
            if os.getppid() != parent:
                os._exit(1)

    threading.Thread(target=monitor, daemon=True).start()
    connection = Client(args.socket, family="AF_UNIX", authkey=bytes.fromhex(os.environ.pop("CD_OPD_AUTH")))
    try:
        from vllm import LLM

        cfg = json.loads(args.config.read_text())
        llm = LLM(
            model=cfg["model"], tokenizer=cfg["tokenizer"], dtype="bfloat16", seed=cfg["seed"],
            max_model_len=cfg["max_model_len"], max_num_seqs=cfg["max_num_seqs"],
            gpu_memory_utilization=cfg["memory_fraction"], max_num_batched_tokens=8192,
            enable_prefix_caching=True, enable_sleep_mode=True,
            enforce_eager=cfg["enforce_eager"], distributed_executor_backend="uni",
            generation_config="vllm", disable_log_stats=True,
            structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True},
            worker_extension_cls="opd.contextual_digest.vllm_weights.WeightReloadExtension",
        )
        connection.send({"ok": True})
        while True:
            message = connection.recv()
            command = message["command"]
            if command == "close":
                connection.send({"ok": True})
                break
            if command == "generate":
                result = generate(llm, message["requests"], cfg["eos"])
            elif command == "sleep":
                llm.sleep(level=1)
                result = None
            elif command == "wake":
                llm.wake_up()
                result = None
            elif command == "load_weights":
                result = llm.collective_rpc("load_handoff_weights", args=(message["path"], message["sha256"]))
                if not llm.reset_prefix_cache():
                    raise RuntimeError("Student KV cache reset failed after a weight update")
            else:
                raise ValueError(f"Unknown inference command {command!r}")
            connection.send({"ok": True, "result": result})
    except BaseException:
        error = traceback.format_exc()
        print(error, flush=True)
        try:
            connection.send({"ok": False, "error": error})
        except (BrokenPipeError, EOFError, ConnectionResetError):
            pass
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    main()
