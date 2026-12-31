"""Train CD-OPD with one student and one frozen teacher device per process."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist

from opd.reward.math_reward import compute_score

from .backend import HFBackend
from .config import ExecutionConfig, TrainConfig
from .data import OnlineTrainingStream, load_questions
from .digest import ContextualDigestBuilder, decode
from .rollout import RelayRollout
from .snapshot import atomic_json, export_student, file_sha256
from .update import MetaHandoffUpdater
from .vllm_client import VLLMClient


def emit(event, **values):
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def sync_student(client, student, directory):
    """Refresh the sole sampler used by both kinds of trajectories at theta_bar."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "student_transfer.pt"
    # named_parameters sends the shared embedding/output matrix only once.
    weights = {name: p.detach().to(device="cpu", dtype=torch.bfloat16)
               for name, p in student.named_parameters()}
    try:
        torch.save(weights, path)
        sha = file_sha256(path)
        result = client.call("load_weights", path=str(path), sha256=sha)
        if (len(result) != 1 or result[0]["file_sha256"] != sha
                or result[0]["verified_input_tensors"] != len(weights)):
            raise RuntimeError("Incomplete snapshot verification on the student sampler")
    finally:
        path.unlink(missing_ok=True)


def collect_batch(rollout, questions, task_questions, config, execution, rng, rank, world):
    """Shard whole questions, preserving the R responses together on a replica."""
    local = questions[rank::world]
    task_local = task_questions[rank::world]
    trajectories = []
    size = execution.micro_batch_size
    for start in range(0, len(local), size):
        trajectories.extend(rollout.generate(local[start:start + size], rng))
    samples = config.meta.task_samples
    independent = rollout.independent(task_local, samples, rng)
    expanded = [q for q in task_local for _ in range(samples)]
    tasks = []
    for q, trace in zip(expanded, independent, strict=True):
        if trace.question_id != q.id or trace.prompt_ids != q.prompt_ids:
            raise RuntimeError("Misaligned prompt and reference in task feedback")
        text = decode(rollout.tokenizer, trace.response_ids, private=True)
        tasks.append((trace, compute_score(text, q.ground_truth)))
    return trajectories, tasks


def _models(config, rank):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.student_model, local_files_only=True)
    private_tokenizer = AutoTokenizer.from_pretrained(config.teacher_model, local_files_only=True)
    if tokenizer.get_vocab() != private_tokenizer.get_vocab():
        raise ValueError("Teacher and student must have identical token-to-ID mappings")
    student = AutoModelForCausalLM.from_pretrained(
        config.student_model, local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="sdpa",
    ).to(torch.device("cuda", config.student_devices[rank])).eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        config.teacher_model, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(torch.device("cuda", config.teacher_devices[rank])).eval().requires_grad_(False)
    if student.config.vocab_size != teacher.config.vocab_size:
        raise ValueError("Student and teacher output vocabulary sizes differ")
    if student.config.max_position_embeddings < config.relay.max_prompt_tokens + config.relay.max_response_tokens:
        raise ValueError("Student context cannot accommodate the public training sequence")
    if teacher.config.max_position_embeddings < config.handoff.graph_max_model_len:
        raise ValueError("Teacher context cannot accommodate private graph construction")

    def eos_ids(model, tok):
        ids = model.generation_config.eos_token_id
        return set(ids if isinstance(ids, (tuple, list)) else [ids]) | {tok.eos_token_id}

    eos = eos_ids(student, tokenizer)
    if None in eos or eos != eos_ids(teacher, private_tokenizer):
        raise ValueError("Teacher and student must share end-of-sequence markers")
    student_backend = HFBackend(student, score_chunk_tokens=config.score_chunk_tokens,
                                forward_parameter_dtype=torch.bfloat16,
                                gradient_checkpointing=config.gradient_checkpointing)
    teacher_backend = HFBackend(teacher, score_chunk_tokens=config.score_chunk_tokens)
    return tokenizer, private_tokenizer, eos, student_backend, teacher_backend


def _engines(stack, config, execution, runtime, eos, rank):
    common = dict(runtime=runtime, eos=eos, seed=config.seed + rank,
                  enforce_eager=execution.enforce_eager)
    student = VLLMClient(
        config.student_model, config.student_model, config.student_devices[rank],
        max_model_len=config.relay.max_prompt_tokens + config.relay.max_response_tokens,
        max_num_seqs=max(execution.micro_batch_size, config.meta.task_batch_size * config.meta.task_samples),
        memory_fraction=execution.student_memory_fraction, **common,
    )
    stack.callback(student.close)
    teacher = VLLMClient(
        config.teacher_model, config.teacher_model, config.teacher_devices[rank],
        max_model_len=config.handoff.graph_max_model_len,
        max_num_seqs=max(execution.private_batch_size, execution.micro_batch_size),
        memory_fraction=execution.teacher_memory_fraction, **common,
    )
    stack.callback(teacher.close)
    return student, teacher


def _write_step(output, step, rank, metrics, trajectories, tasks, weights):
    # Save source coordinates and selected IDs separately from the model checkpoints.
    audit = {
        "step": step, "snapshot_step": step - 1,
        "trajectories": [{"question_id": t.question_id, "response_ids": t.response_ids,
                          "handoffs": t.handoffs, "segments": a["segments"]}
                         for t, a in zip(trajectories, weights, strict=True)],
        "task_rewards": [{"question_id": t.question_id, "tokens": len(t.response_ids), "reward": r}
                         for t, r in tasks],
    }
    atomic_json(output / "audit" / f"step_{step}" / f"rank_{rank}.json", audit)
    if rank == 0:
        atomic_json(output / "metrics" / f"step_{step}.json", metrics)
        emit("update_complete", **metrics)


def _train(config, execution, rank, world):
    output = Path(config.output_dir).resolve()
    if rank == 0:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("A new run needs an unused output directory")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "run.json", {"method": "CD-OPD", "config": config.to_dict(),
                                         "execution": asdict(execution), "world_size": world})
    if world > 1:
        dist.barrier()
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed + rank)
    tokenizer, private_tokenizer, eos, student, teacher = _models(config, rank)
    questions, skipped = load_questions(config.train_data, tokenizer, config.relay.max_prompt_tokens)
    stream = OnlineTrainingStream(questions, config.handoff_batch_size, config.meta.task_batch_size,
                                  config.seed, config.epochs)
    optimizer = torch.optim.AdamW(student.model.parameters(), lr=config.lr,
                                  betas=config.adam_betas, weight_decay=config.weight_decay)
    updater = MetaHandoffUpdater(student, teacher, optimizer, config, distributed=world > 1)
    last = min(len(stream), config.max_steps or len(stream))
    if rank == 0:
        emit("training_data", problems=len(questions), filtered=skipped, total_steps=last,
             conflicting_labels=stream.conflicting_questions)
    runtime = output / "runtime" / f"rank_{rank}"
    devices = (student.device, teacher.device)

    def release_cache():
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

    release_cache()
    with ExitStack() as stack:
        sampler, teacher_sampler = _engines(stack, config, execution, runtime, eos, rank)
        builder = ContextualDigestBuilder(teacher_sampler, private_tokenizer, config.handoff)
        rollout = RelayRollout(sampler, teacher_sampler, teacher, tokenizer, builder,
                               config.relay, execution, eos)
        asleep = False
        while stream.step < last:
            main, task_questions = next(stream)
            step, started = stream.step, time.monotonic()
            if asleep:
                release_cache()
                sampler.call("wake")
                teacher_sampler.call("wake")
            versions = tuple(p._version for p in student.model.parameters())
            sync_student(sampler, student.model, runtime)
            emit("rollout", step=step, rank=rank, main_questions=len(main[rank::world]),
                 task_questions=len(task_questions[rank::world]))
            trajectories, tasks = collect_batch(rollout, main, task_questions, config, execution,
                                                rng, rank, world)
            sampler.call("sleep")
            teacher_sampler.call("sleep")
            asleep = True
            if versions != tuple(p._version for p in student.model.parameters()):
                raise RuntimeError("Student changed during trajectory construction")
            metrics, weights = updater.update(trajectories, tasks)
            metrics.update(step=step, elapsed_seconds=time.monotonic() - started)
            _write_step(output, step, rank, metrics, trajectories, tasks, weights)
            if step % config.save_every == 0 or step == last:
                path = export_student(output, student.model, tokenizer, step, stream.fingerprint, rank, world)
                if rank == 0:
                    emit("student_exported", step=step, path=str(path))


def run(config, execution):
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    config.validate(world)
    execution.validate()
    if torch.cuda.device_count() <= max(config.student_devices + config.teacher_devices):
        raise RuntimeError("Expose the configured student and teacher GPUs via CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", config.student_devices[rank])
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=3))
    try:
        _train(config, execution, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execution-config", type=Path)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    config = TrainConfig.load(args.config)
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    execution = (ExecutionConfig(**json.loads(args.execution_config.read_text()))
                 if args.execution_config else ExecutionConfig())
    if args.check_config:
        config.validate()
        execution.validate()
        print(json.dumps({"config": config.to_dict(), "execution": asdict(execution)}, indent=2))
        return
    run(config, execution)


if __name__ == "__main__":
    main()
