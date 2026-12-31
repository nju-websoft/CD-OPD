"""Student weight transfer, training records and model export for evaluation."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".incomplete")
    with temporary.open("w") as handle:
        handle.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def model_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        view = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        digest.update(memoryview(view).cast("B"))
    return digest.hexdigest()


def export_student(output, student, tokenizer, step, data_fingerprint, rank, world):
    """Publish a complete Hugging Face model and tokenizer for this evaluation step."""
    target = Path(output) / "checkpoints" / f"step_{step}"
    if world > 1:
        replicas = [None] * world
        dist.all_gather_object(replicas, (model_fingerprint(student), step, data_fingerprint))
        if len(set(replicas)) != 1:
            raise RuntimeError("Student weights, steps or data differ across replicas")
    if rank == 0:
        if target.exists():
            raise FileExistsError(f"Student export already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=f".step_{step}-") as staging:
            pending = Path(staging) / target.name
            student.save_pretrained(pending / "student", safe_serialization=True)
            tokenizer.save_pretrained(pending / "student")
            pending.rename(target)
    if world > 1:
        dist.barrier()
    return target / "student"
