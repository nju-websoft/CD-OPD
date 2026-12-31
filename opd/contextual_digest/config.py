"""Training settings and validation for CD-OPD."""
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path


@dataclass
class RelayConfig:
    trigger_topk: int = 5
    max_takeovers: int = 2
    paragraphs_per_takeover: int = 3
    max_takeover_tokens: int = 256
    max_prompt_tokens: int = 2048
    max_response_tokens: int = 16384
    temperature: float = 1.0
    top_p: float = 1.0


@dataclass
class HandoffConfig:
    graph_max_new_tokens: int = 2048
    max_summary_tokens: int = 1024  # Complete Digest, including the copied guidance.
    max_nodes: int = 32
    graph_max_model_len: int = 34817


@dataclass
class MetaConfig:
    task_batch_size: int = 8
    task_samples: int = 2


@dataclass
class ExecutionConfig:
    micro_batch_size: int = 32
    proposal_tokens: int = 1024
    private_batch_size: int = 16
    student_memory_fraction: float = 0.40
    teacher_memory_fraction: float = 0.55
    enforce_eager: bool = False

    def validate(self):
        for n in (self.micro_batch_size, self.proposal_tokens, self.private_batch_size):
            if type(n) is not int or n < 1:
                raise ValueError("Generation batch and block sizes must be positive integers")
        for fraction in (self.student_memory_fraction, self.teacher_memory_fraction):
            if not 0 < fraction < 1:
                raise ValueError("Each generation engine needs a memory fraction in (0, 1)")
        if not isinstance(self.enforce_eager, bool):
            raise ValueError("enforce_eager must be a boolean")


@dataclass
class TrainConfig:
    student_model: str = "models/Qwen3-0.6B"
    teacher_model: str = "models/Qwen3-4B-Instruct-2507"
    train_data: str = "data/train.parquet"
    output_dir: str = "runs/cd_opd_0.6b"
    student_devices: list[int] = field(default_factory=lambda: [0, 1])
    teacher_devices: list[int] = field(default_factory=lambda: [2, 3])
    handoff_batch_size: int = 128
    seed: int = 42
    epochs: int = 1
    max_steps: int | None = None
    save_every: int = 5
    lr: float = 1e-6
    weight_decay: float = 0.01
    adam_betas: tuple[float, float] = (0.9, 0.999)
    clip_ratio: float = 0.2
    max_grad_norm: float = 1.0
    score_chunk_tokens: int = 128
    gradient_checkpointing: bool = True
    relay: RelayConfig = field(default_factory=RelayConfig)
    handoff: HandoffConfig = field(default_factory=HandoffConfig)
    meta: MetaConfig = field(default_factory=MetaConfig)

    def validate(self, world_size=None):
        world = len(self.student_devices) if world_size is None else world_size
        if world < 1 or len(self.student_devices) != world or len(self.teacher_devices) != world:
            raise ValueError("Provide one student and one frozen teacher per training process")
        devices = self.student_devices + self.teacher_devices
        if len(set(devices)) != 2 * world or any(type(d) is not int or d < 0 for d in devices):
            raise ValueError("Student and teacher device indices must be nonnegative and distinct")
        relay, handoff, meta = self.relay, self.handoff, self.meta
        sizes = (relay.trigger_topk, relay.max_takeovers, relay.paragraphs_per_takeover,
                 relay.max_takeover_tokens, relay.max_prompt_tokens, relay.max_response_tokens,
                 handoff.graph_max_new_tokens, handoff.max_summary_tokens, handoff.max_nodes,
                 handoff.graph_max_model_len, self.handoff_batch_size, meta.task_batch_size,
                 meta.task_samples, self.score_chunk_tokens, self.epochs, self.save_every)
        if any(type(x) is not int or x <= 0 for x in sizes):
            raise ValueError("Token, batch, graph and training limits must be positive integers")
        if self.max_steps is not None and (type(self.max_steps) is not int or self.max_steps < 1):
            raise ValueError("max_steps must be a positive integer or null")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid training seed")
        if meta.task_samples < 2:
            raise ValueError("Leave-one-out task feedback needs at least two samples per question")
        if min(self.handoff_batch_size, meta.task_batch_size) < world:
            raise ValueError("Every replica must receive at least one question of each kind")
        if not relay.max_takeover_tokens <= handoff.max_summary_tokens <= relay.max_response_tokens:
            raise ValueError("Guidance must fit inside a Digest and the Digest inside a response")
        if handoff.graph_max_model_len < relay.max_prompt_tokens + relay.max_response_tokens:
            raise ValueError("Teacher context is too short for public generation")
        if relay.top_p != 1.0 or relay.temperature != 1.0:
            raise ValueError("This recipe uses the unfiltered distributions at temperature 1")
        if not isinstance(self.gradient_checkpointing, bool):
            raise ValueError("gradient_checkpointing must be a boolean")
        if not all(math.isfinite(x) for x in (self.lr, self.weight_decay, self.max_grad_norm)):
            raise ValueError("Non-finite optimizer setting")
        if self.lr <= 0 or self.weight_decay < 0 or self.max_grad_norm <= 0 or not 0 < self.clip_ratio < 1:
            raise ValueError("Invalid optimizer or clipping setting")
        if len(self.adam_betas) != 2 or any(not 0 <= b < 1 for b in self.adam_betas):
            raise ValueError("Invalid AdamW betas")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text())
        for name in ("student_model", "teacher_model", "train_data", "output_dir"):
            if name in values:
                values[name] = os.path.expanduser(os.path.expandvars(values[name]))
                if not values[name] or "$" in values[name]:
                    raise ValueError(f"Missing path or unresolved environment variable in {name}")
        for key, config in (("relay", RelayConfig), ("handoff", HandoffConfig), ("meta", MetaConfig)):
            values[key] = config(**values.get(key, {}))
        if "adam_betas" in values:
            values["adam_betas"] = tuple(values["adam_betas"])
        return cls(**values)
