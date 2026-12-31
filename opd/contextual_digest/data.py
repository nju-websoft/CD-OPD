"""Training data only. Both global batches come from the same English split."""
from dataclasses import dataclass
import hashlib
import json
import random
import re

import torch

from .prompts import prompt_ids, reasoning_messages


@dataclass
class TrainingQuestion:
    id: str
    text: str
    prompt_ids: list[int]
    ground_truth: str


def load_questions(path, tokenizer, max_prompt_tokens):
    import pyarrow.parquet as pq

    questions, skipped = [], 0
    for row in pq.read_table(path, columns=["prompt", "reward_model"]).to_pylist():
        messages = row["prompt"]
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError("Expected a system message and a single user problem")
        problem = messages[1]["content"].strip()
        answer = str(row["reward_model"]["ground_truth"]).strip()
        if not problem or not re.fullmatch(r"[+-]?\d+", answer):
            raise ValueError("Expected an English DAPO problem and an integer answer")
        # Rebuild the reasoning prompt from the problem. Answers are used only for task rewards.
        ids = prompt_ids(tokenizer, reasoning_messages(problem))
        if len(ids) > max_prompt_tokens:
            skipped += 1
            continue
        identity = hashlib.sha256(problem.encode()).hexdigest()
        questions.append(TrainingQuestion(identity, problem, ids, str(int(answer))))
    if not questions:
        raise ValueError("No eligible training questions")
    return questions, skipped


def _epoch_order(questions, size, generator):
    """Shuffle rows once. Swap repeated problem texts out of the same global batch."""
    order = torch.randperm(len(questions), generator=generator).tolist()
    end = len(order) // size * size
    for start in range(0, end, size):
        seen = set()
        for pos in range(start, start + size):
            qid = questions[order[pos]].id
            if qid in seen:
                # Prefer a later row. A swap with an earlier batch must also keep it distinct.
                candidate = next((j for j in range(start + size, len(order))
                                  if questions[order[j]].id not in seen), None)
                if candidate is None:
                    for j in range(0, start, size):
                        if qid in {questions[k].id for k in order[j:j + size]}:
                            continue
                        candidate = next((i for i in range(j, j + size)
                                          if questions[order[i]].id not in seen), None)
                        if candidate is not None:
                            break
                if candidate is None:
                    raise ValueError("Cannot form distinct full batches from the repeated prompts")
                order[pos], order[candidate] = order[candidate], order[pos]
            seen.add(questions[order[pos]].id)
    return order[:end]


class OnlineTrainingStream:
    """Every rank reconstructs the same global order before sharding by question."""

    def __init__(self, questions, handoff_batch_size, task_batch_size, seed=42, epochs=1):
        self.questions = questions
        self.handoff_batch_size, self.task_batch_size = handoff_batch_size, task_batch_size
        if min(handoff_batch_size, task_batch_size, epochs) < 1:
            raise ValueError("Both batches and the epoch budget must be positive")
        self.fingerprint = hashlib.sha256(json.dumps([
            (q.id, q.text, q.prompt_ids, q.ground_truth) for q in questions
        ], ensure_ascii=False).encode()).hexdigest()
        unique, ambiguous = {}, set()
        for q in questions:
            if q.id in unique and q.ground_truth != unique[q.id].ground_truth:
                ambiguous.add(q.id)
            unique[q.id] = q
        # Retain all main rows. Conflicting labels cannot define a binary task reward.
        self.conflicting_questions = len(ambiguous)
        self.task_pool = [q for q in unique.values() if q.id not in ambiguous]
        if len(unique) < handoff_batch_size + task_batch_size:
            raise ValueError("Need enough distinct problems for disjoint global batches")
        self.step = 0
        self.seed = seed
        generator = torch.Generator().manual_seed(seed)
        self.order = [i for _ in range(epochs)
                      for i in _epoch_order(questions, handoff_batch_size, generator)]

    def __len__(self):
        return len(self.order) // self.handoff_batch_size

    def __iter__(self):
        return self

    def __next__(self):
        if self.step >= len(self):
            raise StopIteration
        start = self.step * self.handoff_batch_size
        handoff = [self.questions[i] for i in self.order[start:start + self.handoff_batch_size]]
        excluded = {q.id for q in handoff}
        eligible = [q for q in self.task_pool if q.id not in excluded]
        if len(eligible) < self.task_batch_size:
            raise ValueError("Insufficient unambiguous, disjoint task questions")
        rng = random.Random(f"cd-opd:{self.seed}:{self.step}")
        tasks = rng.sample(eligible, self.task_batch_size)
        self.step += 1
        return handoff, tasks
