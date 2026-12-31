"""Batched reflection-triggered generation on an immutable student snapshot."""
from dataclasses import dataclass, field, replace
import logging
import re

from .digest import decode
from .graph import GraphError, SummarySpan


REFLECTION_WORDS = ("Wait", "But", "Hmm", "Actually", "Hold", "However", "Yet",
                    "Oh", "Alternatively", "No", "Ah", "Oops", "Well")
BLANK_LINE = re.compile(r"(?:\r?\n[ \t]*){2,}")


def reflection_ids(tokenizer):
    ids = set()
    for word in REFLECTION_WORDS:
        for form in (word, word.lower(), word.upper()):
            for space in ("", " "):
                tokens = tokenizer.encode(space + form, add_special_tokens=False)
                if len(tokens) == 1:
                    ids.add(tokens[0])
    if not ids:
        raise ValueError("Tokenizer has no single-token reflection markers")
    return frozenset(ids)


def relay_trigger(teacher_argmax, student_topk, markers):
    """Require a teacher argmax marker and no marker in the student top-k."""
    return teacher_argmax in markers and markers.isdisjoint(student_topk)


def guidance_tokens(ids, tokenizer, eos, paragraphs, limit):
    """Keep the first L complete paragraphs, counting delimiters across token boundaries."""
    if not ids or limit < 1 or paragraphs < 1:
        raise ValueError("Guidance and both limits must be nonempty")
    end = next((i + 1 for i, token in enumerate(ids[:limit]) if token in eos), min(len(ids), limit))
    ids = ids[:end]

    def complete(n):
        text = decode(tokenizer, ids[:n])
        pieces = BLANK_LINE.split(text)
        return sum(bool(piece.strip()) for piece in pieces[:-1]) >= paragraphs

    if not complete(end):
        return ids
    # Never split or re-encode the token that finishes the final paragraph.
    lo, hi = 1, end
    while lo < hi:
        mid = (lo + hi) // 2
        if complete(mid):
            hi = mid
        else:
            lo = mid + 1
    return ids[:lo]


@dataclass
class Trajectory:
    question_id: str
    prompt_ids: list[int]
    response_ids: list[int] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    summary_spans: list[SummarySpan] = field(default_factory=list)
    handoffs: list[dict] = field(default_factory=list)
    stop_reason: str = ""

    @property
    def prefix(self):
        return self.prompt_ids + self.response_ids

    def append_student(self, ids):
        self.response_ids.extend(ids)
        self.sources.extend(["student"] * len(ids))

    def append_digest(self, digest, event):
        # T was generated privately. The public prefix still ends at z_{<t}.
        if event["digest_start"] != len(self.response_ids):
            raise ValueError("Digest must start at the pre-takeover position")
        number = len(self.handoffs) + 1
        self.handoffs.append(dict(event, takeover=number))
        self.response_ids.extend(digest.token_ids)
        for span in digest.spans:
            self.summary_spans.append(replace(span, node_id=f"h{number}:{span.node_id}"))
            self.sources.extend(["teacher" if span.is_guidance else "summary"] * (span.end - span.start))

    def validate(self):
        n = len(self.response_ids)
        if not self.question_id or not self.prompt_ids or not n or len(self.sources) != n:
            raise ValueError("Invalid prompt or response/source length")
        if self.stop_reason not in ("eos", "response_limit", "max_takeovers"):
            raise ValueError("Incomplete trajectory")
        if self.stop_reason == "max_takeovers" and (
            not self.handoffs or self.handoffs[-1]["digest_end"] != n
        ):
            raise ValueError("The final takeover must end the trajectory")
        expected = ["student"] * n
        cursor = last_end = 0
        for number, event in enumerate(self.handoffs, 1):
            start, end = event["digest_start"], event["digest_end"]
            if event["takeover"] != number or not last_end <= start < end <= n:
                raise ValueError("Invalid takeover ordering or bounds")
            first = start
            for key in [*event["context_nodes"], "teacher_guidance"]:
                if cursor >= len(self.summary_spans):
                    raise ValueError("Missing Digest segment")
                span = self.summary_spans[cursor]
                cursor += 1
                final = span.end == end
                if (span.node_id != f"h{number}:{key}" or span.start != first
                        or not first < span.end <= end or span.is_guidance != final):
                    raise ValueError("Invalid Digest order, coordinates or provenance")
                expected[first:span.end] = ["teacher" if final else "summary"] * (span.end - first)
                first = span.end
            tail = self.summary_spans[cursor - 1]
            if (not tail.is_guidance or first != end or event["guidance_start"] != tail.start
                    or event["guidance_end"] != end
                    or self.response_ids[tail.start:end] != event["guidance_token_ids"]):
                raise ValueError("The last Digest segment must be the original guidance")
            last_end = end
        if cursor != len(self.summary_spans) or self.sources != expected:
            raise ValueError("Every non-student token must belong to exactly one Digest segment")


def _checked_ids(output, limit, eos):
    ids = list(output["token_ids"])
    if not 0 < len(ids) <= limit or any(token in eos for token in ids[:-1]):
        raise RuntimeError("Invalid generation length or premature EOS")
    if len(ids) < limit and ids[-1] not in eos:
        raise RuntimeError("Generation ended without EOS or reaching its limit")
    return ids


class RelayRollout:
    """Student blocks are proposals. Commit only the tokens before the first trigger."""

    def __init__(self, student, teacher, verifier, tokenizer, builder, config, execution, eos):
        self.student, self.teacher, self.verifier = student, teacher, verifier
        self.tokenizer, self.builder = tokenizer, builder
        self.cfg, self.execution = config, execution
        self.markers = reflection_ids(tokenizer)
        self.eos = frozenset(eos)
        if not self.eos:
            raise ValueError("Missing EOS token IDs")

    def _finish(self, trace):
        if trace.response_ids and trace.response_ids[-1] in self.eos:
            trace.stop_reason = "eos"
        elif len(trace.handoffs) >= self.cfg.max_takeovers:
            # The final Digest is part of the loss. No student tokens follow it.
            trace.stop_reason = "max_takeovers"
        elif len(trace.response_ids) == self.cfg.max_response_tokens:
            trace.stop_reason = "response_limit"

    def _proposal(self, trace, rng):
        remaining = self.cfg.max_response_tokens - len(trace.response_ids)
        return dict(prompt_ids=trace.prefix, temperature=self.cfg.temperature, seed=rng.getrandbits(63),
                    max_tokens=min(remaining, self.execution.proposal_tokens),
                    logprobs=self.cfg.trigger_topk)

    def _verify(self, trace, request, output):
        ids = _checked_ids(output, request["max_tokens"], self.eos)
        # Teacher-forced causal evaluation includes the very first student action.
        # Positions after a trigger are discarded, including their hypothetical prefixes.
        targets = self.verifier.argmax_tokens(request["prompt_ids"], ids)
        if len(targets) != len(ids) or len(output["topk"]) != len(ids):
            raise RuntimeError("Missing teacher or student decisions for part of the block")
        for pos, (target, topk) in enumerate(zip(targets, output["topk"], strict=True)):
            if len(set(topk)) != self.cfg.trigger_topk:
                raise RuntimeError("Student top-K is incomplete")
            if relay_trigger(target, topk, self.markers):
                trace.append_student(ids[:pos])
                return target
        trace.append_student(ids)
        self._finish(trace)
        return None

    def _guidance(self, pending, traces, rng):
        # Start with a_T exactly. Only the remaining tokens are sampled.
        result, calls, indices = {}, [], []
        for i, first in pending.items():
            trace = traces[i]
            limit = min(self.cfg.max_takeover_tokens, self.cfg.max_response_tokens - len(trace.response_ids))
            result[i] = [first]
            if limit > 1 and first not in self.eos:
                calls.append(dict(prompt_ids=trace.prefix + [first], temperature=self.cfg.temperature,
                                  max_tokens=limit - 1, seed=rng.getrandbits(63)))
                indices.append(i)
        outputs = self.teacher.generate(calls) if calls else []
        for i, call, out in zip(indices, calls, outputs, strict=True):
            result[i].extend(_checked_ids(out, call["max_tokens"], self.eos))
        for i, ids in result.items():
            result[i] = guidance_tokens(ids, self.tokenizer, self.eos, self.cfg.paragraphs_per_takeover,
                                        self.cfg.max_takeover_tokens)
        return result

    def _insert(self, pending, traces, questions, rng):
        guidance = self._guidance(pending, traces, rng)
        indices = list(pending)
        size = self.execution.private_batch_size
        for start in range(0, len(indices), size):
            batch = indices[start:start + size]
            requests = []
            for i in batch:
                prefix = traces[i].response_ids
                requests.append({
                    "problem": questions[i].text,
                    "response_prefix": decode(self.tokenizer, prefix),
                    "teacher_guidance": decode(self.tokenizer, guidance[i]),
                    "guidance_token_ids": guidance[i],
                    "response_offset": len(prefix),
                    "remaining_tokens": self.cfg.max_response_tokens - len(prefix),
                })
            built = self.builder.build_many(requests, return_errors=True)
            for i, item in zip(batch, built, strict=True):
                if isinstance(item, GraphError):
                    yield i, item
                    continue
                digest, audit = item
                if (len(digest.token_ids) > self.builder.config.max_summary_tokens
                        or len(traces[i].response_ids) + len(digest.token_ids) > self.cfg.max_response_tokens):
                    raise RuntimeError("Digest exceeds a token limit")
                traces[i].append_digest(digest, audit)
                self._finish(traces[i])

    def generate(self, questions, rng):
        if any(not q.prompt_ids or len(q.prompt_ids) > self.cfg.max_prompt_tokens for q in questions):
            raise ValueError("Invalid public prompt length")
        traces = [Trajectory(q.id, list(q.prompt_ids)) for q in questions]
        failures = [0] * len(questions)
        while active := [i for i, t in enumerate(traces) if not t.stop_reason]:
            calls = [self._proposal(traces[i], rng) for i in active]
            outputs = self.student.generate(calls)
            pending = {}
            for i, call, out in zip(active, calls, outputs, strict=True):
                first = self._verify(traces[i], call, out)
                if first is not None:
                    pending[i] = first
            if pending:
                for i, error in self._insert(pending, traces, questions, rng):
                    # Never train on a malformed or truncated Digest. Retain one complete
                    # response per question, without resampling any successful trajectory.
                    failures[i] += 1
                    if failures[i] >= 3:
                        raise GraphError(f"Cannot construct Digest for question {questions[i].id}: {error}") from error
                    logging.warning("Resampling question %s after invalid Digest: %s", questions[i].id, error)
                    traces[i] = Trajectory(questions[i].id, list(questions[i].prompt_ids))
        for trace in traces:
            trace.validate()
        return traces

    def independent(self, questions, samples, rng):
        """B × R student-only responses. The common public limits are inherited directly."""
        expanded = [q for q in questions for _ in range(samples)]
        limit = self.cfg.max_response_tokens
        calls = [dict(prompt_ids=q.prompt_ids, max_tokens=limit, temperature=self.cfg.temperature,
                      seed=rng.getrandbits(63)) for q in expanded]
        outputs = self.student.generate(calls)
        traces = []
        for q, out in zip(expanded, outputs, strict=True):
            trace = Trajectory(q.id, list(q.prompt_ids))
            trace.append_student(_checked_ids(out, limit, self.eos))
            self._finish(trace)
            trace.validate()
            traces.append(trace)
        return traces
