"""Two private teacher calls. Only the compiled Digest enters the trajectory."""
from dataclasses import asdict, dataclass, field

from .graph import (
    CompiledSummary, GraphError, SummaryBudgetExceeded, SummarySpan, nonempty,
    parse_digest_graph, read_object,
)
from .prompts import graph_messages, graph_schema, prompt_ids, summary_messages, summary_schema


def decode(tokenizer, ids, *, private=False):
    return tokenizer.decode(list(ids), skip_special_tokens=private, clean_up_tokenization_spaces=False)


def parse_summaries(raw, keys):
    rows = read_object(raw, ("summaries",))["summaries"]
    if not isinstance(rows, list) or len(rows) != len(keys):
        raise GraphError("Return exactly one summary per selected contextual node")
    texts = []
    for key, row in zip(keys, rows, strict=True):
        read_object(row, ("id", "text"))
        if row["id"] != key:
            raise GraphError("Summary IDs must match the selected nodes in dependency order")
        texts.append(nonempty(row["text"], "summary").strip())
    return texts


def compile_digest(nodes, ordered, summaries, tokenizer, request, budget):
    """Preserve the original guidance token IDs, including any EOS."""
    keys = [key for key in ordered if not nodes[key].in_guidance]
    texts = parse_summaries(summaries, keys)
    guidance = list(request["guidance_token_ids"])
    if not guidance or decode(tokenizer, guidance) != request["teacher_guidance"]:
        raise GraphError("The guidance text must be the decoding of the original teacher tokens")
    special = set(tokenizer.all_special_ids)
    tokens, spans = [], []
    offset = request["response_offset"]

    def append(key, ids, is_guidance):
        if not ids:
            raise GraphError("Empty Digest segment")
        start = offset + len(tokens)
        tokens.extend(ids)
        spans.append(SummarySpan(key, start, offset + len(tokens), decode(tokenizer, ids), is_guidance))

    for key, text in zip(keys, texts, strict=True):
        ids = tokenizer.encode(text + "\n\n", add_special_tokens=False)
        if special.intersection(ids):
            raise GraphError("Remove chat control tokens from summaries")
        append(key, ids, False)
    append("teacher_guidance", guidance, True)
    if len(tokens) > budget:
        raise SummaryBudgetExceeded(
            f"Summaries take {len(tokens) - len(guidance)} tokens. Compress them to "
            f"{budget - len(guidance)} tokens in total without dropping any node"
        )
    return CompiledSummary(tuple(tokens), tuple(spans), ordered)


@dataclass
class _Job:
    request: dict
    budget: int
    nodes: dict = field(default_factory=dict)
    order: tuple = ()
    context: tuple = ()
    digest: CompiledSummary | None = None
    errors: list = field(default_factory=list)
    failure: GraphError | None = None

    @property
    def available(self):
        return self.budget - len(self.request["guidance_token_ids"])

    def result(self):
        if self.failure is not None:
            raise self.failure
        if self.digest is None:
            raise RuntimeError("Digest construction did not finish")
        # Keep provenance with the training log, never in the student's input.
        return self.digest, {
            "digest_start": self.request["response_offset"],
            "digest_end": self.request["response_offset"] + len(self.digest.token_ids),
            "guidance_start": self.digest.spans[-1].start,
            "guidance_end": self.digest.spans[-1].end,
            "guidance_token_ids": list(self.request["guidance_token_ids"]),
            "graph": [asdict(node) for node in self.nodes.values()],
            "guidance_nodes": [key for key in self.order if self.nodes[key].in_guidance],
            "selected_nodes": list(self.order),
            "context_nodes": list(self.context),
            "private_retries": self.errors,
        }


class ContextualDigestBuilder:
    """Batch each stage separately, retrying only invalid private outputs."""

    def __init__(self, teacher, tokenizer, config):
        self.teacher, self.tokenizer, self.config = teacher, tokenizer, config

    def _prepare(self, job, stage, attempt):
        cfg, request = self.config, job.request
        if stage == "graph":
            messages = graph_messages(request)
            schema = graph_schema(cfg.max_nodes)
        else:
            messages = summary_messages(
                request["teacher_guidance"], [job.nodes[k] for k in job.context], job.available,
            )
            schema = summary_schema(job.context)
        if attempt:
            messages[-1]["content"] += (
                f"\nRevision {attempt}. Correct the previous validation error: {job.errors[-1]['reason']}. "
                "Use short literal quotes and compact JSON. Preserve required dependencies."
            )
        ids = prompt_ids(self.tokenizer, messages)
        if len(ids) + cfg.graph_max_new_tokens > cfg.graph_max_model_len:
            raise GraphError("Full private prompt exceeds the teacher context window")
        return {"prompt_ids": ids, "max_tokens": cfg.graph_max_new_tokens,
                "temperature": 0.0, "schema": schema}

    def _accept(self, job, stage, raw):
        if stage == "graph":
            job.nodes, job.order = parse_digest_graph(raw, job.request, self.config.max_nodes)
            job.context = tuple(k for k in job.order if not job.nodes[k].in_guidance)
            if job.context:
                return
            # N_D = N_T. There is no contextual node to summarize.
            raw = {"summaries": []}
        job.digest = compile_digest(job.nodes, job.order, raw, self.tokenizer, job.request, job.budget)

    def _generate(self, jobs, stage):
        pending = list(jobs)
        for attempt in range(3):
            if not pending:
                return
            calls = [self._prepare(job, stage, attempt) for job in pending]
            outputs = self.teacher.generate(calls)
            retry = []
            for job, output in zip(pending, outputs, strict=True):
                ids = output["token_ids"]
                if len(ids) > self.config.graph_max_new_tokens:
                    raise RuntimeError("Private teacher exceeded its decoding limit")
                try:
                    self._accept(job, stage, decode(self.tokenizer, ids, private=True))
                except GraphError as exc:
                    job.errors.append({"stage": stage, "reason": str(exc)})
                    if attempt == 2:
                        job.failure = exc
                    else:
                        retry.append(job)
            pending = retry

    def build_many(self, requests, *, return_errors=False):
        jobs = []
        for request in requests:
            budget = min(request["remaining_tokens"], self.config.max_summary_tokens)
            ids = request["guidance_token_ids"]
            if not ids or len(ids) > budget:
                raise SummaryBudgetExceeded("Cannot fit intact teacher guidance in the remaining response")
            if decode(self.tokenizer, ids) != request["teacher_guidance"]:
                raise GraphError("Inconsistent guidance tokens")
            jobs.append(_Job(request, budget))
        self._generate(jobs, "graph")
        need_summaries = []
        for job in jobs:
            if job.failure is not None or not job.context:
                continue
            if job.available < len(job.context):
                job.failure = SummaryBudgetExceeded("No room for one token per contextual node")
            else:
                need_summaries.append(job)
        self._generate(need_summaries, "summary")
        return [job.failure if return_errors and job.failure is not None else job.result() for job in jobs]
