"""Validate source spans, trace dependencies and locate Digest segments."""
from dataclasses import dataclass
import heapq
import json

SOURCES = ("problem", "response_prefix", "teacher_guidance")


class GraphError(ValueError):
    """Invalid teacher output. The public response has not been mutated."""


class _UnmatchedQuote(GraphError):
    """A valid nonempty quotation did not occur in its named source."""


class SummaryBudgetExceeded(GraphError):
    """A complete Digest would exceed the remaining token budget."""


@dataclass(frozen=True)
class SummarySpan:
    # Half-open response coordinates. Delimiters belong to the preceding summary.
    node_id: str
    start: int
    end: int
    text: str
    is_guidance: bool = False


@dataclass(frozen=True)
class CompiledSummary:
    token_ids: tuple[int, ...]
    spans: tuple[SummarySpan, ...]
    selected_nodes: tuple[str, ...]


@dataclass(frozen=True)
class SourceSpan:
    source: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class DigestNode:
    id: str
    content: str
    source_spans: tuple[SourceSpan, ...]
    requires: tuple[str, ...]

    @property
    def in_guidance(self):
        # A node with mixed sources is also in N_T.
        return any(span.source == "teacher_guidance" for span in self.source_spans)

    def for_summary(self):
        return {"id": self.id, "content": self.content, "source_spans": [
            {"source": s.source, "text": s.text} for s in self.source_spans
        ]}


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise GraphError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def read_object(raw, fields):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw, object_pairs_hook=_unique_fields)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise GraphError("Return a complete JSON object without prose or code fences") from exc
    if not isinstance(raw, dict) or set(raw) != set(fields):
        raise GraphError(f"Expected exactly the fields {', '.join(fields)}")
    return raw


def nonempty(text, field):
    if not isinstance(text, str) or not text.strip():
        raise GraphError(f"Missing or empty {field}")
    try:
        text.encode("utf-8")
    except UnicodeError as exc:
        raise GraphError(f"Invalid Unicode in {field}") from exc
    return text


def _topological_order(nodes, selected):
    """Kahn's algorithm with teacher node order as a deterministic tie breaker."""
    indices = {key: i for i, key in enumerate(nodes)}
    incoming = {key: len(nodes[key].requires) for key in selected}
    outgoing = {key: [] for key in selected}
    for key in selected:
        for parent in nodes[key].requires:
            outgoing[parent].append(key)
    ready = [(indices[key], key) for key, n in incoming.items() if n == 0]
    heapq.heapify(ready)
    result = []
    while ready:
        _, key = heapq.heappop(ready)
        result.append(key)
        for child in outgoing[key]:
            incoming[child] -= 1
            if incoming[child] == 0:
                heapq.heappush(ready, (indices[child], child))
    if len(result) != len(selected):
        raise GraphError("Dependency graph contains a cycle")
    return tuple(result)


def parse_digest_graph(raw, request, max_nodes=32):
    """Validate the entire DAG, then follow incoming edges from the guidance nodes."""
    from .quotes import restore_quotations

    graph = read_object(raw, ("nodes", "edges"))
    try:
        return _validate_graph(graph, request, max_nodes)
    except _UnmatchedQuote as original:
        repaired = restore_quotations(graph, request)
        if repaired is not None:
            try:
                # Replay every original check, including literal quotes, cycles and closure.
                return _validate_graph(repaired, request, max_nodes)
            except GraphError:
                pass
        raise GraphError(str(original)) from original


def _validate_graph(graph, request, max_nodes):
    if not isinstance(graph["nodes"], list) or not 1 <= len(graph["nodes"]) <= max_nodes:
        raise GraphError(f"Supply between 1 and {max_nodes} nodes")
    if not isinstance(graph["edges"], list):
        raise GraphError("Edges must be a list")

    rows, parents, facts = {}, {}, {}
    for row in graph["nodes"]:
        read_object(row, ("id", "content", "source_spans"))
        key = nonempty(row["id"], "node ID")
        if key in rows:
            raise GraphError(f"Duplicate node ID {key!r}")
        content = nonempty(row["content"], "node content")
        if not isinstance(row["source_spans"], list) or not row["source_spans"]:
            raise GraphError(f"Node {key!r} needs at least one exact source span")
        spans = []
        for span in row["source_spans"]:
            read_object(span, ("source", "text"))
            part = span["source"]
            quote = nonempty(span["text"], "source text")
            if part not in SOURCES:
                raise GraphError("Unknown source name")
            start = request[part].find(quote)
            if start < 0:
                raise _UnmatchedQuote(f"Node {key!r} must quote {part} literally, including spacing and symbols")
            spans.append(SourceSpan(part, quote, start, start + len(quote)))
        # The teacher handles semantic equivalence. A verbatim duplicate with
        # identical evidence is unambiguous and must be merged before selection.
        fact = (content.strip(), frozenset(spans))
        if fact in facts:
            raise GraphError(f"Merge duplicate nodes {facts[fact]!r} and {key!r} and redirect their edges")
        facts[fact] = key
        rows[key] = (content, tuple(dict.fromkeys(spans)))
        parents[key] = []

    for edge in graph["edges"]:
        read_object(edge, ("from", "to"))
        src, dst = nonempty(edge["from"], "edge source"), nonempty(edge["to"], "edge destination")
        if src not in rows or dst not in rows:
            raise GraphError("An edge refers to an unknown node")
        if src == dst or src in parents[dst]:
            raise GraphError("Remove self-loops and duplicate edges")
        parents[dst].append(src)
    nodes = {key: DigestNode(key, content, spans, tuple(parents[key]))
             for key, (content, spans) in rows.items()}
    _topological_order(nodes, nodes)  # Reject cycles even in disconnected components.
    selected = {key for key, node in nodes.items() if node.in_guidance}
    if not selected:
        raise GraphError("At least one node must cite teacher_guidance")
    pending = list(selected)
    while pending:
        for parent in nodes[pending.pop()].requires:
            if parent not in selected:
                selected.add(parent)
                pending.append(parent)
    return nodes, _topological_order(nodes, selected)
