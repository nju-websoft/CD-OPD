"""Recover original source coordinates when a quotation changed only its layout."""
from copy import deepcopy
import re

# Keep words, numbers, LaTeX commands, operators, signs and punctuation intact.
# In particular, never collapse "1 2" into "12", "x y" into "xy" or "\sin x" into "\sinx".
_TOKEN = re.compile(r"\\(?:[A-Za-z]+|[^\s])|\d+(?:\.\d+)?(?:[^\W\d_][^\W_]*)?|[^\W\d_][^\W_]*|\S")
_BOLD = re.compile(r"(?<![\w*\\])\*\*(?=\S)([^*\r\n]+?)(?<=\S)\*\*(?![\w*])")
_MATH = re.compile(r"(?<![\\$])(\${1,2})([^$]+?)\1(?!\$)")


def _layout(text):
    """Map visible tokens to their exact character spans in the unmodified text."""
    hidden = set()
    delimiters = []
    for m in _BOLD.finditer(text):
        delimiters.append((m.start(), m.start(1), m.end(1), m.end()))
    for m in _MATH.finditer(text):
        body = m.group(2).strip()
        # A currency sign and an escaped dollar are not math-formatting delimiters.
        if not body or body.endswith("\\") or (m.group(1) == "$" and body[0].isdigit()):
            continue
        if m.group(1) == "$" and "\n" in body:
            continue
        delimiters.append((m.start(), m.start(2), m.end(2), m.end()))
    for a, b, c, d in delimiters:
        hidden.update(range(a, b))
        hidden.update(range(c, d))
    tokens = [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(text)
              if m.start() not in hidden]
    return tokens, delimiters


def _align(source, quote, indexed):
    haystack, delimiters = indexed
    needle = [s for s, _, _ in _layout(quote)[0]]
    if len(needle) < 2 or not any(ch.isalnum() for item in needle for ch in item):
        return None
    candidates = []
    for i, (s, start, _) in enumerate(haystack):
        if s != needle[0] or i + len(needle) > len(haystack):
            continue
        if any(haystack[i + j][0] != v for j, v in enumerate(needle)):
            continue
        end = haystack[i + len(needle) - 1][2]
        # Restore balanced surrounding formatting where it meets a span boundary.
        for a, b, c, d in sorted(delimiters, key=lambda r: r[3] - r[0]):
            if b <= start < c and not source[b:start].strip():
                start = a
            if b < end <= c and not source[end:c].strip():
                end = d
        candidates.append(source[start:end])
        if len(candidates) > 1:
            return None
    if not candidates:
        return None
    literal = candidates[0]
    if [s for s, _, _ in _layout(literal)[0]] != needle:
        return None
    if source.find(literal) != source.rfind(literal):
        return None
    return literal


def restore_quotations(graph, sources):
    """Return a copy with unique verbatim source slices, or abstain for the entire graph."""
    repaired, indices = deepcopy(graph), {}
    for node in repaired["nodes"]:
        if not isinstance(node, dict) or not isinstance(node.get("source_spans"), list):
            return None
        for span in node["source_spans"]:
            if not isinstance(span, dict):
                return None
            name, quote = span.get("source"), span.get("text")
            if (name not in ("problem", "response_prefix", "teacher_guidance")
                    or not isinstance(quote, str) or not quote.strip()):
                return None
            text = sources[name]
            if quote in text:
                continue
            if name not in indices:
                indices[name] = _layout(text)
            literal = _align(text, quote, indices[name])
            if literal is None:
                return None
            span["text"] = literal
    return repaired
