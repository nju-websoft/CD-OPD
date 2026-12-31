"""Reasoning prompts and JSON formats for the private teacher calls."""
import json

from .graph import SOURCES

REASONING_SYSTEM = r"Please reason step by step, and put your final answer within \boxed{}."

GRAPH_SYSTEM = """Construct a directed dependency graph from the problem, response prefix, and teacher guidance.

Nodes: Include explicitly stated conditions, variable definitions, intermediate results,
and reasoning steps, including teacher guidance. Record exact source spans for each node.
Merge spans only if meanings, units, and conditions agree.

Edges: Add i -> j only when i is needed to interpret or apply j. Use unique node IDs,
valid edge endpoints, and keep the graph acyclic.
If guidance corrects a preceding statement, use the correction and cite its source.
Exclude superseded claims. Do not add new reasoning.
Return JSON only:
{"nodes":[{"id":"...","content":"...","source_spans":[{"source":"...","text":"..."}]}],
 "edges":[{"from":"...","to":"..."}]}
Valid sources: problem, response_prefix, teacher_guidance."""

SUMMARY_SYSTEM = """Write one concise summary for each selected contextual node.
Use current teacher guidance to decide which details to retain.
Preserve necessary variable definitions, values, units, and conditions.
Use only source spans and corrections explicitly stated in the guidance.
Exclude superseded claims. Do not add new reasoning or rewrite the guidance.

Keep the node IDs and dependency order.
Return one summary per node as JSON only:
{"summaries":[{"id":"...","text":"..."}]}"""


def reasoning_messages(problem):
    return [{"role": "system", "content": REASONING_SYSTEM}, {"role": "user", "content": problem}]


def prompt_ids(tokenizer, messages):
    return list(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    ))


def _data(value):
    # Quote control tokens inside the data, especially a terminating <|im_end|> in T.
    return json.dumps(value, ensure_ascii=False).replace("<|", r"\u003c|")


def graph_messages(request):
    return [
        {"role": "system", "content": GRAPH_SYSTEM},
        {"role": "user", "content": (
            "Build a concise, complete graph using successive IDs starting at N1. First record the relevant "
            "problem conditions. Then record valid definitions and reasoning steps from the "
            "response prefix, including the meanings of symbols, conventions, signs, units, "
            "ordering and directions the guidance relies on implicitly. Finally record the "
            "guidance. Stop the node list there and write all direct dependency edges, including "
            "links through intermediate prerequisites. Represent each fact once. Keep each "
            "quote short and verbatim. Do not solve the problem or invent new variables. "
            "Omit corrected claims and all steps derived from them, even as parents of a "
            "correction. Cite the correction from teacher_guidance.\n"
            f"Problem: {_data(request['problem'])}\n"
            f"Response prefix: {_data(request['response_prefix'])}\n"
            f"Teacher guidance: {_data(request['teacher_guidance'])}"
        )},
    ]


def summary_messages(guidance, nodes, available):
    selected = [node.for_summary() for node in nodes]
    return [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": (
            f"Use at most {available} tokens in the summaries combined, including paragraph breaks.\n"
            f"Teacher guidance: {_data(guidance)}\n"
            f"Selected nodes: {_data(selected)}"
        )},
    ]


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def graph_schema(max_nodes):
    string = {"type": "string"}
    span = _object(source={"type": "string", "enum": list(SOURCES)}, text=string)
    node_id = {"type": "string", "enum": [f"N{i}" for i in range(1, max_nodes + 1)]}
    node = _object(id=node_id, content=string,
                   source_spans={"type": "array", "items": span, "minItems": 1})
    return _object(nodes={"type": "array", "items": node, "minItems": 1, "maxItems": max_nodes},
                   edges={"type": "array", "items": _object(**{"from": node_id, "to": node_id})})


def summary_schema(keys):
    # One exact ID per slot. Also checked after decoding, independent of the engine.
    rows = [_object(id={"const": key}, text={"type": "string"}) for key in keys]
    return _object(summaries={"type": "array", "prefixItems": rows, "items": False,
                              "minItems": len(keys), "maxItems": len(keys)})
