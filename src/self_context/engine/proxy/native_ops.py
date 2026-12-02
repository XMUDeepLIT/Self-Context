"""Extract, deduplicate, and apply graph and fold operations per turn.

Models usually write ``<graph>...</graph>`` XML blocks in message text, but tool
-trained models occasionally emit undeclared ``graph``/``node``/``fold`` tool
calls instead. This module normalizes both channels into a single ordered stream
of operations, filters out echoed prompt examples in reasoning traces, updates
the session's fold state, and strips synthetic graph tool calls before returning
the remaining task tool calls to the native harness.
"""

from __future__ import annotations

import json
import re

from ..parse import parse_operations
from . import native
from .native import fold_notes, no_delete, split_folds
from .session import Session
from .settings import current_settings
from .turn_helpers import split_review_ops

_GRAPH_TOOL_NAMES = {"graph", "node", "fold", "unfold"}

_EXAMPLE_SIGS: dict[bool, set[tuple]] = {}


def apply_fold_operations(session: Session, ops: list[dict]) -> list[dict]:
    """Apply permitted history operations and return permitted graph updates."""
    graph_ops, fold, unfold = split_folds(ops)
    if current_settings().folding_enabled:
        session.fold_notes.update(fold_notes(ops))
        session.folded = (session.folded | fold) - unfold
        session.n_folds = getattr(session, "n_folds", 0) + len(fold)
    return graph_ops if current_settings().graph_enabled else []


def operation_signature(op: dict) -> tuple:
    """Return a hashable canonical signature for per-turn deduplication."""
    return tuple(
        sorted((str(key), str(val)) for key, val in (op or {}).items())
    )


def filter_fresh_operations(seen: set, ops: list[dict]) -> list[dict]:
    """Return operations not yet applied in this turn."""
    return [op for op in ops if operation_signature(op) not in seen]


def example_op_signatures() -> set[tuple]:
    """Collect examples from prompt values, independent of source formatting."""
    graph_enabled = current_settings().graph_enabled
    if graph_enabled not in _EXAMPLE_SIGS:
        templates = (
            native.NATIVE_PROTOCOL,
            native.OPTIONAL_FACTS_PROTOCOL,
            native.ORIGINAL_GRAPH_EXAMPLE,
            native.REQUIRED_FACTS_EXAMPLE,
            native.RETAINED_NODES_EXAMPLE,
            native.RETAINED_NODES_RULE,
            native.FOLD_NOTE_RULE,
        )
        if not graph_enabled:
            templates += (native.FOLD_ONLY_PROTOCOL,)
        signatures = set()
        for template in templates:
            for tag in re.findall(
                r"<node\b[^>]*/>|<node\b[^>]*>[^<]*</node>", template
            ):
                for operation in parse_operations("<graph>" + tag + "</graph>"):
                    signatures.add(operation_signature(operation))
        _EXAMPLE_SIGS[graph_enabled] = signatures
    return _EXAMPLE_SIGS[graph_enabled]


def declared_tool_names(req) -> set:
    """Return the set of tool names explicitly declared by the harness."""
    return {tool.name for tool in (getattr(req, "tools", None) or [])}


def _render_graph_arguments(value, operation: str | None) -> list[str]:
    """Render graph-call JSON using explicit call-local state."""
    texts: list[str] = []

    def walk(node_val):
        if isinstance(node_val, str):
            texts.append(node_val)
        elif isinstance(node_val, dict):
            if (
                "op" in node_val or operation
            ):  # a node given as fields: render it as the protocol tag
                item = dict(node_val)
                if operation and "op" not in item:
                    item["op"] = operation

                body_text = (
                    item.get("text")
                    if item.get("text") is not None
                    else item.get("content", "")
                )
                texts.append(
                    "<node "
                    + " ".join(
                        f'{k}="{str(v).replace(chr(34), chr(39))}"'
                        for k, v in item.items()
                        if k not in ("text", "content")
                    )
                    + ">"
                    + str(body_text or "")
                    + "</node>"
                )
            else:
                for child in node_val.values():
                    walk(child)
        elif isinstance(node_val, list):
            for child in node_val:
                walk(child)

    walk(value)
    return texts


def consume_graph_tool_calls(reply, declared=()) -> list[str]:
    """Consume graph tool calls and render their operation arguments."""
    calls = list(getattr(reply, "tool_calls", None) or [])
    kept_calls, taken = [], []
    for call in calls:
        fn = (call or {}).get("function") or {}
        name = (fn.get("name") or "").strip()
        # The model may place the whole tag inside the tool name -- e.g.
        # 'node op="add" id="f1" ...', '<node', 'graph ...' -- so check the
        # first token as well.
        head = (name.lstrip("<").split() or [""])[0].rstrip("/>").lower()
        if not (
            name.lower() == "graph"
            or (
                name not in declared
                and (
                    name.lower() in _GRAPH_TOOL_NAMES
                    or head in _GRAPH_TOOL_NAMES
                )
            )
        ):
            kept_calls.append(call)
            continue
        op_name = name.lower() if name.lower() in ("fold", "unfold") else None
        tag = name.lstrip("<").rstrip(">").rstrip("/").strip()
        name_attrs = (
            tag[len(head) :].strip()
            if name.lower() not in _GRAPH_TOOL_NAMES
            else ""
        )
        args = fn.get("arguments")
        try:
            obj = json.loads(args) if isinstance(args, str) else (args or {})
        except (TypeError, ValueError):
            obj = args or ""
        texts: list[str] = []
        if (
            name_attrs
            and head != "graph"
            and not (isinstance(obj, dict) and "op" in obj)
        ):
            # The node itself may be encoded in the attempted tool name.
            if head in ("fold", "unfold") and "op=" not in name_attrs:
                name_attrs = f'op="{head}" ' + name_attrs
            body_text = ""
            if isinstance(obj, dict):
                body_text = (
                    obj.get("text")
                    if obj.get("text") is not None
                    else obj.get("content", "")
                )
            texts.append(
                f"<node {name_attrs}>{body_text}</node>"
                if isinstance(body_text, str) and body_text
                else f"<node {name_attrs}/>"
            )
        texts.extend(_render_graph_arguments(obj, op_name))
        body = "\n".join(fragment for fragment in texts if fragment)
        taken.append(body if "<graph" in body else f"<graph>\n{body}\n</graph>")
    if taken:
        reply.tool_calls = kept_calls
        raw = getattr(reply, "raw", None)
        if isinstance(raw, dict) and raw.get("choices"):
            msg = raw["choices"][0].setdefault("message", {})
            if kept_calls:
                msg["tool_calls"] = kept_calls
            else:
                msg.pop("tool_calls", None)
                raw["choices"][0]["finish_reason"] = "stop"
    return taken


def extract_graph_call_ops(
    session, reply, declared=(), seen=None
) -> list[dict]:
    """Extract graph tool operations not already applied this turn."""
    calls = consume_graph_tool_calls(reply, declared)
    if not calls:
        return []
    session.n_graph_tool_calls = getattr(
        session, "n_graph_tool_calls", 0
    ) + len(calls)
    ops = [op for call in calls for op in parse_operations(call)]
    if seen is not None:
        ops = filter_fresh_operations(seen, ops)
    return no_delete(apply_fold_operations(session, split_review_ops(ops)[0]))


# Backward-compatible aliases retained for internal callers and unit tests.
# pylint: disable=invalid-name
_take_folds = apply_fold_operations
_graph_call_ops = extract_graph_call_ops
_fresh_ops = filter_fresh_operations
_op_sig = operation_signature
_example_sigs = example_op_signatures
_declared = declared_tool_names
_take_graph_calls = consume_graph_tool_calls
# pylint: enable=invalid-name
