"""Native graph and fold operation extraction and filtering."""

from __future__ import annotations

import json
import re

from ..parse import parse_operations
from . import native
from .native import fold_notes, no_delete, split_folds
from .session import Session
from .settings import current_settings
from .turn_helpers import _split_reviews


def _take_folds(session: Session, ops: list[dict]) -> list[dict]:
    """Apply permitted history operations and return permitted graph updates."""
    graph_ops, fold, unfold = split_folds(ops)
    if current_settings().folding_enabled:
        session.fold_notes.update(fold_notes(ops))
        session.folded = (session.folded | fold) - unfold
        session.n_folds = getattr(session, "n_folds", 0) + len(fold)
    return graph_ops if current_settings().graph_enabled else []


def _graph_call_ops(session, reply, declared=(), seen=None) -> list[dict]:
    """Extract graph tool operations not already applied this turn."""
    calls = _take_graph_calls(reply, declared)
    if not calls:
        return []
    session.n_graph_tool_calls = getattr(
        session, "n_graph_tool_calls", 0
    ) + len(calls)
    ops = [o for c in calls for o in parse_operations(c)]
    if seen is not None:
        ops = _fresh_ops(seen, ops)
    return no_delete(_take_folds(session, _split_reviews(ops)[0]))


def _fresh_ops(seen: set, ops: list[dict]) -> list[dict]:
    """Return operations not yet applied in this turn."""
    return [o for o in ops if _op_sig(o) not in seen]


_GRAPH_TOOL_NAMES = {"graph", "node", "fold", "unfold"}


_EXAMPLE_SIGS: dict[bool, set[tuple]] = {}


def _op_sig(o: dict) -> tuple:
    return tuple(sorted((str(k), str(v)) for k, v in (o or {}).items()))


def _example_sigs() -> set[tuple]:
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
                    signatures.add(_op_sig(operation))
        _EXAMPLE_SIGS[graph_enabled] = signatures
    return _EXAMPLE_SIGS[graph_enabled]


def _declared(req) -> set:
    return {t.name for t in (getattr(req, "tools", None) or [])}


def _render_graph_arguments(value, operation: str | None) -> list[str]:
    """Render graph-call JSON using explicit call-local state."""
    texts: list[str] = []

    def walk(v):
        if isinstance(v, str):
            texts.append(v)
        elif isinstance(v, dict):
            if (
                "op" in v or operation
            ):  # a node given as fields: render it as the protocol tag
                v = dict(v)
                if operation and "op" not in v:
                    v["op"] = operation

                body_text = (
                    v.get("text")
                    if v.get("text") is not None
                    else v.get("content", "")
                )
                texts.append(
                    "<node "
                    + " ".join(
                        f'{k}="{str(x).replace(chr(34), chr(39))}"'
                        for k, x in v.items()
                        if k not in ("text", "content")
                    )
                    + ">"
                    + str(body_text or "")
                    + "</node>"
                )
            else:
                for x in v.values():
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(value)
    return texts


def _take_graph_calls(reply, declared=()) -> list[str]:
    """Consume graph tool calls and render their operation arguments."""
    calls = list(getattr(reply, "tool_calls", None) or [])
    keep, taken = [], []
    for c in calls:
        fn = (c or {}).get("function") or {}
        name = (fn.get("name") or "").strip()
        # the model may put the whole tag in the name -- 'node op="add" id=
        # "f1" ...', '<node', 'graph ...' -- so match on the name's first word
        # too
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
            keep.append(c)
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
        body = "\n".join(t for t in texts if t)
        taken.append(body if "<graph" in body else f"<graph>\n{body}\n</graph>")
    if taken:
        reply.tool_calls = keep
        raw = getattr(reply, "raw", None)
        if isinstance(raw, dict) and raw.get("choices"):
            msg = raw["choices"][0].setdefault("message", {})
            if keep:
                msg["tool_calls"] = keep
            else:
                msg.pop("tool_calls", None)
                raw["choices"][0]["finish_reason"] = "stop"
    return taken
