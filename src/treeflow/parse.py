"""Extract context operations and committed actions from model output."""

from __future__ import annotations

import re

_ATTR_RE = re.compile(
    r"""([A-Za-z_][A-Za-z0-9_]*)\s*=\s*("([^"]*)"|'([^']*)')"""
)
# An <operations> child: either <tag .../> (self-closing) or <tag
# ...>body</tag>.
# The context is serialized as <node .../> but operations are written as <add
# .../>,
# and the model routinely closes an <add> with </node> because that is the tag
# it has
# been reading all episode. Accept either closing tag rather than dropping the
# node.
_OP_RE = re.compile(
    (
        "<(?P<tag>add|edit|remove)\\b(?P<attrs>[^>]*?)(?:/>|>(?P<body>.*?)"
        "</(?:(?P=tag)|node)>)"
    ),
    re.DOTALL | re.IGNORECASE,
)


def _attrs(text: str) -> dict[str, str]:
    out = {}
    for m in _ATTR_RE.finditer(text or ""):
        out[m.group(1).lower()] = (
            m.group(3) if m.group(3) is not None else m.group(4)
        )
    return out


def _block(text: str, tag: str, greedy: bool = False) -> str | None:
    """Content between <tag> and </tag>."""
    q = "*" if greedy else "*?"
    m = re.search(
        rf"<{tag}\b[^>]*>(.{q})</{tag}>", text, re.DOTALL | re.IGNORECASE
    )
    if m:
        return m.group(1)
    # Unterminated block (model hit a stop token): take everything after the
    # open tag.
    m = re.search(rf"<{tag}\b[^>]*>(.*)", text, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else None


# treeflow2 writes operations with the same tag it reads, distinguished by `op`.
_NODE_OP_RE = re.compile(
    (
        "<node\\b(?P<attrs>[^>]*?)(?:/>|>(?P<body>.*?)</(?:node|add|edit|r"
        "emove|link|review)>)"
    ),
    re.DOTALL | re.IGNORECASE,
)
# Parse operation tags without restricting them to a fixed whitelist.
_KNOWN_OPS = (
    "add",
    "edit",
    "remove",
    "link",
    "review",
    "restore",
    "upsert",
    "fold",
    "unfold",
)


def parse_operations(text: str) -> list[dict]:
    """Extract the op list from an <operations> block."""
    body = _block(text, "operations")
    if body is None:
        body = _block(text, "graph")
    if body is None:
        outside = re.sub(
            r"<commit\b.*?(</commit>|$)",
            "",
            text or "",
            flags=re.DOTALL | re.IGNORECASE,
        )
        body = outside if _NODE_OP_RE.search(outside) else None
    if body is None:
        return []
    ops = []
    for m in _OP_RE.finditer(body):
        op = {"op": m.group("tag").lower()}
        op.update(_attrs(m.group("attrs")))
        content = m.group("body")
        if content is not None:
            op["content"] = content.strip()
        ops.append(op)
    if ops:
        return ops
    # No <add>/<edit>/<remove>: this is the unified <node op="..."> dialect.
    for m in _NODE_OP_RE.finditer(body):
        attrs = _attrs(m.group("attrs"))
        kind = (attrs.pop("op", "") or "").lower()
        if not kind:
            kind = "upsert"
        if kind not in _KNOWN_OPS:
            continue
        op = {"op": kind}
        op.update(attrs)
        if (
            kind in ("edit", "remove", "link", "restore", "upsert")
            and "target" not in op
            and "id" in op
        ):
            op["target"] = op["id"]
        content = m.group("body")
        if content is not None:
            op["content"] = content.strip()
        ops.append(op)
    return ops


def parse_commit(text: str, strip_markup: bool = True) -> str | None:
    """Extract the environment action."""
    body = _block(text, "commit", greedy=False)
    if body is None:
        return None
    action = body.strip()
    # Tolerate a fenced action, which instruct models like to emit.
    fence = re.match(r"^```[a-zA-Z]*\n(.*?)\n?```$", action, re.DOTALL)
    if fence:
        action = fence.group(1).strip()
    action = action.strip().strip("`").strip()
    if strip_markup:
        # Servers sometimes return a TRUNCATED stop string ("</commit" without
        # the
        # ">"), which defeats the "already terminated?" check in llm.py and
        # leaves a
        # tag fragment glued to the action. ALFWorld actions never contain angle
        # brackets, so anything from the first "<" onward is protocol debris.
        # BrowseComp-Plus is the exception: its calls legitimately arrive
        # wrapped in
        # the model's own <tool_call> tags, so the caller disables this and lets
        # parse_bcp_action do the extraction.
        action = action.split("<")[0]
        lines = [ln.strip() for ln in action.split("\n") if ln.strip()]
        action = lines[0] if lines else ""
    # Tolerate a leading ReAct-style '>' prompt marker.
    action = re.sub(r"^>\s*", "", action).strip()
    return action or None


# A leading ">" is the ReAct prompt marker, echoed because the native arm's
# context
# ends in one; "Action:" is the ReAct label the native arm is asked to write.
# Neither
# is part of the call.
_BCP_CALL = re.compile(
    r"^[\s>*`]*(?:(?:Action|Tool\s*call)[\s*]*:[\s*`]*)?"
    r"(search|get_document|finish)\b.*$",
    re.MULTILINE | re.IGNORECASE,
)


def parse_bcp_action(text: str) -> str | None:
    """Extract a tool call from free-form multi-line output."""
    text = re.sub(r"</?tool_call>|</?function_call>", "", text or "")
    matches = [m for m in _BCP_CALL.finditer(text)]
    # Prefer the last call that actually carries arguments; a bare mention of
    # the
    # word "search" inside the reasoning has no "{" after it on its line.
    m = None
    for cand in reversed(matches):
        if "{" in text[cand.start() : cand.end() + 200]:
            m = cand
            break
    m = m or (matches[-1] if matches else None)
    if not m:
        first = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
        return first or None
    tail = text[m.start(1) :]
    brace = tail.find("{")
    if brace < 0:
        return m.group(0).strip()
    depth, end = 0, None
    for i, ch in enumerate(tail[brace:], start=brace):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return (
        tail[:end] if end else tail[:brace] + tail[brace:].split("\n")[0]
    ).strip()


_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)


def parse_python_action(text: str) -> str | None:
    """Extract a Python block from free-form output."""
    if not text:
        return None
    blocks = _FENCE_RE.findall(text)
    if blocks:
        # Several blocks means the model wrote a narrative; run them in order
        # rather
        # than dropping all but one, which would silently lose half the turn.
        code = "\n".join(b.strip() for b in blocks if b.strip())
        return code or None
    cleaned = re.sub(
        r"</?(?:operations|commit|node|add|edit|remove)\b[^>]*/?>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.strip().strip("`").strip()
    return cleaned or None


def parse_react_action(text: str) -> str | None:
    """Extract the last complete baseline ReAct action."""
    text = text.strip()
    if not text:
        return None
    text = re.sub(r"^>\s*", "", text)
    action = text.split("\n")[0].strip()
    return action or None


def parse_turn(text: str, arm: str) -> tuple[list[dict], str | None, list[str]]:
    """Return operations, committed action, and format problems."""
    problems: list[str] = []
    if arm == "bcp:native":
        return [], parse_bcp_action(text), problems
    if arm == "appworld:native":
        return [], parse_python_action(text), problems
    if arm == "native":
        return [], parse_react_action(text), problems

    is_bcp = arm.startswith("bcp:")
    is_appworld = arm.startswith("appworld:")
    action = parse_commit(text, strip_markup=not (is_bcp or is_appworld))
    if action is not None and is_bcp:
        action = parse_bcp_action(action) or action
    if action is None:
        problems.append("commit:missing")
        if is_appworld:
            # Code has no single-line form to fall back to, and protocol markup
            # is
            # never runnable Python, so the fenced-block extractor is the only
            # recovery worth trying.
            action = parse_python_action(text)
            if action:
                problems.append("commit:recovered")
            ops = parse_operations(text) if "treeflow" in arm else []
            if "treeflow" in arm and not ops:
                problems.append("ops:missing")
            return ops, action, problems
        # Fall back to the baseline extraction rather than losing the turn --
        # but a
        # model that runs out of output budget inside <operations> leaves markup
        # as
        # the first line, and submitting "<operations>" to the environment
        # wastes the
        # step. Protocol markup is never an action.
        action = parse_react_action(text)
        if action and action.lstrip().startswith("<"):
            problems.append("commit:markup_rejected")
            action = None
        elif action:
            problems.append("commit:recovered")

    ops: list[dict] = []
    if "treeflow" in arm:
        ops = parse_operations(text)
        # Check compliance against the wrapper requested by the environment
        # prompt.
        unified = arm.endswith("treeflow2") and (":" in arm)
        wanted = "graph" if unified else "operations"
        if not ops and _block(text, wanted) is None:
            problems.append("ops:missing")
        elif ops and _block(text, wanted) is None:
            problems.append("ops:wrong_wrapper")
    return ops, action, problems
