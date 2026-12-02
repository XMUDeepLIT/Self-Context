"""Extract and strip ``<graph>...</graph>`` blocks from model replies.

Models emit ``<graph>`` blocks ahead of their native tool call or ``Action:``
line. Because real LLM generations occasionally omit the closing ``</graph>``
tag before transitioning into tool markup or ReAct actions, ``graph_spans``
recovers unclosed blocks cleanly up to the last complete operation tag so the
downstream harness receives clean prose/actions while the engine captures all
intended graph and fold operations.
"""

from __future__ import annotations

import re

from ..parse import parse_operations

_GRAPH_BLOCK = re.compile(
    r"<graph\b[^>]*>.*?(</graph>|$)", re.DOTALL | re.IGNORECASE
)

_GRAPH_OPEN = re.compile(r"<graph\b[^>]*>", re.IGNORECASE)

_GRAPH_CLOSE = re.compile(r"</graph>", re.IGNORECASE)

_UNCLOSED_END = re.compile(
    r"</?tool_call>|<parameter=|<function=|</function>|</parameter>"
    r"|^\s*Action:",
    re.MULTILINE,
)

_OP_ELEM = re.compile(
    (
        "<(?:node|add|edit|remove)\\b[^>]*?(?:/>|>.*?</(?:node|add|edit|re"
        "move|link|review)>)"
    ),
    re.DOTALL | re.IGNORECASE,
)

_OP_OPEN = re.compile(r"<(?:node|add|edit|remove)\b", re.IGNORECASE)

_BARE_OP = re.compile(
    r"[ \t]*<node\b[^>]*\bop\s*=[^>]*?(?:/>|>.*?</node>)[ \t]*\n?",
    re.DOTALL | re.IGNORECASE,
)


def graph_spans(text: str) -> list[tuple[int, int, str, bool]]:
    """Return every `<graph>` block in order: `(start, end, body, closed)`."""
    text = text or ""
    spans, pos = [], 0
    while True:
        open_match = _GRAPH_OPEN.search(text, pos)
        if not open_match:
            break
        close_match = _GRAPH_CLOSE.search(text, open_match.end())
        if close_match:
            spans.append(
                (
                    open_match.start(),
                    close_match.end(),
                    text[open_match.end() : close_match.start()],
                    True,
                )
            )
            pos = close_match.end()
            continue
        boundary_match = _UNCLOSED_END.search(text, open_match.end())
        if boundary_match:
            end = boundary_match.start()
            # Text between the last complete op element and the marker (e.g., a
            # Thought line) belongs to the reply rather than the graph block,
            # unless an operation tag is still open there.
            last_elem = None
            for last_elem in _OP_ELEM.finditer(text, open_match.end(), end):
                pass
            if last_elem is not None and not _OP_OPEN.search(
                text, last_elem.end(), end
            ):
                end = last_elem.end()
        else:  # `$` also matches immediately before a final newline
            end = (
                len(text) - 1
                if text.endswith("\n") and len(text) - 1 >= open_match.end()
                else len(text)
            )
        spans.append(
            (open_match.start(), end, text[open_match.end() : end], False)
        )
        break
    return spans


def strip_graph_block(text: str) -> str:
    """Remove operation blocks and preserve the harness reply."""
    text = text or ""
    spans = graph_spans(text)
    if not spans and "</graph" not in text.lower():
        return _BARE_OP.sub("", text).lstrip("\n")
    out, pos = [], 0
    for start, end, _, _ in spans:
        out.append(text[pos:start])
        pos = end
    out.append(text[pos:])
    return _BARE_OP.sub("", _GRAPH_CLOSE.sub("", "".join(out))).lstrip("\n")


def graph_block_text(text: str) -> str:
    """Return graph blocks verbatim for the uncapped reply archive."""
    text = text or ""
    return "\n".join(
        text[start:end] for start, end, _, _ in graph_spans(text)
    ).strip()


def parse_graph_ops(text: str) -> list[dict]:
    """Parse operations from every graph block in order."""
    spans = graph_spans(text or "")
    if len(spans) <= 1 or "<operations" in (text or "").lower():
        return parse_operations(text)
    ops: list[dict] = []
    for _, _, body, _ in spans:
        ops += parse_operations("<graph>" + body + "</graph>")
    return ops
