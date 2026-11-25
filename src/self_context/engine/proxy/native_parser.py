"""Native parser: extracted engine implementation."""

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


def graph_spans(text: str) -> list[tuple[int, int, str, bool]]:
    """Every <graph> block in order: (start, end, body, closed)."""
    text = text or ""
    spans, pos = [], 0
    while True:
        m = _GRAPH_OPEN.search(text, pos)
        if not m:
            break
        c = _GRAPH_CLOSE.search(text, m.end())
        if c:
            spans.append((m.start(), c.end(), text[m.end() : c.start()], True))
            pos = c.end()
            continue
        e = _UNCLOSED_END.search(text, m.end())
        if e:
            end = e.start()
            # text between the last complete op element and the marker (e.g. a
            # Thought
            # line) is the reply, not the block -- unless an op element is still
            # open there
            last = None
            for last in _OP_ELEM.finditer(text, m.end(), end):
                pass
            if last is not None and not _OP_OPEN.search(text, last.end(), end):
                end = last.end()
        else:  # `$` also matches immediately before a final newline
            end = (
                len(text) - 1
                if text.endswith("\n") and len(text) - 1 >= m.end()
                else len(text)
            )
        spans.append((m.start(), end, text[m.end() : end], False))
        break
    return spans


_BARE_OP = re.compile(
    r"[ \t]*<node\b[^>]*\bop\s*=[^>]*?(?:/>|>.*?</node>)[ \t]*\n?",
    re.DOTALL | re.IGNORECASE,
)


def strip_graph_block(text: str) -> str:
    """Remove operation blocks and preserve the harness reply."""
    text = text or ""
    spans = graph_spans(text)
    if not spans and "</graph" not in text.lower():
        return _BARE_OP.sub("", text).lstrip("\n")
    out, pos = [], 0
    for s, e, _, _ in spans:
        out.append(text[pos:s])
        pos = e
    out.append(text[pos:])
    return _BARE_OP.sub("", _GRAPH_CLOSE.sub("", "".join(out))).lstrip("\n")


def graph_block_text(text: str) -> str:
    """Return graph blocks verbatim for the uncapped reply archive."""
    text = text or ""
    return "\n".join(text[s:e] for s, e, _, _ in graph_spans(text)).strip()


def parse_graph_ops(text: str) -> list[dict]:
    """Parse operations from every graph block in order."""
    spans = graph_spans(text or "")
    if len(spans) <= 1 or "<operations" in (text or "").lower():
        return parse_operations(text)
    ops: list[dict] = []
    for _, _, body, _ in spans:
        ops += parse_operations("<graph>" + body + "</graph>")
    return ops
