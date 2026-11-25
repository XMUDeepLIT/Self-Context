"""Turn helpers: extracted engine implementation."""

from __future__ import annotations

import logging
import re

from .ptypes import ProxyRequest
from .settings import current_settings

_LOGGER = logging.getLogger("self_context.engine.proxy.pipeline")


OPS_TOKEN_ALLOWANCE = 768


_CTX_ERR = re.compile(
    r"maximum context length of (\d+) tokens.*?(\d+) tokens from the input",
    re.DOTALL,
)


def ctx_room(exc_text: str) -> int | None:
    """Extract output-token room from a provider context-length error."""
    m = _CTX_ERR.search(exc_text or "")
    return (int(m.group(1)) - int(m.group(2)) - 64) if m else None


_GEN_KEYS = (
    "chat_template_kwargs",
    "top_p",
    "top_k",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "min_p",
    "parallel_tool_calls",
)


def _gen_extra(req: ProxyRequest) -> dict:
    return {
        k: v for k, v in (req.passthrough_extra or {}).items() if k in _GEN_KEYS
    }


def _split_reviews(ops: list[dict]) -> tuple[list[dict], set[int]]:
    """Separate `op="review"` from graph mutations."""
    graph_ops, pinned = [], set()
    for op in ops:
        if (op.get("op") or "").lower() != "review":
            graph_ops.append(op)
            continue
        raw = (
            op.get("ref")
            or op.get("step")
            or op.get("target")
            or op.get("id")
            or ""
        )
        for token in re.findall(r"\d+", str(raw)):
            pinned.add(int(token))
    return graph_ops, pinned


def _account_all_calls(reply, raw: dict | None, raws: list) -> None:
    """Accumulate usage from every upstream call in this turn."""
    p = sum(
        int(((r or {}).get("usage") or {}).get("prompt_tokens") or 0)
        for r in raws
    )
    c = sum(
        int(((r or {}).get("usage") or {}).get("completion_tokens") or 0)
        for r in raws
    )
    if not p:
        return
    reply.prompt_tokens, reply.completion_tokens = p, c
    if raw is not None:
        u = dict(raw.get("usage") or {})
        u.update(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)
        u.pop("prompt_tokens_details", None)
        raw["usage"] = u


def _require_tool_call() -> bool:
    """Whether each delivered turn must contain a native tool call."""
    return current_settings().delivery.require_tool_call
