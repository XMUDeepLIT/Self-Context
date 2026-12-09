"""Shared per-turn token accounting, sampling passthrough, and review helpers.

Provides cross-mode utilities used by `pipeline`, `native_turn`, `xml_turn`,
and `sla_turn`:
- `ctx_room`: parse remaining output room from upstream context-length errors
- `generation_extras`: forward safe sampling parameters (`top_p`, `seed`, etc.)
- `split_review_ops`: separate one-turn `op="review"` pins from graph edits
- `accumulate_turn_usage`: sum token usage across multi-call turns (retries,
  continuations, or advisor+worker calls)
"""

from __future__ import annotations

import logging
import re

from .ptypes import ProxyRequest
from .settings import current_settings

PROXY_LOGGER = logging.getLogger("self_context.engine.proxy.pipeline")
_LOGGER = PROXY_LOGGER

OPS_TOKEN_ALLOWANCE = 768

_CTX_ERR = re.compile(
    r"maximum context length of (\d+) tokens.*?(\d+) tokens from the input",
    re.DOTALL,
)
_CTX_ERR_MESSAGES = re.compile(
    r"maximum context length is (\d+) tokens.*?\((\d+) in the messages",
    re.DOTALL,
)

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


def ctx_room(exc_text: str) -> int | None:
    """Extract remaining output-token room from a context-length error."""
    text = exc_text or ""
    match = _CTX_ERR.search(text) or _CTX_ERR_MESSAGES.search(text)
    return (int(match.group(1)) - int(match.group(2)) - 64) if match else None


def generation_extras(req: ProxyRequest) -> dict:
    """Select upstream sampling parameters carried in `passthrough_extra`."""
    return {
        key: value
        for key, value in (req.passthrough_extra or {}).items()
        if key in _GEN_KEYS
    }


def split_review_ops(ops: list[dict]) -> tuple[list[dict], set[int]]:
    """Separate one-turn `op="review"` step requests from graph mutations."""
    graph_ops: list[dict] = []
    pinned_steps: set[int] = set()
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
            pinned_steps.add(int(token))
    return graph_ops, pinned_steps


def accumulate_turn_usage(reply, raw: dict | None, raws: list) -> None:
    """Sum prompt and completion tokens across all upstream calls in a turn."""
    prompt_total = sum(
        int(((entry or {}).get("usage") or {}).get("prompt_tokens") or 0)
        for entry in raws
    )
    completion_total = sum(
        int(((entry or {}).get("usage") or {}).get("completion_tokens") or 0)
        for entry in raws
    )
    if not prompt_total:
        return
    reply.prompt_tokens = prompt_total
    reply.completion_tokens = completion_total
    if raw is not None:
        usage = dict(raw.get("usage") or {})
        usage.update(
            prompt_tokens=prompt_total,
            completion_tokens=completion_total,
            total_tokens=prompt_total + completion_total,
        )
        usage.pop("prompt_tokens_details", None)
        raw["usage"] = usage


def requires_tool_call() -> bool:
    """Return whether each delivered turn must contain a native tool call."""
    return current_settings().delivery.require_tool_call


# Retained aliases for internal/test compatibility.
# pylint: disable=invalid-name
_gen_extra = generation_extras
_split_reviews = split_review_ops
_account_all_calls = accumulate_turn_usage
_require_tool_call = requires_tool_call
# pylint: enable=invalid-name
