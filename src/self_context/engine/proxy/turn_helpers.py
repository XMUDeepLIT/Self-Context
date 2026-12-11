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
from copy import deepcopy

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


def sum_usage_counters(mappings: list[dict]) -> dict:
    """Sum numeric accounting leaves while retaining provider metadata."""
    result = {}
    keys = {key for mapping in mappings for key in mapping}
    for key in keys:
        values = [mapping[key] for mapping in mappings if key in mapping]
        if all(isinstance(value, dict) for value in values):
            result[key] = sum_usage_counters(values)
        elif all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in values
        ):
            result[key] = sum(values)
        else:
            result[key] = deepcopy(values[-1])
    return result


def accumulate_turn_usage(reply, raw: dict | None, raws: list) -> None:
    """Sum prompt, completion, and detail tokens across all calls in a turn."""
    usages = [
        entry["usage"]
        for entry in raws
        if isinstance(entry, dict)
        and isinstance(entry.get("usage"), dict)
        and entry["usage"]
    ]
    if not usages:
        return
    prompt_total = sum(int(entry.get("prompt_tokens") or 0) for entry in usages)
    completion_total = sum(
        int(entry.get("completion_tokens") or 0) for entry in usages
    )
    reply.prompt_tokens = prompt_total
    reply.completion_tokens = completion_total
    if raw is not None:
        usage = dict(raw.get("usage") or {})
        usage.update(
            prompt_tokens=prompt_total,
            completion_tokens=completion_total,
            total_tokens=prompt_total + completion_total,
        )
        detail_fields = {
            key
            for entry in usages
            for key, value in entry.items()
            if key.endswith("_tokens_details") and isinstance(value, dict)
        }
        for key in list(usage):
            if key.endswith("_tokens_details") and key not in detail_fields:
                usage.pop(key, None)
        for field in detail_fields:
            usage[field] = sum_usage_counters(
                [entry.get(field) or {} for entry in usages]
            )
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
