"""Aggregate provider accounting details alongside core token totals."""

from __future__ import annotations

from copy import deepcopy

from self_context.engine.proxy.turn_helpers import sum_usage_counters

sum_counters = sum_usage_counters


def restore_usage_details(payload: dict, raws: list) -> dict:
    """Sum cache and reasoning details from provider replies.

    Core prompt/completion totals already include cache and reasoning tokens;
    aggregate detail counters separately from those totals.
    """
    usages = [raw.get("usage") or {} for raw in raws if isinstance(raw, dict)]
    detail_fields = {
        key
        for usage in usages
        for key, value in usage.items()
        if key.endswith("_tokens_details") and isinstance(value, dict)
    }
    if not detail_fields:
        return payload
    payload = deepcopy(payload)
    usage = payload.setdefault("usage", {})
    for field in detail_fields:
        usage[field] = sum_counters(
            [source.get(field) or {} for source in usages]
        )
    return payload


def reconcile_stop(payload: dict) -> dict:
    """Reconcile provider stopping details with the delivery cap."""
    choice = (payload.get("choices") or [{}])[0]
    if (
        choice.get("finish_reason") == "length"
        and "self_context_stop" in payload
    ):
        payload = deepcopy(payload)
        payload.pop("self_context_stop")
    return payload
