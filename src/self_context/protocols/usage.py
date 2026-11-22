"""Usage accounting: canonical input counts include cached input tokens."""

from __future__ import annotations

from typing import Any

from .base import ProtocolError, Usage, extras_for
from .response_metadata import reasoning_count
from .validation import integer, obj, unknown


def decode_usage(value: Any, protocol: str) -> Usage | None:
    """Decode actual provider counts, including cache and reasoning fields."""
    if value is None:
        return None
    value = obj(value)
    if protocol == "openai":
        details_value = value.get("prompt_tokens_details")
        details = obj({} if details_value is None else details_value)
        cached = _optional_count(details.get("cached_tokens"))
        write = _optional_count(details.get("cache_creation_tokens"))
        input_count = integer(value.get("prompt_tokens"))
        if cached + write > input_count:
            raise ProtocolError("Cached token count exceeds input token count")
        extra = unknown(
            value,
            {
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_tokens_details",
            },
        )
        other_details = unknown(
            details, {"cached_tokens", "cache_creation_tokens"}
        )
        if other_details:
            extra["prompt_tokens_details"] = other_details
        return Usage(
            source="openai",
            reasoning_tokens=reasoning_count(value),
            input_tokens=input_count,
            output_tokens=integer(value.get("completion_tokens")),
            cache_read_input_tokens=cached,
            cache_creation_input_tokens=write,
            total_tokens=integer(value["total_tokens"])
            if "total_tokens" in value
            else None,
            extras=extra,
        )
    read = _optional_count(value.get("cache_read_input_tokens"))
    write = _optional_count(value.get("cache_creation_input_tokens"))
    return Usage(
        source="anthropic",
        input_tokens=integer(value.get("input_tokens")) + read + write,
        output_tokens=integer(value.get("output_tokens")),
        cache_read_input_tokens=read,
        cache_creation_input_tokens=write,
        extras=unknown(
            value,
            {
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            },
        ),
    )


def encode_usage(usage: Usage, protocol: str) -> dict[str, Any]:
    """Encode actual counts without changing their accounting meaning."""
    extra = extras_for(usage, protocol)
    if usage.reasoning_tokens is not None:
        count = integer(usage.reasoning_tokens)
        if protocol == "openai":
            details = extra.get("completion_tokens_details")
            if isinstance(details, dict) and "reasoning_tokens" in details:
                details["reasoning_tokens"] = count
            elif "reasoning_tokens" in extra:
                extra["reasoning_tokens"] = count
            else:
                extra["completion_tokens_details"] = {
                    **(details or {}),
                    "reasoning_tokens": count,
                }
    total_input = integer(usage.input_tokens)
    output = integer(usage.output_tokens)
    read = integer(usage.cache_read_input_tokens)
    write = integer(usage.cache_creation_input_tokens)
    if read + write > total_input:
        raise ProtocolError("Cached token count exceeds input token count")
    if protocol == "openai":
        result = {
            **extra,
            "prompt_tokens": total_input,
            "completion_tokens": output,
            "total_tokens": (
                integer(usage.total_tokens)
                if usage.total_tokens is not None
                else total_input + output
            ),
        }
        if (
            read
            or write
            or usage.source == "anthropic"
            or "prompt_tokens_details" in extra
        ):
            result["prompt_tokens_details"] = {
                **extra.get("prompt_tokens_details", {}),
                "cached_tokens": read,
            }
            if write or usage.source == "anthropic":
                result["prompt_tokens_details"]["cache_creation_tokens"] = write
        return result
    if (
        usage.total_tokens is not None
        and usage.total_tokens != total_input + output
    ):
        raise ProtocolError(
            "Anthropic cannot represent inconsistent total token counts"
        )
    return {
        **extra,
        "input_tokens": total_input - read - write,
        "output_tokens": output,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": write,
    }


def _optional_count(value: Any) -> int:
    """Read an optional nonnegative token count."""
    return 0 if value is None else integer(value)
