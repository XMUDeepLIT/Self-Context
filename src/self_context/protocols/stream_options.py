"""Harness SSE preferences, kept independent of provider generation settings."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .base import ProtocolError, StreamOptions
from .validation import boolean, obj, unknown


def decode_stream_options(value: Any) -> StreamOptions | None:
    """Validate OpenAI streaming transport preferences."""
    if value is None:
        return None
    value = obj(value)
    include_usage = (
        boolean(value["include_usage"]) if "include_usage" in value else None
    )
    return StreamOptions(
        source="openai",
        include_usage=include_usage,
        extras=unknown(value, {"include_usage"}),
    )


def validate_stream_options(options: StreamOptions | None) -> None:
    """Reject unsupported or malformed streaming preferences."""
    if options is None:
        return
    if not isinstance(options, StreamOptions):
        raise ProtocolError("Expected canonical stream transport options")
    if options.include_usage is not None:
        boolean(options.include_usage)
    obj(options.extras)


def encode_stream_options(
    options: StreamOptions | None,
) -> dict[str, Any] | None:
    """Encode the portable streaming transport preferences."""
    validate_stream_options(options)
    if options is None:
        return None
    result = deepcopy(options.extras)
    if options.include_usage is not None:
        result["include_usage"] = options.include_usage
    return result
