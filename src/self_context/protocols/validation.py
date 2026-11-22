"""Small payload-safe validation helpers shared by both codecs."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from typing import Any

from .base import ProtocolError


def obj(value: Any) -> dict[str, Any]:
    """Require a JSON object at the named request location."""
    if not isinstance(value, dict) or not all(
        isinstance(k, str) for k in value
    ):
        raise ProtocolError("Expected a JSON object")
    return value


def array(value: Any, *, nonempty: bool = False) -> list[Any]:
    """Require a JSON array at the named request location."""
    if not isinstance(value, list) or (nonempty and not value):
        raise ProtocolError(
            "Expected a nonempty array" if nonempty else "Expected an array"
        )
    return value


def string(value: Any, *, nonempty: bool = False) -> str:
    """Require a string at the named request location."""
    if not isinstance(value, str) or (nonempty and not value):
        raise ProtocolError(
            "Expected a nonempty string" if nonempty else "Expected a string"
        )
    return value


def integer(value: Any, *, positive: bool = False) -> int:
    """Require an integer while rejecting JSON booleans."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (1 if positive else 0)
    ):
        raise ProtocolError(
            "Expected a positive integer"
            if positive
            else "Expected a token count"
        )
    return value


def boolean(value: Any) -> bool:
    """Require a JSON boolean at the named request location."""
    if not isinstance(value, bool):
        raise ProtocolError("Expected a boolean")
    return value


def unknown(value: dict[str, Any], known: set[str]) -> dict[str, Any]:
    """Return fields not handled by the protocol's portable representation."""
    return deepcopy(
        {key: item for key, item in value.items() if key not in known}
    )


def optional_fields(result: dict[str, Any], **values: Any) -> dict[str, Any]:
    """Copy and validate optional generation fields."""
    result.update(
        {
            key: deepcopy(value)
            for key, value in values.items()
            if value is not None
        }
    )
    return result


def check_generation(request: Any) -> None:
    """Reject generation settings that the target cannot represent."""
    string(request.model, nonempty=True)
    array(request.messages, nonempty=True)
    if request.max_tokens is not None:
        integer(request.max_tokens, positive=True)
    for name in ("temperature", "top_p"):
        value = getattr(request, name)
        if value is not None:

            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
            ):
                raise ProtocolError("Invalid sampling parameter")
            if value < 0 or (name == "top_p" and value > 1):
                raise ProtocolError("Invalid sampling parameter")
    boolean(request.stream)
    # Stream-option validation imports these scalar validators.
    # pylint: disable-next=import-outside-toplevel
    from .stream_options import validate_stream_options

    validate_stream_options(request.stream_options)
    if request.parallel_tool_calls is not None:
        boolean(request.parallel_tool_calls)
    if request.stop is not None:
        stops = (
            [request.stop]
            if isinstance(request.stop, str)
            else array(request.stop)
        )
        for item in stops:
            string(item, nonempty=True)


def nonempty_response(blocks: list[Any]) -> None:
    """Reject a response without assistant content."""
    if not blocks or not any(
        block.kind != "text" or block.text for block in blocks
    ):
        raise ProtocolError("Expected a nonempty assistant response")


def image_source(value: Any, protocol: str) -> dict[str, Any]:
    """Validate supported image source fields without downloading images."""
    image = obj(value)
    if protocol == "openai":
        string(image.get("url"), nonempty=True)
        if "detail" in image and image["detail"] not in ("auto", "low", "high"):
            raise ProtocolError("Invalid image detail")
    else:
        kind = string(image.get("type"))
        if kind == "base64":
            string(image.get("media_type"), nonempty=True)
            string(image.get("data"), nonempty=True)
        elif kind == "url":
            string(image.get("url"), nonempty=True)
        else:
            raise ProtocolError("Unsupported image source")
    return image


def json_arguments(value: str) -> dict[str, Any]:
    """Parse complete, unambiguous JSON tool arguments."""

    def reject_constant(_: str) -> Any:
        """Reject non-finite JSON numeric constants."""
        raise ProtocolError("Tool arguments must contain only JSON values")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Reject duplicate JSON object keys during parsing."""
        result = {}
        for key, item in pairs:
            if key in result:
                raise ProtocolError(
                    "Tool arguments cannot contain duplicate object keys"
                )
            result[key] = item
        return result

    try:
        result = json.loads(
            value,
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except ProtocolError:
        raise
    except (ValueError, TypeError, RecursionError):
        raise ProtocolError("Tool arguments must be a JSON object") from None
    return obj(result)
