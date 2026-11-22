"""Carry metadata absent from OpenAI Chat Completions.

These are explicit wire encodings, not hidden prompt annotations. The reserved
marker is interpreted only inside tool-result content, never ordinary user text.
"""

from __future__ import annotations

import json
from typing import Any

from .base import Content, ProtocolError
from .validation import boolean, json_arguments, obj, string

TOOL_RESULT_MARKER = "urn:self-context:tool-result:v1"
STOP_METADATA_FIELD = "self_context_stop"


def encode_tool_result(block: Content) -> str:
    """Encode a tool result in the cross-protocol portable envelope."""
    # The content codec also uses this portable envelope module.
    # pylint: disable-next=import-outside-toplevel
    from .anthropic_content import encode_block

    content = block.content
    if not isinstance(content, str):
        _validate_portable_blocks(content or [])
        content = [encode_block(item) for item in content or []]
    envelope = {
        "$self_context": TOOL_RESULT_MARKER,
        "is_error": boolean(block.is_error),
        "content": content,
    }
    return json.dumps(
        envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def decode_tool_result(value: Any) -> tuple[str | list[Content], bool] | None:
    """Decode a portable envelope or retain an ordinary tool result."""
    # The content codec also uses this portable envelope module.
    # pylint: disable-next=import-outside-toplevel
    from .anthropic_content import decode_blocks

    if not isinstance(value, str):
        return None
    try:
        envelope = json.loads(value)
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(envelope, dict)
        or envelope.get("$self_context") != TOOL_RESULT_MARKER
    ):
        return None
    # Once the reserved marker is recognized, do not accept duplicate keys or
    # non-JSON numeric constants hidden inside otherwise valid-looking
    # envelopes.
    envelope = json_arguments(value)
    if set(envelope) != {"$self_context", "is_error", "content"}:
        raise ProtocolError("Invalid portable tool-result envelope")
    error = boolean(envelope["is_error"])
    content = envelope["content"]
    if not isinstance(content, str):
        content = decode_blocks(content)[0]
    return content, error


def decode_stop_metadata(value: Any) -> tuple[str, str | None]:
    """Recover stop metadata carried in a portable response envelope."""
    value = obj(value)
    if (
        set(value) != {"version", "stop_reason", "stop_sequence"}
        # Wire integer fields reject bool and numeric subclasses.
        # pylint: disable-next=unidiomatic-typecheck
        or type(value["version"]) is not int
        or value["version"] != 1
    ):
        raise ProtocolError("Invalid portable stop metadata")
    string(value["stop_reason"])
    if value["stop_reason"] not in {"stop_sequence", "pause_turn", "refusal"}:
        raise ProtocolError("Unsupported portable stop reason")
    sequence = value["stop_sequence"]
    if sequence is not None:
        string(sequence)
    if value["stop_reason"] != "stop_sequence" and sequence is not None:
        raise ProtocolError("Stop sequence requires the stop_sequence reason")
    return value["stop_reason"], sequence


def _validate_portable_blocks(blocks: list[Content]) -> None:
    """Reject malformed blocks before accepting a portable envelope."""
    for block in blocks:
        if block.kind in {"thinking", "redacted_thinking"}:
            raise ProtocolError(
                "Signed thinking cannot be represented in portable tool content"
            )
        if block.cache_control is not None:
            raise ProtocolError("OpenAI cannot represent block cache control")
        if isinstance(block.content, list):
            _validate_portable_blocks(block.content)
