"""Anthropic Messages content blocks, including signed and redacted thinking."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .base import Content, Message, ProtocolError, extras_for
from .validation import (
    array,
    boolean,
    image_source,
    obj,
    optional_fields,
    string,
    unknown,
)


def decode_blocks(value: Any) -> tuple[list[Content], str]:
    """Decode ordered Anthropic content blocks and validate their fields."""
    if isinstance(value, str):
        return [Content(text=value, source="anthropic")], "string"
    blocks = []
    for item in array(value):
        item = obj(item)
        kind = string(item.get("type"), nonempty=True)
        known = {"type", "cache_control"}
        block = Content(kind=kind, source="anthropic")
        if kind == "text":
            block.text = string(item.get("text"))
            known.add("text")
        elif kind == "tool_use":
            block.id = string(item.get("id"), nonempty=True)
            block.name = string(item.get("name"), nonempty=True)
            block.arguments = deepcopy(obj(item.get("input")))
            known.update({"id", "name", "input"})
        elif kind == "tool_result":
            block.tool_use_id = string(item.get("tool_use_id"), nonempty=True)
            content = item.get("content", "")
            block.content = (
                content
                if isinstance(content, str)
                else decode_blocks(content)[0]
            )
            if "is_error" in item:
                block.is_error = boolean(item["is_error"])
            known.update({"tool_use_id", "content", "is_error"})
        elif kind == "image":
            block.image = deepcopy(
                image_source(item.get("source"), "anthropic")
            )
            known.add("source")
        elif kind == "thinking":
            block.text = string(item.get("thinking"))
            block.signature = string(item.get("signature"))
            known.update({"thinking", "signature"})
        elif kind == "redacted_thinking":
            block.data = string(item.get("data"))
            known.add("data")
        else:
            block.kind = "opaque"
            known = set()
        if "cache_control" in item and block.kind != "opaque":
            block.cache_control = deepcopy(obj(item["cache_control"]))
        block.extras = unknown(item, known)
        blocks.append(block)
    return blocks, "list"


def encode_block(block: Content) -> dict[str, Any]:
    """Encode one portable block in the Anthropic content format."""
    result = extras_for(block, "anthropic")
    kind = block.kind
    if kind == "text":
        result.update(type="text", text=string(block.text))
    elif kind == "tool_use":
        result.update(
            type=kind,
            id=string(block.id, nonempty=True),
            name=string(block.name, nonempty=True),
            input=deepcopy(obj(block.arguments)),
        )
    elif kind == "tool_result":
        result.update(
            type=kind, tool_use_id=string(block.tool_use_id, nonempty=True)
        )
        result["content"] = (
            block.content
            if isinstance(block.content, str)
            else [encode_block(b) for b in block.content or []]
        )
        if block.is_error is not None:
            result["is_error"] = boolean(block.is_error)
    elif kind == "image":
        image = deepcopy(image_source(block.image, block.source or "anthropic"))
        if block.source == "openai":
            if (
                set(image) - {"url", "detail"}
                or image.get("detail", "auto") != "auto"
            ):
                raise ProtocolError(
                    "Anthropic cannot represent OpenAI image detail fields"
                )
            url = string(image.get("url"), nonempty=True)
            if url.startswith("data:"):
                header, separator, data = url.partition(",")
                if not separator or not header.endswith(";base64"):
                    raise ProtocolError("Unsupported image data URL")
                image = {
                    "type": "base64",
                    "media_type": header[5:-7],
                    "data": data,
                }
            else:
                image = {"type": "url", "url": url}
        result.update(type=kind, source=image)
    elif kind == "thinking":
        result.update(
            type=kind,
            thinking=string(block.text),
            signature=string(block.signature),
        )
    elif kind == "redacted_thinking":
        result.update(type=kind, data=string(block.data))
    elif kind == "opaque" and block.source == "anthropic":
        return result
    else:
        raise ProtocolError("Content block cannot be represented by Anthropic")
    return optional_fields(result, cache_control=block.cache_control)


def decode_message(value: Any) -> Message:
    """Decode a Anthropic message and preserve its content representation."""
    value = obj(value)
    role = value.get("role")
    if not isinstance(role, str) or role not in {"user", "assistant"}:
        raise ProtocolError("Unsupported Anthropic message role")
    blocks, form = decode_blocks(value.get("content"))
    for block in blocks:
        if block.kind == "tool_use" and role != "assistant":
            raise ProtocolError("Tool calls require an assistant message")
        if block.kind == "tool_result" and role != "user":
            raise ProtocolError("Tool results require a user message")
    return Message(
        role=role,
        content=blocks,
        source="anthropic",
        content_format=form,
        extras=unknown(value, {"role", "content"}),
    )


def encode_message(message: Message) -> dict[str, Any]:
    """Encode a portable message in the Anthropic wire format."""
    if message.source == "openai":
        # SDK assistant messages commonly serialize these optional fields as
        # null. They carry no instruction/content and need no foreign API field.
        null_equivalents = {
            "reasoning_content",
            "refusal",
            "audio",
            "annotations",
            "function_call",
        }
        remaining = {
            key: value
            for key, value in message.extras.items()
            if key not in null_equivalents or value is not None
        }
        if remaining:
            raise ProtocolError(
                "Provider-specific message fields cannot be represented"
            )
        result = {}
    else:
        result = extras_for(message, "anthropic")
    if message.name is not None:
        raise ProtocolError("Anthropic cannot represent named messages")
    role = "user" if message.role == "tool" else message.role
    if not isinstance(role, str) or role not in {"user", "assistant"}:
        raise ProtocolError("Unsupported Anthropic message role")
    for block in message.content:
        if block.kind == "tool_use" and role != "assistant":
            raise ProtocolError("Tool calls require an assistant message")
        if block.kind == "tool_result" and role != "user":
            raise ProtocolError("Tool results require a user message")
    content: Any = [encode_block(block) for block in message.content]
    if (
        message.content_format == "string"
        and len(content) == 1
        and set(content[0]) == {"type", "text"}
    ):
        content = content[0]["text"]
    return {**result, "role": role, "content": content}
