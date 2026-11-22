"""OpenAI Chat Completions message/content mapping."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from .base import Content, Message, ProtocolError, extras_for
from .portable import decode_tool_result, encode_tool_result
from .validation import (
    array,
    image_source,
    json_arguments,
    obj,
    optional_fields,
    string,
    unknown,
)


def decode_blocks(value: Any) -> tuple[list[Content], str]:
    """Decode ordered OpenAI content blocks and validate their fields."""
    if value is None:
        return [], "null"
    if isinstance(value, str):
        return [Content(text=value, source="openai")], "string"
    blocks = []
    for item in array(value):
        item = obj(item)
        kind = item.get("type")
        if kind == "text":
            blocks.append(
                Content(
                    text=string(item.get("text")),
                    source="openai",
                    extras=unknown(item, {"type", "text"}),
                )
            )
        elif kind == "image_url":
            image = image_source(item.get("image_url"), "openai")
            blocks.append(
                Content(
                    kind="image",
                    image=deepcopy(image),
                    source="openai",
                    extras=unknown(item, {"type", "image_url"}),
                )
            )
        else:
            # Unknown same-wire blocks are opaque, never interpreted as prompt
            # text.
            string(kind, nonempty=True)
            blocks.append(
                Content(kind="opaque", source="openai", extras=deepcopy(item))
            )
    return blocks, "list"


def decode_message(value: Any) -> Message:
    """Decode a OpenAI message and preserve its content representation."""
    value = obj(value)
    role = string(value.get("role"))
    if role not in {"system", "developer", "user", "assistant", "tool"}:
        raise ProtocolError("Unsupported message role")
    blocks, form = decode_blocks(value.get("content"))
    if role == "tool":
        tool_id = string(value.get("tool_call_id"), nonempty=True)
        portable = decode_tool_result(value.get("content"))
        blocks = [
            Content(
                kind="tool_result",
                tool_use_id=tool_id,
                content=portable[0] if portable else blocks,
                is_error=portable[1] if portable else None,
                source="openai",
            )
        ]
    if value.get("tool_calls") is not None:
        if role != "assistant":
            raise ProtocolError("Tool calls require an assistant message")
        for call in array(value["tool_calls"]):
            call = obj(call)
            if call.get("type") != "function":
                raise ProtocolError("Unsupported OpenAI tool call type")
            function = obj(call.get("function"))
            raw_args = string(function.get("arguments"))
            args = json_arguments(raw_args)
            extra = unknown(call, {"id", "type", "function"})
            function_extra = unknown(function, {"name", "arguments"})
            if function_extra:
                extra["function"] = function_extra
            blocks.append(
                Content(
                    kind="tool_use",
                    source="openai",
                    id=string(call.get("id"), nonempty=True),
                    name=string(function.get("name"), nonempty=True),
                    arguments=args,
                    arguments_json=raw_args,
                    extras=extra,
                )
            )
    name = value.get("name")
    if name is not None:
        string(name, nonempty=True)
    return Message(
        role=role,
        content=blocks,
        name=name,
        content_format=form,
        source="openai",
        extras=unknown(
            value, {"role", "content", "tool_calls", "tool_call_id", "name"}
        ),
    )


def encode_block(block: Content) -> dict[str, Any]:
    """Encode one portable block in the OpenAI content format."""
    if block.source == "anthropic" and block.extras == {"citations": None}:
        extra = {}
    else:
        extra = extras_for(block, "openai")
    if block.cache_control is not None:
        raise ProtocolError("OpenAI cannot represent block cache control")
    if block.kind == "text":
        return {**extra, "type": "text", "text": string(block.text)}
    if block.kind == "image":
        image = image_source(block.image, block.source or "openai")
        if block.source == "anthropic":
            kind = image.get("type")
            if kind == "url":
                target = {"url": string(image.get("url"), nonempty=True)}
                if set(image) - {"type", "url"}:
                    raise ProtocolError("Unsupported image source fields")
            elif kind == "base64":
                if set(image) - {"type", "media_type", "data"}:
                    raise ProtocolError("Unsupported image source fields")
                media = string(image.get("media_type"), nonempty=True)
                data = string(image.get("data"), nonempty=True)
                target = {"url": f"data:{media};base64,{data}"}
            else:
                raise ProtocolError("Unsupported image source")
        else:
            target = deepcopy(image)
            string(target.get("url"), nonempty=True)
        return {**extra, "type": "image_url", "image_url": target}
    if block.kind == "opaque" and block.source == "openai":
        return extra
    raise ProtocolError("Content block cannot be represented by OpenAI")


def encode_text_content(blocks: list[Content], form: str | None) -> Any:
    """Encode text-only content while retaining null and list distinctions."""
    encoded = [encode_block(block) for block in blocks]
    if not encoded and form == "null":
        return None
    if (
        len(encoded) == 1
        and encoded[0].get("type") == "text"
        and set(encoded[0]) == {"type", "text"}
        and form != "list"
    ):
        return encoded[0]["text"]
    return encoded


def encode_message(message: Message) -> dict[str, Any]:
    """Encode a portable message in the OpenAI wire format."""
    result = extras_for(message, "openai")
    if message.role not in {"system", "developer", "user", "assistant", "tool"}:
        raise ProtocolError("Unsupported message role")
    calls = [block for block in message.content if block.kind == "tool_use"]
    results = [
        block for block in message.content if block.kind == "tool_result"
    ]
    text = [
        block
        for block in message.content
        if block.kind not in {"tool_use", "tool_result"}
    ]
    if results:
        if message.role != "tool" or len(results) != 1 or calls or text:
            raise ProtocolError(
                "Tool results must be split into OpenAI tool messages"
            )
        block = results[0]
        extras_for(block, "openai")
        if block.extras or block.cache_control is not None:
            raise ProtocolError("OpenAI cannot represent tool result metadata")
        result["tool_call_id"] = string(block.tool_use_id, nonempty=True)
        if block.is_error is not None:
            result["content"] = encode_tool_result(block)
        elif isinstance(block.content, str):
            result["content"] = block.content
        else:
            result["content"] = encode_text_content(
                block.content or [], message.content_format
            )
    else:
        if message.role == "tool":
            raise ProtocolError("Tool message requires a result")
        result["content"] = encode_text_content(
            text, message.content_format or ("null" if calls else None)
        )
    if calls:
        if message.source == "anthropic":
            seen_call = False
            for block in message.content:
                if block.kind == "tool_use":
                    seen_call = True
                elif seen_call:
                    raise ProtocolError(
                        "OpenAI cannot preserve content after a tool-call block"
                    )
        if message.role != "assistant":
            raise ProtocolError("Tool calls require an assistant message")
        result["tool_calls"] = []
        for block in calls:
            extra = extras_for(block, "openai")
            if block.cache_control is not None:
                raise ProtocolError(
                    "OpenAI cannot represent block cache control"
                )
            args = obj(block.arguments)
            raw = block.arguments_json
            try:
                if raw is None or json.loads(raw) != args:
                    raw = json.dumps(
                        args,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
            except (ValueError, TypeError):
                raise ProtocolError(
                    "Invalid canonical tool arguments"
                ) from None
            function_extra = extra.pop("function", {})
            function = {
                **function_extra,
                "name": string(block.name, nonempty=True),
                "arguments": raw,
            }
            result["tool_calls"].append(
                {
                    **extra,
                    "id": string(block.id, nonempty=True),
                    "type": "function",
                    "function": function,
                }
            )
    return optional_fields({**result, "role": message.role}, name=message.name)


def expand_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Split mixed Anthropic input and parallel tool results."""
    output = []
    for message in messages:
        if message.source == "anthropic" and message.role == "user":
            extras_for(message, "openai")
            pending: list[Content] = []
            for block in message.content:
                if block.kind == "tool_result":
                    if pending:
                        output.append(
                            encode_message(
                                Message(role="user", content=pending)
                            )
                        )
                        pending = []
                    output.append(
                        encode_message(Message(role="tool", content=[block]))
                    )
                else:
                    pending.append(block)
            if pending or not message.content:
                output.append(
                    encode_message(Message(role="user", content=pending))
                )
        else:
            output.append(encode_message(message))
    return output
