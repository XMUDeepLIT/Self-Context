"""Wire framing and OpenAI assembly shared by both proxy entry points."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from copy import deepcopy


def event(name: str, data: dict) -> str:
    """Frame one named event using JSON-encoded SSE data."""
    return (
        f"event: {name}\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n"
    )


def _pieces(text: str, size: int | None) -> list[str]:
    """Split legacy buffered output without changing native framing."""
    if size is None:
        return [text]
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


async def openai_stream(
    payload: dict, *, include_usage: bool = False, legacy: bool = False
) -> AsyncIterator[str]:
    """Frame a buffered reply, retaining the legacy proxy's chunk contract.

    Legacy output uses 160-character pieces, two tool deltas, an empty initial
    content field, and an unconditional usage chunk. Native output keeps usage
    opt-in and emits reasoning and each tool call intact.
    """
    base = {key: payload.get(key) for key in ("id", "model", "created")}
    base["object"] = "chat.completion.chunk"
    if legacy:
        base = {
            "id": payload["id"],
            "object": "chat.completion.chunk",
            "created": payload["created"],
            "model": payload["model"],
        }

    def chunk(delta, finish=None, usage=None):
        """Build a completion chunk with the original response ID."""
        body = dict(
            base,
            choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
        )
        if usage is not None:
            body.update(choices=[], usage=usage)
        if (
            not legacy
            and finish is not None
            and payload.get("self_context_stop") is not None
        ):
            body["self_context_stop"] = payload["self_context_stop"]
        return "data: " + json.dumps(body, ensure_ascii=False) + "\n\n"

    choice = payload["choices"][0]
    msg = choice["message"]
    yield chunk(
        {"role": "assistant", "content": ""}
        if legacy
        else {"role": "assistant"}
    )
    for key in (("content",) if legacy else ("reasoning_content", "content")):
        if msg.get(key):
            for piece in _pieces(msg[key], 160 if legacy else None):
                yield chunk({key: piece})
    for index, call in enumerate(msg.get("tool_calls") or []):
        if legacy:
            yield chunk(
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["function"]["name"],
                                "arguments": "",
                            },
                        }
                    ]
                }
            )
            yield chunk(
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "function": {
                                "arguments": call["function"]["arguments"]
                            },
                        }
                    ]
                }
            )
        else:
            yield chunk({"tool_calls": [dict(call, index=index)]})
    yield chunk({}, choice.get("finish_reason"))
    if legacy:
        body = dict(base, choices=[], usage=payload["usage"])
        yield "data: " + json.dumps(body, ensure_ascii=False) + "\n\n"
    elif include_usage and payload.get("usage") is not None:
        yield chunk({}, usage=payload["usage"])
    yield "data: [DONE]\n\n"


async def anthropic_stream(
    payload: dict, *, legacy: bool = False
) -> AsyncIterator[str]:
    """Frame native blocks, preserving legacy slices and usage if requested."""
    start = {key: payload.get(key) for key in ("id", "type", "role", "model")}
    usage = payload.get("usage") or {}
    start.update(
        content=[],
        stop_reason=None,
        stop_sequence=None,
        usage=(
            {"input_tokens": usage["input_tokens"], "output_tokens": 0}
            if legacy
            else dict(usage, output_tokens=0)
        ),
    )
    yield event("message_start", {"type": "message_start", "message": start})
    for index, block in enumerate(payload["content"]):
        kind = block["type"]
        initial = dict(block)
        if kind == "text":
            initial["text"] = ""
            if legacy:
                initial = {"type": "text", "text": ""}
            deltas = [
                {"type": "text_delta", "text": piece}
                for piece in _pieces(block["text"], 160 if legacy else None)
            ]
        elif kind == "tool_use":
            initial["input"] = {}
            if legacy:
                initial = {
                    "type": "tool_use",
                    "id": block["id"],
                    "name": block["name"],
                    "input": {},
                }
            blob = json.dumps(
                (block.get("input") or {}) if legacy else block["input"],
                ensure_ascii=False,
            )
            deltas = [
                {"type": "input_json_delta", "partial_json": piece}
                for piece in _pieces(blob, 160 if legacy else None)
            ]
        elif kind == "thinking":
            initial.update(thinking="", signature="")
            deltas = [{"type": "thinking_delta", "thinking": block["thinking"]}]
            if block.get("signature") is not None:
                deltas.append(
                    {"type": "signature_delta", "signature": block["signature"]}
                )
        else:
            # redacted_thinking and opaque blocks have no delta; preserve the
            # block.
            deltas = []
        yield event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": index,
                "content_block": initial,
            },
        )
        for delta in deltas:
            yield event(
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": delta},
            )
        yield event(
            "content_block_stop", {"type": "content_block_stop", "index": index}
        )
    yield event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": payload.get("stop_reason"),
                "stop_sequence": None
                if legacy
                else payload.get("stop_sequence"),
            },
            "usage": {"output_tokens": usage["output_tokens"]}
            if legacy
            else usage,
        },
    )
    yield event("message_stop", {"type": "message_stop"})


def assemble_sse(data: bytes) -> dict:
    """Assemble action and usage from complete SSE data events.

    Retain choice delta fragments separately from the assembled message.
    Raw capture includes malformed and incomplete event tails.
    """
    text = (
        data.decode("utf-8", "replace")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    events, fragments, calls, usage = [], [], {}, {}
    content, reasoning, done, usage_seen = "", "", False, False
    for frame in text.split("\n\n")[:-1]:
        lines = [
            line[5:].lstrip(" ")
            for line in frame.split("\n")
            if line.startswith("data:")
        ]
        if not lines:
            continue
        value = "\n".join(lines)
        if value.strip() == "[DONE]":
            done = True
            continue
        try:
            item = json.loads(value)
        except ValueError:
            continue
        events.append(item)
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("usage"), dict):
            usage_seen = True
            usage.update(item["usage"])
        for choice in item.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            fragments.append(deepcopy(choice))
            # Retain all choice fragments; assemble the actor action from choice
            # zero.
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            content += (
                delta.get("content")
                if isinstance(delta.get("content"), str)
                else ""
            )
            reasoning += (
                delta.get("reasoning_content")
                if isinstance(delta.get("reasoning_content"), str)
                else ""
            )
            for call in delta.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                target = calls.setdefault(
                    call.get("index", 0),
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                target["id"] = call.get("id") or target["id"]
                function = call.get("function") or {}
                if isinstance(function, dict):
                    for key in ("name", "arguments"):
                        value = function.get(key)
                        target["function"][key] += (
                            value if isinstance(value, str) else ""
                        )
    return {
        "message": {
            "role": "assistant",
            "content": content or None,
            "tool_calls": [calls[i] for i in sorted(calls)] or None,
            "reasoning_content": reasoning,
        },
        "usage": usage if usage_seen else None,
        "events": events,
        "choices": fragments,
        "done_observed": done,
        "error_events": [
            item["error"]
            for item in events
            if isinstance(item, dict) and "error" in item
        ],
    }
