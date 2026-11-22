"""Minimal provider replies and harness requests for protocol tests."""

from typing import Any


def openai_reply(tool: bool = False) -> dict[str, Any]:
    """Build one OpenAI text reply or a genuine native lookup call."""
    message = {"role": "assistant", "content": None if tool else "hello"}
    if tool:
        message["tool_calls"] = [
            {
                "id": "tool_1",
                "type": "function",
                "function": {
                    "name": "lookup",
                    "arguments": '{ "q" : "value" }',
                },
            }
        ]
    return {
        "id": "chat_1",
        "object": "chat.completion",
        "created": 0,
        "model": "actual",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
        },
    }


def anthropic_reply(tool: bool = False) -> dict[str, Any]:
    """Build the corresponding Anthropic text or tool-use response."""
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "actual",
        "content": [
            {
                "type": "tool_use",
                "id": "tool_1",
                "name": "lookup",
                "input": {"q": "value"},
            }
        ]
        if tool
        else [{"type": "text", "text": "hello"}],
        "stop_reason": "tool_use" if tool else "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }


def request_body(wire: str, tools: bool = False) -> dict[str, Any]:
    """Build a harness request with the selected protocol's tool schema."""
    body = {
        "model": "actual",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 50,
    }
    if tools:
        schema = {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        }
        body["tools"] = (
            [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": schema},
                }
            ]
            if wire == "openai"
            else [{"name": "lookup", "input_schema": schema}]
        )
    return body
