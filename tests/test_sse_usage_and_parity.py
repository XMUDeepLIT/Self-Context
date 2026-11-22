"""Usage opt-in for buffered responses, with native SSE bytes left untouched."""

import asyncio
import json

import httpx
import pytest

from self_context.gateway import GatewayConfig, create_app
from self_context.providers.sse import anthropic_stream, openai_stream

PAYLOAD = {
    "id": "fixture",
    "created": 0,
    "model": "actual",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hello"},
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
}


async def collect(iterator):
    return [chunk async for chunk in iterator]


def sse_data(text):
    return [
        json.loads(line[6:])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


@pytest.mark.parametrize("include", [False, True])
def test_generic_usage_only_chunk_follows_the_harness_option(include):
    chunks = asyncio.run(collect(openai_stream(PAYLOAD, include_usage=include)))
    usage = [chunk for chunk in sse_data("".join(chunks)) if "usage" in chunk]
    assert len(usage) == int(include)
    if include:
        assert usage[0]["choices"] == []
        assert usage[0]["usage"] == PAYLOAD["usage"]


def test_generic_usage_is_omitted_by_default():
    chunks = asyncio.run(collect(openai_stream(PAYLOAD)))
    assert all("usage" not in chunk for chunk in sse_data("".join(chunks)))


@pytest.mark.parametrize(
    "options",
    [
        "omitted",
        None,
        {},
        {"include_usage": False},
        {"include_usage": True},
    ],
)
def test_gateway_buffered_usage_requires_explicit_true(options, tmp_path):
    def serve(request):
        body = json.loads(request.content)
        assert "stream_options" not in body
        assert not body.get("stream", False)
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "type": "message",
                "role": "assistant",
                "model": "actual",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        )

    app = create_app(
        GatewayConfig(
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace.jsonl"),
        ),
        transport=httpx.MockTransport(serve),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            body = {
                "model": "actual",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 50,
                "stream": True,
            }
            if options != "omitted":
                body["stream_options"] = options
            result = await client.post("/v1/chat/completions", json=body)
            assert result.status_code == 200, result.text
            chunks = sse_data(result.text)
            usage = [chunk for chunk in chunks if "usage" in chunk]
            assert len(usage) == int(
                isinstance(options, dict)
                and options.get("include_usage") is True
            )
            assert result.text.endswith("data: [DONE]\n\n")
            if usage:
                assert usage[0]["choices"] == []
                assert usage[0]["usage"]["total_tokens"] == 12

    asyncio.run(scenario())


@pytest.mark.parametrize("include", [False, True])
def test_native_openai_relay_does_not_filter_provider_bytes(include, tmp_path):
    wire = (
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\r\n\r\n'
        b'data: {"choices":[],"usage":{"total_tokens":12}}\r\n\r\n'
        b"data: [DONE]\r\n\r\n"
    )

    def serve(request):
        assert json.loads(request.content)["stream_options"] == {
            "include_usage": include
        }
        return httpx.Response(
            200, content=wire, headers={"content-type": "text/event-stream"}
        )

    app = create_app(
        GatewayConfig(
            base_url="http://up/v1",
            model="actual",
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace"),
        ),
        transport=httpx.MockTransport(serve),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            result = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "actual",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                    "stream_options": {"include_usage": include},
                },
            )
            assert result.status_code == 200, result.text
            assert result.content == wire

    asyncio.run(scenario())


def test_anthropic_mandatory_stream_usage_is_retained():
    payload = {
        "id": "fixture",
        "type": "message",
        "role": "assistant",
        "model": "actual",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }
    chunks = sse_data("".join(asyncio.run(collect(anthropic_stream(payload)))))
    start = next(chunk for chunk in chunks if chunk["type"] == "message_start")
    delta = next(chunk for chunk in chunks if chunk["type"] == "message_delta")
    assert start["message"]["usage"]["input_tokens"] == 10
    assert delta["usage"]["output_tokens"] == 2
