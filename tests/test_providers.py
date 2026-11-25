"""Provider transport/retry and data-preservation tests, without public APIs."""

import asyncio
import json

import httpx
import pytest

from self_context.engine.proxy.upstream import Upstream
from self_context.gateway import GatewayConfig, create_app
from self_context.providers import AnthropicBackend, OpenAIBackend, WireTrace
from self_context.providers.transport import HTTPTransport
from tests.protocol_builders import anthropic_reply, openai_reply, request_body


def test_openai_delegates_original_methods_and_raw_preservation(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_RETRIES", "0")
    seen = []

    def serve(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=openai_reply(True))

    async def scenario():
        backend = OpenAIBackend(
            base_url="http://up/v1",
            model="m",
            transport=httpx.MockTransport(serve),
        )
        assert type(backend.upstream) is Upstream
        raw = dict(
            request_body("openai", True),
            seed=42,
            chat_template_kwargs={"enable_thinking": False},
        )
        try:
            _status, data = await backend.raw(raw)
            assert seen == [raw]
            assert data == openai_reply(True)
            reply = await backend.chat(
                raw["messages"],
                tools=raw["tools"],
                max_tokens=22,
                extra={"seed": 42},
            )
            assert reply.prompt_tokens == 10 and reply.completion_tokens == 2
            assert (
                reply.tool_calls[0]["function"]["arguments"]
                == '{ "q" : "value" }'
            )
        finally:
            await backend.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_retry_attempts_and_failures_fully_wire_recorded(
    provider, tmp_path, monkeypatch
):
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_RETRIES", "1")
    attempts = []

    async def no_sleep(*args):
        pass

    monkeypatch.setattr("asyncio.sleep", no_sleep)

    def serve(request):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(
                503, json={"error": "temporarily unavailable"}
            )
        return httpx.Response(
            200,
            json=(
                openai_reply() if provider == "openai" else anthropic_reply()
            ),
        )

    async def scenario():
        trace = WireTrace(tmp_path)
        if provider == "openai":
            backend = OpenAIBackend(
                base_url="http://up/v1",
                transport=httpx.MockTransport(serve),
                trace=trace,
            )
        else:
            transport = HTTPTransport(
                base_url="http://up/v1",
                api_key="SECRET",
                transport=httpx.MockTransport(serve),
                trace=trace,
            )
            backend = AnthropicBackend(
                model="actual", max_tokens=50, transport=transport
            )
        try:
            status, data = await backend.raw(request_body("openai"))
            assert status == 200 and data["usage"]["prompt_tokens"] == 10
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    rows = [
        json.loads(line)
        for line in (tmp_path / "provider-wire.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2
    assert [row["status"] for row in rows] == [503, 200]
    assert all(row["request"] and row["response"] for row in rows)
    assert "SECRET" not in (tmp_path / "provider-wire.jsonl").read_text()


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 42),
        ("chat_template_kwargs", {"enable_thinking": False}),
        ("response_format", {"type": "json_object"}),
    ],
)
def test_foreign_generation_fields_safe_400_before_dispatch(
    field, value, tmp_path
):
    calls = []
    app = create_app(
        GatewayConfig(
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace"),
        ),
        transport=httpx.MockTransport(lambda request: calls.append(request)),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            response = await client.post(
                "/v1/chat/completions",
                json=dict(request_body("openai"), **{field: value}),
            )
            assert response.status_code == 400, response.text
            assert not calls

    asyncio.run(scenario())


def test_native_thinking_cache_error_result_and_sse_signature_preserved(
    tmp_path,
):
    seen = []

    def serve(request):
        seen.append(json.loads(request.content))
        reply = anthropic_reply()
        reply["content"].insert(
            0,
            {"type": "thinking", "thinking": "consider", "signature": "SIGNED"},
        )
        reply["usage"].update(
            cache_read_input_tokens=6, cache_creation_input_tokens=2
        )
        return httpx.Response(200, json=reply)

    app = create_app(
        GatewayConfig(
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace"),
        ),
        transport=httpx.MockTransport(serve),
    )
    body = request_body("anthropic", True)
    body["system"] = [
        {
            "type": "text",
            "text": "cached",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    body["messages"] += [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "previous",
                    "signature": "OLD",
                },
                {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "lookup",
                    "input": {"q": "value"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_1",
                    "content": "not found",
                    "is_error": True,
                }
            ],
        },
    ]

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            response = await client.post("/v1/messages", json=body)
            assert response.status_code == 200, response.text
            assert response.json()["content"][0]["signature"] == "SIGNED"
            assert response.json()["usage"]["cache_creation_input_tokens"] == 2
            assert seen[0]["messages"] == body["messages"]
            assert seen[0]["system"] == body["system"]
            streamed = await client.post(
                "/v1/messages", json=dict(body, stream=True)
            )
            assert streamed.status_code == 200
            assert (
                '"type": "signature_delta", "signature": "SIGNED"'
                in streamed.text
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_error_status_safe_and_not_algorithm_retried(
    provider, tmp_path, monkeypatch
):
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_RETRIES", "0")
    calls = []

    def serve(request):
        calls.append(request)
        return httpx.Response(
            400, json={"error": {"message": "PRIVATE PROMPT SECRET"}}
        )

    app = create_app(
        GatewayConfig(
            provider=provider,
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
            default_mode="passthrough",
            audit_dir=str(tmp_path),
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
            response = await client.post(
                "/v1/chat/completions", json=request_body("openai")
            )
            assert response.status_code == 400
            assert "PRIVATE" not in response.text
            assert len(calls) == 1

    asyncio.run(scenario())
    assert (
        "PRIVATE PROMPT SECRET"
        in (tmp_path / "provider-wire.jsonl").read_text()
    )


@pytest.mark.parametrize("mode", ["passthrough", "flat_xml"])
def test_anthropic_configured_limit_and_no_silent_vendor_extra(
    mode, tmp_path, monkeypatch
):
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_RETRIES", "0")
    calls = []

    def serve(request):
        calls.append(json.loads(request.content))
        result = anthropic_reply()
        if mode != "passthrough":
            result["content"][0]["text"] = "<commit>hello</commit>"
        return httpx.Response(200, json=result)

    app = create_app(
        GatewayConfig(
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=777,
            default_mode=mode,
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
            body = request_body("openai")
            body.pop("max_tokens")
            response = await client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200, response.text
            assert calls[0]["max_tokens"] == 777

    asyncio.run(scenario())


def test_openai_real_sdk_parses_gateway_tool_reply(tmp_path):
    from openai import AsyncOpenAI

    app = create_app(
        GatewayConfig(
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace"),
        ),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=anthropic_reply(True))
        ),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://local/v1",
            ) as http,
        ):
            sdk = AsyncOpenAI(
                api_key="not-used", base_url="http://local/v1", http_client=http
            )
            reply = await sdk.chat.completions.create(
                **request_body("openai", True)
            )
            assert (
                reply.choices[0].message.tool_calls[0].function.name == "lookup"
            )
            stream = await sdk.chat.completions.create(
                **dict(request_body("openai", True), stream=True)
            )
            arguments = ""
            async for chunk in stream:
                for choice in chunk.choices:
                    for call in choice.delta.tool_calls or []:
                        arguments += call.function.arguments or ""
            assert json.loads(arguments) == {"q": "value"}

    asyncio.run(scenario())
