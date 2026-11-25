"""Offline wire-level integration tests for all four independent combinations."""

import asyncio
import json

import httpx
import pytest

from self_context.engine.proxy.settings import (
    ContextSettings,
    DeliverySettings,
    RuntimeSettings,
)
from self_context.gateway import GatewayConfig, create_app
from tests.protocol_builders import anthropic_reply, openai_reply, request_body


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("harness", ["openai", "anthropic"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("tool", [False, True])
def test_four_routes_text_and_real_tool_cycle(
    harness, provider, tool, tmp_path, monkeypatch
):
    seen = []

    def serve(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path == (
            "/v1/chat/completions" if provider == "openai" else "/v1/messages"
        )
        assert (
            request.headers.get("authorization") == "Bearer secret"
            if provider == "openai"
            else request.headers.get("x-api-key") == "secret"
        )
        response = (openai_reply if provider == "openai" else anthropic_reply)(
            tool and len(seen) == 1
        )
        return httpx.Response(200, json=response)

    config = GatewayConfig(
        context_settings=ContextSettings(
            delivery=DeliverySettings(),
            runtime=RuntimeSettings(upstream_retries=0),
        ),
        provider=provider,
        base_url="https://provider.invalid/v1",
        api_key="secret",
        model="actual",
        max_tokens=50,
        default_mode="passthrough",
        trace_path=str(tmp_path / "turn.jsonl"),
        audit_dir=str(tmp_path),
    )
    app = create_app(config, transport=httpx.MockTransport(serve))

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            path = (
                "/v1/chat/completions"
                if harness == "openai"
                else "/v1/messages"
            )
            body = request_body(harness, tool)
            result = await client.post(path, json=body)
            assert result.status_code == 200, result.text
            payload = result.json()
            if tool:
                if harness == "openai":
                    message = payload["choices"][0]["message"]
                    assert message["tool_calls"][0]["id"] == "tool_1"
                    if provider == "openai":
                        assert (
                            message["tool_calls"][0]["function"]["arguments"]
                            == '{ "q" : "value" }'
                        )
                    body["messages"] += [
                        message,
                        {
                            "role": "tool",
                            "tool_call_id": "tool_1",
                            "content": "found",
                        },
                    ]
                else:
                    assert payload["content"][0]["id"] == "tool_1"
                    body["messages"] += [
                        {"role": "assistant", "content": payload["content"]},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tool_1",
                                    "content": "found",
                                }
                            ],
                        },
                    ]
                result = await client.post(path, json=body)
                assert result.status_code == 200, result.text
                payload = result.json()
                assert len(seen) == 2
            assert (
                payload["choices"][0]["message"]["content"]
                if harness == "openai"
                else payload["content"][0]["text"]
            ) == "hello"

    run(scenario())
    wirelog = (tmp_path / "provider-wire.jsonl").read_text()
    assert "secret" not in wirelog
    assert "authorization" not in wirelog.lower()
    assert '"request"' in wirelog and '"response"' in wirelog


@pytest.mark.parametrize("harness", ["openai", "anthropic"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_streams(harness, provider, tmp_path):
    def serve(request):
        if provider == harness == "openai":
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json=(openai_reply if provider == "openai" else anthropic_reply)(
                True
            ),
        )

    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider=provider,
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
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
                "/v1/chat/completions"
                if harness == "openai"
                else "/v1/messages",
                json=dict(request_body(harness, True), stream=True),
            )
            assert result.status_code == 200, result.text
            assert result.headers["content-type"].startswith(
                "text/event-stream"
            )
            assert (
                "[DONE]" in result.text
                if harness == "openai"
                else "input_json_delta" in result.text
                and "message_stop" in result.text
            )

    run(scenario())


def test_apps_isolated_and_invalid_safe(tmp_path):
    config = GatewayConfig(
        context_settings=ContextSettings(
            delivery=DeliverySettings(),
            runtime=RuntimeSettings(upstream_retries=0),
        ),
        trace_path=str(tmp_path / "trace"),
    )
    a, b = create_app(config), create_app(config)
    assert a.state.store is not b.state.store
    assert a.state.provider is not b.state.provider
    assert a.state.recorder is not b.state.recorder

    async def scenario():
        async with (
            a.router.lifespan_context(a),
            b.router.lifespan_context(b),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=a), base_url="http://local"
            ) as client,
        ):
            for payload in (
                [],
                {"model": "x", "messages": "private"},
                {"model": "x", "messages": []},
            ):
                response = await client.post(
                    "/v1/chat/completions", json=payload
                )
                assert response.status_code == 400
                assert "private" not in response.text

    run(scenario())


@pytest.mark.parametrize("harness", ["openai", "anthropic"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_four_routes_execute_native_graph_pipeline(
    harness, provider, tmp_path, monkeypatch
):
    seen = []

    def serve(request):
        seen.append(json.loads(request.content))
        text = '<graph><node op="add" id="b1" type="belief" parents="g">Keep evidence</node></graph>hello'
        if provider == "openai":
            reply = openai_reply()
            reply["choices"][0]["message"]["content"] = text
        else:
            reply = anthropic_reply()
            reply["content"][0]["text"] = text
        return httpx.Response(200, json=reply)

    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(enabled=False),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider=provider,
            base_url="http://up/v1",
            model="actual",
            max_tokens=500,
            default_mode="self_context",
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
                "/v1/chat/completions"
                if harness == "openai"
                else "/v1/messages",
                json=request_body(harness),
            )
            assert response.status_code == 200, response.text
            assert "Keep evidence" not in response.text
            assert "hello" in response.text
            assert response.headers["x-self-context-mode"] == "self_context"
            session = app.state.store.get(
                response.headers["x-self-context-session"]
            )
            assert session.n_ops_applied == 1
            assert session.graph.nodes["b1"].content == "Keep evidence"
            assert len(seen) == 1

    run(scenario())


@pytest.mark.parametrize("harness", ["openai", "anthropic"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_native_method_tools_cross_both_boundaries(
    harness, provider, tmp_path, monkeypatch
):

    def serve(request):
        sent = json.loads(request.content)
        assert sent["tools"]
        graph = '<graph><node op="add" id="b1" type="belief" parents="g">Evidence</node></graph>'
        reply = (openai_reply if provider == "openai" else anthropic_reply)(
            True
        )
        if provider == "openai":
            reply["choices"][0]["message"]["content"] = graph
        else:
            reply["content"].insert(0, {"type": "text", "text": graph})
        return httpx.Response(200, json=reply)

    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider=provider,
            base_url="http://up/v1",
            model="actual",
            max_tokens=500,
            default_mode="self_context",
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
                "/v1/chat/completions"
                if harness == "openai"
                else "/v1/messages",
                json=request_body(harness, True),
            )
            assert response.status_code == 200, response.text
            assert "<graph>" not in response.text
            payload = response.json()
            if harness == "openai":
                assert (
                    payload["choices"][0]["message"]["tool_calls"][0]["id"]
                    == "tool_1"
                )
            else:
                assert (
                    next(
                        block
                        for block in payload["content"]
                        if block["type"] == "tool_use"
                    )["id"]
                    == "tool_1"
                )
            session = app.state.store.get(
                response.headers["x-self-context-session"]
            )
            assert session.graph.nodes["b1"].content == "Evidence"

    run(scenario())
