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


def test_default_uncapped_strips_graph_before_capping_and_opt_in_ceiling(
    tmp_path,
):
    seen_default = []
    long_graph = (
        '<graph><node op="add" id="b1" type="finding" parents="g">'
        + ("graph-detail " * 80)
        + "</node></graph>"
    )
    prose = "deliverable-" * 20

    def serve_default(request):
        body = json.loads(request.content)
        seen_default.append(body)
        reply = openai_reply()
        reply["choices"][0]["message"]["content"] = long_graph + prose
        return httpx.Response(200, json=reply)

    default_app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(tokenizer_path=str(tmp_path)),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider="openai",
            base_url="http://up/v1",
            model="actual",
            default_mode="self_context",
            trace_path=str(tmp_path / "default_trace"),
        ),
        transport=httpx.MockTransport(serve_default),
    )

    seen_capped = []

    def serve_capped(request):
        body = json.loads(request.content)
        seen_capped.append(body)
        if body.get("max_tokens") == 16384:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": (
                            "This model's maximum context length is 65536 "
                            "tokens. However, you requested 71384 tokens "
                            "(55000 in the messages, 16384 in the completion)."
                        )
                    }
                },
            )
        reply = openai_reply()
        reply["choices"][0]["message"]["content"] = long_graph + "short"
        return httpx.Response(200, json=reply)

    capped_app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(tokenizer_path=str(tmp_path)),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider="openai",
            base_url="http://up/v1",
            model="actual",
            max_tokens=16384,
            default_mode="self_context",
            trace_path=str(tmp_path / "capped_trace"),
        ),
        transport=httpx.MockTransport(serve_capped),
    )

    async def scenario():
        async with (
            default_app.router.lifespan_context(default_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=default_app),
                base_url="http://local",
            ) as client,
        ):
            req = dict(request_body("openai"), max_tokens=10)
            resp = await client.post("/v1/chat/completions", json=req)
            assert resp.status_code == 200, resp.text
            assert "max_tokens" not in seen_default[0]
            content = resp.json()["choices"][0]["message"]["content"]
            assert "<graph>" not in content
            assert content.startswith("deliverable-")
            assert len(content) <= 40
            sid = resp.headers["x-self-context-session"]
            assert "b1" in default_app.state.store.get(sid).graph.nodes

        async with (
            capped_app.router.lifespan_context(capped_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=capped_app),
                base_url="http://local",
            ) as client,
        ):
            req = dict(request_body("openai"), max_tokens=4096)
            resp = await client.post("/v1/chat/completions", json=req)
            assert resp.status_code == 200, resp.text
            assert [b.get("max_tokens") for b in seen_capped] == [16384, 10472]
            assert resp.json()["choices"][0]["message"]["content"] == "short"

    run(scenario())


@pytest.mark.parametrize("harness", ["openai", "anthropic"])
def test_buffered_stream_emits_keepalive_heartbeats_on_slow_turns(
    harness, tmp_path
):
    from self_context.engine.proxy.sse import assemble_sse

    class SlowTransport(httpx.AsyncBaseTransport):

        async def handle_async_request(self, request):
            await asyncio.sleep(0.08)
            reply = openai_reply()
            reply["choices"][0]["message"]["content"] = (
                '<graph><node op="add" id="k1" parents="g">kept</node>'
                "</graph>hello"
            )
            return httpx.Response(200, json=reply)

    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(enabled=False),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider="openai",
            base_url="http://up/v1",
            model="actual",
            default_mode="self_context",
            stream_keepalive=0.02,
            trace_path=str(tmp_path / "slow_trace"),
        ),
        transport=SlowTransport(),
    )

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
            resp = await client.post(
                path, json=dict(request_body(harness), stream=True)
            )
            assert resp.status_code == 200, resp.text
            assert ": keepalive\n\n" in resp.text
            assert "<graph>" not in resp.text
            sid = resp.headers["x-self-context-session"]
            assert app.state.store.get(sid).graph.nodes["k1"].content == "kept"
            if harness == "openai":
                parsed = assemble_sse(resp.content)
                assert parsed["message"]["content"] == "hello"
                assert parsed["done_observed"] is True
            else:
                assert '"text": "hello"' in resp.text or '"text":"hello"' in (
                    resp.text
                )
                assert "message_stop" in resp.text

    run(scenario())


def test_openai_upstream_stream_assembly_strips_graph_and_preserves_tools(
    tmp_path,
):
    seen = []

    def serve_sse(request):
        body = json.loads(request.content)
        seen.append(body)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        sse_frames = (
            'data: {"id":"cmpl-s1","created":1,"model":"actual",'
            '"choices":[{"index":0,"delta":{"role":"assistant",'
            '"reasoning_content":"think",'
            '"content":"<graph><node op=\\"add\\" id=\\"s1\\" parents=\\"g\\">'
            'streamed</node></graph>"}}]}\n\n'
            'data: {"id":"cmpl-s1","created":1,"model":"actual",'
            '"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
            '"id":"tool_1","type":"function","function":{"name":"lookup",'
            '"arguments":"{\\"q\\":\\"ok\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
            'data: {"id":"cmpl-s1","created":1,"model":"actual","choices":[],'
            '"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            text=sse_frames,
            headers={"content-type": "text/event-stream"},
        )

    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(tokenizer_path=str(tmp_path)),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider="openai",
            base_url="http://up/v1",
            model="actual",
            upstream_stream=True,
            default_mode="self_context",
            trace_path=str(tmp_path / "upstream_stream_trace"),
        ),
        transport=httpx.MockTransport(serve_sse),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            resp = await client.post(
                "/v1/chat/completions", json=request_body("openai", True)
            )
            assert resp.status_code == 200, resp.text
            payload = resp.json()
            msg = payload["choices"][0]["message"]
            assert "<graph>" not in (msg.get("content") or "")
            assert msg["tool_calls"][0]["function"]["arguments"] == '{"q":"ok"}'
            assert payload["usage"]["completion_tokens"] == 7
            sid = resp.headers["x-self-context-session"]
            assert (
                app.state.store.get(sid).graph.nodes["s1"].content == "streamed"
            )

    run(scenario())


def test_openai_to_openai_preserves_usage_details_and_reconciles_stop(tmp_path):
    from self_context.traces import check_full_trace

    calls = 0

    def serve_self_context(request):
        nonlocal calls
        calls += 1
        reply = openai_reply()
        if calls == 1:
            # First call triggers delivery_guard "empty" retry.
            reply["choices"][0]["message"]["content"] = ""
            reply["usage"] = {
                "prompt_tokens": 10000,
                "completion_tokens": 500,
                "total_tokens": 10500,
                "prompt_tokens_details": {"cached_tokens": 8000},
                "completion_tokens_details": {"reasoning_tokens": 400},
            }
            return httpx.Response(200, json=reply)
        reply["choices"][0]["message"]["content"] = (
            '<graph><node op="add" id="u1" parents="g">fact</node></graph>'
            + ("deliverable " * 30)
        )
        reply["self_context_stop"] = {"stop_sequence": "END"}
        reply["usage"] = {
            "prompt_tokens": 10600,
            "completion_tokens": 300,
            "total_tokens": 10900,
            "prompt_tokens_details": {"cached_tokens": 9500},
            "completion_tokens_details": {"reasoning_tokens": 200},
        }
        return httpx.Response(200, json=reply)

    full_trace = tmp_path / "sc.full.jsonl.gz"
    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(tokenizer_path=str(tmp_path)),
                runtime=RuntimeSettings(
                    upstream_retries=0, full_trace_path=str(full_trace)
                ),
            ),
            provider="openai",
            base_url="http://up/v1",
            model="actual",
            default_mode="self_context",
            trace_path=str(tmp_path / "sc_trace.jsonl"),
        ),
        transport=httpx.MockTransport(serve_self_context),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            req = dict(request_body("openai"), max_tokens=8)
            resp = await client.post("/v1/chat/completions", json=req)
            assert resp.status_code == 200, resp.text
            payload = resp.json()
            assert payload["choices"][0]["finish_reason"] == "length"
            assert "self_context_stop" not in payload
            assert payload["usage"] == {
                "prompt_tokens": 20600,
                "completion_tokens": 800,
                "total_tokens": 21400,
                "prompt_tokens_details": {"cached_tokens": 17500},
                "completion_tokens_details": {"reasoning_tokens": 600},
            }

    run(scenario())
    trace_report = check_full_trace(full_trace)
    assert trace_report["status"] == "PASS", trace_report
    assert trace_report["upstream_calls"] == 2
    assert trace_report["prompt_tokens"] == 20600
    assert trace_report["completion_tokens"] == 800


def test_passthrough_retries_and_flat_xml_repairs_sum_usage_details(tmp_path):
    from self_context.engine.proxy.adapters import parse_openai_request
    from self_context.engine.proxy.pipeline import run_turn
    from self_context.engine.proxy.record import Recorder
    from self_context.engine.proxy.session import SessionStore
    from self_context.engine.proxy.settings import use_settings
    from self_context.traces import check_full_trace

    # 1) passthrough_openai retry + failed second retry (must not double-count)
    pt_calls = 0

    def serve_passthrough(request):
        nonlocal pt_calls
        pt_calls += 1
        reply = openai_reply()
        if pt_calls == 1:
            reply["choices"][0]["message"]["content"] = ""
            reply["usage"] = {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "prompt_tokens_details": {"cached_tokens": 80},
                "completion_tokens_details": {"reasoning_tokens": 7},
            }
            return httpx.Response(200, json=reply)
        if pt_calls == 2:
            reply["choices"][0]["message"]["content"] = "fixed"
            reply["usage"] = {
                "prompt_tokens": 120,
                "completion_tokens": 20,
                "total_tokens": 140,
                "prompt_tokens_details": {"cached_tokens": 90},
                "completion_tokens_details": {"reasoning_tokens": 13},
            }
            return httpx.Response(200, json=reply)
        if pt_calls == 3:
            reply["choices"][0]["message"]["content"] = ""
            reply["usage"] = {
                "prompt_tokens": 50,
                "completion_tokens": 5,
                "total_tokens": 55,
                "prompt_tokens_details": {"cached_tokens": 40},
            }
            return httpx.Response(200, json=reply)
        return httpx.Response(500, text="server error")

    pt_full = tmp_path / "pt.full.jsonl.gz"
    pt_app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(
                    tokenizer_path=str(tmp_path), retries=2
                ),
                runtime=RuntimeSettings(
                    upstream_retries=0, full_trace_path=str(pt_full)
                ),
            ),
            provider="openai",
            base_url="http://up/v1",
            model="actual",
            default_mode="passthrough",
            trace_path=str(tmp_path / "pt_trace.jsonl"),
        ),
        transport=httpx.MockTransport(serve_passthrough),
    )

    # 2) flat_xml multi-call repair exported over Anthropic wire
    xml_calls = 0

    def serve_xml(request):
        nonlocal xml_calls
        xml_calls += 1
        reply = openai_reply()
        if xml_calls == 1:
            reply["choices"][0]["message"]["content"] = ""
            reply["usage"] = {
                "prompt_tokens": 400,
                "completion_tokens": 20,
                "total_tokens": 420,
                "prompt_tokens_details": {"cached_tokens": 300},
            }
            return httpx.Response(200, json=reply)
        reply["choices"][0]["message"]["content"] = "<commit>done</commit>"
        reply["usage"] = {
            "prompt_tokens": 450,
            "completion_tokens": 15,
            "total_tokens": 465,
            "prompt_tokens_details": {"cached_tokens": 350},
        }
        return httpx.Response(200, json=reply)

    xml_app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                delivery=DeliverySettings(tokenizer_path=str(tmp_path)),
                runtime=RuntimeSettings(upstream_retries=0),
            ),
            provider="openai",
            base_url="http://up/v1",
            model="actual",
            default_mode="flat_xml",
            trace_path=str(tmp_path / "xml_trace.jsonl"),
        ),
        transport=httpx.MockTransport(serve_xml),
    )

    async def scenario():
        async with (
            pt_app.router.lifespan_context(pt_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=pt_app),
                base_url="http://local",
            ) as client,
        ):
            r1 = await client.post(
                "/v1/chat/completions", json=request_body("openai")
            )
            assert r1.status_code == 200, r1.text
            assert r1.json()["usage"] == {
                "prompt_tokens": 220,
                "completion_tokens": 30,
                "total_tokens": 250,
                "prompt_tokens_details": {"cached_tokens": 170},
                "completion_tokens_details": {"reasoning_tokens": 20},
            }
            # Turn 2: call 3 returns empty, retry call 4 fails with HTTP 500 ->
            # falls back to call 3 without double-counting call 3's usage.
            r2 = await client.post(
                "/v1/chat/completions", json=request_body("openai")
            )
            assert r2.status_code == 200, r2.text
            assert r2.json()["usage"] == {
                "prompt_tokens": 50,
                "completion_tokens": 5,
                "total_tokens": 55,
                "prompt_tokens_details": {"cached_tokens": 40},
            }

        async with (
            xml_app.router.lifespan_context(xml_app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=xml_app),
                base_url="http://local",
            ) as client,
        ):
            r_xml = await client.post(
                "/v1/messages", json=request_body("anthropic")
            )
            assert r_xml.status_code == 200, r_xml.text
            assert r_xml.json()["usage"] == {
                "input_tokens": 200,
                "output_tokens": 35,
                "cache_read_input_tokens": 650,
                "cache_creation_input_tokens": 0,
            }

        # 3) Direct run_turn(..., mode="passthrough") caps & preserves unmutated
        # upstream_raws while retaining prompt_tokens_details on raw_openai.
        settings = ContextSettings(
            delivery=DeliverySettings(tokenizer_path=str(tmp_path)),
            runtime=RuntimeSettings(upstream_retries=0),
        )
        with use_settings(settings):
            req_direct = parse_openai_request(
                dict(request_body("openai"), max_tokens=3)
            )
            req_direct.mode = "passthrough"
            direct_reply = openai_reply()
            direct_reply["choices"][0]["message"]["content"] = "word " * 30
            direct_reply["usage"] = {
                "prompt_tokens": 80,
                "completion_tokens": 40,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 60},
            }

            class SingleUpstream:

                async def chat(self, messages, **kwargs):
                    from self_context.engine.proxy.ptypes import UpstreamReply

                    return UpstreamReply(
                        text=direct_reply["choices"][0]["message"]["content"],
                        prompt_tokens=80,
                        completion_tokens=40,
                        raw=direct_reply,
                        request_body={"messages": messages},
                    )

            direct_res = await run_turn(
                req_direct,
                SessionStore(),
                SingleUpstream(),
                Recorder(str(tmp_path / "direct.jsonl")),
                0,
            )
            assert "capped" in direct_res.delivery
            assert (
                direct_res.raw_openai["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ]
                == 60
            )
            # Recorded upstream_raws[0] must remain the unmutated upstream reply
            assert (
                direct_res.upstream_raws[0]["choices"][0]["finish_reason"]
                == "stop"
            )
            assert (
                direct_res.raw_openai["choices"][0]["finish_reason"] == "length"
            )

    run(scenario())
    pt_report = check_full_trace(pt_full)
    assert pt_report["status"] == "PASS", pt_report
    assert pt_report["upstream_calls"] == 3
    assert pt_report["prompt_tokens"] == 270
    assert pt_report["completion_tokens"] == 35
