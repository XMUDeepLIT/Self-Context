"""Native metadata, SDK and resource behavior across the real ASGI boundary."""

import asyncio
import gzip
import json
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest

from self_context.engine.proxy.settings import (
    ContextProfile,
    ContextSettings,
    RuntimeSettings,
)
from self_context.engine.proxy.upstream import Upstream
from self_context.gateway import GatewayConfig, create_app
from self_context.providers import OpenAIBackend
from tests.protocol_builders import anthropic_reply, openai_reply, request_body


@pytest.fixture
def self_context_policy(tmp_path):
    """Use Self-Context with task-local traces and a fixed model window."""
    return replace(
        ContextSettings.for_profile(ContextProfile.SELF_CONTEXT),
        runtime=RuntimeSettings(
            model_window=131072,
            upstream_retries=0,
            full_trace_path=str(tmp_path / "full.jsonl.gz"),
        ),
    )


def test_active_anthropic_native_rich_metadata_two_turns(
    self_context_policy, tmp_path
):
    seen = []
    signed = {
        "type": "thinking",
        "thinking": "consider the evidence",
        "signature": "ACTUAL_SIGNATURE",
    }
    redacted = {"type": "redacted_thinking", "data": "ACTUAL_REDACTED"}

    def serve(request):
        body = json.loads(request.content)
        seen.append(body)
        reply = anthropic_reply(len(seen) == 1)
        reply["content"] = (
            [
                signed,
                redacted,
                {
                    "type": "text",
                    "text": '<graph><node op="add" id="f1" type="finding" parents="g">A real observation</node></graph>',
                },
            ]
            + reply["content"]
            if len(seen) == 1
            else [{"type": "text", "text": "complete"}]
        )
        reply["usage"].update(
            cache_read_input_tokens=6,
            cache_creation_input_tokens=2,
            cache_creation={"ephemeral_5m_input_tokens": 2},
        )
        return httpx.Response(200, json=reply)

    app = create_app(
        GatewayConfig(
            context_settings=self_context_policy,
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=4096,
            default_mode="self_context",
            budget=0,
            audit_dir=str(tmp_path / "wire"),
            trace_path=str(tmp_path / "turns"),
        ),
        transport=httpx.MockTransport(serve),
    )
    body = request_body("anthropic", True)
    body["max_tokens"] = 2048
    body["system"] = [
        {
            "type": "text",
            "text": "Keep the task evidence",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    body["tools"][0]["cache_control"] = {"type": "ephemeral"}
    body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
    original_thinking = {
        "type": "thinking",
        "thinking": "earlier reasoning",
        "signature": "ORIGINAL_SIGNATURE",
    }
    body["messages"] += [
        {
            "role": "assistant",
            "content": [
                original_thinking,
                {
                    "type": "tool_use",
                    "id": "old_call",
                    "name": "lookup",
                    "input": {"q": "old"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "old_call",
                    "content": "failed lookup",
                    "is_error": True,
                    "cache_control": {"type": "ephemeral"},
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
            payload = response.json()
            assert payload["content"][:2] == [signed, redacted]
            assert (
                next(b for b in payload["content"] if b["type"] == "tool_use")[
                    "id"
                ]
                == "tool_1"
            )
            assert "<graph>" not in response.text
            assert (
                payload["usage"]["cache_creation"]["ephemeral_5m_input_tokens"]
                == 2
            )
            session = app.state.store.get(
                response.headers["x-self-context-session"]
            )
            assert session.graph.nodes["f1"].content == "A real observation"
            assert app.state.recorder.counts["prompt_tokens"] == 18
            sent = seen[0]
            assert sent["thinking"] == body["thinking"]
            assert sent["system"][0] == body["system"][0]
            assert "WORKING GRAPH" in "".join(b["text"] for b in sent["system"])
            assert sent["tools"][0]["cache_control"] == {"type": "ephemeral"}
            assert any(
                b == original_thinking
                for m in sent["messages"]
                for b in m["content"]
                if isinstance(b, dict)
            )
            result = next(
                b
                for m in sent["messages"]
                for b in m["content"]
                if isinstance(b, dict) and b.get("tool_use_id") == "old_call"
            )
            assert result["is_error"] is True and result["cache_control"] == {
                "type": "ephemeral"
            }
            # Exercise session-bound restoration when a harness only echoes actions.
            without_thinking = [
                b
                for b in payload["content"]
                if b["type"] not in {"thinking", "redacted_thinking"}
            ]
            next_body = deepcopy(body)
            next_body["messages"] += [
                {"role": "assistant", "content": without_thinking},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tool_1",
                            "content": "found",
                            "is_error": False,
                        }
                    ],
                },
            ]
            second = await client.post(
                "/v1/messages",
                json=next_body,
                headers={"x-self-context-session": session.session_id},
            )
            assert second.status_code == 200, second.text
            restored = next(
                m["content"]
                for m in seen[1]["messages"]
                if any(
                    b.get("id") == "tool_1"
                    for b in m["content"]
                    if isinstance(b, dict)
                )
            )
            assert restored[:2] == [signed, redacted]
            assert app.state.recorder.counts["prompt_tokens"] == 36

    asyncio.run(scenario())
    with gzip.open(tmp_path / "full.jsonl.gz", "rt") as fh:
        full = [json.loads(line) for line in fh]
    assert (
        len(full) == 2
        and full[0]["graph_nodes"]["f1"]["content"] == "A real observation"
    )
    audit = (tmp_path / "wire/audit.jsonl").read_text()
    actual = (tmp_path / "wire/provider-wire.jsonl").read_text()
    for value in (
        "ORIGINAL_SIGNATURE",
        "ACTUAL_SIGNATURE",
        "ACTUAL_REDACTED",
        "cache_control",
        "is_error",
    ):
        assert value in audit and value in actual


def test_native_passthrough_cache_token_accounting(tmp_path):
    reply = anthropic_reply()
    reply["usage"].update(
        cache_read_input_tokens=7, cache_creation_input_tokens=3
    )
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
            lambda request: httpx.Response(200, json=reply)
        ),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            result = await client.post(
                "/v1/messages", json=request_body("anthropic")
            )
            assert result.status_code == 200
            assert app.state.recorder.counts["prompt_tokens"] == 20

    asyncio.run(scenario())


@pytest.mark.parametrize("wire", ["openai", "anthropic"])
def test_optional_gateway_auth_safe_and_protocol_shaped(wire, tmp_path):
    calls = []

    def serve(request):
        calls.append(request)
        return httpx.Response(200, json=openai_reply())

    app = create_app(
        GatewayConfig(
            base_url="http://up/v1",
            gateway_api_key="GATEWAY_SECRET",
            default_mode="passthrough",
            audit_dir=str(tmp_path / "wire"),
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
            path = (
                "/v1/messages"
                if wire == "anthropic"
                else "/v1/chat/completions"
            )
            rejected = await client.post(path, json=request_body(wire))
            assert rejected.status_code == 401
            assert rejected.json()["error"]["type"] == "authentication_error"
            if wire == "anthropic":
                assert rejected.json()["type"] == "error"
            assert "GATEWAY_SECRET" not in rejected.text and not calls
            headers = (
                {"x-api-key": "GATEWAY_SECRET"}
                if wire == "anthropic"
                else {"authorization": "Bearer GATEWAY_SECRET"}
            )
            accepted = await client.post(
                path, json=request_body(wire), headers=headers
            )
            assert accepted.status_code == 200, accepted.text

    asyncio.run(scenario())
    assert "GATEWAY_SECRET" not in "".join(
        p.read_text() for p in (tmp_path / "wire").iterdir()
    )


def test_original_upstream_and_backend_actual_body_reply_parity(monkeypatch):
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_RETRIES", "0")
    monkeypatch.setenv(
        "SELF_CONTEXT_UPSTREAM_EXTRA",
        '{"chat_template_kwargs":{"enable_thinking":false}}',
    )
    seen = []
    reply = openai_reply(True)

    def serve(request):
        seen.append(
            (request.url.path, bytes(request.content), dict(request.headers))
        )
        return httpx.Response(200, json=reply)

    async def scenario():
        original = Upstream("http://up/v1", "KEY", "actual")
        await original._client.aclose()
        original._client = httpx.AsyncClient(
            transport=httpx.MockTransport(serve)
        )
        new = OpenAIBackend(
            base_url="http://up/v1",
            api_key="KEY",
            model="actual",
            transport=httpx.MockTransport(serve),
        )
        try:
            body = dict(
                request_body("openai", True),
                seed=13,
                vendor_extra={"nested": [1, 2]},
            )
            assert (
                await original.raw(body) == await new.raw(body) == (200, reply)
            )
            assert seen[0] == seen[1]
            kwargs = {
                "max_tokens": 99,
                "temperature": 0.7,
                "stop": ["END"],
                "tools": body["tools"],
                "tool_choice": "auto",
                "extra": {"seed": 3},
            }
            first = await original.chat(body["messages"], **kwargs)
            second = await new.chat(body["messages"], **kwargs)
            assert first == second
            assert seen[2] == seen[3]
        finally:
            await original.aclose()
            await new.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["passthrough", "self_context"])
def test_official_anthropic_sdk_parses_thinking_signature_tool_stream(
    tmp_path, self_context_policy, mode
):
    import anthropic

    reply = anthropic_reply(True)
    if mode == "self_context":
        reply["content"].insert(
            0,
            {
                "type": "text",
                "text": '<graph><node op="add" id="f1" type="finding" parents="g">Evidence</node></graph>',
            },
        )
    reply["content"].insert(
        0, {"type": "thinking", "thinking": "consider", "signature": "SIGNED"}
    )
    app = create_app(
        GatewayConfig(
            context_settings=self_context_policy,
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
            default_mode=mode,
            gateway_api_key="KEY",
            trace_path=str(tmp_path / "trace"),
        ),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=reply)
        ),
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http,
            anthropic.AsyncAnthropic(
                api_key="KEY", base_url="http://local", http_client=http
            ) as sdk,
            sdk.messages.stream(**request_body("anthropic", True)) as stream,
        ):
            final = await stream.get_final_message()
            assert final.content[0].type == "thinking"
            assert (
                final.content[0].thinking == "consider"
                and final.content[0].signature == "SIGNED"
            )
            assert final.content[1].type == "tool_use" and final.content[
                1
            ].input == {"q": "value"}
            assert (
                final.stop_reason == "tool_use"
                and final.usage.input_tokens == 10
            )

    asyncio.run(scenario())


def _scope(path):
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("local", 80),
    }


def test_real_sse_disconnect_cancels_read_closes_response_and_owned_transport(
    tmp_path,
):
    async def scenario():
        closed, cancelled, transport_closed, delivered = [
            asyncio.Event() for _ in range(4)
        ]

        class Partial(httpx.AsyncByteStream):

            async def __aiter__(self):
                try:
                    yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

            async def aclose(self):
                closed.set()

        class Transport(httpx.AsyncBaseTransport):

            async def handle_async_request(self, request):
                return httpx.Response(
                    200,
                    stream=Partial(),
                    headers={"content-type": "text/event-stream"},
                )

            async def aclose(self):
                transport_closed.set()

        app = create_app(
            GatewayConfig(
                base_url="http://up/v1",
                default_mode="passthrough",
                audit_dir=str(tmp_path / "wire"),
                trace_path=str(tmp_path / "trace"),
            ),
            transport=Transport(),
        )
        incoming = asyncio.Queue()
        await incoming.put(
            {
                "type": "http.request",
                "body": json.dumps(
                    dict(request_body("openai"), stream=True)
                ).encode(),
                "more_body": False,
            }
        )

        async def send(message):
            if message[
                "type"
            ] == "http.response.body" and b"partial" in message.get(
                "body", b""
            ):
                delivered.set()

        async with app.router.lifespan_context(app):
            task = asyncio.create_task(
                app(_scope("/v1/chat/completions"), incoming.get, send)
            )
            await asyncio.wait_for(delivered.wait(), 3)
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(task, 3)
            await asyncio.wait_for(closed.wait(), 3)
            assert cancelled.is_set() and not transport_closed.is_set()
        assert transport_closed.is_set()
        row = json.loads((tmp_path / "trace").read_text().splitlines()[-1])
        assert row["stream_completed"] is False
        assert (
            not app.state.store._by_prefix
        )  # partial actions never become session prefixes
        wire = json.loads(
            (tmp_path / "wire/provider-wire.jsonl").read_text().splitlines()[-1]
        )
        assert (
            "partial" in wire["response"]
            and wire["error"] == "Response stream interrupted"
        )

    asyncio.run(scenario())


def test_buffered_native_method_disconnect_cancels_provider_and_releases_session(
    self_context_policy, tmp_path
):
    async def scenario():
        entered, cancelled, closed = [asyncio.Event() for _ in range(3)]

        class Transport(httpx.AsyncBaseTransport):

            async def handle_async_request(self, request):
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

            async def aclose(self):
                closed.set()

        app = create_app(
            GatewayConfig(
                context_settings=self_context_policy,
                provider="anthropic",
                base_url="http://up/v1",
                model="actual",
                max_tokens=50,
                default_mode="self_context",
                audit_dir=str(tmp_path / "wire"),
                trace_path=str(tmp_path / "trace"),
            ),
            transport=Transport(),
        )
        incoming = asyncio.Queue()
        await incoming.put(
            {
                "type": "http.request",
                "body": json.dumps(
                    dict(request_body("anthropic"), stream=True)
                ).encode(),
                "more_body": False,
            }
        )

        async def send(message):
            pass

        async with app.router.lifespan_context(app):
            task = asyncio.create_task(
                app(_scope("/v1/messages"), incoming.get, send)
            )
            await asyncio.wait_for(entered.wait(), 3)
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(task, 3)
            assert cancelled.is_set()
            assert all(
                getattr(session, "in_flight", 0) == 0
                for session in app.state.store._sessions.values()
            )
        assert closed.is_set()
        row = json.loads(
            (tmp_path / "wire/provider-wire.jsonl").read_text().splitlines()[-1]
        )
        assert row["error"] == "CancelledError" and "request" in row

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["passthrough", "self_context"])
def test_cross_wire_normal_error_results_cache_usage_and_stop_sequence(
    mode, self_context_policy, tmp_path
):
    seen = []

    def serve(request):
        seen.append(json.loads(request.content))
        reply = anthropic_reply()
        reply["stop_reason"], reply["stop_sequence"] = "stop_sequence", "END"
        reply["usage"].update(
            cache_read_input_tokens=6, cache_creation_input_tokens=2
        )
        if mode == "self_context":
            reply["content"][0]["text"] = "<graph></graph>hello"
        return httpx.Response(200, json=reply)

    body = request_body("openai", True)
    body["messages"] += [
        openai_reply(True)["choices"][0]["message"],
        {
            "role": "tool",
            "tool_call_id": "tool_1",
            "content": json.dumps(
                {
                    "$self_context": "urn:self-context:tool-result:v1",
                    "is_error": True,
                    "content": "failed lookup",
                }
            ),
        },
    ]
    app = create_app(
        GatewayConfig(
            context_settings=self_context_policy,
            provider="anthropic",
            base_url="http://up/v1",
            model="actual",
            max_tokens=50,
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
            response = await client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200, response.text
            native_result = next(
                b
                for message in seen[0]["messages"]
                for b in message["content"]
                if isinstance(b, dict) and b.get("type") == "tool_result"
            )
            assert (
                native_result["is_error"] is True
                and native_result["content"] == "failed lookup"
            )
            payload = response.json()
            assert payload["usage"]["prompt_tokens"] == 18
            assert (
                payload["usage"]["prompt_tokens_details"][
                    "cache_creation_tokens"
                ]
                == 2
            )
            assert payload["self_context_stop"]["stop_sequence"] == "END"

    asyncio.run(scenario())


def test_native_sidecar_preserves_text_and_image_cache_without_forging_signatures():
    from self_context.protocols import codec_for
    from self_context.providers.native_anthropic import NativeSidecar

    image = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": "aGVsbG8=",
        },
        "cache_control": {"type": "ephemeral"},
    }
    thought = {
        "type": "thinking",
        "thinking": "original",
        "signature": "OPAQUE_SIGNATURE",
    }
    body = request_body("anthropic", True)
    body["messages"] += [
        {
            "role": "assistant",
            "content": [thought, {"type": "text", "text": "earlier answer"}],
        },
        {"role": "user", "content": [image]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "same_id",
                    "name": "lookup",
                    "input": {"q": "new"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "same_id",
                    "content": [image],
                    "is_error": False,
                }
            ],
        },
    ]
    codec = codec_for("anthropic")
    cached = [
        thought,
        {
            "type": "tool_use",
            "id": "same_id",
            "name": "lookup",
            "input": {"q": "OLD"},
        },
    ]
    sidecar = NativeSidecar(
        body, codec.decode_request(body), {"same_id": cached}
    )
    portable = sidecar.core_request()
    native = codec.encode_request(codec_for("openai").decode_request(portable))
    restored = sidecar.restore_request(native)
    assistant = next(
        m
        for m in restored["messages"]
        if m["role"] == "assistant"
        and any(b.get("text") == "earlier answer" for b in m["content"])
    )
    assert assistant["content"][0] == thought
    changed_action = next(
        m
        for m in restored["messages"]
        if any(b.get("id") == "same_id" for b in m["content"])
    )
    assert not any(b["type"] == "thinking" for b in changed_action["content"])
    images = [
        b
        for m in restored["messages"]
        for b in m["content"]
        if b["type"] == "image"
    ]
    assert images[0] == image
    result = next(
        b
        for m in restored["messages"]
        for b in m["content"]
        if b["type"] == "tool_result"
    )
    assert result["content"][0] == image and result["is_error"] is False


def test_auth_env_and_secret_repr(monkeypatch):
    monkeypatch.setenv("GATEWAY_API_KEY", "AUTH_SECRET")
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_KEY", "PROVIDER_SECRET")
    config = GatewayConfig.from_env()
    assert config.gateway_api_key == "AUTH_SECRET"
    assert config.api_key == "PROVIDER_SECRET"
    assert "AUTH_SECRET" not in repr(config) and "PROVIDER_SECRET" not in repr(
        config
    )


def test_wire_audit_invalid_directory_fails_before_provider_creation(tmp_path):
    invalid = tmp_path / "not-a-directory"
    invalid.write_text("file")
    with pytest.raises(FileExistsError):
        create_app(GatewayConfig(audit_dir=str(invalid)))
