"""Native passthrough recording: bytes, usage, failures, and cancellation."""

import asyncio
import base64
import gzip
import json

import httpx
import pytest

from self_context.engine.proxy.settings import ContextSettings, RuntimeSettings
from self_context.gateway import GatewayConfig, create_app
from self_context.traces import check_full_trace, read_jsonl
from tests.protocol_builders import request_body


def sse_events(*, usage=False):
    events = [
        {
            "id": "actual-id",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning_content": "consider café",
                        "content": "result",
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "real_call",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{ "q" : ',
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": ' "value" }'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ]
    if usage:
        events.append(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 5,
                    "total_tokens": 16,
                },
            }
        )
    return (
        b"".join(
            ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode()
            for event in events
        )
        + b"data: [DONE]\n\n"
    )


@pytest.mark.parametrize("reported", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_native_full_record_exact_bytes_actual_requests_tool_calls_and_usage(
    reported, compressed, monkeypatch, tmp_path
):
    full = tmp_path / "trace.full.jsonl.gz"
    original = sse_events(usage=reported)
    wire = gzip.compress(original, mtime=0) if compressed else original
    calls = []

    class Source(httpx.AsyncByteStream):

        async def __aiter__(self):
            # Includes arbitrary partial JSON/UTF-8 and compressed boundaries.
            for start in range(0, len(wire), 13):
                yield wire[start : start + 13]

        async def aclose(self):
            pass

    def provider(request):
        calls.append(request)
        return httpx.Response(
            200,
            stream=Source(),
            headers={
                "content-type": "text/event-stream",
                **({"content-encoding": "gzip"} if compressed else {}),
            },
        )

    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                runtime=RuntimeSettings(full_trace_path=str(full))
            ),
            base_url="http://up/v1",
            model="actual-provider-model",
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace.jsonl"),
            audit_dir=str(tmp_path / "wire"),
        ),
        transport=httpx.MockTransport(provider),
    )
    body = dict(
        request_body("openai", True),
        model="harness-model",
        stream=True,
        seed=7,
        temperature=0.6,
        chat_template_kwargs={"enable_thinking": False},
    )

    async def scenario():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            response = await client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200 and response.content == original

    asyncio.run(scenario())
    assert len(calls) == 1
    provider_body = json.loads(calls[0].content)
    assert provider_body == dict(body, model="actual-provider-model")
    assert "stream_options" not in provider_body
    rows = list(read_jsonl(full))
    assert len(rows) == 1 and rows[0]["upstream_bodies"] == [provider_body]
    record = rows[0]["upstream_raws"][0]
    assert record["source_request"] == body
    assert (
        base64.b64decode(record["provider_request_bytes_base64"])
        == calls[0].content
    )
    assert (
        base64.b64decode(record["provider_sse_decoded_bytes_base64"])
        == original
    )
    assert (
        base64.b64decode(record["harness_sse_decoded_bytes_base64"]) == original
    )
    assert (
        base64.b64decode(
            record["provider_wire_capture"]["response_bytes_base64"]
        )
        == wire
    )
    assert record["provider_wire_capture"]["response_content_encoding"] == (
        "gzip" if compressed else None
    )
    assert record["provider_eof"] and record["done_observed"]
    assert record["record_kind"] == "captured-openai-sse"
    assert all(
        "delta" in choice and "message" not in choice
        for choice in record["choices"]
    )
    assert record["assembled_message_is_verbatim_response"] is False
    assert (
        record["assembled_message"]["tool_calls"][0]["function"]["arguments"]
        == '{ "q" :  "value" }'
    )
    assert rows[0]["commit_calls"] == [["lookup", {"q": "value"}]]
    assert rows[0]["graph_nodes"] == {} and rows[0]["folded"] == []
    if reported:
        assert record["usage"] == {
            "prompt_tokens": 11,
            "completion_tokens": 5,
            "total_tokens": 16,
        }
        assert record["unknown_usage_fields"] == []
    else:
        assert (
            record["usage"] is None and record["usage_reporting"] == "unknown"
        )
        assert record["unknown_usage_fields"] == [
            "prompt_tokens",
            "completion_tokens",
        ]
        summary = next(iter(read_jsonl(tmp_path / "trace.jsonl")))
        assert (
            summary["prompt_tokens"] == summary["completion_tokens"] == 0
        )  # Summary defaults; full-record usage remains unknown.
    assert check_full_trace(full)["status"] == "PASS"


def test_interrupted_stream_records_actual_prefix_and_only_outgoing_safe_error(
    monkeypatch, tmp_path
):
    full = tmp_path / "full.jsonl.gz"
    partial = (
        b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
    )

    class Broken(httpx.AsyncByteStream):

        async def __aiter__(self):
            yield partial
            raise httpx.ReadError("PRIVATE PROVIDER FAILURE")

        async def aclose(self):
            pass

    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                runtime=RuntimeSettings(full_trace_path=str(full))
            ),
            base_url="http://up/v1",
            default_mode="passthrough",
            audit_dir=str(tmp_path / "wire"),
        ),
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, stream=Broken())
        ),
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
                json=dict(request_body("openai"), stream=True),
            )
            assert (
                response.content.startswith(partial)
                and b"Model provider stream interrupted" in response.content
            )
            assert b"PRIVATE" not in response.content
            return response.content

    outgoing = asyncio.run(scenario())
    raw = next(iter(read_jsonl(full)))["upstream_raws"][0]
    assert base64.b64decode(raw["provider_sse_decoded_bytes_base64"]) == partial
    assert base64.b64decode(raw["harness_sse_decoded_bytes_base64"]) == outgoing
    assert (
        "Model provider stream interrupted"
        not in base64.b64decode(
            raw["provider_sse_decoded_bytes_base64"]
        ).decode()
    )
    assert raw["provider_eof"] is False and raw["done_observed"] is False
    assert (
        raw["usage"] is None
        and raw["error"] == "Model provider stream interrupted"
    )
    assert (
        raw["provider_wire_capture"]["error"] == "Response stream interrupted"
    )


def test_http_error_full_record_preserves_actual_error_and_safe_outgoing_json(
    monkeypatch, tmp_path
):
    full = tmp_path / "full.jsonl.gz"
    actual = b'{"error":{"message":"PRIVATE SOURCE ERROR"}}'
    app = create_app(
        GatewayConfig(
            context_settings=ContextSettings(
                runtime=RuntimeSettings(full_trace_path=str(full))
            ),
            base_url="http://up/v1",
            default_mode="passthrough",
            audit_dir=str(tmp_path / "wire"),
        ),
        transport=httpx.MockTransport(
            lambda req: httpx.Response(429, content=actual)
        ),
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
                json=dict(request_body("openai"), stream=True),
            )
            assert (
                response.status_code == 429
                and b"PRIVATE" not in response.content
            )
            return response.content

    outgoing = asyncio.run(scenario())
    raw = next(iter(read_jsonl(full)))["upstream_raws"][0]
    assert (
        raw["record_kind"] == "captured-http-error"
        and raw["provider_status"] == 429
    )
    assert raw["choices"] == [] and raw["usage"] is None
    assert base64.b64decode(raw["provider_sse_decoded_bytes_base64"]) == actual
    assert base64.b64decode(raw["harness_sse_decoded_bytes_base64"]) == outgoing


def test_disconnected_native_stream_still_has_partial_full_record(
    monkeypatch, tmp_path
):
    from tests.test_gateway_native import _scope

    full = tmp_path / "full.jsonl.gz"
    partial = b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\ndata: {"unfinished":'

    async def scenario():
        delivered, closed = asyncio.Event(), asyncio.Event()

        class Slow(httpx.AsyncByteStream):

            async def __aiter__(self):
                yield partial
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        app = create_app(
            GatewayConfig(
                context_settings=ContextSettings(
                    runtime=RuntimeSettings(full_trace_path=str(full))
                ),
                base_url="http://up/v1",
                default_mode="passthrough",
                audit_dir=str(tmp_path / "wire"),
            ),
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, stream=Slow())
            ),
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
            if message["type"] == "http.response.body" and message.get("body"):
                delivered.set()

        async with app.router.lifespan_context(app):
            task = asyncio.create_task(
                app(_scope("/v1/chat/completions"), incoming.get, send)
            )
            await asyncio.wait_for(delivered.wait(), 3)
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(task, 3)
            assert closed.is_set() and not app.state.store._by_prefix

    asyncio.run(scenario())
    records = list(read_jsonl(full))
    assert len(records) == 1
    raw = records[0]["upstream_raws"][0]
    assert base64.b64decode(raw["provider_sse_decoded_bytes_base64"]) == partial
    assert base64.b64decode(raw["harness_sse_decoded_bytes_base64"]) == partial
    assert not raw["done_observed"] and not raw["provider_eof"]
    assert raw["error"] == "CancelledError" and raw["usage"] is None
    assert raw["assembled_message"]["content"] == "partial"
    assert (
        raw["provider_wire_capture"]["error"] == "Response stream interrupted"
    )
