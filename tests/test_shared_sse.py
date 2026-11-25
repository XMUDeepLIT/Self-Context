"""Shared framing, choice assembly, and mutable-capture cache contracts."""

# Tests exercise shared stream framing and factory-owned gateway state.
# pylint: disable=protected-access

import asyncio
import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from self_context.engine.proxy.adapters import parse_openai_request
from self_context.engine.proxy.sse import assemble_sse
from self_context.gateway import GatewayConfig, create_app
from self_context.providers import sse, stream_record
from self_context.providers.checkpoint import SessionCheckpoint
from self_context.providers.stream_record import StreamEvidence

OPENAI = {
    "id": "id-café",
    "created": 17,
    "model": "model",
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": "é" * 321,
                "reasoning_content": "think",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{ "a": "é" }',
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 0, "completion_tokens": 3},
    "self_context_stop": {"reason": "budget"},
}
ANTHROPIC = {
    "id": "id-café",
    "type": "message",
    "role": "assistant",
    "model": "model",
    "content": [
        {"type": "text", "text": "é" * 321},
        {
            "type": "tool_use",
            "id": "call-1",
            "name": "lookup",
            "input": {"a": "é" * 321},
        },
    ],
    "stop_reason": "tool_use",
    "stop_sequence": "END",
    "usage": {
        "input_tokens": 0,
        "output_tokens": 3,
        "cache_read_input_tokens": 7,
    },
}


async def collect(iterator):
    return "".join([value async for value in iterator])


def frame(value):
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()


# Digests captured from the pre-refactor encoders, not from the shared encoder.
@pytest.mark.parametrize(
    "wire,expected",
    [
        (
            "openai",
            "034e4d0bbf8522cffd5765f8504fba5dcf0940c294c662abab8be00515c5d3eb",
        ),
        (
            "anthropic",
            "2c475d8b38bbafec49f1a7b7b64d4990e7025050e4c54042efcce65d5cc2579f",
        ),
    ],
)
def test_buffered_wire_bytes_match_original_encoders(wire, expected):
    payload = OPENAI if wire == "openai" else ANTHROPIC
    encoder = sse.openai_stream if wire == "openai" else sse.anthropic_stream
    kwargs = {}
    if wire == "openai":
        kwargs["include_usage"] = True
    actual = asyncio.run(collect(encoder(payload, **kwargs)))
    assert hashlib.sha256(actual.encode()).hexdigest() == expected


def test_native_metadata_thinking_signatures_and_opaque_blocks_survive():
    payload = deepcopy(ANTHROPIC)
    blocks = [
        {
            "type": "thinking",
            "thinking": "思考",
            "signature": "opaque-sig",
            "extra": [1],
        },
        {"type": "redacted_thinking", "data": "opaque-data"},
        {"type": "future", "blob": {"x": 3}},
    ]
    payload["content"] = blocks
    raw = asyncio.run(collect(sse.anthropic_stream(payload)))
    events = [
        json.loads(line[6:])
        for line in raw.splitlines()
        if line.startswith("data: ")
    ]
    starts = [
        e["content_block"] for e in events if e["type"] == "content_block_start"
    ]
    assert starts[0] == dict(blocks[0], thinking="", signature="")
    assert starts[1:] == blocks[1:]
    deltas = [e["delta"] for e in events if e["type"] == "content_block_delta"]
    assert deltas == [
        {"type": "thinking_delta", "thinking": "思考"},
        {"type": "signature_delta", "signature": "opaque-sig"},
    ]
    assert events[-2]["usage"] == payload["usage"]
    assert events[-2]["delta"]["stop_sequence"] == "END"


@pytest.mark.parametrize(
    "usage", [None, {}, {"prompt_tokens": 0, "completion_tokens": 0}]
)
def test_parser_preserves_usage_presence_and_assembles_only_choice_zero(usage):
    event = {
        "choices": [
            {
                "index": 1,
                "delta": {
                    "content": "wrong",
                    "tool_calls": [{"function": {"name": "wrong"}}],
                },
            },
            {
                "index": 0,
                "delta": {"content": "café", "reasoning_content": "reason"},
            },
        ]
    }
    if usage is not None:
        event["usage"] = usage
    raw = (
        frame(event).replace(b"\n", b"\r\n")
        + b'data: {"error":{"type":"api_error"}}\r\n\r\n'
    )
    raw += b"data: [DONE]\r\n\r\n" + frame(
        {"choices": [{"delta": {"content": "tail"}}]}
    ).rstrip(b"\n")
    parsed = assemble_sse(raw)
    assert parsed["message"]["content"] == "café"
    assert parsed["message"]["reasoning_content"] == "reason"
    assert parsed["message"]["tool_calls"] is None
    assert len(parsed["choices"]) == 2
    assert parsed["usage"] == usage
    assert parsed["done_observed"] is True
    assert parsed["error_events"] == [{"type": "api_error"}]


def test_parser_multiline_data_complete_frames_and_bad_tails():
    raw = (
        b'data: {"choices":\ndata: [{"delta":{"content":"ok"}}]}\n\n'
        b'data: nope\n\ndata: {"choices":[]}'
    )
    assert assemble_sse(raw)["message"]["content"] == "ok"
    assert len(assemble_sse(raw)["events"]) == 1


def test_evidence_result_reuses_parse_and_invalidates_on_byte_changes(
    monkeypatch,
):
    original = stream_record.assemble_sse
    calls = []

    def counted(data):
        calls.append(data)
        return original(data)

    monkeypatch.setattr(stream_record, "assemble_sse", counted)
    wire = frame({"choices": [{"delta": {"content": "café"}}]})
    evidence = StreamEvidence({}, b"{}", provider_chunks=[wire[:-3], wire[-3:]])
    req = parse_openai_request(
        {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
    )
    req.mode = "passthrough"
    result = evidence.result(req, SimpleNamespace(session_id="sid"), "new")
    assert result.reply.text == "café"
    assert result.upstream_raws[0] is result.reply.raw
    evidence.raw()["assembled_message"]["content"] = "mutation"
    assert evidence.reply().text == "café"
    assert len(calls) == 1
    # Same bytes with different chunk boundaries do not trigger a parse.
    evidence.provider_chunks[:] = [wire]
    evidence.raw()
    assert len(calls) == 1
    evidence.provider_chunks.append(
        frame({"choices": [{"delta": {"content": "!"}}]})
    )
    assert evidence.reply().text == "café!"
    evidence.provider_chunks[:] = [
        frame({"choices": [{"delta": {"content": "other"}}]})
    ]
    assert evidence.reply().text == "other"
    assert len(calls) == 3


def test_gateway_relay_preserves_provider_bytes(tmp_path):
    wire = (
        frame({"choices": [{"index": 0, "delta": {"content": "café"}}]})
        + b"data: [DONE]\n\n"
    )
    requests = []

    def provider(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, content=wire, headers={"content-type": "text/event-stream"}
        )

    app = create_app(
        GatewayConfig(
            model="real-model",
            default_mode="passthrough",
            trace_path=str(tmp_path / "trace.jsonl"),
        ),
        transport=httpx.MockTransport(provider),
    )

    async def scenario():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "m",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert response.content == wire
            assert len(app.state.store.active_sessions()) == 1

    asyncio.run(scenario())
    assert requests[0]["model"] == "real-model"


def test_gateway_checkpoint_owns_runtime_store(tmp_path):
    app = create_app(
        GatewayConfig(session_file=str(tmp_path / "sessions.pkl")),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={})
        ),
    )
    checkpoint = app.state.checkpoint
    assert isinstance(checkpoint, SessionCheckpoint)
    assert checkpoint.store is app.state.store

    async def scenario():
        async with app.router.lifespan_context(app):
            assert checkpoint.is_owner()
        assert checkpoint.task is None
        assert checkpoint.saved == 1

    asyncio.run(scenario())
    assert (tmp_path / "sessions.pkl").exists()
