"""Shared framing, choice assembly, and mutable-capture cache contracts."""

# Tests deliberately exercise the legacy module's private compatibility hooks.
# pylint: disable=protected-access

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from self_context.providers import sse, stream_record
from self_context.providers.checkpoint import SessionCheckpoint
from self_context.providers.stream_record import StreamEvidence
from treeflow.proxy import app as legacy_app
from treeflow.proxy.adapters import parse_openai_request
from treeflow.proxy.session import SessionStore
from treeflow.proxy.sse import assemble_sse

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
    "wire,legacy,expected",
    [
        (
            "openai",
            False,
            "034e4d0bbf8522cffd5765f8504fba5dcf0940c294c662abab8be00515c5d3eb",
        ),
        (
            "openai",
            True,
            "d7e48b0c279558e136f69df063f51a01c6e0598fbe63a82a9fd63e1dc7a6e90d",
        ),
        (
            "anthropic",
            False,
            "2c475d8b38bbafec49f1a7b7b64d4990e7025050e4c54042efcce65d5cc2579f",
        ),
        (
            "anthropic",
            True,
            "d48b6732c0ecd8c6214f9769152169c1014da9c4d9b35a8e1b8ef97fe151059f",
        ),
    ],
)
def test_buffered_wire_bytes_match_original_encoders(wire, legacy, expected):
    payload = OPENAI if wire == "openai" else ANTHROPIC
    encoder = sse.openai_stream if wire == "openai" else sse.anthropic_stream
    kwargs = {"legacy": legacy}
    if wire == "openai" and not legacy:
        kwargs["include_usage"] = True
    actual = asyncio.run(collect(encoder(payload, **kwargs)))
    assert hashlib.sha256(actual.encode()).hexdigest() == expected
    if legacy:
        adapter = (
            legacy_app._openai_stream
            if wire == "openai"
            else legacy_app._anthropic_stream
        )
        assert asyncio.run(collect(adapter(payload))) == actual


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


def test_legacy_relay_keeps_runtime_monkeypatches_and_provider_bytes(
    monkeypatch,
):
    wire = (
        frame(
            {
                "choices": [
                    {"index": 1, "delta": {"content": "wrong"}},
                    {"index": 0, "delta": {"content": "café"}},
                ]
            }
        )
        + b"data: [DONE]\n\n"
    )
    store = SessionStore()
    rows = []
    closed = []

    @asynccontextmanager
    async def stream_raw(body):
        assert body["model"] == "real-model"
        response = httpx.Response(200, content=wire)
        try:
            yield response
        finally:
            await response.aclose()
            closed.append(True)

    monkeypatch.setattr(
        legacy_app,
        "UPSTREAM",
        SimpleNamespace(model="real-model", stream_raw=stream_raw),
    )
    monkeypatch.setattr(legacy_app, "STORE", store)
    monkeypatch.setattr(
        legacy_app, "RECORDER", SimpleNamespace(turn=rows.append)
    )
    req = parse_openai_request(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    )
    req.mode = "passthrough"

    async def scenario():
        response = await legacy_app._passthrough_stream(req, req.raw_body)
        return b"".join([chunk async for chunk in response.body_iterator])

    # Pass the native body explicitly, as the route does.
    req.raw_body = {"model": "m"}
    assert asyncio.run(scenario()) == wire
    assert len(rows) == len(closed) == 1
    assert len(store.active_sessions()) == 1


def test_legacy_checkpoint_uses_runtime_store_and_shared_class(
    monkeypatch, tmp_path
):
    store = SessionStore()
    monkeypatch.setattr(legacy_app, "STORE", store)
    monkeypatch.setattr(
        legacy_app, "_SESS_FILE", str(tmp_path / "sessions.pkl")
    )
    # Lifespan resources use the same replaceable globals as requests.
    closed = []

    async def aclose():
        closed.append(True)

    monkeypatch.setattr(legacy_app, "UPSTREAM", SimpleNamespace(aclose=aclose))
    previous = getattr(legacy_app.app.state, "checkpoint", None)

    async def scenario():
        async with legacy_app.app.router.lifespan_context(legacy_app.app):
            checkpoint = legacy_app.app.state.checkpoint
            assert isinstance(checkpoint, SessionCheckpoint)
            assert checkpoint.store is store
            assert checkpoint.is_owner()
        assert checkpoint.task is None
        assert checkpoint.saved == 1

    try:
        asyncio.run(scenario())
    finally:
        legacy_app.app.state.checkpoint = previous
    assert closed == [True]
    assert (tmp_path / "sessions.pkl").exists()
