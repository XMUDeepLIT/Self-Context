"""Lossless journals and ordinary transport/ASGI integration."""

import asyncio
import base64
import gzip
import hashlib
import json
import zlib
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from self_context.providers.full_journal import (
    REQUEST_CONTEXT,
    ASGIArchive,
    FullJournal,
    body_fields,
)
from self_context.providers.trace import RecordingTransport, WireTrace

BIG = ("完整轨迹🙂" * 20000 + "END_SENTINEL_完整").encode("utf-8")


def records(path):
    """Read all gzip members as JSONL records."""
    raw = (
        gzip.decompress(path.read_bytes())
        if path.suffix == ".gz"
        else path.read_bytes()
    )
    return [json.loads(line) for line in raw.splitlines()]


def assert_body(event, body):
    """Check exact bytes, digest, and length, including any tail sentinel."""
    actual = (
        event["body_utf8"].encode("utf-8")
        if "body_utf8" in event
        else base64.b64decode(event["body_base64"])
    )
    assert actual == body
    assert event["body_bytes"] == len(body)
    assert event["body_sha256"] == hashlib.sha256(body).hexdigest()


def test_concurrent_independent_members(tmp_path):
    """Concurrent instances append independent, fully readable gzip members."""
    path = tmp_path / "events.jsonl.gz"
    journals = [FullJournal(path), FullJournal(path)]

    def write(index):
        journals[index % 2].write({"index": index, **body_fields(BIG)})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(24)))
    events = records(path)
    assert sorted(event["index"] for event in events) == list(range(24))
    for event in events:
        assert_body(event, BIG)
        assert isinstance(event["ts"], float)
    remaining = path.read_bytes()
    members = 0
    while remaining:
        decoder = zlib.decompressobj(wbits=31)
        decoded = decoder.decompress(remaining)
        assert decoder.eof
        assert len(decoded.splitlines()) == 1
        assert json.loads(decoded)["body_utf8"].endswith("END_SENTINEL_完整")
        remaining = decoder.unused_data
        members += 1
    assert members == 24


def test_plain_binary_and_fail_closed(tmp_path):
    """Binary storage is lossless; serialization and I/O errors propagate."""
    path = tmp_path / "events.jsonl"
    journal = FullJournal(path, auto_ts=False)
    journal.write(body_fields(b"\xff\x00\xfe"))
    event = records(path)[0]
    assert "ts" not in event
    assert "body_utf8" not in event
    assert_body(event, b"\xff\x00\xfe")
    with pytest.raises(TypeError):
        journal.write({"bad": object()})
    with pytest.raises(OSError):
        FullJournal(tmp_path / "missing" / "events.gz").write({})


@pytest.mark.parametrize("failure", ["return", "raise", "send"])
def test_asgi_incomplete_and_context_reset(tmp_path, failure):
    """Partial bodies and exceptions are archived without completion claims."""
    path = tmp_path / "partial.gz"
    journal = FullJournal(path)

    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200})
        await send(
            {"type": "http.response.body", "body": BIG, "more_body": True}
        )
        if failure == "raise":
            raise ValueError("完整异常" + "Z" * 70000)

    async def run():
        async def receive():
            return {"type": "http.request", "body": BIG, "more_body": True}

        async def send(message):
            if failure == "send" and message["type"] == "http.response.body":
                raise OSError("send failed")

        archive = ASGIArchive(app, journal)
        if failure == "return":
            await archive({"type": "http"}, receive, send)
        else:
            with pytest.raises((ValueError, OSError)):
                await archive({"type": "http"}, receive, send)
        assert REQUEST_CONTEXT.get() == {}

    asyncio.run(run())
    events = records(path)
    assert len(events) == 2
    assert all(not event["complete"] for event in events)
    for event in events:
        assert_body(event, BIG)
    if failure != "return":
        assert "exception_traceback" in events[-1]


def test_asgi_journal_failure_resets_context(tmp_path):
    """Archive failures propagate and cannot leak context into later requests."""

    async def app(scope, receive, send):
        return None

    async def run():
        archive = ASGIArchive(app, FullJournal(tmp_path / "missing" / "log.gz"))
        with pytest.raises(OSError):
            await archive({"type": "http"}, None, None)
        assert REQUEST_CONTEXT.get() == {}

    asyncio.run(run())


def test_concurrent_asgi_contexts(tmp_path):
    """Concurrent harness requests cannot cross-link their episode contexts."""
    path = tmp_path / "concurrent.gz"
    journal = FullJournal(path)

    async def app(scope, receive, send):
        episode = REQUEST_CONTEXT.get()["episode"]
        await asyncio.sleep(0)
        assert REQUEST_CONTEXT.get()["episode"] == episode
        await receive()
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": episode.encode()})

    async def request(index):
        async def receive():
            return {"type": "http.request", "body": str(index).encode()}

        async def send(message):
            await asyncio.sleep(0)

        await ASGIArchive(app, journal)(
            {
                "type": "http",
                "headers": [(b"x-self-context-episode", str(index).encode())],
            },
            receive,
            send,
        )
        assert REQUEST_CONTEXT.get() == {}

    async def run():
        await asyncio.gather(*(request(index) for index in range(12)))

    asyncio.run(run())
    events = records(path)
    assert len(events) == 24
    assert len({event["context"]["request_id"] for event in events}) == 12
    for event in events:
        assert event["body_utf8"] == event["context"]["episode"]
        assert event["exchange_id"] == event["context"]["request_id"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_transport_preserves_full_bodies_errors_and_attempts(
    tmp_path, provider
):
    trace = WireTrace(tmp_path)
    calls = []

    def handler(request):
        calls.append(request.url.path)
        assert request.content == BIG
        if request.url.path == "/network":
            raise httpx.ConnectError(
                "network错误" + "x" * 70000, request=request
            )
        return httpx.Response(
            503 if request.url.path == "/error" else 200,
            content=b"\xff\x00" if request.url.path == "/binary" else BIG,
        )

    async def run():
        async with httpx.AsyncClient(
            transport=RecordingTransport(
                httpx.MockTransport(handler), trace, provider
            )
        ) as client:
            for route in ("/ok", "/error", "/binary", "/network", "/network"):
                try:
                    await client.post("https://fake.test" + route, content=BIG)
                except httpx.ConnectError:
                    assert route == "/network"

    token = REQUEST_CONTEXT.set({"request_id": "parent", "episode": "ep-中文"})
    try:
        asyncio.run(run())
    finally:
        REQUEST_CONTEXT.reset(token)
    events = records(tmp_path / "upstream.full.jsonl")
    requests = [event for event in events if event["event"] == "http_request"]
    responses = [event for event in events if event["event"] == "http_response"]
    errors = [event for event in events if event["event"] == "http_exception"]
    assert len(requests) == len(calls) == 5
    assert len({event["exchange_id"] for event in requests}) == 5
    assert [event["status"] for event in responses] == [200, 503, 200]
    for event in requests:
        assert_body(event, BIG)
    for event in responses:
        assert event["complete"]
        assert_body(event, b"\xff\x00" if "body_base64" in event else BIG)
    assert len(errors) == 2
    for event in errors:
        assert len(event["exception_message"]) > 70000
        assert not event["complete"]
    request_ids = {event["exchange_id"] for event in requests}
    assert all(
        event["exchange_id"] in request_ids for event in responses + errors
    )
    assert all(
        event["context"] == {"request_id": "parent", "episode": "ep-中文"}
        for event in events
    )


@pytest.mark.parametrize("close_early", [False, True])
def test_transport_partial_stream_honest_completeness(tmp_path, close_early):
    class Broken(httpx.AsyncByteStream):

        async def __aiter__(self):
            yield BIG
            raise httpx.ReadError("read failed 完整")

    async def run():
        async with (
            httpx.AsyncClient(
                transport=RecordingTransport(
                    httpx.MockTransport(
                        lambda _: httpx.Response(502, stream=Broken())
                    ),
                    WireTrace(tmp_path),
                    "openai",
                )
            ) as client,
            client.stream("GET", "https://fake.test") as response,
        ):
            if close_early:
                iterator = response.aiter_bytes()
                assert await anext(iterator) == BIG
            else:
                with pytest.raises(httpx.ReadError):
                    await response.aread()

    asyncio.run(run())
    events = records(tmp_path / "upstream.full.jsonl")
    assert len(events) == 2
    assert events[-1]["complete"] is False
    assert events[-1]["status"] == 502
    assert_body(events[-1], BIG)
    if not close_early:
        assert events[-1]["exception_message"] == "read failed 完整"


def test_transport_request_write_failure_prevents_send(tmp_path):
    trace = WireTrace(tmp_path)
    (tmp_path / "upstream.full.jsonl").mkdir()
    calls = []

    async def run():
        async with httpx.AsyncClient(
            transport=RecordingTransport(
                httpx.MockTransport(
                    lambda req: calls.append(req) or httpx.Response(200)
                ),
                trace,
                "openai",
            )
        ) as client:
            with pytest.raises(OSError):
                await client.get("https://fake.test")

    asyncio.run(run())
    assert not calls


def test_asgi_and_transport_share_context_and_exclude_auth(tmp_path):
    trace = WireTrace(tmp_path)

    async def app(scope, receive, send):
        await receive()
        async with httpx.AsyncClient(
            transport=RecordingTransport(
                httpx.MockTransport(lambda _: httpx.Response(200, content=BIG)),
                trace,
                "anthropic",
            )
        ) as client:
            await client.post(
                "https://fake.test/up?api_key=SECRET",
                headers={"authorization": "SECRET"},
                content=BIG,
            )
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": BIG})

    async def run():
        async def receive():
            return {"type": "http.request", "body": BIG}

        async def send(message):
            pass

        await ASGIArchive(app, FullJournal(tmp_path / "harness.gz"))(
            {
                "type": "http",
                "path": "/harness",
                "query_string": b"api_key=SECRET",
                "headers": [
                    (b"authorization", b"SECRET"),
                    (b"x-self-context-episode", b"ep-12"),
                ],
            },
            receive,
            send,
        )

    asyncio.run(run())
    events = records(tmp_path / "harness.gz") + records(
        tmp_path / "upstream.full.jsonl"
    )
    assert len(events) == 4
    assert "SECRET" not in str(events)
    assert len({event["context"]["request_id"] for event in events}) == 1
    for event in events:
        assert event["context"]["episode"] == "ep-12"
        assert event["complete"]
        assert_body(event, BIG)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_backend_internal_retries_are_distinct_full_exchanges(
    tmp_path, monkeypatch, provider
):
    from self_context.engine.proxy.settings import RuntimeSettings
    from self_context.providers.openai import OpenAIBackend
    from self_context.providers.transport import HTTPTransport

    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, content=BIG)
        if len(calls) == 2:
            raise httpx.ConnectError("retry me", request=request)
        return httpx.Response(200, json={"ok": True})

    async def no_delay(_):
        pass

    monkeypatch.setattr(asyncio, "sleep", no_delay)

    async def run():
        trace, transport = WireTrace(tmp_path), httpx.MockTransport(handler)
        if provider == "openai":
            backend = OpenAIBackend(
                base_url="https://fake.test/v1",
                model="actor",
                runtime=RuntimeSettings(upstream_retries=2),
                transport=transport,
                trace=trace,
            )
            try:
                assert await backend.raw({"model": "actor"}) == (
                    200,
                    {"ok": True},
                )
            finally:
                await backend.aclose()
        else:
            backend = HTTPTransport(
                base_url="https://fake.test/v1",
                api_key="secret",
                retries=2,
                transport=transport,
                trace=trace,
            )
            try:
                assert await backend.post("messages", {"model": "actor"}) == (
                    200,
                    {"ok": True},
                )
            finally:
                await backend.aclose()

    asyncio.run(run())
    events = records(tmp_path / "upstream.full.jsonl")
    assert len(events) == 6
    assert len({event["exchange_id"] for event in events}) == len(calls) == 3
    assert [event["event"] for event in events] == [
        "http_request",
        "http_response",
        "http_request",
        "http_exception",
        "http_request",
        "http_response",
    ]
    assert_body(events[1], BIG)
    assert events[3]["complete"] is False
    assert "ConnectError" in events[3]["exception_traceback"]
