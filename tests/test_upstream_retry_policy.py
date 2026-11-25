"""Buffered OpenAI retry boundaries, recording, and client ownership."""

import asyncio
import json

import httpx
import pytest

from self_context.engine.proxy.settings import RuntimeSettings
from self_context.engine.proxy.upstream import UpstreamError
from self_context.providers import OpenAIBackend, WireTrace
from tests.protocol_builders import openai_reply


@pytest.fixture
def make_backend(tmp_path):
    def create(handler, retries=2):
        return OpenAIBackend(
            base_url="http://up/v1",
            api_key="SECRET",
            model="configured",
            runtime=RuntimeSettings(
                upstream_retries=retries, upstream_priority="low"
            ),
            extra={"seed": 7},
            transport=httpx.MockTransport(handler),
            trace=WireTrace(tmp_path),
        )

    return create


@pytest.fixture
def delays(monkeypatch):
    recorded = []

    async def sleep(delay):
        recorded.append(delay)

    monkeypatch.setattr("asyncio.sleep", sleep)
    return recorded


async def invoke(backend, method):
    if method == "raw":
        return await backend.raw({"model": "raw", "messages": [], "seed": 9})
    return await backend.chat(
        [],
        model="chat",
        max_tokens=13,
        temperature=0,
        stop=["END"],
        extra={"seed": 9},
        tools=[{"type": "function"}],
        tool_choice="auto",
    )


def wire_rows(tmp_path):
    return [
        json.loads(line)
        for line in (tmp_path / "provider-wire.jsonl").read_text().splitlines()
    ]


@pytest.mark.parametrize("method", ["raw", "chat"])
@pytest.mark.parametrize("status", [429, 500, 503])
def test_retry_success_records_every_attempt_and_preserves_request(
    method, status, make_backend, delays, tmp_path
):
    requests = []

    def serve(request):
        requests.append(request)
        if len(requests) < 3:
            return httpx.Response(status, text="retry")
        return httpx.Response(200, json=openai_reply())

    async def scenario():
        backend = make_backend(serve)
        client = backend.upstream._client
        try:
            result = await invoke(backend, method)
            if method == "raw":
                assert result == (200, openai_reply())
            else:
                assert result.raw == openai_reply()
                assert result.request_body == json.loads(requests[-1].content)
            assert backend.upstream._client is client
            assert not client.is_closed
        finally:
            await backend.aclose()
        assert client.is_closed

    asyncio.run(scenario())
    assert delays == [1, 2]
    assert len(requests) == 3
    assert len({request.content for request in requests}) == 1
    body = json.loads(requests[0].content)
    expected = {"model": method, "messages": [], "seed": 9}
    if method == "chat":
        expected.update(
            max_tokens=13,
            temperature=0,
            stop=["END"],
            tools=[{"type": "function"}],
            tool_choice="auto",
        )
    assert body == expected
    assert all(
        request.headers["authorization"] == "Bearer SECRET"
        for request in requests
    )
    assert all(
        request.headers["x-router-priority"] == "low" for request in requests
    )
    assert all(
        request.headers["content-type"] == "application/json"
        for request in requests
    )
    assert all(
        str(request.url) == "http://up/v1/chat/completions"
        for request in requests
    )
    rows = wire_rows(tmp_path)
    assert [row["status"] for row in rows] == [status, status, 200]
    assert all(json.loads(row["request"]) == expected for row in rows)
    assert "SECRET" not in (tmp_path / "provider-wire.jsonl").read_text()


@pytest.mark.parametrize("method", ["raw", "chat"])
@pytest.mark.parametrize("status", [400, 429, 503])
@pytest.mark.parametrize("retries", [0, 2])
def test_final_status_remains_a_caller_boundary(
    method, status, retries, make_backend, delays, tmp_path
):
    text = "rejected " + "x" * 500

    async def scenario():
        backend = make_backend(
            lambda request: httpx.Response(status, text=text), retries=retries
        )
        try:
            if method == "raw":
                assert await invoke(backend, method) == (status, text)
            else:
                with pytest.raises(UpstreamError) as caught:
                    await invoke(backend, method)
                assert str(caught.value) == f"upstream {status}: {text[:400]}"
                if status == 400:
                    assert caught.value.request_body["max_tokens"] == 13
                else:
                    assert not hasattr(caught.value, "request_body")
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    expected_attempts = 1 if status == 400 else retries + 1
    assert len(wire_rows(tmp_path)) == expected_attempts
    assert delays == [2**attempt for attempt in range(expected_attempts - 1)]


@pytest.mark.parametrize("method", ["raw", "chat"])
@pytest.mark.parametrize("error_type", [httpx.ConnectError, RuntimeError])
def test_transport_failures_keep_broad_retry_policy_and_cause(
    method, error_type, make_backend, delays, tmp_path
):
    failure = error_type("broken transport")

    def serve(request):
        raise failure

    async def scenario():
        backend = make_backend(serve, retries=8)
        try:
            with pytest.raises(UpstreamError) as caught:
                await invoke(backend, method)
            assert (
                str(caught.value) == f"{error_type.__name__}: broken transport"
            )
            assert caught.value.__cause__ is failure
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60]
    assert len(wire_rows(tmp_path)) == 9
    assert all(
        row["error"] == error_type.__name__ for row in wire_rows(tmp_path)
    )


@pytest.mark.parametrize("method", ["raw", "chat"])
def test_transport_error_then_transient_response_then_success(
    method, make_backend, delays, tmp_path
):
    calls = []

    def serve(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadError("interrupted")
        if len(calls) == 2:
            return httpx.Response(429, text="busy")
        return httpx.Response(200, json=openai_reply())

    async def scenario():
        backend = make_backend(serve)
        try:
            await invoke(backend, method)
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    assert delays == [1, 2]
    rows = wire_rows(tmp_path)
    assert rows[0]["error"] == "ReadError"
    assert [row.get("status") for row in rows] == [None, 429, 200]


@pytest.mark.parametrize("method", ["raw", "chat"])
@pytest.mark.parametrize("stage", ["post", "backoff"])
def test_cancellation_propagates_without_another_attempt(
    method, stage, make_backend, monkeypatch, tmp_path
):
    cancellation = asyncio.CancelledError("cancelled")

    def serve(request):
        if stage == "post":
            raise cancellation
        return httpx.Response(503, text="busy")

    async def cancel_sleep(delay):
        raise cancellation

    monkeypatch.setattr("asyncio.sleep", cancel_sleep)

    async def scenario():
        backend = make_backend(serve)
        try:
            with pytest.raises(asyncio.CancelledError) as caught:
                await invoke(backend, method)
            assert caught.value is cancellation
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    assert len(wire_rows(tmp_path)) == 1


@pytest.mark.parametrize("method", ["raw", "chat"])
def test_success_json_parsing_is_not_retried(
    method, make_backend, delays, tmp_path
):
    async def scenario():
        backend = make_backend(
            lambda request: httpx.Response(200, text="not JSON")
        )
        try:
            if method == "raw":
                assert await invoke(backend, method) == (200, "not JSON")
            else:
                with pytest.raises(ValueError):
                    await invoke(backend, method)
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    assert len(wire_rows(tmp_path)) == 1
    assert not delays


@pytest.mark.parametrize("status", [429, 503])
def test_stream_raw_keeps_single_attempt(
    status, make_backend, delays, tmp_path
):
    async def scenario():
        backend = make_backend(
            lambda request: httpx.Response(status, text="busy")
        )
        try:
            async with backend.stream_raw({"stream": True}) as response:
                assert response.status_code == status
                assert await response.aread() == b"busy"
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    assert len(wire_rows(tmp_path)) == 1
    assert not delays


@pytest.mark.parametrize("method", ["raw", "chat"])
def test_header_evaluation_keeps_existing_caller_timing(
    method, make_backend, delays, monkeypatch
):
    calls = []

    def serve(request):
        calls.append(request)
        return httpx.Response(
            503 if len(calls) == 1 else 200, json=openai_reply()
        )

    async def scenario():
        backend = make_backend(serve)
        headers = []

        def next_headers():
            headers.append(1)
            return {"x-attempt": str(len(headers))}

        monkeypatch.setattr(backend.upstream, "_headers", next_headers)
        try:
            await invoke(backend, method)
        finally:
            await backend.aclose()

    asyncio.run(scenario())
    assert [request.headers["x-attempt"] for request in calls] == (
        ["1", "2"] if method == "raw" else ["1", "1"]
    )
    assert delays == [1]
