"""Actor transport journals: in-process ASGI + MockHTTP only, no models/VMs."""

import asyncio
import base64
import gzip
import json

import httpx
import pytest
import uvicorn

from self_context.execution import judge_transport, recording, servers
from self_context.execution.transport_trace import WireTrace
from self_context.experiments import Experiment

RAW = b'{"model":"unchanged", "messages":[{"role":"system","content":"keep role"}],"stream":true,"temperature":0.6,"top_p":0.95,"max_tokens":32768,"tools":[]}'
ANSWER = b'{"choices":[{"message":{"content":"actual mock answer"}}],"usage":{"prompt_tokens":9,"completion_tokens":4}}'


def app_for(monkeypatch, path, upstream):
    real_client = httpx.AsyncClient
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setenv("MODEL_API_KEY", "host-provider-secret")
    monkeypatch.setenv("GATEWAY_API_KEY", "ingress-secret")
    monkeypatch.delenv("SELF_CONTEXT_TRANSPORT_ROLE", raising=False)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(upstream), **kw),
    )
    servers.forward_server(
        "http://mock.invalid/v1", 19873, path, host="0.0.0.0"
    )
    return real_client, apps[0]


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def assert_no_header_secrets(path):
    text = path.read_text()
    assert "host-provider-secret" not in text and "ingress-secret" not in text
    assert all(
        not any("header" in key.lower() for key in row) for row in lines(path)
    )


def test_actor_request_is_persisted_before_blocked_http_and_cancellation(
    tmp_path, monkeypatch
):
    path = tmp_path / "transport.full.jsonl"

    async def run():
        entered = asyncio.Event()

        async def upstream(request):
            rows = lines(path)
            assert len(rows) == 1 and rows[0]["phase"] == "request"
            assert (
                base64.b64decode(rows[0]["request_bytes_b64"])
                == request.content
                == RAW
            )
            assert (
                request.headers["authorization"]
                == "Bearer host-provider-secret"
            )
            assert "x-api-key" not in request.headers
            assert request.headers["x-session-id"] == "unchanged-session"
            assert request.headers["x-custom"] == "forward-unchanged"
            entered.set()
            await asyncio.Event().wait()

        real_client, app = app_for(monkeypatch, path, upstream)
        async with real_client(
            transport=httpx.ASGITransport(app=app),
            base_url="http://actor.local",
        ) as client:
            task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    content=RAW,
                    headers={
                        "Authorization": "Bearer ingress-secret",
                        "x-api-key": "ingress-secret",
                        "x-session-id": "unchanged-session",
                        "x-custom": "forward-unchanged",
                    },
                )
            )
            await asyncio.wait_for(entered.wait(), 3)
            summary = recording.transport_summary(path)
            assert summary["calls"] == summary["pending_requests"] == 1
            assert summary["complete_http_responses"] == 0
            assert summary["usage_availability"] == "unknown"
            with pytest.raises(ValueError, match="unknown response"):
                recording.validate_transport(path)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        rows = lines(path)
        assert [row["phase"] for row in rows] == ["request", "error"]
        assert rows[-1]["error"] == {
            "type": "CancelledError",
            "complete_response_received": False,
        }
        summary = recording.transport_summary(path)
        assert summary["calls"] == summary["error_events"] == 1
        assert (
            summary["state"] == "recorded_errors"
            and not summary["response_capture_complete"]
        )
        assert summary["usage_availability"] == "unknown"
        assert judge_transport.summary(path)["requests"] == 1
        assert judge_transport.summary(path)["prompt_tokens"] is None
        assert recording.validate_transport(path) == 1
        assert_no_header_secrets(path)

    asyncio.run(run())


@pytest.mark.parametrize("interrupt", [False, True])
def test_gzip_body_keeps_decoded_semantics_and_actual_wire_bytes(
    tmp_path, monkeypatch, interrupt
):
    path = tmp_path / "transport.full.jsonl"
    compressed = gzip.compress(ANSWER)
    received = compressed[:25] if interrupt else compressed

    class Body(httpx.AsyncByteStream):

        async def __aiter__(self):
            yield received
            if interrupt:
                raise httpx.ReadError(
                    "private host-provider-secret failure detail"
                )

    async def upstream(request):
        assert request.content == RAW
        assert lines(path)[0]["phase"] == "request"
        return httpx.Response(
            200,
            headers={
                "content-encoding": "gzip",
                "content-type": "application/json",
            },
            stream=Body(),
        )

    async def run():
        real_client, app = app_for(monkeypatch, path, upstream)
        async with real_client(
            transport=httpx.ASGITransport(app=app),
            base_url="http://actor.local",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                content=RAW,
                headers={"Authorization": "Bearer ingress-secret"},
            )
        assert response.status_code == (502 if interrupt else 200)
        row = lines(path)[-1]
        assert base64.b64decode(row["response_wire_bytes_b64"]) == received
        assert len({row["call_id"] for row in lines(path)}) == 1
        assert recording.validate_transport(path) == 1
        report = recording.transport_summary(path)
        judge = judge_transport.summary(path)
        assert report["calls"] == judge["requests"] == 1
        if interrupt:
            assert row["phase"] == "error" and row["status"] == 200
            assert report["partial_responses"] == report["error_events"] == 1
            assert report["complete_json_responses"] == 0
            assert report["usage_availability"] == "unknown"
            assert (
                judge["prompt_tokens"] is None
                and judge["completion_tokens"] is None
            )
        else:
            assert response.content == ANSWER
            assert base64.b64decode(row["response_bytes_b64"]) == ANSWER
            assert (
                report["request_events"]
                == report["response_events"]
                == report["complete_http_responses"]
                == 1
            )
            assert report["usage_availability"] == "complete"
            assert (
                judge["prompt_tokens"] == 9 and judge["completion_tokens"] == 4
            )
        assert_no_header_secrets(path)

    asyncio.run(run())


def test_sse_body_and_caller_stream_parameter_are_not_rewritten(
    tmp_path, monkeypatch
):
    path = tmp_path / "transport.full.jsonl"
    body = b'data: {"choices":[{"delta":{"content":"streamed"}}]}\n\ndata: [DONE]\n\n'

    class Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            yield body[:11]
            yield body[11:]

    async def upstream(request):
        assert (
            request.content == RAW
            and json.loads(request.content)["stream"] is True
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Stream()
        )

    async def run():
        real_client, app = app_for(monkeypatch, path, upstream)
        async with real_client(
            transport=httpx.ASGITransport(app=app),
            base_url="http://actor.local",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                content=RAW,
                headers={"Authorization": "Bearer ingress-secret"},
            )
        assert response.content == body
        assert response.headers["content-type"].startswith("text/event-stream")
        assert recording.validate_transport(path) == 1
        report = recording.transport_summary(path)
        assert (
            report["complete_http_responses"] == 1
            and report["complete_json_responses"] == 0
        )
        assert report["usage_availability"] == "unknown"

    asyncio.run(run())


def test_legacy_response_only_and_gzip_archives_remain_readable(tmp_path):
    path = tmp_path / "legacy.jsonl"
    row = {"request": {"messages": []}, "response": {"choices": []}}
    path.write_text(json.dumps(row) + "\n")
    assert recording.validate_transport(path) == 1
    assert recording.transport_summary(path)["usage_availability"] == "unknown"
    compressed = tmp_path / "legacy.jsonl.gz"
    with gzip.open(compressed, "wt") as handle:
        handle.write(json.dumps(row) + "\n")
    assert recording.validate_transport(compressed) == 1


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate-request",
        "duplicate-response",
        "different-request",
        "different-endpoint",
        "bad-raw",
    ],
)
def test_pairs_are_strict_and_not_silently_double_counted(tmp_path, damage):
    path = tmp_path / "wire.jsonl"
    trace = WireTrace(path, journal=True)

    async def write():
        row = await trace.begin(RAW, "chat/completions")
        await trace.finish(row, ANSWER, 200)

    asyncio.run(write())
    rows = lines(path)
    if damage == "duplicate-request":
        rows.insert(1, rows[0])
    elif damage == "duplicate-response":
        rows.append(rows[-1])
    elif damage == "different-request":
        rows[-1]["request_bytes_b64"] = base64.b64encode(
            b'{"messages":[]}'
        ).decode()
        rows[-1]["request"] = {"messages": []}
    elif damage == "different-endpoint":
        rows[-1]["endpoint"] = "different"
    else:
        rows[0]["request_bytes_b64"] = "not base64"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError):
        recording.validate_transport(path)


def native_spell(output, *, exception):
    from self_context.engine.proxy.native_history import HISTORY_SCHEMA

    (output / "run.json").write_text(
        json.dumps(
            {
                "model": "qwen38",
                "benchmark": "tb21",
                "method": "spell",
                "seed": 0,
                "history_schema": HISTORY_SCHEMA,
            }
        )
    )
    trial = output / "native/run/task__trial"
    agent = trial / "agent"
    (agent / "spell-trace").mkdir(parents=True)
    (trial / "verifier").mkdir()
    (trial / "result.json").write_text(
        json.dumps(
            {
                "task_name": "task",
                "verifier_result": {"rewards": {"reward": 0}},
                "exception_info": {"exception_type": exception}
                if exception
                else None,
            }
        )
    )
    (agent / "spell-request.json").write_text('{"task":"offline fixture"}')
    (agent / "spell-response.json").write_text(
        '{"messages":[{"role":"assistant","content":"retained"}]}'
    )
    (agent / "spell-trace/trace.edn").write_text(
        "[{:kind :request :messages []}]"
    )
    (agent / "spell-trace/program.spl").write_text(
        '(println "offline fixture")'
    )
    return agent


@pytest.mark.parametrize(
    "exception",
    [None, "AgentTimeoutError", "BudgetExceededError", "UnexpectedError"],
)
def test_pending_requires_owned_interruption_and_full_original_native_artifacts(
    tmp_path, exception
):
    native_spell(tmp_path, exception=exception)
    trace = WireTrace(tmp_path / "transport.full.jsonl", journal=True)
    asyncio.run(trace.begin(RAW, "chat/completions"))
    experiment = Experiment("qwen38", "tb21", "spell", 0)
    if exception in {"AgentTimeoutError", "BudgetExceededError"}:
        report = recording.validate(experiment, tmp_path)
        assert report["recording_state"] == "pending_unknown_response"
        transport = report["transport"]
        assert transport["calls"] == transport["pending_requests"] == 1
        assert (
            transport["complete_http_responses"] == 0
            and not transport["response_capture_complete"]
        )
        assert (
            transport["usage_availability"] == "unknown"
            and "pending_context" in transport
        )
    else:
        with pytest.raises(ValueError, match="unknown response"):
            recording.validate(experiment, tmp_path)


def test_pending_does_not_relax_lost_native_spell_trace_checks(tmp_path):
    agent = native_spell(tmp_path, exception="AgentTimeoutError")
    (agent / "spell-trace/trace.edn").unlink()
    trace = WireTrace(tmp_path / "transport.full.jsonl", journal=True)
    asyncio.run(trace.begin(RAW, "chat/completions"))
    with pytest.raises(ValueError, match="native trajectory artifact"):
        recording.validate(Experiment("qwen38", "tb21", "spell", 0), tmp_path)


def test_recorded_error_json_is_not_a_completed_response_or_final_usage(
    tmp_path,
):
    path = tmp_path / "wire.jsonl"
    trace = WireTrace(path, journal=True)

    async def write():
        row = await trace.begin(RAW, "chat/completions")
        await trace.failure(
            row, httpx.ReadError("private failure"), ANSWER, 200
        )

    asyncio.run(write())
    report = recording.transport_summary(path)
    assert report["calls"] == report["error_events"] == 1
    assert (
        report["complete_http_responses"]
        == report["complete_json_responses"]
        == 0
    )
    assert report["usage_availability"] == "unknown"
    assert (
        report["state"] == "recorded_errors"
        and not report["response_capture_complete"]
    )
    assert "private failure" not in path.read_text()


def test_http_error_and_retry_are_two_calls_not_four_events(tmp_path):
    path = tmp_path / "wire.jsonl"
    trace = WireTrace(path, journal=True)

    async def write():
        row = await trace.begin(RAW, "chat/completions")
        await trace.finish(row, b"upstream temporarily unavailable", 503)
        row = await trace.begin(RAW, "chat/completions")
        await trace.finish(row, ANSWER, 200)

    asyncio.run(write())
    assert len(lines(path)) == 4
    assert recording.validate_transport(path) == 2
    report = recording.transport_summary(path)
    judge = judge_transport.summary(path)
    assert report["calls"] == judge["requests"] == 2
    assert report["http_error_responses"] == judge["http_error_responses"] == 1
    assert (
        report["state"] == "recorded_errors"
        and report["usage_availability"] == "partial"
    )
    assert judge["prompt_tokens"] is judge["completion_tokens"] is None
