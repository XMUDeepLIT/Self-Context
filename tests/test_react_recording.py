"""Real BCP loop with explicit fake transports, never global HTTPX patches."""

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from self_context.engine.proxy import react_client as client
from self_context.engine.proxy.react_recording import (
    ReactJournal,
    RecordingFailure,
)
from self_context.engine.proxy.settings import (
    ContextSettings,
    ReActSettings,
    use_settings,
)
from self_context.providers.full_journal import REQUEST_CONTEXT
from tests.test_full_journal import assert_body, records

BIG = (
    "Thought: FIRST_SENTINEL "
    + "完整 original text " * 6000
    + ' LAST_SENTINEL\nAction: finish {"answer":"ALPHA"}'
)


def task(index=0):
    return {"task_id": index, "question": f"Q{index}", "answer": "ALPHA"}


def args(tmp_path, concurrency=None):
    return SimpleNamespace(
        max_window=0,
        concurrency=concurrency,
        out=str(tmp_path / "episodes.jsonl"),
        model="mock+self_context",
        proxy="http://fixture/v1",
        max_tokens=1024,
        tools=False,
        router="",
    )


def reply(text=BIG):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        },
        headers={
            "x-self-context-session": "test",
            "x-self-context-match": "strong",
        },
    )


def test_real_loop_65_tasks_fixed60_complete_large_final_history(tmp_path):
    active = peak = 0
    finals = []
    journal = ReactJournal(tmp_path / "recording", on_final=finals.append)

    async def run():
        nonlocal active, peak
        full = asyncio.Event()

        async def handler(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 60:
                full.set()
            await asyncio.wait_for(full.wait(), 10)
            await asyncio.sleep(0.01)
            active -= 1
            return reply()

        return await client.run_all(
            [task(i) for i in range(65)],
            args(tmp_path, 60),
            "self_context",
            observer=journal,
            transport=httpx.MockTransport(handler),
        )

    assert asyncio.run(run()) == 65
    assert peak == 60 and active == 0
    episodes = records(journal.directory / "episodes.full.jsonl.gz")
    assert len(episodes) == len(finals) == 65
    for row in episodes:
        history = row["harness_messages"]
        assert len(history) == 4
        assert history[2]["content"] == BIG
        assert history[-1] == {
            "role": "user",
            "content": "Observation: Submitted: ALPHA",
        }
        assert row["error"] is None and row["attempt_completed"]
        assert row["result"]["pred_answer"] == "ALPHA"
        assert row["body_bytes"] > 64000
        assert_body(
            row,
            json.dumps(
                json.loads(row["body_utf8"]),
                ensure_ascii=False,
                allow_nan=False,
            ).encode(),
        )
    wire = records(journal.directory / "http/upstream.full.jsonl")
    assert len(wire) == 130
    assert len({e["exchange_id"] for e in wire}) == 65
    assert all(e["complete"] for e in wire)
    assert REQUEST_CONTEXT.get() == {}


@pytest.mark.parametrize("tools", [False, True])
def test_last_tool_result_preserved_on_next_http_error(tmp_path, tools):
    journal = ReactJournal(tmp_path / "recording")
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) > 1:
            raise httpx.ConnectError("ERROR" + "x" * 70000, request=request)
        response = reply("Thought: test\nAction: unknown {}")
        if tools:
            response = httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "raw",
                                "tool_calls": [
                                    {
                                        "id": "call1",
                                        "type": "function",
                                        "function": {
                                            "name": "unknown",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return response

    async def run():
        with pytest.raises(client.Lost):
            await client.run_one(
                task(),
                "http://fixture/v1",
                "mock",
                1024,
                tools,
                client.Window(),
                observer=journal,
                transport=httpx.MockTransport(handler),
            )

    asyncio.run(run())
    final = records(journal.directory / "episodes.full.jsonl.gz")[0]
    assert final["harness_messages"] == calls[-1]["messages"]
    assert len(final["harness_messages"]) == 4
    assert "error:" in final["harness_messages"][-1]["content"]
    assert not final["attempt_completed"] and final["error"][
        "exception_type"
    ].endswith("Lost")
    wire = records(journal.directory / "http/upstream.full.jsonl")
    assert len(wire[-1]["exception_message"]) > 70000
    assert wire[-1]["complete"] is False
    events = records(journal.directory / "react.full.jsonl.gz")
    assert any(e["event"] == "tool_action" for e in events)
    assert any(e["event"] == "tool_result" for e in events)


def test_retry_contexts_and_raw_failed_attempts_are_isolated(tmp_path):
    journal = ReactJournal(tmp_path / "recording")

    def handler(request):
        if REQUEST_CONTEXT.get()["attempt"] == 0:
            raise httpx.ConnectError("retry", request=request)
        return reply()

    async def run():
        settings = replace(
            ContextSettings(), react=ReActSettings(max_attempts=2)
        )
        with use_settings(settings):
            return await client.run_all(
                [task()],
                args(tmp_path, 1),
                "self_context",
                observer=journal,
                transport=httpx.MockTransport(handler),
            )

    assert asyncio.run(run()) == 1
    finals = records(journal.directory / "episodes.full.jsonl.gz")
    assert [e["context"]["attempt"] for e in finals] == [0, 1]
    assert finals[0]["error"] and finals[1]["error"] is None
    summary = json.loads((tmp_path / "episodes.jsonl").read_text())
    assert summary["attempts"] == 2
    assert summary["prompt_tokens"] == 10 and summary["completion_tokens"] == 20


def test_cancellation_drains_one_started_tool_and_records_its_result(
    tmp_path, monkeypatch
):
    started, release = threading.Event(), threading.Event()
    original = client.BCPEnv.step
    calls = []

    def slow_step(env, action):
        calls.append(action)
        started.set()
        assert release.wait(5)
        return original(env, action)

    monkeypatch.setattr(client.BCPEnv, "step", slow_step)
    journal = ReactJournal(tmp_path / "recording")

    async def run():
        attempt = asyncio.create_task(
            client.run_one(
                task(),
                "http://fixture/v1",
                "mock",
                1024,
                False,
                client.Window(),
                observer=journal,
                transport=httpx.MockTransport(lambda _: reply()),
            )
        )
        while not started.is_set():
            await asyncio.sleep(0.001)
        attempt.cancel()
        await asyncio.sleep(0.01)
        assert not attempt.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await attempt

    asyncio.run(run())
    assert len(calls) == 1
    final = records(journal.directory / "episodes.full.jsonl.gz")[0]
    assert (
        final["harness_messages"][-1]["content"]
        == "Observation: Submitted: ALPHA"
    )
    assert final["error"]["exception_type"].endswith("CancelledError")


def test_observer_receives_detached_final_history_and_existing_paths_refused(
    tmp_path,
):
    seen = []

    def observer(event):
        seen.append(event)
        if "harness_messages" in event:
            event["harness_messages"].clear()

    async def run():
        return await client.run_one(
            task(),
            "http://fixture/v1",
            "mock",
            1024,
            False,
            client.Window(),
            observer=observer,
            transport=httpx.MockTransport(lambda _: reply()),
        )

    result = asyncio.run(run())
    assert result["pred_answer"] == "ALPHA"
    assert seen[-1]["context"]["task_id"] == 0
    journal = ReactJournal(tmp_path / "recording")
    with pytest.raises(FileExistsError):
        ReactJournal(journal.directory)


def test_recording_failure_aborts_scheduler_instead_of_becoming_task_grade(
    tmp_path,
):
    def broken(event):
        raise OSError("disk full")

    async def run():
        with pytest.raises(RecordingFailure):
            await client.run_all(
                [task()],
                args(tmp_path, 1),
                "self_context",
                observer=broken,
                transport=httpx.MockTransport(lambda _: reply()),
            )

    asyncio.run(run())
    assert not (tmp_path / "episodes.jsonl").exists()


@pytest.mark.parametrize(
    "concurrency,router,max_window",
    [(0, "", 0), (2, "http://router", 0), (2, "", 3)],
)
def test_fixed_concurrency_rejects_ambiguous_controls(
    tmp_path, concurrency, router, max_window
):
    options = args(tmp_path, concurrency)
    options.router, options.max_window = router, max_window
    with pytest.raises(ValueError):
        asyncio.run(client.run_all([], options, "self_context"))


def test_legacy_window_remains_adaptive_without_explicit_cap():
    window = client.Window(60)
    assert window.limit == 1
    fixed = client.FixedWindow(60)
    assert fixed.limit == 60

    async def run():
        fixed.ack(1)
        fixed.loss(1)
        assert fixed.limit == 60

    asyncio.run(run())


def test_readonly_client_validator_checks_final_history_and_bytes(tmp_path):
    from self_context.engine.proxy.react_recording import (
        validate_client_recording,
    )

    journal = ReactJournal(tmp_path / "recording")

    async def run():
        await client.run_one(
            task(),
            "http://fixture/v1",
            "mock",
            1024,
            False,
            client.Window(),
            observer=journal,
            transport=httpx.MockTransport(lambda _: reply()),
        )

    asyncio.run(run())
    report = validate_client_recording(journal.directory)
    assert report["status"] == "PASS", report
    assert report["attempts"] == report["http_attempts"] == 1
    assert report["failed_episode_attempts"] == 0
    path = journal.directory / "http/upstream.full.jsonl"
    rows = records(path)
    rows[0]["body_sha256"] = "invalid"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    assert validate_client_recording(journal.directory)["status"] == "FAIL"


def test_recorded_cli_refuses_existing_summary_before_loading_tasks(
    tmp_path, monkeypatch
):
    output = tmp_path / "episodes.jsonl"
    output.write_text("existing active data")
    monkeypatch.setattr(
        client, "load_tasks", lambda _: pytest.fail("loaded tasks")
    )
    monkeypatch.setattr(
        client.sys,
        "argv",
        [
            "react_client",
            "--model",
            "mock",
            "--out",
            str(output),
            "--record-dir",
            str(tmp_path / "recording"),
        ],
    )
    with pytest.raises(SystemExit):
        client.main()
    assert output.read_text() == "existing active data"
    assert not (tmp_path / "recording").exists()


def test_failed_attempts_can_have_valid_recordings(tmp_path):
    from self_context.engine.proxy.react_recording import (
        validate_client_recording,
    )

    journal = ReactJournal(tmp_path / "recording")

    def handler(request):
        if REQUEST_CONTEXT.get()["attempt"] == 0:
            raise httpx.ConnectError("retry", request=request)
        return reply()

    async def run():
        with use_settings(
            replace(ContextSettings(), react=ReActSettings(max_attempts=2))
        ):
            await client.run_all(
                [task()],
                args(tmp_path, 1),
                "self_context",
                observer=journal,
                transport=httpx.MockTransport(handler),
            )

    asyncio.run(run())
    report = validate_client_recording(journal.directory)
    assert report["status"] == "PASS", report
    assert report["failed_episode_attempts"] == 1
    assert report["http_attempts"] == 2


def test_failing_recorded_text_tool_keeps_received_assistant(
    tmp_path, monkeypatch
):
    def fail(env, action):
        raise RuntimeError("tool failure")

    monkeypatch.setattr(client.BCPEnv, "step", fail)
    journal = ReactJournal(tmp_path / "recording")

    async def run():
        with pytest.raises(RuntimeError, match="tool failure"):
            await client.run_one(
                task(),
                "http://fixture/v1",
                "mock",
                1024,
                False,
                client.Window(),
                observer=journal,
                transport=httpx.MockTransport(lambda _: reply()),
            )

    asyncio.run(run())
    final = records(journal.directory / "episodes.full.jsonl.gz")[0]
    assert final["harness_messages"][-1] == {
        "role": "assistant",
        "content": BIG,
    }
    assert len(final["harness_messages"]) == 3
    assert final["error"]["exception_type"].endswith("RuntimeError")


@pytest.mark.parametrize("native", [False, True])
def test_validator_consumes_repeated_tool_result_occurrences(tmp_path, native):
    from self_context.engine.proxy.react_recording import (
        validate_client_recording,
    )

    journal = ReactJournal(tmp_path / "recording")
    context = {"model": "mock", "task_id": 0, "attempt": 0}
    journal({"event": "episode_attempt_start", "context": context})
    for i in range(2):
        journal(
            {
                "event": "tool_result",
                "context": context,
                "tool_call_id": f"c{i}" if native else None,
                "observation": "same result",
            }
        )
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    messages.append(
        {"role": "tool", "tool_call_id": "c0", "content": "same result"}
        if native
        else {"role": "user", "content": "Observation: same result"}
    )
    journal(
        {
            "event": "episode_attempt_end",
            "context": context,
            "harness_messages": messages,
            "history_observed": True,
            "error": None,
        }
    )
    # A bodyless failed read is explicitly observed, not a fabricated response.
    journal.wire.event(
        event="http_request_error",
        exchange_id="read",
        complete=False,
        exception_type="ReadError",
        exception_message="failed",
    )
    report = validate_client_recording(journal.directory)
    assert report["status"] == "FAIL"
    assert any("Ordered tool results" in e for e in report["errors"])
    assert not any("Body integrity" in e for e in report["errors"])


def test_validator_accepts_explicit_bodyless_request_read_failure(tmp_path):
    from self_context.engine.proxy.react_recording import (
        validate_client_recording,
    )

    journal = ReactJournal(tmp_path / "recording")
    context = {"model": "mock", "task_id": 0, "attempt": 0}
    journal({"event": "episode_attempt_start", "context": context})
    journal(
        {
            "event": "episode_attempt_end",
            "context": context,
            "harness_messages": [{"role": "user", "content": "task"}],
            "history_observed": True,
            "attempt_completed": False,
            "error": {"exception_type": "ReadError"},
        }
    )
    journal.wire.event(
        event="http_request_error",
        exchange_id="unread",
        complete=False,
        exception_type="ReadError",
        exception_message="request body unread",
    )
    report = validate_client_recording(journal.directory)
    assert report["status"] == "PASS", report
    assert report["http_attempts"] == 0
    assert report["http_request_read_errors"] == 1
