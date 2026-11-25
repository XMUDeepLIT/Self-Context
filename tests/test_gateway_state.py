"""Original run-owned checkpoint semantics and lossless actual-wire evidence."""

import asyncio
import base64
import gzip
import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from self_context.engine.proxy.session import SessionStore
from self_context.engine.proxy.settings import (
    ContextProfile,
    ContextSettings,
    RuntimeSettings,
)
from self_context.gateway import GatewayConfig, create_app
from self_context.providers.checkpoint import SessionCheckpoint
from self_context.providers.trace import RecordingTransport, WireTrace
from tests.protocol_builders import anthropic_reply, openai_reply, request_body


@pytest.fixture
def active():
    """Configure Self-Context checkpoint behavior without launch environment."""
    return replace(
        ContextSettings.for_profile(ContextProfile.SELF_CONTEXT),
        runtime=RuntimeSettings(model_window=131072, upstream_retries=0),
    )


def test_restart_restores_original_graph_fold_state_and_periodic_writer(
    active, tmp_path
):
    body = request_body("openai", True)
    body["max_tokens"] = 2048
    previous = openai_reply(True)["choices"][0]["message"]
    previous["tool_calls"][0]["id"] = "old_call"
    previous["tool_calls"][0]["function"]["arguments"] = '{"q":"old"}'
    body["messages"] += [
        previous,
        {
            "role": "tool",
            "tool_call_id": "old_call",
            "content": "old evidence " * 100,
        },
    ]
    first_reply = openai_reply(True)
    first_reply["choices"][0]["message"]["content"] = (
        '<graph><node op="add" id="f1" type="finding" parents="g">Evidence retained</node>'
        '<node op="fold" turns="1">Evidence is in f1</node></graph>'
    )
    cfg = GatewayConfig(
        context_settings=active,
        base_url="http://up/v1",
        model="actual",
        default_mode="self_context",
        budget=0,
        trace_path=str(tmp_path / "turns"),
        snapshot_interval=0.01,
    )
    first = create_app(
        cfg,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=first_reply)
        ),
    )
    second_reply = openai_reply()
    second_reply["choices"][0]["message"][
        "content"
    ] = '<graph><node op="unfold" turns="1"/></graph>done'
    second = create_app(
        cfg,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=second_reply)
        ),
    )

    async def scenario():
        async with (
            first.router.lifespan_context(first),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=first),
                base_url="http://local",
            ) as client,
        ):
            response = await client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200, response.text
            sid = response.headers["x-self-context-session"]
            session = first.state.store.get(sid)
            assert (
                session.folded == {1}
                and session.fold_notes[1] == "Evidence is in f1"
            )
            assert session.graph.nodes["f1"].content == "Evidence retained"
            async with asyncio.timeout(3):
                while first.state.checkpoint.saved < 1:
                    await asyncio.sleep(0.005)
            assert (
                first.state.checkpoint.path == tmp_path / "turns.sessions.pkl"
            )
        assert (
            first.state.provider.upstream._client.is_closed
            and first.state.checkpoint.task is None
        )
        async with (
            second.router.lifespan_context(second),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=second),
                base_url="http://local",
            ) as client,
        ):
            assert second.state.store is not first.state.store
            assert second.state.checkpoint.restored == 1
            restored = second.state.store.get(sid)
            assert restored.graph.nodes["f1"].content == "Evidence retained"
            assert (
                restored.folded == {1}
                and restored.fold_notes[1] == "Evidence is in f1"
            )
            assert restored.in_flight == 0 and restored.originals
            assert restored.conversation is None and restored.trace == []
            continued = deepcopy(body)
            continued["messages"] += [
                response.json()["choices"][0]["message"],
                {
                    "role": "tool",
                    "tool_call_id": "tool_1",
                    "content": "new result",
                },
            ]
            result = await client.post(
                "/v1/chat/completions",
                json=continued,
                headers={"x-self-context-session": sid},
            )
            assert result.status_code == 200, result.text
            assert restored.folded == set() and "done" in result.text
        assert second.state.provider.upstream._client.is_closed

    asyncio.run(scenario())


def test_native_signed_reply_binding_survives_restart_without_clients_or_keys(
    active, tmp_path
):
    thought = {
        "type": "thinking",
        "thinking": "provider reasoning",
        "signature": "OPAQUE_ACTUAL_SIGNATURE",
    }
    reply = anthropic_reply(True)
    reply["content"].insert(0, thought)
    reply["content"].insert(
        1,
        {
            "type": "text",
            "text": '<graph><node op="add" id="f1" type="finding" parents="g">Evidence</node></graph>',
        },
    )
    cfg = GatewayConfig(
        context_settings=active,
        provider="anthropic",
        base_url="http://up/v1",
        model="actual",
        api_key="PROVIDER_SECRET",
        gateway_api_key="GATEWAY_SECRET",
        max_tokens=4096,
        default_mode="self_context",
        session_file=str(tmp_path / "state.pkl"),
    )
    body = dict(request_body("anthropic", True), max_tokens=2048)
    seen = []

    def next_provider(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=anthropic_reply())

    first = create_app(
        cfg,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=reply)
        ),
    )
    second = create_app(cfg, transport=httpx.MockTransport(next_provider))

    async def scenario():
        async with (
            first.router.lifespan_context(first),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=first),
                base_url="http://local",
            ) as client,
        ):
            result = await client.post(
                "/v1/messages",
                json=body,
                headers={"x-api-key": "GATEWAY_SECRET"},
            )
            assert result.status_code == 200, result.text
            sid = result.headers["x-self-context-session"]
        async with (
            second.router.lifespan_context(second),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=second),
                base_url="http://local",
            ) as client,
        ):
            assert second.state.native_bindings[sid]["tool_1"][0] == thought
            next_body = deepcopy(body)
            next_body["messages"] += [
                {
                    "role": "assistant",
                    "content": [
                        block
                        for block in result.json()["content"]
                        if block["type"] != "thinking"
                    ],
                },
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
            final = await client.post(
                "/v1/messages",
                json=next_body,
                headers={
                    "x-api-key": "GATEWAY_SECRET",
                    "x-self-context-session": sid,
                },
            )
            assert final.status_code == 200, final.text
            restored = next(
                m["content"]
                for m in seen[0]["messages"]
                if any(b.get("id") == "tool_1" for b in m["content"])
            )
            assert restored[0] == thought

    asyncio.run(scenario())
    for filename in ("state.pkl", "state.pkl.anthropic.json"):
        raw = (tmp_path / filename).read_bytes()
        assert b"PROVIDER_SECRET" not in raw and b"GATEWAY_SECRET" not in raw
        assert b"AsyncClient" not in raw and b"AnthropicBackend" not in raw
        assert (tmp_path / filename).stat().st_mode & 0o777 == 0o600


def test_same_pid_newer_app_cannot_be_overwritten_by_old_shutdown(tmp_path):
    cfg = GatewayConfig(
        session_file=str(tmp_path / "state"), snapshot_interval=1000
    )
    old, new = create_app(cfg), create_app(cfg)

    async def scenario():
        async with old.router.lifespan_context(old):
            session, _ = old.state.store.resolve(
                [{"role": "user", "content": "task"}],
                "self_context",
                "m",
                "",
                [],
            )
            session.graph.add("g", "old", turn=0, type="goal")
            await old.state.checkpoint._snapshot()
            async with new.router.lifespan_context(new):
                assert (
                    not old.state.checkpoint.is_owner()
                    and new.state.checkpoint.is_owner()
                )
                new.state.store.get(session.session_id).graph.edit(
                    "g", turn=1, content="new owner"
                )
                session.graph.edit("g", turn=1, content="stale writer")
                assert (
                    await asyncio.to_thread(old.state.checkpoint.save) is False
                )
        restored = SessionStore()
        restored.restore(str(tmp_path / "state"))
        assert (
            restored.get(session.session_id).graph.nodes["g"].content
            == "new owner"
        )

    asyncio.run(scenario())


def test_new_process_pid_owner_guard_preserves_newer_snapshot(tmp_path):
    store = SessionStore()
    session, _ = store.resolve(
        [{"role": "user", "content": "task"}], "self_context", "m", "", []
    )
    session.graph.add("g", "parent", turn=0, type="goal")
    helper = SessionCheckpoint(store, {}, str(tmp_path / "state"), 1000)

    async def scenario():
        await helper.start()
        await helper._snapshot()
        script = (
            Path(__file__).parent / "fixtures/processes/checkpoint_owner.py"
        )
        child = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                str(script),
                str(tmp_path / "state"),
                session.session_id,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        child_pid = int(child.stdout.strip())
        assert child_pid != os.getpid()
        assert (tmp_path / "state.owner").read_text() == str(child_pid)
        assert helper.is_owner() is False
        session.graph.edit("g", turn=1, content="stale parent")
        await helper.stop()
        restored = SessionStore()
        restored.restore(str(tmp_path / "state"))
        assert (
            restored.get(session.session_id).graph.nodes["g"].content
            == "new process"
        )

    asyncio.run(scenario())


def test_disabled_checkpoint_makes_no_files_and_cleanup_still_runs(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SELF_CONTEXT_TRACE", raising=False)
    monkeypatch.delenv("SELF_CONTEXT_SESSION_FILE", raising=False)
    app = create_app(GatewayConfig())

    async def scenario():
        async with app.router.lifespan_context(app):
            assert (
                app.state.checkpoint.path is None
                and app.state.checkpoint.task is None
            )
            assert list(tmp_path.iterdir()) == []
        assert app.state.provider.upstream._client.is_closed
        assert list(tmp_path.iterdir()) == []

    asyncio.run(scenario())


def test_session_file_env_fallback_and_interval(monkeypatch, tmp_path):
    monkeypatch.delenv("SELF_CONTEXT_SESSION_FILE", raising=False)
    monkeypatch.setenv("SELF_CONTEXT_TRACE", str(tmp_path / "trace"))
    assert GatewayConfig.from_env().session_file == str(
        tmp_path / "trace.sessions.pkl"
    )
    monkeypatch.setenv(
        "SELF_CONTEXT_SESSION_FILE", str(tmp_path / "explicit.pkl")
    )
    monkeypatch.setenv("SELF_CONTEXT_SESSION_SNAPSHOT_INTERVAL", "0.125")
    config = GatewayConfig.from_env()
    assert (
        config.session_file == str(tmp_path / "explicit.pkl")
        and config.snapshot_interval == 0.125
    )
    for interval in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="snapshot_interval"):
            GatewayConfig(snapshot_interval=interval)


def test_untrusted_checkpoint_startup_rejected_but_owned_backend_closed(
    tmp_path,
):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o777)
    shared.chmod(0o777)
    app = create_app(GatewayConfig(session_file=str(shared / "state")))

    async def scenario():
        with pytest.raises(PermissionError):
            async with app.router.lifespan_context(app):
                pytest.fail("Untrusted pickle directory must not be loaded")
        assert app.state.provider.upstream._client.is_closed
        assert (
            app.state.checkpoint.task is None and list(shared.iterdir()) == []
        )

    asyncio.run(scenario())


def test_actual_gzip_wire_and_non_utf8_request_bytes_are_lossless(tmp_path):
    plain = b'data: {"content":"hello"}\n\ndata: [DONE]\n\n'
    compressed = gzip.compress(plain, mtime=0)
    request_bytes = b"\x00\xff\xfeREQUEST"

    class Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            yield compressed[:11]
            yield compressed[11:]

        async def aclose(self):
            pass

    def serve(request):
        assert request.content == request_bytes
        return httpx.Response(
            200,
            headers={
                "content-encoding": "gzip",
                "x-api-key": "RESPONSE_SECRET",
            },
            stream=Stream(),
        )

    async def scenario():
        async with httpx.AsyncClient(
            transport=RecordingTransport(
                httpx.MockTransport(serve), WireTrace(tmp_path), "openai"
            )
        ) as client:
            response = await client.post(
                "http://up/v1/chat/completions",
                content=request_bytes,
                headers={"authorization": "Bearer REQUEST_SECRET"},
            )
            assert response.content == plain

    asyncio.run(scenario())
    row = json.loads((tmp_path / "provider-wire.jsonl").read_text())
    assert base64.b64decode(row["request_bytes_base64"]) == request_bytes
    assert base64.b64decode(row["response_bytes_base64"]) == compressed
    assert "REQUEST_SECRET" not in json.dumps(
        row
    ) and "RESPONSE_SECRET" not in json.dumps(row)


def test_cancelled_non_utf8_stream_keeps_exact_partial_bytes(tmp_path):
    partial = b"\xff\xfe\x00partial\x80"

    async def scenario():
        started, closed = asyncio.Event(), asyncio.Event()

        class Stream(httpx.AsyncByteStream):

            async def __aiter__(self):
                yield partial
                started.set()
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        async def serve(request):
            return httpx.Response(200, stream=Stream())

        async with httpx.AsyncClient(
            transport=RecordingTransport(
                httpx.MockTransport(serve), WireTrace(tmp_path), "anthropic"
            )
        ) as client:

            async def read():
                async with client.stream(
                    "POST", "http://up/messages", content=b"request"
                ) as response:
                    async for _ in response.aiter_raw():
                        pass

            task = asyncio.create_task(read())
            await asyncio.wait_for(started.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert closed.is_set()

    asyncio.run(scenario())
    rows = [
        json.loads(line)
        for line in (tmp_path / "provider-wire.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["error"] == "Response stream interrupted"
    assert base64.b64decode(rows[0]["response_bytes_base64"]) == partial


def test_checkpoint_failure_does_not_skip_backend_or_recorder_cleanup(
    tmp_path, monkeypatch
):
    app = create_app(GatewayConfig(session_file=str(tmp_path / "state")))

    def fail(*args):
        raise OSError("PRIVATE DATA MUST NOT BE LOGGED")

    monkeypatch.setattr(app.state.store, "snapshot", fail)

    async def scenario():
        async with app.router.lifespan_context(app):
            assert app.state.checkpoint.task is not None
        assert app.state.checkpoint.task is None
        assert app.state.provider.upstream._client.is_closed
        assert (
            app.state.checkpoint.last_error == "Checkpoint save failed: OSError"
        )
        assert app.state.checkpoint.started is False

    asyncio.run(scenario())


def test_torn_native_binding_pair_is_not_restored(tmp_path):
    store = SessionStore()
    session, _ = store.resolve(
        [{"role": "user", "content": "task"}], "self_context", "m", "", []
    )
    session.graph.add("g", "task", turn=0, type="goal")
    bindings = {
        session.session_id: {
            "call": [
                {
                    "type": "thinking",
                    "thinking": "opaque",
                    "signature": "SIGNED",
                }
            ]
        }
    }
    helper = SessionCheckpoint(store, bindings, str(tmp_path / "state"), 1000)

    async def scenario():
        await helper.start()
        await helper.stop()
        path = tmp_path / "state.anthropic.json"
        data = json.loads(path.read_text())
        data["store_sha256"] = "not-the-current-store"
        path.write_text(json.dumps(data))
        restored_bindings = {}
        restored = SessionCheckpoint(
            SessionStore(), restored_bindings, str(tmp_path / "state"), 1000
        )
        await restored.start()
        assert restored.store.get(session.session_id) is not None
        assert restored_bindings == {}
        await restored.stop()

    asyncio.run(scenario())


def test_shutdown_joins_inflight_failed_snapshot_before_closing_backend(
    tmp_path, monkeypatch
):
    import threading

    app = create_app(
        GatewayConfig(
            session_file=str(tmp_path / "state"), snapshot_interval=0.01
        )
    )
    entered, release = threading.Event(), threading.Event()
    original = app.state.store.snapshot
    calls = []

    def delayed(path):
        calls.append(path)
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
            raise OSError("simulated write failure while shutting down")
        return original(path)

    monkeypatch.setattr(app.state.store, "snapshot", delayed)

    async def scenario():
        context = app.router.lifespan_context(app)
        await context.__aenter__()
        assert await asyncio.to_thread(entered.wait, 3)
        closing = asyncio.create_task(context.__aexit__(None, None, None))
        await asyncio.sleep(0.02)
        assert (
            not closing.done()
            and not app.state.provider.upstream._client.is_closed
        )
        release.set()
        await asyncio.wait_for(closing, 3)
        assert app.state.provider.upstream._client.is_closed
        assert (
            app.state.checkpoint.task is None
            and app.state.checkpoint.saved == 1
        )
        assert (
            app.state.checkpoint.last_error == "Checkpoint save failed: OSError"
        )

    asyncio.run(scenario())
