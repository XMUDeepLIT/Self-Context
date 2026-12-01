"""Unit mocks only: no sandbox, benchmark actor or model endpoint is contacted."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from harnesses.native.spell_retention import (
    SpellCommandOwner,
    finish_cancel,
    owned_command,
)

COMMAND = (
    "mkdir -p /logs/agent && cat > /logs/agent/spell-request.json <<'SPELL_PAYLOAD_EOF'\n"
    '{"depth": 100}\nSPELL_PAYLOAD_EOF\n'
    "/opt/spell/bin/spell-bench --request /logs/agent/spell-request.json "
    "--response /logs/agent/spell-response.json > /logs/agent/spell-output.txt 2>&1; "
    'echo "spell-bench exit $?" >> /logs/agent/spell-output.txt; true'
)


class Handle:
    pid = 12345

    def __init__(self, forever=False):
        self.killed = False
        self.forever = forever
        self.waited = False

    async def wait(self):
        self.waited = True
        if self.forever:
            await asyncio.Event().wait()
        return SimpleNamespace(stdout="same", stderr="", exit_code=0)

    async def kill(self):
        self.killed = True


class Environment:

    def __init__(self, handle):
        self.calls = []
        self.handle = handle

    async def _dispatch_command(self, command, **kwargs):
        self.calls.append((command, kwargs))
        return self.handle if len(self.calls) == 1 else Handle()


def test_command_owns_jvm_without_changing_payload_or_arguments():
    actual = owned_command(COMMAND)
    assert actual.startswith(COMMAND.split("/opt/spell/bin/spell-bench")[0])
    assert "exec sh /opt/self-context-spell-io/launch.sh --request" in actual
    assert (
        "--response /logs/agent/spell-response.json > /logs/agent/spell-output.txt 2>&1"
        in actual
    )
    assert "; true" not in actual
    with pytest.raises(ValueError):
        owned_command("java something-else")


def test_success_dispatch_preserves_all_resolved_kwargs_and_restores_method(
    tmp_path,
):
    async def scenario():
        env = Environment(Handle())
        kwargs = {
            "cwd": "/task space",
            "env": {"NO_PROXY": "all", "CUSTOM": "yes"},
            "timeout_sec": None,
            "user": "sandbox-user",
        }
        with SpellCommandOwner(env, tmp_path):
            result = await env._dispatch_command(COMMAND, **kwargs)
            assert result.remote is env.handle
            assert env.calls[0][1] == kwargs
        assert "_dispatch_command" not in env.__dict__
        assert not env.handle.killed

    asyncio.run(scenario())


def test_cancellation_owned_signal_shutdown_before_caller_logs_and_reraise(
    tmp_path,
):
    async def scenario():
        handle = Handle()
        env = Environment(handle)
        downloaded = []

        async def native_run():
            with SpellCommandOwner(env, tmp_path) as owner:
                try:
                    await env._dispatch_command(
                        COMMAND, cwd=None, env={}, timeout_sec=None, user="u"
                    )
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    await finish_cancel(owner)
                    assert handle.waited
                    raise

        task = asyncio.create_task(native_run())
        while not env.calls:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel("original-deadline")
        try:
            await task
        except asyncio.CancelledError as exc:
            assert exc.args == ("original-deadline",)
            downloaded.append("Harbor-first-log-download")
        else:
            pytest.fail("CancelledError was swallowed")
        assert downloaded
        signal = env.calls[1][0]
        assert "kill -STOP 12345" in signal
        assert "kill -TERM 12345" in signal
        assert "kill -CONT 12345" in signal
        assert "pkill" not in signal and "killall" not in signal
        receipt = json.loads((tmp_path / "spell-retention.json").read_text())
        assert receipt["state"] == "cancelled"
        assert receipt["trajectory_complete"] is False
        assert not (tmp_path / "spell-response.json").exists()

    asyncio.run(scenario())


def test_cleanup_is_bounded_and_force_kills_exact_handle(tmp_path):
    async def scenario():
        handle = Handle(forever=True)
        env = Environment(handle)
        with SpellCommandOwner(env, tmp_path, grace_seconds=0.01) as owner:
            await env._dispatch_command(
                COMMAND, cwd=None, env={}, timeout_sec=None, user="root"
            )
            await asyncio.wait_for(finish_cancel(owner), 1)
        assert handle.killed

    asyncio.run(scenario())


def test_bootstrap_only_adds_io_startup_hook():
    source = Path(__file__).resolve().parents[1]
    launcher = (
        source / "benchmarks/harnesses/native/spell_io/launch.sh"
    ).read_text()
    assert (
        'clojure.main -i /opt/self-context-spell-io/retention.clj -m spell.benchmark-api "$@"'
        in launcher
    )
    assert (
        "${SPELL_JAVA_OPTS:--Xmx1g -XX:+UseSerialGC -XX:TieredStopAtLevel=1 -Xss8m}"
        in launcher
    )
    assert "classes:$R/src:$R/resources:$R/config/spl-lib:$R/lib/*" in launcher
    assert (
        '"spell": "harnesses.native.spell_agent:SpellTBAgent"'
        in (source / "benchmarks/harnesses/native/launch.py").read_text()
    )


def test_cancelled_actor_wait_keeps_remote_event_reader_alive(tmp_path):
    from harnesses.native.spell_retention import RetainedCommandHandle

    async def scenario():
        event = asyncio.Event()

        class SDKLikeHandle(Handle):

            def __init__(self):
                super().__init__()
                self._wait = asyncio.create_task(event.wait())

            async def wait(self):
                await self._wait  # Actual E2B wait's unshielded await.
                return "native-exit"

        remote = SDKLikeHandle()
        retained = RetainedCommandHandle(remote)
        actor = asyncio.create_task(retained.wait())
        await asyncio.sleep(0)
        actor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await actor
        assert not remote._wait.cancelled()
        event.set()
        assert await retained.wait() == "native-exit"

    asyncio.run(scenario())


def test_cancellation_during_dispatch_retains_eventual_exact_handle(tmp_path):
    async def scenario():
        handle = Handle()
        entered = asyncio.Event()
        release = asyncio.Event()

        class SlowEnvironment(Environment):

            async def _dispatch_command(self, command, **kwargs):
                if not self.calls:
                    self.calls.append((command, kwargs))
                    entered.set()
                    await release.wait()
                    return self.handle
                return await super()._dispatch_command(command, **kwargs)

        env = SlowEnvironment(handle)

        async def actor():
            with SpellCommandOwner(env, tmp_path) as owner:
                try:
                    await env._dispatch_command(
                        COMMAND, cwd=None, env={}, timeout_sec=None, user="root"
                    )
                except asyncio.CancelledError:
                    release.set()
                    await finish_cancel(owner)
                    raise

        task = asyncio.create_task(actor())
        await entered.wait()
        task.cancel("deadline-at-dispatch")
        with pytest.raises(
            asyncio.CancelledError, match="deadline-at-dispatch"
        ):
            await task
        assert handle.waited
        receipt = json.loads((tmp_path / "spell-retention.json").read_text())
        assert receipt["remote_pid"] == handle.pid
        assert receipt["termination"] == "sigterm-owned-pid"

    asyncio.run(scenario())


def test_repeated_cancellation_does_not_skip_prelog_cleanup():
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        class Owner:
            done = False

            async def cancel(self):
                entered.set()
                await release.wait()
                self.done = True

        owner = Owner()

        async def actor():
            try:
                raise asyncio.CancelledError("first-deadline")
            except asyncio.CancelledError:
                await finish_cancel(owner)
                raise

        task = asyncio.create_task(actor())
        await entered.wait()
        task.cancel("second-deadline")
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError, match="first-deadline"):
            await task
        assert owner.done

    asyncio.run(scenario())
