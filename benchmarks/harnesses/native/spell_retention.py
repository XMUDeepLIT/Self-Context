"""I/O-only ownership of one SPELL command, retaining Harbor's exec semantics.

Both vetted Harbor 0.20.0 and 0.16.1 exec paths dispatch once, then wait
on AsyncCommandHandle. We intercept only that dispatch, after Harbor has merged
env, resolved cwd/user and applied AgentENV template cleanup. No SDK defaults
are reimplemented here. The environment is trial-owned, not shared.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

REMOTE_IO = "/opt/self-context-spell-io"
STOP_FILE = "/logs/agent/spell-retention.stop"
OLD_ENTRY = "/opt/spell/bin/spell-bench"
TAIL = '; echo "spell-bench exit $?" >> '


def owned_command(command: str) -> str:
    """Make the remote handle's PID the JVM, rather than a waiting shell."""
    if (
        command.count(OLD_ENTRY) != 1
        or TAIL not in command
        or not command.endswith("; true")
    ):
        raise ValueError(
            "Unexpected SPELL command; expected the agent's benchmark launcher"
        )
    # Request heredoc, arguments and output redirection remain byte-identical.
    # Only the diagnostic shell exit echo is omitted, so exec owns the JVM PID.
    return command.split(TAIL, 1)[0].replace(
        OLD_ENTRY, f"exec sh {REMOTE_IO}/launch.sh", 1
    )


class RetainedCommandHandle:
    """Wait without cancelling the SDK's command-reader task.

    Actual AsyncCommandHandle.wait awaits its private _wait Task without shield.
    A cancelled first wait would otherwise make shutdown's second wait unusable.
    """

    def __init__(self, remote):
        """Bind the owned remote command for cancellation-safe waits."""
        self.remote = remote
        self.wait_task = asyncio.create_task(remote.wait())
        # A deadline can precede the shutdown exit result. Always retrieve
        # errors.
        self.wait_task.add_done_callback(
            lambda task: None if task.cancelled() else task.exception()
        )

    @property
    def pid(self):
        """Return the native command handle's process identifier."""
        return self.remote.pid

    async def wait(self):
        """Wait without cancelling the SDK's underlying command-reader task."""
        return await asyncio.shield(self.wait_task)

    async def kill(self):
        """Kill only the process represented by this command handle."""
        return await self.remote.kill()


class SpellCommandOwner:
    """Scope a dispatch interceptor to OriginalSpellTBAgent.run's one exec."""

    def __init__(self, environment, logs_dir: Path, grace_seconds: float = 8):
        """Bind the trial environment for command cleanup."""
        self.environment = environment
        self.logs_dir = logs_dir
        self.grace_seconds = grace_seconds
        self.handle = None
        self.dispatch_task = None
        self.original_dispatch = environment._dispatch_command
        self.had_override = "_dispatch_command" in environment.__dict__
        self.previous_override = environment.__dict__.get("_dispatch_command")
        self.receipt = {
            "schema": 1,
            "scope": "spell-command-io-only",
            "state": "not-dispatched",
            "native_response_synthesized": False,
            "trajectory_complete": False,
        }

    def _save(self):
        """Persist the owned command's current I/O and cancellation state."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        path = self.logs_dir / "spell-retention.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.receipt, indent=2) + "\n")
        temporary.replace(path)

    async def dispatch(self, command, **kwargs):
        """Dispatch the original command once and retain its native handle."""
        if self.dispatch_task is not None:
            raise RuntimeError(
                "Native SPELL unexpectedly dispatched more than one command"
            )
        command = owned_command(command)
        self.receipt["state"] = "dispatching"
        self._save()
        # A deadline arriving while the daemon dispatches must not lose its PID.
        self.dispatch_task = asyncio.create_task(
            self.original_dispatch(command, **kwargs)
        )
        self.handle = RetainedCommandHandle(
            await asyncio.shield(self.dispatch_task)
        )
        self.receipt.update(state="running", remote_pid=self.handle.pid)
        self._save()
        return self.handle

    def __enter__(self):
        """Temporarily intercept this trial environment's command dispatch."""
        self.environment._dispatch_command = self.dispatch
        return self

    def __exit__(self, *exc):
        """Restore the trial environment's original command dispatch."""
        if self.had_override:
            self.environment._dispatch_command = self.previous_override
        else:
            del self.environment._dispatch_command

    async def cancel(self):
        """Bounded cleanup before returning cancellation to Harbor/log download.

        SIGSTOP freezes the owned JVM first. The stop marker gates every new
        provider/tool invocation, SIGTERM runs native export, and SIGCONT lets
        shutdown hooks execute. Cleanup grace is NOT additional inference time.
        SIGKILL is a last resort on this exact handle, never a name/global kill.
        """
        self.receipt["state"] = "cancelled-cleanup"
        self._save()
        try:
            if self.handle is None and self.dispatch_task is not None:
                self.handle = RetainedCommandHandle(
                    await asyncio.wait_for(
                        asyncio.shield(self.dispatch_task), self.grace_seconds
                    )
                )
            if self.handle is not None:
                self.receipt["remote_pid"] = self.handle.pid
                pid = int(self.handle.pid)
                if pid <= 1:
                    raise ValueError("Unsafe remote command PID")
                # Invoke the original dispatch directly: do not recursively
                # intercept cleanup.
                # Defaults here are explicitly cleanup-only; actor exec defaults
                # are unchanged.
                cmd = (
                    f"kill -STOP "
                    f"{pid}"
                    f" 2>/dev/null; printf 'cancelled\\n' > "
                    f"{STOP_FILE}"
                    f"; kill -TERM "
                    f"{pid}"
                    f" 2>/dev/null; kill -CONT "
                    f"{pid}"
                    f" 2>/dev/null; true"
                )
                signal = await asyncio.wait_for(
                    self.original_dispatch(
                        cmd, cwd=None, env=None, timeout_sec=3, user="root"
                    ),
                    3,
                )
                await asyncio.wait_for(signal.wait(), 3)
                self.receipt["termination"] = "sigterm-owned-pid"
                try:
                    await asyncio.wait_for(
                        self.handle.wait(), self.grace_seconds
                    )
                    self.receipt["native_shutdown_wait"] = "returned"
                except TimeoutError:
                    self.receipt["native_shutdown_wait"] = "deadline"
                    await asyncio.wait_for(self.handle.kill(), 2)
                    self.receipt["termination"] = (
                        "sigkill-owned-handle-after-grace"
                    )
                # Cleanup must not replace the original cancellation or failure.
                # Always resume stopped processes and retain the original
                # outcome.
                # pylint: disable-next=broad-exception-caught
                except Exception as exc:  # noqa: BLE001
                    # E2B reports signal exits as CommandExitException, not
                    # normal returns.
                    self.receipt["native_shutdown_wait"] = type(exc).__name__
            else:
                self.receipt["termination"] = "no-handle-obtained"
        # Cleanup must not replace the original cancellation or failure.
        # Always resume stopped processes and retain the original outcome.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001
            self.receipt["cleanup_error"] = type(exc).__name__ + ": " + str(exc)
            if self.handle is None and self.dispatch_task is not None:
                # Reap the owned handle if the delayed dispatch completes.
                self.receipt["termination"] = "dispatch-handle-pending-unknown"
                self.dispatch_task.add_done_callback(self._reap_late_dispatch)
            if self.handle is not None:
                try:
                    await asyncio.wait_for(self.handle.kill(), 2)
                    self.receipt["termination"] = (
                        "sigkill-owned-handle-cleanup-error"
                    )
                # Cleanup must not replace the original cancellation or failure.
                # Always resume stopped processes and retain the original
                # outcome.
                # pylint: disable-next=broad-exception-caught
                except Exception as kill_exc:  # noqa: BLE001
                    self.receipt["kill_error"] = type(kill_exc).__name__
        finally:
            self.receipt["state"] = "cancelled"
            self._save()

    def _reap_late_dispatch(self, task):
        if task.cancelled():
            return
        try:
            handle = task.result()
        # Cleanup must not replace the original cancellation or failure.
        # Always resume stopped processes and retain the original outcome.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001
            return
        cleanup = asyncio.create_task(self._kill_late_handle(handle))
        cleanup.add_done_callback(
            lambda done: None if done.cancelled() else done.exception()
        )

    async def _kill_late_handle(self, handle):
        try:
            await asyncio.wait_for(handle.kill(), 2)
        # Cleanup must not replace the original cancellation or failure.
        # Always resume stopped processes and retain the original outcome.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001
            return
        self.receipt.update(
            termination="late-dispatch-owned-handle-killed",
            remote_pid=handle.pid,
        )
        self._save()


async def finish_cancel(owner):
    """Repeated cancellation cannot move first log download ahead of cleanup."""
    task = asyncio.create_task(owner.cancel())
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    task.result()
