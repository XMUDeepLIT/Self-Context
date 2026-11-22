"""A mini-swe-agent local environment with bounded command output.

This module is copied into the task container by the Harbor agent wrapper.  It
intentionally limits output while reading the subprocess pipe, before the raw
observation can enter mini-swe-agent's in-memory messages or trajectory.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

from minisweagent.environments.local import (
    LocalEnvironment,
    LocalEnvironmentConfig,
)

DEFAULT_MAX_OUTPUT_BYTES = 128 * 1024
_READ_CHUNK_BYTES = 64 * 1024


class BoundedLocalEnvironmentConfig(LocalEnvironmentConfig):
    """Configuration for :class:`BoundedLocalEnvironment`."""

    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    execution_uid: int | None = None
    execution_gid: int | None = None
    execution_groups: list[int] | None = None
    execution_home: str | None = None
    execution_username: str | None = None


@dataclass
class _BoundedOutput:
    """Keep only enough bytes to render the head and tail of a byte stream."""

    max_bytes: int
    total_bytes: int = 0
    _head: bytearray = field(default_factory=bytearray)
    _tail: bytearray = field(default_factory=bytearray)

    def __post_init__(self) -> None:
        if isinstance(self.max_bytes, bool) or not isinstance(
            self.max_bytes, int
        ):
            # Keep ValueError for the existing schema-validation API.
            raise ValueError("max_output_bytes must be an integer")  # noqa: TRY004
        if self.max_bytes <= 0:
            raise ValueError("max_output_bytes must be greater than 0")

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return

        self.total_bytes += len(chunk)
        head_capacity = self.max_bytes // 2
        if len(self._head) < head_capacity:
            take = min(head_capacity - len(self._head), len(chunk))
            self._head.extend(chunk[:take])
            chunk = chunk[take:]

        if not chunk:
            return

        tail_capacity = self.max_bytes - head_capacity
        self._tail.extend(chunk)
        if len(self._tail) > tail_capacity:
            del self._tail[: len(self._tail) - tail_capacity]

    @property
    def truncated(self) -> bool:
        return self.total_bytes > self.max_bytes

    def render_bytes(self) -> bytes:
        if not self.truncated:
            return bytes(self._head + self._tail)

        marker = (
            f"\n...[tool output truncated: original="
            f"{self.total_bytes}"
            f" bytes]...\n"
        ).encode("ascii")
        payload_capacity = max(0, self.max_bytes - len(marker))
        head_size = payload_capacity // 2
        tail_size = payload_capacity - head_size
        head = bytes(self._head[:head_size])
        tail = bytes(self._tail[-tail_size:]) if tail_size else b""
        return head + marker[: self.max_bytes] + tail

    def render(self) -> str:
        return self.render_bytes().decode("utf-8", errors="replace")


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:  # pragma: no cover - ProgramBench containers are Linux
            process.kill()
    except ProcessLookupError:
        # The process may exit between poll() and killpg().
        pass


def _execution_identity(
    execution_uid: int | None,
    execution_gid: int | None,
    execution_groups: list[int] | None,
    execution_home: str | None,
    execution_username: str | None,
    env: dict[str, str],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build the tool command's environment and UID/GID arguments."""
    if execution_uid is None:
        return env, {}
    if (
        os.name != "posix"
    ):  # pragma: no cover - ProgramBench containers are Linux
        raise RuntimeError(
            "execution UID isolation is only supported on POSIX systems"
        )
    if execution_gid is None:
        raise ValueError("execution_gid is required when execution_uid is set")
    if execution_uid < 0 or execution_gid < 0:
        raise ValueError("execution_uid and execution_gid must be non-negative")

    effective_uid = os.geteuid()
    if effective_uid not in (0, execution_uid):
        raise PermissionError(
            f"Cannot execute tools as UID "
            f"{execution_uid}"
            f": controller UID "
            f"{effective_uid}"
            f" is neither root nor "
            f"{execution_uid}"
        )

    username = execution_username or str(execution_uid)
    child_env = env | {"USER": username, "LOGNAME": username}
    if execution_home is not None:
        child_env["HOME"] = execution_home
    if effective_uid == execution_uid:
        return child_env, {}

    supplementary_groups = [
        gid for gid in execution_groups or [] if gid != execution_gid
    ]
    return child_env, {
        "user": execution_uid,
        "group": execution_gid,
        "extra_groups": supplementary_groups,
    }


def _run_bounded(
    command: str,
    cwd: str,
    env: dict[str, str],
    timeout: int,
    max_output_bytes: int,
    execution_uid: int | None = None,
    execution_gid: int | None = None,
    execution_groups: list[int] | None = None,
    execution_home: str | None = None,
    execution_username: str | None = None,
) -> tuple[subprocess.CompletedProcess[bytes], _BoundedOutput]:
    """Run a command and drain its merged output without retaining all of it."""
    output = _BoundedOutput(max_output_bytes)
    child_env, identity_kwargs = _execution_identity(
        execution_uid,
        execution_gid,
        execution_groups,
        execution_home,
        execution_username,
        env,
    )
    process = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix",
        **identity_kwargs,
    )
    if process.stdout is None:
        raise RuntimeError("Bounded command requires a captured stdout pipe")

    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    deadline = time.monotonic() + timeout
    timed_out = False

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and process.poll() is None:
                timed_out = True
                _kill_process_group(process)

            events = selector.select(timeout=max(0.0, min(0.1, remaining)))
            for key, _ in events:
                chunk = os.read(key.fileobj.fileno(), _READ_CHUNK_BYTES)
                if chunk:
                    output.append(chunk)
                else:
                    selector.unregister(key.fileobj)

            if process.poll() is not None and not selector.get_map():
                break
            # A background child can inherit stdout after the shell exits. Do
            # not wait forever for that unrelated descriptor to close.
            if process.poll() is not None and not events:
                break
    finally:
        selector.close()
        process.stdout.close()

    returncode = process.wait()
    if timed_out:
        error = subprocess.TimeoutExpired(
            command, timeout, output=output.render_bytes()
        )
        # TimeoutExpired only preserves the rendered output. Attach the bounded
        # capture metadata so mini-swe-agent can persist the same structured
        # truncation fields as it does for successful commands.
        error.output_truncated = output.truncated
        error.original_output_bytes = output.total_bytes
        raise error
    return (
        subprocess.CompletedProcess(
            command, returncode, stdout=output.render_bytes()
        ),
        output,
    )


class BoundedLocalEnvironment(LocalEnvironment):
    """LocalEnvironment that never materializes unbounded command output."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the local actor with bounded command-output settings."""
        super().__init__(config_class=BoundedLocalEnvironmentConfig, **kwargs)

    def execute(
        self, action: dict, cwd: str = "", *, timeout: int | None = None
    ) -> dict[str, Any]:
        """Run a local action with bounded output and the original timeout."""
        command = action.get("command", "")
        cwd = cwd or self.config.cwd or os.getcwd()
        output: dict[str, Any]
        try:
            result, captured = _run_bounded(
                command,
                cwd,
                os.environ | self.config.env,
                timeout or self.config.timeout,
                self.config.max_output_bytes,
                self.config.execution_uid,
                self.config.execution_gid,
                self.config.execution_groups,
                self.config.execution_home,
                self.config.execution_username,
            )
            output = {
                "output": result.stdout.decode("utf-8", errors="replace"),
                "returncode": result.returncode,
                "exception_info": "",
                "extra": {
                    "output_truncated": captured.truncated,
                    "original_output_bytes": captured.total_bytes,
                },
            }
        # Retain native command failure details for the actor.
        # A failed output-drain task must not mask process cleanup.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001
            raw_output = getattr(exc, "output", None)
            if isinstance(raw_output, bytes):
                raw_output = raw_output.decode("utf-8", errors="replace")
            extra = {
                "exception_type": type(exc).__name__,
                "exception": str(exc),
            }
            if hasattr(exc, "output_truncated"):
                extra.update(
                    output_truncated=exc.output_truncated,
                    original_output_bytes=exc.original_output_bytes,
                )
            output = {
                "output": raw_output or "",
                "returncode": -1,
                "exception_info": (
                    f"An error occurred while executing the command: {exc}"
                ),
                "extra": extra,
            }
        self._check_finished(output)
        return output
