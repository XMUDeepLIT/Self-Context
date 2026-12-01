"""Capture CLI evidence without retrying or changing results."""

import hashlib
import json
import os
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any


def is_actor_command(command: object) -> bool:
    """Recognize only the native OpenClaw actor invocation."""
    return (
        isinstance(command, (list, tuple))
        and len(command) >= 2
        and Path(str(command[0])).name == "openclaw"
        and command[1] == "agent"
    )


def _persist(directory: str | Path, data: dict[str, Any]) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (
        directory.stat().st_uid != os.getuid()
        or directory.stat().st_mode & 0o077
    ):
        raise PermissionError(
            "CLI evidence directory must be private and owned by this UID"
        )
    identifier = uuid.uuid4().hex
    temporary = directory / (identifier + ".partial")
    target = directory / (identifier + ".json")
    descriptor = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic publish without ever replacing an existing receipt.
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def capture_once[Result](
    delegate: Callable[[], Result],
    command: list[str] | tuple[str, ...],
    *,
    directory: str | Path,
    sandbox_id: str,
    run_name: str,
    timeout: float | None = None,
) -> Result:
    """Call delegate exactly once; return/raise the very same result/exception.

    Raw stdout/stderr stay in private workspace evidence, not public dashboard
    fields. Storage failures must never discard a genuine in-flight response.
    """
    if not is_actor_command(command):
        return delegate()
    started = time.time()
    clock = time.monotonic()
    result = None
    error = None
    try:
        result = delegate()
        return result
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            stdout = getattr(result, "stdout", None)
            stderr = getattr(result, "stderr", None)
            record = {
                "capture_version": 1,
                "started_at": started,
                "returned_at": time.time(),
                "delegate_elapsed_seconds": time.monotonic() - clock,
                "owner_uid": os.getuid(),
                "sandbox_id": sandbox_id,
                "run_name": run_name,
                "command_kind": "openclaw agent",
                "command_sha256": hashlib.sha256(
                    json.dumps(list(command), ensure_ascii=True).encode()
                ).hexdigest(),
                "requested_timeout_unchanged": timeout,
                "returncode": getattr(result, "returncode", None),
                "stdout": stdout,
                "stderr": stderr,
                "delegate_exception_type": type(error).__name__
                if error is not None
                else None,
                "delegate_exception_message": str(error)
                if error is not None
                else None,
            }
            _persist(directory, record)
        # Evidence storage failures must not replace the delegate outcome.
        # Includes cancellation: evidence must not replace the actor outcome.
        # pylint: disable-next=broad-exception-caught
        except BaseException as capture_error:  # noqa: BLE001
            # Do not print exception text or command/output: they may contain
            # secrets.
            # In particular, logging failure cannot turn a valid result into an
            # exception.
            try:
                sys.stderr.write(
                    "CLI_EVIDENCE_CAPTURE_FAILED "
                    + type(capture_error).__name__
                    + "\n"
                )
            # Even cancelled diagnostic writes must preserve the actor outcome.
            # pylint: disable-next=broad-exception-caught
            except BaseException:  # noqa: BLE001, S110
                pass
