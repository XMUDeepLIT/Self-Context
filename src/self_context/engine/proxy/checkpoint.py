"""Local session checkpoints and JSON reply bindings.

Load only trusted, run-owned files: unpickling can execute Python code.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import stat
import tempfile
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from .session import SessionStore

msvcrt = None  # type: ignore[assignment]
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]
    import msvcrt  # type: ignore[no-redef]

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _digest(path: Path) -> str:
    """Hash a checkpoint incrementally."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SessionCheckpoint:
    """Own one app's periodic session checkpoints."""

    def __init__(
        self,
        store: SessionStore,
        bindings: dict,
        path: str | None,
        interval: float = 60,
    ):
        """Bind sessions, reply bindings, and checkpoint ownership."""
        self.store, self.bindings = store, bindings
        self.path = Path(path).expanduser().absolute() if path else None
        if path and "://" in str(path):
            raise ValueError("Session checkpoints must be trusted local files")
        self.interval = interval
        self.pid, self.token = os.getpid(), secrets.token_hex(16)
        self.task: asyncio.Task | None = None
        self.last_error: str | None = None
        self.restored = 0
        self.saved = 0
        self.started = False

    def _side(self, suffix: str) -> Path:
        """Return a checkpoint sidecar path with the requested suffix."""
        return Path(str(self.path) + suffix)

    @staticmethod
    def _trusted(path: Path, *, directory: bool = False) -> None:
        """Reject symlinks, other owners and shared-writable cache locations."""
        info = path.lstat()
        valid_type = (
            stat.S_ISDIR(info.st_mode)
            if directory
            else stat.S_ISREG(info.st_mode)
        )
        untrusted_posix = hasattr(os, "geteuid") and (
            info.st_uid != os.geteuid() or bool(info.st_mode & 0o022)
        )
        if not valid_type or path.is_symlink() or untrusted_posix:
            raise PermissionError(
                "Session checkpoint requires a run-owned private-write location"
            )

    def _prepare(self) -> None:
        """Validate ownership and create private checkpoint storage."""
        if self.path is None:
            raise ValueError("A checkpoint path is required to prepare storage")
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._trusted(self.path.parent, directory=True)
        for path in (
            self.path,
            self._side(".owner"),
            self._side(".gateway-owner"),
            self._side(".anthropic.json"),
            self._side(".lock"),
        ):
            if path.exists() or path.is_symlink():
                self._trusted(path)

    @contextmanager
    def _locked(self):
        """Hold the process-shared lock while accessing checkpoint state."""
        fd = os.open(
            self._side(".lock"), os.O_CREAT | os.O_RDWR | _O_NOFOLLOW, 0o600
        )
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:  # pragma: no cover - Windows file-range lock
                while True:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.01)
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            else:  # pragma: no cover - Windows file-range unlock
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            os.close(fd)

    def _atomic(self, path: Path, data: str) -> None:
        """Write private sidecar data and atomically replace the destination."""
        temp = Path(str(path) + ".tmp-" + self.token)
        fd = os.open(
            temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _O_NOFOLLOW, 0o600
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def is_owner(self) -> bool:
        """Check that this app still owns the checkpoint lease."""
        if self.path is None:
            return False
        try:
            return (
                self._side(".owner").read_text(encoding="utf-8").strip()
                == str(self.pid)
                and self._side(".gateway-owner")
                .read_text(encoding="utf-8")
                .strip()
                == self.token
            )
        except OSError:
            return False

    def _start(self) -> None:
        """Restore trusted state and acquire checkpoint ownership."""
        self._prepare()
        with self._locked():
            try:
                self.restored = self.store.restore(str(self.path))
                native = self._side(".anthropic.json")
                if self.path.exists() and native.exists():
                    data = json.loads(native.read_text(encoding="utf-8"))
                    if data.get("version") == 1 and data.get(
                        "store_sha256"
                    ) == _digest(self.path):
                        for sid, bindings in data.get("sessions", {}).items():
                            if self.store.get(sid) is not None and isinstance(
                                bindings, dict
                            ):
                                self.bindings[sid] = bindings
            # A checkpoint I/O failure must not interrupt model execution.
            # Checkpoint failures must not replace execution or cancellation.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:  # noqa: BLE001
                # Report corrupt checkpoints while continuing to serve new
                # sessions.
                self.last_error = (
                    "Checkpoint restore failed: " + type(exc).__name__
                )
            # PID and app token distinguish writers, including apps in the same
            # process.
            self._atomic(self._side(".owner"), str(self.pid))
            self._atomic(self._side(".gateway-owner"), self.token)

    def save(self, bindings: dict | None = None) -> bool:
        """Save sessions only while this app owns the checkpoint."""
        if self.path is None:
            return False
        with self._locked():
            if not self.is_owner():
                return False
            self._trusted(self.path.parent, directory=True)
            # Stage pickles in a private directory, then publish with mode 0600.
            # Avoid process-wide umask changes in the concurrent gateway.
            with tempfile.TemporaryDirectory(
                prefix=".self-context-", dir=self.path.parent
            ) as staging:
                target = Path(staging) / "sessions.pkl"
                self.store.snapshot(str(target))
                os.chmod(target, 0o600)
                os.replace(target, self.path)
            # Persist JSON reply blocks and pair them with the store digest.
            # Keep backend objects and credentials out of checkpoint state.
            source = self.bindings if bindings is None else bindings
            sessions = {
                sid: value
                for sid, value in source.items()
                if self.store.get(sid) is not None
            }
            self._atomic(
                self._side(".anthropic.json"),
                json.dumps(
                    {
                        "version": 1,
                        "store_sha256": _digest(self.path),
                        "sessions": sessions,
                    },
                    ensure_ascii=False,
                ),
            )
            self.saved += 1
            return True

    async def _snapshot(self) -> None:
        # Copy the app-local JSON state on the event loop, before a worker
        # thread
        # writes it. No request can mutate that copy while json.dump iterates
        # it.
        """Save a checkpoint and retain a safe diagnostic on write failure."""
        bindings = deepcopy(self.bindings)
        pending = asyncio.create_task(asyncio.to_thread(self.save, bindings))
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError as cancelled:
            # to_thread cannot cancel a running filesystem write. Join it before
            # shutdown, otherwise an orphan writer could outlive the lifespan.
            # Even if that write fails, retain cancellation so the periodic loop
            # cannot swallow shutdown and start another sleep/write cycle.
            try:
                await pending
            # A checkpoint I/O failure must not interrupt model execution.
            # Checkpoint failures must not replace execution or cancellation.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:  # noqa: BLE001
                self.last_error = (
                    "Checkpoint save failed: " + type(exc).__name__
                )
            # Preserve cancellation after joining the filesystem writer.
            raise cancelled  # noqa: TRY201

    async def _periodic(self) -> None:
        """Save app-local state at the configured snapshot interval."""
        while True:
            await asyncio.sleep(self.interval)
            try:
                await self._snapshot()
            # A checkpoint I/O failure must not interrupt model execution.
            # Checkpoint failures must not replace execution or cancellation.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:  # noqa: BLE001
                self.last_error = (
                    "Checkpoint save failed: " + type(exc).__name__
                )

    async def start(self) -> None:
        """Restore state and start this app's periodic checkpoint task."""
        if self.path is None:
            return
        pending = asyncio.create_task(asyncio.to_thread(self._start))
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending
            self.started = True
            raise
        self.started = True
        self.task = asyncio.create_task(
            self._periodic(), name="self-context-checkpoint"
        )

    def status(self) -> dict:
        """Report checkpoint ownership, saves, restores, and errors."""
        return {
            "enabled": self.path is not None,
            "owner": self.is_owner(),
            "restored": self.restored,
            "saved": self.saved,
            "last_error": self.last_error,
        }

    async def stop(self) -> None:
        """Stop writes and release this app's checkpoint lease."""
        if self.path is None or not self.started:
            return
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            self.task = None
        try:
            await self._snapshot()
        # A checkpoint I/O failure must not interrupt model execution.
        # Checkpoint failures must not replace execution or cancellation.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001
            self.last_error = "Checkpoint save failed: " + type(exc).__name__
        finally:
            self.started = False
