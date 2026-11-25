"""Candidate transport primitive, NOT enabled in any launched experiment.

A permit represents one physical executor worker, not a producer/agent limit.
Acquire action() BEFORE the native action timer. If that timer cancels the
awaiting coroutine, the permit stays occupied until the actual thread finishes.
Session/model/tool budgets remain the caller's responsibility and are unchanged.
"""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any, Self, TypeVar

_Result = TypeVar("_Result")


class _Lease:
    """Track one physical permit until its owner and submitted work finish."""

    def __init__(self, pool, number, metadata):
        """Initialize the _Lease adapter state."""
        self.pool, self.number, self.metadata = pool, number, metadata
        self.owner_done = self.released = False
        self.pending = 0

    def release_if_done(self) -> None:
        if not self.released and self.owner_done and not self.pending:
            self.released = True
            # Native adapter binds the canonical private tool
            # contract unchanged.
            # pylint: disable-next=protected-access
            self.pool._leases.remove(self)
            # Native adapter binds the canonical private tool
            # contract unchanged.
            # pylint: disable-next=protected-access
            self.pool._slots.release()
            # Native adapter binds the canonical private tool
            # contract unchanged.
            # pylint: disable-next=protected-access
            self.pool._emit(
                "released", lease=self.number, metadata=self.metadata
            )
            # Native adapter binds the canonical private tool
            # contract unchanged.
            # pylint: disable-next=protected-access
            if not self.pool._leases:
                # Native adapter binds the canonical private
                # tool contract unchanged.
                # pylint: disable-next=protected-access
                self.pool._drained.set()


class PhysicalToolPool:
    """Hold admission permits until physical worker completion."""

    def __init__(
        self,
        capacity: int | None = None,
        observer: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Create worker admission state on the running event loop."""
        self.loop = asyncio.get_running_loop()
        self.executor = ThreadPoolExecutor(
            max_workers=capacity, thread_name_prefix="cf-physical-tool"
        )
        self.capacity = self.executor._max_workers
        self._slots = asyncio.Semaphore(self.capacity)
        self._current = ContextVar("physical_tool_lease", default=None)
        self._leases, self._futures = set(), set()
        self._drained = asyncio.Event()
        self._drained.set()
        self._closing = self._closed = False
        self._number = 0
        self.observer = observer
        self.observer_errors = []

    def _emit(self, event, **fields):
        if self.observer:
            try:
                self.observer({"event": event, "time": time.time(), **fields})
            # Observer failures must not change lease ownership or
            # release permits.
            # Native failure boundary must preserve results and
            # accounting for any error.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:  # noqa: BLE001
                # Instrumentation must not accidentally release physical work.
                self.observer_errors.append(
                    type(exc).__name__ + ": " + str(exc)
                )

    @asynccontextmanager
    async def action(self, metadata: Any = None) -> AsyncIterator[_Lease]:
        """Reserve a worker before starting the native action timer."""
        if self._closing:
            raise RuntimeError("Physical tool pool is closing")
        inherited = self._current.get()
        if inherited is not None and not inherited.owner_done:
            raise RuntimeError("Nested physical action leases are not allowed")
        started = time.monotonic()
        await self._slots.acquire()
        if self._closing:
            self._slots.release()
            raise RuntimeError("Physical tool pool is closing")
        self._number += 1
        lease = _Lease(self, self._number, metadata)
        self._leases.add(lease)
        self._drained.clear()
        token = self._current.set(lease)
        self._emit(
            "admitted",
            lease=lease.number,
            metadata=metadata,
            admission_wait_seconds=time.monotonic() - started,
        )
        try:
            yield lease
        finally:
            self._current.reset(token)
            lease.owner_done = True
            lease.release_if_done()

    async def run(
        self, function: Callable[..., _Result], *args: Any, **kwargs: Any
    ) -> _Result:
        """Run one synchronous canonical tool inside an admitted native action.

        Shielding alone is insufficient: release is driven by the underlying
        concurrent future's actual completion, NOT an asyncio waiter timeout.
        Multiple sequential tools may share an action; parallel tools may not
        oversubscribe its single physical worker permit.
        """
        lease = self._current.get()
        if lease is None or lease.owner_done or lease.released:
            raise RuntimeError(
                "An active pre-timer physical action lease is required"
            )
        if self._closed or lease.pending:
            raise RuntimeError(
                "Closed pool or concurrent operations on one lease"
            )
        lease.pending += 1
        started = time.monotonic()
        try:
            future = self.executor.submit(partial(function, *args, **kwargs))
        except BaseException:
            lease.pending -= 1
            lease.release_if_done()
            raise
        self._futures.add(future)
        self._emit("submitted", lease=lease.number, metadata=lease.metadata)
        future.add_done_callback(
            lambda f: self.loop.call_soon_threadsafe(
                self._actual_finished, lease, f, started
            )
        )
        wrapped = asyncio.wrap_future(future, loop=self.loop)
        # Consume even a late exception after the original waiter was cancelled.
        wrapped.add_done_callback(
            lambda f: None if f.cancelled() else f.exception()
        )
        return await asyncio.shield(wrapped)

    def _actual_finished(
        self, lease: _Lease, future: Future, started: float
    ) -> None:
        self._futures.remove(future)
        lease.pending -= 1
        error = None if future.cancelled() else future.exception()
        self._emit(
            "actual_finished",
            lease=lease.number,
            metadata=lease.metadata,
            seconds=time.monotonic() - started,
            error_type=type(error).__name__ if error else None,
            no_thread_started=future.cancelled(),
        )
        lease.release_if_done()

    async def aclose(self) -> None:
        """Drain physical worker completions before executor shutdown."""
        self._closing = True
        # A cancelled close may be awaited again; never pretend unfinished
        # background threads have released their permits or forcibly cancel
        # them.
        await self._drained.wait()
        if self._futures:
            raise RuntimeError(
                "Physical workers remain after all leases drained"
            )
        if not self._closed:
            self.executor.shutdown(wait=True, cancel_futures=False)
            self._closed = True

    async def __aenter__(self) -> Self:
        """Return the pool for an explicitly scoped worker lifecycle."""
        return self

    async def __aexit__(self, *_: object) -> None:
        """Wait for all physically admitted work before leaving the scope."""
        await self.aclose()
