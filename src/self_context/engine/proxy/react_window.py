"""Adaptive AIMD congestion control and fixed concurrency windows."""

from __future__ import annotations

import asyncio
import math
import time

from .settings import current_settings

DUTY_FLOOR = 0.5


class Lost(Exception):
    """A failed attempt with timing and usage retained for retries."""

    def __init__(
        self, why: str, sent: float, ptok: int, ctok: int, turns: int
    ) -> None:
        """Retain the failed attempt's usage and timing for retry accounting."""
        super().__init__(why)
        self.why, self.sent, self.ptok, self.ctok, self.turns = (
            why,
            sent,
            ptok,
            ctok,
            turns,
        )


class Window:
    """Reno concurrency control with adaptive timeouts and router grants."""

    def __init__(self, max_window: int = 0) -> None:
        """Initialize congestion state and the in-flight request accounting."""
        self.cwnd = (
            max(
                1.0,
                min(
                    current_settings().react.initial_concurrency,
                    max_window or math.inf,
                ),
            )
            if current_settings().react.honor_initial_concurrency
            else 1.0
        )
        self.rwnd = math.inf
        self.duty = 1.0  # share of a task's time spent in model calls
        self.duty_n = 0
        self.ssthresh = math.inf
        self.max_window = max_window or math.inf
        self.inflight = 0
        self.srtt: float | None = None
        self.rttvar = 0.0
        self.last_cut = 0.0
        self.acks = self.losses = self.cuts = 0
        self._changed = asyncio.Condition()

    @property
    def rto(self) -> float:
        """Return the adaptive request timeout in seconds."""
        if self.srtt is None:
            return current_settings().react.initial_timeout
        return min(
            current_settings().react.maximum_timeout,
            max(
                current_settings().react.minimum_timeout,
                self.srtt + 4 * self.rttvar,
            ),
        )

    @property
    def limit(self) -> int:
        """Return the concurrency ceiling after applying any router grant."""
        return max(1, int(min(self.cwnd, self.rwnd)))

    def grant(self, share: float) -> None:
        # Floor duty at 0.5 so task concurrency stays within twice the request-
        # slot grant.
        """Apply the router allocation and retain congestion estimates."""
        self.rwnd = max(1.0, share / max(DUTY_FLOOR, self.duty))
        self._notify()

    def task_done(self, model_s: float, task_s: float) -> None:
        """Update task duration estimates used by the concurrency controller."""
        if task_s <= 0:
            return
        d = min(1.0, max(0.05, model_s / task_s))
        self.duty_n += 1
        self.duty = d if self.duty_n == 1 else 0.9 * self.duty + 0.1 * d

    def ack(self, rtt: float) -> None:
        """Record latency and increase the congestion window."""
        if self.srtt is None:  # RFC 6298
            self.srtt, self.rttvar = rtt, rtt / 2
        else:
            self.rttvar = 0.75 * self.rttvar + 0.25 * abs(self.srtt - rtt)
            self.srtt = 0.875 * self.srtt + 0.125 * rtt
        self.acks += 1
        self.cwnd += 1.0 if self.cwnd < self.ssthresh else 1.0 / self.cwnd
        # An application-limited window does not keep growing (RFC 7661): past
        # twice the grant it would only describe capacity nobody measured.
        self.cwnd = min(self.cwnd, self.max_window, 2 * self.rwnd)
        self._notify()

    def loss(self, sent: float) -> None:
        """Back off the congestion window after a timed-out request."""
        self.losses += 1
        # With an explicit grant the router is the authority on capacity: a
        # timeout then means a slow or dead request (retransmitted, with
        # backoff), not a full network, and cutting below the grant would only
        # leave granted slots empty.
        if self.rwnd != math.inf:
            return
        # Losses of requests sent before the last cut belong to the window
        # already cut for; cutting again for each would collapse the window on
        # one burst (NewReno).
        if sent <= self.last_cut:
            return
        self.ssthresh = max(1.0, self.cwnd / 2)
        self.cwnd = self.ssthresh
        self.last_cut = time.monotonic()
        self.cuts += 1

    async def acquire(self) -> None:
        """Wait until the congestion window admits another request."""
        async with self._changed:
            await self._changed.wait_for(lambda: self.inflight < self.limit)
            self.inflight += 1

    def release(self) -> None:
        """Release an in-flight slot after the request completes."""
        self.inflight -= 1
        self._notify()

    def _notify(self) -> None:
        async def _n():
            async with self._changed:
                self._changed.notify_all()

        asyncio.get_running_loop().create_task(_n())

    def status(self) -> str:
        """Summarize current concurrency, latency, and timeout estimates."""
        ss = "inf" if self.ssthresh == math.inf else f"{self.ssthresh:.0f}"
        srtt = "-" if self.srtt is None else f"{self.srtt:.0f}s"
        rw = "-" if self.rwnd == math.inf else f"{self.rwnd:.0f}"
        return (
            f"cwnd={self.cwnd:.1f} rwnd={rw} "
            f"duty={self.duty:.2f} ssthresh={ss} "
            f"inflight={self.inflight} "
            f"srtt={srtt} rto={self.rto:.0f}s acks={self.acks} "
            f"losses={self.losses} "
            f"cuts={self.cuts}"
        )


class FixedWindow(Window):
    """Explicit episode cap; latency/accounting remain the original policy."""

    def __init__(self, concurrency: int) -> None:
        """Require a positive cap, independent of AIMD or router grants."""
        if concurrency < 1:
            raise ValueError("Concurrency must be positive")
        super().__init__(concurrency)
        self.concurrency = concurrency

    @property
    def limit(self) -> int:
        """Return the fixed episode cap, never the adaptive window."""
        return self.concurrency

    def status(self) -> str:
        """Label fixed operation without misrepresenting AIMD state."""
        return (
            f"fixed_concurrency={self.limit} inflight={self.inflight} "
            f"rto={self.rto:.0f}s losses={self.losses}"
        )
