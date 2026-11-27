"""ReAct client for BrowseComp-Plus with adaptive request concurrency."""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# Direct-file CLI execution installs its package path above.
# pylint: disable-next=wrong-import-position
from self_context.engine.env_bcp import TOOLS_DOC, BCPEnv, load_tasks, prewarm

# pylint: disable-next=wrong-import-position
from self_context.engine.parse import parse_bcp_action

# Direct-file CLI execution installs its package path above.
# pylint: disable-next=wrong-import-position
from self_context.engine.proxy.react_recording import (
    EpisodeObserver,
    ReactJournal,
    observe,
    observed_tool_step,
)

# pylint: disable-next=wrong-import-position
from self_context.engine.proxy.settings import (
    current_settings,
    initialize_settings,
)

# pylint: disable-next=wrong-import-position
from self_context.providers.full_journal import (
    REQUEST_CONTEXT,
    _exception_fields,
)

SYSTEM = (
    (
        "You are a research agent. You answer a question by searching a "
        "fixed corpus and reading documents, then submitting a short "
        "answer.\n\n"
    )
    + TOOLS_DOC
    + (
        "\n\nReply in exactly this shape, with the action on its own last "
        "line:\n\nThought: what you make of the record so far and what to "
        'try next.\nAction: search {"query": "...", "k": 10}'
    )
)

_LOGGER = logging.getLogger(__name__)


MAX_TURNS = 30
# Output-token budget across all calls; zero disables the limit.

# Congestion control (seconds). RTO starts at RTO_INIT until the first latency
# sample and
# never drops below RTO_MIN; a retried task waits RTO * 2**attempt, capped at
# RTO_MAX.
# The floor is generous: with 128K contexts on saturated servers a healthy turn
# can take
# several minutes, and a false timeout throws away the whole task so far.
# Record exhausted retries as abnormal so resume can retry the gap.
# Retry these non-result rows on resume.
RUN_ID = str(time.time_ns())
GAPS = ("upstream_unreachable", "abnormal")


def resume_gaps() -> tuple[str, ...]:
    """Non-result rows retried by the selected client policy."""
    return GAPS + (
        ("upstream_error",)
        if current_settings().react.retry_upstream_errors
        else ()
    )


def episode_key(model: str, task_id: str, attempt: int = 0) -> str:
    """Select stable main IDs or process-isolated ablation episode IDs."""
    key = f"{model}:{task_id}"
    if current_settings().react.process_session_ids:
        key += f":{RUN_ID}"
    return key + (f":retry{attempt}" if attempt else "")


def update_completed_task_ids(done: set, row: dict, arm: str) -> None:
    """Apply one resume row without changing the selected conflict policy."""
    if row.get("arm") != arm:
        return
    if row.get("error") not in resume_gaps():
        done.add(row["task_id"])
    elif not current_settings().react.resume_success_wins:
        done.discard(row["task_id"])


DUTY_FLOOR = 0.5

# Declare the retrieval tools as OpenAI functions for schema-validated calls.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the corpus. Returns up to k results, "
            "each with a docid, a score and a snippet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document",
            "description": "Read a window of one document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "docid": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "num_lines": {"type": "integer"},
                },
                "required": ["docid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Submit the final, short answer.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    },
]
TOOLS_SYSTEM = (
    "You are a research agent. You answer a question by searching a "
    "fixed corpus and reading documents, then submitting a short answer "
    "with the finish tool. Work from evidence you have read."
)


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
        # twice the
        # grant it would only describe capacity nobody measured.
        self.cwnd = min(self.cwnd, self.max_window, 2 * self.rwnd)
        self._notify()

    def loss(self, sent: float) -> None:
        """Back off the congestion window after a timed-out request."""
        self.losses += 1
        # With an explicit grant the router is the authority on capacity: a
        # timeout then
        # means a slow or dead request (retransmitted, with backoff), not a full
        # network,
        # and cutting below the grant would only leave granted slots empty.
        if self.rwnd != math.inf:
            return
        # Losses of requests sent before the last cut belong to the window
        # already cut
        # for; cutting again for each would collapse the window on one burst
        # (NewReno).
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


def _base(task: dict) -> dict:
    return {
        "task_id": task["task_id"],
        "question": task["question"],
        "gold_answer": task["answer"],
    }


async def _run_one(
    task: dict,
    proxy: str,
    model: str,
    max_tokens: int,
    tools: bool,
    win: Window,
    attempt: int = 0,
    clock: dict | None = None,
    *,
    env: BCPEnv,
    messages: list[dict],
    observer: EpisodeObserver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    # Use a fresh session key for each episode attempt.
    """Run one BrowseComp episode and retain its usage and outcome."""
    key = episode_key(model, task["task_id"], attempt)
    sessions, matches, modes = set(), [], set()
    ptok = ctok = 0
    n_text_only = 0  # tools declared but the reply carried none
    async with httpx.AsyncClient(
        timeout=None,
        trust_env=False,
        headers={"X-Self-Context-Episode": key},
        **({"transport": transport} if transport is not None else {}),
    ) as client:
        for _ in range(MAX_TURNS):
            body = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0,
            }
            if not current_settings().react.thinking:
                # The harness owns this choice; the proxy forwards it in every
                # arm.
                body["chat_template_kwargs"] = {"enable_thinking": False}
            if tools:
                body["tools"] = TOOLS
            rto = min(
                current_settings().react.maximum_timeout, win.rto * 2**attempt
            )
            sent = time.monotonic()
            try:
                r = await asyncio.wait_for(
                    client.post(f"{proxy}/chat/completions", json=body), rto
                )
            except TimeoutError as exc:
                raise Lost(
                    f"timeout after {rto:.0f}s", sent, ptok, ctok, len(matches)
                ) from exc
            except httpx.TransportError as exc:
                raise Lost(
                    f"transport {type(exc).__name__}",
                    sent,
                    ptok,
                    ctok,
                    len(matches),
                ) from exc
            if r.status_code != 200:
                err = r.text[:300]
                if "context length" in err or "longer than" in err:
                    kind = "context_overflow"
                elif (
                    r.status_code >= 500
                    or r.status_code in (408, 429)
                    or "ConnectError" in err
                ):
                    raise Lost(
                        f"{r.status_code} {err[:120]}",
                        sent,
                        ptok,
                        ctok,
                        len(matches),
                    )
                else:
                    kind = "upstream_error"
                # Record definite server errors as unanswered results rather
                # than retrying them.
                return {
                    **_base(task),
                    "pred_answer": env.answer,
                    "submitted": env.done,
                    "error": kind,
                    "error_detail": f"{r.status_code} {err}",
                    "turns": len(matches),
                    "tool_calls": env.n_calls,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "n_sessions": len(sessions - {None}),
                    "matches": matches,
                }
            win.ack(time.monotonic() - sent)
            if clock is not None:
                clock["model_s"] = (
                    clock.get("model_s", 0.0) + time.monotonic() - sent
                )
            sessions.add(r.headers.get("x-self-context-session"))
            matches.append(r.headers.get("x-self-context-match"))
            modes.add(r.headers.get("x-self-context-mode"))
            data = r.json()
            u = data.get("usage") or {}
            ptok += u.get("prompt_tokens", 0)
            ctok += u.get("completion_tokens", 0)
            msg = data["choices"][0]["message"]
            text = msg.get("content") or ""
            if tools:
                calls = msg.get("tool_calls") or []
                if not calls:
                    n_text_only += 1
                    messages += [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": "Call a tool."},
                    ]
                    continue
                messages.append(
                    {
                        "role": "assistant",
                        "content": text or None,
                        "tool_calls": calls,
                    }
                )
                for c in calls:
                    fn = c["function"]
                    action = f"{fn["name"]} {fn["arguments"]}"

                    def append_native_result(
                        obs: str, call_id=c["id"], messages=messages
                    ) -> None:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": obs,
                            }
                        )

                    if observer is not None:
                        await observed_tool_step(
                            env, action, observer, append_native_result, c["id"]
                        )
                    else:
                        obs = await asyncio.to_thread(env.step, action)
                        append_native_result(obs)
                    if env.done:
                        break
            else:
                action = parse_bcp_action(text) or ""

                def append_text_result(
                    obs: str, messages=messages, text=text
                ) -> None:
                    if observer is None:
                        messages.append({"role": "assistant", "content": text})
                    messages.append(
                        {"role": "user", "content": f"Observation: {obs}"}
                    )

                if observer is not None:
                    messages.append({"role": "assistant", "content": text})
                if observer is not None and action:
                    await observed_tool_step(
                        env, action, observer, append_text_result
                    )
                else:
                    obs = (
                        await asyncio.to_thread(env.step, action)
                        if action
                        else "No action found. End with an Action: line."
                    )
                    append_text_result(obs)
                    if observer is not None:
                        observe(
                            observer, {"event": "no_action", "observation": obs}
                        )
            if env.done:
                break
            if (
                current_settings().react.output_token_budget
                and ctok >= current_settings().react.output_token_budget
            ):
                break  # budget spent: the episode ends here
    return {
        **_base(task),
        "pred_answer": env.answer,
        "submitted": env.done,
        "error": None,
        "turns": len(matches),
        "tool_calls": env.n_calls,
        "out_budget_spent": bool(
            current_settings().react.output_token_budget
            and ctok >= current_settings().react.output_token_budget
            and not env.done
        ),
        "n_sessions": len(sessions - {None}),
        "matches": matches,
        "modes": sorted(m for m in modes if m),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "tools": tools,
        "n_text_only": n_text_only,
    }


async def run_one(
    task: dict,
    proxy: str,
    model: str,
    max_tokens: int,
    tools: bool,
    win: Window,
    attempt: int = 0,
    clock: dict | None = None,
    *,
    observer: EpisodeObserver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    """Run one attempt and optionally publish its actual final mutable history.

    The callback receives detached data on success, failure and cancellation.
    It is invoked after the last appended tool result, not inferred from the
    preceding HTTP request. No tools are reexecuted for recording.
    """
    messages = [
        {"role": "system", "content": TOOLS_SYSTEM if tools else SYSTEM},
        {"role": "user", "content": f"Question: {task["question"]}"},
    ]
    result, error = None, None
    context = {
        "task_id": task["task_id"],
        "attempt": attempt,
        "model": model,
        "episode": episode_key(model, task["task_id"], attempt),
    }
    token = REQUEST_CONTEXT.set(context) if observer is not None else None
    try:
        if isinstance(observer, ReactJournal):
            transport = observer.transport(transport)
        observe(
            observer, {"event": "episode_attempt_start", "context": context}
        )
        env = BCPEnv(task, max_calls=MAX_TURNS)
        result = await _run_one(
            task,
            proxy,
            model,
            max_tokens,
            tools,
            win,
            attempt,
            clock,
            env=env,
            messages=messages,
            observer=observer,
            transport=transport,
        )
        return result
    except BaseException as exc:
        error = _exception_fields(exc)
        observe(
            observer,
            {"event": "episode_attempt_error", "context": context, **error},
        )
        raise
    finally:
        try:
            observe(
                observer,
                {
                    "event": "episode_attempt_end",
                    "context": context,
                    "harness_messages": messages,
                    "result": result,
                    "error": error,
                    "history_observed": True,
                    "attempt_completed": result is not None,
                },
            )
        finally:
            if token is not None:
                REQUEST_CONTEXT.reset(token)


def _append_jsonl(path: str, row: dict) -> None:
    """Append one complete journal row before continuing episode bookkeeping."""
    with open(path, "a", encoding="utf-8") as journal:
        journal.write(json.dumps(row) + "\n")


async def run_all(
    tasks: list[dict],
    args,
    arm: str,
    *,
    observer: EpisodeObserver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Schedule episodes with adaptive concurrency and append completed rows."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        ThreadPoolExecutor(64)
    )  # retrieval runs off the loop
    concurrency = getattr(args, "concurrency", None)
    if concurrency is not None and (concurrency < 1 or args.router):
        raise ValueError(
            "Fixed concurrency must be positive and cannot use a router"
        )
    if concurrency is not None and args.max_window not in (0, concurrency):
        raise ValueError("--max-window must be absent or match --concurrency")
    win = (
        FixedWindow(concurrency)
        if concurrency is not None
        else Window(args.max_window)
    )
    observe(
        observer,
        {
            "event": "client_configuration",
            "concurrency": concurrency,
            "adaptive": concurrency is None,
            "max_window": args.max_window,
            "model": args.model,
            "task_count": len(tasks),
        },
    )
    queue: collections.deque[tuple[dict, int]] = collections.deque(
        (t, 0) for t in tasks
    )
    waste = collections.Counter()  # tokens spent on lost attempts, per task
    pending: set[asyncio.Task] = set()
    n_done = 0
    retx = (
        os.path.join(os.path.dirname(args.out), f"retx_{arm}.jsonl")
        if args.out
        else ""
    )

    def record(r: dict, t: dict, attempt: int) -> None:
        nonlocal n_done
        r["arm"] = arm
        r["attempts"] = attempt + 1
        # Track lost-attempt token usage separately from completed-attempt
        # usage.
        r["retx_prompt_tokens"] = waste[t["task_id"], "p"]
        r["retx_completion_tokens"] = waste[t["task_id"], "c"]
        n_done += 1
        # Written as each episode finishes, so a crash mid-run loses at most the
        # episodes in flight, and a re-run resumes from here.
        if args.out:
            with open(args.out, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({**r, "model": args.model}, ensure_ascii=False)
                    + "\n"
                )
        if r.get("error"):
            print(f"  t{r["task_id"]:>4} ERROR {r["error"]}", flush=True)
        else:
            strong = sum(m == "strong" for m in r["matches"][1:])
            print(
                f"  t{r["task_id"]:>4} turns={r["turns"]:2d} "
                f"tools={r["tool_calls"]:2d} "
                f"sessions={r["n_sessions"]} "
                f"strong={strong}/{max(0, r["turns"] - 1)} "
                f"try={attempt + 1} pred={str(r["pred_answer"])[:30]!r} "
                f"gold={r["gold_answer"][:24]!r}",
                flush=True,
            )

    async def episode(t: dict, attempt: int) -> None:
        clock, t_start = {}, time.monotonic()
        try:
            r = await run_one(
                t,
                args.proxy,
                args.model,
                args.max_tokens,
                args.tools,
                win,
                attempt,
                clock,
                **(
                    {"observer": observer, "transport": transport}
                    if observer is not None or transport is not None
                    else {}
                ),
            )
            win.task_done(clock.get("model_s", 0.0), time.monotonic() - t_start)
        except Lost as lost:
            win.loss(lost.sent)
            waste[t["task_id"], "p"] += lost.ptok
            waste[t["task_id"], "c"] += lost.ctok
            if retx:
                _append_jsonl(
                    retx,
                    {
                        "task_id": t["task_id"],
                        "attempt": attempt,
                        "why": lost.why,
                        "turns": lost.turns,
                        "prompt_tokens": lost.ptok,
                        "completion_tokens": lost.ctok,
                        "window": win.status(),
                        "ts": time.time(),
                    },
                )
            print(
                f"  t{t["task_id"]:>4} LOST try={attempt + 1} ({lost.why}) "
                f"turn {lost.turns}; {win.status()}",
                flush=True,
            )
            if attempt + 1 < current_settings().react.max_attempts:
                queue.append((t, attempt + 1))  # retransmit: back of the queue
            else:  # retries exhausted
                record(
                    {
                        **_base(t),
                        "pred_answer": None,
                        "submitted": False,
                        "error": "abnormal",
                        "error_detail": f"{attempt + 1} "
                        f"lost attempts; last: {lost.why}",
                        "turns": 0,
                        "tool_calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    },
                    t,
                    attempt,
                )
            return
        # Preserve per-episode failure isolation and retry accounting.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:
            _LOGGER.debug("BrowseComp episode failed", exc_info=True)
            r = {
                **_base(t),
                "pred_answer": None,
                "submitted": False,
                "error": "upstream_unreachable",
                "error_detail": repr(exc)[:300],
                "turns": 0,
                "tool_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        record(r, t, attempt)

    async def ticker() -> None:
        while True:
            await asyncio.sleep(60)
            print(
                f"  [{args.model}] done={n_done} "
                f"queued={len(queue)} {win.status()}",
                flush=True,
            )

    # Join the router's fair sharing (SYN), heartbeat demand, leave when done
    # (FIN).
    output_directory_name = os.path.basename(
        os.path.dirname(os.path.abspath(args.out or "."))
    )
    cid = f"{output_directory_name}:{arm}:{os.getpid()}"
    ctl = (
        httpx.AsyncClient(timeout=20, trust_env=False) if args.router else None
    )

    async def heartbeat() -> None:
        demand = (len(queue) + win.inflight) * win.duty
        try:
            r = await ctl.post(
                f"{args.router}/router/clients/{cid}",
                json={
                    "model": args.model,
                    "demand": demand,
                    "priority": getattr(args, "priority", "normal"),
                },
            )
            if r.status_code == 200:
                win.grant(r.json()["share"])
        # Isolate one episode or router failure while retaining other work.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:
            _LOGGER.debug("Router heartbeat failed", exc_info=True)
            print(
                f"  [{args.model}] router heartbeat failed: {exc!r}", flush=True
            )

    async def heartbeats() -> None:
        while True:
            await asyncio.sleep(10)
            await heartbeat()

    beat = None
    if ctl:
        await heartbeat()
        beat = asyncio.create_task(heartbeats())
    tick = asyncio.create_task(ticker())

    def reap() -> None:
        nonlocal pending
        if observer is not None:
            for completed in pending:
                if completed.done():
                    completed.result()
        pending = {p for p in pending if not p.done()}

    try:
        while queue or pending:
            if not queue:  # wait for a finish (or a retransmit)
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                reap()
                continue
            await win.acquire()
            t, attempt = queue.popleft()
            task = asyncio.create_task(episode(t, attempt))
            task.add_done_callback(lambda _: win.release())
            pending.add(task)
            reap()
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        tick.cancel()
        if beat:
            beat.cancel()
    tick.cancel()
    if ctl:
        beat.cancel()
        try:
            await ctl.delete(f"{args.router}/router/clients/{cid}")
        # Isolate one episode or router failure while retaining other work.
        # pylint: disable-next=broad-exception-caught
        except Exception:
            _LOGGER.debug("Router lease cleanup failed", exc_info=True)
        await ctl.aclose()
    print(f"  [{args.model}] final {win.status()}", flush=True)
    return n_done


def main() -> None:
    """Run the standalone BrowseComp client from command-line configuration."""
    initialize_settings(os.environ)
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="http://127.0.0.1:8420/v1")
    ap.add_argument("--model", required=True, help="e.g. deepseek+self_context")
    ap.add_argument("--limit", type=int, default=4, help="0 = all tasks")
    ap.add_argument(
        "--tasks",
        default="tasks830.jsonl",
        help=(
            "task file under BCP_BUILD; tasks830.jsonl is the full "
            "BrowseComp-Plus set, tasks.jsonl the 200-task subset used "
            "during development"
        ),
    )
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help=(
            "ignored: concurrency is the congestion window (kept for old "
            "scripts)"
        ),
    )
    ap.add_argument(
        "--max-window",
        type=int,
        default=0,
        help="optional ceiling on the congestion window; 0 = none",
    )
    ap.add_argument(
        "--router",
        default="",
        help=(
            "router base URL (e.g. http://127.0.0.1:8700): join its fair "
            "sharing and cap the window by the granted share"
        ),
    )
    ap.add_argument(
        "--priority",
        default="normal",
        choices=["high", "normal", "low"],
        help="router share class: high (iteration runs) is served first, low "
        "(repeat baselines) gets what is left",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Opt-in fixed episode cap (incompatible with --router)",
    )
    ap.add_argument(
        "--record-dir",
        type=Path,
        help="Fresh full request/tool/final-history recording directory",
    )
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--tools",
        action="store_true",
        help="declare search/get_document/finish as native tools",
    )
    args = ap.parse_args()

    if args.concurrency is not None and (args.concurrency < 1 or args.router):
        ap.error(
            "--concurrency must be positive and cannot be combined "
            "with --router"
        )
    if args.concurrency is not None and args.max_window not in (
        0,
        args.concurrency,
    ):
        ap.error("--max-window must be absent or match --concurrency")
    if args.record_dir is not None and args.out and Path(args.out).exists():
        ap.error(
            "Recorded runs require a fresh --out; "
            "do not append to active or old results"
        )
    observer = (
        ReactJournal(args.record_dir) if args.record_dir is not None else None
    )
    if observer is not None and args.out:
        # Reserve summaries exclusively too: two fresh record dirs must not
        # accidentally share an active results file.
        with Path(args.out).open("x", encoding="utf-8"):
            pass
    all_tasks = load_tasks(args.tasks)
    tasks = (
        all_tasks[args.offset : args.offset + args.limit]
        if args.limit
        else all_tasks[args.offset :]
    )
    arm = args.model.rpartition("+")[2]
    # Resume: an episode already recorded for this arm is not re-run, unless it
    # is a gap
    # rather than a result -- the server was unreachable, or every attempt was
    # lost
    # ("abnormal"). Gaps are re-run; the last row per task wins downstream.
    done = set()
    if args.out and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as previous_results:
            previous_lines = previous_results.readlines()
        for line in previous_lines:
            try:
                row = json.loads(line)
            except (KeyError, TypeError, ValueError):
                continue
            update_completed_task_ids(done, row, arm)
    tasks = [t for t in tasks if t["task_id"] not in done]
    print(
        f"  [{args.model}] {len(tasks)} to run, {len(done)} already done",
        flush=True,
    )
    prewarm()
    t0 = time.time()
    n = asyncio.run(
        run_all(
            tasks, args, arm, **({"observer": observer} if observer else {})
        )
    )
    print(f"  [{args.model}] {n} episodes in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
