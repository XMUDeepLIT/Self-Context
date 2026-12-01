r"""Run ordinary ReAct tasks over BrowseComp-Plus.

This is the "external harness" side of the proxy test. It speaks ordinary OpenAI
chat
completions, keeps an ordinary append-only message list, and parses an ordinary
`Action:` line -- exactly what a third-party ReAct agent does. The arm is chosen
only by
the `+mode` suffix on the model name, so passthrough / flat_xml / flat_xml runs
are the
same client code with one string changed. If the proxy is truly transparent,
this file
never needs to know which arm it is talking to.

Pacing is TCP congestion control with a task as the packet. There is no fixed
concurrency:
the number of episodes in flight is a congestion window that starts at 1, grows
by one per
successful request (slow start: doubling per round trip, then +1 per round trip
past
ssthresh), and is halved when a request times out. The timeout is TCP's adaptive
RTO
(SRTT + 4*RTTVAR over observed request latencies). A timed-out request is a lost
packet:
its whole episode is abandoned and the task goes back on the queue under a fresh
session,
with its RTO doubled (backoff), so a retried task starts from scratch exactly
like a first
try and the endpoints never see anything but ordinary requests. The window
therefore
settles near what the servers behind the router can actually serve, and several
runs
sharing one router converge to equal shares (AIMD).

With --router the window is also capped by an explicit grant, like TCP's
receiver window:
the client registers with the router (SYN), heartbeats its demand, and
deregisters when
done (FIN); the router answers with this client's max-min fair share of backend
request
slots. A task holds a slot only while its model call is out (not while tools
run), so the
share in requests is turned into a window in tasks by the measured duty cycle
(model time / task time). Timeouts stay as the fallback for what the router
cannot see,
such as other users' traffic on shared endpoints.

Run (proxy must be up):
    PYTHONPATH=src python -m self_context.engine.proxy.react_client \\
        --proxy http://127.0.0.1:8420/v1 --model deepseek+flat_xml --limit 4
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import io
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from self_context.engine.env_bcp import TOOLS_DOC, BCPEnv, load_tasks, prewarm
from self_context.engine.parse import parse_bcp_action

system_prompt = (
    "You are a research agent. You answer a "
    "question by searching a fixed corpus "
    "and reading documents, then submitting a short answer.\n\n"
    + TOOLS_DOC
    + "\n\nReply in exactly this shape, with the "
    "action on its own last line:\n\n"
    "Thought: what you make of the record so far and what to try next.\n"
    'Action: search {"query": "...", "k": 10}'
)

# ACM-style port: the original BCP harness and retrieval stay unchanged.
system_prompt += (
    "\n\nContext tools: Action: manage_context {} archives the conversation "
    "since the previous compression and replaces it with a summary. "
    'Action: query_memory {"summary_id": 1, "query": "..."} '
    "retrieves facts from the archived original. The first summary_id is 1."
)
MAX_TURNS = 30
# Output-token budget per episode (all model calls), an evaluation condition
# like MAX_TURNS:
# once spent, the episode ends with whatever the agent has submitted. 0 = none.
OUT_BUDGET = int(os.environ.get("REACT_OUT_BUDGET", "0") or 0)
THINKING = os.environ.get("REACT_THINKING", "0") == "1"

# Congestion control (seconds). RTO starts at RTO_INIT until the first latency
# sample and
# never drops below RTO_MIN; a retried task waits RTO * 2**attempt, capped at
# RTO_MAX.
RTO_INIT = float(os.environ.get("REACT_RTO_INIT", "600"))
# The floor is generous: with 128K contexts on saturated servers a healthy turn
# can take
# several minutes, and a false timeout throws away the whole task so far.
RTO_MIN = float(os.environ.get("REACT_RTO_MIN", "600"))
RTO_MAX = float(os.environ.get("REACT_RTO_MAX", "3600"))
# After MAX_ATTEMPTS lost attempts a task is marked "abnormal": recorded so the
# run can finish,
# then re-run as a gap (resume / the eval script's gap pass) until it has a real
# result.
MAX_ATTEMPTS = int(os.environ.get("REACT_MAX_ATTEMPTS", "3"))
# Rows that are not results: re-run on resume (eval_bcp_proxy_v3.sh does a gap
# pass).
GAPS = ("upstream_unreachable", "abnormal", "upstream_error")
DUTY_FLOOR = 0.5

# Native tool-calling variant: the same three tools, declared as OpenAI
# functions
# instead of described in prose. This is the shape Claude Code and most agent
# frameworks use, and the one where restoration must produce schema-valid calls.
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
    "You are a research agent. You answer a question by searching a fixed "
    "corpus and reading documents, then submitting a short answer with the "
    "finish tool. Work from evidence you have read."
)


class Lost(Exception):
    """Retain spent usage for a timed-out or failed episode."""

    def __init__(self, why: str, sent: float, ptok: int, ctok: int, turns: int):
        """Retain usage already spent by the failed task attempt."""
        super().__init__(why)
        self.why, self.sent, self.ptok, self.ctok, self.turns = (
            why,
            sent,
            ptok,
            ctok,
            turns,
        )


class Window:
    """Track Reno congestion, bounded request latency, and router admission."""

    def __init__(self, max_window: int = 0):
        """Initialize congestion, latency, and router-grant state."""
        self.cwnd = 1.0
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
        """Return the bounded RFC 6298 timeout from observed request latency."""
        if self.srtt is None:
            return RTO_INIT
        return min(RTO_MAX, max(RTO_MIN, self.srtt + 4 * self.rttvar))

    @property
    def limit(self) -> int:
        """Return the task window allowed by congestion and router grants."""
        return max(1, int(min(self.cwnd, self.rwnd)))

    def grant(self, share: float) -> None:
        """Translate a request-slot grant into task admission capacity."""
        # The duty cycle turns a share of request slots into a window of tasks.
        # Floor it at
        # 0.5 (window <= 2x share): when tasks wait on local tool work
        # (retrieval under the
        # GIL), measured duty collapses (0.12 seen), the window balloons (809
        # tasks for a
        # share of 97) and the extra tasks only queue for the tools -- a
        # feedback loop.
        self.rwnd = max(1.0, share / max(DUTY_FLOOR, self.duty))
        self._notify()

    def task_done(self, model_s: float, task_s: float) -> None:
        """Update the smoothed model-time fraction of a completed task."""
        if task_s <= 0:
            return
        d = min(1.0, max(0.05, model_s / task_s))
        self.duty_n += 1
        self.duty = d if self.duty_n == 1 else 0.9 * self.duty + 0.1 * d

    def ack(self, rtt: float) -> None:
        """Record a successful request and grow the congestion window."""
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
        """Halve an ungranted window once per lost request burst."""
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
        """Wait for task admission and reserve one in-flight slot."""
        async with self._changed:
            await self._changed.wait_for(lambda: self.inflight < self.limit)
            self.inflight += 1

    def release(self) -> None:
        """Release a task slot and wake blocked producers."""
        self.inflight -= 1
        self._notify()

    def _notify(self) -> None:
        async def _n():
            async with self._changed:
                self._changed.notify_all()

        asyncio.get_running_loop().create_task(_n())

    def status(self) -> str:
        """Render congestion, duty cycle, and latency for progress."""
        ss = "inf" if self.ssthresh == math.inf else f"{self.ssthresh:.0f}"
        srtt = "-" if self.srtt is None else f"{self.srtt:.0f}s"
        rw = "-" if self.rwnd == math.inf else f"{self.rwnd:.0f}"
        return (
            f"cwnd={self.cwnd:.1f} "
            f"rwnd={rw} "
            f"duty={self.duty:.2f} "
            f"ssthresh={ss} "
            f""
            f"inflight={self.inflight} "
            f"srtt={srtt} "
            f"rto={self.rto:.0f}s "
            f"acks={self.acks} "
            f"losses={self.losses} "
            f""
            f"cuts={self.cuts}"
        )


def _base(task: dict) -> dict:
    return {
        "task_id": task["task_id"],
        "question": task["question"],
        "gold_answer": task["answer"],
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
) -> dict:
    # One opaque key per episode attempt. A third-party harness would not send
    # this and
    # does not need to; this client does, so repeated runs of the same task --
    # and a
    # retried attempt after a lost one -- can never share a session.
    """Run one canonical BCP ReAct task with budgeted ACM context operations."""
    key = f"{model}:{task["task_id"]}" + (f":retry{attempt}" if attempt else "")
    env = BCPEnv(task, max_calls=MAX_TURNS)
    messages = [
        {"role": "system", "content": TOOLS_SYSTEM if tools else system_prompt},
        {"role": "user", "content": f"Question: {task["question"]}"},
    ]
    archives = []
    sessions, matches, modes = set(), [], set()
    ptok = ctok = 0
    n_text_only = 0  # tools declared but the reply carried none
    async with httpx.AsyncClient(
        timeout=None, trust_env=False, headers={"X-Self-Context-Episode": key}
    ) as client:
        for _ in range(MAX_TURNS):
            body = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0,
            }
            if not THINKING:
                # The harness owns this choice; the proxy forwards it in every
                # arm.
                body["chat_template_kwargs"] = {"enable_thinking": False}
            if tools:
                body["tools"] = TOOLS
            rto = min(RTO_MAX, win.rto * 2**attempt)
            sent = time.monotonic()
            try:
                r = await asyncio.wait_for(
                    client.post(f"{proxy}/chat/completions", json=body), rto
                )
            except TimeoutError:
                # Keep the native exception translation and
                # implicit traceback contract.
                # pylint: disable-next=raise-missing-from
                # Keep the native exception translation and
                # implicit traceback contract.
                # pylint: disable-next=raise-missing-from
                raise Lost(
                    f"timeout after {rto:.0f}s",
                    sent,
                    ptok,
                    ctok,
                    len(matches),
                    # Keep the native exception
                    # translation and implicit traceback
                    # contract.
                    # pylint: disable-next=raise-missing-from
                )
            except httpx.TransportError as exc:
                # Keep the native exception translation and
                # implicit traceback contract.
                # pylint: disable-next=raise-missing-from
                raise Lost(
                    f"transport {type(exc).__name__}",
                    sent,
                    ptok,
                    ctok,
                    len(matches),
                )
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
                # An episode that ends on a definite answer from the server is
                # still an
                # episode: it is scored as unanswered, and the reason is kept
                # (context
                # overflow -- the baseline's real failure mode on long tasks --
                # must stay
                # visible and is never retried away).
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
                    obs = await asyncio.to_thread(
                        env.step, f"{fn["name"]} {fn["arguments"]}"
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "content": obs,
                        }
                        # Load optional native
                        # dependencies only when this
                        # runtime path is used.
                        # pylint: disable-next=import-outside-toplevel
                    )
                    if env.done:
                        break
            else:
                # Load optional native dependencies only when
                # this runtime path is used.
                # pylint: disable-next=import-outside-toplevel
                import re

                m = re.search(
                    r"(?im)^\s*Action:\s*(manage_context|query_memory)"
                    r"\s*(\{.*\})\s*$",
                    text,
                )
                if m:
                    try:
                        args = json.loads(m.group(2))
                        if m.group(1) == "manage_context":
                            archived = messages[2:]
                            if not archived:
                                raise ValueError("nothing to compress")
                            transcript = json.dumps(
                                archived, ensure_ascii=False
                            )
                            prompt = (
                                "Original question: "
                                + task["question"]
                                + "\nConversation to compress:\n"
                                + transcript
                                + "\nCompress into a concise working memory: "
                                "established facts and identifiers, ruled-out"
                                " hypotheses, remaining questions, and "
                                "concrete next step. Output "
                                "<memory>...</memory>."
                            )
                        else:
                            sid = int(args["summary_id"])
                            if sid < 1 or sid > len(archives):
                                raise ValueError("unknown summary_id")
                            prompt = (
                                "Saved messages:\n"
                                + json.dumps(
                                    archives[sid - 1], ensure_ascii=False
                                )
                                + "\nRecall request: "
                                + str(args["query"])
                                + (
                                    "\nExtract relevant facts as concise bulle"
                                    "ts, preserving identifiers."
                                )
                            )
                        rr = await asyncio.wait_for(
                            client.post(
                                f"{proxy}/chat/completions",
                                json={
                                    "model": model,
                                    "messages": [
                                        {"role": "user", "content": prompt}
                                    ],
                                    "max_tokens": 4096,
                                    "temperature": 0,
                                    "chat_template_kwargs": {
                                        "enable_thinking": False
                                    },
                                },
                            ),
                            rto,
                        )
                        rr.raise_for_status()
                        result = rr.json()
                        usage = result.get("usage") or {}
                        ptok += usage.get("prompt_tokens", 0)
                        ctok += usage.get("completion_tokens", 0)
                        result_text = (
                            result["choices"][0]["message"].get("content") or ""
                        ).strip()
                        if not result_text:
                            # Load optional native
                            # dependencies only
                            # when this runtime
                            # path is used.
                            # pylint: disable-next=import-outside-toplevel
                            raise ValueError("empty memory response")
                        if m.group(1) == "manage_context":
                            # Persist the original BEFORE replacing any history;
                            # each attempt is isolated.
                            root = os.environ.get(
                                "ACM_ARCHIVE_DIR", "/tmp/acm-bcp-archives"
                            )
                            os.makedirs(root, exist_ok=True)
                            # Load optional native
                            # dependencies only
                            # when this runtime
                            # path is used.
                            # pylint: disable-next=import-outside-toplevel
                            import uuid

                            path = os.path.join(
                                root,
                                str(task["task_id"])
                                + "-"
                                + uuid.uuid4().hex
                                + ".json",
                                # Native
                                # failure
                                # boundary
                                # must
                                # preserve
                                # results and
                                # accounting
                                # for any
                                # error.
                                # pylint: disable-next=broad-exception-caught
                            )
                            # Commit the archive
                            # before replacing
                            # working history.
                            with open(path, "x", encoding="utf-8") as fh:  # noqa: ASYNC230
                                json.dump(archived, fh, ensure_ascii=False)
                            archives.append(archived)
                            messages = messages[:2]
                            obs = (
                                f"[summary_id: "
                                f"{len(archives)!s}] "
                                f"{result_text!s}"
                            )
                        else:
                            obs = (
                                f"[query_memory: "
                                f"summary_id={sid!s}] "
                                f"{result_text!s}"
                            )
                    # Convert memory transport or archive
                    # failures to native observations.
                    # Native failure boundary must
                    # preserve results and accounting for
                    # any error.
                    # pylint: disable-next=broad-exception-caught
                    except Exception as exc:  # noqa: BLE001
                        obs = (
                            "Memory tool error; no history was discarded: "
                            + str(exc)
                        )
                else:
                    action = parse_bcp_action(text) or ""
                    obs = (
                        await asyncio.to_thread(env.step, action)
                        if action
                        else "No action found. End with an Action: line."
                    )
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"Observation: {obs}"},
                ]
            if env.done:
                break
            if OUT_BUDGET and ctok >= OUT_BUDGET:
                break  # budget spent: the episode ends here
    return {
        **_base(task),
        "pred_answer": env.answer,
        "submitted": env.done,
        "error": None,
        "turns": len(matches),
        "tool_calls": env.n_calls,
        "out_budget_spent": bool(
            OUT_BUDGET and ctok >= OUT_BUDGET and not env.done
        ),
        "n_sessions": len(sessions - {None}),
        "matches": matches,
        "modes": sorted(m for m in modes if m),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "tools": tools,
        "n_text_only": n_text_only,
    }


async def run_all(tasks: list[dict], args: argparse.Namespace, arm: str) -> int:
    """Schedule task attempts under congestion and optional router grants."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        ThreadPoolExecutor(64)
    )  # retrieval runs off the loop
    win = Window(args.max_window)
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
        # Tokens burnt by lost attempts are the transport's cost, not the
        # method's: kept
        # apart from prompt_tokens so accounting compares like with like across
        # arms.
        r["retx_prompt_tokens"] = waste[t["task_id"], "p"]
        r["retx_completion_tokens"] = waste[t["task_id"], "c"]
        n_done += 1
        # Written as each episode finishes, so a crash mid-run loses at most the
        # episodes in flight, and a re-run resumes from here.
        if args.out:
            with open(args.out, "a", encoding=io.text_encoding(None)) as fh:
                fh.write(
                    json.dumps({**r, "model": args.model}, ensure_ascii=False)
                    + "\n"
                )
        if r.get("error"):
            print(f"  t{r["task_id"]:>4} ERROR {r["error"]}", flush=True)
        else:
            strong = sum(m == "strong" for m in r["matches"][1:])
            print(
                f" "
                f" "
                f"t{r["task_id"]:>4} "
                f"turns={r["turns"]:2d} "
                f"tools={r["tool_calls"]:2d} "
                f""
                f"sessions={r["n_sessions"]} "
                f"strong={strong}/{max(0, r["turns"] - 1)} "
                f""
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
            )
            win.task_done(clock.get("model_s", 0.0), time.monotonic() - t_start)
        except Lost as lost:
            win.loss(lost.sent)
            waste[t["task_id"], "p"] += lost.ptok
            waste[t["task_id"], "c"] += lost.ctok
            if retx:
                # Commit spent usage before admitting a replacement attempt.
                with open(retx, "a", encoding=io.text_encoding(None)) as fh:  # noqa: ASYNC230
                    fh.write(
                        json.dumps(
                            {
                                "task_id": t["task_id"],
                                "attempt": attempt,
                                "why": lost.why,
                                "turns": lost.turns,
                                "prompt_tokens": lost.ptok,
                                "completion_tokens": lost.ctok,
                                "window": win.status(),
                                "ts": time.time(),
                            }
                        )
                        + "\n"
                    )
            print(
                f"  t{t["task_id"]:>4} LOST try={attempt + 1} ({lost.why}) "
                f"turn {lost.turns}; {win.status()}",
                flush=True,
            )
            if attempt + 1 < MAX_ATTEMPTS:
                queue.append((t, attempt + 1))  # retransmit: back of the queue
            else:  # retries exhausted
                record(
                    {
                        **_base(t),
                        "pred_answer": None,
                        "submitted": False,
                        # Native failure boundary must
                        # preserve results and
                        # accounting for any error.
                        # pylint: disable-next=broad-exception-caught
                        "error": "abnormal",
                        "error_detail": f"{attempt + 1} "
                        f"lost "
                        f"attempts; "
                        f"last: "
                        f"{lost.why}",
                        "turns": 0,
                        "tool_calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    },
                    t,
                    attempt,
                )
            return
        # Record the failed episode without cancelling other task producers.
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001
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
                f" "
                f" "
                f"[{args.model}] "
                f"done={n_done} "
                f"queued={len(queue)} "
                f"{win.status()}",
                flush=True,
            )

    # Join the router's fair sharing (SYN), heartbeat demand, leave when done
    # (FIN).
    client_root = os.path.basename(
        os.path.dirname(os.path.abspath(args.out or "."))
    )
    cid = f"{client_root}:{arm}:{os.getpid()}"
    ctl = (
        httpx.AsyncClient(timeout=20, trust_env=False) if args.router else None
    )

    # Native failure boundary must preserve results and accounting for any
    # error.

    # pylint: disable-next=broad-exception-caught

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
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001 - the router being away is not fatal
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
    while queue or pending:
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        if not queue:  # wait for a finish (or a retransmit)
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            pending = {p for p in pending if not p.done()}
            continue
        await win.acquire()
        t, attempt = queue.popleft()
        task = asyncio.create_task(episode(t, attempt))
        task.add_done_callback(lambda _: win.release())
        pending.add(task)
        pending = {p for p in pending if not p.done()}
    tick.cancel()
    if ctl:
        beat.cancel()
        try:
            await ctl.delete(f"{args.router}/router/clients/{cid}")
        # Router deletion is best-effort; its lease expires after task
        # completion.
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001, S110
            pass
        await ctl.aclose()
    print(f"  [{args.model}] final {win.status()}", flush=True)
    return n_done


def main() -> None:
    """Parse launch options and run the congestion-paced BCP harness."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="http://127.0.0.1:8420/v1")
    ap.add_argument("--model", required=True, help="e.g. deepseek+flat_xml")
    ap.add_argument("--limit", type=int, default=4, help="0 = all tasks")
    ap.add_argument(
        "--tasks",
        default="tasks830.jsonl",
        help="task file under BCP_BUILD; tasks830.jsonl is"
        " the full BrowseComp-Plus "
        "set, tasks.jsonl the 200-task subset used during development",
    )
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="ignored: concurrency is the congestion "
        "window (kept for old scripts)",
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
        help="router base URL (e.g. "
        "http://127.0.0.1:8700): join its fair "
        "sharing "
        "and cap the window by the granted share",
    )
    ap.add_argument(
        "--priority",
        default="normal",
        choices=["high", "normal", "low"],
        help="router share class: high (iteration runs) is served first, low "
        "(repeat baselines) gets what is left",
    )
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--tools",
        action="store_true",
        help="declare search/get_document/finish as native tools",
    )
    args = ap.parse_args()

    all_tasks = load_tasks(args.tasks)
    # Native failure boundary must preserve results and accounting for any
    # error.
    # pylint: disable-next=broad-exception-caught
    tasks = (
        all_tasks[args.offset : args.offset + args.limit]
        if args.limit
        else all_tasks[args.offset :]
    )
    arm = "acm"
    # Resume: an episode already recorded for this arm is not re-run, unless it
    # is a gap
    # rather than a result -- the server was unreachable, or every attempt was
    # lost
    # ("abnormal"). Gaps are re-run; the last row per task wins downstream.
    done = set()
    if args.out and os.path.exists(args.out):
        with open(args.out, encoding=io.text_encoding(None)) as result_file:
            for line in result_file:
                try:
                    row = json.loads(line)
                # Skip unreadable resume rows without exposing their contents.
                # Native failure boundary must preserve
                # results and accounting for any error.
                # pylint: disable-next=broad-exception-caught
                except Exception:  # noqa: BLE001, S112
                    continue
                if row.get("arm") != arm:
                    continue
                if row.get("error") not in GAPS:
                    done.add(
                        row["task_id"]
                    )  # Never discard an earlier valid outcome.
    tasks = [t for t in tasks if t["task_id"] not in done]
    print(
        f"  [{args.model}] {len(tasks)} to run, {len(done)} already done",
        flush=True,
    )
    prewarm()
    t0 = time.time()
    n = asyncio.run(run_all(tasks, args, arm))
    print(f"  [{args.model}] {n} episodes in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
