"""Run SPELL on BrowseComp-Plus with one JVM per question.

The shared scheduler uses the fixed corpus, greedy decoding with thinking off,
a 30-turn budget (depth 31), the 131072-token window gate, and the BCP judge.
Every model call uses the router's normal-priority lane.

Completed attempts append to episodes.jsonl and update progress.json. Only
infrastructure gaps are retried up to --passes; context overflow, depth limits,
and native SPELL stops remain results. The two launch scripts select the model
and jobs directory without changing the task loop or native request format.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import signal
import subprocess
import time

SB = os.environ["SELF_CONTEXT_SPELL_BASELINE"]
HERE = os.path.join(SB, "bcp")
ENGINE_ROOT = os.environ["SELF_CONTEXT_ENGINE"]
TASKS = os.environ["SELF_CONTEXT_TASKS830_JSONL"]
PY = os.environ["SELF_CONTEXT_PYTHON"]
GAPS = ("abnormal", "upstream_unreachable")
ARM = "spell"
MODEL = "Qwen3.8-27B"

PROMPT = (
    "Answer the question below by researching a fixed document "
    "corpus. The corpus is reachable only through the `bcp` "
    "namespace. Work from evidence you have read.\n"
    "\n"
    '  (bcp/search "query")              search the corpus: up to 10 '
    "results, each with a docid, a\n"
    '  (bcp/search "query" {{:k 20}})      score and a snippet (the '
    "head of the document); k is capped at 20\n"
    '  (bcp/get-document "12345")        read lines 1-150 of one '
    "document\n"
    '  (bcp/get-document "12345" {{:start-line 151 :num-lines 150}})\n'
    "                                    long windows are cut; ask "
    "for a later start line to continue\n"
    '  (bcp/finish "answer")             submit the final answer\n'
    "\n"
    'When you have the answer, submit it with (bcp/finish "<short '
    "answer>\") and return that as the program's final value. Keep the "
    "answer as short as possible -- just the entity, number or phrase "
    "asked for.\n"
    "\n"
    "Question: {question}"
)


def now() -> str:
    """Return the local progress timestamp used by the BCP row format."""
    return time.strftime("%m-%d %H:%M")


def load_rows(path: str) -> dict:
    """Recover the last recorded SPELL row for each task from an append log."""
    last = {}
    if os.path.exists(path):
        with open(path, encoding=io.text_encoding(None)) as row_file:
            for line in row_file:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("arm") == ARM:
                    last[str(r["task_id"])] = r
    return last


def write_json_atomic(path: str, obj: dict) -> None:
    """Replace the progress document only after its full JSON is written."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding=io.text_encoding(None)) as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def classify(
    resp: dict | None, tools: list[dict], timed_out: bool, out_tail: str
) -> tuple[str | None, str]:
    """Separate native results from retryable infrastructure gaps."""
    if timed_out:
        return "abnormal", "per-question wall clock exceeded"
    if resp is None:
        return (
            "abnormal",
            "no spell response (JVM/bundle failure): " + out_tail[-300:],
        )
    infra_tools = [t for t in tools if t.get("infra")]
    calls = int(
        (((resp.get("usage") or {}).get("total") or {}).get("calls")) or 0
    )
    ovf_blob = str(resp.get("error") or "") + json.dumps(
        resp.get("error_data") or {}, ensure_ascii=False
    )
    if (
        not resp.get("ok")
        and not infra_tools
        and (
            "longer than the model's context length" in ovf_blob
            or "maximum context length" in ovf_blob
        )
    ):
        # checked before the no-call rule: an overflow on the very first call
        # (the 128K gate's
        # 400) is a result like any other overflow, not an infrastructure gap
        return "context_overflow", str(resp.get("error") or "")[:300]
    if calls == 0:
        return "abnormal", "no model call: " + str(resp.get("error"))[:300]
    if infra_tools:
        return "abnormal", f"{len(infra_tools)} search-service failure(s)"
    if resp.get("ok"):
        return None, ""
    err = str(resp.get("error") or "")
    data = resp.get("error_data") or {}
    blob = err + " " + json.dumps(data, ensure_ascii=False)
    status = data.get("status") if isinstance(data, dict) else None
    if (
        "longer than the model's context length" in blob
        or "maximum context length" in blob
    ):
        return "context_overflow", err[:300]
    if isinstance(status, int) and (status >= 500 or status == 429):
        return "abnormal", f"router {status} after spell retries: {err[:200]}"
    if isinstance(status, int) and 400 <= status < 500:
        return "upstream_error", f"{status} {blob[:300]}"
    low = blob.lower()
    if not resp.get("error_type") and any(
        s in low
        for s in (
            "connectexception",
            "httptimeoutexception",
            "httpconnecttimeout",
            "ioexception",
            "connection reset",
            "connection refused",
            "outofmemoryerror",
            "window_gate",
        )
    ):
        return "abnormal", "transport: " + err[:300]
    error_type = resp.get("error_type")
    return (
        None,
        f"spell error {error_type}: {err[:300]}",
    )  # Spell's own stop: a result


class Runner:
    """Schedule SPELL JVM tasks, persist rows, and retry infrastructure gaps."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        model: str = MODEL,
        jobs_root: str | None = None,
    ) -> None:
        """Prepare run-owned task files and recover previously recorded rows."""
        self.model = model
        self.args = args
        self.out = (
            os.path.join(ENGINE_ROOT, "results_proxy", args.tag)
            if not args.out
            else args.out
        )
        self.jobs = os.path.join(
            jobs_root if jobs_root is not None else os.path.join(HERE, "jobs"),
            args.tag,
        )
        os.makedirs(self.out, exist_ok=True)
        os.makedirs(self.jobs, exist_ok=True)
        self.ep_path = os.path.join(self.out, "episodes.jsonl")
        self.rows = load_rows(self.ep_path)
        self.total = 0
        self.lock = asyncio.Lock()
        self.judge_proc = None
        self.since_judge = 0

    # -------------------------------------------------------------- bookkeeping
    def progress(self, final: bool = False) -> None:
        """Publish completed rows and remaining infrastructure gaps."""
        done = sum(1 for r in self.rows.values() if r.get("error") not in GAPS)
        errs = sum(1 for r in self.rows.values() if r.get("error") in GAPS)
        p = {
            "total": self.total,
            "done": done,
            "errors": errs,
            "updated": now(),
        }
        if final:
            p["finished"] = True
        write_json_atomic(os.path.join(self.out, "progress.json"), p)

    async def record(self, row: dict) -> None:
        """Persist rows and publish progress under the task lock."""
        async with self.lock:
            # Commit the attempt row before publishing its progress.
            with open(self.ep_path, "a", encoding=io.text_encoding(None)) as f:  # noqa: ASYNC230
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.rows[str(row["task_id"])] = row
            self.progress()
            self.since_judge += 1
            if (
                self.args.judge_every
                and self.since_judge >= self.args.judge_every
            ):
                self.maybe_judge()

    def maybe_judge(self) -> None:
        """Start one judge process for newly completed rows."""
        if self.judge_proc is not None and self.judge_proc.poll() is None:
            return
        self.since_judge = 0
        with open(
            os.path.join(self.jobs, "judge.log"),
            "a",
            encoding=io.text_encoding(None),
        ) as judge_log:
            self.judge_proc = subprocess.Popen(
                [PY, os.path.join(HERE, "judge_low.py"), "--results", self.out],
                stdout=judge_log,
                stderr=subprocess.STDOUT,
            )

    # -------------------------------------------------------------- one
    # question
    async def run_one(self, task: dict, sem: asyncio.Semaphore) -> None:
        """Run one JVM task within its native time and step limits."""
        async with sem:
            tid = str(task["task_id"])
            d = os.path.join(self.jobs, tid)
            n = 1
            while os.path.exists(os.path.join(d, f"try{n}")):
                n += 1
            td = os.path.join(d, f"try{n}")
            os.makedirs(td)
            req = {
                "mode": "spell",
                "model": f"openai-chat-tc:{self.model}",
                "agent_profile": os.path.join(HERE, "bcp-tc.agent.edn"),
                "prompt": PROMPT.format(question=task["question"].strip()),
                "budget": 0,
                "depth": self.args.depth,
            }
            if self.args.trace:
                req.update(
                    trace=True, trace_dir=os.path.join(td, "spell-trace")
                )
            rq, rs, out = (
                os.path.join(td, x)
                for x in ("request.json", "response.json", "out.txt")
            )
            tl, af = (
                os.path.join(td, "tools.jsonl"),
                os.path.join(td, "answer.txt"),
            )
            # Publish the whole request before the child can read it.
            with open(rq, "w", encoding=io.text_encoding(None)) as request_file:  # noqa: ASYNC230
                json.dump(req, request_file, ensure_ascii=False, indent=1)
            env = dict(os.environ)
            for k in (
                "http_proxy",
                "https_proxy",
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "all_proxy",
            ):
                env.pop(k, None)
            env.update(
                {
                    "SPELL_CHAT_BASE_URL": self.args.gate,
                    "SPELL_CHAT_API_KEY": os.environ["OPENAI_API_KEY"],
                    "SPELL_CHAT_EXTRA_HEADERS": json.dumps(
                        {"x-router-priority": "normal"}
                    ),
                    "SPELL_CHAT_EXTRA_BODY": json.dumps(
                        {
                            "temperature": 0,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                    ),
                    "SPELL_CHAT_MAX_TOKENS": str(self.args.max_tokens),
                    "SPELL_CHAT_TIMEOUT_SEC": "7200",
                    "SPELL_BCP_URL": self.args.search_url,
                    "SPELL_BCP_TOOL_LOG": tl,
                    "SPELL_BCP_ANSWER_FILE": af,
                    "NO_PROXY": "*",
                    "no_proxy": "*",
                    "SPELL_R": self.args.spell_root,
                }
            )
            t0 = time.time()
            timed_out = False
            # Keep the child log descriptor alive through process completion.
            with open(out, "w", encoding=io.text_encoding(None)) as fo:  # noqa: ASYNC230
                proc = await asyncio.create_subprocess_exec(
                    os.path.join(HERE, "spell-bench-local"),
                    "--request",
                    rq,
                    "--response",
                    rs,
                    stdout=fo,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=td,
                    start_new_session=True,
                )
                try:
                    await asyncio.wait_for(proc.wait(), self.args.wall)
                except TimeoutError:
                    timed_out = True
                    os.killpg(
                        proc.pid, signal.SIGKILL
                    )  # our own child JVM only
                    await proc.wait()
            wall = time.time() - t0
            resp = None
            try:
                # Read the native response before classifying this attempt.
                with open(rs, encoding=io.text_encoding(None)) as response_file:  # noqa: ASYNC230
                    resp = json.load(response_file)
            except (OSError, ValueError):
                pass
            tools = []
            if os.path.exists(tl):
                # Collect the completed native tool log without yielding midway.
                with open(tl, encoding=io.text_encoding(None)) as tool_file:  # noqa: ASYNC230
                    for line in tool_file:
                        try:
                            tools.append(json.loads(line))
                        except ValueError:
                            pass
            out_tail = ""
            if os.path.exists(out):
                # Capture terminal diagnostics in the same attempt finalization.
                with open(  # noqa: ASYNC230
                    out, errors="replace", encoding=io.text_encoding(None)
                ) as output_file:
                    out_tail = output_file.read()[-2000:]
            error, detail = classify(resp, tools, timed_out, out_tail)
            tot = ((resp or {}).get("usage") or {}).get("total") or {}
            fin = None
            if os.path.exists(af):
                # Classify only after reading the native final-answer artifact.
                with open(af, encoding=io.text_encoding(None)) as answer_file:  # noqa: ASYNC230
                    fin = answer_file.read().strip()
            result = (resp or {}).get("result")
            result = str(result).strip() if result is not None else None
            if error in ("context_overflow",) or error in GAPS:
                pred, src = None, None
            elif fin:
                pred, src = fin, "finish"
            elif result:
                pred, src = (
                    result,
                    "result",
                )  # the program returned without bcp/finish
            else:
                pred, src = None, None
            row = {
                "task_id": tid,
                "question": task["question"],
                "gold_answer": task["answer"],
                "pred_answer": pred,
                "submitted": bool(pred),
                "answer_source": src,
                "finish_answer": fin,
                "spell_result": (result or None) and result[:4000],
                "error": error,
                "error_detail": detail or None,
                "turns": int(
                    tot.get("calls") or 0
                ),  # model calls, every call counted
                "tool_calls": sum(1 for t in tools if not t.get("infra")),
                "n_search": sum(
                    1
                    for t in tools
                    if t.get("tool") == "search" and not t.get("infra")
                ),
                "n_get_document": sum(
                    1
                    for t in tools
                    if t.get("tool") == "get_document" and not t.get("infra")
                ),
                "prompt_tokens": int(tot.get("uncached_input_tokens") or 0)
                + int(tot.get("cached_input_tokens") or 0),
                "completion_tokens": int(tot.get("visible_output_tokens") or 0)
                + int(tot.get("reasoning_output_tokens") or 0),
                "reasoning_tokens": int(
                    tot.get("reasoning_output_tokens") or 0
                ),
                "cached_tokens": int(tot.get("cached_input_tokens") or 0),
                "max_call_total_tokens": tot.get("max_total_tokens"),
                "spell_ok": (resp or {}).get("ok"),
                "spell_error_type": (resp or {}).get("error_type"),
                "depth_limit": self.args.depth,
                "max_tokens": self.args.max_tokens,
                "wall_s": round(wall, 1),
                "attempt": n,
                "job_dir": td,
                "arm": ARM,
                "model": f"{self.model}+spell",
                "tools": False,
            }
            await self.record(row)
            pa = str(pred)[:30] if pred else None
            turns = row["turns"]
            tool_calls = row["tool_calls"]
            completion_tokens = row["completion_tokens"]
            gold = task["answer"][:24]
            print(
                f"{now()} t{tid:>5} try{n} err={error} "
                f"turns={turns} tools={tool_calls} "
                f"out={completion_tokens} pred={pa!r} gold={gold!r} "
                f"{wall:.0f}s",
                flush=True,
            )

    # -------------------------------------------------------------- passes
    async def main(self) -> None:
        """Run selected tasks and retry only infrastructure gaps."""
        args = self.args
        # Read the launch plan before scheduling any task producers.
        with open(args.tasks, encoding=io.text_encoding(None)) as task_file:  # noqa: ASYNC230
            tasks = [json.loads(line) for line in task_file if line.strip()]
        if args.task_ids:
            want = set(args.task_ids.split(","))
            tasks = [t for t in tasks if str(t["task_id"]) in want]
        tasks = tasks[args.offset :]
        if args.limit:
            tasks = tasks[: args.limit]
        self.total = len(tasks)
        self.progress()
        sem = asyncio.Semaphore(args.concurrency)
        prev = None
        for p in range(1, args.passes + 1):
            todo = [
                t
                for t in tasks
                if str(t["task_id"]) not in self.rows
                or self.rows[str(t["task_id"])].get("error") in GAPS
            ]
            print(
                f"{now()} pass {p}: {len(todo)} to run "
                f"({len(tasks) - len(todo)} have results)",
                flush=True,
            )
            if not todo:
                break
            if prev is not None and len(todo) >= prev:
                print(
                    f"{now()} pass {p}: no progress, waiting 10 min", flush=True
                )
                await asyncio.sleep(600)
            prev = len(todo)
            await asyncio.gather(*(self.run_one(t, sem) for t in todo))
        self.progress(final=True)
        if self.judge_proc is not None:
            self.judge_proc.wait()
        if not args.no_judge:
            # All actors have drained; the final judge is a synchronous barrier.
            with open(  # noqa: ASYNC230
                os.path.join(self.jobs, "judge.log"),
                "a",
                encoding=io.text_encoding(None),
            ) as judge_log:
                subprocess.run(  # noqa: ASYNC221
                    [
                        PY,
                        os.path.join(HERE, "judge_low.py"),
                        "--results",
                        self.out,
                    ],
                    stdout=judge_log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        left = [
            t
            for t in tasks
            if self.rows.get(str(t["task_id"]), {}).get("error") in GAPS
            or str(t["task_id"]) not in self.rows
        ]
        print(
            f"{now()} finished: {len(tasks) - len(left)}/{len(tasks)} "
            f"with results, {len(left)} gaps left",
            flush=True,
        )


def main(runner_type: type[Runner] = Runner) -> None:
    """Parse the BCP launch options and run the SPELL task scheduler."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tag", required=True, help="results_proxy/<tag> and bcp/jobs/<tag>"
    )
    ap.add_argument("--out", default="", help="override results dir")
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--task-ids", default="")
    ap.add_argument("--concurrency", type=int, default=48)
    # Spell runs the first model call at depth 1 and refuses a call once depth
    # >= limit, so a
    # limit of D allows D-1 chained calls (trace of a depth-3 run: calls at
    # depth 1 and 2, the
    # third refused). 31 = the 30-turn cap of the other arms.
    ap.add_argument(
        "--depth",
        type=int,
        default=31,
        help="Spell LLM depth limit (31 = 30 chained calls)",
    )
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--gate", default="http://127.0.0.1:8496/v1")
    ap.add_argument("--search-url", default=os.environ["BCP_SEARCH_URL"])
    ap.add_argument(
        "--wall",
        type=float,
        default=6 * 3600,
        help="per-question wall clock (s)",
    )
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument(
        "--judge-every",
        type=int,
        default=50,
        help="re-judge after N new rows (0 = only at end)",
    )
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument(
        "--spell-root",
        default=f"/tmp/spell-bcp-{os.getuid()}/spell",
        help=(
            "local-disk copy of the bundle "
            "(unpacked from bundle/spell-bundle.tar if absent)"
        ),
    )
    args = ap.parse_args()
    if not os.path.exists(os.path.join(args.spell_root, "jre", "bin", "java")):
        os.makedirs(os.path.dirname(args.spell_root), exist_ok=True)
        subprocess.run(
            [
                "tar",
                "-xf",
                os.path.join(SB, "bundle", "spell-bundle.tar"),
                "-C",
                os.path.dirname(args.spell_root),
            ],
            check=True,
        )
    asyncio.run(runner_type(args).main())
