"""Full canonical BCP runner, both policies, no producer semaphore.

Original 830 tasks/BM25/snippet/page ceilings, 30 external calls, 100 total
model
calls, 128K native window. Scores are deferred to the existing shared judge.
"""

import argparse
import ast
import asyncio
import copy
import hashlib
import json
import pathlib
import re
import time
import traceback
from typing import Any

import httpx

from baselines.context_policies.controllers import (
    LABELS,
    PROMPTS,
    SC,
    Context,
    MethodBudget,
    tokenizer,
)
from self_context.engine.env_bcp import MAX_TOOL_CALLS, BCPEnv, load_tasks

D = pathlib.Path(__file__).resolve().parents[1] / "selfcompact"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Search the shared canonical BrowseComp-Plus BM25 "
                "corpus; returns up to 10 hits with 512-token snippets."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document",
            "description": (
                "Read a document using the canonical "
                "150-line/4000-token page window."
            ),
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
]
parsed = ast.parse((SC / "evaluation/browsecomp.py").read_text())
INSTRUCTION = next(
    ast.literal_eval(n.value)
    for n in parsed.body
    if isinstance(n, ast.Assign)
    and any(
        isinstance(t, ast.Name) and t.id == "BROWSECOMP_INSTRUCTION"
        for t in n.targets
    )
)


def append(path: pathlib.Path, record: dict[str, Any]) -> None:
    """Append one completed event without replacing previous attempts."""
    with path.open("a") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def sha(path: pathlib.Path) -> str:
    """Hash one source file for the run receipt."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def episode(
    task: dict[str, Any], args: argparse.Namespace, client: httpx.AsyncClient
) -> dict[str, Any]:
    """Execute a BCP task with the native-policy controller."""
    tid = str(task.get("id", task.get("task_id")))
    trace = args.out / "traces" / tid
    trace.mkdir(parents=True, exist_ok=True)
    env = BCPEnv(task)
    instruction = (
        INSTRUCTION
        if args.method == "selfcompact"
        else (
            "When finished, return your exact final answer inside "
            "<answer>...</answer>."
        )
    )
    prefix = [
        {"role": "system", "content": PROMPTS.SYSTEM_PROMPT},
        {"role": "user", "content": task["question"] + "\n\n" + instruction},
    ]
    ctx = Context(
        args.method,
        args.model,
        prefix,
        TOOLS,
        trace,
        f"{args.method}-{args.model}-{args.out.name}-{tid}",
        max_output=1024,
        seed=args.seed,
        client=client,
        min_tokens=args.min_tokens,
        min_round=args.min_round,
        period=args.period,
    )
    prediction = ""
    status = "completed"
    started = time.time()
    budget_note = None
    raw_final = None
    append(
        args.out / "api_activity.jsonl",
        {"task_id": tid, "event": "submitted", "time": started},
    )
    try:
        while True:
            raw = await ctx.sample()
            m = raw["choices"][0]["message"]
            calls = m.get("tool_calls") or []
            if not calls:
                raw_final = m.get("content") or ""
                prediction = raw_final
                if args.method == "mem1":
                    match = re.search(
                        r"<answer>(.*?)</answer>", prediction, re.DOTALL
                    )
                    if match:
                        prediction = match.group(1).strip()
                break
            # Native solver supports all real tool calls in a model response.
            # Neither
            # controller invents observations or drops parallel call results.
            observations = []
            for c in calls:
                name = c["function"]["name"]
                parameters = json.loads(c["function"]["arguments"])
                if env.n_calls >= MAX_TOOL_CALLS:
                    raise MethodBudget("30 external BCP tool calls exhausted")
                if name not in ("search", "get_document"):
                    result = (
                        "Native binding error: unknown canonical BCP tool "
                        + name
                    )
                else:
                    env.n_calls += 1
                    # Canonical primitives; dispatch already charged the call.
                    result = await asyncio.to_thread(
                        # pylint: disable-next=protected-access
                        env._search if name == "search"
                        # pylint: disable-next=protected-access
                        else env._get_document,
                        parameters,
                    )
                observations.append(
                    {
                        "role": "tool",
                        "tool_call_id": c["id"],
                        "name": name,
                        "content": result,
                    }
                )
            if env.n_calls >= MAX_TOOL_CALLS:
                # Genuine last observation remains present; issue the standard
                # budget final
                # instruction with no tools. This call counts against the same
                # total 100.
                ctx.history += copy.deepcopy(observations) + [
                    {"role": "user", "content": PROMPTS.FINAL_MESSAGE}
                ]
                raw = await ctx.sample(no_tools=True)
                raw_final = raw["choices"][0]["message"].get("content") or ""
                prediction = raw_final
                status = "budget_exhausted"
                budget_note = (
                    "30 canonical external calls; final answer requested"
                )
                break
            await ctx.observe(observations)
    except MethodBudget as e:
        status = "budget_exhausted"
        budget_note = str(e)
    # Record infrastructure failures without terminating other task producers.
    # pylint: disable-next=broad-exception-caught
    except Exception as e:  # noqa: BLE001
        record = {
            "task_id": tid,
            "method": args.method,
            "status": "infra_error",
            "error_type": type(e).__name__,
            "error": str(e),
            "traceback": traceback.format_exc(),
            "calls": ctx.calls,
            "time": time.time(),
        }
        append(args.out / "attempts.jsonl", record)
        return record
    finally:
        (trace / "policy_debug.json").write_text(
            json.dumps(ctx.debug, indent=2, default=str)
        )
        append(
            args.out / "api_activity.jsonl",
            {
                "task_id": tid,
                "event": "ended",
                "time": time.time(),
                "calls": ctx.calls,
            },
        )
    row = {
        "task_id": task.get("id", task.get("task_id")),
        "arm": args.method,
        "method": LABELS[args.method],
        "status": status,
        "question": task["question"],
        "gold_answer": task.get("answer", task.get("gold_answer")),
        "pred_answer": prediction,
        "raw_final": raw_final,
        "calls": ctx.calls,
        "external_calls": env.n_calls,
        "prompt_tokens": ctx.prompt_tokens,
        "completion_tokens": ctx.completion_tokens,
        "budget_note": budget_note,
        "summarizations": ctx.summaries,
        "memory_updates": len(ctx.debug["memory_events"]),
        "elapsed": time.time() - started,
        "seed": args.seed,
    }
    append(args.out / "episodes.jsonl", row)
    append(
        args.out / "attempts.jsonl",
        {"task_id": tid, "status": status, "time": time.time()},
    )
    return row


async def main(args: argparse.Namespace) -> None:
    """Validate the task selection and run all requested BCP episodes."""
    if args.out.exists():
        raise FileExistsError("Never overwrite an existing launch/output")
    args.out.mkdir(parents=True)
    tasks = load_tasks("tasks830.jsonl")
    if len(tasks) != 830:
        raise ValueError("The canonical BCP task set must contain 830 tasks")
    ids = {str(t.get("id", t.get("task_id"))) for t in tasks}
    if len(ids) != 830:
        raise ValueError("The canonical BCP task IDs must be unique")
    if args.task_ids:
        chosen = set(args.task_ids.split(","))
        if not chosen <= ids:
            raise ValueError(f"Unknown BCP task IDs: {sorted(chosen - ids)}")
        tasks = [
            t for t in tasks if str(t.get("id", t.get("task_id"))) in chosen
        ]
    manifest = {
        "started": time.time(),
        "method": args.method,
        "label": LABELS[args.method],
        "model": args.model,
        "task_count": len(tasks),
        "task_ids": [t.get("id", t.get("task_id")) for t in tasks],
        "seed": args.seed,
        "smoke": bool(args.task_ids),
        "producer_limit": None,
        "model_call_cap": 100,
        "native_window": 131072,
        "external_call_cap": 30,
        "min_tokens": args.min_tokens,
        "min_round": args.min_round,
        "period": args.period,
        "source_hashes": {
            str(p): sha(p)
            for p in [
                pathlib.Path(__file__).with_name("controllers.py"),
                pathlib.Path(__file__),
                SC / "agent.py",
                SC / "prompts.py",
                D / "official/mem1_public/Mem1/inference/data_pipelines.py",
            ]
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tokenizer(args.model)
    async with httpx.AsyncClient(
        trust_env=False,
        timeout=1800,
        limits=httpx.Limits(
            max_connections=1024, max_keepalive_connections=128
        ),
    ) as client:
        rows = await asyncio.gather(*(episode(t, args, client) for t in tasks))
    summary = {
        "finished": time.time(),
        "tasks": len(tasks),
        "valid_episodes": sum(r["status"] != "infra_error" for r in rows),
        "infra_errors": sum(r["status"] == "infra_error" for r in rows),
        "phase": "inference complete; independent grading required",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def cli() -> None:
    """Parse the common BCP policy entrypoint arguments and run tasks."""
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=list(LABELS), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task-ids")
    p.add_argument("--min-tokens", type=int, default=40000)
    p.add_argument("--min-round", type=int, default=3)
    p.add_argument("--period", type=int, default=2)
    asyncio.run(main(p.parse_args()))
