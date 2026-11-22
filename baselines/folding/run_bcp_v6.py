#!/usr/bin/env python3
"""Run BCP Context-Folding with physical tool admission before action timing."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

import run_bcp_v5 as base
from physical_tool_lease import PhysicalToolPool

_NATIVE_ACTION = base.fold_agent.run_action
_POOL = None
_ORIGINAL_ENV = base.CanonicalLocalSearch


class LeasedSearchClient(base.CanonicalSearchClient):
    """Run corpus tools through an admitted physical worker lease."""

    async def search(self, query: str, k: int = 10) -> list[dict[str, str]]:
        """Hold admission until canonical corpus search completes."""
        raw = await _POOL.run(self.env._search, {"query": query, "k": k})
        rows = [] if raw == "search returned no results." else json.loads(raw)
        return [
            {
                "docid": str(r["docid"]),
                "text": r["snippet"],
                "title": "",
                "url": "",
            }
            for r in rows
        ]

    async def open(
        self, url: str | None = None, docid: str | None = None
    ) -> list[dict[str, str]]:
        """Read a document page inside the current physical lease."""
        if not docid:
            raise ValueError(
                "The canonical BCP tool requires a docid, not a URL"
            )
        text = await _POOL.run(self.env._get_document, {"docid": str(docid)})
        return [
            {"docid": str(docid), "text": text, "title": "", "url": url or ""}
        ]


class LeasedLocalSearch(_ORIGINAL_ENV):
    """Start the session horizon after canonical task initialization."""

    def __init__(self, *args, **kwargs):
        """Attach a physically admitted client to the environment."""
        super().__init__(*args, **kwargs)
        self.client = LeasedSearchClient()

    async def init_env(self, item):
        """Initialize task state and preserve the session deadline."""
        await super().init_env(item)
        self.physical_deadline = time.monotonic() + 5400


async def admitted_run_action(env, response):
    """Admit physical tool work before starting its native action timer."""
    calls = base.extract_fn_call(response) or []
    external = sum(c["function"] in ("search", "open_page") for c in calls)
    if (
        not external
        or env.external_calls + external > base.env_bcp.MAX_TOOL_CALLS
    ):
        return await _NATIVE_ACTION(env, response)
    remaining = env.physical_deadline - time.monotonic()
    if remaining <= 0:
        raise base.BudgetExhausted(
            "Original5400s session horizon exhausted before tool admission"
        )
    # Outer horizon includes admission AND native execution. A true native120s
    # timeout is still returned by the untouched official action wrapper.
    try:
        async with asyncio.timeout(remaining):
            async with _POOL.action(
                metadata={
                    "task_id": str(env.instance_info["instance_id"]),
                    "functions": [c["function"] for c in calls],
                }
            ):
                return await _NATIVE_ACTION(env, response)
    except TimeoutError:
        raise base.BudgetExhausted(
            "Original5400s session horizon exhausted during tool admission/execution"
        )


async def main_async(args: argparse.Namespace) -> None:
    """Run BCP with physical worker admission and draining."""
    global _POOL
    if args.resume_root or args.replay_only:
        raise ValueError("Resume/replay is unsupported")
    if args.workers < 830 and not args.ids and not args.limit:
        raise ValueError("Full round must supply all830 producers")

    def observe(event):
        base.append_json(args.out / "physical_tool_events.jsonl", event)

    base.CanonicalLocalSearch = LeasedLocalSearch
    base.fold_agent.run_action = admitted_run_action
    paths = [
        Path(__file__),
        Path(base.__file__),
        Path(__file__).with_name("physical_tool_lease.py"),
        base.UPSTREAM / "agents/fold_agent.py",
        base.UPSTREAM / "agents/utils.py",
        base.UPSTREAM / "envs/local_search.py",
        base.ROOT / "src/treeflow/env_bcp.py",
    ]
    # Native default executor capacity, not a configurable producer throttle.
    async with PhysicalToolPool(observer=observe) as pool:
        _POOL = pool
        manifest = {
            "revision": "v6-pre-native-timer-physical-admission",
            "source_hashes": {
                str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths
            },
            "physical_workers": pool.capacity,
            "producers": args.workers,
            "action_timeout": 120,
            "session_horizon": 5400,
            "model_call_budget": 36,
            "external_call_budget": 30,
            "admission_inside_session_horizon": True,
            "timed_out_thread_permit_held_until_real_completion": True,
        }
        # Base creates output directory itself; metadata lives in separate
        # sibling
        # receipt until it exists. Never edits launched
        # manifests/configurations.
        receipt = args.out.with_name(args.out.name + ".transport.json")
        with receipt.open("x") as f:
            json.dump(manifest, f, indent=2)
        await base.main_async(args)
        if pool.observer_errors:
            raise RuntimeError(
                "Physical tool audit observer failed: "
                + str(pool.observer_errors)
            )
    _POOL = None


if __name__ == "__main__":
    asyncio.run(main_async(base.parse_args()))
