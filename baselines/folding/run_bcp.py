#!/usr/bin/env python3
"""Common-budget BCP adapter of the authors' *untrained* FoldAgent API workflow.

The upstream agents.fold_agent.process_item and branch state machine are
unmodified. Retrieval transport, API settings/limits and deferred grading are
adapted. A fixed fictional example replaces the authors' BCP demonstration,
which
overlaps task 174 in our full evaluation set. No FoldGRPO/checkpoint claim is
made.
"""

import argparse
import asyncio
import copy
import gzip
import hashlib
import io
import json
import os
import sys
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import httpx
import numpy as np
from canonical_thread_tools import install
from omegaconf import OmegaConf
from openai import AsyncOpenAI
from physical_tool_lease import PhysicalToolPool
from transformers import AutoTokenizer
from verl import DataProto

from self_context.engine import env_bcp

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path(os.environ["SELF_CONTEXT_FOLDAGENT_PATH"]).resolve()
sys.path.insert(0, str(UPSTREAM))
# The pinned policy imports require the runtime sys.path setup above.
# pylint: disable-next=wrong-import-position
from agents import fold_agent

# The pinned policy imports require the runtime sys.path setup above.
# pylint: disable-next=wrong-import-position
from agents.utils import CallAPI, TaskContext

# The pinned policy imports require the runtime sys.path setup above.
# pylint: disable-next=wrong-import-position
from envs.local_search import LocalSearch, extract_fn_call


@dataclass(frozen=True)
class PodSettings:
    """Transport endpoint and physical tool capacity for one CPU Pod process."""

    endpoint: str
    capacity: int
    cpu_request: int

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "PodSettings":
        """Read deployment settings and validate worker admission."""
        endpoint = environment["FOLD_ENDPOINT"]
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("FOLD_ENDPOINT must use HTTP or HTTPS")
        capacity = int(environment.get("FOLD_TOOL_WORKERS", "64"))
        cpu_request = int(environment["FOLD_CPU_REQUEST"])
        if not 1 <= capacity <= cpu_request:
            raise ValueError(
                "FOLD_TOOL_WORKERS must be between 1 and FOLD_CPU_REQUEST"
            )
        return cls(endpoint, capacity, cpu_request)


ARM = "context_folding_no_rl"
_REPLAY_APIS = {}
_UPSTREAM_CREATE_CHAT = fold_agent.create_chat
TOY_EXAMPLE = (
    Path(__file__)
    .with_name("toy_example.txt")
    .read_text(encoding=io.text_encoding(None))
)


def configure_process_environment() -> None:
    """Configure BCP tokenizer threads and direct HTTP transport."""
    os.environ["LOCAL_SEARCH_URL"] = "http://127.0.0.1:1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        os.environ.pop(key, None)


def evaluation_chat(
    problem_statement: str,
    workflow: str | None = None,
    item: dict | None = None,
) -> list[dict]:
    """Replace only the known overlapping upstream demonstration."""
    # Load optional native dependencies only when this runtime path is used.
    # pylint: disable-next=import-outside-toplevel
    from agents.search_example import SEARCH_BRANCH_EXAMPLE

    messages = _UPSTREAM_CREATE_CHAT(problem_statement, workflow, item)
    if workflow != "search_branch" or not messages[1]["content"].startswith(
        SEARCH_BRANCH_EXAMPLE
    ):
        raise ValueError(
            "Unexpected official prompt layout; refusing "
            "an unaudited prompt adaptation"
        )
    messages[1]["content"] = (
        TOY_EXAMPLE + messages[1]["content"][len(SEARCH_BRANCH_EXAMPLE) :]
    )
    return messages


def append_json(path: Path, record: dict) -> None:
    """Append one run event without changing previous observations."""
    with Path(path).open("a", encoding=io.text_encoding(None)) as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class BudgetExhausted(Exception):
    """The canonical session has exhausted its model or context allowance."""


class InfrastructureFailure(Exception):
    """A native model or tool transport failed before producing a result."""


class CanonicalSearchClient:
    """Retain the canonical corpus, snippets, and document windows."""

    def __init__(self):
        """Create a canonical corpus environment without remote search."""
        self.env = env_bcp.BCPEnv({})

    async def search(self, query: str, k: int = 10) -> list[dict[str, str]]:
        """Return canonical BM25 snippets through the search-client API."""
        raw = await asyncio.to_thread(
            # Native adapter binds the canonical private tool
            # contract unchanged.
            # pylint: disable-next=protected-access
            self.env._search,
            {"query": query, "k": k},
        )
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
        """Return a canonical document page identified by its corpus docid."""
        if not docid:
            raise ValueError(
                "The canonical BCP tool requires a docid, not a URL"
            )
        text = await asyncio.to_thread(
            # Native adapter binds the canonical private tool
            # contract unchanged.
            # pylint: disable-next=protected-access
            self.env._get_document,
            {"docid": str(docid)},
        )
        return [
            {"docid": str(docid), "text": text, "title": "", "url": url or ""}
        ]

    async def close(self) -> None:
        """Complete the search-client lifecycle; no transport is owned here."""


class CanonicalLocalSearch(LocalSearch):
    """Adapt local search with canonical corpus and call limits."""

    instances: ClassVar[dict[str, "CanonicalLocalSearch"]] = {}

    def __init__(self, config, tokenizer, ability):
        # Upstream expects a URL at construction; this client makes no requests.
        """Replace the unused upstream client with canonical corpus access."""
        super().__init__(config, tokenizer, ability)
        # The official superclass constructor initializes this client.
        # pylint: disable-next=access-member-before-definition
        self.unused_client = self.client
        self.client = CanonicalSearchClient()
        self.external_calls = 0

    async def init_env(self, item: DataProto) -> None:
        """Initialize task state and close the unused upstream client."""
        await super().init_env(item)
        await self.unused_client.close()
        self.instances[str(self.instance_info["instance_id"])] = self

    async def run_action(self, response: str) -> dict[str, Any]:
        """Execute canonical tools with replay and budget checks."""
        calls = extract_fn_call(response) or []
        api = _REPLAY_APIS.get(str(self.instance_info["instance_id"]))
        # Restore an observed past single-tool timeout, not a newly executed
        # search result. Before that timeout the upstream env only increments
        # action/tool counters; visited pages and predicted answer are
        # unchanged.
        if (
            api
            and getattr(api, "history", None)
            and 0 < api.calls <= len(api.history)
            and len(calls) == 1
        ):
            previous = api.history[api.calls - 1]
            expected = None
            if api.calls < len(api.history):
                nxt = api.history[api.calls]
                if nxt["uid"] == previous["uid"]:
                    expected = nxt["messages"][-1]["content"]
            else:
                prefix = previous["messages"] + [
                    {
                        "role": "assistant",
                        "content": previous["response"].get("content") or "",
                    }
                ]
                key = (
                    __import__("hashlib")
                    .sha256(
                        json.dumps(
                            prefix, sort_keys=True, ensure_ascii=False
                        ).encode()
                    )
                    .hexdigest()
                )
                candidates = api.boundary_observations.get(key, [])
                if len(candidates) == 1:
                    expected = candidates[0]
            name = calls[0]["function"]
            if (
                expected
                and expected.startswith("Action timed out after 120 seconds")
                and name in ("search", "open_page")
            ):
                if self.external_calls >= 30:
                    raise ReplayMismatch(
                        "Past timeout conflicts with tool budget state"
                    )
                self.external_calls += 1
                self.stats["action"] += 1
                self.stats[name] += 1
                self.stats["is_search" if name == "search" else "is_open"] = 1
                append_json(
                    api.output / "restored_tool_timeouts.jsonl",
                    {
                        "task_id": api.task_id,
                        "after_call": api.calls,
                        "function": name,
                        "source": "own recorded next observation or unambiguous"
                        " captured exact prefix",
                        "real_tool_reexecution": False,
                    },
                )
                return {"observation": "Action timed out after 120 seconds"}
        external = sum(c["function"] in ("search", "open_page") for c in calls)
        if self.external_calls + external > env_bcp.MAX_TOOL_CALLS:
            return {
                "observation": "The 30 external-tool-call budget is "
                "exhausted. Submit the final answer using "
                "finish."
            }
        self.external_calls += external
        return await super().run_action(response)

    async def get_reward(
        self,
        # Keep the native callback signature, including unused parameters.
        # pylint: disable-next=unused-argument
        item: DataProto,
        # Keep the native callback signature, including unused parameters.
        # pylint: disable-next=unused-argument
        messages: list[dict[str, Any]],
        # Keep the native callback signature, including unused parameters.
        # pylint: disable-next=unused-argument
        context: TaskContext,
    ) -> tuple[str, int, dict[str, Any]]:
        # Deliberately NOT a score: paper's local reward is discarded. The
        # existing
        # Qwen3.8 BCP judge runs separately on episodes.jsonl; no gold enters
        # chat.
        """Defer task scoring to the existing shared BCP judge."""
        return "", 0, {"judge_deferred": True}


class AuditedAPI(CallAPI):
    """Record model requests under canonical call and window limits."""

    def __init__(
        self,
        model,
        tokenizer,
        config,
        task_id,
        output,
        seed,
        delivery_tokenizer=None,
        api_timeout=900,
    ):
        """Configure model transport, tokenizers, and task call accounting."""
        self.model, self.tokenizer, self.config = model, tokenizer, config
        self.delivery_tokenizer = delivery_tokenizer
        self.client = AsyncOpenAI(
            base_url=__import__("os").environ["SELF_CONTEXT_API_BASE"],
            api_key="EMPTY",
            max_retries=0,
            http_client=httpx.AsyncClient(trust_env=False, timeout=api_timeout),
        )
        self.task_id, self.output, self.seed = task_id, output, seed
        self.calls, self.prompt_tokens, self.completion_tokens = 0, 0, 0
        self.uid = None
        original = self.client.chat.completions.create

        async def controlled_create(**kwargs):
            kwargs.update(
                temperature=0,
                seed=self.seed,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            kwargs["max_completion_tokens"] = min(
                1024, kwargs["max_completion_tokens"]
            )
            started = time.time()
            request_id = __import__("uuid").uuid4().hex
            kwargs["extra_headers"] = {
                "X-Session-ID": f"cf-{self.model}-{output.name}-{task_id}"
            }
            base = {
                "task_id": task_id,
                "call": self.calls,
                "uid": self.uid,
                "time": started,
                "request_id": request_id,
            }
            request_dir = output / "requests"
            request_dir.mkdir(exist_ok=True)
            with gzip.open(request_dir / f"{task_id}.jsonl.gz", "at") as f:
                f.write(
                    json.dumps({**base, "request": kwargs}, ensure_ascii=False)
                    + "\n"
                )
            try:
                reply = await original(**kwargs)
            except Exception as exc:
                append_json(
                    output / "api_calls.jsonl",
                    {
                        **base,
                        "error": str(exc),
                        "type": type(exc).__name__,
                        "status_code": getattr(exc, "status_code", None),
                        "response_body": getattr(exc, "body", None),
                    },
                )
                raise
            usage = reply.usage.model_dump() if reply.usage else {}
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
            message = reply.choices[0].message.model_dump()
            action = fold_agent.extract_fn_call(message.get("content"))
            event = {
                **base,
                "duration": time.time() - started,
                "usage": usage,
                "function": action["function"] if action else None,
                "finish_reason": reply.choices[0].finish_reason,
                "input_messages": len(kwargs["messages"]),
            }
            with gzip.open(
                output / "traces" / f"{task_id}.jsonl.gz", "at"
            ) as f:
                f.write(
                    json.dumps(
                        {
                            **event,
                            "messages": kwargs["messages"],
                            "response": message,
                            "upstream_response": reply.model_dump(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            append_json(output / "api_calls.jsonl", event)
            return reply

        self.client.chat.completions.create = controlled_create

    async def create_completion(self, input_ids, **kwargs):
        """Charge and deliver an actor request under native limits."""
        if self.calls >= 36:
            raise BudgetExhausted("Common BCP limit of 36 model calls reached")
        if self.delivery_tokenizer is not None:
            native_ids = self.delivery_tokenizer.apply_chat_template(
                kwargs["messages"],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if len(native_ids) + 1024 > 131072:
                raise BudgetExhausted(
                    "Native delivery context window exhausted"
                )
        self.calls += 1
        self.uid = kwargs.get("uid")
        max_len = (
            kwargs.get("max_len")
            or self.config.prompt_length + self.config.response_length
        )
        remaining = min(
            max_len, self.config.prompt_length + self.config.response_length
        ) - len(input_ids)
        result = await super().create_completion(input_ids, **kwargs)
        if result is None:
            if remaining < 10:
                raise BudgetExhausted("Context window exhausted")
            raise InfrastructureFailure(
                "Official CallAPI exhausted its five HTTP attempts"
            )
        return result


class ReplayMismatch(InfrastructureFailure):
    """Persisted observations do not match the resumed actor requests."""


class ResumedAPI(AuditedAPI):
    """Replay an episode from its own recorded responses.

    Canonical BCP tools are read-only. Every replay request must exactly match
    its original full messages before that response can be reused. No score or
    response from another task/round is used and no model call is repeated.
    """

    def __init__(
        self,
        *args,
        resume_root=None,
        replay_only=False,
        boundary_hashes=None,
        boundary_observations=None,
        **kwargs,
    ):
        """Load the task replay records before accepting new actor calls."""
        super().__init__(*args, **kwargs)
        path = Path(resume_root) / "traces" / f"{self.task_id}.jsonl.gz"
        self.history = []
        if path.exists():
            with gzip.open(path, "rt") as f:
                self.history = [json.loads(s) for s in f]
        self.replay_index = 0
        self.replay_only = replay_only
        self.boundary_hashes = boundary_hashes or {}
        self.boundary_observations = boundary_observations or {}
        self.boundary_checked = False
        self.original_start = (
            self.history[0]["time"] if self.history else time.time()
        )

    async def create_completion(self, input_ids, **kwargs):
        """Replay exact recorded calls before issuing any new model request."""
        if self.replay_index < len(self.history):
            old = self.history[self.replay_index]
            if (
                kwargs.get("messages") != old["messages"]
                or old["call"] != self.calls + 1
            ):
                with gzip.open(
                    self.output / f"{self.task_id}.replay_mismatch.json.gz",
                    "wt",
                ) as f:
                    json.dump(
                        {
                            "call": self.calls + 1,
                            "expected": old["messages"],
                            "actual": kwargs.get("messages"),
                        },
                        f,
                    )
                raise ReplayMismatch(
                    f"Exact episode reconstruction "
                    f"mismatch at call {self.calls + 1}"
                )
            self.calls += 1
            self.replay_index += 1
            usage = old["usage"]
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
            text = old["response"].get("content") or ""
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            event = {
                **old,
                "replayed": True,
                "replayed_at": time.time(),
                "resume_source": str(self.task_id),
            }
            with gzip.open(
                self.output / "traces" / f"{self.task_id}.jsonl.gz", "at"
            ) as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
            append_json(
                self.output / "api_calls.jsonl",
                {
                    k: v
                    for k, v in event.items()
                    if k not in ("messages", "response", "upstream_response")
                },
            )
            return {
                "choices": [
                    {
                        "message": {
                            "content": text,
                            "raw_output_ids": ids,
                            "response_log_probs": [0.0] * len(ids),
                            "extra_data": {"input_ids": input_ids},
                            "metrics": {"usage": usage},
                        }
                    }
                ]
            }
        if self.replay_only:
            raise ReplayMismatch(
                "REPLAY_BOUNDARY_VERIFIED: all historical calls match exactly"
            )
        if not self.boundary_checked:
            expected = self.boundary_hashes.get(str(self.task_id), [])
            digest = (
                __import__("hashlib")
                .sha256(
                    json.dumps(
                        kwargs["messages"], sort_keys=True, ensure_ascii=False
                    ).encode()
                )
                .hexdigest()
            )
            if self.history and expected and digest not in expected:
                with gzip.open(
                    self.output / f"{self.task_id}.boundary_mismatch.json.gz",
                    "wt",
                ) as f:
                    json.dump(
                        {
                            "expected_hashes": expected,
                            "actual_hash": digest,
                            "messages": kwargs["messages"],
                        },
                        f,
                    )
                raise ReplayMismatch(
                    "Next request differs from drained, captured "
                    "checkpoint request"
                )
            self.boundary_checked = True
        if time.time() - self.original_start >= 5400:
            raise BudgetExhausted(
                "Original episode wall-clock budget exhausted"
                " after exact recovery"
            )
        remaining = 5400 - (time.time() - self.original_start)
        try:
            return await asyncio.wait_for(
                super().create_completion(input_ids, **kwargs),
                timeout=remaining,
            )
        except TimeoutError:
            # Keep the native exception translation and implicit
            # traceback contract.
            # pylint: disable-next=raise-missing-from
            raise BudgetExhausted(
                "Original wall-clock budget reached while awaiting inference"
            )


async def evaluate(
    task: dict[str, Any], config: Any, tokenizer: Any, args: argparse.Namespace
) -> dict[str, Any]:
    """Run one FoldAgent task and persist its ungraded result."""
    task_id = str(task["task_id"])
    started = time.time()
    api_args = (
        args.model,
        tokenizer,
        config.actor_rollout_ref.rollout,
        task_id,
        args.out,
        args.seed,
        args.native_tokenizer,
        args.api_timeout,
    )
    api = (
        ResumedAPI(
            *api_args,
            resume_root=args.resume_root,
            replay_only=args.replay_only,
            boundary_hashes=args.boundary_hashes_data,
            boundary_observations=args.boundary_observations_data,
        )
        if args.resume_root
        else PodAPI(*api_args)
    )
    _REPLAY_APIS[task_id] = api
    extra = {
        "instance_id": task_id,
        "query": task["question"],
        "answer": task["answer"],
    }
    item = DataProto()
    item.non_tensor_batch = {
        "ability": np.array(["LocalSearch"], dtype=object),
        "extra_info": np.array([extra], dtype=object),
        "uid": np.array([task_id], dtype=object),
        "reward_model": np.array([{}], dtype=object),
    }
    item.meta_info = {"generation_kwargs": {}, "max_turn": 36}
    context = TaskContext(
        config=config,
        global_step=0,
        llm_client=api,
        is_train=False,
        tokenizer=tokenizer,
    )
    termination, error, fields = "completed", None, {}
    try:
        outputs = await fold_agent.process_item(item, context)
        if outputs:
            fields = outputs[0].extra_fields
    except BudgetExhausted as exc:
        termination = "budget_exhausted"
        error = str(exc)
    # Record task failures and close the owned client before continuing.
    # Native failure boundary must preserve results and accounting for any
    # error.
    # pylint: disable-next=broad-exception-caught
    except Exception as exc:  # noqa: BLE001
        termination = "infra_error"
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        await api.client.close()
    _REPLAY_APIS.pop(task_id, None)
    env = CanonicalLocalSearch.instances.pop(task_id, None)
    prediction = (
        env.predicted_answer[0] if env and env.predicted_answer else None
    )
    record = {
        "arm": ARM,
        "task_id": task["task_id"],
        "question": task["question"],
        "gold_answer": task["answer"],
        "pred_answer": prediction,
        "model": args.model,
        "status": termination,
        "error": error,
        "calls": api.calls,
        "prompt_tokens": api.prompt_tokens,
        "completion_tokens": api.completion_tokens,
        "seconds": time.time() - started,
        "judge_pending": True,
        "num_branches": fields.get("num_branches"),
        "env_stats": dict(env.stats) if env else {},
    }
    if fields:
        with gzip.open(
            args.out / "traces" / f"{task_id}.official.json.gz", "wt"
        ) as f:
            json.dump(fields, f, ensure_ascii=False, default=str)
    append_json(args.out / "attempts.jsonl", record)
    if termination != "infra_error":
        append_json(args.out / "episodes.jsonl", record)
    print(
        "EPISODE",
        task_id,
        termination,
        "calls",
        api.calls,
        "branches",
        fields.get("num_branches"),
        flush=True,
    )
    return record


async def run_tasks(args: argparse.Namespace) -> None:
    """Configure transport and launch selected BCP task producers."""
    configure_process_environment()
    args.boundary_hashes_data = (
        json.loads(args.boundary_hashes.read_text())
        if args.boundary_hashes
        else {}
    )
    args.boundary_observations_data = (
        json.loads(args.boundary_observations.read_text())
        if args.boundary_observations
        else {}
    )
    tasks = env_bcp.load_tasks("tasks830.jsonl")
    if args.ids:
        selected = set(args.ids.split(","))
        tasks = [t for t in tasks if str(t["task_id"]) in selected]
        if len(tasks) != len(selected):
            raise ValueError(
                "Requested task IDs absent from canonical 830 tasks"
            )
    if args.limit:
        tasks = tasks[: args.limit]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "traces").mkdir()
    revision = "58a2d6964ecebe99940529eace50a0558901b8a5"
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 16384,
                    "response_length": 114688,
                    "plugin": {
                        "workflow": "search_branch",
                        "max_turn": 36,
                        "val_max_turn": 36,
                        "max_session": 10,
                        "val_max_session": 10,
                        "session_timeout": 5400,
                        "process_reward": None,
                        "max_traj": None,
                        "must_finish": False,
                        "double_check": False,
                        "must_search": False,
                        "enable_summary": False,
                        "turn_max_new_tokens": 1024,
                    },
                }
            }
        }
    )
    manifest = {
        "method": "Context-Folding (no RL; common-budget API adaptation)",
        "upstream": "https://github.com/sunnweiwei/FoldAgent",
        "commit": revision,
        "model": args.model,
        "seed": args.seed,
        "tasks": len(tasks),
        "config": OmegaConf.to_container(config),
        "workers": args.workers,
        "retriever": env_bcp.RETRIEVER,
        "tokenizer": args.tokenizer,
        "delivery_tokenizer": args.delivery_tokenizer,
        "max_tool_calls": 30,
        "judge": "deferred to existing Qwen3.8 BCP grader",
        "created": time.time(),
        "foldgrpo_training": False,
        "runner_revision": "v5-exact-own-tool-timeout-recovery",
        "resume_root": str(args.resume_root) if args.resume_root else None,
        "http_timeout_seconds": args.api_timeout,
        "http_timeout_note": "transport queue allowance only; original "
        "5400-second partial-episode clock and 36 "
        "model-call budget remain enforced",
        "resume_policy": "strict full-message equality; own task/round"
        " only; original 36-call budget; original "
        "partial-episode clock retained",
        "fewshot_policy": "fixed fictional example; official BCP "
        "example overlaps task 174",
        "toy_example_sha256": __import__("hashlib")
        .sha256(TOY_EXAMPLE.encode())
        .hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("LOADING_TOKENIZER", args.tokenizer, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=True
    )
    args.native_tokenizer = AutoTokenizer.from_pretrained(
        args.delivery_tokenizer, local_files_only=True, trust_remote_code=True
    )
    print("PREWARM_CANONICAL_CORPUS", flush=True)
    await asyncio.to_thread(env_bcp.prewarm)
    fold_agent.select_env = lambda ability, config: LeasedLocalSearch
    fold_agent.create_chat = evaluation_chat
    semaphore = asyncio.Semaphore(args.workers)

    async def run(task):
        async with semaphore:
            return await evaluate(task, copy.deepcopy(config), tokenizer, args)

    results = await asyncio.gather(*(run(t) for t in tasks))
    summary = {
        "attempts": len(results),
        "valid": sum(r["status"] != "infra_error" for r in results),
        "infra": sum(r["status"] == "infra_error" for r in results),
        "finished": time.time(),
        "judge_pending": True,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)


def parse_args() -> argparse.Namespace:
    """Parse the canonical FoldAgent BCP task, budget, and output options."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", default="Qwen3.6-27B", choices=["Qwen3.6-27B", "Qwen3.8-27B"]
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ids", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--resume-root", type=Path)
    p.add_argument("--replay-only", action="store_true")
    p.add_argument("--boundary-hashes", type=Path)
    p.add_argument("--api-timeout", type=int, default=900)
    p.add_argument("--boundary-observations", type=Path)
    p.add_argument(
        "--tokenizer",
        default=__import__("os").environ[
            "SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER"
        ],
    )
    p.add_argument("--delivery-tokenizer", default=None)
    args = p.parse_args()
    if args.delivery_tokenizer is None:
        family = (
            "Qwen3.6-27B-FP8"
            if args.model == "Qwen3.6-27B"
            else "Qwen3.8-27B-FP8"
        )
        args.delivery_tokenizer = (
            __import__("os").environ["SELF_CONTEXT_QWEN_TOKENIZER_ROOT"]
            + family
        )
    return args


_NATIVE_ACTION = fold_agent.run_action
_POOL = None
_OriginalEnv = CanonicalLocalSearch


class LeasedSearchClient(CanonicalSearchClient):
    """Run corpus tools through an admitted physical worker lease."""

    async def search(self, query: str, k: int = 10) -> list[dict[str, str]]:
        """Hold admission until canonical corpus search completes."""
        # Native adapter binds the canonical private tool contract unchanged.
        # pylint: disable-next=protected-access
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
        # Native adapter binds the canonical private tool contract unchanged.
        # pylint: disable-next=protected-access
        text = await _POOL.run(self.env._get_document, {"docid": str(docid)})
        return [
            {"docid": str(docid), "text": text, "title": "", "url": url or ""}
        ]


class LeasedLocalSearch(_OriginalEnv):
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
    calls = extract_fn_call(response) or []
    external = sum(c["function"] in ("search", "open_page") for c in calls)
    if not external or env.external_calls + external > env_bcp.MAX_TOOL_CALLS:
        return await _NATIVE_ACTION(env, response)
    remaining = env.physical_deadline - time.monotonic()
    if remaining <= 0:
        raise BudgetExhausted(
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
        # Keep the native exception translation and implicit traceback contract.
        # pylint: disable-next=raise-missing-from
        raise BudgetExhausted(
            "Original5400s session horizon exhausted "
            "during tool admission/execution"
        )


class PodAPI(AuditedAPI):
    """Send FoldAgent requests to this Pod's configured model endpoint."""

    endpoint: str

    def __init__(self, *args, **kwargs):
        """Bind the model client to the configured Pod endpoint."""
        super().__init__(*args, **kwargs)
        self.client.base_url = self.endpoint


async def main_async(args: argparse.Namespace) -> None:
    """Run BCP with physical worker admission and draining."""
    global _POOL
    settings = PodSettings.from_environment(os.environ)
    PodAPI.endpoint = settings.endpoint
    p = args.out.with_name(args.out.name + ".pod_transport.json")
    with p.open("x") as f:
        json.dump(
            {
                "created": time.time(),
                "pod": os.environ.get("HOSTNAME"),
                "endpoint": settings.endpoint,
                "physical_workers": settings.capacity,
                "cpu_request": os.environ["FOLD_CPU_REQUEST"],
                "memory_request": os.environ.get("FOLD_MEMORY_REQUEST"),
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "agent_producers": args.workers,
                "model_call_limit": 36,
                "tool_call_limit": 30,
                "session_timeout": 5400,
                "action_timeout": 120,
                "gpu_requests": 0,
            },
            f,
            indent=2,
        )
    if args.resume_root or args.replay_only:
        raise ValueError("Resume/replay is unsupported")
    if args.workers < 830 and not args.ids and not args.limit:
        raise ValueError("Full round must supply all830 producers")

    def observe(event):
        append_json(args.out / "physical_tool_events.jsonl", event)

    fold_agent.run_action = admitted_run_action
    paths = [
        Path(__file__),
        Path(__file__).with_name("canonical_thread_tools.py"),
        Path(__file__).with_name("physical_tool_lease.py"),
        UPSTREAM / "agents/fold_agent.py",
        UPSTREAM / "agents/utils.py",
        UPSTREAM / "envs/local_search.py",
        ROOT / "src/self_context/engine/env_bcp.py",
    ]
    async with PhysicalToolPool(settings.capacity, observer=observe) as pool:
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
        await run_tasks(args)
        if pool.observer_errors:
            raise RuntimeError(
                "Physical tool audit observer failed: "
                + str(pool.observer_errors)
            )
    _POOL = None


async def main() -> None:
    """Bind tokenizers, record transport evidence, and launch the driver."""
    args = parse_args()
    install(env_bcp)
    paths = [
        Path(__file__),
        Path(__file__).with_name("canonical_thread_tools.py"),
    ]
    receipt = args.out.with_name(args.out.name + ".thread_transport.json")
    with receipt.open("x") as f:
        json.dump(
            {
                "source_hashes": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in paths
                }
            },
            f,
            indent=2,
        )
    await main_async(args)


if __name__ == "__main__":
    asyncio.run(main())
