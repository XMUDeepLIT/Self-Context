"""Exercise both BCP launchers through their shared native task runner."""

import argparse
import asyncio
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from self_context.resources import resource_root

BCP = resource_root() / "benchmarks/baselines/spell/bcp"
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


@pytest.fixture(name="launcher", params=["run_spell_bcp", "run_spell_bcp_q36"])
def spell_launcher(request, monkeypatch, tmp_path):
    """Import each public entry point with explicit run-owned paths."""
    settings = {
        "SELF_CONTEXT_SPELL_BASELINE": str(tmp_path / "spell"),
        "SELF_CONTEXT_ENGINE": str(tmp_path / "tree"),
        "SELF_CONTEXT_TASKS830_JSONL": str(tmp_path / "tasks.jsonl"),
        "SELF_CONTEXT_PYTHON": sys.executable,
        "SELF_CONTEXT_SPELL_JOBS": str(tmp_path / "q36-jobs"),
        "BCP_SEARCH_URL": "http://127.0.0.1:8490",
        "OPENAI_API_KEY": "fixture-key",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    module = importlib.import_module("baselines.spell.bcp." + request.param)
    runtime = module.runtime
    for key, env in (
        ("SB", "SELF_CONTEXT_SPELL_BASELINE"),
        ("ENGINE_ROOT", "SELF_CONTEXT_ENGINE"),
        ("TASKS", "SELF_CONTEXT_TASKS830_JSONL"),
        ("PY", "SELF_CONTEXT_PYTHON"),
    ):
        monkeypatch.setattr(runtime, key, settings[env])
    monkeypatch.setattr(runtime, "HERE", str(tmp_path / "spell/bcp"))
    return module


def arguments(launcher, tmp_path):
    return argparse.Namespace(
        tag="fixture",
        out="",
        tasks=launcher.runtime.TASKS,
        limit=0,
        offset=0,
        task_ids="",
        concurrency=48,
        depth=31,
        max_tokens=4096,
        gate="http://127.0.0.1:8496/v1",
        search_url="http://127.0.0.1:8490",
        wall=21600,
        passes=10,
        trace=False,
        judge_every=0,
        no_judge=True,
        spell_root=str(tmp_path / "bundle/spell"),
    )


def test_defaults_and_shared_engine(launcher, monkeypatch, tmp_path):
    captured = []

    async def capture(self):
        captured.append(self)

    monkeypatch.setattr(launcher.runtime.Runner, "main", capture)
    root = tmp_path / "bundle/spell"
    (root / "jre/bin").mkdir(parents=True)
    (root / "jre/bin/java").touch()
    monkeypatch.setattr(
        sys, "argv", ["runner", "--tag", "fixture", "--spell-root", str(root)]
    )
    launcher.main()
    assert len(captured) == 1
    runner = captured[0]
    q36 = launcher.MODEL == "Qwen3.6-27B"
    assert runner.model == ("Qwen3.6-27B" if q36 else "Qwen3.8-27B")
    assert launcher.Runner.run_one is launcher.runtime.Runner.run_one
    assert launcher.Runner.main is capture
    expected_jobs = (
        tmp_path / "q36-jobs" if q36 else tmp_path / "spell/bcp/jobs"
    )
    assert Path(runner.jobs) == expected_jobs / "fixture"
    assert vars(runner.args) == vars(arguments(launcher, tmp_path)) | {
        "judge_every": 50,
        "no_judge": False,
    }
    assert launcher.PROMPT == PROMPT
    assert launcher.classify is launcher.runtime.classify


@pytest.mark.parametrize("trace", [False, True])
def test_request_env_usage_and_recording(
    launcher, monkeypatch, tmp_path, trace
):
    args = arguments(launcher, tmp_path)
    args.trace = trace
    runner = launcher.Runner(args)
    task = {"task_id": 7, "question": "  Which entity?  ", "answer": "gold"}
    launches = []
    proxy_keys = (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "all_proxy",
    )
    for key in proxy_keys:
        monkeypatch.setenv(key, "http://offchain.invalid:8080")
    monkeypatch.setenv("KEEP_RECORDING", "yes")

    async def launch(*command, **kwargs):
        launches.append((command, kwargs))
        request = json.loads(Path(command[2]).read_text(encoding="utf-8"))
        expected = {
            "mode": "spell",
            "model": "openai-chat-tc:" + launcher.MODEL,
            "agent_profile": str(tmp_path / "spell/bcp/bcp-tc.agent.edn"),
            "prompt": PROMPT.format(question="Which entity?"),
            "budget": 0,
            "depth": 31,
        }
        if trace:
            expected.update(
                trace=True, trace_dir=str(Path(kwargs["cwd"]) / "spell-trace")
            )
        assert request == expected
        env = kwargs["env"]
        assert not any(key in env for key in proxy_keys)
        assert env["NO_PROXY"] == env["no_proxy"] == "*"
        assert env["KEEP_RECORDING"] == "yes"
        assert env["SPELL_CHAT_API_KEY"] == "fixture-key"
        assert env["SPELL_CHAT_BASE_URL"] == args.gate
        assert json.loads(env["SPELL_CHAT_EXTRA_HEADERS"]) == {
            "x-router-priority": "normal"
        }
        assert json.loads(env["SPELL_CHAT_EXTRA_BODY"]) == {
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        assert env["SPELL_CHAT_MAX_TOKENS"] == "4096"
        assert env["SPELL_CHAT_TIMEOUT_SEC"] == "7200"
        assert env["SPELL_BCP_URL"] == args.search_url
        assert env["SPELL_R"] == args.spell_root
        assert kwargs["start_new_session"] is True
        Path(command[4]).write_text(
            json.dumps(
                {
                    "ok": True,
                    "result": "program value",
                    "usage": {
                        "total": {
                            "calls": 3,
                            "uncached_input_tokens": 10,
                            "cached_input_tokens": 4,
                            "visible_output_tokens": 7,
                            "reasoning_output_tokens": 2,
                            "max_total_tokens": 23,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        Path(env["SPELL_BCP_TOOL_LOG"]).write_text(
            '{"tool":"search"}\n{"tool":"get_document"}\ninvalid\n',
            encoding="utf-8",
        )
        Path(env["SPELL_BCP_ANSWER_FILE"]).write_text(
            " gold \n", encoding="utf-8"
        )

        async def wait():
            return 0

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    asyncio.run(runner.run_one(task, asyncio.Semaphore(1)))
    row = json.loads(Path(runner.ep_path).read_text(encoding="utf-8"))
    assert row == runner.rows["7"]
    assert row["model"] == launcher.MODEL + "+spell"
    assert row["pred_answer"] == "gold"
    assert row["answer_source"] == "finish"
    assert row["turns"] == 3
    assert row["tool_calls"] == 2
    assert row["n_search"] == row["n_get_document"] == 1
    assert row["prompt_tokens"] == 14
    assert row["completion_tokens"] == 9
    assert row["reasoning_tokens"] == 2
    assert row["cached_tokens"] == 4
    assert row["max_call_total_tokens"] == 23
    assert row["error"] is None
    assert row["depth_limit"] == 31
    assert row["max_tokens"] == 4096
    assert row["attempt"] == 1
    progress = json.loads(
        (Path(runner.out) / "progress.json").read_text(encoding="utf-8")
    )
    assert progress["done"] == 1
    assert progress["errors"] == 0
    assert len(launches) == 1
    asyncio.run(runner.run_one(task, asyncio.Semaphore(1)))
    assert runner.rows["7"]["attempt"] == 2


@pytest.mark.parametrize(
    "response,tools,timed_out,error",
    [
        (None, [], False, "abnormal"),
        ({"ok": True, "usage": {"total": {"calls": 1}}}, [], True, "abnormal"),
        ({"error": "maximum context length"}, [], False, "context_overflow"),
        ({"error": "no calls"}, [], False, "abnormal"),
        (
            {"usage": {"total": {"calls": 1}}, "error_data": {"status": 503}},
            [],
            False,
            "abnormal",
        ),
        (
            {"usage": {"total": {"calls": 1}}, "error_data": {"status": 401}},
            [],
            False,
            "upstream_error",
        ),
        (
            {"usage": {"total": {"calls": 1}}, "error_type": "depth"},
            [],
            False,
            None,
        ),
        (
            {"ok": True, "usage": {"total": {"calls": 1}}},
            [{"infra": True}],
            False,
            "abnormal",
        ),
    ],
)
def test_native_classification(launcher, response, tools, timed_out, error):
    assert launcher.classify(response, tools, timed_out, "JVM tail")[0] == error


def test_retry_only_gaps_and_resume(launcher, monkeypatch, tmp_path):
    args = arguments(launcher, tmp_path)
    tasks = [{"task_id": i, "question": "q", "answer": "a"} for i in range(3)]
    Path(args.tasks).write_text(
        "".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8"
    )
    runner = launcher.Runner(args)
    runner.rows = {
        "0": {"task_id": "0", "arm": "spell", "error": None},
        "1": {"task_id": "1", "arm": "spell", "error": "context_overflow"},
    }
    calls = []

    async def attempt(self, task, sem):
        assert isinstance(sem, asyncio.Semaphore)
        calls.append(task["task_id"])
        await self.record(
            {
                "task_id": str(task["task_id"]),
                "arm": "spell",
                "error": "abnormal" if len(calls) == 1 else None,
            }
        )

    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(launcher.runtime.Runner, "run_one", attempt)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    asyncio.run(runner.main())
    assert calls == [2, 2]
    assert sleeps == [600]
    assert launcher.load_rows(runner.ep_path)["2"]["error"] is None
    assert json.loads(
        (Path(runner.out) / "progress.json").read_text(encoding="utf-8")
    )["finished"]


def test_direct_script_help_without_pythonpath(launcher, tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            str(BCP / (launcher.__name__.split(".")[-1] + ".py")),
            "--help",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for option in (
        "--task-ids",
        "--max-tokens",
        "--trace",
        "--spell-root",
        "--no-judge",
        "--depth",
        "--passes",
        "--gate",
    ):
        assert option in result.stdout


def test_bundle_extraction_and_cli_overrides(launcher, monkeypatch, tmp_path):
    args = arguments(launcher, tmp_path)
    calls = []
    captured = []

    def extract(command, *, check):
        calls.append((command, check))

    async def capture(self):
        captured.append(self)

    monkeypatch.setattr(launcher.runtime.subprocess, "run", extract)
    monkeypatch.setattr(launcher.runtime.Runner, "main", capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--tag",
            "custom",
            "--spell-root",
            args.spell_root,
            "--out",
            str(tmp_path / "override"),
            "--max-tokens",
            "123",
            "--gate",
            "http://127.0.0.1:9999/v1",
            "--depth",
            "7",
            "--trace",
            "--no-judge",
            "--passes",
            "2",
            "--task-ids",
            "1,3",
        ],
    )
    launcher.main()
    assert calls == [
        (
            [
                "tar",
                "-xf",
                str(tmp_path / "spell/bundle/spell-bundle.tar"),
                "-C",
                str(tmp_path / "bundle"),
            ],
            True,
        )
    ]
    assert len(captured) == 1
    runner = captured[0]
    assert runner.out == str(tmp_path / "override")
    assert runner.args.max_tokens == 123
    assert runner.args.depth == 7
    assert runner.args.gate == "http://127.0.0.1:9999/v1"
    assert runner.args.trace and runner.args.no_judge
    assert runner.args.passes == 2
    assert runner.args.task_ids == "1,3"


def test_result_answer_fallback_and_budget_stop(
    launcher, monkeypatch, tmp_path
):
    args = arguments(launcher, tmp_path)
    runner = launcher.Runner(args)
    task = {"task_id": "fallback", "question": "q", "answer": "a"}

    async def launch(*command, **_kwargs):
        Path(command[4]).write_text(
            json.dumps(
                {
                    "ok": False,
                    "error_type": "depth",
                    "error": "depth limit",
                    "result": "partial answer",
                    "usage": {"total": {"calls": 30}},
                }
            ),
            encoding="utf-8",
        )

        async def wait():
            return 0

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    asyncio.run(runner.run_one(task, asyncio.Semaphore(1)))
    row = runner.rows["fallback"]
    assert row["pred_answer"] == "partial answer"
    assert row["answer_source"] == "result"
    assert row["error"] is None
    assert row["turns"] == 30
    assert row["spell_ok"] is False


def test_wall_clock_kills_only_owned_process_group(
    launcher, monkeypatch, tmp_path
):
    args = arguments(launcher, tmp_path)
    runner = launcher.Runner(args)
    calls = []
    kills = []

    async def wait():
        calls.append("wait")
        if len(calls) == 1:
            raise TimeoutError
        return -9

    async def launch(*_command, **_kwargs):
        return SimpleNamespace(wait=wait, pid=12345)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(
        launcher.runtime.os, "killpg", lambda pid, sig: kills.append((pid, sig))
    )
    asyncio.run(
        runner.run_one(
            {"task_id": "timeout", "question": "q", "answer": "a"},
            asyncio.Semaphore(1),
        )
    )
    assert kills == [(12345, launcher.runtime.signal.SIGKILL)]
    assert len(calls) == 2
    row = runner.rows["timeout"]
    assert row["error"] == "abnormal"
    assert row["pred_answer"] is None
    assert row["error_detail"] == "per-question wall clock exceeded"
