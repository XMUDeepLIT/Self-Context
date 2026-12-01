"""Offline command, native-interface and real local-HTTP execution contracts."""

import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import pytest

from self_context import launch as launching
from self_context import runner
from self_context.config import Site
from self_context.execution import commands as execution_commands
from self_context.execution import (
    environment,
    interfaces,
    native_jobs,
    preflight,
    processes,
    recording,
    servers,
    settings,
    staging,
)
from self_context.experiments import (
    ABLATIONS,
    BENCHMARKS,
    METHODS,
    MODELS,
    Experiment,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def site(tmp_path):
    return Site(
        ROOT,
        "http://127.0.0.1:8000/v1",
        tmp_path / "models",
        tmp_path / "data",
        tmp_path / "outputs",
    )


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("method", METHODS | ABLATIONS)
def test_full_command_matrix_is_side_effect_free(
    site, model, benchmark, method, monkeypatch
):

    def forbidden(*args, **kwargs):
        pytest.fail("Dry-run performed a runtime operation")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(runner, "reserve_output", forbidden)
    monkeypatch.setattr(runner, "unused_port", forbidden)
    experiment = Experiment(model, benchmark, method, 0)
    plan = launching.launch(experiment, site, dry_run=True)
    actor = next(
        item["argv"] for item in plan["commands"] if item["role"] == "actor"
    )
    assert actor and all(isinstance(item, str) for item in actor)
    assert plan["selected_tasks"] == BENCHMARKS[benchmark].tasks
    assert plan["full_trajectory_requested"]
    assert not site.output_dir.exists()
    assert "docker" not in actor
    roles = [command["role"] for command in plan["commands"]]
    assert roles.count("actor") == 1
    assert all(
        "provenance" not in Path(row["path"]).parts for row in plan["resources"]
    )
    assert "code_version" not in plan
    if benchmark == "bcp":
        assert roles.count("gate") == 1
        assert ("proxy" in roles) == (
            method in settings.PROXY_METHODS | {"acm"}
        )
        assert ("transport" in roles) == (
            method not in settings.PROXY_METHODS | {"acm"}
        )
        assert ("export" in roles) == (method == "clm")
        assert plan["budgets"]["context_tokens"] == (
            28672 if method == "clm" else 131072
        )
        budget_key, amount = {
            "context-folding": ("model_calls", 36),
            "self-compacting": ("model_calls_including_policy", 100),
            "mem1": ("model_calls_including_policy", 100),
            "spell": ("depth_limit", 31),
            "clm": ("max_steps", 30),
        }.get(method, ("actor_turns", 30))
        assert plan["budgets"][budget_key] == amount
    else:
        assert any(
            item["name"] == "AGENTENV_OWNER"
            for item in plan["required_environment"]
        )
        assert plan["budgets"]["n_attempts"] == 1
        assert (
            plan["budgets"]["n_concurrent_trials"]
            == BENCHMARKS[benchmark].tasks
        )
        assert plan["budgets"]["server_context_tokens"] == 262144
        assert ("judge" in roles) == (benchmark == "qwenclaw")
        assert ("proxy" in roles) == (method in settings.PROXY_METHODS)
        assert ("policy" in roles) == (
            method not in settings.PROXY_METHODS | settings.INSTALLED_METHODS
        )
        assert ("transport" in roles) == (method in {"acm", "spell"})


def test_method_environment_and_secret_redaction(site, monkeypatch):
    monkeypatch.setenv("SELF_CONTEXT_CONCISE_NODES", "1")
    monkeypatch.setenv("SELF_CONTEXT_TRACE", "stale")
    site = Site(
        site.root,
        site.model_base_url,
        site.model_dir,
        site.data_dir,
        site.output_dir,
        "secret-test-actor",
    )
    plan = launching.plan_launch(
        Experiment("qwen38", "bcp", "self-context", 0), site, 2
    )
    env = plan["environment"]
    assert "SELF_CONTEXT_CONCISE_NODES" not in env
    assert (
        env["SELF_CONTEXT_SELF"]
        == env["SELF_CONTEXT_CHECKPOINTS"]
        == env["SELF_CONTEXT_EVENT_CKPT"]
        == "1"
    )
    assert env["SELF_CONTEXT_TRACE_FULL"].endswith("trace.full.jsonl.gz")
    assert env["SELF_CONTEXT_AUDIT_DIR"].endswith("wire")
    assert "secret-test-actor" not in json.dumps(plan)
    assert plan["selected_tasks"] == 2


def test_distinct_bcp_budgets(site):
    plans = {
        method: launching.plan_launch(
            Experiment("qwen36", "bcp", method, 0), site
        )
        for method in (
            "self-context",
            "context-folding",
            "self-compacting",
            "mem1",
            "spell",
        )
    }
    assert plans["self-context"]["budgets"]["actor_turns"] == 30
    assert plans["context-folding"]["budgets"]["model_calls"] == 36
    assert (
        plans["self-compacting"]["budgets"]["model_calls_including_policy"]
        == 100
    )
    assert plans["mem1"]["budgets"]["model_calls_including_policy"] == 100
    assert plans["spell"]["budgets"]["depth_limit"] == 31
    assert plans["spell"]["budgets"]["max_output_tokens"] == 4096


def test_preflight_precedes_reservation(site, monkeypatch):
    monkeypatch.setattr(
        runner,
        "reserve_output",
        lambda *args: pytest.fail("reserved before preflight"),
    )
    with pytest.raises(ValueError, match="Missing required"):
        launching.launch(Experiment("qwen38", "bcp", "vanilla", 0), site)
    assert not site.output_dir.exists()


@pytest.mark.parametrize("method", ["acm", "spell", "clm"])
def test_qc_installed_actor_routes_are_internal(site, method):
    plan = launching.plan_launch(
        Experiment("qwen38", "qwenclaw", method, 0), site, 2
    )
    actor = next(
        item["argv"] for item in plan["commands"] if item["role"] == "actor"
    )
    assert actor[1:4] == ["-m", "harbor.cli.main", "run"]
    names = {item["name"] for item in plan["required_environment"]}
    assert not any(
        "POLICY_RECEIPT" in name or "POLICY_URL" in name for name in names
    )
    assert plan["budgets"]["n_attempts"] == 1
    assert "--suite" not in actor


@pytest.mark.parametrize(
    "import_path",
    [
        "harnesses.native.acm:AcmSmokeAgent",
        "package.reexports:Agent",
    ],
)
def test_actor_import_path_syntax(import_path):
    interfaces.validate_import_path(import_path)


@pytest.mark.parametrize(
    "import_path",
    [
        "package",
        "package:",
        ":Agent",
        "package..actor:Agent",
        "package:Agent:extra",
        "package/actor:Agent",
        "package:bad-name",
    ],
)
def test_actor_import_path_rejects_invalid_syntax(import_path):
    with pytest.raises(ValueError, match="Invalid actor import path"):
        interfaces.validate_import_path(import_path)


@pytest.mark.parametrize("limited", [False, True])
def test_local_bcp_launch_uses_parent_helpers(site, monkeypatch, limited):
    exp = Experiment("qwen36", "bcp", "self-context", 0)
    calls = []
    monkeypatch.setattr(
        preflight, "check", lambda *args: calls.append("preflight")
    )
    monkeypatch.setenv("POLICY_PROXY_PORT", "19999")
    monkeypatch.setattr(runner, "unused_port", lambda: 19998)
    monkeypatch.setattr(settings, "canonical_ids", lambda *args: ["task-1"])
    monkeypatch.setattr(
        recording,
        "validate",
        lambda *args: {
            "validated": True,
            "coverage_limitations": ["judge"] if limited else [],
        },
    )
    reserve = runner.reserve_output

    def reservation(*args):
        calls.append("reserve")
        return reserve(*args)

    monkeypatch.setattr(runner, "reserve_output", reservation)
    monkeypatch.setattr(
        runner, "stage_bcp_layout", lambda *args: calls.append("stage")
    )

    @contextmanager
    def proxy(env, port, output):
        assert port == 19999
        assert env["SELF_CONTEXT_CHECKPOINTS"] == "1"
        calls.append("proxy")
        yield

    monkeypatch.setattr(runner, "start_proxy", proxy)

    @contextmanager
    def service(command, env, output, port, role):
        assert role == "gate" and port == 19998
        assert command[command.index("--window") + 1] == "131072"
        calls.append("gate")
        yield

    monkeypatch.setattr(processes, "service", service)
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    from self_context import grading

    def grade(output, *args):
        calls.append("grade")
        (output / "grades.json").write_text('[{"score": 0.5}]')

    monkeypatch.setattr(grading, "grade_bcp", grade)
    report = launching.launch(exp, site, limit=1)
    assert json.loads(Path(report["grades"]).read_text()) == [{"score": 0.5}]
    assert calls[:3] == ["preflight", "reserve", "stage"]
    assert report["status"] == (
        "incomplete-recording" if limited else "completed"
    )
    manifest = json.loads((site.output_dir / exp.name / "run.json").read_text())
    assert manifest["source_hashes"]
    assert manifest["status"] == report["status"]
    assert "code_version" not in manifest and "result_selection" not in manifest
    assert (
        manifest["commands"][2]["argv"][
            manifest["commands"][2]["argv"].index("--proxy") + 1
        ]
        == "http://127.0.0.1:19999/v1"
    )


def test_invalid_limit_rejected_without_resources(site):
    with pytest.raises(ValueError, match="Task limit"):
        launching.plan_launch(
            Experiment("qwen38", "bcp", "vanilla", 0), site, 831
        )


def test_policy_server_uses_real_session_api_without_running_tools(
    tmp_path, monkeypatch
):
    import uvicorn
    from fastapi.testclient import TestClient

    source = tmp_path / "native_bridge_test.py"
    source.write_text(
        'def get_tokenizers(model):\n return ("count", "native")\nclass NativeSession:\n def __init__(self, sid, body, bench, out, *tokens):\n  self.sid, self.bench, self.tokens = sid, bench, tokens\n async def handle(self, body):\n  return {"session": self.sid, "benchmark": self.bench, "tokenizers": self.tokens}\n'
    )
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    servers.policy_server(
        source, "tb21", "selfcompact", tmp_path / "policy", 8420
    )
    with TestClient(apps[0]) as client:
        assert client.get("/health").json()["method"] == "selfcompact"
        body = {"model": "Qwen3.8-27B", "messages": []}
        assert client.post("/v1/chat/completions", json=body).status_code == 400
        headers = {"X-Session-ID": "task-a"}
        response = client.post(
            "/v1/chat/completions", json=body, headers=headers
        )
        assert response.json() == {
            "session": "task-a",
            "benchmark": "tb",
            "tokenizers": ["count", "native"],
        }


def test_plan_redacts_credentials_in_misconfigured_external_url(
    site, monkeypatch
):
    monkeypatch.setenv(
        "BCP_SEARCH_URL",
        "https://user:private-password@example/search?token=private-query",
    )
    plan = launching.plan_launch(Experiment("qwen38", "bcp", "spell", 0), site)
    public = json.dumps(plan)
    assert "private-password" not in public
    assert "private-query" not in public


@pytest.fixture
def native_resources(site, tmp_path, monkeypatch):
    from harnesses.native import assets

    monkeypatch.setattr(
        assets,
        "validate_profile",
        lambda path: json.loads(Path(path).read_text()),
    )
    monkeypatch.setenv("NATIVE_PYTHON", __import__("sys").executable)
    monkeypatch.setenv("CLM_PYTHON", __import__("sys").executable)
    monkeypatch.setenv("AGENTENV_OWNER", "offline-test")
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    monkeypatch.setenv("JUDGE_API_KEY", "private-judge-value")
    monkeypatch.setenv("SELF_CONTEXT_SHIM", str(tmp_path / "shim"))
    (tmp_path / "spell-bundle.tar").write_bytes(b"offline unit-test resource")
    monkeypatch.setenv("SPELL_BUNDLE", str(tmp_path / "spell-bundle.tar"))
    clm = tmp_path / "clm-checkout/clm/clm_harness/clm_agent"
    clm.mkdir(parents=True)
    (clm / "harness.py").write_text("class ClmAgent:\n pass\n")
    monkeypatch.setenv("SELF_CONTEXT_CLM_PATH", str(tmp_path / "clm-checkout"))
    (tmp_path / "shim").mkdir()
    (tmp_path / "shim/musl_shim.sh").write_text("#!/bin/sh\n")
    paths = {}
    for bench, count in (("tb21", 89), ("qwenclaw", 100)):
        directory = tmp_path / bench
        tasks = directory / "tasks"
        for i in range(count):
            (tasks / f"task_{i:03d}").mkdir(parents=True)
        templates = {f"task_{i:03d}": "verified-template" for i in range(count)}
        (directory / "templates.json").write_text(json.dumps(templates))
        resources = {}
        for name in ("harbor", "mini_swe", "offline_bundle", "qc_dataset"):
            asset = directory / name
            asset.mkdir()
            resources[name] = {
                "path": str(asset),
                "manifest": str(directory / (name + ".manifest.json")),
            }
        for method in ("standard", "clm"):
            profile = directory / (method + ".json")
            profile.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "benchmark": "terminal-bench"
                        if bench == "tb21"
                        else "qwenclawbench",
                        "harbor_version": "0.16.1"
                        if method == "clm"
                        else "0.20.0",
                        "tasks": "tasks",
                        "task_manifest": "tasks.manifest.json",
                        "template_map": "templates.json",
                        "owner": "offline-test",
                        "assets": resources,
                    }
                )
            )
            key = (
                ("TB21" if bench == "tb21" else "QWENCLAW")
                + ("_CLM" if method == "clm" else "")
                + "_PROFILE"
            )
            monkeypatch.setenv(key, str(profile))
            paths[bench, method] = profile
    return paths


@pytest.mark.parametrize("benchmark", ["tb21", "qwenclaw"])
@pytest.mark.parametrize("method", ["acm", "spell", "clm"])
def test_real_native_builder_jobs_preserve_actor_and_verifier(
    site, native_resources, benchmark, method
):
    experiment = Experiment("qwen38", benchmark, method, 0)
    plan = launching.plan_launch(experiment, site)
    env = environment.for_run(experiment, site, Path(plan["output"]), 8420)
    built = native_jobs.build(experiment, site, plan, env)
    job = built["job"]
    assert job["n_attempts"] == 1 and job["retry"]["max_retries"] == 0
    assert job["n_concurrent_trials"] == (89 if benchmark == "tb21" else 100)
    assert built["argv_prefix"][1:] == ["-m", "harbor.cli.main", "run"]
    actor = job["agents"][0]
    assert actor["import_path"] == settings.AGENTS[method]
    assert "override_timeout_sec" not in actor
    assert (
        "agent/trajectory.json" in built["artifact_contract"]
        or method == "spell"
    )
    if method == "clm":
        assert (
            job["environment"]["import_path"]
            == "harnesses.native.agentenv16:ClmAgentEnv"
        )
        assert actor["kwargs"]["context_budget_tokens"] == 32000
        assert actor["kwargs"]["emit_ctx_trajectory"]
    if benchmark == "qwenclaw":
        assert "JUDGE_API_KEY" in job["verifier"]["env"]
        assert "verifier/grading.json" in built["artifact_contract"]


def test_qc_installed_launch_runs_builder_and_original_verifier_extraction(
    site, native_resources, monkeypatch
):
    experiment = Experiment("qwen38", "qwenclaw", "acm", 0)
    monkeypatch.setattr(preflight, "check", lambda *args: None)

    @contextmanager
    def service(command, env, output, port, role):
        assert (
            role in {"transport", "judge"}
            and command[command.index("--host") + 1] == "0.0.0.0"
        )
        if role == "judge":
            (output / "judge-wire.full.jsonl").touch()
            yield
            return
        (output / "transport.full.jsonl").write_text(
            json.dumps(
                {"request": {"messages": []}, "response": {"choices": []}}
            )
            + "\n"
        )
        yield

    monkeypatch.setattr(processes, "service", service)
    monkeypatch.setattr(runner, "unused_port", lambda: 18420)
    commands = []

    def process(command, **kwargs):
        commands.append(command)
        assert command[1:4] == ["-m", "harbor.cli.main", "run"]
        job = json.loads(Path(command[-1]).read_text())
        assert job["n_attempts"] == 1 and job["n_concurrent_trials"] == 1
        assert (
            Path(kwargs["env"]["NATIVE_POLICY_PAYLOAD"]).parent == kwargs["cwd"]
        )
        assert (
            job["agents"][0]["import_path"]
            == "harnesses.native.acm:AcmSmokeAgent"
        )
        trial = Path(job["jobs_dir"]) / "run/task_000__trial"
        (trial / "agent").mkdir(parents=True)
        (trial / "verifier").mkdir()
        for name in ("mini-swe-agent.trajectory.json", "trajectory.json"):
            (trial / "agent" / name).write_text(
                '{"messages": [{"role": "user", "content": "offline contract"}], "steps": [{"role": "user", "message": "offline contract"}]}'
            )
        (trial / "result.json").write_text(
            json.dumps(
                {"task_id": {"path": "tasks/task_000"}, "exception_info": None}
            )
        )
        (trial / "verifier/reward.txt").write_text("0.375")
        (trial / "verifier/grading.json").write_text(
            json.dumps(
                {
                    "task_id": "task_000",
                    "score": 0.375,
                    "max_score": 1,
                    "grading_type": "hybrid",
                }
            )
        )
        (trial / "verifier/transcript.json").write_text(
            '["mocked offline process contract"]'
        )

    monkeypatch.setattr(subprocess, "run", process)
    result = launching.launch(experiment, site, limit=1)
    assert len(commands) == 1 and result["status"] == "completed"
    output = Path(result["output"])
    assert json.loads((output / "grades.json").read_text())[0]["score"] == 0.375
    manifest = json.loads((output / "run.json").read_text())
    assert (
        manifest["native_job"]["verifier"]["env"]["JUDGE_API_KEY"]
        == "<redacted>"
    )
    assert manifest["full_trajectory_validation"]["validated"]
    assert (output / "native-config.json").stat().st_mode & 63 == 0


def test_bcp_all_policies_use_exactly_one_128k_gate_and_auth_transport(site):
    for method in METHODS | ABLATIONS:
        experiment = Experiment("qwen36", "bcp", method, 0)
        plan = launching.plan_launch(experiment, site)
        assert [row["role"] for row in plan["commands"]].count("gate") == 1
        assert (
            sum(
                row["role"] in {"proxy", "transport"}
                for row in plan["commands"]
            )
            == 1
        )
        env = environment.for_run(
            experiment, site, Path(plan["output"]), 8420, 8421
        )
        assert env["SELF_CONTEXT_UPSTREAM_URL"] == "http://127.0.0.1:8421/v1"
        assert env["SELF_CONTEXT_API_BASE"] == "http://127.0.0.1:8420/v1"
        assert (
            env["SELF_CONTEXT_MODEL_URL"]
            == "http://127.0.0.1:8420/v1/chat/completions"
        )
        assert env["SELF_CONTEXT_SPELL_JOBS"].startswith(plan["output"])
        if method not in settings.PROXY_METHODS:
            assert env["SELF_CONTEXT_MODE"] == "passthrough"


@pytest.mark.parametrize(
    ("benchmark", "bridge"),
    [("qwenclaw", "native_bridge_qc.py"), ("tb21", "native_bridge_tb.py")],
)
def test_folding_uses_consolidated_native_bridge(site, benchmark, bridge):
    plan = launching.plan_launch(
        Experiment("qwen38", benchmark, "context-folding", 0), site
    )
    policy = next(
        row["argv"] for row in plan["commands"] if row["role"] == "policy"
    )
    assert policy[policy.index("--source") + 1].endswith(bridge)


def test_bcp_folding_uses_consolidated_driver(site):
    plan = launching.plan_launch(
        Experiment("qwen38", "bcp", "context-folding", 0), site, limit=2
    )
    actor = next(
        row["argv"] for row in plan["commands"] if row["role"] == "actor"
    )
    assert Path(actor[1]).name == "run_bcp.py"
    assert actor[actor.index("--workers") + 1] == "2"
    assert plan["budgets"] == {
        "model_calls": 36,
        "external_tool_calls": 30,
        "context_tokens": 131072,
        "session_seconds": 5400,
        "native_action_seconds": 120,
    }


def test_import_preflight_dynamically_checks_real_class(site, monkeypatch):
    import sys

    monkeypatch.setenv("NATIVE_PYTHON", sys.executable)
    experiment = Experiment("qwen38", "tb21", "vanilla", 0)
    env = dict(__import__("os").environ, PYTHONPATH=str(site.root / "src"))
    built = {
        "job": {
            "agents": [{"import_path": "self_context.experiments:Experiment"}],
            "environment": {"import_path": "self_context.config:Site"},
        },
        "environment": {},
    }
    interfaces.check_native(experiment, site, env, built)
    built["job"]["agents"][0][
        "import_path"
    ] = "self_context.experiments:MissingClass"
    with pytest.raises(ValueError, match="import failed"):
        interfaces.check_native(experiment, site, env, built)


@pytest.mark.parametrize("backend", ["docker", "agentenv"])
def test_clm_profile_is_staged_and_internal_exporter_recovers_answer(
    site, tmp_path, monkeypatch, backend
):
    import hashlib

    from harnesses.native import assets

    monkeypatch.setattr(
        assets,
        "validate_profile",
        lambda path: json.loads(Path(path).read_text()),
    )
    monkeypatch.setenv("AGENTENV_OWNER", "test-owner")
    monkeypatch.setenv("BCP_SEARCH_URL", "http://search.example:8490")
    tasks = site.data_dir / "bcp/build/tasks830.jsonl"
    tasks.parent.mkdir(parents=True)
    tasks.write_text(
        "".join(
            json.dumps(
                {
                    "task_id": f"t{i:03d}",
                    "question": f"Question {i}",
                    "answer": f"host-secret-{i}",
                    "domain": "offline-fixture",
                }
            )
            + "\n"
            for i in range(830)
        )
    )
    from harnesses import bcp_clm

    fixture_core = [json.loads(line) for line in tasks.read_text().splitlines()]
    fixture_digest = hashlib.sha256(
        json.dumps(
            fixture_core,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    monkeypatch.setattr(
        bcp_clm, "_expected_core_digest", lambda: fixture_digest
    )
    templates = tmp_path / "templates.json"
    templates.write_text(
        json.dumps({f"t{i:03d}": "verified-bcp-template" for i in range(830)})
    )
    source = tmp_path / "bcp-profile.json"
    source.write_text(
        json.dumps(
            {
                "schema": 1,
                "backend": backend,
                "owner": "test-owner",
                "benchmark": "bcp-clm",
                "harbor_version": "0.16.1",
                "template_map": str(templates),
                "host_tasks_sha256": hashlib.sha256(
                    tasks.read_bytes()
                ).hexdigest(),
                "assets": {
                    "harbor": {
                        "path": str(tmp_path / "harbor16"),
                        "manifest": str(tmp_path / "harbor16.manifest.json"),
                    }
                },
            }
        )
    )
    if backend == "docker":
        profile = json.loads(source.read_text())
        profile.pop("template_map")
        source.write_text(json.dumps(profile))
    monkeypatch.setenv("BCP_CLM_PROFILE", str(source))
    experiment = Experiment("qwen38", "bcp", "clm", 0)
    output = tmp_path / "run"
    output.mkdir()
    staged = staging.stage_clm_profile(experiment, site, output)
    staged_data = json.loads(staged.read_text())
    assert staged_data["backend"] == backend
    if backend == "docker":
        assert (
            "template_map" not in staged_data
            and not (staged.parent / "templates.json").exists()
        )
        assert (
            staged.parent / "tasks/t000/environment/docker-compose.yaml"
        ).read_text() == bcp_clm.COMPOSE
        assert (
            staged.parent / "tasks/t000/environment/Dockerfile"
        ).read_text() == bcp_clm.DOCKERFILE
    else:
        assert "template_map" in staged_data

    data = json.loads(staged.read_text())
    assert (
        data["benchmark"] == "bcp-clm"
        and staged.parent == output / "clm-assets"
    )
    assert (
        "host-secret"
        not in (staged.parent / "tasks/t000/instruction.md").read_text()
    )
    assert (staged.parent / "tasks/t000/tests/test.sh").is_file()
    trial = output / "native/run/t000__trial"
    (trial / "agent/context_snapshots").mkdir(parents=True)
    (trial / "verifier").mkdir()
    (trial / "result.json").write_text(
        json.dumps({"task_id": {"path": "tasks/t000"}})
    )
    (trial / "agent/trajectory.json").write_text(
        '[{"role":"user","content":"offline contract"}]'
    )
    (trial / "agent/context_snapshots/turn-0.json").write_text(
        '{"messages": [{"role":"user","content":"offline contract"}]}'
    )
    (trial / "agent/usage.json").write_text(
        json.dumps(
            {"n_lm_calls": 3, "prompt_tokens": 123, "completion_tokens": 45}
        )
    )
    (trial / "verifier/answer.txt").write_text("host-secret-0\n")
    episodes = output / "actor/episodes.jsonl"
    staging.export_bcp_clm(
        output / "native", tasks, episodes, "Qwen3.8-27B", limit=1
    )
    row = json.loads(episodes.read_text())
    assert row["pred_answer"] == row["gold_answer"] == "host-secret-0"
    assert row["prompt_tokens"] == 123 and row["completion_tokens"] == 45
    assert row["n_lm_calls"] == 3


def test_byte_forwarder_preserves_sampling_roles_tools_and_body(
    site, tmp_path, monkeypatch
):
    import httpx
    import uvicorn
    from fastapi.testclient import TestClient

    (apps, calls) = ([], [])
    monkeypatch.setenv("MODEL_API_KEY", "private-upstream-auth")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))

    class Reply:
        status_code = 200
        content = b'{"choices":[{"message":{"role":"assistant","content":"answer"}}],"usage":{"prompt_tokens":3,"completion_tokens":2}}'

        def json(self):
            return json.loads(self.content)

    class OfflineClient:

        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        @asynccontextmanager
        async def stream(self, method, url, **kwargs):
            reply = await self.request(method, url, **kwargs)
            reply.headers = {}

            async def chunks():
                yield reply.content

            reply.aiter_bytes = chunks
            yield reply

        async def request(self, method, url, **kwargs):
            calls.append((method, url, kwargs))
            return Reply()

    monkeypatch.setattr(httpx, "AsyncClient", OfflineClient)
    servers.forward_server(
        "http://local-gate:8421/v1", 8420, tmp_path / "transport.jsonl"
    )
    raw = b'{"model":"Qwen3.8-27B", "messages":[{"role":"user","content":"task"},{"role":"system","content":"keep this role"}],"temperature":0.7,"top_p":0.95,"max_tokens":4096,"seed":5,"tools":[],"chat_template_kwargs":{"enable_thinking":false}}'
    with TestClient(apps[0]) as client:
        response = client.post("/v1/chat/completions", content=raw)
    assert response.content == Reply.content
    assert calls[0][1] == "http://local-gate:8421/v1/chat/completions"
    assert calls[0][2]["content"] == raw
    assert (
        calls[0][2]["headers"]["Authorization"]
        == "Bearer private-upstream-auth"
    )
    assert (
        "private-upstream-auth"
        not in (tmp_path / "transport.jsonl").read_text()
    )
    assert recording.validate_transport(tmp_path / "transport.jsonl") == 1


def test_native_sse_preserves_actual_reply_tools_reasoning_and_usage():
    import asyncio

    reply = {
        "id": "call-real",
        "created": 123,
        "model": "Qwen3.8-27B",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "actual reasoning",
                    "tool_calls": [
                        {
                            "id": "tool-1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": '{"command":"pwd"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }

    async def collect():
        return [chunk async for chunk in servers.completion_events(reply)]

    chunks = asyncio.run(collect())
    assert chunks[-1] == "data: [DONE]\n\n"
    first = json.loads(chunks[0][6:])
    assert (
        first["choices"][0]["delta"]["reasoning_content"] == "actual reasoning"
    )
    assert (
        first["choices"][0]["delta"]["tool_calls"][0]["function"]
        == reply["choices"][0]["message"]["tool_calls"][0]["function"]
    )
    assert json.loads(chunks[-2][6:])["usage"] == reply["usage"]


def test_proxy_native_methods_keep_generic_installed_actor_and_original_config(
    site, native_resources, tmp_path, monkeypatch
):
    import yaml

    config = {
        "agent": {"step_limit": 100},
        "model": {
            "model_class": "litellm",
            "model_kwargs": {
                "temperature": 0.6,
                "top_p": 0.95,
                "max_tokens": 32768,
                "extra_body": {
                    "top_k": 20,
                    "min_p": 0,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            },
        },
    }
    path = tmp_path / "mini-native.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("NATIVE_METHOD_CONFIG", str(path))
    experiment = Experiment("qwen38", "tb21", "self-context", 0)
    plan = launching.plan_launch(experiment, site)
    env = environment.for_run(experiment, site, Path(plan["output"]), 8420)
    built = native_jobs.build(experiment, site, plan, env)
    actor = built["job"]["agents"][0]
    assert (
        actor["import_path"]
        == "harnesses.native.offline_agent:MiniSweAgentOffline"
    )
    assert actor["kwargs"]["config"] == config
    assert built["job"]["n_concurrent_trials"] == 89
    config["agent"]["agent_class"] = "harbor_acm.AcmAgent"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="generic mini-swe"):
        native_jobs.build(experiment, site, plan, env)


@pytest.mark.parametrize("benchmark", ["tb21", "qwenclaw"])
@pytest.mark.parametrize("method", ["acm", "spell"])
def test_installed_guest_actor_uses_run_owned_routable_raw_transport(
    site, native_resources, monkeypatch, benchmark, method
):
    monkeypatch.setenv("POLICY_PROXY_PORT", "19437")
    experiment = Experiment("qwen38", benchmark, method, 0)
    plan = launching.plan_launch(experiment, site)
    env = environment.for_run(
        experiment, site, Path(plan["output"]), plan["proxy_port"]
    )
    job = native_jobs.build(experiment, site, plan, env)
    command = next(
        row["argv"] for row in plan["commands"] if row["role"] == "transport"
    )
    assert command[command.index("--host") + 1] == "0.0.0.0"
    assert command[command.index("--port") + 1] == "19437"
    assert command[command.index("--upstream") + 1] == site.model_base_url
    assert (
        job["environment"]["OPENAI_BASE_URL"]
        == "http://sandbox-host.example:19437/v1"
    )
    assert (
        job["environment"]["SELF_CONTEXT_API_BASE"]
        == plan["listener"]["public_api_url"]
    )
    assert plan["listener"]["local_api_url"] == "http://127.0.0.1:19437/v1"
    assert not any(row["role"] in {"proxy", "gate"} for row in plan["commands"])
    assert job["job"]["n_concurrent_trials"] == (
        89 if benchmark == "tb21" else 100
    )
    kwargs = job["job"]["agents"][0]["kwargs"]
    if method == "acm":
        assert "max_tokens" not in kwargs
        assert kwargs["config"]["model"]["model_kwargs"]["max_tokens"] == 32768
    else:
        assert kwargs["max_tokens"] == 32768


@pytest.mark.parametrize(
    "method",
    [
        "self-context",
        "vanilla",
        "sla",
        "graph-only",
        "fold-only",
        "flat-xml",
        "context-folding",
        "self-compacting",
        "mem1",
    ],
)
def test_native_policy_listener_and_guest_url_share_host_and_port(
    site, monkeypatch, method
):
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    monkeypatch.setenv("POLICY_PROXY_PORT", "19438")
    experiment = Experiment("qwen36", "qwenclaw", method, 0)
    plan = launching.plan_launch(experiment, site)
    service = next(
        row["argv"]
        for row in plan["commands"]
        if row["role"] in {"proxy", "policy"}
    )
    actor = next(
        row["argv"] for row in plan["commands"] if row["role"] == "actor"
    )
    assert service[service.index("--host") + 1] == "0.0.0.0"
    assert service[service.index("--port") + 1] == "19438"
    assert (
        actor[actor.index("--base-url") + 1]
        == plan["listener"]["public_api_url"]
        == "http://sandbox-host.example:19438/v1"
    )
    if method in settings.PROXY_METHODS:
        assert (
            "self_context.gateway:create_app" in service
            and "--factory" in service
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:19438/v1",
        "http://0.0.0.0:19438/v1",
        "http://sandbox-host.example:19439/v1",
        "http://other-host.example:19438/v1",
    ],
)
def test_legacy_policy_url_cannot_invent_an_unowned_forward(
    site, monkeypatch, url
):
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    monkeypatch.setenv("POLICY_PROXY_PORT", "19438")
    monkeypatch.setenv("NATIVE_POLICY_PUBLIC_URL", url)
    with pytest.raises(ValueError):
        launching.plan_launch(Experiment("qwen38", "tb21", "vanilla", 0), site)


def test_matching_legacy_url_and_ipv6_listener_are_supported(site, monkeypatch):
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "2001:db8::37")
    monkeypatch.setenv("POLICY_PROXY_PORT", "19438")
    monkeypatch.setenv(
        "NATIVE_POLICY_PUBLIC_URL", "http://[2001:db8::37]:19438/v1"
    )
    plan = launching.plan_launch(
        Experiment("qwen38", "tb21", "vanilla", 0), site
    )
    assert plan["listener"]["bind_host"] == "::"
    assert plan["listener"]["probe_base_url"] == "http://[::1]:19438"
    assert (
        plan["listener"]["public_api_url"] == "http://[2001:db8::37]:19438/v1"
    )


def test_unconfigured_sandbox_host_is_a_missing_prerequisite_not_loopback(
    site, monkeypatch
):
    monkeypatch.delenv("NATIVE_ADVERTISE_HOST", raising=False)
    monkeypatch.delenv("NATIVE_POLICY_PUBLIC_URL", raising=False)
    plan = launching.plan_launch(Experiment("qwen38", "tb21", "acm", 0), site)
    requirement = next(
        row
        for row in plan["required_environment"]
        if row["name"] == "NATIVE_ADVERTISE_HOST"
    )
    assert not requirement["available"] and (not plan["ready"])


def test_host_clm_needs_no_sandbox_model_url(
    site, native_resources, monkeypatch
):
    monkeypatch.delenv("NATIVE_ADVERTISE_HOST", raising=False)
    monkeypatch.delenv("BCP_MODEL_PUBLIC_URL", raising=False)
    experiment = Experiment("qwen38", "tb21", "clm", 0)
    plan = launching.plan_launch(experiment, site)
    env = environment.for_run(
        experiment, site, Path(plan["output"]), plan["proxy_port"]
    )
    built = native_jobs.build(experiment, site, plan, env)
    assert (
        built["job"]["agents"][0]["kwargs"]["api_base"] == site.model_base_url
    )
    assert not any(
        row["role"] in {"proxy", "policy", "transport"}
        for row in plan["commands"]
    )
    assert "NATIVE_ADVERTISE_HOST" not in {
        row["name"] for row in plan["required_environment"]
    }
    bcp = launching.plan_launch(Experiment("qwen38", "bcp", "clm", 0), site)
    assert "BCP_MODEL_PUBLIC_URL" not in {
        row["name"] for row in bcp["required_environment"]
    }


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:19440",
        "http://127.0.0.1:19440",
        "http://0.0.0.0:19440",
    ],
)
def test_bcp_clm_guest_corpus_service_cannot_be_host_loopback(
    site, monkeypatch, url
):
    monkeypatch.setenv("BCP_CLM_BACKEND", "agentenv")
    monkeypatch.setenv("BCP_SEARCH_URL", url)
    with pytest.raises(ValueError, match="loopback|wildcard"):
        launching.plan_launch(Experiment("qwen38", "bcp", "clm", 0), site)


def test_native_python_symlink_retains_venv_identity(
    site, native_resources, monkeypatch, tmp_path
):
    import sys

    interpreter = tmp_path / "isolated-venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    monkeypatch.setenv("NATIVE_PYTHON", str(interpreter))
    experiment = Experiment("qwen38", "tb21", "acm", 0)
    plan = launching.plan_launch(experiment, site)
    env = environment.for_run(
        experiment, site, Path(plan["output"]), plan["proxy_port"]
    )
    built = native_jobs.build(experiment, site, plan, env)
    assert built["argv_prefix"][0] == str(interpreter)
    assert next(
        row["argv"][0] for row in plan["commands"] if row["role"] == "actor"
    ) == str(interpreter)


def test_gate_startup_failure_includes_actual_role_and_raw_diagnostic(tmp_path):
    import os
    import sys

    command = [
        sys.executable,
        "-c",
        "raise ModuleNotFoundError('missing_jinja2_startup_marker')",
    ]
    with (
        pytest.raises(RuntimeError, match="gate exited") as caught,
        processes.service(
            command, dict(os.environ), tmp_path, runner.unused_port(), "gate"
        ),
    ):
        pytest.fail("Dead gate became ready")
    assert "ModuleNotFoundError" in str(caught.value)
    assert "missing_jinja2_startup_marker" in str(caught.value)
    assert "gate.log" in str(caught.value)
    assert "Policy bridge" not in str(caught.value)


def test_real_http_transport_listener_preserves_request_and_response_bytes(
    site, tmp_path
):
    """Actual local HTTP only; no model endpoint or sandbox is contacted."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import httpx

    from self_context.network import Listener

    seen = []
    answer = b'{"choices": [{"message": {"role":"assistant", "content":"unchanged"}}], "usage":{"prompt_tokens":9,"completion_tokens":4}}'

    class Echo(BaseHTTPRequestHandler):

        def do_POST(self):
            seen.append(
                (
                    self.path,
                    self.rfile.read(int(self.headers["Content-Length"])),
                    dict(self.headers),
                )
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    port = runner.unused_port()
    listener = Listener.for_sandbox(port, "sandbox-host.example")
    base = f"http://127.0.0.1:{upstream.server_port}/v1"
    command = execution_commands.transport(base, listener, tmp_path)
    env = environment.for_run(
        Experiment("qwen38", "bcp", "vanilla", 0), site, tmp_path, port
    )
    env["MODEL_API_KEY"] = "offline-transport-auth"
    body = b'{"messages":[{"role":"user","content":"task"},{"role":"system","content":"preserve role"}], "model":"Qwen3.8-27B", "temperature":0.6, "top_p":0.95, "max_tokens":32768, "tools":[],"stream":false}'
    try:
        with processes.service(command, env, tmp_path, port, "transport"):
            with httpx.Client(trust_env=False) as client:
                response = client.post(
                    listener.local_api_url + "/chat/completions",
                    content=body,
                    headers={"X-Session-ID": "offline-real-http"},
                )
            assert response.status_code == 200 and response.content == answer
        assert seen[0][0] == "/v1/chat/completions" and seen[0][1] == body
        assert seen[0][2]["Authorization"] == "Bearer offline-transport-auth"
        assert (
            next(
                value
                for (key, value) in seen[0][2].items()
                if key.lower() == "x-session-id"
            )
            == "offline-real-http"
        )
        assert (
            recording.validate_transport(tmp_path / "transport.full.jsonl") == 1
        )
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("method", ["vanilla", "mem1"])
def test_bcp_fixed_proxy_port_is_resolved_once_and_used_by_actual_services(
    site, monkeypatch, method
):
    monkeypatch.setenv("POLICY_PROXY_PORT", "19443")
    monkeypatch.delenv("BCP_GATE_PORT", raising=False)
    (allocated, services, actors) = ([], [], [])

    def allocate():
        allocated.append(19997)
        return 19997

    monkeypatch.setattr(runner, "unused_port", allocate)
    monkeypatch.setattr(preflight, "check", lambda *args: None)
    monkeypatch.setattr(settings, "canonical_ids", lambda *args: ["task-0"])
    monkeypatch.setattr(runner, "stage_bcp_layout", lambda *args: None)
    monkeypatch.setattr(
        recording,
        "validate",
        lambda *args: {"requested": True, "validated": True},
    )

    @contextmanager
    def service(command, env, output, port, role):
        assert command[command.index("--port") + 1] == str(port)
        services.append((role, port))
        yield

    @contextmanager
    def proxy(env, port, output):
        services.append(("proxy", port))
        yield

    monkeypatch.setattr(processes, "service", service)
    monkeypatch.setattr(runner, "start_proxy", proxy)

    def actor(command, **kwargs):
        actors.append(command)
        assert (
            kwargs["env"]["SELF_CONTEXT_API_BASE"]
            == "http://127.0.0.1:19443/v1"
        )
        assert (
            kwargs["env"]["SELF_CONTEXT_UPSTREAM_URL"]
            == "http://127.0.0.1:19997/v1"
        )

    monkeypatch.setattr(subprocess, "run", actor)
    from self_context import grading

    monkeypatch.setattr(grading, "grade_bcp", lambda *args: None)
    result = launching.launch(
        Experiment("qwen38", "bcp", method, 7), site, limit=1
    )
    assert result["status"] == "completed" and allocated == [19997]
    assert services == [
        ("gate", 19997),
        ("proxy" if method == "vanilla" else "transport", 19443),
    ]
    assert len(actors) == 1


def test_bcp_clm_host_model_uses_local_run_gate_not_a_public_vm_url(
    site, native_resources, monkeypatch
):
    import harnesses.bcp_clm as clm

    monkeypatch.delenv("BCP_MODEL_PUBLIC_URL", raising=False)
    monkeypatch.setenv(
        "BCP_NATIVE_PROFILE", str(native_resources["tb21", "clm"])
    )
    captured = []

    def build(profile, **kwargs):
        captured.append(kwargs)
        return {
            "job": {
                "agents": [
                    {"import_path": settings.AGENTS["clm"], "kwargs": {}}
                ],
                "environment": {
                    "import_path": "harnesses.native.agentenv16:ClmAgentEnv"
                },
            },
            "environment": {},
            "argv_prefix": [],
        }

    monkeypatch.setattr(clm, "build_job", build)
    experiment = Experiment("qwen38", "bcp", "clm", 0)
    plan = launching.plan_launch(experiment, site, port=19444)
    env = environment.for_run(experiment, site, Path(plan["output"]), 19444)
    native_jobs.build(experiment, site, plan, env)
    assert captured[0]["actor_base_url"] == "http://127.0.0.1:19444/v1"
    assert captured[0]["concurrency"] == 830


def test_planned_gateway_command_matches_actual_runner_factory_and_probe(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import httpx

    (commands, probes) = ([], [])
    process = SimpleNamespace(returncode=None)
    process.poll = lambda: process.returncode
    process.terminate = lambda: setattr(process, "returncode", 0)
    process.kill = process.terminate
    process.wait = lambda **kwargs: 0
    monkeypatch.setattr(
        runner.subprocess,
        "Popen",
        lambda command, **kwargs: commands.append(command) or process,
    )

    def health(self, url, **kwargs):
        probes.append(url)
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(httpx.Client, "get", health)
    with runner.start_proxy({"SELF_CONTEXT_PROXY_BIND": "::"}, 19446, tmp_path):
        assert commands == [execution_commands.proxy(19446, "::")]
    assert probes == ["http://[::1]:19446/health"]
    assert process.returncode == 0


def test_bcp_clm_original_docker_default_needs_no_e2b_or_template(
    site, monkeypatch
):
    for key in list(__import__("os").environ):
        if (
            key.startswith(("E2B_", "BCP_CLM_", "BCP_NATIVE_", "NATIVE_"))
            or key == "AGENTENV_OWNER"
        ):
            monkeypatch.delenv(key)
    monkeypatch.setenv("BCP_SEARCH_URL", "http://127.0.0.1:18490")
    plan = launching.plan_launch(Experiment("qwen38", "bcp", "clm", 0), site)
    assert plan["backend"] == "docker"
    names = {row["name"] for row in plan["required_environment"]}
    assert not names & {
        "E2B_API_URL",
        "E2B_SANDBOX_URL",
        "E2B_API_KEY",
        "AGENTENV_OWNER",
        "BCP_TEMPLATE",
        "BCP_MODEL_PUBLIC_URL",
    }
    assert any(
        row["purpose"] == "host Docker CLI with Compose"
        for row in plan["resources"]
    )
    assert any(row["kind"] == "socket" for row in plan["resources"])
    assert plan["budgets"] == {
        "max_steps": 30,
        "context_tokens": 28672,
        "reserve_tokens": 2048,
        "max_output_tokens": 4096,
        "temperature": 0,
        "top_p": 0.95,
        "enable_thinking": False,
    }


def test_benchmark_adapters_are_real_abstract_strategies_used_by_public_planner(
    site, monkeypatch
):
    import inspect

    from self_context.execution.adapters import dispatch as adapters
    from self_context.execution.adapters.base import BenchmarkAdapter

    assert inspect.isabstract(BenchmarkAdapter)
    with pytest.raises(TypeError):
        BenchmarkAdapter()
    seen = []
    for benchmark in ("bcp", "tb21", "qwenclaw"):
        adapter = adapters.for_benchmark(benchmark)
        original = type(adapter).plan

        def traced(self, context, plan, original=original):
            seen.append((type(self).__name__, context.experiment.benchmark))
            return original(self, context, plan)

        monkeypatch.setattr(type(adapter), "plan", traced)
        result = launching.plan_launch(
            Experiment("qwen38", benchmark, "vanilla", 0), site
        )
        assert (
            result["commands"] and "benchmark_defaults" in result["experiment"]
        )
        assert "benchmark_settings" not in result["experiment"]
    assert [row[1] for row in seen] == ["bcp", "tb21", "qwenclaw"]
    assert len({row[0] for row in seen}) == 3
    with pytest.raises(KeyError):
        adapters.for_benchmark("unsupported")


def test_public_launch_api_and_service_entrypoint_abi(site):
    import os
    import sys

    from self_context.execution import planning, run

    assert (
        launching.plan_launch is planning.plan_launch
        and launching.launch is run.launch
    )
    assert set(launching.__all__) == {"plan_launch", "launch"}
    assert not hasattr(launching, "_build_native_job")
    for command, flags in {
        "policy-server": ["--source", "--benchmark", "--port", "--host"],
        "forward-server": ["--upstream", "--trace-full", "--port", "--host"],
        "export-bcp-clm": ["--jobs", "--tasks", "--output", "--limit"],
    }.items():
        result = subprocess.run(
            [sys.executable, "-m", "self_context.launch", command, "--help"],
            env=dict(os.environ, PYTHONPATH=str(site.root / "src")),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert all(flag in result.stdout for flag in flags)


def test_bundled_native_recipe_is_default_and_override_is_optional(
    site, native_resources, tmp_path, monkeypatch
):
    import yaml

    monkeypatch.delenv("NATIVE_METHOD_CONFIG", raising=False)
    bundled = site.root / "benchmarks/configs/native/mini_swe.yaml"
    assert settings.native_method_config(site) == bundled
    experiment = Experiment("qwen38", "tb21", "vanilla", 0)
    plan = launching.plan_launch(experiment, site)
    assert "NATIVE_METHOD_CONFIG" not in {
        row["name"] for row in plan["required_environment"]
    }
    assert any(
        row["path"] == str(bundled) and row["available"]
        for row in plan["resources"]
    )
    env = environment.for_run(
        experiment, site, Path(plan["output"]), plan["proxy_port"]
    )
    actual = native_jobs.build(experiment, site, plan, env)["job"]["agents"][0][
        "kwargs"
    ]["config"]
    assert actual == yaml.safe_load(bundled.read_text())
    override = tmp_path / "native-override.yaml"
    override.write_bytes(bundled.read_bytes())
    monkeypatch.setenv("NATIVE_METHOD_CONFIG", str(override))
    assert settings.native_method_config(site) == override
    plan = launching.plan_launch(experiment, site)
    assert any(row["path"] == str(override) for row in plan["resources"])
    assert (
        native_jobs.build(experiment, site, plan, env)["job"]["agents"][0][
            "kwargs"
        ]["config"]
        == actual
    )


@pytest.mark.parametrize("benchmark", ["tb21", "qwenclaw"])
@pytest.mark.parametrize(
    "method", ["vanilla", "acm", "spell", "self-compacting", "context-folding"]
)
def test_vm_client_credentials_are_ingress_only_and_plans_contain_no_keys(
    site, native_resources, monkeypatch, benchmark, method
):
    from dataclasses import replace

    site = replace(site, api_key="host-test-key")
    monkeypatch.setenv("GATEWAY_API_KEY", "sandbox-ingress-only-credential")
    experiment = Experiment("qwen38", benchmark, method, 0)
    plan = launching.plan_launch(experiment, site)
    env = environment.for_run(
        experiment, site, Path(plan["output"]), plan["proxy_port"]
    )
    assert (
        env["OPENAI_API_KEY"]
        == env["MSWEA_API_KEY"]
        == "sandbox-ingress-only-credential"
    )
    assert (
        env["MODEL_API_KEY"] == env["SELF_CONTEXT_UPSTREAM_KEY"] == site.api_key
    )
    assert site.api_key not in json.dumps(plan)
    assert "sandbox-ingress-only-credential" not in json.dumps(plan)
    if method in {"acm", "spell"}:
        built = native_jobs.build(experiment, site, plan, env)
        assert (
            built["environment"]["OPENAI_API_KEY"]
            == built["environment"]["MSWEA_API_KEY"]
            == env["OPENAI_API_KEY"]
        )
        assert site.api_key not in json.dumps(built["environment"])
        assert site.api_key not in json.dumps(built["job"])
        assert "sandbox-ingress-only-credential" not in json.dumps(built["job"])


def test_host_clients_keep_provider_key_and_local_bcp_does_not_require_ingress(
    site, native_resources, monkeypatch
):
    from dataclasses import replace

    site = replace(site, api_key="host-only-key")
    monkeypatch.setenv("GATEWAY_API_KEY", "vm-only-key")
    for benchmark, method in (
        ("bcp", "vanilla"),
        ("bcp", "clm"),
        ("tb21", "clm"),
    ):
        env = environment.for_run(
            Experiment("qwen38", benchmark, method, 0),
            site,
            site.output_dir,
            19461,
        )
        assert env["OPENAI_API_KEY"] == site.api_key
        assert env["GATEWAY_API_KEY"] == ""
    monkeypatch.delenv("GATEWAY_API_KEY")
    env = environment.for_run(
        Experiment("qwen38", "tb21", "acm", 0), site, site.output_dir, 19461
    )
    assert env["OPENAI_API_KEY"] == env["MSWEA_API_KEY"] == "EMPTY"


@pytest.mark.parametrize("host", ["0.0.0.0", "127.0.0.1"])
def test_transport_auth_separates_actual_ingress_and_upstream_headers(
    tmp_path, monkeypatch, host
):
    import httpx
    import uvicorn
    from fastapi.testclient import TestClient

    apps, calls = [], []
    monkeypatch.setenv("GATEWAY_API_KEY", "ingress-test-key")
    monkeypatch.setenv("MODEL_API_KEY", "provider-test-key")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    answer = b'{"choices": [{"message":{"role":"assistant","content":"unchanged"}}], "usage":{"prompt_tokens":7}}'

    class Reply:
        status_code = 200
        content = answer

        def json(self):
            return json.loads(self.content)

    class OfflineClient:

        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        @asynccontextmanager
        async def stream(self, method, url, **kwargs):
            reply = await self.request(method, url, **kwargs)
            reply.headers = {}

            async def chunks():
                yield reply.content

            reply.aiter_bytes = chunks
            yield reply

        async def request(self, method, url, **kwargs):
            calls.append(kwargs)
            return Reply()

    monkeypatch.setattr(httpx, "AsyncClient", OfflineClient)
    trace = tmp_path / "transport.jsonl"
    servers.forward_server(
        "http://host-model.invalid/v1", 19462, trace, host=host
    )
    raw = b'{"messages":[{"role":"user","content":"task"}], "model":"Qwen3.8-27B", "temperature":0.6,"top_p":0.95,"max_tokens":32768,"tools":[],"stream":false}'
    with TestClient(apps[0]) as client:
        assert client.get("/health").status_code == 200
        if host == "0.0.0.0":
            for headers in (
                {},
                {"Authorization": "Bearer provider-test-key"},
                {"Authorization": "Bearer wrong"},
            ):
                assert (
                    client.post(
                        "/v1/chat/completions", content=raw, headers=headers
                    ).status_code
                    == 401
                )
            assert not calls and not trace.exists()
            headers = {
                "Authorization": "Bearer ingress-test-key",
                "x-api-key": "ingress-test-key",
            }
        else:
            headers = {}  # Original host-only BCP clients need no new header.
        response = client.post(
            "/v1/chat/completions", content=raw, headers=headers
        )
        assert response.status_code == 200 and response.content == answer
    assert len(calls) == 1 and calls[0]["content"] == raw
    assert calls[0]["headers"]["Authorization"] == "Bearer provider-test-key"
    assert not any(name.lower() == "x-api-key" for name in calls[0]["headers"])
    assert "ingress-test-key" not in json.dumps(calls[0]["headers"])
    assert (
        "ingress-test-key" not in trace.read_text()
        and "provider-test-key" not in trace.read_text()
    )


@pytest.mark.parametrize("method", ["selfcompact", "folding"])
def test_public_policy_auth_precedes_session_creation_and_backend_uses_host_key(
    tmp_path, monkeypatch, method
):
    import httpx
    import uvicorn
    from fastapi.testclient import TestClient

    monkeypatch.setenv("GATEWAY_API_KEY", "ingress-only-key")
    monkeypatch.setenv("MODEL_API_KEY", "host-only-key")
    monkeypatch.setenv(
        "SELF_CONTEXT_MODEL_URL", "http://model.invalid/v1/chat/completions"
    )
    marker = tmp_path / "policy-session-created"
    source = tmp_path / "policy.py"
    source.write_text(
        """
from types import SimpleNamespace
calls = []
def get_tokenizers(model): return ("count", "native")
class NativeSession:
 def __init__(self, sid, body, bench, out, *tokens, **kwargs):
  calls.append(sid)
  self.ctx = SimpleNamespace(http=SimpleNamespace(headers={}))
  self.backend = kwargs.get("backend")
 async def handle(self, body):
  if self.backend:
   return await self.backend(body)
  assert self.ctx.http.headers["Authorization"] == "Bearer host-only-key"
  return {"ok": True}
"""
    )
    source.write_text(
        source.read_text().replace(
            "  calls.append(sid)",
            "  calls.append(sid)\n  __import__('pathlib').Path("
            + repr(str(marker))
            + ").touch()",
        )
    )
    calls = []

    class Reply:

        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True}

    class OfflineClient:

        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, **kwargs):
            calls.append(kwargs)
            return Reply()

    monkeypatch.setattr(httpx, "AsyncClient", OfflineClient)
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    servers.policy_server(source, "tb21", method, tmp_path / "policy", 19463)
    body = {
        "model": "Qwen3.8-27B",
        "messages": [],
        "temperature": 0.6,
        "max_tokens": 32768,
    }
    with TestClient(apps[0]) as client:
        assert (
            client.post(
                "/v1/chat/completions",
                json=body,
                headers={"X-Session-ID": "task"},
            ).status_code
            == 401
        )
        assert not marker.exists() and not calls
        response = client.post(
            "/v1/chat/completions",
            json=body,
            headers={
                "X-Session-ID": "task",
                "Authorization": "Bearer ingress-only-key",
            },
        )
        assert response.status_code == 200 and response.json() == {"ok": True}
        assert marker.is_file()
    if method == "folding":
        assert calls[0]["headers"]["Authorization"] == "Bearer host-only-key"
        assert calls[0]["json"] == body
        assert "ingress-only-key" not in json.dumps(calls)


def test_qc_stages_only_ingress_identity_without_modifying_private_inputs(
    site, native_resources, tmp_path, monkeypatch
):
    from dataclasses import replace

    site = replace(site, api_key="provider-test-key")
    monkeypatch.setenv("GATEWAY_API_KEY", "actual-vm-ingress-secret")
    home = tmp_path / "source-openclaw"
    home.mkdir()
    config = {
        "models": {
            "providers": {
                "selected": {
                    "apiKey": site.api_key,
                    "headers": {"Authorization": "Bearer " + site.api_key},
                    "models": [{"id": "model"}],
                },
                "unused": {"apiKey": "another-private-provider-secret"},
            }
        },
        "agents": {
            "defaults": {
                "params": {
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "maxTokens": 32768,
                }
            }
        },
    }
    (home / "openclaw.json").write_text(json.dumps(config))
    private = tmp_path / "original-private.env"
    private.write_text(
        "OPENAI_API_KEY=" + site.api_key + "\nOTHER_SECRET=never-copy\n"
    )
    private.chmod(0o600)
    original_config, original_private = (
        home / "openclaw.json"
    ).read_bytes(), private.read_bytes()
    monkeypatch.setenv("QWENCLAW_OPENCLAW_HOME", str(home))
    monkeypatch.setenv("QWENCLAW_PROVIDER", "selected")
    monkeypatch.setenv("QWENCLAW_PYTHON", __import__("sys").executable)
    monkeypatch.setenv("QWENCLAW_RUNTIME_ENV", str(private))
    experiment = Experiment("qwen38", "qwenclaw", "vanilla", 0)
    plan = launching.plan_launch(experiment, site)
    output = Path(plan["output"])
    output.mkdir(parents=True)
    env = environment.for_run(experiment, site, output, plan["proxy_port"])
    staging.prepare(experiment, site, plan, env, output, {})
    staged_home, runtime = settings.qc_actor_paths(output)
    staged = json.loads((staged_home / "openclaw.json").read_text())
    assert staged["agents"] == config["agents"]
    assert set(staged["models"]["providers"]) == {"selected"}
    assert (
        staged["models"]["providers"]["selected"]["apiKey"]
        == "${OPENAI_API_KEY}"
    )
    assert staged["models"]["providers"]["selected"]["headers"] == {}
    assert runtime.read_text() == "OPENAI_API_KEY=actual-vm-ingress-secret\n"
    assert runtime.stat().st_mode & 0o777 == 0o600
    assert (staged_home / "openclaw.json").stat().st_mode & 0o777 == 0o600
    assert (
        private.read_bytes() == original_private
        and (home / "openclaw.json").read_bytes() == original_config
    )
    assert site.api_key not in runtime.read_text() + json.dumps(staged)
    assert "never-copy" not in runtime.read_text()
    assert "actual-vm-ingress-secret" not in json.dumps(
        plan
    ) and site.api_key not in json.dumps(plan)
    actor = next(
        row["argv"] for row in plan["commands"] if row["role"] == "actor"
    )
    assert actor[actor.index("--runtime-env") + 1] == str(runtime)
    assert actor[actor.index("--openclaw-home") + 1] == str(staged_home)


def test_reusing_host_provider_key_as_ingress_is_rejected_without_echo(
    site, monkeypatch
):
    from dataclasses import replace

    site = replace(site, api_key="boundary-test-key")
    monkeypatch.setenv("GATEWAY_API_KEY", site.api_key)
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    with pytest.raises(ValueError, match="must differ") as caught:
        launching.plan_launch(Experiment("qwen38", "tb21", "acm", 0), site)
    assert site.api_key not in str(caught.value)


@pytest.mark.parametrize("inherited", [None, "0"])
@pytest.mark.parametrize("probe", ["native", "policy"])
def test_preflight_probe_disables_bytecode_without_mutating_input_env(
    site, tmp_path, monkeypatch, inherited, probe
):
    import sys
    from types import SimpleNamespace

    env = {"PYTHONPATH": str(site.root / "src")}
    if inherited is not None:
        env["PYTHONDONTWRITEBYTECODE"] = inherited
    original = dict(env)
    calls = []

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0, stdout='{"python": [3, 12]}', stderr=""
        )

    monkeypatch.setattr(subprocess, "run", capture)
    if probe == "native":
        monkeypatch.setenv("NATIVE_PYTHON", sys.executable)
        built = {
            "job": {"agents": [], "environment": {}},
            "environment": {"PYTHONDONTWRITEBYTECODE": "0"},
        }
        interfaces.check_native(
            Experiment("qwen38", "tb21", "vanilla", 0), site, env, built
        )
        assert built["environment"]["PYTHONDONTWRITEBYTECODE"] == "0"
    else:
        source = tmp_path / "policy.py"
        source.write_text("class NativeSession: pass\n")
        interfaces.check_policy(source, env)
    assert len(calls) == 1
    assert calls[0][0][1:4] == ["-m", "self_context.execution.probe", probe]
    assert calls[0][1]["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env == original


@pytest.mark.parametrize("method", ["acm", "spell", "clm"])
def test_qc_native_verifier_uses_owned_judge_and_never_host_judge_secret(
    site, native_resources, monkeypatch, method
):
    from dataclasses import replace

    site = replace(
        site, api_key="actor-secret-A", judge_base_url="http://judge.invalid/v1"
    )
    monkeypatch.setenv("JUDGE_API_KEY", "judge-secret-J")
    monkeypatch.setenv("GATEWAY_API_KEY", "ingress-secret-G")
    experiment = Experiment("qwen38", "qwenclaw", method, 0)
    plan = launching.plan_launch(experiment, site, limit=1)
    env = environment.for_run(
        experiment,
        site,
        Path(plan["output"]),
        plan["proxy_port"],
        plan["gate_port"],
        plan["judge_port"],
    )
    built = native_jobs.build(experiment, site, plan, env)
    verifier = built["job"]["verifier"]["env"]
    assert verifier["JUDGE_BASE_URL"] == env["NATIVE_JUDGE_BASE_URL"]
    assert verifier["JUDGE_BASE_URL"] != site.judge_base_url
    assert verifier["JUDGE_API_KEY"] == "${JUDGE_API_KEY}"
    assert env["JUDGE_API_KEY"] == "ingress-secret-G"
    assert "ingress-secret-G" not in json.dumps(built["job"])
    assert "judge-secret-J" not in json.dumps(built) + json.dumps(
        env
    ) + json.dumps(plan)
    assert "actor-secret-A" not in json.dumps(built["job"])
    assert "judge-secret-J" not in json.dumps(built["environment"])
    # Guest model inputs are independently restricted to the actor ingress identity.
    if method != "clm":
        assert built["environment"]["OPENAI_API_KEY"] == "ingress-secret-G"
        assert "JUDGE_API_KEY" not in built["environment"]


def test_failed_qc_launch_still_publishes_all_observed_judge_usage(
    site, native_resources, monkeypatch
):
    import asyncio

    from self_context.execution import run
    from self_context.execution.transport_trace import WireTrace

    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    monkeypatch.setenv("JUDGE_API_KEY", "host-judge-only-secret")
    monkeypatch.setattr(preflight, "check", lambda *args: None)
    monkeypatch.setattr(staging, "prepare", lambda *args: None)
    monkeypatch.setattr(runner, "unused_port", lambda: 19480)

    def fail(entries, env, output, *listeners):
        assert any(entry["role"] == "judge" for entry in entries)
        trace = WireTrace(output / "judge-wire.full.jsonl", journal=True)

        async def write():
            row = await trace.begin(
                b'{"model":"judge","messages":[]}', "chat/completions"
            )
            await trace.finish(
                row, b'{"usage":{"prompt_tokens":7,"completion_tokens":1}}', 503
            )

        asyncio.run(write())
        raise RuntimeError("offline actor failure")

    monkeypatch.setattr(processes, "execute", fail)
    experiment = Experiment("qwen38", "qwenclaw", "vanilla", 0)
    with pytest.raises(RuntimeError, match="offline actor failure"):
        run.launch(experiment, site, limit=1)
    output = site.output_dir / experiment.name
    manifest = json.loads((output / "run.json").read_text())
    usage = json.loads((output / "usage.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["judge_usage"] == usage["judge"]
    assert (
        usage["judge"]["requests"] == 1
        and usage["judge"]["http_error_responses"] == 1
    )
    assert (
        usage["judge"]["prompt_tokens"] == 7
        and usage["judge"]["completion_tokens"] == 1
    )
    assert "host-judge-only-secret" not in (output / "run.json").read_text()


def test_launch_reserves_actual_wildcard_during_preflight_and_cleans_on_failure(
    site, monkeypatch
):
    import socket

    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    monkeypatch.delenv("POLICY_PROXY_PORT", raising=False)
    ports = []

    def preflight_failure(plan, *args):
        port = plan["listener"]["port"]
        ports.append(port)
        assert plan["listener"]["bind_host"] == "0.0.0.0"
        with socket.socket() as competitor, pytest.raises(OSError):
            competitor.bind(("127.0.0.1", port))
        raise RuntimeError("fixture preflight stop: no services or actors")

    monkeypatch.setattr(preflight, "check", preflight_failure)
    with pytest.raises(RuntimeError, match="fixture preflight stop"):
        launching.launch(
            Experiment("qwen36", "tb21", "context-folding", 0), site, limit=1
        )
    assert len(ports) == 1
    with socket.socket() as after:
        after.bind(("0.0.0.0", ports[0]))
    assert not site.output_dir.exists()


def test_preflight_allows_local_source_and_config_changes_without_manifests(
    site, tmp_path, monkeypatch
):
    from dataclasses import replace

    experiment = Experiment("qwen38", "bcp", "vanilla", 0)
    local = tmp_path / "checkout"
    config = local / "benchmarks/configs/native/mini_swe.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("# local formatting change\nagent: {}\n")
    local_site = replace(site, root=local)
    plan = launching.plan_launch(experiment, local_site)
    # Resource availability is tested separately; this test isolates settings admission.
    plan["resources"] = []
    plan["required_environment"] = []
    plan["python_requirements"] = []
    monkeypatch.setattr(settings, "canonical_ids", lambda *args: ["task-1"])
    preflight.check(plan, experiment, local_site)
    assert not (local / "benchmarks/configs/provenance").exists()


@pytest.mark.parametrize("kind", ["concrete", "abstract", "not_class"])
def test_native_probe_resolves_reexports_and_checks_concrete_classes(
    site, tmp_path, monkeypatch, kind
):
    (tmp_path / "definitions.py").write_text(
        "from abc import ABC, abstractmethod\n"
        "class Actor: pass\n"
        "class AbstractActor(ABC):\n"
        "    @abstractmethod\n"
        "    def run(self): pass\n"
        "not_class = 3\n"
    )
    target = {
        "concrete": "Actor",
        "abstract": "AbstractActor",
        "not_class": "not_class",
    }[kind]
    (tmp_path / "reexports.py").write_text(
        f"from definitions import {target} as Agent\n"
    )
    monkeypatch.setenv("NATIVE_PYTHON", sys.executable)
    built = {
        "job": {
            "agents": [{"import_path": "reexports:Agent"}],
            "environment": {"import_path": "reexports:Agent"},
        },
        "environment": {},
    }
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(tmp_path), str(ROOT / "src"))),
    )
    if kind == "concrete":
        interfaces.check_native(
            Experiment("qwen38", "tb21", "vanilla", 0), site, env, built
        )
    else:
        with pytest.raises(ValueError, match="Concrete class required"):
            interfaces.check_native(
                Experiment("qwen38", "tb21", "vanilla", 0), site, env, built
            )


@pytest.mark.parametrize("async_handle", [True, False])
def test_policy_probe_supports_reexported_sessions_and_checks_handle(
    tmp_path, async_handle
):
    handle = "async def" if async_handle else "def"
    (tmp_path / "policy_impl.py").write_text(
        f"class NativeSession:\n    {handle} handle(self): pass\n"
        "def get_tokenizers(): return {}\n"
    )
    policy = tmp_path / "policy.py"
    policy.write_text("from policy_impl import NativeSession, get_tokenizers\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    if async_handle:
        interfaces.check_policy(policy, env)
    else:
        with pytest.raises(ValueError, match="async handle"):
            interfaces.check_policy(policy, env)


@pytest.mark.parametrize(
    "url",
    [
        "https://user:secret@example.test",
        "ftp://example.test",
        "https://example.test?token=secret",
        "https://example.test#fragment",
    ],
)
def test_preflight_service_url_validation_stays_in_security(url):
    from self_context.execution import security

    with pytest.raises(ValueError, match=r"HTTP\(S\) URL without credentials"):
        security.validate_url(url, "MODEL_BASE_URL")
