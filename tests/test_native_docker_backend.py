"""Explicit Docker selection and opt-in CPU Harbor Trial contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from harnesses.qwenclawbench.docker_transport import validate_image
from self_context.execution import settings
from self_context.experiments import Experiment


def test_native_backend_is_explicit_and_narrow(monkeypatch):
    experiment = Experiment("qwen36", "tb21", "self-context", 0)
    monkeypatch.delenv("NATIVE_BACKEND", raising=False)
    assert settings.native_backend(experiment) == "agentenv"
    monkeypatch.setenv("NATIVE_BACKEND", "docker")
    assert settings.native_backend(experiment) == "docker"
    with pytest.raises(ValueError, match="only TB/QC Self-Context"):
        settings.native_backend(Experiment("qwen36", "tb21", "vanilla", 0))


def test_qc_image_must_be_content_addressed():
    with pytest.raises(ValueError, match="sha256"):
        validate_image("openclaw:latest")
    assert validate_image("example/openclaw@sha256:" + "a" * 64)


@pytest.mark.skipif(
    os.environ.get("SELF_CONTEXT_DOCKER_TRIAL") != "1",
    reason="opt-in real local Docker/Harbor CPU integration",
)
def test_actual_harbor_trial(tmp_path):
    pytest.importorskip("harbor")
    from harbor.models.job.config import JobConfig

    root = Path(__file__).resolve().parents[1]
    task = tmp_path / "tasks" / "synthetic"
    (task / "environment" / "workspace").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Write final to /workspace/answer.txt")
    (task / "environment" / "workspace" / "input.txt").write_text("input")
    # A small already-present image; no GPU, privileged mode or global cleanup.
    (task / "environment" / "Dockerfile").write_text(
        "FROM alpine:3.19\nRUN apk add --no-cache bash\n"
        "COPY workspace/ /workspace/\nWORKDIR /workspace\n"
    )
    (task / "task.toml").write_text(
        'version = "1.0"\n[agent]\ntimeout_sec = 60\n'
        "[verifier]\ntimeout_sec = 60\n"
        "[environment]\ncpus = 1\nmemory_mb = 128\nstorage_mb = 256\ngpus = 0\n"
    )
    (task / "tests" / "test.sh").write_text(
        "#!/bin/bash\nset -eu\n"
        'test "$(cat /workspace/answer.txt)" = final\n'
        'test "$JUDGE_API_KEY" = synthetic-private\n'
        "mkdir -p /logs/verifier\n"
        'printf \'{"judge":"synthetic","workspace_checked":true}\n\' > /logs/verifier/grading.json\n'
        'printf \'[{"role":"judge","content":"passed"}]\n\' > /logs/verifier/transcript.json\n'
        "echo 1 > /logs/verifier/reward.txt\n"
    )
    job = {
        "job_name": "cpu-contract",
        "jobs_dir": str(tmp_path / "jobs"),
        "n_attempts": 1,
        "n_concurrent_trials": 1,
        "retry": {"max_retries": 0},
        "datasets": [{"path": str(task.parent)}],
        "environment": {
            "import_path": "harnesses.native.docker:NativeDockerEnvironment",
            "delete": True,
        },
        "agents": [{"import_path": "native_docker_fixture:SyntheticActor"}],
        "verifier": {"env": {"JUDGE_API_KEY": "synthetic-private"}},
    }
    JobConfig.model_validate(job)
    config = tmp_path / "job.json"
    config.write_text(json.dumps(job))
    env = dict(
        os.environ,
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=os.pathsep.join(
            [str(root / "tests"), str(root), str(root / "src")]
        ),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "harbor.cli.main",
            "run",
            "--config",
            str(config),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    trials = list(
        (tmp_path / "jobs").glob("cpu-contract/*/verifier/reward.txt")
    )
    assert len(trials) == 1, result.stdout + result.stderr
    trial = trials[0].parents[1]
    assert trials[0].read_text().strip() == "1"
    history = json.loads((trial / "agent/trajectory.json").read_text())
    assert history[-2]["content"] == "final"
    assert json.loads((trial / "verifier/grading.json").read_text())[
        "workspace_checked"
    ]
    assert json.loads((trial / "verifier/transcript.json").read_text())
    assert (trial / "result.json").is_file()


def test_tb_generated_job_changes_only_backend(tmp_path, monkeypatch):
    from harbor.models.job.config import JobConfig

    from self_context.config import Site
    from self_context.execution import native_jobs

    experiment = Experiment("qwen36", "tb21", "self-context", 0)
    root = Path(__file__).resolve().parents[1]
    site = Site(root, "http://127.0.0.1:8000/v1", tmp_path, tmp_path, tmp_path)
    profile = {
        "tasks": "tasks",
        "template_map": "templates.json",
        "assets": {
            name: {"path": name}
            for name in ("harbor", "mini_swe", "offline_bundle")
        },
    }
    monkeypatch.setattr(
        settings, "load_profile", lambda _: (tmp_path / "profile.json", profile)
    )
    monkeypatch.setenv("NATIVE_PYTHON", sys.executable)
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "192.0.2.1")
    monkeypatch.setenv("NATIVE_BACKEND", "agentenv")
    plan = {
        "output": str(tmp_path / "out"),
        "selected_tasks": 89,
        "task_limit": 0,
        "proxy_port": 8420,
    }
    env = {"PYTHONPATH": str(root)}
    original = native_jobs.build(experiment, site, plan, env)
    monkeypatch.setenv("NATIVE_BACKEND", "docker")
    direct = native_jobs.build(experiment, site, plan, env)
    normal = JobConfig.model_validate(direct["job"])
    assert (
        normal.environment.import_path
        == "harnesses.native.docker:NativeDockerEnvironment"
    )
    assert direct["artifact_contract"] == original["artifact_contract"]
    assert {k: v for k, v in direct["job"].items() if k != "environment"} == {
        k: v for k, v in original["job"].items() if k != "environment"
    }
    assert "AGENTENV_TEMPLATE_MAP" not in direct["environment"]


@pytest.mark.skipif(
    os.environ.get("SELF_CONTEXT_DOCKER_TRIAL") != "1",
    reason="opt-in real QC Docker adapter CPU integration",
)
def test_actual_qc_workspace_transcript_and_official_automated_grader(tmp_path):
    root = Path(__file__).resolve().parents[1]
    context = tmp_path / "build"
    context.mkdir()
    (context / "Dockerfile").write_text(
        "FROM alpine:3.19\n"
        "RUN addgroup -g 1000 node && adduser -D -u 1000 -G node node\n"
        "COPY openclaw /usr/local/bin/openclaw\n"
        "RUN chmod +x /usr/local/bin/openclaw\n"
    )
    # Synthetic CLI, not an OpenClaw implementation or model-quality test.
    (context / "openclaw").write_text(
        """#!/bin/sh
set -eu
if [ "$1" = agents ]; then exit 0; fi
agent=''
session=''
while [ "$#" -gt 0 ]; do
    case "$1" in
      --agent) agent="$2"; shift ;;
      --session-id) session="$2"; shift ;;
    esac
    shift
done
test -z "${JUDGE_API_KEY:-}"
test ! -e /tests/test.sh
test "$(cat input.txt)" = input
printf final > answer.txt
agent=$(printf '%s' "$agent" | tr '[:upper:]' '[:lower:]')
p="/home/node/.openclaw/agents/$agent/sessions"
mkdir -p "$p"
printf '%s\n' '{"type":"message","message":{"role":"user","content":"synthetic"}}' '{"type":"message","message":{"role":"toolResult","content":"final"}}' '{"type":"message","message":{"role":"assistant","content":"done"}}' > "$p/$session.jsonl"
""",
        newline="\n",
    )
    built = subprocess.run(
        ["docker", "build", "-q", str(context)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    image = built.stdout.strip().splitlines()[-1]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(root), str(root / "src")]),
        PYTHONIOENCODING="utf-8",
        JUDGE_API_KEY="must-not-enter-actor",
    )
    for key in (
        "E2B_API_KEY",
        "E2B_API_URL",
        "E2B_SANDBOX_URL",
        "AGENTENV_OWNER",
    ):
        env.pop(key, None)
    result = subprocess.run(
        [
            sys.executable,
            str(root / "tests/qc_docker_fixture.py"),
            str(tmp_path),
            image,
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((tmp_path / "grading.json").read_text())["score"] == 1
    assert len(json.loads((tmp_path / "transcript.json").read_text())) == 3


def test_qc_docker_rejects_image_not_matching_task_export(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from harnesses.qwenclawbench.docker_transport import validate_profile_image

    task = tmp_path / "tasks/task/environment"
    task.mkdir(parents=True)
    (task / "Dockerfile").write_text("FROM canonical/openclaw:v1\n")
    image = "sha256:" + "a" * 64
    calls = []

    def inspect(argv, **kwargs):
        calls.append(argv)
        digest = "a" if argv[-1] == image else "b"
        return SimpleNamespace(stdout="sha256:" + digest * 64)

    monkeypatch.setattr(subprocess, "run", inspect)
    with pytest.raises(ValueError, match="differs from"):
        validate_profile_image(
            tmp_path / "profile.json", {"tasks": "tasks"}, image
        )
    assert all(argv[1:3] == ["image", "inspect"] for argv in calls)


def test_qc_docker_start_failure_removes_only_owned_id(monkeypatch):
    from types import SimpleNamespace

    from harnesses.qwenclawbench.docker_transport import DockerSandbox

    image = "sha256:" + "a" * 64
    container = "b" * 64
    calls = []

    def docker(args, **kwargs):
        calls.append(args)
        if args[0] == "start":
            raise RuntimeError("synthetic start failure")
        if args[0] == "inspect":
            return SimpleNamespace(
                stdout=json.dumps(
                    [
                        {
                            "HostConfig": {
                                "Runtime": "runc",
                                "NanoCpus": 1_000_000_000,
                            },
                            "Config": {"Env": ["NVIDIA_VISIBLE_DEVICES=void"]},
                        }
                    ]
                )
            )
        return SimpleNamespace(stdout=container)

    monkeypatch.setattr(DockerSandbox, "_call", staticmethod(docker))
    with pytest.raises(RuntimeError, match="start failure"):
        DockerSandbox(image=image, envs={}, cpu=1, memory_mb=128)
    assert calls[-1] == ["rm", "-f", container]
    assert not any("prune" in arg for call in calls for arg in call)


@pytest.mark.parametrize(
    "change",
    [
        {"Runtime": "nvidia"},
        {"DeviceRequests": [{"Driver": "nvidia"}]},
        {"Devices": [{"PathOnHost": "/dev/nvidia0"}]},
        {"Privileged": True},
        {"DeviceCgroupRules": ["c 195:* rwm"]},
        {"NanoCpus": 0},
    ],
)
def test_cpu_docker_inspection_fails_closed(change):
    from harnesses.native.docker_isolation import verify_container

    config = {
        "HostConfig": {"Runtime": "runc", "NanoCpus": 1_000_000_000} | change,
        "Config": {"Env": ["NVIDIA_VISIBLE_DEVICES=void"]},
    }
    with pytest.raises(RuntimeError):
        verify_container(config, cpu=1)


def test_qc_never_accepts_judge_environment(monkeypatch):
    from harnesses.qwenclawbench.docker_transport import DockerSandbox

    def forbidden(*args, **kwargs):
        pytest.fail("Judge configuration reached Docker")

    monkeypatch.setattr(DockerSandbox, "_call", staticmethod(forbidden))
    with pytest.raises(ValueError, match="Judge configuration"):
        DockerSandbox(
            image="sha256:" + "a" * 64,
            envs={"JUDGE_API_KEY": "synthetic-private"},
            cpu=4,
            memory_mb=8192,
        )


@pytest.mark.parametrize(
    "network",
    [
        "host",
        "container:other",
        "bridge",
        "lab-bridge",
        "",
        "None",
        "none ",
        "default:foo",
        "overlay",
        "sc-qc-",
        "sc-qc--lab",
        "sc-qc-Lab",
        "sc-qc-lab.*",
        "sc-qc-lab\n",
        "sc-qc-lab,alias=other",
        "a" * 64,
    ],
)
def test_qc_network_rejects_unsupported_values_without_docker(
    network, monkeypatch
):
    from harnesses.qwenclawbench.docker_transport import DockerSandbox

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid network reached Docker")

    monkeypatch.setattr(DockerSandbox, "_call", staticmethod(forbidden))
    with pytest.raises(ValueError, match="NETWORK must be default or none"):
        DockerSandbox(
            image="sha256:" + "a" * 64,
            envs={},
            cpu=1,
            memory_mb=128,
            network=network,
        )


@pytest.mark.parametrize(
    "network,actual,allowed",
    [
        ("none", "none", True),
        ("none", "bridge", False),
        ("none", "host", False),
        ("none", None, False),
        ("default", "default", True),
    ],
)
def test_qc_network_inspected_before_start(
    network, actual, allowed, monkeypatch
):
    from types import SimpleNamespace

    from harnesses.qwenclawbench.docker_transport import DockerSandbox

    calls = []
    container = "b" * 64

    def docker(args, **kwargs):
        calls.append(args)
        if args[0] == "inspect":
            return SimpleNamespace(
                stdout=json.dumps(
                    [
                        {
                            "HostConfig": {
                                "Runtime": "runc",
                                "NanoCpus": 1_000_000_000,
                                "NetworkMode": actual,
                            },
                            "Config": {"Env": ["NVIDIA_VISIBLE_DEVICES=void"]},
                        }
                    ]
                )
            )
        return SimpleNamespace(stdout=container)

    monkeypatch.setattr(DockerSandbox, "_call", staticmethod(docker))
    if allowed:
        sandbox = DockerSandbox(
            image="sha256:" + "a" * 64,
            envs={},
            cpu=1,
            memory_mb=128,
            network=network,
        )
        assert [call[0] for call in calls][:3] == ["create", "inspect", "start"]
        sandbox.kill()
    else:
        with pytest.raises(RuntimeError, match="network=none"):
            DockerSandbox(
                image="sha256:" + "a" * 64,
                envs={},
                cpu=1,
                memory_mb=128,
                network=network,
            )
        assert not any(call[0] == "start" for call in calls)
    if network == "none":
        assert calls[0][1:3] == ["--network", "none"]
    else:
        assert "--network" not in calls[0]
    assert calls[-1] == ["rm", "-f", container]


@pytest.fixture
def named_qc_docker(monkeypatch):
    from types import SimpleNamespace

    from harnesses.qwenclawbench.docker_transport import DockerSandbox

    name = "sc-qc-lab60_run-1"
    network_id = "a" * 64
    actor = "b" * 64
    network = {
        "Id": network_id,
        "Name": name,
        "Scope": "local",
        "Driver": "bridge",
        "Internal": True,
        "EnableIPv4": True,
        "EnableIPv6": False,
        "Labels": {"org.selfcontext.network": "qc"},
        "Containers": {},
    }
    config = {
        "Id": actor,
        "HostConfig": {
            "Runtime": "runc",
            "NanoCpus": 1_000_000_000,
            "NetworkMode": network_id,
        },
        "Config": {"Env": ["NVIDIA_VISIBLE_DEVICES=void"]},
        "NetworkSettings": {"Networks": {name: {"NetworkID": ""}}},
    }
    started_config = config | {
        "NetworkSettings": {"Networks": {name: {"NetworkID": network_id}}},
    }
    fake = SimpleNamespace(
        name=name,
        network_id=network_id,
        actor=actor,
        list_output=network_id + "\n",
        inspected=[network],
        pre_start_change={},
        network=network,
        config=config,
        started_config=started_config,
        calls=[],
        launch=lambda: DockerSandbox(
            image="sha256:" + "d" * 64,
            envs={},
            cpu=1,
            memory_mb=128,
            network=name,
        ),
    )

    def docker(args, **kwargs):
        fake.calls.append(args)
        if args[:2] == ["network", "ls"]:
            stdout = fake.list_output
        elif args[:2] == ["network", "inspect"]:
            assert args == ["network", "inspect", network_id]
            inspected = fake.inspected
            if any(call[0] == "create" for call in fake.calls):
                inspected = [network | fake.pre_start_change]
            stdout = json.dumps(inspected)
        elif args == ["inspect", actor]:
            started = ["start", actor] in fake.calls
            stdout = json.dumps([started_config if started else config])
        elif args[0] == "create":
            stdout = actor + "\n"
        elif args[0] in {"start", "exec", "rm"}:
            stdout = ""
        else:
            pytest.fail(f"Unexpected Docker call: {args}")
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(DockerSandbox, "_call", staticmethod(docker))
    return fake


@pytest.mark.parametrize("blank_before_start", [True, False])
def test_qc_named_network_verifies_attachment_before_exec(
    named_qc_docker, blank_before_start
):
    fake = named_qc_docker
    if not blank_before_start:
        fake.config["NetworkSettings"]["Networks"][fake.name][
            "NetworkID"
        ] = fake.network_id
    fake.pre_start_change["Containers"] = {fake.actor: {}}
    sandbox = fake.launch()
    assert fake.calls[0] == [
        "network",
        "ls",
        "--no-trunc",
        "--filter",
        f"name=^{fake.name}$",
        "--format",
        "{{.ID}}",
    ]
    assert fake.calls[2][:3] == ["create", "--network", fake.network_id]
    assert fake.calls[3:7] == [
        ["inspect", fake.actor],
        ["network", "inspect", fake.network_id],
        ["start", fake.actor],
        ["inspect", fake.actor],
    ]
    assert fake.calls[7][0] == "exec"
    assert "--entrypoint" in fake.calls[2]
    assert fake.calls[2][fake.calls[2].index("--entrypoint") + 1] == "sleep"
    sandbox.kill()
    assert fake.calls[-1] == ["rm", "-f", fake.actor]


@pytest.mark.parametrize("ids", [[], ["a" * 12], ["a" * 64, "c" * 64]])
def test_qc_named_network_requires_one_full_id(named_qc_docker, ids):
    fake = named_qc_docker
    fake.list_output = "\n".join(ids)
    with pytest.raises(RuntimeError, match="one full ID"):
        fake.launch()
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"Name": "bridge"},
        {"Id": "c" * 64},
        {"Internal": False},
        {"Driver": "host"},
        {"Driver": "overlay"},
        {"Scope": "swarm"},
        {"EnableIPv4": False},
        {"EnableIPv4": None},
        {"EnableIPv6": True},
        {"Ingress": True},
        {"ConfigOnly": True},
        {"Labels": None},
        {"Labels": {"org.selfcontext.network": "shared"}},
        {"Containers": None},
        {"Containers": {"c" * 64: {}}},
    ],
)
def test_qc_named_network_rejects_unverified_bridge(named_qc_docker, change):
    fake = named_qc_docker
    fake.network.update(change)
    with pytest.raises(RuntimeError, match="bridge labeled|unshared"):
        fake.launch()
    assert len(fake.calls) == 2  # Neither create nor start was reached.


def test_qc_named_network_rejects_multiple_inspect_results(named_qc_docker):
    fake = named_qc_docker
    fake.inspected.append(fake.network.copy())
    with pytest.raises(RuntimeError, match="one inspected"):
        fake.launch()
    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    "mismatch", ["swap", "extra", "missing", "host", "name", "wrong key"]
)
def test_qc_named_network_attachment_must_match_before_start(
    named_qc_docker, mismatch
):
    fake = named_qc_docker
    networks = fake.config["NetworkSettings"]["Networks"]
    if mismatch == "swap":
        networks[fake.name]["NetworkID"] = "c" * 64
    elif mismatch == "extra":
        networks["bridge"] = {"NetworkID": "c" * 64}
    elif mismatch == "missing":
        del networks[fake.name]["NetworkID"]
    elif mismatch == "wrong key":
        networks["sc-qc-other"] = networks.pop(fake.name)
    else:
        fake.config["HostConfig"]["NetworkMode"] = (
            "host" if mismatch == "host" else fake.name
        )
    with pytest.raises(RuntimeError, match="sole verified network ID"):
        fake.launch()
    assert not any(call[0] == "start" for call in fake.calls)
    assert fake.calls[-1] == ["rm", "-f", fake.actor]


@pytest.mark.parametrize("mismatch", ["blank", "swap", "extra", "wrong actor"])
def test_qc_named_network_attachment_must_match_after_start(
    named_qc_docker, mismatch
):
    fake = named_qc_docker
    config = fake.started_config
    networks = config["NetworkSettings"]["Networks"]
    message = "sole verified network ID"
    if mismatch == "blank":
        networks[fake.name]["NetworkID"] = ""
    elif mismatch == "swap":
        networks[fake.name]["NetworkID"] = "c" * 64
    elif mismatch == "extra":
        networks["bridge"] = {"NetworkID": "c" * 64}
    else:
        config["Id"] = "c" * 64
        message = "inspect the owned actor"
    with pytest.raises(RuntimeError, match=message):
        fake.launch()
    assert fake.calls[5:] == [
        ["start", fake.actor],
        ["inspect", fake.actor],
        ["rm", "-f", fake.actor],
    ]


def test_qc_named_network_rechecks_membership_before_start(named_qc_docker):
    fake = named_qc_docker
    fake.pre_start_change["Containers"] = {"c" * 64: {}}
    with pytest.raises(RuntimeError, match="unshared"):
        fake.launch()
    assert fake.calls[-2:] == [
        ["network", "inspect", fake.network_id],
        ["rm", "-f", fake.actor],
    ]
    assert not any(call[0] == "start" for call in fake.calls)


def test_qc_network_environment_boundary():
    from harnesses.qwenclawbench.settings import QwenClawSettings

    environ = {
        "NATIVE_MODEL": "Qwen3.6-27B",
        "NATIVE_PROVIDER": "test",
        "NATIVE_POLICY": "self-context",
        "NATIVE_RUN_NAME": "synthetic",
        "NATIVE_BASE_URL": "http://192.0.2.1:8420/v1",
        "NATIVE_OPENCLAW_HOME": "/tmp/synthetic-home",
        "NATIVE_OPENCLAW_ENV_FILE": "/tmp/synthetic.env",
        "NATIVE_QC_TEMPLATE": "unused",
        "NATIVE_BACKEND": "docker",
        "QWENCLAW_DOCKER_IMAGE": "sha256:" + "a" * 64,
    }
    assert (
        QwenClawSettings.from_environment(environ).docker_network == "default"
    )
    assert (
        QwenClawSettings.from_environment(
            environ | {"QWENCLAW_DOCKER_NETWORK": "none"}
        ).docker_network
        == "none"
    )
    assert (
        QwenClawSettings.from_environment(
            environ | {"QWENCLAW_DOCKER_NETWORK": "sc-qc-lab60"}
        ).docker_network
        == "sc-qc-lab60"
    )
    with pytest.raises(ValueError, match="NETWORK must be default or none"):
        QwenClawSettings.from_environment(
            environ | {"QWENCLAW_DOCKER_NETWORK": "host"}
        )
    # A Docker-only variable does not change AgentENV validation/transport.
    assert (
        QwenClawSettings.from_environment(
            environ
            | {"NATIVE_BACKEND": "agentenv", "QWENCLAW_DOCKER_NETWORK": "host"}
        ).backend
        == "agentenv"
    )
