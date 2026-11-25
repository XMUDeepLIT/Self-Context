"""Read-only readiness reporting and live connection opt-in."""

import builtins
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from self_context import doctor
from self_context.cli import main


@pytest.fixture(autouse=True)
def local_proxy_resources():
    """These direct-API checks intentionally never import the gateway."""


@pytest.fixture(autouse=True)
def clean_site(monkeypatch):
    # Machine uv installations must not determine readiness test outcomes.
    monkeypatch.setattr(doctor.shutil, "which", lambda _: None)
    for key in list(os.environ):
        if key.startswith(
            (
                "MODEL_",
                "JUDGE_",
                "SELF_CONTEXT_",
                "POLICY_PROXY_",
                "DATA_DIR",
                "OUTPUT_DIR",
            )
        ):
            monkeypatch.delenv(key)


def test_default_no_network_no_writes(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("Default doctor attempted connection or write")

    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr(doctor.shutil, "which", lambda _: "/local/uv")
    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 0, "uv 0.13.9\n", ""
        ),
    )
    original_open, original_io_open = builtins.open, io.open

    def read_only(original):
        def wrapped(file, mode="r", *args, **kwargs):
            assert not any(flag in mode for flag in "wax+")
            return original(file, mode, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(builtins, "open", read_only(original_open))
    monkeypatch.setattr(io, "open", read_only(original_io_open))
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.chdir(tmp_path)
    previous = sys.dont_write_bytecode
    report = doctor.diagnose()
    assert sys.dont_write_bytecode == previous
    assert report["status"] == "OK", report
    assert any(
        row["status"] == "optional-unconfigured" for row in report["checks"]
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "version,status",
    [
        ("uv 0.13.8", "blocker"),
        ("uv 0.13.9", "ready"),
        ("uv 0.14.0 (release build)", "ready"),
        ("uv 1.0.0", "ready"),
        ("unrecognized version", "blocker"),
        ("uv 0.13.9rc1", "blocker"),
    ],
)
def test_uv_version_requirement(monkeypatch, version, status):
    calls = []
    monkeypatch.setattr(doctor.shutil, "which", lambda _: "/local/uv")

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, version + "\n", "")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    report = doctor.diagnose()
    row = next(row for row in report["checks"] if row["name"] == "uv")
    assert row["status"] == status
    assert report["status"] == ("FAIL" if status == "blocker" else "OK")
    assert calls == [
        (
            ["/local/uv", "--version"],
            {
                "capture_output": True,
                "text": True,
                "check": False,
                "timeout": 5,
            },
        )
    ]
    if status == "blocker":
        assert "uv self update" in row["detail"]
    else:
        assert "requires >=0.13.9" in row["detail"]


@pytest.mark.parametrize("failure", ["exit", "oserror", "timeout"])
def test_uv_version_check_failure_is_blocker(monkeypatch, failure):
    monkeypatch.setattr(doctor.shutil, "which", lambda _: "/local/uv")

    def run(argv, **kwargs):
        if failure == "oserror":
            raise OSError("not executable")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 5)
        return subprocess.CompletedProcess(argv, 2, "", "failure")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    report = doctor.diagnose()
    row = next(row for row in report["checks"] if row["name"] == "uv")
    assert row["status"] == "blocker"
    assert report["status"] == "FAIL"
    assert "uv self update" in row["detail"]


def test_uv_missing_remains_optional():
    report = doctor.diagnose()
    assert (
        next(row for row in report["checks"] if row["name"] == "uv")["status"]
        == "optional-unconfigured"
    )
    assert report["status"] == "OK"


def test_live_is_only_gateway_tcp_opt_in(monkeypatch):
    connections = []

    class Connection:

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def connect(address, **kwargs):
        connections.append(address)
        return Connection()

    monkeypatch.setattr("socket.create_connection", connect)
    doctor.diagnose()
    assert connections == []
    report = doctor.diagnose(live=True)
    assert connections == [("127.0.0.1", 8420)]
    assert (
        next(
            row for row in report["checks"] if row["name"] == "gateway socket"
        )["status"]
        == "ready"
    )


def test_explicit_benchmark_incomplete_fails_with_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    report = doctor.diagnose(benchmark="bcp")
    assert report["status"] == "FAIL"
    text = doctor.format_checklist(report)
    assert "prepare_bcp.py" in text
    assert "Prepare" in text
    assert "blocker" in text
    assert not list(tmp_path.iterdir())


def test_model_uses_existing_validator(tmp_path, monkeypatch):
    seen = []

    def validate(directory, model):
        seen.append((directory, model))
        raise ValueError("Metadata-only download cannot be served")

    fake = {
        "models": lambda: {"qwen36": {"directory": "Qwen/local"}},
        "validate": validate,
    }
    monkeypatch.setattr(doctor.runpy, "run_path", lambda _: fake)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    report = doctor.diagnose()
    assert len(seen) == 1
    assert seen[0][0] == tmp_path / "local"
    assert report["status"] == "FAIL"
    assert "Metadata-only" in doctor.format_checklist(report)


def test_existing_execution_preflight_used(monkeypatch):
    from self_context.execution import planning, preflight

    calls = []
    monkeypatch.setattr(doctor, "_model_checks", lambda *args: [])
    monkeypatch.setattr(
        planning, "plan_launch", lambda experiment, site: {"marker": True}
    )

    def check(plan, experiment, site):
        calls.append((plan, experiment.benchmark))
        raise ValueError("missing native profile")

    monkeypatch.setattr(preflight, "check", check)
    report = doctor.diagnose(benchmark="tb21")
    assert calls == [({"marker": True}, "tb21")]
    assert report["status"] == "FAIL"
    assert "missing native profile" in doctor.format_checklist(report)


@pytest.mark.parametrize(
    "key,value",
    [
        ("MODEL_BASE_URL", "not-a-url"),
        ("MODEL_BASE_URL", "https://user:secret@example.org/v1"),
        ("POLICY_PROXY_PORT", "bad"),
        ("POLICY_PROXY_PORT", "0"),
    ],
)
def test_config_errors_reported_without_credentials(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    report = doctor.diagnose()
    assert report["status"] == "FAIL"
    assert "secret" not in doctor.format_checklist(report)


def test_cli_checklist_json_and_other_json_unchanged(capsys):
    assert main(["doctor"]) == 0
    assert "Runtime\n" in capsys.readouterr().out
    assert main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "OK"
    assert main(["matrix", "--seeds", "0"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), list)


def test_cli_bad_benchmark_rejected():
    with pytest.raises(SystemExit) as error:
        main(["doctor", "--benchmark", "missing"])
    assert error.value.code == 2
