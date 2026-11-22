"""Check the matrix CLI plans every requested benchmark and method."""

import importlib.util
from pathlib import Path

import pytest


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts/run_matrix.py"
    spec = importlib.util.spec_from_file_location("run_matrix", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matrix_default_only_prints(capsys, monkeypatch):
    script = load_script()
    monkeypatch.setattr(
        script.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("Must not execute"),
    )
    assert (
        script.main(
            [
                "--models",
                "qwen38",
                "--benchmarks",
                "bcp",
                "--methods",
                "vanilla",
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert all("--dry-run" in line for line in lines)


def test_execute_has_exact_run_arguments(monkeypatch):
    script = load_script()
    calls = []
    monkeypatch.setattr(
        script.subprocess, "run", lambda *a, **kw: calls.append((a, kw))
    )
    script.main(
        [
            "--models",
            "qwen36",
            "--benchmarks",
            "bcp",
            "--methods",
            "mem1",
            "--seeds",
            "3",
            "--limit",
            "1",
            "--execute",
        ]
    )
    assert len(calls) == 1
    command = calls[0][0][0]
    assert command[-4:] == ["--seed", "3", "--limit", "1"]
    assert "--dry-run" not in command
    assert calls[0][1]["check"] is True
