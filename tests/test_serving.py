"""Check inference command generation without starting model servers."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from self_context import serving


def argv(tmp_path, *extra):
    return [
        "--upstream",
        "http://localhost:8000/v1",
        "--model",
        "Qwen3.8-27B",
        "--tokenizer",
        str(tmp_path / "tokenizer"),
        "--log-dir",
        str(tmp_path / "logs"),
        *extra,
    ]


def test_dry_run_is_dependency_free_and_does_not_create_logs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(root / "scripts/serve_gateway.py"),
            *argv(tmp_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads(result.stdout)
    assert manifest["method"] == "self-context"
    assert manifest["model"] == "Qwen3.8-27B"
    assert "core_version" not in manifest
    assert not (tmp_path / "logs").exists()


def test_method_flags_do_not_leak_from_an_old_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("SELF_CONTEXT_REDIRECT_STALLED", "1")
    monkeypatch.setenv("SELF_CONTEXT_PROFILE", "old")
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_KEY", "private-value")
    args = serving.arguments(argv(tmp_path))
    env = serving.environment(args, tmp_path)
    assert "SELF_CONTEXT_REDIRECT_STALLED" not in env
    assert env["SELF_CONTEXT_PROFILE"] == "self_context"
    assert (
        env["SELF_CONTEXT_SELF"]
        == env["SELF_CONTEXT_CHECKPOINTS"]
        == env["SELF_CONTEXT_EVENT_CKPT"]
        == "1"
    )
    assert env["SELF_CONTEXT_UPSTREAM_KEY"] == "private-value"
    assert env["SELF_CONTEXT_TRACE_FULL"].endswith("trace.full.jsonl.gz")
    assert env["SELF_CONTEXT_MODE"] == "self_context"


def test_no_secret_in_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SELF_CONTEXT_UPSTREAM_KEY", "private-value")
    serving.main(argv(tmp_path, "--dry-run"))
    assert "private-value" not in capsys.readouterr().out


def test_anthropic_provider_requires_an_explicit_output_limit(tmp_path):
    with pytest.raises(SystemExit):
        serving.arguments(argv(tmp_path, "--provider", "anthropic"))


def test_non_loopback_listener_requires_client_auth(tmp_path, monkeypatch):
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        serving.arguments(argv(tmp_path, "--host", "0.0.0.0"))


def test_no_overwrite_and_resume_settings_are_checked(tmp_path):
    args = serving.arguments(argv(tmp_path))
    serving.prepare_logs(args, {"model": "first"})
    with pytest.raises(ValueError, match="already exists"):
        serving.prepare_logs(args, {"model": "first"})
    args.resume = True
    with pytest.raises(ValueError, match="differ"):
        serving.prepare_logs(args, {"model": "different"})
    serving.prepare_logs(args, {"model": "first"})
    assert args.log_dir.stat().st_mode & 0o077 == 0


def test_native_api_base_not_full_completion_url(tmp_path):
    values = argv(tmp_path)
    values[1] += "/messages"
    with pytest.raises(SystemExit):
        serving.arguments(values)


def test_resume_accepts_only_removed_legacy_metadata(tmp_path):
    args = serving.arguments(argv(tmp_path))
    manifest = {
        "model": "first",
        "provider": "openai",
        "context_window": 262144,
    }
    serving.prepare_logs(args, dict(manifest, core_version="v1.0.5"))
    args.resume = True
    serving.prepare_logs(args, manifest)
    for key, value in (
        ("model", "other"),
        ("provider", "anthropic"),
        ("context_window", 131072),
    ):
        with pytest.raises(ValueError, match="differ"):
            serving.prepare_logs(args, {**manifest, key: value})
    with pytest.raises(ValueError, match="differ"):
        serving.prepare_logs(args, {**manifest, "unrecognized_setting": True})
