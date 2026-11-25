"""Paper experiment providers are independent of standalone gateway shell settings."""

import os

import pytest

from self_context.config import Site
from self_context.experiments import Experiment
from self_context.runner import proxy_environment


@pytest.mark.parametrize("method", ["self-context", "vanilla", "sla"])
def test_experiments_clear_inherited_anthropic_selection(
    tmp_path, monkeypatch, method
):
    monkeypatch.setenv("SELF_CONTEXT_PROVIDER", "anthropic")
    monkeypatch.setenv("SELF_CONTEXT_ANTHROPIC_MAX_TOKENS", "8192")
    monkeypatch.setenv("SELF_CONTEXT_ANTHROPIC_VERSION", "2023-06-01")
    monkeypatch.setenv("SELF_CONTEXT_FOLDAGENT_PATH", "/operator/foldagent")
    site = Site(
        tmp_path,
        "http://localhost:8000/v1",
        tmp_path / "models",
        tmp_path / "data",
        tmp_path / "runs",
    )
    env = proxy_environment(
        Experiment("qwen38", "bcp", method, 0), site, tmp_path / "run", 8420
    )
    assert env["SELF_CONTEXT_PROVIDER"] == "openai"
    assert "SELF_CONTEXT_ANTHROPIC_MAX_TOKENS" not in env
    assert "SELF_CONTEXT_ANTHROPIC_VERSION" not in env
    assert env["SELF_CONTEXT_UPSTREAM_URL"] == site.model_base_url
    assert env["SELF_CONTEXT_FOLDAGENT_PATH"] == "/operator/foldagent"
    assert env["SELF_CONTEXT_TRACE_FULL"] == str(
        tmp_path / "run/trace.full.jsonl.gz"
    )
    assert os.environ["SELF_CONTEXT_PROVIDER"] == "anthropic"
