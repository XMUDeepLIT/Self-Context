"""Check actor child environments and launch-option isolation."""

from self_context.config import Site
from self_context.experiments import Experiment
from self_context.runner import (
    proxy_environment,
    reserve_output,
    stage_bcp_layout,
)


def make_site(tmp_path):
    return Site(
        tmp_path,
        "http://127.0.0.1:8000/v1",
        tmp_path / "models",
        tmp_path / "data",
        tmp_path / "outputs",
    )


def test_semantic_flags_and_complete_records(tmp_path, monkeypatch):
    monkeypatch.setenv("SELF_CONTEXT_REDIRECT_STALLED", "1")
    monkeypatch.setenv("SELF_CONTEXT_TRACE_FULL", "stale.gz")
    exp = Experiment("qwen38", "bcp", "self-context", 0)
    site = make_site(tmp_path)
    output = reserve_output(exp, site)
    env = proxy_environment(exp, site, output, 8001)
    assert "SELF_CONTEXT_REDIRECT_STALLED" not in env
    assert (
        env["SELF_CONTEXT_SELF"]
        == env["SELF_CONTEXT_CHECKPOINTS"]
        == env["SELF_CONTEXT_EVENT_CKPT"]
        == "1"
    )
    assert env["SELF_CONTEXT_TRACE_FULL"] == str(output / "trace.full.jsonl.gz")
    assert env["SELF_CONTEXT_AUDIT_DIR"] == str(output / "wire")
    assert env["SELF_CONTEXT_WINDOW"] == "131072"
    assert env["SELF_CONTEXT_BUDGET"] == "0"


def test_native_context_window_and_no_method_flags_for_vanilla(tmp_path):
    exp = Experiment("qwen36", "tb21", "vanilla", 0)
    site = make_site(tmp_path)
    env = proxy_environment(exp, site, tmp_path / "out", 8001)
    assert env["SELF_CONTEXT_WINDOW"] == "262144"
    assert "SELF_CONTEXT_CHECKPOINTS" not in env


def test_ablation_uses_shared_engine(tmp_path):
    exp = Experiment("qwen38", "bcp", "graph-only", 0)
    env = proxy_environment(exp, make_site(tmp_path), tmp_path / "out", 8001)
    assert env["SELF_CONTEXT_PROFILE"] == "graph_only"
    import os

    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "src")
    assert "ablations" not in env["PYTHONPATH"]


def test_no_overwrite(tmp_path):
    import pytest

    site = make_site(tmp_path)
    exp = Experiment("qwen38", "bcp", "vanilla", 0)
    reserve_output(exp, site)
    with pytest.raises(FileExistsError):
        reserve_output(exp, site)


def test_bcp_resource_links(tmp_path):
    site = make_site(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    stage_bcp_layout(site, out)
    assert (
        out / "bcp/src"
    ).readlink() == tmp_path / "benchmarks/vendor/bcp/src"
    assert (out / "bcp/data").readlink() == tmp_path / "data/bcp"
