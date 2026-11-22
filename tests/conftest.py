"""Keep test traces local and prevent accidental tokenizer downloads."""

import pytest


@pytest.fixture(autouse=True)
def local_proxy_resources(monkeypatch, tmp_path):
    """Use per-test traces and character estimates for offline proxy tests."""
    from treeflow.proxy import pipeline

    monkeypatch.setenv("TREEFLOW_TRACE", str(tmp_path / "trace.jsonl"))
    monkeypatch.setattr(pipeline, "_TOK", [None])
    monkeypatch.setattr(pipeline, "_TOK_STARTED", True)
    monkeypatch.setattr(pipeline, "_start_tokenizer", lambda: None)
