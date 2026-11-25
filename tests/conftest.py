"""Keep test traces local and prevent accidental tokenizer downloads."""

import pytest


@pytest.fixture(autouse=True)
def local_proxy_resources(monkeypatch, tmp_path):
    """Use per-test traces and character estimates for offline proxy tests."""
    from self_context.engine.proxy import delivery

    monkeypatch.setenv("SELF_CONTEXT_TRACE", str(tmp_path / "trace.jsonl"))
    monkeypatch.setattr(delivery, "_TOK", [None])
    monkeypatch.setattr(delivery, "_TOK_STARTED", True)
    monkeypatch.setattr(delivery, "_start_tokenizer", lambda: None)
