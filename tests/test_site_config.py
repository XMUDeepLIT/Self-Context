"""Check site paths and explicit runtime directory overrides."""

import pytest

from self_context.config import Site


def test_base_url_and_endpoint_are_distinct(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.setenv(
        "MODEL_BASE_URL", "https://example.org/v1/chat/completions"
    )
    with pytest.raises(ValueError, match="API base"):
        Site.from_environment(tmp_path)


@pytest.mark.parametrize("name", ["MODEL_BASE_URL", "JUDGE_BASE_URL"])
def test_urls_do_not_contain_credentials(tmp_path, monkeypatch, name):
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.setenv(name, "https://user:private@example.org/v1")
    with pytest.raises(ValueError, match="credentials") as error:
        Site.from_environment(tmp_path)
    assert "private" not in str(error.value)


def test_model_and_judge_have_separate_bases(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.setenv("MODEL_BASE_URL", "http://localhost:8000/v1/")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://localhost:8001/v1/")
    site = Site.from_environment(tmp_path)
    assert site.model_base_url == "http://localhost:8000/v1"
    assert site.judge_base_url == "http://localhost:8001/v1"
