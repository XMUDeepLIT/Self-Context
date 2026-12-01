"""Portable graph/parser checks and offline proxy regression suites."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from self_context.engine.proxy import delivery, sla_turn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

from self_context.engine.graph import Graph
from self_context.engine.parse import parse_commit, parse_operations
from self_context.engine.serialize import serialize_graph2


def test_import_is_vendored():
    import self_context.engine.graph

    assert (
        Path(self_context.engine.graph.__file__).resolve().is_relative_to(SRC)
    )


def test_graph_operations_preserve_versions_and_shared_parents():
    graph = Graph()
    operations = parse_operations(
        '<graph><node op="add" id="g" type="goal">Solve</node>'
        '<node op="add" id="a" parents="g">A</node>'
        '<node op="add" id="b" parents="g">B</node>'
        '<node op="add" id="e" parents="a,b" type="evidence">Shared</node></graph>'
    )
    assert graph.apply(operations, 1) == []
    assert graph.nodes["e"].parents == ["a", "b"]
    assert (
        graph.apply([{"op": "edit", "id": "e", "content": "Revised"}], 2) == []
    )
    assert [version.content for version in graph.nodes["e"].versions] == [
        "Shared",
        "Revised",
    ]
    assert graph.apply([{"op": "remove", "id": "e"}], 3) == []
    assert graph.nodes["e"].removed
    assert 'id="e"' not in serialize_graph2(graph)
    graph.restore("e", 4)
    assert 'id="e"' in serialize_graph2(graph)
    assert graph.nodes["e"].content == "Revised"


def test_parser_tolerates_wrappers_and_mismatched_closers():
    ops = parse_operations(
        '<operations><add id="x" type="note">A & B</node></operations>'
    )
    assert ops == [{"op": "add", "id": "x", "type": "note", "content": "A & B"}]
    assert (
        parse_commit("<commit>```text\nsearch example\n```</commit>")
        == "search example"
    )
    assert parse_operations("plain response") == []
    assert parse_commit("plain response") is None


def test_partial_application_reports_invalid_operation():
    graph = Graph()
    errors = graph.apply(
        [
            {"op": "add", "id": "valid", "content": "keep"},
            {"op": "edit", "id": "missing", "content": "bad"},
        ],
        1,
    )
    assert graph.nodes["valid"].content == "keep"
    assert len(errors) == 1


@pytest.fixture
def bcp_environment(monkeypatch):
    """Reset lazy retrieval caches without loading benchmark assets."""
    from self_context.engine import env_bcp

    for name in ("BCP_ROOT", "BCP_SRC", "BCP_BUILD", "DENSE_SHARDS"):
        monkeypatch.setattr(env_bcp, name, "")
    for name in ("_bm25", "_store", "_tok", "_dense"):
        monkeypatch.setattr(env_bcp, name, None)
    for name in (
        "BCP_ROOT",
        "BCP_BUILD",
        "BCP_DENSE_SHARDS",
        "DENSE_INDEX_ROOT",
        "TEP_TOKENIZER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return env_bcp


def test_bcp_configuration_is_lazy_and_uses_supplied_data(
    tmp_path, monkeypatch, bcp_environment
):
    from types import SimpleNamespace

    env = bcp_environment
    assert env._bm25 is None
    assert env._tok is None
    for operation, setting in (
        (env._lazy, "BCP_ROOT"),
        (env.load_tasks, "BCP_ROOT"),
        (env._dense_index, "BCP_DENSE_SHARDS"),
    ):
        with pytest.raises(ValueError, match=setting):
            operation()
    runtime = tmp_path / "runtime"
    source = runtime / "src"
    source.mkdir(parents=True)
    build = runtime / "data" / "build"
    build.mkdir(parents=True)
    (build / "tasks.jsonl").write_text('{"question":"example"}\n')
    monkeypatch.setenv("BCP_ROOT", str(runtime))
    assert env.load_tasks() == [{"question": "example"}]
    assert env._retrieval_source() == str(source)
    with pytest.raises(ValueError, match="TEP_TOKENIZER"):
        env._lazy()
    calls = []

    class BM25:

        @staticmethod
        def load(path):
            calls.append(("index", path))
            return SimpleNamespace(search=lambda query, k: [("doc", 1.0)])

    class DocStore:

        def __init__(self, *, build):
            calls.append(("store", build))

    monkeypatch.setitem(
        sys.modules, "bm25", SimpleNamespace(BM25=BM25, DocStore=DocStore)
    )
    encode = list
    decode = "".join
    monkeypatch.setitem(
        sys.modules, "common", SimpleNamespace(encode=encode, decode=decode)
    )
    monkeypatch.setenv("TEP_TOKENIZER", str(tmp_path / "retrieval-tokenizer"))
    index, _, tokenizer = env._lazy()
    assert index.search("example", 10) == [("doc", 1.0)]
    assert tokenizer == (encode, decode)
    assert calls == [("index", str(build / "bm25.pkl")), ("store", str(build))]
    assert sys.path[0] == str(source)
    override = tmp_path / "external-build"
    override.mkdir()
    (override / "tasks.jsonl").write_text('{"question":"override"}\n')
    monkeypatch.setenv("BCP_BUILD", str(override))
    assert env.load_tasks() == [{"question": "override"}]


def test_bcp_bundled_source_and_dense_configuration(
    tmp_path, monkeypatch, bcp_environment
):
    from self_context.resources import resource_root

    env = bcp_environment
    monkeypatch.setenv("BCP_ROOT", str(tmp_path / "data-only-runtime"))
    assert (
        Path(env._retrieval_source())
        == resource_root() / "benchmarks/vendor/bcp/src"
    )
    shards = tmp_path / "dense"
    shards.mkdir()
    monkeypatch.setenv("DENSE_INDEX_ROOT", str(shards))
    with pytest.raises(
        FileNotFoundError, match=__import__("re").escape(str(shards))
    ):
        env._dense_index()


def test_proxy_tokenizer_and_sla_resources_are_portable(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from self_context.engine.proxy.settings import (
        ContextSettings,
        DeliverySettings,
        RuntimeSettings,
        use_settings,
    )
    from self_context.resources import resource_root

    monkeypatch.setattr(delivery, "_TOKENIZERS", {})
    assert delivery._TOK[0] is None
    with (
        use_settings(ContextSettings()),
        pytest.raises(ValueError, match="SELF_CONTEXT_TOKENIZER"),
    ):
        delivery._tokenizer_path()
    tokenizer_path = str(tmp_path / "actor-tokenizer")

    class Tokenizer:

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return list(text)

    class AutoTokenizer:

        @staticmethod
        def from_pretrained(path):
            assert path == tokenizer_path
            return Tokenizer()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=AutoTokenizer),
    )
    with use_settings(
        ContextSettings(
            delivery=DeliverySettings(tokenizer_path=tokenizer_path)
        )
    ):
        delivery._load_tokenizer()
        assert delivery._deliverable_tokens("abc", []) == 3
        assert (
            delivery._deliverable_tokens(
                "a", [{"function": {"name": "tool", "arguments": "{}"}}]
            )
            == 7
        )
    with use_settings(ContextSettings()):
        adapter = sla_turn._load_sla()
        assert Path(adapter.__file__) == (
            resource_root() / "benchmarks/baselines/sla/sla_adapter.py"
        )
    custom = tmp_path / "custom-sla"
    custom.mkdir()
    (custom / "sla_adapter.py").write_text("VALUE = 17\n")
    with use_settings(
        ContextSettings(runtime=RuntimeSettings(baseline_directory=str(custom)))
    ):
        assert sla_turn._load_sla().VALUE == 17
    with (
        use_settings(
            ContextSettings(
                runtime=RuntimeSettings(
                    baseline_directory=str(tmp_path / "missing-sla")
                )
            )
        ),
        pytest.raises(FileNotFoundError, match="SLA_BASELINE_DIR"),
    ):
        sla_turn._load_sla()


def test_react_help_without_runtime_assets(tmp_path):
    paths = [SRC]
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONUTF8": "1",
        "HOME": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(map(str, paths)),
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "self_context.engine.proxy.react_client",
            "--help",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout


def test_proxy_import_paths_and_lazy_optional_dependencies(tmp_path):
    """All engine and gateway modules use the installed source namespace."""
    import json

    paths = [SRC]
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONUTF8": "1",
        "HOME": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(map(str, paths)),
        "SELF_CONTEXT_UPSTREAM": "mock",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    script = ROOT / "tests/fixtures/processes/import_locations.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=40,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    for name, location in report["locations"].items():
        expected_root = SRC
        assert Path(location).is_relative_to(expected_root), (name, location)
    assert report["heavy_imports"] == []
    assert not report["tokenizer_started"]
    assert not report["tokenizer_loaded"]
