"""BCP task projection, shard validation, and retrieval fixtures."""

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from self_context.data.bcp import (
    check_offsets,
    check_tasks,
    load_vendor,
    make_tasks,
    task_core_digest,
    validate_shards,
)


class TestData:

    def test_help_without_site_packages(self):
        for name in ("prepare_bcp.py", "check_bcp.py"):
            result = subprocess.run(
                [sys.executable, "-S", str(ROOT / "scripts" / name), "--help"],
                text=True,
                capture_output=True,
                cwd=tempfile.gettempdir(),
                check=False,
            )
            assert result.returncode == 0, result.stderr
            assert "usage:" in result.stdout

    def test_invalid_arguments(self):
        for script, args in (
            ("prepare_bcp.py", ["--stage", "not-a-stage"]),
            ("check_bcp.py", []),
        ):
            result = subprocess.run(
                [sys.executable, "-S", str(ROOT / "scripts" / script), *args],
                text=True,
                capture_output=True,
                check=False,
            )
            assert result.returncode == 2

    def test_no_author_paths_in_vendor(self):
        for path in (ROOT / "benchmarks/vendor/bcp/src").glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(
                    node.value, str
                ):
                    assert not node.value.startswith(
                        ("/fs/", "/home/", "/nvme/")
                    ), path

    def test_full_task_projection(self):
        queries = [
            {"query_id": "9", "question": "fixture nine", "answer": "nine"},
            {"query_id": "2", "question": "fixture two", "answer": "two"},
        ]
        tasks = make_tasks(queries)
        assert [t["task_id"] for t in tasks] == ["2", "9"]
        assert set(tasks[0]) == {"task_id", "question", "answer", "domain"}
        expected = {"tasks": 2, "tasks_core_sha256": task_core_digest(tasks)}
        check_tasks(tasks, expected)
        with pytest.raises(ValueError):
            check_tasks(tasks + tasks[:1], expected)
        with pytest.raises(ValueError):
            make_tasks(queries + queries[:1])
        with pytest.raises(ValueError):
            make_tasks([{"query_id": "bad", "question": "x", "answer": "y"}])
        tasks[0]["question"] = "changed"
        with pytest.raises(ValueError):
            check_tasks(tasks, expected)

    def test_missing_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp, pytest.raises(ValueError):
            validate_shards(Path(temp), "bcp_queries")

    def test_bm25_and_docstore(self):
        module = load_vendor("bm25")
        assert module.toks("THE Apple apple-42 " + "x" * 24) == [
            "apple",
            "apple",
            "42",
        ]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            rows = [
                {
                    "docid": "first",
                    "url": "https://example.invalid/1",
                    "text": "apple apple\nfruit",
                },
                {
                    "docid": "second",
                    "url": "https://example.invalid/2",
                    "text": "pear café 果实",
                },
            ]
            offsets, position = ({}, 0)
            with (directory / "corpus.jsonl").open("wb") as stream:
                for row in rows:
                    raw = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                    offsets[row["docid"]] = [position, len(raw)]
                    stream.write(raw)
                    position += len(raw)
            (directory / "corpus_offsets.json").write_text(json.dumps(offsets))
            store = module.DocStore(str(directory))
            try:
                assert store.get("missing") is None
                assert store.get("second") == rows[1]
                assert store.get("first") == rows[0]
                index = module.BM25.build(
                    directory / "corpus.jsonl", directory / "bm25.pkl"
                )
                loaded = module.BM25.load(directory / "bm25.pkl")
                assert loaded.search("apple", k=10) == index.search(
                    "apple", k=10
                )
                assert loaded.search("apple")[0][0] == "first"
                assert loaded.search("apple apple") == loaded.search("apple")
                assert loaded.search("the and") == []
                assert loaded.search("absentword") == []
                assert loaded.k1 == 0.9
                assert loaded.b == 0.4
                expected = {"documents": 2, "corpus_bytes": position}
                assert check_offsets(directory, expected, scan=True)["scanned"]
                offsets["first"][0] = 1
                (directory / "corpus_offsets.json").write_text(
                    json.dumps(offsets)
                )
                with pytest.raises(ValueError):
                    check_offsets(directory, expected, scan=True)
            finally:
                if store._f is not None:
                    store._f.close()

    def test_default_build_tracks_bcp_root(self, monkeypatch):
        monkeypatch.setenv("BCP_ROOT", "portable-root")
        module = load_vendor("bm25")
        assert module.BUILD == os.path.join("portable-root", "data", "build")
