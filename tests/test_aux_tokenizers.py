"""Offline auxiliary download-tool tests; fixtures contain no model or benchmark data."""

import hashlib
import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


class TestAuxiliaryTokenizer:

    @pytest.fixture(autouse=True)
    def setup_fixtures(self, tmp_path, monkeypatch):
        """Create tiny metadata files and a local auxiliary-tokenizer client."""
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        for name in ("download_tokenizers", "validate_model"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        self.aux = importlib.import_module("download_tokenizers")
        self.root = tmp_path
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.upstream = {}
        for name in self.aux.FILES:
            data = b"fixture: " + name.encode()
            if name == "tokenizer_config.json":
                data = b'{"chat_template": "{{ messages }}"}'
            (self.cache / name).write_bytes(data)
            self.upstream[name] = {
                "size": len(data),
                "blob_id": hashlib.sha1(
                    f"blob {len(data)}\x00".encode() + data
                ).hexdigest(),
                "lfs": {
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                if name == "tokenizer.json"
                else None,
            }

    def test_public_pins_and_allowlist(self):
        entries = self.aux.tokenizers()
        assert set(entries) == {"retrieval", "folding_bookkeeping"}
        assert (
            entries["folding_bookkeeping"]["repo_id"]
            == "Qwen/Qwen2.5-7B-Instruct"
        )
        assert (
            entries["folding_bookkeeping"]["revision"]
            == "a09a35458c702b33eeacc393d103063234e8bc28"
        )
        for key, entry in entries.items():
            assert set(entry["files"]) == self.aux.FILES
            assert set(self.aux.recorded_upstream(key)) == self.aux.FILES
            assert not any(
                name.endswith((".bin", ".safetensors", ".pt"))
                for name in entry["files"]
            )
            for record in self.aux.recorded_upstream(key).values():
                assert record["size"] > 0
                assert record["blob_id"] or (record["lfs"] or {}).get("sha256")

    def test_stdlib_help_and_dry_run(self):
        for args in (
            ["--help"],
            [
                "--tokenizer",
                "all",
                "--dry-run",
                "--output-dir",
                str(self.root / "unused"),
            ],
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    str(ROOT / "scripts/download_tokenizers.py"),
                    *args,
                ],
                text=True,
                capture_output=True,
                cwd=self.root,
                check=False,
            )
            assert result.returncode == 0, result.stderr
        assert not (self.root / "unused").exists()

    def test_argument_validation(self):
        for args in (
            ["--tokenizer", "actor"],
            ["--tokenizer", "all", "--verify-dir", str(self.cache)],
            [
                "--tokenizer",
                "retrieval",
                "--verify-dir",
                str(self.cache),
                "--dry-run",
            ],
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    str(ROOT / "scripts/download_tokenizers.py"),
                    *args,
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            assert result.returncode == 2

    def test_offline_content_verification_and_no_writes(self):
        before = {p.name: p.read_bytes() for p in self.cache.iterdir()}
        with patch.object(
            self.aux, "recorded_upstream", return_value=self.upstream
        ):
            report = self.aux.verify_directory("retrieval", self.cache)
            assert report["files_checked"] == 7
            assert (
                "lfs-sha256"
                in report["files"]["tokenizer.json"]["upstream_checks"]
            )
            assert (
                "git-blob-sha1"
                in report["files"]["config.json"]["upstream_checks"]
            )
            assert before == {
                p.name: p.read_bytes() for p in self.cache.iterdir()
            }
            (self.cache / "config.json").write_bytes(
                b"x" * self.upstream["config.json"]["size"]
            )
            with pytest.raises(ValueError, match="Git blob mismatch"):
                self.aux.verify_directory("retrieval", self.cache)

    def test_download_only_allowlisted_files(self):
        requested = []

        def download(**kwargs):
            requested.append(kwargs)
            return self.cache / kwargs["filename"]

        hub = SimpleNamespace(hf_hub_download=download)
        with (
            patch.object(
                self.aux, "fetch_upstream", return_value=self.upstream
            ),
            patch.object(
                self.aux, "recorded_upstream", return_value=self.upstream
            ),
            patch.dict(sys.modules, {"huggingface_hub": hub}),
        ):
            manifest = self.aux.download_one(
                "folding_bookkeeping", self.root / "out"
            )
        target = (
            self.root
            / "out"
            / self.aux.tokenizers()["folding_bookkeeping"]["directory"]
        )
        assert {p.name for p in target.iterdir()} == self.aux.FILES | {
            "tokenizer_manifest.json"
        }
        assert {x["filename"] for x in requested} == self.aux.FILES
        assert len(requested) == 7
        assert manifest["files_checked"] == 7
        for request in requested:
            assert (
                request["revision"]
                == self.aux.tokenizers()["folding_bookkeeping"]["revision"]
            )
        with pytest.raises(FileExistsError):
            self.aux.download_one(
                "folding_bookkeeping", self.root / "out", dry_run=True
            )

    def test_failed_download_has_no_completion_manifest(self):
        hub = SimpleNamespace(
            hf_hub_download=lambda **kwargs: (_ for _ in ()).throw(
                OSError("test failure")
            )
        )
        with (
            patch.object(
                self.aux, "fetch_upstream", return_value=self.upstream
            ),
            patch.object(
                self.aux, "recorded_upstream", return_value=self.upstream
            ),
            patch.dict(sys.modules, {"huggingface_hub": hub}),
            pytest.raises(OSError),
        ):
            self.aux.download_one("retrieval", self.root / "failed")
        target = (
            self.root
            / "failed"
            / self.aux.tokenizers()["retrieval"]["directory"]
        )
        assert not (target / "tokenizer_manifest.json").exists()

    def test_existing_and_dangling_symlink_destinations_refused(self):
        entry = self.aux.tokenizers()["retrieval"]
        target = self.root / entry["directory"]
        target.parent.mkdir(parents=True)
        target.symlink_to(self.root / "missing", target_is_directory=True)
        with pytest.raises(FileExistsError):
            self.aux.download_one("retrieval", self.root, dry_run=True)

    def test_official_metadata_excludes_weight_siblings(self):
        entry = self.aux.tokenizers()["retrieval"]
        siblings = [
            SimpleNamespace(
                rfilename=n,
                size=r["size"],
                blob_id=r["blob_id"],
                lfs=SimpleNamespace(**r["lfs"]) if r["lfs"] else None,
            )
            for n, r in self.upstream.items()
        ]
        siblings.append(SimpleNamespace(rfilename="model.safetensors"))
        info = SimpleNamespace(
            id=entry["repo_id"], sha=entry["revision"], siblings=siblings
        )
        hub = SimpleNamespace(
            HfApi=lambda: SimpleNamespace(model_info=lambda *a, **k: info)
        )
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            assert self.aux.fetch_upstream(entry) == self.upstream
            info.sha = "untrusted-head"
            with pytest.raises(ValueError):
                self.aux.fetch_upstream(entry)
