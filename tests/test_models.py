"""Network-free model tooling tests; fake checkpoints contain no model weights."""

import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


class TestModels:

    @pytest.fixture(autouse=True)
    def setup_fixtures(self, tmp_path, monkeypatch):
        """Build a local checkpoint and a capture-only Hugging Face client."""
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        for name in ("adopt_model", "download_models", "validate_model"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        self.adopt = importlib.import_module("adopt_model")
        self.download = importlib.import_module("download_models")
        self.validator = importlib.import_module("validate_model")
        self.base = tmp_path
        self.cache = self.base / "cache"
        self.cache.mkdir()
        values = {
            "config.json": {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "quantization_config": {"quant_method": "fp8"},
            },
            "tokenizer_config.json": {
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<eos>",
                "chat_template": "{{ messages }}",
            },
            "tokenizer.json": {"model": {"vocab": {"hello": 0}}},
            "model.safetensors.index.json": {
                "weight_map": {"test.tensor": "test.safetensors"}
            },
        }
        for name, value in values.items():
            (self.cache / name).write_text(json.dumps(value))
        (self.cache / "test.safetensors").write_bytes(
            b"FAKE TEST CONTENT, NOT WEIGHTS"
        )
        self.upstream = {}
        for path in self.cache.iterdir():
            content = path.read_bytes()
            self.upstream[path.name] = {
                "size": len(content),
                "blob_id": None,
                "lfs": {
                    "size": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                },
            }
        self.calls = []
        self.hub = ModuleType("huggingface_hub")
        self.hub.hf_hub_download = self.fetch
        monkeypatch.setitem(sys.modules, "huggingface_hub", self.hub)

    def fetch(self, **kwargs):
        self.calls.append(kwargs)
        return str(self.cache / kwargs["filename"])

    def run_download(self, metadata_only=False):
        with patch.object(
            self.download, "fetch_upstream", return_value=self.upstream
        ):
            return self.download.download_one(
                "qwen36", self.base / "out", metadata_only
            )

    @property
    def target(self):
        return self.base / "out/Qwen/Qwen3.6-27B-FP8"

    def test_pins(self):
        assert set(self.validator.models()) == {"qwen36", "qwen38"}
        assert (
            self.validator.models()["qwen36"]["revision"]
            == "e89b16ebf1988b3d6befa7de50abc2d76f26eb09"
        )
        assert (
            self.validator.models()["qwen38"]["revision"]
            == "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
        )

    def test_full_mock_download_and_validation(self):
        manifest = self.run_download()
        result = self.validator.validate(
            self.target, self.validator.models()["qwen36"]
        )
        assert result["files_checked"] == 5
        assert all(
            c["revision"] == self.validator.models()["qwen36"]["revision"]
            for c in self.calls
        )
        assert (
            "lfs-sha256"
            in manifest["files"]["test.safetensors"]["upstream_checks"]
        )

    def test_metadata_only_never_fetches_shards(self):
        self.run_download(True)
        assert "test.safetensors" not in [c["filename"] for c in self.calls]
        self.validator.validate(
            self.target, self.validator.models()["qwen36"], True
        )
        with pytest.raises(ValueError):
            self.validator.validate(
                self.target, self.validator.models()["qwen36"]
            )

    def test_refuses_existing_destination_and_manifest(self):
        self.run_download()
        before = (self.target / "download_manifest.json").read_bytes()
        with pytest.raises(FileExistsError):
            self.run_download()
        assert before == (self.target / "download_manifest.json").read_bytes()

    def test_dry_run_no_network_no_writes(self):
        with patch.object(
            self.download,
            "fetch_upstream",
            side_effect=AssertionError("network"),
        ):
            self.download.download_one(
                "qwen38", self.base / "absent", dry_run=True
            )
        assert not (self.base / "absent").exists()

    def test_corrupt_download_fails_without_manifest(self):
        self.upstream["config.json"]["lfs"]["sha256"] = "0" * 64
        with pytest.raises(ValueError):
            self.run_download()
        assert not (self.target / "download_manifest.json").exists()

    def test_invalid_metadata_fails_before_weights(self):
        (self.cache / "config.json").write_text("{}")
        self.upstream["config.json"] = {}
        with pytest.raises(ValueError):
            self.run_download()
        assert "test.safetensors" not in [c["filename"] for c in self.calls]

    def test_index_unknown_shard(self):
        del self.upstream["test.safetensors"]
        with pytest.raises(ValueError):
            self.run_download(True)

    def test_missing_shard_and_tokenizer(self):
        self.run_download()
        (self.target / "test.safetensors").unlink()
        with pytest.raises(ValueError):
            self.validator.validate(
                self.target, self.validator.models()["qwen36"]
            )
        (self.target / "tokenizer.json").write_text("{}")
        with pytest.raises(ValueError):
            self.validator.inspect_metadata(self.target, metadata_only=True)

    def test_manifest_tampering_and_wrong_model(self):
        self.run_download()
        with pytest.raises(ValueError):
            self.validator.validate(
                self.target, self.validator.models()["qwen38"]
            )
        (self.target / "tokenizer_config.json").write_text(
            '{"tokenizer_class":"bad"}'
        )
        with pytest.raises(ValueError):
            self.validator.validate(
                self.target, self.validator.models()["qwen36"]
            )

    def test_content_hash_vs_local_only_and_git_blob(self):
        p = self.cache / "test.safetensors"
        local = self.validator.file_record(p, {})
        assert local["upstream_checks"] == []
        data = p.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\x00".encode() + data).hexdigest()
        assert (
            "git-blob-sha1"
            in self.validator.file_record(p, {"blob_id": blob})[
                "upstream_checks"
            ]
        )
        with pytest.raises(ValueError):
            self.validator.file_record(p, {"size": 1})
        with pytest.raises(ValueError):
            self.validator.file_record(p, {"blob_id": "0" * 40})

    def test_unsafe_names(self):
        for name in ["../x", "/x", "a/../x", ".hidden", "a\\b"]:
            with pytest.raises(ValueError):
                self.validator.safe_name(name)

    def test_fetch_metadata_pin_and_lfs(self):
        model = self.validator.models()["qwen36"]
        siblings = [
            SimpleNamespace(
                rfilename=n,
                size=v["size"],
                blob_id=None,
                lfs=SimpleNamespace(**v["lfs"]),
            )
            for n, v in self.upstream.items()
        ]
        self.hub.HfApi = lambda: SimpleNamespace(
            model_info=lambda *a, **k: SimpleNamespace(
                id=model["repo_id"], sha=model["revision"], siblings=siblings
            )
        )
        result = self.download.fetch_upstream(model)
        assert result == self.upstream
        self.hub.HfApi = lambda: SimpleNamespace(
            model_info=lambda *a, **k: SimpleNamespace(
                id=model["repo_id"], sha="main", siblings=siblings
            )
        )
        with pytest.raises(ValueError):
            self.download.fetch_upstream(model)

    def existing_checkpoint(self):
        existing = self.base / "existing"
        shutil.copytree(self.cache, existing)
        return existing

    def test_adopt_existing_checks_content_and_preserves_originals(self):
        existing = self.existing_checkpoint()
        before = {p.name: p.read_bytes() for p in existing.iterdir()}
        with patch.object(
            self.adopt, "fetch_upstream", return_value=self.upstream
        ) as fetch:
            manifest = self.adopt.adopt_existing("qwen36", existing)
        fetch.assert_called_once_with(self.validator.models()["qwen36"])
        assert manifest["origin"] == "existing-checkpoint-adoption"
        assert len(manifest["files"]) == len(before)
        for name, content in before.items():
            assert (existing / name).read_bytes() == content
        self.validator.validate(existing, self.validator.models()["qwen36"])
        with (
            patch.object(
                self.adopt,
                "fetch_upstream",
                side_effect=AssertionError("network"),
            ),
            pytest.raises(FileExistsError),
        ):
            self.adopt.adopt_existing("qwen36", existing)

    def test_external_manifest_readonly_root_and_cli_validation(self):
        existing = self.existing_checkpoint()
        external = self.base / "external manifest.json"
        before = {
            p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in existing.iterdir()
        }
        existing.chmod(365)
        try:
            with patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ):
                manifest = self.adopt.adopt_existing(
                    "qwen36", existing, manifest_output=external
                )
            assert manifest["origin"] == "existing-checkpoint-adoption"
            assert not (existing / "download_manifest.json").exists()
            assert set(before) == {p.name for p in existing.iterdir()}
            for name, value in before.items():
                assert (
                    (existing / name).read_bytes(),
                    (existing / name).stat().st_mtime_ns,
                ) == value
            self.validator.validate(
                existing, self.validator.models()["qwen36"], manifest=external
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    str(ROOT / "scripts/validate_model.py"),
                    "--model",
                    "qwen36",
                    "--model-dir",
                    str(existing),
                    "--manifest",
                    str(external),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == 0, result.stderr
            with (
                patch.object(
                    self.adopt,
                    "fetch_upstream",
                    side_effect=AssertionError("network"),
                ),
                pytest.raises(FileExistsError),
            ):
                self.adopt.adopt_existing(
                    "qwen36", existing, manifest_output=external
                )
        finally:
            existing.chmod(493)
        wrong_root = self.base / "wrong-root"
        shutil.copytree(self.cache, wrong_root)
        (wrong_root / "test.safetensors").write_bytes(
            b"X" * len((wrong_root / "test.safetensors").read_bytes())
        )
        with pytest.raises(ValueError):
            self.validator.validate(
                wrong_root, self.validator.models()["qwen36"], manifest=external
            )

    def test_external_manifest_selection_overrides_only_manifest_location(self):
        existing = self.existing_checkpoint()
        default = existing / "download_manifest.json"
        default.write_text("not the selected manifest")
        external = self.base / "chosen.json"
        with patch.object(
            self.adopt, "fetch_upstream", return_value=self.upstream
        ):
            self.adopt.adopt_existing(
                "qwen36", existing, manifest_output=external
            )
        assert default.read_text() == "not the selected manifest"
        self.validator.validate(
            existing, self.validator.models()["qwen36"], manifest=external
        )
        with pytest.raises(ValueError):
            self.validator.validate(existing, self.validator.models()["qwen36"])
        with pytest.raises(ValueError):
            self.validator.validate(
                existing, self.validator.models()["qwen38"], manifest=external
            )

    def test_external_manifest_failures_never_write_output_or_assets(self):
        existing = self.existing_checkpoint()
        external = self.base / "external.json"
        (existing / "test.safetensors").write_bytes(b"bad bytes")
        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            pytest.raises(ValueError),
        ):
            self.adopt.adopt_existing(
                "qwen36", existing, manifest_output=external
            )
        assert not external.exists()
        for output in [existing / "config.json", existing / "test.safetensors"]:
            before = output.read_bytes()
            with (
                patch.object(
                    self.adopt,
                    "fetch_upstream",
                    side_effect=AssertionError("network"),
                ),
                pytest.raises(FileExistsError),
            ):
                self.adopt.adopt_existing(
                    "qwen36", existing, manifest_output=output
                )
            assert output.read_bytes() == before
        for output in [
            existing / "generation_config.json",
            existing / "missing.safetensors",
        ]:
            with (
                patch.object(
                    self.adopt,
                    "fetch_upstream",
                    side_effect=AssertionError("network"),
                ),
                pytest.raises(ValueError),
            ):
                self.adopt.adopt_existing(
                    "qwen36", existing, manifest_output=output
                )
            assert not output.exists()
        external.symlink_to(self.base / "missing")
        with pytest.raises(FileExistsError):
            self.adopt.adopt_existing(
                "qwen36", existing, manifest_output=external
            )
        assert not (self.base / "missing").exists()

    def test_external_manifest_dry_run_and_serve_passthrough(self):
        external = self.base / "manifest with spaces.json"
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                str(ROOT / "scripts/adopt_model.py"),
                "--model",
                "qwen36",
                "--model-dir",
                str(self.base / "absent"),
                "--manifest-output",
                str(external),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["manifest_output"] == str(external)
        assert not external.exists()
        serve = ROOT / "scripts/serve_model.sh"
        result = subprocess.run(
            [
                "bash",
                str(serve),
                "--model",
                "qwen36",
                "--manifest",
                str(external),
                "--python",
                "/nonexistent/python",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "--manifest" in result.stdout
        assert "manifest\\ with\\ spaces.json" in result.stdout
        log = self.base / "argv.jsonl"
        fake_python = self.base / "fake-python"
        fake_python.write_text(
            f'#!{sys.executable}\nimport json, sys\nwith open({str(log)!r}, "a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        )
        fake_python.chmod(493)
        result = subprocess.run(
            [
                "bash",
                str(serve),
                "--model",
                "qwen36",
                "--manifest",
                str(external),
                "--python",
                str(fake_python),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        commands = [json.loads(line) for line in log.read_text().splitlines()]
        assert len(commands) == 2
        assert commands[0][-2:] == ["--manifest", str(external)]
        assert commands[1][:2] == ["-m", "sglang.launch_server"]
        assert "--manifest" not in commands[1]

    def test_external_manifest_retains_hash_requirements_and_exclusive_creation(
        self,
    ):
        existing = self.existing_checkpoint()
        external = self.base / "manifest.json"
        original = self.adopt.file_record

        def create_competing_manifest(path, expected):
            result = original(path, expected)
            external.write_text("competing manifest")
            return result

        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            patch.object(
                self.adopt, "file_record", side_effect=create_competing_manifest
            ),
            pytest.raises(FileExistsError),
        ):
            self.adopt.adopt_existing(
                "qwen36", existing, manifest_output=external
            )
        assert external.read_text() == "competing manifest"
        assert not (existing / "download_manifest.json").exists()
        external.unlink()
        self.upstream["test.safetensors"] = {
            "size": (existing / "test.safetensors").stat().st_size
        }
        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            pytest.raises(ValueError, match="verification unavailable"),
        ):
            self.adopt.adopt_existing(
                "qwen36", existing, manifest_output=external
            )
        assert not external.exists()

    def test_adoption_dry_run_no_network_hashing_or_writes(self):
        existing = self.base / "absent"
        with (
            patch.object(
                self.adopt,
                "fetch_upstream",
                side_effect=AssertionError("network"),
            ),
            patch.object(
                self.adopt, "file_record", side_effect=AssertionError("hashing")
            ),
        ):
            self.adopt.adopt_existing("qwen36", existing, dry_run=True)
        assert not existing.exists()
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                str(ROOT / "scripts/adopt_model.py"),
                "--model",
                "qwen36",
                "--model-dir",
                str(existing),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "Expensive" in result.stdout
        assert not existing.exists()

    @pytest.mark.parametrize(
        "kind", ["corrupt", "missing", "wrong-architecture", "extra-shard"]
    )
    def test_adoption_rejects_corrupt_and_missing_files_without_manifest(
        self, kind
    ):
        existing = self.base / kind
        shutil.copytree(self.cache, existing)
        if kind == "corrupt":
            path = existing / "test.safetensors"
            path.write_bytes(b"X" * path.stat().st_size)
        elif kind == "missing":
            (existing / "test.safetensors").unlink()
        elif kind == "wrong-architecture":
            (existing / "config.json").write_text("{}")
        else:
            (existing / "unknown.safetensors").write_bytes(b"unknown")
        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            pytest.raises(ValueError),
        ):
            self.adopt.adopt_existing("qwen36", existing)
        assert not (existing / "download_manifest.json").exists()

    def test_adoption_refuses_unavailable_content_verification(self):
        existing = self.existing_checkpoint()
        self.upstream["test.safetensors"] = {
            "size": (existing / "test.safetensors").stat().st_size,
            "blob_id": "a" * 40,
            "lfs": {"size": 1, "sha256": None},
        }
        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            pytest.raises(ValueError, match="verification unavailable"),
        ):
            self.adopt.adopt_existing("qwen36", existing)
        assert not (existing / "download_manifest.json").exists()
        self.upstream["test.safetensors"] = {"size": 1}
        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            pytest.raises(ValueError, match="verification unavailable"),
        ):
            self.adopt.adopt_existing("qwen36", existing)

    def test_adoption_does_not_log_hub_exception_credentials(self):
        existing = self.existing_checkpoint()
        with (
            patch.object(
                self.adopt,
                "fetch_upstream",
                side_effect=OSError(
                    "https://user:secret@example.invalid/token"
                ),
            ),
            pytest.raises(ValueError) as error,
        ):
            self.adopt.adopt_existing("qwen36", existing)
        assert "secret" not in str(error.value)
        assert not (existing / "download_manifest.json").exists()

    def test_adoption_exclusive_manifest_and_concurrent_change_guard(self):
        existing = self.existing_checkpoint()
        original = self.adopt.file_record

        def race_manifest(path, expected):
            result = original(path, expected)
            (existing / "download_manifest.json").write_text("other writer")
            return result

        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            patch.object(self.adopt, "file_record", side_effect=race_manifest),
            pytest.raises(FileExistsError),
        ):
            self.adopt.adopt_existing("qwen36", existing)
        assert (
            existing / "download_manifest.json"
        ).read_text() == "other writer"
        (existing / "download_manifest.json").unlink()

        def change_after_hash(path, expected):
            result = original(path, expected)
            if path.name == "tokenizer_config.json":
                (existing / "config.json").write_text("{}")
            return result

        with (
            patch.object(
                self.adopt, "fetch_upstream", return_value=self.upstream
            ),
            patch.object(
                self.adopt, "file_record", side_effect=change_after_hash
            ),
            pytest.raises(ValueError, match="changed during verification"),
        ):
            self.adopt.adopt_existing("qwen36", existing)
        assert not (existing / "download_manifest.json").exists()

    def test_help_stdlib_only_and_serve_dry_run(self):
        for script in [
            "download_models.py",
            "validate_model.py",
            "adopt_model.py",
        ]:
            result = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    str(ROOT / "scripts" / script),
                    "--help",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == 0, result.stderr
        serve = ROOT / "scripts/serve_model.sh"
        assert (
            subprocess.run(
                ["bash", str(serve), "--help"], capture_output=True, check=False
            ).returncode
            == 0
        )
        result = subprocess.run(
            [
                "bash",
                str(serve),
                "--model",
                "qwen38",
                "--gpus",
                "0,1,2,3",
                "--python",
                "/nonexistent/python",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        for flag in [
            "--tp 4",
            "--dp 1",
            "--context-length 262144",
            "--mem-fraction-static 0.8",
            "--max-running-requests 64",
            "--max-mamba-cache-size 320",
            "--dtype bfloat16",
            "--quantization fp8",
            "--tool-call-parser qwen3_coder",
            "--reasoning-parser qwen3",
            "--host 127.0.0.1",
            "--served-model-name Qwen3.8-27B",
        ]:
            assert flag in result.stdout
        assert "Qwen3.8-27B-FP8" in result.stdout

    def test_serving_explicit_request_cap_dry_run_is_dependency_free(self):
        serve = ROOT / "scripts/serve_model.sh"
        help_result = subprocess.run(
            ["bash", str(serve), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert help_result.returncode == 0
        assert "--max-running-requests POSITIVE_INT" in help_result.stdout
        result = subprocess.run(
            [
                "bash",
                str(serve),
                "--model",
                "qwen38",
                "--max-running-requests",
                "128",
                "--python",
                "/nonexistent/python",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "--max-running-requests 128" in result.stdout
        assert "--max-running-requests 64" not in result.stdout
        assert "--tp 4 --dp 1" in result.stdout

    @pytest.mark.parametrize(
        "value",
        [
            "",
            "0",
            "000",
            "-1",
            "+128",
            "1.5",
            "1e3",
            "one",
            "128 ",
            "2147483648",
            "99999999999999999999999999999999999999",
            "$(exit 99)",
        ],
    )
    @pytest.mark.parametrize("dry_run", [False, True])
    def test_serving_rejects_invalid_request_cap_before_python(
        self, value, dry_run
    ):
        serve = ROOT / "scripts/serve_model.sh"
        command = [
            "bash",
            str(serve),
            "--model",
            "qwen38",
            "--max-running-requests",
            value,
            "--python",
            "/nonexistent/python",
        ]
        if dry_run:
            command.append("--dry-run")
        result = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
        assert result.returncode == 2, result.stderr
        assert "Invalid --max-running-requests" in result.stderr
        assert not result.stdout

    def test_serving_missing_request_cap_value_is_rejected(self):
        result = subprocess.run(
            [
                "bash",
                str(ROOT / "scripts/serve_model.sh"),
                "--model",
                "qwen38",
                "--max-running-requests",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2
        assert "Missing value for --max-running-requests" in result.stderr
