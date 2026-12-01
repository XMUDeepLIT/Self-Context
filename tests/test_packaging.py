"""Distribution catalog and resource-root contracts (no build or external services)."""

import importlib.util
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from self_context import resources
from self_context.config import Site

ROOT = Path(__file__).resolve().parents[1]


class TestPackaging:

    @pytest.fixture(autouse=True)
    def setup_catalog(self):
        spec = importlib.util.spec_from_file_location(
            "release_catalog", ROOT / "scripts/release_build.py"
        )
        self.catalog = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.catalog)

    def test_explicit_asset_catalog(self):
        files = set(self.catalog.asset_files())
        for name in (
            "quick_start.py",
            "docs/paper/README.md",
            "docs/paper/intro.png",
            "docs/paper/method.png",
            "docs/paper/main_results.png",
            "docs/paper/ablations.png",
            "docs/paper/cumulative_success.png",
            "docs/paper/results.json",
            "docs/paper/provenance.json",
            "docs/paper/source_main_results.tex",
            "docs/paper/source_ablation_study.tex",
            "src/self_context/demo.py",
            "src/self_context/doctor.py",
            "src/self_context/config.py",
            "src/self_context/engine/graph.py",
            "benchmarks/configs/models.json",
            "benchmarks/configs/provenance/aux_tokenizers.json",
            "benchmarks/configs/provenance/baseline_sources.json",
            "benchmarks/configs/provenance/bcp_sources.json",
            "benchmarks/configs/provenance/model_metadata.json",
            "benchmarks/configs/provenance/native-docker-backend.md",
            "benchmarks/configs/provenance/native_sources.json",
            "benchmarks/configs/provenance/tb-actor-fixtures.md",
            "benchmarks/configs/provenance/whole-turn-fold.md",
            "benchmarks/configs/native/mini_swe.yaml",
            "benchmarks/harnesses/native/launch.py",
            "benchmarks/baselines/clm/LICENSE",
            "benchmarks/baselines/clm/NOTICE",
            "scripts/run_matrix.py",
            "scripts/setup_native.sh",
            "benchmarks/configs/environments/native/pyproject.toml",
            "benchmarks/configs/environments/native/uv.lock",
            "benchmarks/configs/environments/clm/pyproject.toml",
            "benchmarks/configs/environments/clm/uv.lock",
            "scripts/verify_spell_retention_jvm.py",
            "benchmarks/harnesses/native/spell_io/launch.sh",
            "benchmarks/harnesses/native/spell_io/retention.clj",
            "src/self_context/engine/proxy/settings.py",
            "benchmarks/baselines/spell/upstream/data/pricing.edn",
            "benchmarks/baselines/spell/upstream/resources/skills/.spell-skills-root",
        ):
            assert name in files
        assert len(files) == len(list(self.catalog.asset_files()))
        assert not any(name.startswith("ablations/") for name in files)
        assert not any(
            name.startswith(("assets/", "provenance/")) for name in files
        )
        assert not any(name.startswith("environments/") for name in files)
        packages = {
            path.name
            for path in (ROOT / "src").iterdir()
            if path.is_dir() and (path / "__init__.py").is_file()
        }
        assert packages == {"self_context", "baselines", "harnesses"}
        assert not any(
            name.startswith(("logs/", "data/", "models/", "outputs/", "tests/"))
            or "__pycache__" in name
            or ".egg-info" in name
            for name in files
        )
        assert [
            name for name in files if Path(name).name.startswith(".env")
        ] == [".env.example"]

    def test_baseline_provenance_inventory_is_complete(self):
        import json

        manifest = json.loads(
            (
                ROOT / "benchmarks/configs/provenance/baseline_sources.json"
            ).read_text()
        )
        baseline_files = {row["path"] for row in manifest["files"]}
        baseline_files.update(manifest["support_files"])
        assert not baseline_files - set(self.catalog.asset_files())

    def test_all_payload_notices_and_licenses(self):
        files = set(self.catalog.asset_files())
        for tree in self.catalog.ASSET_TREES:
            for path in (ROOT / tree).rglob("*"):
                # Installed SDK licenses belong to the user's environment,
                # not to the shipped source payload.
                if ".venv" in path.relative_to(ROOT).parts:
                    continue
                if path.is_file() and (
                    path.name in {"LICENSE", "NOTICE", "NOTICE.md"}
                    or "licenses" in path.parts
                ):
                    assert path.relative_to(ROOT).as_posix() in files

    def test_nested_environments_ship_locks_not_installed_packages(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(self.catalog, "ROOT", tmp_path)
        monkeypatch.setattr(self.catalog, "ROOT_FILES", ())
        monkeypatch.setattr(self.catalog, "ASSET_TREES", ("benchmarks",))
        project = tmp_path / "benchmarks/configs/environments/native"
        installed = project / ".venv/lib/package"
        installed.mkdir(parents=True)
        for name in ("pyproject.toml", "uv.lock", "NOTICE"):
            (project / name).write_text("source asset\n", encoding="utf-8")
        (installed / "LICENSE").write_text(
            "runtime license\n", encoding="utf-8"
        )
        (installed / "__init__.py").write_text("", encoding="utf-8")
        assert set(self.catalog.asset_files()) == {
            "benchmarks/configs/environments/native/pyproject.toml",
            "benchmarks/configs/environments/native/uv.lock",
            "benchmarks/configs/environments/native/NOTICE",
        }

    def test_source_defaults_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            site = Site.from_environment()
        assert site.root == ROOT
        assert site.data_dir == ROOT / "data"
        assert site.output_dir == ROOT / "outputs"
        assert site.model_dir == ROOT / "models"

    def test_installed_defaults_never_write_into_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "read-only-resources"
            assets.mkdir()
            (assets / "pyproject.toml").write_text("[project]\n")
            with (
                patch.dict(
                    os.environ, {"SELF_CONTEXT_ROOT": str(assets)}, clear=True
                ),
                patch.object(resources, "packaged_root", return_value=assets),
            ):
                site = Site.from_environment()
            assert site.root == assets
            assert site.data_dir == Path.cwd() / "data"
            assert site.model_dir == Path.cwd() / "models"
            assert site.output_dir == Path.cwd() / "outputs"
            assert list(assets.iterdir()) == [assets / "pyproject.toml"]

    def test_explicit_root_and_runtime_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                os.environ,
                {"SELF_CONTEXT_ROOT": str(ROOT), "DATA_DIR": tmp},
                clear=True,
            ):
                site = Site.from_environment()
            assert site.root == ROOT
            assert site.data_dir == Path(tmp)
            with pytest.raises(ValueError, match="SELF_CONTEXT_ROOT"):
                Site.from_environment(Path(tmp))
