"""Check release scanning for credentials and local runtime artifacts."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts/check_release.py"
    spec = importlib.util.spec_from_file_location("check_release", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_release_root_is_rejected(tmp_path):
    report = load_script().inspect(tmp_path / "missing")
    assert report["status"] == "FAIL"
    assert report["files_checked"] == 0
    assert report["problems"][0]["reason"] == "Release root is not a directory"


def test_file_as_release_root_is_rejected(tmp_path):
    root = tmp_path / "archive.tar.gz"
    root.write_bytes(b"not an extracted release")
    assert load_script().inspect(root)["status"] == "FAIL"


def test_hashed_task_filename_is_not_an_api_key(tmp_path):
    (tmp_path / "manifest.json").write_text(
        '{"task-abcdefghijklmnopqrstuvwxyz1234.js": "digest"}'
    )
    assert load_script().inspect(tmp_path)["status"] == "PASS"


def test_credential_value_never_appears_in_report(tmp_path):
    value = "sk-" + "a" * 32
    (tmp_path / "bad.py").write_text('key = "' + value + '"')
    report = load_script().inspect(tmp_path)
    assert report["status"] == "FAIL"
    assert value not in str(report)


@pytest.mark.parametrize("prefix", ["hf_", "e2b_", "github_pat_"])
def test_other_provider_credentials_are_rejected_and_redacted(tmp_path, prefix):
    value = prefix + "a" * 40
    (tmp_path / "settings.txt").write_text(value, encoding="utf-8")
    report = load_script().inspect(tmp_path)
    assert report["status"] == "FAIL"
    assert value not in str(report)


def test_provider_name_inside_identifier_is_not_a_token(tmp_path):
    (tmp_path / "test_example.py").write_text(
        "def test_original_docker_stage_no_e2b_and_symlink_interpreter(): pass"
    )
    assert load_script().inspect(tmp_path)["status"] == "PASS"


def test_private_key_header_is_rejected(tmp_path):
    value = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
    (tmp_path / "id_key").write_text(value, encoding="utf-8")
    report = load_script().inspect(tmp_path)
    assert report["status"] == "FAIL"
    assert value not in str(report)


def test_model_download_default_is_local_and_dry_run_writes_nothing(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/download_models.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--model", "qwen36", "--dry-run"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    target = Path(json.loads(result.stdout)["target"])
    assert target == Path("models/Qwen/Qwen3.6-27B-FP8")
    assert list(tmp_path.iterdir()) == []


def test_runtime_gitignore_preserves_nested_source_data(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git is required to validate publication ignore rules")
    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / ".gitignore", tmp_path / ".gitignore")
    subprocess.run([git, "init", "-q", str(tmp_path)], check=True)
    sources = [
        "src/self_context/data/__init__.py",
        "src/self_context/data/bcp.py",
        "benchmarks/baselines/spell/upstream/data/pricing.edn",
    ]
    artifacts = ["data/corpus.bin", "models/weights.bin", "outputs/run.json"]
    result = subprocess.run(
        [
            git,
            "-C",
            str(tmp_path),
            "check-ignore",
            "--no-index",
            *sources,
            *artifacts,
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert set(result.stdout.splitlines()) == set(artifacts)


def test_ci_scans_checkout_before_dependency_installation():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert workflow.index("run: python3 -B scripts/check_release.py") < (
        workflow.index("run: sh scripts/setup.sh --native")
    )


def test_private_environment_and_weights_are_rejected(tmp_path):
    (tmp_path / ".env").write_text("")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    assert len(load_script().inspect(tmp_path)["problems"]) == 2


@pytest.mark.parametrize(
    "value", ["tree" + "flow", "TREE" + "FLOW", "Tree" + "Flow"]
)
def test_retired_identifier_is_rejected_in_text(tmp_path, value):
    (tmp_path / "source.py").write_text(f"# {value}\n", encoding="utf-8")
    report = load_script().inspect(tmp_path)
    assert report["status"] == "FAIL"
    assert report["problems"] == [
        {
            "path": "source.py",
            "line": 1,
            "reason": "Retired project identifier in text",
        }
    ]


def test_retired_identifier_is_rejected_in_paths(tmp_path):
    retired = "Tree" + "Flow"
    (tmp_path / retired).mkdir()
    (tmp_path / retired / "module.py").write_text("", encoding="utf-8")
    report = load_script().inspect(tmp_path)
    assert report["status"] == "FAIL"
    assert len(report["problems"]) == 2
    assert all(
        problem["reason"] == "Retired project identifier in path"
        for problem in report["problems"]
    )


@pytest.mark.parametrize(
    "value",
    [
        "/" + "fs" + "/team/private",
        "/" + "nvme" + "/user/data",
        "10." + "1.2.3",
        "192." + "168.1.2",
        "172." + "16.1.2",
    ],
)
def test_internal_infrastructure_is_rejected_without_echoing_value(
    tmp_path, value
):
    (tmp_path / "settings.txt").write_text(value, encoding="utf-8")
    report = load_script().inspect(tmp_path)
    assert report["status"] == "FAIL"
    assert value not in str(report)
    assert (
        report["problems"][0]["reason"]
        == "Internal infrastructure reference; value withheld"
    )


def test_loopback_and_generic_paths_are_acceptable(tmp_path):
    (tmp_path / "example.txt").write_text(
        "http://127.0.0.1:8000/v1\n/path/to/native-sources\n", encoding="utf-8"
    )
    assert load_script().inspect(tmp_path)["status"] == "PASS"
