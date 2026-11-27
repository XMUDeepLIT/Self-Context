"""Offline checks for the optional live GPU portability probe, not live evidence."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/validate_gpu_portability.py"


@pytest.fixture
def probe():
    spec = importlib.util.spec_from_file_location("gpu_portability", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_needs_no_optional_dependencies():
    result = subprocess.run(
        [sys.executable, "-S", "-B", str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    for flag in (
        "--model-dir",
        "--output-dir",
        "--load-in-8bit",
        "--repo-dir",
        "--max-new-tokens",
    ):
        assert flag in result.stdout
    assert "CPU fallback" in result.stdout


def test_deterministic_fold_is_separate_from_model_behavior(probe):
    result = probe.fold_engine_test()
    assert result["kind"] == "deterministic_engine_only_not_model_behavior"
    assert result["fold_passed"]
    assert result["restore_passed"]
    before, folded, restored = (
        result["before"],
        result["folded"],
        result["restored"],
    )
    assert set(folded[2]) == {"role", "content"}
    assert folded[2]["role"] == "assistant"
    for hidden in (
        "ASSISTANT_PAYLOAD_1",
        "REASONING_PAYLOAD_1",
        "ARGUMENT_PAYLOAD_1",
        "FIRST_OBSERVATION_PAYLOAD",
        "call_1",
    ):
        assert hidden not in str(folded)
    assert folded[3:5] == before[4:6]
    assert before[2]["tool_calls"][0]["id"] == "call_1"
    assert before[3]["tool_call_id"] == "call_1"
    assert restored == before


def test_default_flags_do_not_create_output(probe, tmp_path):
    output = tmp_path / "evidence"
    args = probe.parse_args(
        [
            "--model-dir",
            str(tmp_path / "checkpoint"),
            "--output-dir",
            str(output),
        ]
    )
    assert args.model_dir == tmp_path / "checkpoint"
    assert not args.load_in_8bit
    assert args.max_new_tokens == 512
    assert args.repo_dir is None
    assert not output.exists()


def test_explicit_probe_flags(probe, tmp_path):
    args = probe.parse_args(
        [
            "--model-dir",
            str(tmp_path / "checkpoint"),
            "--output-dir",
            str(tmp_path / "evidence"),
            "--load-in-8bit",
            "--max-new-tokens",
            "768",
            "--repo-dir",
            str(ROOT),
        ]
    )
    assert args.load_in_8bit
    assert args.max_new_tokens == 768
    assert args.repo_dir == ROOT


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--output-dir", "evidence"],
        ["--model-dir", "checkpoint"],
        [
            "--model-dir",
            "checkpoint",
            "--output-dir",
            "evidence",
            "--max-new-tokens",
            "255",
        ],
        [
            "--model-dir",
            "checkpoint",
            "--output-dir",
            "evidence",
            "--max-new-tokens",
            "1025",
        ],
    ],
)
def test_invalid_flags_are_rejected(probe, flags):
    with pytest.raises(SystemExit) as exc:
        probe.parse_args(flags)
    assert exc.value.code == 2


@pytest.mark.parametrize("existing_file", [False, True])
def test_output_must_be_new_or_empty(probe, tmp_path, existing_file):
    output = tmp_path / "evidence"
    if existing_file:
        output.write_text("existing evidence", encoding="utf-8")
    else:
        output.mkdir()
        (output / "report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        probe.parse_args(
            ["--model-dir", "checkpoint", "--output-dir", str(output)]
        )
    assert exc.value.code == 2


def test_invalid_repo_does_not_create_output(probe, tmp_path):
    output = tmp_path / "evidence"
    with pytest.raises(SystemExit) as exc:
        probe.parse_args(
            [
                "--model-dir",
                "checkpoint",
                "--output-dir",
                str(output),
                "--repo-dir",
                str(tmp_path),
            ]
        )
    assert exc.value.code == 2
    assert not output.exists()
