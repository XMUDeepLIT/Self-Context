"""Whole-turn runtime identity and read-only recording readiness."""

import json
from pathlib import Path

import pytest

from self_context.config import Site
from self_context.engine.proxy.native_history import HISTORY_SCHEMA
from self_context.execution.planning import plan_launch
from self_context.experiments import Experiment
from self_context.runner import proxy_environment


def site(tmp_path):
    return Site(
        Path(__file__).resolve().parents[1],
        "http://localhost:8000/v1",
        tmp_path / "models",
        tmp_path / "data",
        tmp_path / "outputs",
    )


@pytest.mark.parametrize("benchmark", ["bcp", "tb21", "qwenclaw"])
def test_plan_requests_current_history_runtime_and_client_evidence(
    benchmark, tmp_path
):
    experiment = Experiment("qwen38", benchmark, "self-context", 0)
    plan = plan_launch(experiment, site(tmp_path), limit=1)
    assert plan["history_schema"] == HISTORY_SCHEMA
    assert "fold_scope" not in plan["experiment"]
    assert "SELF_CONTEXT_FOLD_SCOPE" not in proxy_environment(
        experiment, site(tmp_path), tmp_path / "run", 8420
    )
    assert plan["recording_validation"]["state"] == "not_run"
    assert plan["recording_validation"]["gateway_is_not_final_client_history"]
    assert not (tmp_path / "outputs").exists()
    if benchmark == "bcp":
        command = next(
            c["argv"] for c in plan["commands"] if c["role"] == "actor"
        )
        assert "--record-dir" in command


def test_readonly_recording_hook_cannot_report_partial_coverage_as_ready(
    tmp_path, monkeypatch, capsys
):
    from self_context.cli import main
    from self_context.execution import recording

    monkeypatch.setattr(
        recording,
        "validate",
        lambda *args: {
            "validated": True,
            "coverage_limitations": ["external final history not proven"],
        },
    )
    assert (
        main(
            [
                "check-recording",
                str(tmp_path),
                "--model",
                "qwen38",
                "--benchmark",
                "qwenclaw",
                "--method",
                "self-context",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["status"] == "INCOMPLETE"


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "qwen36"),
        ("benchmark", "tb21"),
        ("method", "sla"),
        ("seed", 1),
        ("history_schema", "obsolete"),
    ],
)
def test_recording_validator_rejects_wrong_identity_or_schema(
    tmp_path, field, value
):
    from self_context.execution.recording import validate

    manifest = {
        "model": "qwen38",
        "benchmark": "bcp",
        "method": "self-context",
        "seed": 0,
        "history_schema": HISTORY_SCHEMA,
    }
    manifest[field] = value
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity|schema"):
        validate(Experiment("qwen38", "bcp", "self-context", 0), tmp_path)


def test_recording_validator_rejects_manifest_without_runtime_schema(tmp_path):
    from self_context.execution.recording import validate

    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "model": "qwen38",
                "benchmark": "bcp",
                "method": "self-context",
                "seed": 0,
            }
        )
    )
    with pytest.raises(ValueError, match="Incompatible history"):
        validate(Experiment("qwen38", "bcp", "self-context", 0), tmp_path)


def test_old_session_checkpoint_without_runtime_schema_is_rejected(tmp_path):
    import pickle

    from self_context.engine.proxy.session import SessionStore

    path = tmp_path / "old.pkl"
    path.write_bytes(pickle.dumps({"sessions": {}}))
    with pytest.raises(ValueError, match="Incompatible history runtime/schema"):
        SessionStore().restore(str(path))
