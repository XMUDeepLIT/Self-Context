"""Check result aggregation over small local score fixtures."""

import pytest

from self_context.results import validate_grades


def test_partial_credit_and_failed_tasks_remain_in_denominator():
    rows = [
        {"task_id": 1, "score": 0.25, "grade_source": "native/verifier"},
        {"task_id": 2, "score": 0.0, "grade_source": "native/verifier"},
    ]
    assert validate_grades(rows, "qwenclaw", 2)["mean_score"] == 0.125


def test_cannot_omit_failed_or_ungraded_tasks():
    with pytest.raises(ValueError, match="Incomplete"):
        validate_grades(
            [{"task_id": 1, "score": 1, "grade_source": "verifier"}], "bcp", 2
        )


@pytest.mark.parametrize(
    "score", [float("nan"), float("inf"), -1, 2, True, None]
)
def test_invalid_score(score):
    with pytest.raises(ValueError):
        validate_grades(
            [{"task_id": 1, "score": score, "grade_source": "verifier"}],
            "bcp",
            1,
        )


def test_bcp_requires_binary_grade():
    with pytest.raises(ValueError, match="Nonbinary"):
        validate_grades(
            [{"task_id": 1, "score": 0.5, "grade_source": "judge"}], "bcp", 1
        )


def test_duplicate_grade_rejected():
    row = {"task_id": "1", "score": 0, "grade_source": "judge"}
    with pytest.raises(ValueError, match="Duplicate"):
        validate_grades([row, row], "bcp", 2)


@pytest.fixture
def completed_run(tmp_path):
    import json

    from self_context.engine.proxy.native_history import HISTORY_SCHEMA

    def create(name="run", *, seed=0, score=1):
        path = tmp_path / name
        path.mkdir()
        manifest = {
            "model": "qwen38",
            "benchmark": "qwenclaw",
            "method": "self-context",
            "seed": seed,
            "smoke": False,
            "status": "completed",
            "history_schema": HISTORY_SCHEMA,
        }
        (path / "run.json").write_text(json.dumps(manifest))
        grades = [
            {
                "task_id": index,
                "score": score,
                "grade_source": "native/verifier",
            }
            for index in range(100)
        ]
        (path / "grades.json").write_text(json.dumps(grades))
        return path

    return create


def test_aggregate_accepts_current_completed_runs_without_changing_formula(
    completed_run,
):
    from self_context.results import aggregate

    first = completed_run("seed0", seed=0, score=0)
    second = completed_run("seed1", seed=1, score=1)
    result = aggregate([first, second])
    assert len(result) == 1
    assert result[0]["mean"] == 0.5
    assert result[0]["sample_std"] == pytest.approx(0.5**0.5)
    assert [row["seed"] for row in result[0]["runs"]] == [0, 1]


@pytest.mark.parametrize("schema", [None, "obsolete"])
def test_aggregate_rejects_missing_or_incompatible_history_schema(
    completed_run, schema
):
    import json

    from self_context.results import aggregate

    path = completed_run()
    manifest = json.loads((path / "run.json").read_text())
    if schema is None:
        manifest.pop("history_schema")
    else:
        manifest["history_schema"] = schema
    (path / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="history runtime/schema"):
        aggregate([path])


@pytest.mark.parametrize(
    "status",
    [
        None,
        "incomplete-recording",
        "prepared",
        "running",
        "failed",
        "validating-recording",
    ],
)
def test_aggregate_rejects_noncompleted_status_even_with_complete_grades(
    completed_run, status
):
    import json

    from self_context.results import aggregate

    path = completed_run()
    manifest = json.loads((path / "run.json").read_text())
    if status is None:
        manifest.pop("status")
    else:
        manifest["status"] = status
    (path / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Only completed runs"):
        aggregate([path])
