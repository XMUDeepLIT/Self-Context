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
