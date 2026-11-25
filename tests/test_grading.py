"""Offline grading tests; every judge response and native artifact is local."""

import json
from types import SimpleNamespace

import pytest

from self_context import grading
from self_context.engine.judge_bcp import GRADER, Judge


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


class FakeJudge:
    prompt_tokens = 17
    completion_tokens = 9

    def grade(self, question, prediction, gold):
        return 1.0, "correct: yes"


def episodes(tmp_path, prediction="A"):
    path = tmp_path / "episodes.jsonl"
    path.write_text(
        json.dumps(
            {
                "task_id": 1,
                "question": "Q",
                "gold_answer": "A",
                "pred_answer": prediction,
                "prompt_tokens": 123,
                "completion_tokens": 45,
            }
        )
        + "\n"
    )
    return path


@pytest.fixture
def site():
    return SimpleNamespace(
        judge_base_url="http://localhost:1/v1", judge_model="Qwen3.8-27B"
    )


def test_authenticated_judge_inherits_exact_original_grade(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("JUDGE_API_KEY", "private-judge-test")
    judge = grading.AuthenticatedJudge(
        "http://localhost:1/v1", "test", tmp_path / "cache"
    )
    assert grading.AuthenticatedJudge.grade is Judge.grade
    assert judge.client.api_key == "private-judge-test"
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4),
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="correct: yes"))
            ],
        )

    monkeypatch.setattr(judge.client.chat.completions, "create", create)
    score, raw = judge.grade("Question", "Answer", "Gold")
    assert score == 1 and raw == "correct: yes"
    assert requests == [
        {
            "model": "test",
            "messages": [
                {
                    "role": "user",
                    "content": GRADER.format(
                        question="Question",
                        response="Answer",
                        correct_answer="Gold",
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 400,
            "seed": 0,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
    ]
    judge.client.close()


def test_bcp_usage_is_independent_and_sources_hashed(tmp_path, site):
    source = episodes(tmp_path)
    grades = grading.grade_bcp(tmp_path, source, site, 1, FakeJudge())
    assert grades[0]["score"] == 1
    assert grades[0]["sources"][0]["path"] == "episodes.jsonl"
    assert len(grades[0]["sources"][0]["sha256"]) == 64
    usage = json.loads((tmp_path / "usage.json").read_text())
    assert usage["actor"]["prompt_tokens"] == 123
    assert usage["judge"]["prompt_tokens"] == 17
    assert usage["actor"]["completion_tokens"] == 45
    assert usage["judge"]["completion_tokens"] == 9


@pytest.mark.parametrize("failure", ["exception", "malformed"])
def test_judge_failure_never_publishes_zero(tmp_path, site, failure):
    class Broken(FakeJudge):

        def grade(self, *args):
            if failure == "exception":
                raise RuntimeError("judge unavailable")
            return 0.0, "not a judgment"

    with pytest.raises((ValueError, RuntimeError)):
        grading.grade_bcp(tmp_path, episodes(tmp_path), site, 1, Broken())
    assert not (tmp_path / "grades.json").exists()
    assert not (tmp_path / "usage.json").exists()


def test_infrastructure_episode_is_not_a_grade(tmp_path, site):
    path = episodes(tmp_path)
    row = json.loads(path.read_text())
    row["error"] = "abnormal"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="infrastructure"):
        grading.grade_bcp(tmp_path, path, site, 1, FakeJudge())


def test_tb_original_verifier_result_not_actor_exit(tmp_path):
    native = tmp_path / "native"
    write(
        native / "task-a" / "result.json",
        {
            "task_name": "task-a",
            "exception_info": {"exception_type": "AgentTimeoutError"},
            "verifier_result": {"rewards": {"reward": 1.0}},
        },
    )
    rows = grading.extract_native_grades(tmp_path, native, "tb21", 1)
    assert rows[0]["score"] == 1
    assert rows[0]["grade_source"] == "harbor.verifier_result.rewards.reward"


def test_native_missing_verifier_not_synthetic_zero(tmp_path):
    native = tmp_path / "native"
    write(
        native / "task-a" / "result.json",
        {"task_name": "task-a", "verifier_result": None},
    )
    with pytest.raises(ValueError, match="verifier reward"):
        grading.extract_native_grades(tmp_path, native, "tb21", 1)
    assert not (tmp_path / "grades.json").exists()


def test_qc_keeps_original_partial_credit(tmp_path):
    native = tmp_path / "native"
    write(
        native / "batch" / "task_001" / "grading.json",
        {
            "task_id": "task_001",
            "score": 0.375,
            "max_score": 1.0,
            "grading_type": "hybrid",
            "notes": "",
            "breakdown": {"automated": 0.5},
        },
    )
    rows = grading.extract_native_grades(tmp_path, native, "qwenclaw", 1)
    assert rows[0]["score"] == 0.375


def test_qc_judge_error_not_official_zero(tmp_path):
    native = tmp_path / "native"
    write(
        native / "task_001" / "grading.json",
        {
            "task_id": "task_001",
            "score": 0,
            "max_score": 1,
            "grading_type": "llm_judge",
            "notes": "Grading failed: API unavailable",
        },
    )
    with pytest.raises(ValueError, match="grading error"):
        grading.extract_native_grades(tmp_path, native, "qwenclaw", 1)
    assert not (tmp_path / "grades.json").exists()


def test_duplicate_native_attempts_are_not_selected_implicitly(tmp_path):
    native = tmp_path / "native"
    for run in ("a", "b"):
        write(
            native / run / "grading.json",
            {
                "task_id": "task_001",
                "score": 0.5,
                "max_score": 1,
                "grading_type": "automated",
            },
        )
    with pytest.raises(ValueError, match="Duplicate"):
        grading.extract_native_grades(tmp_path, native, "qwenclaw", 1)


def test_grade_publication_refuses_overwrite(tmp_path, site):
    path = episodes(tmp_path)
    grading.grade_bcp(tmp_path, path, site, 1, FakeJudge())
    before = (tmp_path / "grades.json").read_bytes()
    with pytest.raises(FileExistsError):
        grading.grade_bcp(tmp_path, path, site, 1, FakeJudge())
    assert (tmp_path / "grades.json").read_bytes() == before


def test_real_context_budget_stop_is_still_gradable(tmp_path, site):
    path = episodes(tmp_path)
    row = json.loads(path.read_text())
    row["error"] = "context_overflow"
    path.write_text(json.dumps(row) + "\n")
    grades = grading.grade_bcp(tmp_path, path, site, 1, FakeJudge())
    assert grades[0]["score"] == 1


def test_infrastructure_replacement_selects_only_unique_outcome_and_charges_all_rows(
    tmp_path, site
):
    path = episodes(tmp_path)
    original = json.loads(path.read_text())
    rows = [
        dict(original, error="abnormal", prompt_tokens=10),
        dict(original, error="upstream_unreachable", prompt_tokens=20),
        dict(
            original,
            error="context_overflow",
            pred_answer=None,
            prompt_tokens=30,
        ),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    before = path.read_bytes()

    class Empty(FakeJudge):

        def grade(self, *args):
            return 0.0, "empty response"

    grades = grading.grade_bcp(tmp_path, path, site, 1, Empty())
    assert grades[0]["score"] == 0
    assert grades[0]["canonical_attempt"] == {
        "line": 3,
        "reason": "unique-outcome-after-infrastructure",
        "raw_lines": [1, 2, 3],
    }
    usage = json.loads((tmp_path / "usage.json").read_text())
    assert usage["actor"]["prompt_tokens"] == 60
    assert usage["actor"]["attempts_charged"] == 3
    assert path.read_bytes() == before


def test_distinct_model_outcomes_cannot_be_reselected(tmp_path, site):
    path = episodes(tmp_path)
    first = json.loads(path.read_text())
    path.write_text(
        json.dumps(dict(first, pred_answer=None, error="context_overflow"))
        + "\n"
        + json.dumps(first)
        + "\n"
    )
    (tmp_path / "canonical_attempts.json").write_text(
        json.dumps({"1": {"line": 2, "reason": "identical-duplicate"}})
    )
    with pytest.raises(ValueError, match="Distinct legitimate"):
        grading.grade_bcp(tmp_path, path, site, 1, FakeJudge())
    assert not (tmp_path / "grades.json").exists()


def test_exact_duplicate_rows_need_explicit_legitimate_line_selection(tmp_path):
    path = episodes(tmp_path)
    raw = path.read_text()
    path.write_text(raw + raw)
    with pytest.raises(ValueError, match="Duplicate legitimate"):
        grading.read_episodes(path)
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps({"1": {"line": 1, "reason": "identical-duplicate"}})
    )
    rows = grading.read_episodes(path, selection)
    assert rows[0]["_canonical_attempt"]["line"] == 1
    assert path.read_text() == raw + raw
