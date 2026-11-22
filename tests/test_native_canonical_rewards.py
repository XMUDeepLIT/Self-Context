"""Canonical native reward preservation, with no judging or actor/model execution."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

ROOT = Path(__file__).resolve().parents[1]
from harnesses.native.results import extract_native_results


class TestCanonicalReward:

    def trial(
        self,
        root,
        *,
        rewards=None,
        exception="AgentTimeoutError",
        name="trial-a",
    ):
        trial = root / name
        (trial / "agent").mkdir(parents=True)
        (trial / "verifier").mkdir()
        result = {
            "task_name": "benchmark/task-one",
            "verifier_result": {"rewards": rewards},
            "exception_info": {"exception_type": exception},
        }
        (trial / "result.json").write_text(json.dumps(result))
        (trial / "agent/mini-swe-agent.trajectory.json").write_text(
            '{"messages":[{"role":"assistant","content":"retained"}]}'
        )
        (trial / "agent/trajectory.json").write_text(
            '{"steps":[{"step_id":1}]}'
        )
        return trial

    def extract(self, root, benchmark="terminal-bench", **kw):
        return extract_native_results(
            root, benchmark, "acm", expected_ids=["task-one"], **kw
        )[0]

    def test_native_zero_survives_actor_timeout_with_real_file_provenance(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root, rewards={"reward": 0.0})
            row = self.extract(root)
            assert row["score"] == 0.0
            assert row["grade_complete"]
            assert row["trajectory_complete"]
            assert (
                row["actor_exception"]["exception_type"] == "AgentTimeoutError"
            )
            assert row["score_source"] == "harbor.verifier_result.rewards"
            assert row["score_pointer"] == "/verifier_result/rewards/reward"
            assert row["score_path"] == str((trial / "result.json").resolve())
            assert "#" not in row["score_path"]
            assert (
                hashlib.sha256(Path(row["score_path"]).read_bytes()).hexdigest()
                == hashlib.sha256(
                    (trial / "result.json").read_bytes()
                ).hexdigest()
            )

    def test_native_one_survives_non_normal_actor_exit(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.trial(
                root,
                rewards={"reward": 1},
                exception="UnexpectedAgentExitError",
            )
            row = self.extract(root)
            assert row["score"] == 1.0
            assert row["grade_complete"]
            assert (
                row["actor_exception"]["exception_type"]
                == "UnexpectedAgentExitError"
            )

    @pytest.mark.parametrize(
        "rewards",
        (
            {"a": 0, "b": 1},
            {},
            {"reward": True},
            {"reward": False},
            {"reward": "0"},
            {"reward": None},
            {"reward": float("nan")},
            {"reward": float("inf")},
            {"reward": -float("inf")},
            {"reward": -1},
            {"reward": 2},
            {"reward": 0.5},
            [],
            True,
        ),
    )
    def test_invalid_explicit_native_reward_is_never_coerced_or_selected(
        self, rewards
    ):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root, rewards=rewards)
            (trial / "verifier/reward.txt").write_text("0\n")
            with pytest.raises(ValueError):
                self.extract(root)

    @pytest.mark.parametrize("native", (None, {}, {"rewards": None}))
    def test_missing_native_rewards_remain_gaps_not_synthetic_zero(
        self, native
    ):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root)
            result = json.loads((trial / "result.json").read_text())
            result.update(verifier_result=native, score=0, reward=0)
            (trial / "result.json").write_text(json.dumps(result))
            (trial / "verifier/test-stdout.txt").write_text(
                "9 failed; actor timed out; budget exhausted"
            )
            row = self.extract(root)
            assert row["score"] is None
            assert not row["grade_complete"]
            assert row["score_path"] is None
            assert row["score_source"] is None
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root)
            result = json.loads((trial / "result.json").read_text())
            del result["verifier_result"]
            (trial / "result.json").write_text(json.dumps(result))
            assert self.extract(root)["score"] is None

    @pytest.mark.parametrize(
        "text,file_value,native", ((0, 0, 1), (1, 1, 0), (0, 1, 0), (1, 0, 1))
    )
    def test_all_reward_sources_are_crosschecked_without_best_score_selection(
        self, text, file_value, native
    ):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root, rewards={"reward": native})
            (trial / "verifier/reward.txt").write_text(str(text))
            (trial / "verifier/reward.json").write_text(
                json.dumps({"reward": file_value})
            )
            with pytest.raises(ValueError, match="Conflicting"):
                self.extract(root)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root, rewards={"reward": 0})
            (trial / "verifier/reward.txt").write_text("0\n")
            (trial / "verifier/reward.json").write_text('{"reward":0}')
            row = self.extract(root)
            assert row["score"] == 0
            assert row["score_source"] == "harbor.verifier.reward.txt"

    @pytest.mark.parametrize("value", (True, "0", float("nan"), float("inf")))
    def test_reward_json_is_strict_and_pointer_escapes_its_key(self, value):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root)
            (trial / "verifier/reward.json").write_text(
                json.dumps({"reward": value})
            )
            with pytest.raises(ValueError):
                self.extract(root)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root)
            (trial / "verifier/reward.json").write_text('{"a/b~c":1}')
            row = self.extract(root)
            assert row["score_source"] == "harbor.verifier.reward.json"
            assert row["score_pointer"] == "/a~1b~0c"
            (trial / "verifier/reward.json").unlink()
            result = json.loads((trial / "result.json").read_text())
            result["verifier_result"]["rewards"] = {"a/b~c": 1}
            (trial / "result.json").write_text(json.dumps(result))
            assert (
                self.extract(root)["score_pointer"]
                == "/verifier_result/rewards/a~1b~0c"
            )

    def test_duplicate_json_reward_keys_are_ambiguous(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root)
            (trial / "result.json").write_text(
                '{"task_name":"task-one","verifier_result":{"rewards":{"reward":0,"reward":1}}}'
            )
            with pytest.raises(ValueError, match="Duplicate"):
                self.extract(root)

    @pytest.mark.parametrize("score", (0.25, True, float("nan"), float("inf")))
    def test_native_qc_fraction_requires_original_grade_transcript_and_matching_score(
        self, score
    ):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root, rewards={"reward": 0.24})
            grading = trial / "verifier/grading.json"
            transcript = trial / "verifier/transcript.json"
            grading.write_text('{"score":0.24}')
            with pytest.raises(ValueError):
                self.extract(root, "qwenclawbench")
            transcript.write_text(
                '[{"message":{"role":"assistant","content":"original transcript"}}]'
            )
            row = self.extract(root, "qwenclawbench")
            assert row["score"] == 0.24
            assert str(transcript.resolve()) in row["artifacts"]
            grading.write_text(json.dumps({"score": score}))
            with pytest.raises(ValueError):
                self.extract(root, "qwenclawbench")
            grading.unlink()
            with pytest.raises(ValueError):
                self.extract(root, "qwenclawbench")

    def test_qc_reward_source_conflict_rejects_even_small_difference(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root, rewards={"reward": 0.24})
            (trial / "verifier/reward.txt").write_text("0.2400000001")
            with pytest.raises(ValueError, match="Conflicting"):
                self.extract(root, "qwenclawbench")

    def test_trajectory_completeness_is_separate_from_native_grade(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = self.trial(root, rewards={"reward": 0})
            (trial / "agent/trajectory.json").unlink()
            with pytest.raises(ValueError, match="trajectory artifact"):
                self.extract(root)
            row = self.extract(root, require_trajectories=False)
            assert row["score"] == 0
            assert row["grade_complete"]
            assert not row["trajectory_complete"]
            assert row["trajectory_error"] is not None

    def test_attempt_and_coverage_guards_are_unchanged(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.trial(root, rewards={"reward": 0})
            with pytest.raises(ValueError, match="coverage"):
                extract_native_results(
                    root, "terminal-bench", "acm", expected_ids=["different"]
                )
            self.trial(root, rewards={"reward": 1}, name="trial-b")
            with pytest.raises(ValueError, match="Multiple native attempts"):
                self.extract(root)
