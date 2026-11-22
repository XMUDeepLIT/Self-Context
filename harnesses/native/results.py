"""Extract original Harbor scores and trajectory artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path


def trial_identity(trial: Path, result: dict) -> str:
    """Resolve the full canonical task identity from a native trial result."""
    path = (result.get("task_id") or {}).get("path")
    path = path or ((result.get("config") or {}).get("task") or {}).get("path")
    if path:
        return Path(path).name
    name = result.get("task_name")
    if name:
        return name.rsplit("/", 1)[-1]
    raise ValueError(f"No full native task identity: {trial}")


def trajectory_files(trial: Path, policy: str) -> list[Path]:
    """Require the original actor trajectory files for the selected policy."""
    agent = trial / "agent"
    if policy == "clm":
        required = [agent / "trajectory.json", agent / "usage.json"]
        snapshots = sorted((agent / "context_snapshots").glob("turn-*.json"))
        if not snapshots:
            raise ValueError(f"Missing CLM per-turn context snapshots: {trial}")
        required += snapshots
    elif policy == "spell":
        required = [agent / "spell-request.json", agent / "spell-response.json"]
        traces = [agent / "spell-trace/trace.edn"]
        programs = sorted((agent / "spell-trace").glob("*.spl"))
        if not programs:
            raise ValueError(f"Missing Spell native trace files: {trial}")
        required += traces + programs
    else:
        required = [
            agent / "mini-swe-agent.trajectory.json",
            agent / "trajectory.json",
        ]
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(
                f"Missing/empty native trajectory artifact: {path}"
            )
    if policy == "clm":
        final_messages = json.loads((agent / "trajectory.json").read_text())
        if not isinstance(final_messages, list) or not final_messages:
            raise ValueError(
                f"CLM retained trajectory is not a message list: {trial}"
            )
        for path in snapshots:
            messages = json.loads(path.read_text()).get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"CLM snapshot lacks actual messages: {path}")
    elif policy != "spell":
        mini = json.loads(
            (agent / "mini-swe-agent.trajectory.json").read_text()
        )
        atif = json.loads((agent / "trajectory.json").read_text())
        if (
            not isinstance(mini.get("messages"), list)
            or not mini["messages"]
            or not isinstance(atif.get("steps"), list)
            or not atif["steps"]
        ):
            raise ValueError(
                f"Native mini-swe/ATIF message or step payload missing: {trial}"
            )
    return required


def _grade_json(path: Path):
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(
                    f"Duplicate key in canonical native JSON: {path}"
                )
            value[key] = item
        return value

    return json.loads(path.read_text(), object_pairs_hook=unique_object)


def _canonical_score(value, benchmark: str, source: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        # Keep ValueError for the existing schema-validation API.
        raise ValueError(f"Invalid canonical native score: {source}")  # noqa: TRY004
    try:
        valid = math.isfinite(value) and 0 <= value <= 1
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"Invalid canonical native score: {source}")
    if benchmark == "terminal-bench" and value not in (0, 1):
        raise ValueError(f"TB canonical verifier score must be 0/1: {source}")
    return float(value)


def _reward_entry(rewards, benchmark: str, source: Path):
    if not isinstance(rewards, dict) or len(rewards) != 1:
        raise ValueError(f"Ambiguous native rewards: {source}")
    key, value = next(iter(rewards.items()))
    pointer = "/" + key.replace("~", "~0").replace("/", "~1")
    return _canonical_score(value, benchmark, source), pointer


def _original_score(trial: Path, result: dict, benchmark: str):
    """Crosscheck every explicit original reward; missing rewards stay gaps.

    Actor status, logs and pytest text never supply a score. Prefer existing
    verifier files when consistent, falling back only to Harbor's recorded
    verifier_result.rewards. The provenance path always names actual file bytes.
    """
    candidates = []
    text = trial / "verifier/reward.txt"
    if text.is_file():
        try:
            value = float(text.read_text().strip())
        except ValueError:
            raise ValueError(
                f"Invalid canonical native score: {text}"
            ) from None
        score = _canonical_score(value, benchmark, text)
        candidates.append((score, text, "harbor.verifier.reward.txt", None))
    reward_json = trial / "verifier/reward.json"
    if reward_json.is_file():
        score, pointer = _reward_entry(
            _grade_json(reward_json), benchmark, reward_json
        )
        candidates.append(
            (score, reward_json, "harbor.verifier.reward.json", pointer)
        )
    native = result.get("verifier_result")
    if native is not None and not isinstance(native, dict):
        raise ValueError(
            f"Invalid native verifier_result: {trial / "result.json"}"
        )
    rewards = native.get("rewards") if native is not None else None
    if rewards is not None:
        path = trial / "result.json"
        score, pointer = _reward_entry(rewards, benchmark, path)
        candidates.append(
            (
                score,
                path,
                "harbor.verifier_result.rewards",
                "/verifier_result/rewards" + pointer,
            )
        )
    if not candidates:
        return None, None, None, None
    if any(candidate[0] != candidates[0][0] for candidate in candidates[1:]):
        raise ValueError(f"Conflicting canonical native rewards: {trial}")
    return candidates[0]


def extract_native_results(
    jobs: Path,
    benchmark: str,
    policy: str,
    expected_ids=None,
    require_trajectories=True,
) -> list[dict]:
    """Extract one original verifier score per task.

    Legal scores survive actor exceptions. Actor exit and trajectory
    completeness
    are separate fields; absent scores are gaps, never synthesized zeroes.
    """
    rows = {}
    for path in sorted(Path(jobs).rglob("result.json")):
        trial = path.parent
        if not (trial / "agent").is_dir() or not (trial / "verifier").is_dir():
            continue
        result = _grade_json(path)
        if not isinstance(result, dict):
            # Keep ValueError for the existing schema-validation API.
            raise ValueError(f"Invalid native trial result: {path}")  # noqa: TRY004
        tid = trial_identity(trial, result)
        if tid in rows:
            raise ValueError(
                f"Multiple native attempts for {tid}; supply one "
                f"experiment only"
            )
        verifier = trial / "verifier"
        score, score_path, score_source, score_pointer = _original_score(
            trial, result, benchmark
        )
        artifacts = []
        artifact_error = None
        try:
            artifacts = trajectory_files(trial, policy)
        except ValueError as error:
            if require_trajectories:
                raise
            artifact_error = str(error)
        if benchmark == "qwenclawbench" and score is not None:
            for name in ("grading.json", "transcript.json"):
                file = verifier / name
                if not file.is_file() or not file.stat().st_size:
                    raise ValueError(
                        f"QC requires original official grading artifact: "
                        f"{file}"
                    )
                artifacts.append(file)
            grade_path = verifier / "grading.json"
            grade = _grade_json(grade_path)
            if not isinstance(grade, dict) or "score" not in grade:
                raise ValueError(
                    f"Missing original QC grading score: {grade_path}"
                )
            grade_score = _canonical_score(
                grade["score"], benchmark, grade_path
            )
            if abs(grade_score - score) > 0.000001:
                raise ValueError(f"QC grading.json/reward mismatch: {trial}")
        rows[tid] = {
            "task_id": tid,
            "score": score,
            "grade_complete": score is not None,
            "actor_exception": result.get("exception_info"),
            "trajectory_complete": artifact_error is None,
            "trajectory_error": artifact_error,
            "trial_path": str(trial.resolve()),
            "score_path": (
                str(score_path.resolve()) if score is not None else None
            ),
            "score_source": score_source,
            "score_pointer": score_pointer,
            "artifacts": [str(p.resolve()) for p in artifacts],
        }
    if expected_ids is not None and set(rows) != set(expected_ids):
        raise ValueError(
            "Native trial coverage does not match the experiment task set"
        )
    return [rows[key] for key in sorted(rows)]
