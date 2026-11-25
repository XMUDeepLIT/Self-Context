"""Normalize BCP judge grades and native verifier results."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

from self_context.engine.judge_bcp import Judge

from .results import validate_grades


class AuthenticatedJudge(Judge):
    """Run the original judge with a supplied credential."""

    def __init__(self, base_url, model, cache_dir, api_key=None):
        """Configure the judge with its own credential."""
        super().__init__(base_url, model, str(cache_dir))
        self.client.api_key = api_key or os.environ.get(
            "JUDGE_API_KEY", "EMPTY"
        )


def source_record(path: Path, root: Path) -> dict:
    """Record a source-relative path and the original file digest."""
    return {
        "path": str(path.resolve().relative_to(root.resolve())),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


INFRA_ERRORS = {
    "abnormal",
    "upstream_unreachable",
    "infra_error",
    "infrastructure_failure",
}


def _infra(row):
    """Check whether the record explicitly reports an infrastructure failure."""
    return row.get("error") in INFRA_ERRORS or row.get("status") in INFRA_ERRORS


def read_episodes(path: Path, selection: Path | None = None) -> list[dict]:
    """Select unique outcomes from the original attempt stream.

    Repeated infrastructure gaps may precede a single real outcome. Two distinct
    non-infrastructure outcomes are never resolved by latest, score, or success.
    An explicit line map may identify byte-identical duplicate outcomes only.
    """
    grouped = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            grouped.setdefault(str(row["task_id"]), []).append((number, row))
    explicit = json.loads(selection.read_text()) if selection else {}
    selected = []
    for identity, attempts in grouped.items():
        outcomes = [
            (number, row) for number, row in attempts if not _infra(row)
        ]
        if not outcomes:
            raise ValueError(
                f"Episode {identity} has only infrastructure errors; not "
                f"a model grade"
            )
        if len(outcomes) > 1:
            chosen = explicit.get(identity)
            if not chosen or chosen.get("reason") != "identical-duplicate":
                raise ValueError(
                    f"Duplicate legitimate episode {identity}; explicit "
                    f"identical-duplicate selection required"
                )
            if any(row != outcomes[0][1] for _, row in outcomes[1:]):
                raise ValueError(
                    f"Distinct legitimate attempts for {identity}; cannot "
                    f"replace a model failure or select favorably"
                )
            candidates = [
                (number, row)
                for number, row in outcomes
                if number == chosen.get("line")
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Invalid canonical line selection for {identity}"
                )
            number, row = candidates[0]
            reason = "identical-duplicate"
        else:
            number, row = outcomes[0]
            reason = (
                "unique-outcome-after-infrastructure"
                if len(attempts) > 1
                else "single-attempt"
            )
        for field in ("question", "pred_answer"):
            if field not in row:
                raise ValueError(f"Episode {identity} is missing {field}")
        if row.get("gold_answer", row.get("answer")) is None:
            raise ValueError(
                f"Episode {identity} is missing its reference answer"
            )
        row = dict(row)
        row["_canonical_attempt"] = {
            "line": number,
            "reason": reason,
            "raw_lines": [n for n, _ in attempts],
        }
        selected.append(row)
    return selected


def grade_bcp(
    output: Path, episodes: Path, site, expected: int, judge=None
) -> list[dict]:
    """Validate BCP grades and separate actor and judge usage."""
    selection_path = output / "canonical_attempts.json"
    rows = read_episodes(
        episodes, selection_path if selection_path.is_file() else None
    )
    if len(rows) != expected:
        raise ValueError(
            f"Incomplete actor run: {len(rows)} of {expected} episodes"
        )
    judge = judge or AuthenticatedJudge(
        site.judge_base_url, site.judge_model, output / "judge-cache"
    )
    grades = []
    source = source_record(episodes, output)
    for row in rows:
        gold = row.get("gold_answer", row.get("answer"))
        score, raw = judge.grade(row["question"], row["pred_answer"], gold)
        if raw != "empty response" and not re.search(
            r"correct\s*:\s*(yes|no)\b", raw, re.IGNORECASE
        ):
            raise ValueError(
                f"Unparseable judge response for task {row["task_id"]}; "
                f"no score published"
            )
        grades.append(
            {
                "task_id": str(row["task_id"]),
                "score": score,
                "grade_source": "self_context.engine.judge_bcp.Judge.grade",
                "sources": [source],
                "judge_model": site.judge_model,
                "judge_response": raw,
                "canonical_attempt": row["_canonical_attempt"],
            }
        )
    validate_grades(grades, "bcp", expected)
    raw_rows = [
        json.loads(line)
        for line in episodes.read_text().splitlines()
        if line.strip()
    ]
    usage = {
        "actor": {
            "prompt_tokens": sum(
                row.get("prompt_tokens", 0) for row in raw_rows
            ),
            "completion_tokens": sum(
                row.get("completion_tokens", 0) for row in raw_rows
            ),
            "source": source,
            "attempts_charged": len(raw_rows),
            "per_attempt_usage": [
                {
                    "line": number,
                    "task_id": str(row["task_id"]),
                    "counters": {
                        key: value
                        for key, value in row.items()
                        if "token" in key
                        or key
                        in {
                            "calls",
                            "n_lm_calls",
                            "tool_calls",
                            "external_calls",
                            "free_ctx_turns",
                            "n_ctx_syncs_real",
                            "n_nudges",
                            "n_retry_on_limit",
                        }
                    },
                }
                for number, row in enumerate(raw_rows, 1)
            ],
        },
        "judge": {
            "prompt_tokens": judge.prompt_tokens,
            "completion_tokens": judge.completion_tokens,
            "source": "independent judge calls in this grading invocation",
            "cache_hits_charge_new_tokens": False,
        },
    }
    _publish(output, grades, usage)
    return grades


def _number(value, label):
    """Read a finite numeric grade from a benchmark result."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Missing or invalid {label}")
    return value


def extract_native_grades(
    output: Path,
    results: Path,
    benchmark: str,
    expected: int,
    *,
    policy=None,
    expected_ids=None,
    require_trajectories=False,
) -> list[dict]:
    """Read original native verifier artifacts."""
    if benchmark not in {"tb21", "qwenclaw"}:
        raise ValueError("Native extraction requires tb21 or qwenclaw")
    grades = []
    if policy is not None:
        # Load native extraction only for a prepared native benchmark.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.results import extract_native_results

        native = extract_native_results(
            results,
            "terminal-bench" if benchmark == "tb21" else "qwenclawbench",
            policy,
            expected_ids=expected_ids,
            require_trajectories=require_trajectories,
        )
        for row in native:
            if not row["grade_complete"]:
                raise ValueError(
                    f"Missing original verifier score for {row["task_id"]}"
                )
            trial = Path(row["trial_path"])
            sources = [
                source_record(Path(row["score_path"]), output),
                source_record(trial / "result.json", output),
            ]
            if benchmark == "qwenclaw":
                original = json.loads(
                    (trial / "verifier/grading.json").read_text()
                )
                if re.search(
                    r"grading failed|execution failed|judge.*error|api.*error",
                    str(original.get("notes") or ""),
                    re.IGNORECASE,
                ):
                    raise ValueError(
                        f"Native grading error for {row["task_id"]}"
                    )
                sources.append(
                    source_record(trial / "verifier/grading.json", output)
                )
            grades.append(
                {
                    "task_id": row["task_id"],
                    "score": row["score"],
                    "grade_source": "original Harbor task verifier",
                    "sources": sources,
                    "actor_exception": row["actor_exception"],
                    "trajectory_complete": row["trajectory_complete"],
                    "trajectory_sources": [
                        source_record(Path(p), output) for p in row["artifacts"]
                    ],
                }
            )
        validate_grades(grades, benchmark, expected)
        _publish(output, grades)
        return grades
    if benchmark == "tb21":
        for path in sorted(results.rglob("result.json")):
            row = json.loads(path.read_text())
            # Harbor job aggregates are not per-trial verifier outputs.
            if "verifier_result" not in row:
                continue
            verifier = row.get("verifier_result") or {}
            rewards = verifier.get("rewards") or {}
            score = _number(
                rewards.get("reward"), f"original verifier reward: {path}"
            )
            identity = row.get("task_id")
            task = row.get("task_name") or (
                identity.get("name") if isinstance(identity, dict) else identity
            )
            if not task:
                raise ValueError(f"Missing original task identity: {path}")
            grades.append(
                {
                    "task_id": str(task),
                    "score": score,
                    "grade_source": "harbor.verifier_result.rewards.reward",
                    "sources": [source_record(path, output)],
                }
            )
    else:
        for path in sorted(results.rglob("grading.json")):
            row = json.loads(path.read_text())
            notes = str(row.get("notes") or "")
            if re.search(
                r"grading failed|execution failed|judge.*error|api.*error",
                notes,
                re.IGNORECASE,
            ):
                raise ValueError(
                    f"Native grading error, not a zero score: {path}"
                )
            if not row.get("grading_type") or not row.get("task_id"):
                raise ValueError(
                    f"Incomplete original grading artifact: {path}"
                )
            score = _number(row.get("score"), f"QC score: {path}")
            maximum = _number(row.get("max_score"), f"QC max_score: {path}")
            if maximum <= 0:
                raise ValueError(f"Invalid QC score denominator: {path}")
            grades.append(
                {
                    "task_id": str(row["task_id"]),
                    "score": score / maximum,
                    "grade_source": "qwenclawbench.original.grade_task",
                    "grading_type": row["grading_type"],
                    "sources": [source_record(path, output)],
                }
            )
    if expected_ids is not None and {row["task_id"] for row in grades} != set(
        expected_ids
    ):
        raise ValueError("Native grade identities do not match selected tasks")
    if require_trajectories and benchmark == "qwenclaw":
        for row in grades:
            grade_path = output / row["sources"][0]["path"]
            transcript = grade_path.parent / "transcript.json"
            if not transcript.is_file() or not transcript.stat().st_size:
                raise ValueError(
                    f"Missing original QC transcript: {transcript}"
                )
    validate_grades(grades, benchmark, expected)
    _publish(output, grades)
    return grades


def _publish(output, grades, usage=None):
    """Write extracted canonical grades to the requested output file."""
    if (output / "grades.json").exists():
        raise FileExistsError("Refusing to overwrite grades.json")
    if usage is not None:
        with (output / "usage.json").open("x") as handle:
            json.dump(usage, handle, indent=2)
            handle.write("\n")
    with (output / "grades.json").open("x") as handle:
        json.dump(grades, handle, indent=2)
        handle.write("\n")
