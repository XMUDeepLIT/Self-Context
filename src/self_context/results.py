"""Validate per-task grades and aggregate complete fresh runs."""

import json
import math
from collections import defaultdict
from pathlib import Path

from .engine.proxy.native_history import HISTORY_SCHEMA
from .experiments import BENCHMARKS


def validate_grades(
    rows: list[dict], benchmark: str, expected: int | None = None
) -> dict:
    """Require one canonical score for each selected task."""
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    expected = BENCHMARKS[benchmark].tasks if expected is None else expected
    seen = set()
    total = 0.0
    for row in rows:
        identity = str(row["task_id"])
        if identity in seen:
            raise ValueError(f"Duplicate task grade: {identity}")
        seen.add(identity)
        score = row.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            # Keep ValueError for the existing schema-validation API.
            raise ValueError(f"Missing numeric grade for task {identity}")  # noqa: TRY004
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid grade for task {identity}")
        if benchmark != "qwenclaw" and score not in (0, 1):
            raise ValueError(f"Nonbinary grade for {benchmark} task {identity}")
        if not row.get("grade_source"):
            raise ValueError(f"Missing grade provenance for task {identity}")
        total += score
    if len(rows) != expected or expected <= 0:
        raise ValueError(
            f"Incomplete run: {len(rows)} of {expected} task grades"
        )
    return {
        "benchmark": benchmark,
        "tasks": expected,
        "mean_score": total / expected,
    }


def aggregate(paths: list[Path]) -> list[dict]:
    """Report all supplied complete runs without selecting seeds."""
    grouped = defaultdict(list)
    identities = set()
    for path in paths:
        manifest = json.loads((path / "run.json").read_text())
        if manifest.get("history_schema") != HISTORY_SCHEMA:
            raise ValueError(
                f"Incompatible history runtime/schema in aggregate: {path}"
            )
        if manifest.get("status") != "completed":
            raise ValueError(
                f"Only completed runs can enter the aggregate: {path}"
            )
        if manifest.get("smoke"):
            raise ValueError(
                f"Smoke run cannot enter the paper aggregate: {path}"
            )
        identity = tuple(
            manifest[key] for key in ("model", "benchmark", "method", "seed")
        )
        if identity in identities:
            raise ValueError(f"Duplicate experiment identity: {identity}")
        identities.add(identity)
        grades = json.loads((path / "grades.json").read_text())
        result = validate_grades(grades, manifest["benchmark"])
        grouped[identity[:3]].append({"seed": identity[3], **result})
    results = []
    for (model, benchmark, method), runs in sorted(grouped.items()):
        values = [run["mean_score"] for run in runs]
        mean = sum(values) / len(values)
        std = (
            (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            if len(values) > 1
            else None
        )
        results.append(
            {
                "model": model,
                "benchmark": benchmark,
                "method": method,
                "runs": sorted(runs, key=lambda r: r["seed"]),
                "mean": mean,
                "sample_std": std,
            }
        )
    return results
