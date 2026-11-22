"""Validate benchmark and method combinations in the experiment registry."""

import pytest

from self_context.experiments import (
    ABLATIONS,
    BENCHMARKS,
    METHODS,
    Experiment,
    matrix,
)


def test_main_matrix():
    runs = matrix("main")
    assert len(runs) == 162
    assert len({r.name for r in runs}) == len(runs)
    assert sum(BENCHMARKS[r.benchmark].tasks for r in runs) == 55026
    assert len(METHODS) == 9
    assert not any(r.method in ABLATIONS for r in runs)


def test_paper_ablation_matrix():
    runs = matrix("ablation")
    assert len(runs) == 36
    assert {r.model for r in runs} == {"qwen38"}
    assert {r.method for r in runs} == {"self-context", *ABLATIONS}


@pytest.mark.parametrize(
    "values",
    [
        ("other", "bcp", "vanilla", 0),
        ("qwen38", "other", "vanilla", 0),
        ("qwen38", "bcp", "other", 0),
        ("qwen38", "bcp", "vanilla", -1),
    ],
)
def test_reject_unknown_experiment(values):
    with pytest.raises(ValueError):
        Experiment(*values)


def test_distinct_seeds():
    with pytest.raises(ValueError):
        matrix("main", (0, 0))
