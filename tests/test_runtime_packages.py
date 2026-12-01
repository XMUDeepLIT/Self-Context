"""Installed-client imports retain each adapter's adjacent runtime resources."""

import importlib
from pathlib import Path

import pytest

from self_context.resources import resource_root


@pytest.mark.parametrize(
    ("module_name", "relative_path"),
    [
        ("harnesses.native.results", "benchmarks/harnesses/native/results.py"),
        ("harnesses.native.assets", "benchmarks/harnesses/native/assets.py"),
        ("harnesses.bcp_clm", "benchmarks/harnesses/bcp_clm.py"),
        ("baselines.clm.skills", "benchmarks/baselines/clm/skills.py"),
    ],
)
def test_runtime_modules_are_importable_with_their_resources(
    module_name, relative_path
):
    module = importlib.import_module(module_name)
    assert Path(module.__file__).resolve() == resource_root() / relative_path
