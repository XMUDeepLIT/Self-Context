"""Keep virtual-environment interpreter paths intact in native commands."""

import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "source",
    [
        "benchmarks/harnesses/native/launch.py",
        "benchmarks/harnesses/bcp_clm.py",
    ],
)
def test_native_command_preserves_venv_interpreter_path(tmp_path, source):
    interpreter = tmp_path / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    target = tmp_path / "base-python"
    target.write_text("")
    interpreter.symlink_to(target)
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / source).read_text())
    expressions = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "argv_prefix":
                    expressions.append(value.elts[0])
    assert len(expressions) == 1
    result = eval(
        compile(ast.Expression(expressions[0]), source, "eval"),
        {"Path": Path, "harbor_python": interpreter},
    )
    assert result == str(interpreter.absolute())
    assert result != str(interpreter.resolve())
