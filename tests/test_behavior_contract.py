"""Frozen algorithms and reviewed history protocols; checkout/sdist guards.

Historical algorithm expectations come from the external pre-edit capture at
commit b5ff0bbb5d4d29d37ed8a88a1611a35cfe6bdff8 and must not be refreshed from
the implementation under test. The separately reviewed whole-turn protocol
fixture records the explicitly authorized history-management change. Resource
paths are canonical and independent of the original package layout.
"""

import ast
import hashlib
import json
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from self_context.engine.proxy import native
from self_context.engine.proxy.settings import (
    ContextProfile,
    ContextSettings,
    NodeGuidance,
    use_settings,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path(__file__).with_name("fixtures") / "protocol_contract.json"
FIXTURE_BYTES = FIXTURE_PATH.read_bytes()
CONTRACT = json.loads(FIXTURE_BYTES)
# Frozen separately so accidental edits to the compact tables fail explicitly.
FIXTURE_SHA256 = (
    "6cecaf2f62012f81ee0ff61b89ed9f3634c3929cf19e876a4dbb4744e9b5588f"
)
HISTORY_BYTES = FIXTURE_PATH.with_name(
    "history_protocol_contract.json"
).read_bytes()
HISTORY_CONTRACT = json.loads(HISTORY_BYTES)
HISTORY_SHA256 = (
    "3636e52c8cbfce268c75ce57db368510c46c29036ec3d13528b659cb40fb2807"
)


class _CanonicalAST(ast.NodeTransformer):
    """Ignore only docstrings and the explicitly allowed namespace rebranding."""

    _old_namespace = "tree" + "flow"
    _new_namespace = "self_context.engine"

    def _namespace(self, value):
        if value == self._old_namespace or value.startswith(
            self._old_namespace + "."
        ):
            return self._new_namespace + value[len(self._old_namespace) :]
        return value

    def _body(self, node):
        self.generic_visit(node)
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)
        return node

    visit_Module = _body
    visit_FunctionDef = _body
    visit_AsyncFunctionDef = _body
    visit_ClassDef = _body

    def visit_ImportFrom(self, node):
        if node.module:
            node.module = self._namespace(node.module)
        return node

    def visit_alias(self, node):
        node.name = self._namespace(node.name)
        return node

    def visit_Constant(self, node):
        # One provenance label is an absolute dotted namespace, not a prompt.
        # Do not replace arbitrary substrings, regexes, or algorithm constants.
        if isinstance(node.value, str) and node.value.startswith(
            self._old_namespace + "."
        ):
            node.value = self._namespace(node.value)
        return node


def _ast_digest(source):
    tree = _CanonicalAST().visit(ast.parse(source))
    normalized = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def test_frozen_contract_integrity():
    assert len(FIXTURE_BYTES) <= 1_000_000
    # Git may convert the JSON's final newline on Windows. This normalization
    # applies to fixture transport ONLY, never to protocol text or regexes.
    assert (
        hashlib.sha256(FIXTURE_BYTES.replace(b"\r\n", b"\n")).hexdigest()
        == FIXTURE_SHA256
    )
    assert (
        hashlib.sha256(HISTORY_BYTES.replace(b"\r\n", b"\n")).hexdigest()
        == HISTORY_SHA256
    )
    assert HISTORY_CONTRACT["history_schema"] == "whole-turn-v1"
    assert len(HISTORY_CONTRACT["cases"]) == 3840
    assert CONTRACT["commit"] == "b5ff0bbb5d4d29d37ed8a88a1611a35cfe6bdff8"
    assert len(CONTRACT["protocol_variants"]) == 3840
    assert len(CONTRACT["outcomes"]) == 144
    assert len(CONTRACT["regex_literals"]) == 28
    assert len(CONTRACT["ast_sha256"]) == 10
    assert len(CONTRACT["flags"]) == 8
    assert {p.value for p in ContextProfile} == set(CONTRACT["profiles"])
    assert {g.value for g in NodeGuidance} == set(CONTRACT["guidance"])
    actual = [(p, g, mask) for p, g, mask, _ in CONTRACT["protocol_variants"]]
    expected = set(
        product(CONTRACT["profiles"], CONTRACT["guidance"], range(256))
    )
    assert len(set(actual)) == len(actual)
    assert set(actual) == expected
    outcomes = Counter(
        "error" if "error" in CONTRACT["outcomes"][index] else "sha256"
        for _, _, _, index in CONTRACT["protocol_variants"]
    )
    assert outcomes == {"sha256": 3072, "error": 768}


@pytest.mark.parametrize(
    "profile,guidance,mask,outcome_index",
    CONTRACT["protocol_variants"],
    ids=[
        f"{p}-{g}-{mask:02x}" for p, g, mask, _ in CONTRACT["protocol_variants"]
    ],
)
def test_protocol_history_management(profile, guidance, mask, outcome_index):
    flags = {
        ("fold_summary_notes" if name == "folded_result_notes" else name): bool(
            mask & (1 << bit)
        )
        for bit, name in enumerate(CONTRACT["flags"])
    }
    expected = CONTRACT["outcomes"][outcome_index]
    current = HISTORY_CONTRACT["cases"][f"{profile}/{guidance}/{mask}"]
    # Both settings construction and protocol invocation are inside the error
    # boundary: unsupported combinations must keep their original exact error.
    try:
        settings = replace(
            ContextSettings.for_profile(ContextProfile(profile)),
            node_guidance=NodeGuidance(guidance),
            **flags,
        )
        with use_settings(settings):
            text = native.protocol_text()
    except (ValueError, RuntimeError) as exc:
        # Compare exact class and message, not merely raises(ValueError).
        assert "error" in expected, f"Unexpected {type(exc).__name__}: {exc}"
        assert [type(exc).__name__, str(exc)] == expected["error"]
        assert {"error": [type(exc).__name__, str(exc)]} == current
        assert type(exc).__module__ == "builtins"
    else:
        assert "sha256" in expected, "Unsupported combination became supported"
        assert isinstance(text, str)
        assert {"sha256": hashlib.sha256(text.encode()).hexdigest()} == current
        if settings.folding_enabled:
            assert "(h_i, a_i, o_i)" in text
            assert "one assistant summary note" in text
            assert "400 characters" in text
            assert "retaining h_i" not in text
        else:
            assert 'op="fold"' not in text


def _regex_literals(tree):
    pairs = Counter()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "re"
            and node.args
        ):
            continue
        try:
            pattern = ast.literal_eval(node.args[0])
        except (ValueError, TypeError):
            continue
        if isinstance(pattern, str):
            pairs[node.func.attr, pattern] += 1
    return pairs


@pytest.mark.parametrize("scope", ["proxy", "parse.py", "graph.py"])
def test_original_parser_regex_literals(scope):
    engine = ROOT / "src/self_context/engine"
    paths = (
        sorted((engine / scope).glob("*.py"))
        if scope == "proxy"
        else [engine / scope]
    )
    assert paths, f"Missing source resources for {scope}"
    actual = Counter()
    functions = set()
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        actual.update(_regex_literals(tree))
        functions.update(
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
    expected = Counter()
    exemptions = []
    for row in CONTRACT["regex_literals"]:
        if row["scope"] != scope:
            continue
        # Authorized AppWorld removal ONLY: the dedicated Python fence and
        # markup stripping literals from parse_python_action. All other 26
        # original occurrences, including duplicates, remain mandatory.
        if (
            row.get("removed_with") == "parse_python_action"
            and "parse_python_action" not in functions
        ):
            exemptions.append((row["method"], row["pattern"]))
            continue
        expected[row["method"], row["pattern"]] += 1
    if exemptions:
        assert scope == "parse.py"
        assert set(exemptions) == {
            ("compile", r"```(?:python|py)?\s*\n(.*?)```"),
            ("sub", r"</?(?:operations|commit|node|add|edit|remove)\b[^>]*/?>"),
        }
        assert len(exemptions) == 2
    missing = expected - actual
    assert not missing, f"Original literal regex occurrences removed: {missing}"


@pytest.mark.parametrize("relative", sorted(CONTRACT["ast_sha256"]))
def test_original_algorithm_ast(relative):
    path = ROOT / relative
    assert path.is_file(), f"Missing checkout/sdist resource: {relative}"
    assert (
        _ast_digest(path.read_text(encoding="utf-8-sig"))
        == CONTRACT["ast_sha256"][relative]
    ), f"Algorithm changed beyond imports/docstrings: {relative}"
