"""Model suffix spellings resolve to the canonical context mode."""

import pytest

from self_context.engine.proxy.ptypes import MODES, pick_mode


@pytest.mark.parametrize("suffix", ["self-context", "self_context"])
def test_context_model_suffix_is_canonical_and_overrides_header(suffix):
    assert pick_mode(f"actor+{suffix}", "passthrough", "flat_xml") == (
        "actor",
        "self_context",
    )


@pytest.mark.parametrize("mode", MODES)
def test_canonical_header_overrides_canonical_default(mode):
    assert pick_mode("actor", f" {mode} ", "flat_xml") == ("actor", mode)


@pytest.mark.parametrize("mode", MODES)
def test_canonical_default_without_header_or_suffix(mode):
    assert pick_mode("actor", None, mode) == ("actor", mode)


def test_hyphenated_spelling_is_a_model_suffix_not_a_header_alias():
    assert pick_mode("actor", "self-context", "flat_xml") == (
        "actor",
        "flat_xml",
    )


def test_unknown_suffix_and_header_preserve_canonical_fallback():
    assert pick_mode("actor+unsupported", "unsupported", "flat_xml") == (
        "actor",
        "flat_xml",
    )
    assert pick_mode("actor", None, "unsupported") == (
        "actor",
        "self_context",
    )
