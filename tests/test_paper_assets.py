"""Paper images, numeric snapshots and homepage claims must stay consistent."""

import hashlib
import json
import re
import struct

import pytest

from self_context.resources import resource_root

ROOT = resource_root()
ASSETS = ROOT / "assets/paper"
RESULTS = json.loads((ASSETS / "results.json").read_text(encoding="utf-8"))
PROVENANCE = json.loads(
    (ASSETS / "provenance.json").read_text(encoding="utf-8")
)


def _row_values(row):
    values = []
    for benchmark in ("bcp", "tb21", "qwenclaw"):
        metric = row[benchmark]
        values.extend((metric["score"], metric["std"], metric["turns"]))
    return [*values, row["macro"]["score"], row["macro"]["turns"]]


@pytest.mark.parametrize(
    ("table", "source", "rows"),
    [
        ("main_results", "table/1_main_results.tex", 18),
        ("ablations", "table/2_ablation_study.tex", 4),
    ],
)
def test_numeric_snapshot_matches_all_original_latex_rows(table, source, rows):
    metadata = RESULTS["source_tables"][source]
    data = (ASSETS / metadata["snapshot"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == metadata["sha256"]
    numeric = []
    for line in data.decode("utf-8").splitlines():
        if line.lstrip().startswith("%"):
            continue
        cells = line.split("&")
        if len(cells) != 9:
            continue
        values = [
            float(value)
            for cell in cells[1:]
            for value in re.findall(r"\d+(?:\.\d+)?", cell)
        ]
        if len(values) == 11:
            numeric.append(values)
    assert len(numeric) == rows
    assert numeric == [_row_values(row) for row in RESULTS[table]]


def test_reported_scope_and_method_cohorts_are_complete():
    assert RESULTS["repetitions"] == 3
    assert RESULTS["score_unit"] == "percent"
    assert RESULTS["manuscript_commit"] == PROVENANCE["manuscript_commit"]
    methods = {
        "vanilla",
        "mem1",
        "spell",
        "sla",
        "self-compacting",
        "context-folding",
        "clm",
        "acm",
        "self-context",
    }
    for model in ("qwen36", "qwen38"):
        rows = [r for r in RESULTS["main_results"] if r["model"] == model]
        assert len(rows) == 9
        assert {r["method"] for r in rows} == methods
        ours = next(r for r in rows if r["method"] == "self-context")
        assert ours["macro"]["score"] == max(r["macro"]["score"] for r in rows)
    assert {r["method"] for r in RESULTS["ablations"]} == {
        "self-context",
        "graph-only",
        "fold-only",
        "flat-xml",
    }


@pytest.mark.parametrize("model", ["qwen36", "qwen38"])
def test_gains_are_points_and_turn_reductions_are_relative_percent(model):
    rows = [r for r in RESULTS["main_results"] if r["model"] == model]
    base = next(r for r in rows if r["method"] == "vanilla")
    ours = next(r for r in rows if r["method"] == "self-context")
    comparison = RESULTS["comparisons"][model]
    assert comparison["reference"] == "Vanilla Harness"
    for benchmark in ("bcp", "tb21", "qwenclaw", "macro"):
        expected = round(ours[benchmark]["score"] - base[benchmark]["score"], 1)
        assert comparison["score_gain_percentage_points"][benchmark] == expected
        turns = round(
            100
            * (base[benchmark]["turns"] - ours[benchmark]["turns"])
            / base[benchmark]["turns"],
            1,
        )
        assert comparison["turn_reduction_percent"][benchmark] == turns
    # Do not turn the higher browsing-turn count into an efficiency claim.
    assert comparison["turn_reduction_percent"]["bcp"] < 0


def test_images_are_readable_paper_exports_with_recorded_hashes():
    assert PROVENANCE["dpi"] == 288
    assert set(PROVENANCE["images"]) == {
        "intro.png",
        "method.png",
        "main_results.png",
        "ablations.png",
        "cumulative_success.png",
    }
    for filename, metadata in PROVENANCE["images"].items():
        data = (ASSETS / filename).read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert hashlib.sha256(data).hexdigest() == metadata["sha256"]
        width, height = struct.unpack(">II", data[16:24])
        assert width >= 1500 and height >= 400
        assert len(data) < 5_000_000
        assert len(metadata["source_sha256"]) == 64
    for filename in ("main_results.png", "ablations.png"):
        source = PROVENANCE["images"][filename]["source_path"]
        assert PROVENANCE["images"][filename]["source_sha256"] == (
            RESULTS["source_tables"][source]["sha256"]
        )
    assert not (ROOT / "assets/overview.svg").exists()


def test_homepage_highlights_match_the_reported_paper_values():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "assets/overview.svg" not in text
    for label, values in (
        ("Qwen3.6-27B", (47.8, 51.4, 3.6)),
        ("Qwen3.8-27B", (64.1, 69.8, 5.7)),
    ):
        base, ours, gain = values
        assert (
            f"| {label} | {base:.1f}% | **{ours:.1f}%** | **+{gain:.1f} pp** |"
        ) in text
    assert "31.8% fewer" in text and "25.1% fewer" in text
    assert "percentage points relative to Vanilla Harness" in text
    for filename in PROVENANCE["images"]:
        assert f"assets/paper/{filename}" in text


def test_paper_asset_documentation_links_resolve():
    for name in ("assets/paper/README.md", "docs/paper-results.md"):
        document = ROOT / name
        for target in re.findall(
            r"\[[^\]]*\]\(([^\s)]+)\)",
            document.read_text(encoding="utf-8"),
        ):
            if target.startswith(("https:", "http:", "#")):
                continue
            path = (document.parent / target.split("#", 1)[0]).resolve()
            assert path.is_relative_to(ROOT)
            assert path.is_file(), (name, target)
