#!/usr/bin/env python3
"""Prepare BCP data from explicit local downloads."""

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    """Prepare the selected local BCP data stage."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "benchmarks/vendor/bcp/data",
        help="contains bcp_queries/data and bcp_corpus/data; output is build/",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "queries", "corpus", "tasks", "index"),
        default="all",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="explicitly allow overwriting stage outputs",
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(root / "src"))
    # Keep help available before loading the prepared BCP checkout.
    # pylint: disable-next=import-outside-toplevel
    from self_context.data.bcp import (
        check_tasks,
        load_vendor,
        make_tasks,
        provenance,
        read_rows,
        validate_shards,
    )

    data = args.data_dir.resolve()
    build = data / "build"
    stages = (
        ("queries", "corpus", "tasks", "index")
        if args.stage == "all"
        else (args.stage,)
    )
    outputs = {
        "queries": ["queries.jsonl"],
        "corpus": ["corpus.jsonl", "corpus_offsets.json"],
        "tasks": ["tasks830.jsonl"],
        "index": ["bm25.pkl"],
    }
    try:
        for stage in stages:
            for name in outputs[stage]:
                if (build / name).exists() and not args.force:
                    raise ValueError(
                        f"output already exists: {name}; use --force to replace"
                    )
        for stage, name in (
            ("queries", "bcp_queries"),
            ("corpus", "bcp_corpus"),
        ):
            if stage in stages:
                validate_shards(data, name)
        if (
            "index" in stages
            and "corpus" not in stages
            and not (build / "corpus.jsonl").is_file()
        ):
            raise ValueError("index requires build/corpus.jsonl")
        if (
            "tasks" in stages
            and "queries" not in stages
            and not (build / "queries.jsonl").is_file()
        ):
            raise ValueError("tasks requires build/queries.jsonl")
        build.mkdir(parents=True, exist_ok=True)
        for stage in stages:
            if stage in ("queries", "corpus"):
                module = load_vendor("build_bcp")
                module.DATA, module.OUT = str(data), str(build)
                getattr(module, "build_" + stage)()
            elif stage == "tasks":
                rows = make_tasks(read_rows(build / "queries.jsonl"))
                check_tasks(rows, provenance()["expected"])
                with (build / "tasks830.jsonl").open(
                    "w", encoding="utf-8"
                ) as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            else:
                load_vendor("bm25").BM25.build(
                    str(build / "corpus.jsonl"), str(build / "bm25.pkl")
                )
            print(f"prepared {stage}")
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(1, f"preparation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
