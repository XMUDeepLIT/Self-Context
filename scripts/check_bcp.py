#!/usr/bin/env python3
"""Check prepared BCP artifacts and recorded identities."""

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    """Check prepared BCP data and tokenizer artifacts locally."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        type=Path,
        default=root / "benchmarks/vendor/bcp/data/build",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help=(
            "local Qwen3-8B tokenizer directory, checked against recorded "
            "hashes"
        ),
    )
    parser.add_argument(
        "--scan-corpus",
        action="store_true",
        help="read all corpus records and check offsets",
    )
    parser.add_argument(
        "--trusted-index",
        action="store_true",
        help=(
            "load locally built pickle (never use with untrusted files) and "
            "compare document IDs"
        ),
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(root / "src"))
    # Keep help available before loading the prepared BCP checkout.
    # pylint: disable-next=import-outside-toplevel
    from self_context.data.bcp import (
        check_offsets,
        check_tasks,
        check_tokenizer,
        load_vendor,
        provenance,
        read_rows,
        sha256,
    )

    try:
        expected = provenance()["expected"]
        check_tasks(read_rows(args.build / "tasks830.jsonl"), expected)
        check_tokenizer(args.tokenizer)
        if (
            sha256(args.build / "corpus_offsets.json")
            != expected["corpus_offsets_sha256"]
        ):
            raise ValueError("Corpus offset table checksum mismatch")
        report = check_offsets(args.build, expected, args.scan_corpus)
        if not (args.build / "bm25.pkl").is_file():
            raise ValueError(
                "missing bm25.pkl; run prepare_bcp.py --stage index"
            )
        if args.trusted_index:
            index = load_vendor("bm25").BM25.load(args.build / "bm25.pkl")
            offsets = json.loads(
                (args.build / "corpus_offsets.json").read_text()
            )
            if (
                index.N != expected["documents"]
                or list(offsets) != index.docids
                or index.k1 != 0.9
                or index.b != 0.4
            ):
                raise ValueError(
                    "BM25 document IDs, count or parameters do not match "
                    "the dataset"
                )
        report.update(
            tasks=expected["tasks"],
            tokenizer="matched recorded Qwen3-8B files",
            index_loaded=args.trusted_index,
            scope="artifact checks only; no actor, judge, or benchmark run",
        )
        print(json.dumps(report, indent=2))
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(1, f"check failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
