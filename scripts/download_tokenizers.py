#!/usr/bin/env python3
"""Download or verify pinned auxiliary tokenizer assets, never model weights."""

import argparse
import json
import shutil
from pathlib import Path

from validate_model import ROOT, file_record, safe_name

# Deliberately closed list: no wildcard downloads, tensor files, or actor
# aliases.
FILES = frozenset(
    {
        "LICENSE",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    }
)
KEYS = frozenset({"retrieval", "folding_bookkeeping"})


def tokenizers():
    """Read and validate the two supported auxiliary tokenizer roles."""
    entries = json.loads(
        (ROOT / "benchmarks/configs/tokenizers.json").read_text()
    )["tokenizers"]
    if set(entries) != KEYS:
        raise ValueError("Expected exactly the two auxiliary tokenizer roles")
    for entry in entries.values():
        safe_name(entry["directory"])
        if len(entry["files"]) != len(FILES) or set(entry["files"]) != FILES:
            raise ValueError(
                "Only the seven selected tokenizer/metadata files are allowed"
            )
    return entries


def recorded_upstream(key):
    """Read the selected tokenizer snapshot metadata and its file digests."""
    record = json.loads(
        (ROOT / "benchmarks/configs/provenance/aux_tokenizers.json").read_text()
    )["tokenizers"][key]
    entry = tokenizers()[key]
    if (
        record["repo_id"] != entry["repo_id"]
        or record["verified_reference_revision"] != entry["revision"]
        or set(record["upstream_files"]) != FILES
    ):
        raise ValueError("Auxiliary provenance does not match configuration")
    return record["upstream_files"]


def fetch_upstream(entry):
    # Lazy imports: help, dry-run and offline verification need only stdlib.
    """Fetch one tokenizer file from its configured upstream source."""
    # The download SDK is optional until files are requested.
    # pylint: disable-next=import-outside-toplevel
    from huggingface_hub import HfApi

    info = HfApi().model_info(
        entry["repo_id"], revision=entry["revision"], files_metadata=True
    )
    if info.sha != entry["revision"] or info.id != entry["repo_id"]:
        raise ValueError(
            "Official repository/revision does not match auxiliary pin"
        )
    files = {}
    for sibling in info.siblings:
        name = sibling.rfilename
        if name not in FILES:
            continue
        safe_name(name)
        if name in files:
            raise ValueError("Duplicate upstream tokenizer filename")
        lfs = sibling.lfs
        files[name] = {
            "size": sibling.size,
            "blob_id": sibling.blob_id,
            "lfs": {"sha256": lfs.sha256, "size": lfs.size} if lfs else None,
        }
    if set(files) != FILES:
        raise ValueError("Official snapshot lacks selected tokenizer files")
    return files


def verify_directory(key, directory):
    """Verify local tokenizer files against their official snapshot metadata."""
    directory = Path(directory)
    records = {}
    for name, expected in recorded_upstream(key).items():
        records[name] = file_record(directory / name, expected)
        if not any(
            check in records[name]["upstream_checks"]
            for check in ("git-blob-sha1", "lfs-sha256")
        ):
            raise ValueError("Missing upstream content digest: " + name)
    # Template is embedded in tokenizer_config, not a separate file at these
    # pins.
    config = json.loads((directory / "tokenizer_config.json").read_text())
    if (
        not isinstance(config.get("chat_template"), str)
        or not config["chat_template"]
    ):
        raise ValueError("Missing embedded chat template")
    return {
        "schema_version": 1,
        "auxiliary_tokenizer": key,
        "repo_id": tokenizers()[key]["repo_id"],
        "revision": tokenizers()[key]["revision"],
        "files": records,
        "files_checked": len(records),
        "bytes_checked": sum(record["size"] for record in records.values()),
        "scope": "tokenizer assets",
    }


def download_one(key, output_dir, dry_run=False):
    """Prepare the selected model's tokenizer directory."""
    entry = tokenizers()[key]
    target = Path(output_dir) / entry["directory"]
    if target.exists() or target.is_symlink():
        raise FileExistsError(
            f"Refusing existing destination: {target}; choose a new output root"
        )
    if dry_run:
        return {"dry_run": True, **entry, "target": str(target)}
    if fetch_upstream(entry) != recorded_upstream(key):
        raise ValueError(
            "Official metadata differs from recorded immutable tokenizer "
            "provenance"
        )
    # The download SDK is optional until files are requested.
    # pylint: disable-next=import-outside-toplevel
    from huggingface_hub import hf_hub_download

    target.mkdir(parents=True, exist_ok=False)
    # Failure leaves partial files, never a completion manifest. No
    # resume/overwrite.
    for name in entry["files"]:
        cached = hf_hub_download(
            repo_id=entry["repo_id"], revision=entry["revision"], filename=name
        )
        with Path(cached).open("rb") as src, (target / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
        file_record(target / name, recorded_upstream(key)[name])
    manifest = verify_directory(key, target)
    with (target / "tokenizer_manifest.json").open(
        "x", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return manifest


def main(argv=None):
    """Download and validate the configured tokenizer artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer", required=True, choices=(*sorted(KEYS), "all")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("aux-tokenizers")
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No network, imports of Hub, or writes",
    )
    parser.add_argument(
        "--verify-dir",
        type=Path,
        help=(
            "Read-only offline verification of one existing tokenizer "
            "directory"
        ),
    )
    args = parser.parse_args(argv)
    if args.verify_dir and (args.tokenizer == "all" or args.dry_run):
        parser.error(
            "--verify-dir requires one tokenizer and cannot combine with "
            "--dry-run"
        )
    try:
        if args.verify_dir:
            print(
                json.dumps(
                    verify_directory(args.tokenizer, args.verify_dir), indent=2
                )
            )
            return 0
        keys = sorted(KEYS) if args.tokenizer == "all" else [args.tokenizer]
        # Preflight all targets before starting any transfer.
        for key in keys:
            target = args.output_dir / tokenizers()[key]["directory"]
            if target.exists() or target.is_symlink():
                raise FileExistsError(
                    f"Refusing existing destination: {target}"
                )
        for key in keys:
            print(
                json.dumps(
                    download_one(key, args.output_dir, args.dry_run), indent=2
                )
            )
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"Auxiliary tokenizer operation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
