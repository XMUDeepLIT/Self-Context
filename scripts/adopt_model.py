#!/usr/bin/env python3
"""Register existing checkpoints using upstream file hashes."""

import argparse
import json
import sys
from pathlib import Path

from download_models import METADATA, fetch_upstream
from validate_model import file_record, inspect_metadata, models, safe_name


def adopt_existing(key, model_dir, dry_run=False, manifest_output=None):
    """Validate existing weights without copying them."""
    model = models()[key]
    directory = Path(model_dir)
    manifest_path = (
        Path(manifest_output)
        if manifest_output is not None
        else directory / "download_manifest.json"
    )
    plan = {
        **model,
        "target": str(directory),
        "manifest_output": str(manifest_path),
        "operation": (
            "Fetch pinned upstream metadata; hash every "
            "checkpoint/tokenizer file; create manifest exclusively "
            "after verification."
        ),
        "cost": (
            "Expensive: reads all checkpoint bytes; no tensor "
            "deserialization. Stop concurrent writers first."
        ),
    }
    if dry_run:
        print(json.dumps({"dry_run": True, **plan}, indent=2))
        return plan
    if not directory.is_dir():
        raise ValueError("Existing model directory is required")
    if manifest_path.exists() or manifest_path.is_symlink():
        raise FileExistsError(
            "Refusing an existing manifest output: " + str(manifest_path)
        )
    if not manifest_path.parent.is_dir():
        raise ValueError("Manifest output parent directory must already exist")
    if manifest_path.resolve().parent == directory.resolve() and (
        manifest_path.name in METADATA
        or manifest_path.name.endswith(".safetensors")
    ):
        raise ValueError("Manifest output cannot be a checkpoint asset path")
    print(
        (
            "Fetching pinned upstream metadata, then reading and hashing ALL "
            "checkpoint bytes. No weights will be modified."
        ),
        file=sys.stderr,
    )
    try:
        upstream = fetch_upstream(model)
    # Report optional metadata validation failures without copying weights.
    except Exception as exc:  # noqa: BLE001
        # HTTP exceptions may embed URLs/credentials; do not expose their text.
        raise ValueError(
            f"Pinned upstream metadata fetch failed "
            f"({type(exc).__name__}); check Hub access and dependencies"
        ) from None
    if manifest_path.resolve() in {
        (directory / name).resolve() for name in upstream
    }:
        raise ValueError(
            "Manifest output cannot be an upstream checkpoint asset path"
        )
    # A Git blob ID on an LFS entry identifies its pointer, not tensor content.
    unavailable = []
    for name, metadata in upstream.items():
        safe_name(name)
        lfs = metadata.get("lfs")
        digest = lfs.get("sha256") if lfs else metadata.get("blob_id")
        length = 64 if lfs else 40
        if (
            not isinstance(digest, str)
            or len(digest) != length
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            unavailable.append(name)
    if unavailable:
        raise ValueError(
            (
                "Upstream content verification unavailable; refusing "
                "adoption (sizes/local hashes are insufficient): "
            )
            + ", ".join(sorted(unavailable))
        )
    shards = inspect_metadata(directory, upstream, metadata_only=False)
    if not set(shards).issubset(upstream):
        raise ValueError("Indexed shards absent from pinned upstream metadata")
    extra = (
        {p.name for p in directory.glob("*.safetensors")}
        | {name for name in METADATA if (directory / name).exists()}
    ) - set(upstream)
    if extra:
        raise ValueError(
            "Unexpected local checkpoint files: " + ", ".join(sorted(extra))
        )
    records = {}
    snapshots = {}
    for name in sorted(upstream):
        path = directory / name
        if path.resolve().parent != directory.resolve() or not path.is_file():
            raise ValueError(
                "Missing or nonlocal upstream checkpoint file: " + name
            )
        stat = path.stat()
        snapshots[name] = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        records[name] = file_record(path, upstream[name])
        if not {"lfs-sha256", "git-blob-sha1"}.intersection(
            records[name]["upstream_checks"]
        ):
            raise ValueError(
                "Upstream content verification unavailable: " + name
            )
    # Detect ordinary concurrent changes during the long hashing pass. The
    # caller
    # must still prevent writers; this is not a filesystem snapshot or a lock.
    for name, before in snapshots.items():
        stat = (directory / name).stat()
        if before != (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        ):
            raise ValueError("Checkpoint changed during verification: " + name)
    manifest = {
        "schema_version": 1,
        "repo_id": model["repo_id"],
        "revision": model["revision"],
        "metadata_only": False,
        "upstream_files": upstream,
        "files": records,
        "origin": "existing-checkpoint-adoption",
        "verification": (
            "All selected files compared against pinned upstream content "
            "hashes; local hashes are integrity records only."
        ),
    }
    with manifest_path.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                "adopted": True,
                "repo_id": model["repo_id"],
                "revision": model["revision"],
                "manifest_output": str(manifest_path),
                "files_content_verified": len(records),
                "unavailable_content_verification": [],
            },
            indent=2,
        )
    )
    return manifest


def main():
    """Validate and register existing local model weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(models()))
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help=(
            "Existing FP8 checkpoint directory; use --manifest-output "
            "outside it for read-only weights"
        ),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help=(
            "Exclusive new manifest path; default: "
            "MODEL_DIR/download_manifest.json; parent must exist"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Print expensive verification plan without network, checkpoint "
            "reads/hashing, or writes"
        ),
    )
    args = parser.parse_args()
    try:
        adopt_existing(
            args.model, args.model_dir, args.dry_run, args.manifest_output
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Adoption failed: {exc}\n")
    # Report optional metadata validation failures without copying weights.
    # Publish an adoption failure without changing the model files.
    # pylint: disable-next=broad-exception-caught
    except Exception as exc:  # noqa: BLE001
        # Hub exceptions can contain request details. Do not echo URLs, headers,
        # credentials, or response bodies into logs.
        parser.exit(
            1,
            (
                f"Adoption failed ({type(exc).__name__}); check Hub access "
                f"and installed dependencies.\n"
            ),
        )


if __name__ == "__main__":
    main()
