#!/usr/bin/env python3
"""Download official Qwen FP8 weights to new directories."""

import argparse
import json
import shutil
from pathlib import Path

from validate_model import file_record, inspect_metadata, models, safe_name

METADATA = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
}
REQUIRED = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
}


def fetch_upstream(model):
    # Lazy: --help and --dry-run work without huggingface_hub or torch.
    """Download an official upstream file to the selected local destination."""
    # The download SDK is optional for metadata-only CLI usage.
    # pylint: disable-next=import-outside-toplevel
    from huggingface_hub import HfApi

    info = HfApi().model_info(
        model["repo_id"], revision=model["revision"], files_metadata=True
    )
    if info.sha != model["revision"] or info.id != model["repo_id"]:
        raise ValueError("Upstream repository/revision does not match pin")
    files = {}
    for sibling in info.siblings:
        name = sibling.rfilename
        if name not in METADATA and not name.endswith(".safetensors"):
            continue
        safe_name(name)
        if "/" in name or name in files:
            raise ValueError(
                "Unexpected or duplicate checkpoint filename: " + name
            )
        lfs = sibling.lfs
        if lfs is not None:
            lfs = {"sha256": lfs.sha256, "size": lfs.size}
        files[name] = {
            "size": sibling.size,
            "blob_id": sibling.blob_id,
            "lfs": lfs,
        }
    if not REQUIRED.issubset(files):
        raise ValueError(
            "Upstream repository lacks required checkpoint metadata"
        )
    return files


def download_one(key, output_dir, metadata_only=False, dry_run=False):
    """Download and validate the selected model's official files."""
    model = models()[key]
    target = Path(output_dir) / model["directory"]
    plan = {**model, "target": str(target), "metadata_only": metadata_only}
    if target.exists() or target.is_symlink():
        raise FileExistsError(
            f"Refusing existing destination: {target}. Use a new output "
            f"root; no resume/overwrite."
        )
    if dry_run:
        print(json.dumps({"dry_run": True, **plan}, indent=2))
        return plan
    upstream = fetch_upstream(model)
    selected = sorted(n for n in upstream if n in METADATA)
    weights = sorted(n for n in upstream if n.endswith(".safetensors"))
    # The download SDK is optional for metadata-only CLI usage.
    # pylint: disable-next=import-outside-toplevel
    from huggingface_hub import hf_hub_download

    target.mkdir(parents=True, exist_ok=False)
    records = {}
    # No completion manifest is written on failure. Keep partial data for
    # diagnosis.
    for name in selected:
        cached = hf_hub_download(
            repo_id=model["repo_id"], revision=model["revision"], filename=name
        )
        with Path(cached).open("rb") as src, (target / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
        records[name] = file_record(target / name, upstream[name])
    # Reject malformed metadata before any weight transfer.
    inspect_metadata(target, upstream, metadata_only=True)
    if not metadata_only:
        for name in weights:
            cached = hf_hub_download(
                repo_id=model["repo_id"],
                revision=model["revision"],
                filename=name,
            )
            with (
                Path(cached).open("rb") as src,
                (target / name).open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            records[name] = file_record(target / name, upstream[name])
    inspect_metadata(target, upstream, metadata_only)
    manifest = {
        "schema_version": 1,
        "repo_id": model["repo_id"],
        "revision": model["revision"],
        "metadata_only": metadata_only,
        "upstream_files": upstream,
        "files": records,
        "verification": (
            "upstream_checks identify size/content comparisons; "
            "local_sha256 alone is not upstream content verification"
        ),
    }
    with (target / "download_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(json.dumps({"download_complete": True, **plan}, indent=2))
    return manifest


def main():
    """Download selected official model files to explicit local storage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(*models(), "all"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help=(
            "Download metadata/tokenizer only, not weights; cannot serve "
            "this output"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan without imports, network or writes",
    )
    args = parser.parse_args()
    keys = list(models()) if args.model == "all" else [args.model]
    try:
        # Preflight every destination before starting an all-model download.
        for key in keys:
            path = args.output_dir / models()[key]["directory"]
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing existing destination: {path}")
        for key in keys:
            download_one(key, args.output_dir, args.metadata_only, args.dry_run)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Download failed: {exc}\n")


if __name__ == "__main__":
    main()
