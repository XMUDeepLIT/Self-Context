#!/usr/bin/env python3
"""Offline checkpoint validation; imports only the standard library."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def models():
    """Load the official model inventory used for local validation."""
    return json.loads((ROOT / "benchmarks/configs/models.json").read_text())[
        "models"
    ]


def safe_name(name):
    """Reject unsafe model directory names."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Invalid repository filename")
    p = PurePosixPath(name)
    if (
        p.is_absolute()
        or ".." in p.parts
        or str(p) != name
        or name.startswith(".")
    ):
        raise ValueError("Unsafe repository filename: " + name)
    return name


def read_json(path):
    """Read a local JSON metadata file."""
    with Path(path).open(encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        # Keep ValueError for the existing schema-validation API.
        raise ValueError(f"Expected JSON object: {path}")  # noqa: TRY004
    return value


def inspect_metadata(directory, upstream_names=None, metadata_only=False):
    """Validate architecture, tokenizer, and generation metadata."""
    directory = Path(directory)
    config = read_json(directory / "config.json")
    quantization = config.get("quantization_config")
    if (
        not isinstance(quantization, dict)
        or quantization.get("quant_method") != "fp8"
    ):
        raise ValueError("Expected FP8 quantization metadata")
    if config.get("model_type") != "qwen3_5" or config.get("architectures") != [
        "Qwen3_5ForConditionalGeneration"
    ]:
        raise ValueError("Unexpected checkpoint architecture")
    tokenizer = read_json(directory / "tokenizer_config.json")
    if not tokenizer.get("tokenizer_class") or not tokenizer.get("eos_token"):
        raise ValueError("Missing tokenizer class/eos metadata")
    token_data = read_json(directory / "tokenizer.json")
    token_model = token_data.get("model")
    if (
        not isinstance(token_model, dict)
        or not isinstance(token_model.get("vocab"), (dict, list))
        or not token_model["vocab"]
    ):
        raise ValueError("Missing tokenizer vocabulary")
    template = (
        tokenizer.get("chat_template")
        or (directory / "chat_template.jinja").is_file()
    )
    if not template:
        raise ValueError("Missing chat template")
    index = read_json(directory / "model.safetensors.index.json")
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Empty safetensors index")
    shards = sorted({safe_name(v) for v in mapping.values()})
    for shard in shards:
        if not shard.endswith(".safetensors"):
            raise ValueError("Index references a non-safetensors file")
        if upstream_names is not None and shard not in upstream_names:
            raise ValueError("Shard absent from upstream listing: " + shard)
        if not metadata_only and (
            not (directory / shard).is_file()
            or (directory / shard).stat().st_size == 0
        ):
            raise ValueError("Missing/empty shard: " + shard)
    return shards


def file_record(path, expected):
    """Check supplied upstream LFS or Git content digests."""
    size = path.stat().st_size
    lfs = expected.get("lfs") or {}
    expected_size = expected.get("size")
    if expected_size is None:
        expected_size = lfs.get("size")
    if expected_size is not None and size != expected_size:
        raise ValueError("Upstream size mismatch: " + str(path))
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
            blob.update(chunk)
    checks = []
    if expected_size is not None:
        checks.append("size")
    if lfs.get("sha256"):
        if sha256.hexdigest() != lfs["sha256"]:
            raise ValueError("Upstream SHA256 mismatch: " + str(path))
        checks.append("lfs-sha256")
    elif not lfs and expected.get("blob_id"):
        if blob.hexdigest() != expected["blob_id"]:
            raise ValueError("Upstream Git blob mismatch: " + str(path))
        checks.append("git-blob-sha1")
    return {
        "size": size,
        "local_sha256": sha256.hexdigest(),
        "upstream_checks": checks,
    }


def validate(directory, model, metadata_only=False, manifest=None):
    """Check local model files against the selected inventory."""
    directory = Path(directory)
    # Resolve file entries against the supplied model root, never the manifest's
    # directory.
    manifest_path = (
        Path(manifest)
        if manifest is not None
        else directory / "download_manifest.json"
    )
    manifest = read_json(manifest_path)
    if (
        manifest.get("repo_id") != model["repo_id"]
        or manifest.get("revision") != model["revision"]
    ):
        raise ValueError("Manifest does not match pinned repository/revision")
    if not metadata_only and manifest.get("metadata_only"):
        raise ValueError("Metadata-only download cannot be served")
    files = manifest.get("files", {})
    if not files:
        raise ValueError("Empty manifest")
    required = {
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    }
    if not required.issubset(files):
        raise ValueError("Manifest omits required metadata")
    shards = inspect_metadata(
        directory, manifest.get("upstream_files", {}), metadata_only
    )
    if not metadata_only and not set(shards).issubset(files):
        raise ValueError("Manifest omits shards")
    for name, record in files.items():
        safe_name(name)
        if (directory / name).resolve().parent != directory.resolve():
            raise ValueError("Only root-level checkpoint files are supported")
        actual = file_record(
            directory / name, manifest["upstream_files"].get(name, {})
        )
        if actual != record:
            raise ValueError("Local manifest integrity mismatch: " + name)
    return {
        "repo_id": model["repo_id"],
        "revision": model["revision"],
        "metadata_only": metadata_only,
        "files_checked": len(files),
    }


def main():
    """Validate local model metadata, files, and optional smoke artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(models()))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        help=(
            "External manifest path; default: "
            "MODEL_DIR/download_manifest.json"
        ),
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                validate(
                    args.model_dir,
                    models()[args.model],
                    args.metadata_only,
                    args.manifest,
                ),
                indent=2,
            )
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")


if __name__ == "__main__":
    main()
