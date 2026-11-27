"""Export native dependencies with content manifests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def import_dependencies(
    output: Path,
    *,
    source_root: Path | None = None,
    harbor_source: Path | None = None,
    mini_swe_source: Path | None = None,
    offline_bundle: Path | None = None,
    harbor_version="0.20.0",
) -> dict:
    """Copy dependencies and validate their recorded content.

    For Harbor 0.16.1 harbor_source is a site-packages export root,
    containing harbor/ plus harbor-0.16.1.dist-info/. No source or API is
    fetched.
    """
    # Load asset validation only when importing a prepared dependency.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import digest_tree, validate_dependency

    release = Path(__file__).resolve().parents[2]
    inventory = json.loads(
        (release / "configs/provenance/native_sources.json").read_text()
    )
    records = inventory["external_required_files"]
    if harbor_version not in ("0.20.0", "0.16.1"):
        raise ValueError("Unsupported Harbor version")
    source_root = Path(source_root).resolve() if source_root else None
    if harbor_source is None:
        if source_root is None or harbor_version == "0.16.1":
            raise ValueError(
                "Explicit --harbor-source is required for the 0.16.1 "
                "package export"
            )
        harbor_source = source_root / "tb21/harbor"
    candidates = {"harbor": Path(harbor_source)}
    if harbor_version == "0.20.0":
        if mini_swe_source is None:
            if source_root is None:
                raise ValueError("--mini-swe-source or --source-root required")
            mini_swe_source = (
                source_root
                / "tb21/harbor_ext/agents/mini-swe-agent-local/mini-swe-agent"
            )
        if offline_bundle is None:
            if source_root is None:
                raise ValueError("--offline-bundle or --source-root required")
            offline_bundle = source_root / "swepro/agent-mini-swe-local-musl"
        candidates.update(
            mini_swe=Path(mini_swe_source), offline_bundle=Path(offline_bundle)
        )
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Dependency output must be new")
    for source in candidates.values():
        if output.is_relative_to(source.resolve()):
            raise ValueError(
                "Dependency output cannot be inside a source directory"
            )
    # Validate every supplied dependency before writing the export.
    source_digests = {}
    for name, source in candidates.items():
        key = (
            "harbor16"
            if name == "harbor" and harbor_version == "0.16.1"
            else name
        )
        validate_dependency(source, key, records[key])
        source_digests[name] = {
            relative: (
                hashlib.sha256((source / relative).read_bytes()).hexdigest()
            )
            for relative in records[key]
        }
    output.mkdir(parents=True, mode=0o700)
    assets = {}
    for name, source in candidates.items():
        key = (
            "harbor16"
            if name == "harbor" and harbor_version == "0.16.1"
            else name
        )
        destination = output / name
        for relative in records[key]:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, target, follow_symlinks=True)
        actual = digest_tree(destination)
        if actual != source_digests[name]:
            raise ValueError(f"Export content mismatch: {name}")
        manifest = output / (name + ".manifest.json")
        manifest.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "source": str(source.resolve()),
                    "license": inventory["dependencies"][key]["license"],
                    "reference": inventory["dependencies"][key]["reference"],
                    "files": actual,
                },
                indent=2,
            )
            + "\n"
        )
        assets[name] = {"path": str(destination), "manifest": str(manifest)}
    data = {"schema": 1, "harbor_version": harbor_version, "assets": assets}
    (output / "dependencies.json").write_text(json.dumps(data, indent=2) + "\n")
    return data
