#!/usr/bin/env python3
"""Check bundled baseline files or fetch pinned upstream sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks/baselines"
MANIFEST = ROOT / "benchmarks/configs/provenance/baseline_sources.json"
SECRET = re.compile(
    r"\b(?:sk-(?!no-key-required\b)[A-Za-z0-9_-]{16,}|AKIA[A-Z0-9]{16}|"
    r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
    r"hf_[A-Za-z0-9]{25,}|e2b_[A-Za-z0-9_-]{20,})\b|"
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
)


def digest(data: bytes) -> str:
    """Compute the SHA-256 digest of a local baseline file."""
    return hashlib.sha256(data).hexdigest()


def scan(data: bytes, location: str) -> None:
    """Inventory packaged baseline files and their digests."""
    if SECRET.search(data.decode("utf-8")):
        raise ValueError(f"Credential-shaped literal in {location}")


def verify() -> None:
    """Compare packaged baseline sources with their recorded manifests."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    paths = [item["path"] for item in manifest["files"]]
    support = manifest["support_files"]
    if len(paths) != len(set(paths)) or len(support) != len(set(support)):
        raise ValueError("Duplicate baseline inventory entry")
    if set(paths) & set(support):
        raise ValueError("Source and support inventories overlap")
    if set(support) != set(manifest["support_hashes"]):
        raise ValueError(
            "Support-file hash inventory does not match support files"
        )
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked source: {path}")
        data = path.read_bytes()
        scan(data, item["path"])
        if len(data) != item["bytes"]:
            raise ValueError(f"Byte-count mismatch: {path}")
        if digest(data) != item["sha256"]:
            raise ValueError(f"SHA256 mismatch: {path}")
    expected = {i["path"] for i in manifest["files"]} | set(
        manifest["support_files"]
    )
    actual = {
        p.relative_to(ROOT).as_posix()
        for p in BASELINES.rglob("*")
        if p.is_file() and "__pycache__" not in p.relative_to(ROOT).parts
    }
    if actual != {p for p in expected if p.startswith("benchmarks/baselines/")}:
        raise ValueError(
            f"Unexpected/missing baseline files: {actual ^ expected}"
        )
    for relative in manifest["support_files"]:
        path = ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked support file: {path}")
        data = path.read_bytes()
        scan(data, relative)
        if digest(data) != manifest["support_hashes"][relative]:
            raise ValueError(f"Support-file SHA256 mismatch: {relative}")
    print(f"Verified {len(manifest["files"])} source files.")


def fetch(name: str, destination: Path) -> None:
    """Fetch a baseline into a new directory outside the bundled sources."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if destination.exists():
        raise ValueError("Fetch destination must not exist")
    if destination.resolve().is_relative_to(BASELINES):
        raise ValueError("Fetch into a separate external-source directory")
    spec = manifest["baselines"][name]
    if name == "mem1":
        destination.mkdir(parents=True)
        source_manifest = json.loads(
            (BASELINES / "mem1/source_manifest.json").read_text()
        )
        for row in source_manifest["files"]:
            data = (
                BASELINES / "mem1/official/mem1_public" / row["path"]
            ).read_bytes()
            if digest(data) != row["sha256"]:
                raise ValueError(
                    f"MEM1 source checksum mismatch: {row["path"]}"
                )
            scan(data, row["path"])
            path = destination / row["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        license_source = BASELINES / "mem1/official/mem1_public/LICENSE"
        (destination / "LICENSE").write_bytes(license_source.read_bytes())
        (destination / "source_manifest.json").write_bytes(
            (BASELINES / "mem1/source_manifest.json").read_bytes()
        )
    else:
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                spec["repository"],
                str(destination),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(destination),
                "checkout",
                "--detach",
                spec["revision"],
            ],
            check=True,
        )
        if name == "clm":
            for relative, expected in manifest.get(
                "clm_external_files", {}
            ).items():
                if digest((destination / relative).read_bytes()) != expected:
                    raise ValueError(
                        f"Pinned CLM upstream source mismatch: {relative}"
                    )
            patch = BASELINES / "clm/patches/local.patch"
            subprocess.run(
                ["git", "-C", str(destination), "apply", "--check", str(patch)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(destination), "apply", str(patch)], check=True
            )
            for row in manifest["clm_patched_files"]:
                if (
                    digest((destination / row["path"]).read_bytes())
                    != row["sha256"]
                ):
                    raise ValueError(f"Patched CLM mismatch: {row["path"]}")
    print(f"Fetched {name} into {destination}.")


def main() -> None:
    """Verify the packaged baseline sources against their manifests."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--fetch", choices=("clm", "mem1", "folding"))
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.fetch:
        if not args.destination:
            parser.error("--fetch requires --destination")
        fetch(args.fetch, args.destination.resolve())
    else:
        verify()


if __name__ == "__main__":
    main()
