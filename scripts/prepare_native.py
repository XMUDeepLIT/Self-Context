#!/usr/bin/env python3
"""Stage native assets without downloading or contacting AgentENV."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def main(argv=None):
    """Export native dependencies or stage an explicit resource profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        type=Path,
        help="explicit native profile JSON; omit to export dependencies",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="supplied group checkout root containing tb21/ and swepro/",
    )
    parser.add_argument(
        "--harbor-source",
        type=Path,
        help="Harbor repo, or 0.16.1 site-packages export root",
    )
    parser.add_argument("--mini-swe-source", type=Path)
    parser.add_argument("--offline-bundle", type=Path)
    parser.add_argument(
        "--harbor-version", choices=("0.20.0", "0.16.1"), default="0.20.0"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new staging directory"
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    # Resolve native adapters only after CLI resource validation.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import (
        validate_connection,
        validate_profile,
        verify_manifest,
    )

    try:
        if args.profile is None:
            # Resolve native adapters only after CLI resource validation.
            # pylint: disable-next=import-outside-toplevel
            from harnesses.native.sources import import_dependencies

            exported = import_dependencies(
                args.output,
                source_root=args.source_root,
                harbor_source=args.harbor_source,
                mini_swe_source=args.mini_swe_source,
                offline_bundle=args.offline_bundle,
                harbor_version=args.harbor_version,
            )
            print(json.dumps(exported, indent=2))
            return
        if any(
            (
                args.source_root,
                args.harbor_source,
                args.mini_swe_source,
                args.offline_bundle,
            )
        ):
            raise ValueError(
                "Use dependency export first, then stage --profile separately"
            )
        profile = validate_profile(args.profile)
        if profile.get("backend", "agentenv") == "agentenv":
            validate_connection(os.environ)
            if profile["owner"] != os.environ["AGENTENV_OWNER"]:
                raise ValueError("Profile owner differs from AGENTENV_OWNER")
        if args.output.exists():
            raise ValueError(
                "Output already exists; use a new immutable staging directory"
            )
        base = args.profile.resolve().parent
        sources = [
            profile["tasks"],
            *[asset["path"] for asset in profile["assets"].values()],
        ]
        if any(
            args.output.resolve().is_relative_to((base / source).resolve())
            for source in sources
        ):
            raise ValueError(
                "Staging output must not be inside an input asset directory"
            )
        args.output.mkdir(parents=True)
        args.output.chmod(0o700)
        staged = dict(profile)
        if "host_tasks" in staged:
            staged["host_tasks"] = str((base / staged["host_tasks"]).resolve())
        staged["assets"] = {}
        copies = {"tasks": (profile["tasks"], profile["task_manifest"])}
        copies.update(
            {
                name: (asset["path"], asset["manifest"])
                for name, asset in profile["assets"].items()
            }
        )
        for name, (source, manifest) in copies.items():
            if not name.replace("_", "").isalnum():
                raise ValueError("Unsafe asset key")
            shutil.copytree(base / source, args.output / name)
            manifest_name = name + ".manifest.json"
            shutil.copy2(base / manifest, args.output / manifest_name)
            verify_manifest(
                args.output / name,
                args.output / manifest_name,
                task_assets=name in {"tasks", "qc_dataset"},
            )
            if name != "tasks":
                staged["assets"][name] = {
                    "path": name,
                    "manifest": manifest_name,
                }
        staged.update(tasks="tasks", task_manifest="tasks.manifest.json")
        if profile.get("backend", "agentenv") == "agentenv":
            shutil.copy2(
                base / profile["template_map"], args.output / "templates.json"
            )
            staged["template_map"] = "templates.json"
        (args.output / "profile.json").write_text(
            json.dumps(staged, indent=2) + "\n"
        )
        validate_profile(args.output / "profile.json")
        print(
            json.dumps(
                {
                    "staged": str(args.output.resolve()),
                    "profile": "profile.json",
                    "backend": profile.get("backend", "agentenv"),
                    "status": "offline validated; no engine/API contacted",
                }
            )
        )
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"native prepare: {error}\n")


if __name__ == "__main__":
    main()
