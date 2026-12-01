#!/usr/bin/env python3
"""Validate native profiles and template coverage locally."""

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv=None):
    """Validate native profiles and extract existing trial grades."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument(
        "--check-env",
        action="store_true",
        help=(
            "for AgentENV require explicit connection/owner; Docker has no "
            "E2B requirement or daemon probe"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=Path,
        help="check real native trial logs and extract original grades",
    )
    parser.add_argument("--policy", choices=("acm", "spell", "clm"))
    parser.add_argument(
        "--output",
        type=Path,
        help="new host-only extracted JSONL; required with --jobs",
    )
    parser.add_argument(
        "--model",
        choices=("Qwen3.6-27B", "Qwen3.8-27B"),
        help="BCP host episode model identity",
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    # Validate CLI inputs before loading selected native dependencies.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import validate_connection, validate_profile

    try:
        data = validate_profile(args.profile)
        if args.check_env and data.get("backend", "agentenv") == "agentenv":
            validate_connection(os.environ)
            if os.environ["AGENTENV_OWNER"] != data["owner"]:
                raise ValueError("Profile owner differs from AGENTENV_OWNER")
        if args.jobs is not None:
            if args.policy is None or args.output is None:
                raise ValueError("--jobs requires --policy and --output")
            if data["benchmark"] == "bcp-clm":
                if args.policy != "clm" or args.model is None:
                    raise ValueError(
                        "BCP native conversion requires --policy clm "
                        "--model MODEL"
                    )
                # Validate CLI inputs before loading selected native
                # dependencies.
                # pylint: disable-next=import-outside-toplevel
                from harnesses.bcp_clm import convert_episodes

                convert_episodes(
                    args.jobs,
                    args.profile.resolve().parent / data["host_tasks"],
                    args.output,
                    model=args.model,
                )
            else:
                # Validate CLI inputs before loading selected native
                # dependencies.
                # pylint: disable-next=import-outside-toplevel
                from harnesses.native.results import extract_native_results

                ids = [
                    p.name
                    for p in (
                        args.profile.resolve().parent / data["tasks"]
                    ).iterdir()
                    if p.is_dir()
                ]
                rows = extract_native_results(
                    args.jobs, data["benchmark"], args.policy, expected_ids=ids
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x") as handle:
                    for row in rows:
                        handle.write(json.dumps(row) + "\n")
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"native check: {error}\n")
    print(
        json.dumps(
            {
                "status": "offline validated",
                "benchmark": data["benchmark"],
                "backend": data.get("backend", "agentenv"),
                "remote_template_verification": (
                    "not applicable"
                    if data.get("backend") == "docker"
                    else "not performed"
                ),
                "native_artifacts_checked": args.jobs is not None,
            }
        )
    )


if __name__ == "__main__":
    main()
