#!/usr/bin/env python3
"""Print or execute selected experiments sequentially."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    """Print or execute the selected experiment matrix sequentially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("main", "ablation"), default="main")
    parser.add_argument("--models", nargs="+", choices=("qwen36", "qwen38"))
    parser.add_argument(
        "--benchmarks", nargs="+", choices=("bcp", "tb21", "qwenclaw")
    )
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="A positive limit marks all runs as smoke",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Start the listed runs, stopping on failure",
    )
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    # Register checkout import paths before loading the matrix planner.
    # pylint: disable-next=import-outside-toplevel
    from self_context.experiments import matrix

    try:
        runs = matrix(args.kind, tuple(args.seeds))
        if args.limit < 0:
            raise ValueError("Task limit must be nonnegative")
        if args.methods and set(args.methods) - {run.method for run in runs}:
            raise ValueError(
                "A selected method is not in this experiment matrix"
            )
        runs = [
            run
            for run in runs
            if (not args.models or run.model in args.models)
            and (not args.benchmarks or run.benchmark in args.benchmarks)
            and (not args.methods or run.method in args.methods)
        ]
        if not runs:
            raise ValueError("The filters select no experiments")
        env = dict(
            os.environ,
            SELF_CONTEXT_ROOT=str(root),
            PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))),
        )
        for run in runs:
            command = [
                sys.executable,
                "-m",
                "self_context.cli",
                "run",
                "--model",
                run.model,
                "--benchmark",
                run.benchmark,
                "--method",
                run.method,
                "--seed",
                str(run.seed),
                "--limit",
                str(args.limit),
            ]
            if not args.execute:
                command.append("--dry-run")
            print(shlex.join(command), flush=True)
            if args.execute:
                subprocess.run(command, env=env, cwd=root, check=True)
        return 0
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Matrix stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
