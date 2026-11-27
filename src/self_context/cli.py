"""Command-line entrypoints for local experiment planning and validation."""

import argparse
import json
from pathlib import Path

from .experiments import (
    ABLATIONS,
    BENCHMARKS,
    METHODS,
    MODELS,
    Experiment,
    matrix,
)
from .results import aggregate
from .traces import check_full_trace


def main(argv=None):
    """Dispatch resource preparation, experiment planning, and run commands."""
    parser = argparse.ArgumentParser(prog="self-context")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser(
        "doctor",
        help="Read-only local readiness checklist (offline by default)",
    )
    doctor.add_argument("--benchmark", choices=BENCHMARKS)
    doctor.add_argument("--model", choices=MODELS, default="qwen36")
    doctor.add_argument(
        "--method", choices=METHODS | ABLATIONS, default="self-context"
    )
    doctor.add_argument("--root", type=Path)
    doctor.add_argument(
        "--live",
        action="store_true",
        help="Allow a gateway TCP check; never calls paid models",
    )
    doctor.add_argument(
        "--json", action="store_true", help="Emit checklist as JSON"
    )
    plan = sub.add_parser(
        "matrix", help="Print the paper's complete experiment matrix"
    )
    plan.add_argument("--kind", choices=("main", "ablation"), default="main")
    plan.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    trace = sub.add_parser(
        "check-trace", help="Check recorded full payloads without API calls"
    )
    trace.add_argument("path", type=Path)
    recording = sub.add_parser(
        "check-recording",
        help=(
            "Read-only post-run native/client recording validation; "
            "no model calls"
        ),
    )
    recording.add_argument("path", type=Path)
    recording.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    recording.add_argument("--model", choices=MODELS, required=True)
    recording.add_argument(
        "--method", choices=METHODS | ABLATIONS, required=True
    )
    recording.add_argument("--seed", type=int, default=0)
    summary = sub.add_parser(
        "aggregate", help="Summarize complete fresh run grades"
    )
    summary.add_argument("runs", type=Path, nargs="+")
    run = sub.add_parser("run", help="Launch one fresh experiment")
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    run.add_argument("--method", choices=METHODS | ABLATIONS, required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Positive task limit marks a smoke run",
    )
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--root", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            # Keep planning/help independent of optional doctor machinery.
            # pylint: disable-next=import-outside-toplevel
            from .doctor import diagnose, format_checklist

            report = diagnose(
                benchmark=args.benchmark,
                model=args.model,
                method=args.method,
                root=args.root,
                live=args.live,
            )
            print(
                json.dumps(report, indent=2)
                if args.json
                else format_checklist(report)
            )
            return 1 if report["status"] == "FAIL" else 0
        if args.command == "matrix":
            report = [
                run.to_dict() for run in matrix(args.kind, tuple(args.seeds))
            ]
        elif args.command == "check-trace":
            report = check_full_trace(args.path)
        elif args.command == "check-recording":
            # Keep artifact-validation dependencies out of planning/help.
            # pylint: disable-next=import-outside-toplevel
            from .execution.recording import validate

            report = validate(
                Experiment(
                    args.model,
                    args.benchmark,
                    args.method,
                    args.seed,
                ),
                args.path,
            )
            report["status"] = (
                "INCOMPLETE" if report.get("coverage_limitations") else "PASS"
            )
        elif args.command == "aggregate":
            report = aggregate(args.runs)
        else:
            # Keep help and planning usable without optional runtime packages.
            # pylint: disable=import-outside-toplevel
            from .config import Site
            from .launch import launch
            # pylint: enable=import-outside-toplevel

            if args.limit < 0:
                raise ValueError("Task limit must be nonnegative")
            experiment = Experiment(
                args.model,
                args.benchmark,
                args.method,
                args.seed,
            )
            report = launch(
                experiment,
                Site.from_environment(args.root),
                limit=args.limit,
                dry_run=args.dry_run,
            )
        print(json.dumps(report, indent=2))
        return (
            1
            if isinstance(report, dict)
            and report.get("status")
            in {"FAIL", "INCOMPLETE", "incomplete-recording"}
            else 0
        )
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
