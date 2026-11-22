"""Public experiment launch API and run-owned service entry points."""

import argparse
from pathlib import Path

from .execution.planning import plan_launch
from .execution.run import launch
from .execution.servers import forward_server, policy_server
from .execution.staging import export_bcp_clm
from .experiments import MODELS

__all__ = ["launch", "plan_launch"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    policy = sub.add_parser("policy-server")
    policy.add_argument("--source", type=Path, required=True)
    policy.add_argument(
        "--benchmark", choices=["tb21", "qwenclaw"], required=True
    )
    policy.add_argument("--method", required=True)
    policy.add_argument("--output", type=Path, required=True)
    policy.add_argument("--port", type=int, required=True)
    policy.add_argument("--host", default="0.0.0.0")
    transport = sub.add_parser("forward-server")
    transport.add_argument("--upstream", required=True)
    transport.add_argument("--port", type=int, required=True)
    transport.add_argument("--host", default="127.0.0.1")
    transport.add_argument("--trace-full", type=Path, required=True)
    exporter = sub.add_parser("export-bcp-clm")
    for name in ("jobs", "tasks", "output"):
        exporter.add_argument("--" + name, type=Path, required=True)
    exporter.add_argument(
        "--model", choices=list(MODELS.values()), required=True
    )
    exporter.add_argument("--limit", type=int, default=0)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "policy-server":
        policy_server(**args)
    elif command == "forward-server":
        forward_server(**args)
    else:
        export_bcp_clm(**args)
