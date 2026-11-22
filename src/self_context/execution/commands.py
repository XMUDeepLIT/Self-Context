"""Pure argv builders shared by plans and owned listeners."""

from __future__ import annotations

import sys
from pathlib import Path

from ..network import Listener


def transport(upstream, listener: Listener, output: Path) -> list[str]:
    """Build the run-owned byte-preserving transport server command."""
    return [
        sys.executable,
        "-m",
        "self_context.launch",
        "forward-server",
        "--upstream",
        upstream,
        "--port",
        str(listener.port),
        "--host",
        listener.bind_host,
        "--trace-full",
        str(output / "transport.full.jsonl"),
    ]


def proxy(port: int, bind_host="127.0.0.1") -> list[str]:
    """Build the run-owned context gateway command."""
    return [
        sys.executable,
        "-m",
        "uvicorn",
        "self_context.gateway:create_app",
        "--factory",
        "--host",
        bind_host,
        "--port",
        str(port),
        "--log-level",
        "warning",
        "--timeout-keep-alive",
        "600",
    ]
