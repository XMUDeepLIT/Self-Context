#!/usr/bin/env python3
"""Run Context-Folding with explicit CPU Pod transport settings."""

import asyncio
import hashlib
import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import run_bcp_v6 as runner
from physical_tool_lease import PhysicalToolPool


@dataclass(frozen=True)
class PodSettings:
    """Transport endpoint and physical tool capacity for one CPU Pod process."""

    endpoint: str
    capacity: int
    cpu_request: int

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "PodSettings":
        """Read deployment settings and validate worker admission."""
        endpoint = environment["FOLD_ENDPOINT"]
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("FOLD_ENDPOINT must use HTTP or HTTPS")
        capacity = int(environment.get("FOLD_TOOL_WORKERS", "64"))
        cpu_request = int(environment["FOLD_CPU_REQUEST"])
        if not 1 <= capacity <= cpu_request:
            raise ValueError(
                "FOLD_TOOL_WORKERS must be between 1 and FOLD_CPU_REQUEST"
            )
        return cls(endpoint, capacity, cpu_request)


OriginalAPI = runner.base.AuditedAPI


class PodAPI(OriginalAPI):
    """Send FoldAgent requests to this Pod's configured model endpoint."""

    endpoint: str

    def __init__(self, *args, **kwargs):
        """Bind the model client to the configured Pod endpoint."""
        super().__init__(*args, **kwargs)
        self.client.base_url = self.endpoint


async def main() -> None:
    """Configure the Pod transport and run the canonical BCP driver."""
    settings = PodSettings.from_environment(os.environ)
    PodAPI.endpoint = settings.endpoint
    args = runner.base.parse_args()
    p = args.out.with_name(args.out.name + ".pod_transport.json")
    with p.open("x") as f:
        json.dump(
            {
                "created": time.time(),
                "pod": os.environ.get("HOSTNAME"),
                "endpoint": settings.endpoint,
                "physical_workers": settings.capacity,
                "cpu_request": os.environ["FOLD_CPU_REQUEST"],
                "memory_request": os.environ.get("FOLD_MEMORY_REQUEST"),
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "agent_producers": args.workers,
                "model_call_limit": 36,
                "tool_call_limit": 30,
                "session_timeout": 5400,
                "action_timeout": 120,
                "gpu_requests": 0,
            },
            f,
            indent=2,
        )
    runner.base.AuditedAPI = PodAPI
    runner.PhysicalToolPool = lambda observer=None: PhysicalToolPool(
        settings.capacity, observer
    )
    await runner.main_async(args)


if __name__ == "__main__":
    asyncio.run(main())
