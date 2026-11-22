"""Derive local and guest endpoints from the same owned listener."""

from __future__ import annotations

import os

from .. import runner
from ..experiments import Experiment
from ..network import Listener, validate_sandbox_url


def sandbox_bind_host() -> str:
    """Resolve the bind address exposed to native sandboxes."""
    return Listener.for_sandbox(
        1,
        os.environ.get(
            "NATIVE_ADVERTISE_HOST", "unconfigured-advertise-host.invalid"
        ),
    ).bind_host


def bind_host_for(experiment: Experiment) -> str:
    """Choose the bind address needed by this benchmark's actors."""
    if experiment.benchmark != "bcp" and experiment.method != "clm":
        return sandbox_bind_host()
    return "127.0.0.1"


def listener_for(experiment: Experiment, port: int) -> Listener:
    """Construct this experiment's local and sandbox-facing listener."""
    if experiment.benchmark != "bcp" and experiment.method != "clm":
        listener = Listener.for_sandbox(
            port,
            os.environ.get(
                "NATIVE_ADVERTISE_HOST", "unconfigured-advertise-host.invalid"
            ),
        )
        legacy = os.environ.get("NATIVE_POLICY_PUBLIC_URL")
        if legacy:
            validate_sandbox_url(legacy, port)
            if legacy.rstrip("/") != listener.public_api_url:
                raise runner.RunConfigurationError(
                    "NATIVE_POLICY_PUBLIC_URL must match the run-owned "
                    "listener derived from NATIVE_ADVERTISE_HOST and "
                    "POLICY_PROXY_PORT"
                )
        return listener
    return Listener(port)
