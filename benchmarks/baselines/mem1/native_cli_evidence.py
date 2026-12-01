"""Compatibility entrypoint for the shared native_cli_evidence runtime."""

from baselines.context_policies.native_cli_evidence import (
    capture_once,
    is_actor_command,
)

__all__ = [
    "capture_once",
    "is_actor_command",
]
