"""Compatibility entrypoint for the shared native_cli_evidence1101 runtime."""

from baselines.context_policies.native_cli_evidence1101 import (
    capture_once,
    is_actor_command,
)

__all__ = [
    "capture_once",
    "is_actor_command",
]
