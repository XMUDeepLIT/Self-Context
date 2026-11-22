"""Compatibility entrypoint for the shared run_bcp runtime."""

from baselines.context_policies.run_bcp import (
    INSTRUCTION,
    TOOLS,
    D,
    append,
    cli,
    episode,
    main,
    sha,
)

__all__ = [
    "INSTRUCTION",
    "TOOLS",
    "D",
    "append",
    "cli",
    "episode",
    "main",
    "sha",
]


if __name__ == "__main__":
    cli()
