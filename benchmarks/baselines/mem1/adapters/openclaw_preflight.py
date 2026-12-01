"""Pinned OpenClaw overflow patch shared by both context policies."""

from baselines.context_policies.openclaw import (
    PREFLIGHT_NEW as PATCH_NEW,
)
from baselines.context_policies.openclaw import (
    PREFLIGHT_OLD as PATCH_OLD,
)

__all__ = ["PATCH_NEW", "PATCH_OLD"]
