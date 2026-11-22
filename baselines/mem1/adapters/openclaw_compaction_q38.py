"""Pinned native compaction patch for qwen3.8-27b."""

from baselines.context_policies.openclaw import (
    COMPACTION_OLD as OLD,
)
from baselines.context_policies.openclaw import (
    COMPACTION_PINNED as PINNED,
)
from baselines.context_policies.openclaw import (
    COMPACTION_SHA as SHA,
)
from baselines.context_policies.openclaw import (
    compaction_patch,
)

NEW = compaction_patch("qwen3.8-27b")

__all__ = ["NEW", "OLD", "PINNED", "SHA"]
