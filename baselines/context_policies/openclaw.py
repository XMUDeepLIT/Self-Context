"""Apply a pinned OpenClaw transport patch without creating a sandbox."""

from __future__ import annotations

import hashlib


def patch_text(
    source: str, old: str, new: str, expected_sha256: str | None = None
) -> str:
    """Reject changed builds and ambiguous matches; return patched text only."""
    if expected_sha256 is not None:
        observed = hashlib.sha256(source.encode()).hexdigest()
        if observed != expected_sha256:
            raise ValueError(
                "OpenClaw build hash does not match the evaluated source"
            )
    if source.count(old) != 1:
        raise ValueError("OpenClaw patch target must occur exactly once")
    return source.replace(old, new, 1)


PREFLIGHT_OLD = """if (exceedsPreemptiveOverflowThreshold({
			messages: contextMessages,
			maxContextChars
		})) throw new Error(PREEMPTIVE_CONTEXT_OVERFLOW_MESSAGE);"""

PREFLIGHT_NEW = (
    "// QC1101: raw transcript is transport; policy bridge owns exact131072 "
    "admission.\n"
    "        // No native observations are removed or fabricated; "
    "single-result limits stay.\n"
    "        if (!process.env.NB_EXACT_CONTEXT_ADMISSION_BRIDGE && "
    "exceedsPreemptiveOverflowThreshold({\n"
    "            messages: contextMessages,\n"
    "            maxContextChars\n"
    "        })) throw new Error(PREEMPTIVE_CONTEXT_OVERFLOW_MESSAGE);"
)


COMPACTION_PINNED = "/app/dist/cli-compaction-DNsNw_k8.js"
COMPACTION_SHA = (
    "dcf5a830d0002b9eeb7a8b273539bf405735fab556c99a01b6b4baa0c9630c7e"
)
COMPACTION_OLD = "async function runCliTurnCompactionLifecycle(params) {"
_COMPACTION_BODY = """
 // QC1101 independent transport: external method owns actual model context.
 if (process.env.NB_EXTERNAL_POLICY_OWNS_RAW_CONTEXT === "131072"
     && process.env.NB_EXACT_CONTEXT_ADMISSION_BRIDGE === "131072"
     && ["selfcompact", "mem1"].includes(process.env.NB_EXTERNAL_POLICY_METHOD)
     && String(params.model || "").toLowerCase().includes("{model}")) {
   return params.sessionEntry;
 }
"""


def compaction_patch(model: str) -> str:
    """Build the pinned native compaction patch for one deployed model."""
    return COMPACTION_OLD + _COMPACTION_BODY.replace("{model}", model)
