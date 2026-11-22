"""Delegate OpenClaw context handling to SelfCompact and MEM1 services."""

import json
import os
from pathlib import Path

from harnesses.qwenclawbench.settings import QwenClawSettings

SELECTION_PATH = "/app/dist/selection-CpFkEL0V.js"
COMPACTION_PATH = "/app/dist/cli-compaction-DNsNw_k8.js"
COMPACTION_SHA256 = (
    "dcf5a830d0002b9eeb7a8b273539bf405735fab556c99a01b6b4baa0c9630c7e"
)
PATCH_OLD = (
    "if (exceedsPreemptiveOverflowThreshold({\n\t\t\tmessages: "
    "contextMessages,\n\t\t\tmaxContextChars\n\t\t})) throw new "
    "Error(PREEMPTIVE_CONTEXT_OVERFLOW_MESSAGE);"
)
PATCH_NEW = (
    "// QC1101: raw transcript is transport; policy bridge owns exact131072 "
    "admission.\n        // No native observations are removed or "
    "fabricated; single-result limits stay.\n        if "
    "(!process.env.NB_EXACT_CONTEXT_ADMISSION_BRIDGE && "
    "exceedsPreemptiveOverflowThreshold({\n            messages: "
    "contextMessages,\n            maxContextChars\n        })) throw new "
    "Error(PREEMPTIVE_CONTEXT_OVERFLOW_MESSAGE);"
)


def _patch_program(
    path: str, before: str, after: str, digest: str | None
) -> str:
    """Build the remote patch command with explicit content validation."""
    return f"""import hashlib
import json
from pathlib import Path

path = Path({path!r})
text = path.read_text()
digest = hashlib.sha256(path.read_bytes()).hexdigest()
expected_digest = {digest!r}
if expected_digest is not None and digest != expected_digest:
    raise ValueError("OpenClaw compaction source checksum mismatch")
if text.count({before!r}) != 1:
    raise ValueError("Expected exactly one OpenClaw delegation patch location")
path.write_text(text.replace({before!r}, {after!r}))
print(json.dumps({{
    "path": str(path),
    "before": digest,
    "after": hashlib.sha256(path.read_bytes()).hexdigest(),
}}))
"""


def apply(container, *, settings: QwenClawSettings | None = None) -> None:
    """Install context delegation only in the supplied run-owned sandbox.

    Args:
        container: The owned native sandbox's container-compatible interface.
        settings: Explicit native settings, or legacy subprocess launch inputs.

    Raises:
        ValueError: If exact-context delegation is not explicitly configured.
        RuntimeError: If the original source or resulting syntax is invalid.
    """
    delegate = (
        settings.exact_context_delegate
        if settings is not None
        else os.environ.get("NATIVE_EXACT_CONTEXT_DELEGATE")
    )
    if delegate != "131072":
        raise ValueError(
            "SelfCompact/MEM1 require an explicit exact-context external bridge"
        )
    model = (
        settings.model if settings is not None else os.environ["NATIVE_MODEL"]
    ).lower()
    old = "async function runCliTurnCompactionLifecycle(params) {"
    new = (
        old
        + """
 if (process.env.NB_EXTERNAL_POLICY_OWNS_RAW_CONTEXT === "131072"
     && process.env.NB_EXACT_CONTEXT_ADMISSION_BRIDGE === "131072"
     && ["selfcompact", "mem1"].includes(process.env.NB_EXTERNAL_POLICY_METHOD)
     && String(params.model || "").toLowerCase().includes("MODEL")) {
   return params.sessionEntry;
 }
""".replace(
            "MODEL", model
        )
    )
    receipts = []
    for path, before, after, digest in (
        (SELECTION_PATH, PATCH_OLD, PATCH_NEW, None),
        (COMPACTION_PATH, old, new, COMPACTION_SHA256),
    ):
        code = _patch_program(path, before, after, digest)
        result = container.exec(["python3", "-c", code], user="0", timeout=60)
        if result.returncode:
            raise RuntimeError("Pinned OpenClaw delegation patch rejected")
        check = container.exec(["node", "--check", path], user="0", timeout=60)
        if check.returncode:
            raise RuntimeError("OpenClaw delegation syntax check failed")
        receipts.append(json.loads(result.stdout))
    destination = (
        settings.patch_receipts
        if settings is not None
        else Path(os.environ["NATIVE_PATCH_RECEIPTS"])
    )
    if destination is None:
        raise ValueError(
            "Native context delegation requires a patch receipt directory"
        )
    destination.mkdir(parents=True, exist_ok=True)
    destination.joinpath(container.sandbox.sandbox_id + ".json").write_text(
        json.dumps(receipts, indent=2), encoding="utf-8"
    )
