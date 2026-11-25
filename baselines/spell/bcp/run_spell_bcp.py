"""Run SPELL on BrowseComp-Plus with the Qwen3.8-27B defaults."""

from __future__ import annotations

if __package__:
    from . import spell_bcp_runtime as runtime
else:
    import spell_bcp_runtime as runtime

# Preserve the importable helpers of the original launch scripts.
SB = runtime.SB
HERE = runtime.HERE
ENGINE_ROOT = runtime.ENGINE_ROOT
TASKS = runtime.TASKS
PY = runtime.PY
GAPS = runtime.GAPS
ARM = runtime.ARM
PROMPT = runtime.PROMPT
now = runtime.now
load_rows = runtime.load_rows
write_json_atomic = runtime.write_json_atomic
classify = runtime.classify
MODEL = "Qwen3.8-27B"

Runner = runtime.Runner


def main() -> None:
    """Run the shared scheduler with this entry point's defaults."""
    runtime.main(Runner)


if __name__ == "__main__":
    main()
