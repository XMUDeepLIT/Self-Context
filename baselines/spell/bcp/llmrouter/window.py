"""Compatibility entry point for the installed shared window counter.

Install the self-context distribution before using this router directory alone.
Tokenizers, loading jobs, and counting all belong to self_context.window_count.
"""

from self_context.window_count import (
    check,
    count_tokens,
    error_body,
    main,
    max_completion,
    maybe_oversize,
    preload,
    ready,
)

__all__ = [
    "check",
    "count_tokens",
    "error_body",
    "main",
    "max_completion",
    "maybe_oversize",
    "preload",
    "ready",
]

if __name__ == "__main__":
    main()
