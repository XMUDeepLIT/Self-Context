"""Delivery guard: validate, repair, and token-cap harness-bound replies.

Before an upstream generation is returned to a benchmark harness, this module:

1. Classifies unusable replies (`length` truncation, `empty` output, or
   `malformed` text-encoded tool calls when native tools are declared).
2. Re-prompts the upstream model within the configured retry budget using the
   corresponding runtime note in ``DELIVERY_NOTES``.
3. Caps harness-visible text and tool calls to ``max_tokens`` without ever
   splitting a structured tool-call object mid-JSON.
"""

from __future__ import annotations

import re
import threading
from typing import Any

from .ptypes import ProxyRequest, UpstreamReply
from .settings import current_settings
from .turn_helpers import PROXY_LOGGER
from .upstream import ChatClient

# --- Repair Prompt Templates ---

DELIVERY_NOTES = {
    "length": (
        "(Runtime note) An earlier attempt at this reply used up its "
        "output budget before producing anything usable. Keep the "
        "reasoning brief and reply with the next action (a tool "
        "call) or the final answer."
    ),
    "malformed": (
        "(Runtime note) An earlier attempt at this reply wrote a "
        "tool call as text instead of calling the tool. Reply again "
        "and call the tool through the tool interface."
    ),
    "empty": (
        "(Runtime note) An earlier attempt at this reply contained "
        "neither a tool call nor an answer. Reply with the next "
        "action (a tool call) or, if the task is complete, the final "
        "answer."
    ),
    "too_long": (
        "(Runtime note) An earlier attempt at this reply was longer "
        "than the {n} tokens allowed. Reply again with the same "
        "substance, more concisely."
    ),
    # Detect short graph-only continuations that lack an action or complete
    # answer.
    "no_action": (
        "(Runtime note) An earlier attempt at this reply updated the "
        "graph but neither called a tool nor gave a final answer. "
        "Reply with the next action (a tool call) or, if the task is "
        "complete, the full final answer."
    ),
}


def delivery_guard_enabled() -> bool:
    """Return whether delivery validation and token capping are active."""
    return current_settings().delivery.enabled


def delivery_max_retries() -> int:
    """Return the maximum number of repair re-prompts per turn."""
    return current_settings().delivery.retries


# Backward-compatible internal aliases retained for existing unit tests.
# pylint: disable=invalid-name
_guard_on = delivery_guard_enabled
_guard_tries = delivery_max_retries
# pylint: enable=invalid-name


# --- Lazy Actor Tokenizer Counting ---

_TOK = [None]
_TOK_STARTED = False
_TOKENIZERS: dict[str, object] = {}
_TOKENIZERS_LOADING: set[str] = set()


def _tokenizer_path() -> str:
    path = current_settings().delivery.tokenizer_path
    if not path:
        raise ValueError(
            "Set SELF_CONTEXT_TOKENIZER to the local actor tokenizer "
            "directory for delivery token counting."
        )
    return path


def _load_tokenizer(path: str | None = None) -> None:
    """Load one configured tokenizer, retaining estimates if loading fails."""
    path = path or _tokenizer_path()
    try:
        # Optional data dependencies load only when this feature is used.
        # pylint: disable-next=import-outside-toplevel
        from transformers import AutoTokenizer

        _TOKENIZERS[path] = AutoTokenizer.from_pretrained(path)
    # Optional counting, discovery, and trace failures retain their fallback.
    # pylint: disable-next=broad-exception-caught
    except Exception as exc:  # noqa: BLE001 - optional counting/trace fallback
        PROXY_LOGGER.debug("Tokenizer initialization failed", exc_info=True)
        print(
            "delivery guard: tokenizer unavailable, using a char estimate:",
            repr(exc),
            flush=True,
        )


def _start_tokenizer() -> None:
    """Start loading this request's tokenizer without sharing mutable policy."""
    if _TOK[0] is not None or _TOK_STARTED:
        return
    path = _tokenizer_path()
    if path not in _TOKENIZERS and path not in _TOKENIZERS_LOADING:
        _TOKENIZERS_LOADING.add(path)
        # Threads do not inherit ContextVar state; capture the path explicitly.
        threading.Thread(
            target=_load_tokenizer, args=(path,), daemon=True
        ).start()


def _configured_tokenizer():
    if _TOK[0] is not None:
        return _TOK[0]
    return _TOKENIZERS.get(current_settings().delivery.tokenizer_path)


def _deliverable_tokens(text: str, tool_calls) -> int:
    """Count harness-visible text and tool-call tokens.

    Use the configured tokenizer when loaded; otherwise estimate one token per
    four characters without requiring a model in unit tests.
    """
    _start_tokenizer()
    serialized = text or ""
    for call in tool_calls or []:
        fn = (call or {}).get("function") or {}
        serialized += str(fn.get("name") or "") + str(fn.get("arguments") or "")
    tokenizer = _configured_tokenizer()
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(serialized, add_special_tokens=False))
        # Optional counting, discovery, and trace failures retain their
        # fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001 - optional counting/trace fallback
            PROXY_LOGGER.debug(
                "Tokenizer count failed; using character estimate",
                exc_info=True,
            )
    return len(serialized) // 4


# --- Classification, Truncation, and Repair ---

CALL_MARKUP_RE = re.compile(
    r"</?tool_call>|<parameter=|<function=|</function>|</parameter>"
)
_CALL_MARKUP = CALL_MARKUP_RE


def delivery_problem(
    finish: str | None,
    text: str,
    tool_calls: list[dict] | None,
    max_tokens: int | None,
    has_tools: bool = False,
) -> str | None:
    """Classify an unusable harness reply before considering a repair."""
    # The public argument is retained; cap_delivery enforces this limit.
    del max_tokens
    if finish == "length":
        return "length"
    if not (text or "").strip() and not tool_calls:
        return "empty"
    # Detect tool-call markup returned as text when tools were offered.
    if has_tools and not tool_calls and CALL_MARKUP_RE.search(text or ""):
        return "malformed"
    return None


def _cut_text(text: str, max_tokens: int) -> str:
    tokenizer = _configured_tokenizer()
    if tokenizer is not None:
        try:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            return tokenizer.decode(encoded[:max_tokens])
        # Optional counting, discovery, and trace failures retain their
        # fallback.
        # pylint: disable-next=broad-exception-caught
        except Exception:  # noqa: BLE001 - optional counting/trace fallback
            PROXY_LOGGER.debug(
                "Tokenizer truncation failed; using character estimate",
                exc_info=True,
            )
    return text[: max_tokens * 4]


def cap_delivery(
    text: str, tool_calls: list[dict] | None, max_tokens: int | None
) -> tuple[str, list[dict], bool]:
    """Cap harness-visible content without splitting a tool call.

    Returns:
        Delivered text, complete tool calls, and whether a cap was applied.
    """
    calls = list(tool_calls or [])
    if (
        not (delivery_guard_enabled() and max_tokens)
        or _deliverable_tokens(text, calls) <= max_tokens
    ):
        return text, calls, False
    used = _deliverable_tokens(text, None)
    if used >= max_tokens:
        return _cut_text(text or "", max_tokens), [], True
    kept_calls = []
    for call in calls:
        call_tokens = _deliverable_tokens("", [call])
        if used + call_tokens > max_tokens:
            break
        kept_calls.append(call)
        used += call_tokens
    return text, kept_calls, True


def cap_message(msg: dict, choice: dict, max_tokens: int | None) -> bool:
    """Apply delivery caps to an OpenAI response message in place."""
    text, calls, capped = cap_delivery(
        msg.get("content") or "", msg.get("tool_calls"), max_tokens
    )
    if capped:
        msg["content"] = text if (text or not calls) else None
        if calls:
            msg["tool_calls"] = calls
        else:
            msg.pop("tool_calls", None)
        choice["finish_reason"] = "length"
    return capped


def delivery_note(problem: str, max_tokens: int | None) -> str:
    """Format the matching repair instruction without altering its template."""
    return DELIVERY_NOTES[problem].format(n=max_tokens or "")


async def guarded_chat(
    upstream: ChatClient,
    messages: list[dict],
    req: ProxyRequest,
    **chat_kwargs: Any,
) -> tuple[UpstreamReply, list[str]]:
    """Call upstream and repair unusable replies within the retry policy."""
    reply = await upstream.chat(messages, **chat_kwargs)
    problems: list[str] = []
    while delivery_guard_enabled() and len(problems) < delivery_max_retries():
        problem = delivery_problem(
            reply.finish_reason,
            reply.text or "",
            reply.tool_calls,
            req.max_tokens,
            has_tools=bool(chat_kwargs.get("tools")),
        )
        if not problem:
            break
        problems.append(problem)
        reply = await upstream.chat(
            messages
            + [
                {
                    "role": "user",
                    "content": delivery_note(problem, req.max_tokens),
                }
            ],
            **chat_kwargs,
        )
    return reply, problems
