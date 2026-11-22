"""Count model-template tokens and reproduce native context-window errors."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

_TOKENIZERS: dict[str, object] = {}
_POOL = ThreadPoolExecutor(8, thread_name_prefix="tokenize")


def _tokenizer(path: str):
    """Load and cache a tokenizer from the configured model directory."""
    if path not in _TOKENIZERS:
        # Exact counting needs the optional local tokenizer installation.
        # pylint: disable-next=import-outside-toplevel
        from transformers import AutoTokenizer

        _TOKENIZERS[path] = AutoTokenizer.from_pretrained(path)
    return _TOKENIZERS[path]


def _template_messages(messages: list) -> list:
    """Parse tool-call arguments as the model server does before rendering.

    Qwen's template iterates `arguments|items`, so OpenAI JSON-string arguments
    must be decoded before token counting for mini-swe-agent and CLM requests.
    """
    out = []
    for m in messages or []:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if calls:
            fixed = []
            for c in calls:
                fn = dict((c or {}).get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        fn["arguments"] = (
                            parsed
                            if isinstance(parsed, dict)
                            else {"value": parsed}
                        )
                    except ValueError:
                        fn["arguments"] = {"raw": args}
                fixed.append(dict(c, function=fn))
            m = dict(m, tool_calls=fixed)
        out.append(m)
    return out


_LOADING: dict[str, object] = {}


def preload(path: str) -> None:
    """Start loading a tokenizer in a background thread (once)."""
    if path not in _TOKENIZERS and path not in _LOADING:
        _LOADING[path] = _POOL.submit(_tokenizer, path)


def ready(path: str) -> bool:
    """Check whether the tokenizer has finished loading."""
    return path in _TOKENIZERS


def count_tokens(tokenizer_path: str, body: dict) -> int:
    """Prompt tokens exactly as the server's chat template renders them."""
    tok = _tokenizer(tokenizer_path)
    kw = dict(body.get("chat_template_kwargs") or {})
    ids = tok.apply_chat_template(
        _template_messages(body.get("messages") or []),
        tools=body.get("tools") or None,
        add_generation_prompt=True,
        tokenize=True,
        **kw,
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return len(ids)


def max_completion(body: dict) -> int:
    """Read the provider's requested completion-token allowance."""
    return int(body.get("max_completion_tokens") or body.get("max_tokens") or 0)


def maybe_oversize(raw_len: int, body: dict, window: int) -> bool:
    """Check whether the request may exceed the remaining model window.

    Every token occupies at least one request byte. The template allowance is
    2,000 bytes; requests below that bound skip exact token counting.
    """
    return raw_len + 2000 >= window - max_completion(body)


def error_body(n_input: int, n_completion: int, window: int) -> dict | None:
    """Return SGLang's original context-window error, if needed."""
    if n_input > window:
        msg = (
            f"The input ("
            f"{n_input}"
            f" tokens) is longer than the model's context length ("
            f"{window}"
            f" tokens)."
        )
    elif n_input + n_completion > window:
        msg = (
            f"Requested token count exceeds the model's maximum context "
            f"length of "
            f"{window}"
            f" tokens. You requested a total of "
            f"{n_input + n_completion}"
            f" tokens: "
            f"{n_input}"
            f" tokens from the input messages and "
            f"{n_completion}"
            f" tokens for the completion. Please reduce the number of "
            f"tokens in the input messages or the completion to fit within "
            f"the limit."
        )
    else:
        return None
    return {
        "object": "error",
        "message": msg,
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }


default_counter = count_tokens


async def check(
    loop,
    tokenizer_path: str,
    raw: bytes,
    body: dict,
    window: int,
    counter=None,
) -> dict | None:
    """Count the request and return the native context-window error, if any."""
    if not window or not maybe_oversize(len(raw), body, window):
        return None
    if counter is None:
        counter = count_tokens
    if counter is default_counter and not ready(tokenizer_path):
        preload(tokenizer_path)  # still loading: let the backend judge this one
        return None
    try:
        n = await loop.run_in_executor(_POOL, counter, tokenizer_path, body)
    # Unsupported tokenizer templates defer to the upstream validator.
    # a template the counter cannot render: let the server judge
    # pylint: disable-next=broad-exception-caught
    except Exception:  # noqa: BLE001
        return None
    return error_body(n, max_completion(body), window)


def main() -> None:
    """Count a JSON request with the configured local tokenizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", help="Local tokenizer directory")
    parser.add_argument("body", help="Chat-completion request JSON file")
    args = parser.parse_args()
    with open(args.body, encoding="utf-8") as request_file:
        print(count_tokens(args.tokenizer, json.load(request_file)))


if __name__ == "__main__":
    main()
