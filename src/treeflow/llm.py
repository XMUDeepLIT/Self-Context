"""OpenAI-compatible client and token accounting for Qwen inference."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from openai import OpenAI

# Output limits account for each environment's action format and graph
# operations.
MAX_TOKENS = {
    "native": 192,
    "flat_xml": 256,
    "treeflow": 896,
    "treeflow2": 896,
    # BrowseComp-Plus: Qwen writes its trained multi-line tool-call form,
    # so the newline stop used on ALFWorld would cut it after the opening
    # <tool_call> tag and lose the call entirely.
    "bcp:native": 1024,
    "bcp:flat_xml": 1024,
    "bcp:treeflow": 1024,
    "bcp:treeflow2": 1024,
    # AppWorld actions are multi-line Python, so every arm needs room for
    # a code block; the treeflow arms need that plus their operations.
    "appworld:native": 640,
    "appworld:flat_xml": 640,
    "appworld:treeflow": 1280,
    "appworld:treeflow2": 1280,
}
STOPS = {
    "native": ["\n"],
    "flat_xml": ["</commit>"],
    "treeflow": ["</commit>"],
    "treeflow2": ["</commit>"],
    "bcp:native": [],
    "bcp:flat_xml": ["</commit>"],
    "bcp:treeflow": ["</commit>"],
    "bcp:treeflow2": ["</commit>"],
    "appworld:native": [],
    "appworld:flat_xml": ["</commit>"],
    "appworld:treeflow": ["</commit>"],
    "appworld:treeflow2": ["</commit>"],
}


class ContextOverflow(RuntimeError):
    """The prompt no longer fits and cannot succeed by retrying."""


@dataclass
class Reply:
    """Generated content and usage reported by one model call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency: float
    # sglang splits a <think> block out of `content` into its own field. With
    # enable_thinking=false this is always empty; if it ever is not, the turn's
    # operations went into the reasoning channel and never reached the parser.
    reasoning: str = ""


class LM:
    """Synchronous model client with retry and context-overflow handling."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        seed: int = 100,
        max_retries: int = 5,
        api_key: str = "EMPTY",
    ) -> None:
        # Ignore host proxy settings for inference requests.
        """Configure sampling and the model HTTP connection pool."""
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=300.0,
            http_client=httpx.Client(
                trust_env=False,
                timeout=300.0,
                limits=httpx.Limits(
                    max_connections=64, max_keepalive_connections=32
                ),
            ),
        )
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_retries = max_retries

    def generate(self, messages: list[dict], arm: str) -> Reply:
        """Generate an arm-specific reply with transient-failure retries."""
        stop = STOPS[arm]
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.time()
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    seed=self.seed,
                    max_tokens=MAX_TOKENS[arm],
                    stop=stop,
                    extra_body={
                        "chat_template_kwargs": {"enable_thinking": False}
                    },
                )
                msg = resp.choices[0].message
                text = msg.content or ""
                reasoning = getattr(msg, "reasoning_content", None) or ""
                # `stop` strings are normally not returned, so put the closing
                # tag
                # back for the parser. Some servers return a PREFIX of the stop
                # string
                # instead of nothing; strip any such fragment first, or
                # appending
                # produces "</commit</commit>" and the tag leaks into the
                # action.
                if (
                    resp.choices[0].finish_reason == "stop"
                    and stop
                    and stop[0].startswith("</")
                ):
                    tag = stop[0]
                    stripped = text.rstrip()
                    for n in range(len(tag), 0, -1):
                        if stripped.endswith(tag[:n]):
                            stripped = stripped[: len(stripped) - n]
                            break
                    text = stripped + tag
                usage = resp.usage
                return Reply(
                    text=text,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0),
                    completion_tokens=getattr(usage, "completion_tokens", 0),
                    latency=time.time() - t0,
                    reasoning=reasoning,
                )
            # Provider failures retain the established context-overflow and
            # retry handling.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:
                text = str(exc)
                if "longer than the model" in text or "context length" in text:
                    raise ContextOverflow(text) from exc
                last_error = exc
                time.sleep(min(2**attempt, 30))
        raise RuntimeError(
            f"LM failed after {self.max_retries} attempts: {last_error}"
        )
