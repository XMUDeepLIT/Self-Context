"""Independent QC bridge: native compactor is auxiliary, not actor history.

Charge auxiliary requests against the SAME100 calls and128K delivery window.
Never mutate FoldAgent MAIN/BRANCH state, last_raw, tool observations or final.
"""

import copy
import time
import uuid
from typing import Any

import httpx

from baselines.context_policies.folding_bridge import (
    BridgeProtocol,
    MethodBudget,
    key,
    log,
    visible,
)
from baselines.context_policies.folding_bridge import (
    get_tokenizers as _get_tokenizers,
)
from baselines.folding.native_bridge_qc_v4 import (
    NativeSession as PreviousSession,
)

get_tokenizers = _get_tokenizers


def is_auxiliary(body: dict[str, Any]) -> bool:
    """Recognize the native compactor request without treating it as a turn."""
    m = body.get("messages") or []
    return (
        not body.get("tools")
        and len(m) == 2
        and m[0].get("role") == "system"
        and m[1].get("role") == "user"
        and visible(m[0].get("content")).startswith(
            "You are a context summarization assistant."
        )
        and "<conversation>" in visible(m[1].get("content"))
    )


class NativeSession(PreviousSession):
    """Charge native compactor calls without mutating the FoldAgent actor."""

    async def handle(self, body: dict[str, Any]) -> dict[str, Any]:
        """Route actor requests and charge auxiliary summary calls."""
        if self.bench != "qwenclaw" or not is_auxiliary(body):
            return await super().handle(body)
        async with self.lock:
            fingerprint = key(body)
            if fingerprint in self.cache:
                return self.cache[fingerprint]
            if self.failure is not None:
                raise self.failure
            if self.last_outer_message is None:
                raise BridgeProtocol(
                    "Auxiliary summary before actor initialization"
                )
            if self.api.calls >= self.max_calls:
                raise MethodBudget(
                    "Cumulative native model-call budget exhausted including auxiliary summaries"
                )
            delivery = copy.deepcopy(body)
            delivery.update(model=self.model, stream=False)
            delivery.pop("stream_options", None)
            delivery.pop("tool_choice", None)
            thinking = (delivery.get("chat_template_kwargs") or {}).get(
                "enable_thinking", True
            )
            native = self.native_tokenizer.apply_chat_template(
                delivery["messages"],
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
            remaining = 131072 - len(native)
            if remaining < 16:
                raise MethodBudget(
                    "Native 128K delivery window exhausted in auxiliary summary"
                )
            maximum = min(
                int(
                    delivery.pop("max_tokens", None)
                    or delivery.get("max_completion_tokens")
                    or 32768
                ),
                32768,
                remaining,
            )
            delivery["max_completion_tokens"] = maximum
            self.api.calls += 1
            event = {
                "time": time.time(),
                "call": self.api.calls,
                "request_id": uuid.uuid4().hex,
                "phase": "native_auxiliary",
                "actor_state_unchanged": True,
            }
            log(self.out / "requests.jsonl.gz", {**event, "request": delivery})
            try:
                if self.backend:
                    raw = await self.backend(delivery)
                else:
                    async with httpx.AsyncClient(
                        trust_env=False, timeout=900
                    ) as client:
                        response = await client.post(
                            __import__("os").environ["SELF_CONTEXT_MODEL_URL"],
                            json=delivery,
                            headers={"X-Session-ID": self.sid},
                        )
                        if response.is_error:
                            log(
                                self.out / "responses.jsonl.gz",
                                {
                                    **event,
                                    "http_status": response.status_code,
                                    "error_body": response.text,
                                },
                            )
                            response.raise_for_status()
                        raw = response.json()
                log(
                    self.out / "responses.jsonl.gz",
                    {**event, "upstream_response": raw},
                )
                self.cache[fingerprint] = raw
                log(
                    self.out / "native_auxiliary.jsonl.gz",
                    {**event, "native_compactor": True},
                )
                return raw
            except Exception as exc:
                log(
                    self.out / "auxiliary_errors.jsonl.gz",
                    {**event, "type": type(exc).__name__, "error": str(exc)},
                )
                raise
