"""Native Harbor/OpenClaw context-policy bridge; no alternate tool executor."""

import asyncio
import copy
import json
import os
import pathlib
import time
from typing import Any

from baselines.context_policies.controllers import (
    Context,
    MethodBudget,
    ProtocolFailure,
    key,
    log,
    tokenizer,
)
from baselines.context_policies.controllers import (
    InfrastructureFailure as _InfrastructureFailure,
)

InfrastructureFailure = _InfrastructureFailure
BridgeProtocol = ProtocolFailure


def get_tokenizers(model: str) -> tuple[Any, Any]:
    """Use the same native tokenizer for actor and policy token accounting."""
    native_tokenizer = tokenizer(model)
    return native_tokenizer, native_tokenizer


def text(content: Any) -> str:
    """Extract visible text from plain or multipart native message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return ""


def payload(call: dict[str, Any]) -> tuple[str, Any]:
    """Normalize JSON arguments for strict native tool-call identity checks."""
    function = call["function"]
    arguments = function["arguments"]
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    return function["name"], arguments


class NativeSession:
    """Reconcile native results with persistent context-policy state."""

    def __init__(self, sid, body, bench, out, *unused, **kw):
        """Bind one native task history to its persistent actor state."""
        del unused, kw  # Keep the common bridge constructor interface.
        self.sid = sid
        self.bench = bench
        self.out = pathlib.Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.method = os.environ["NB_METHOD"]
        self.cache = {}
        self.lock = asyncio.Lock()
        self.last = None
        self.failure = None
        cap = min(
            32768,
            int(
                body.get("max_tokens")
                or body.get("max_completion_tokens")
                or 32768
            ),
        )
        self.ctx = Context(
            self.method,
            body["model"],
            body["messages"],
            body.get("tools") or [],
            self.out,
            sid,
            max_output=cap,
            native_template=body,
        )
        (self.out / "manifest.json").write_text(
            json.dumps(
                {
                    "created": time.time(),
                    "sid": sid,
                    "method": self.method,
                    "model": body["model"],
                    "benchmark": bench,
                    "common_call_budget": 100,
                    "native_window": 131072,
                    "status": "initialized",
                },
                indent=2,
            )
        )

    def delta(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Return genuine messages after the previous assistant reply."""
        expected = self.last.get("tool_calls") or []
        expected_ids = {c["id"] for c in expected}
        for i in range(len(body["messages"]) - 1, -1, -1):
            m = body["messages"][i]
            if m.get("role") != "assistant":
                continue
            received = m.get("tool_calls") or []
            received_ids = {c["id"] for c in received}
            mapping = None
            if (
                expected_ids
                and expected_ids == received_ids
                and all(
                    payload(c)
                    == payload(next(x for x in received if x["id"] == c["id"]))
                    for c in expected
                )
            ):
                mapping = {c["id"]: c["id"] for c in expected}
            elif (
                self.bench == "qwenclaw"
                and expected_ids
                and len(expected_ids) == len(received_ids)
            ):
                normalized = {c["id"].replace("_", ""): c for c in expected}
                if (
                    len(normalized) == len(expected_ids)
                    and set(normalized) == received_ids
                    and all(
                        payload(normalized[c["id"]]) == payload(c)
                        for c in received
                    )
                ):
                    mapping = {k: c["id"] for k, c in normalized.items()}
            elif (
                not expected_ids
                and not received_ids
                and text(m.get("content")).strip()
                == text(self.last.get("content")).strip()
            ):
                return copy.deepcopy(body["messages"][i + 1 :])
            if mapping is None:
                continue
            delta = copy.deepcopy(body["messages"][i + 1 :])
            seen = set()
            for item in delta:
                if item.get("role") == "tool":
                    original = item.get("tool_call_id")
                    if original not in mapping or original in seen:
                        raise ProtocolFailure(
                            "Unrecognized or duplicate native tool result"
                        )
                    seen.add(original)
                    item["tool_call_id"] = mapping[original]
            if seen != set(mapping):
                raise ProtocolFailure("Missing genuine native tool results")
            return delta
        log(
            self.out / "history_mismatch.jsonl.gz",
            {"expected": self.last, "received": body["messages"]},
        )
        raise ProtocolFailure(
            "Native history rewritten; never fabricate "
            "observations or silently restart"
        )

    async def handle(self, body: dict[str, Any]) -> dict[str, Any]:
        """Serialize continuations and reuse duplicate request responses."""
        async with self.lock:
            k = key(body)
            if k in self.cache:
                return self.cache[k]
            if self.failure is not None:
                raise self.failure
            try:
                if self.last is not None:
                    delta = self.delta(body)
                    if not delta:
                        raise ProtocolFailure(
                            "No new genuine observation/user turn"
                        )
                    if self.last.get("tool_calls") or self.method == "mem1":
                        await self.ctx.observe(delta)
                    else:
                        self.ctx.history += delta
                reply = await self.ctx.sample()
                self.last = copy.deepcopy(reply["choices"][0]["message"])
                self.cache[k] = reply
                (self.out / "status.json").write_text(
                    json.dumps(
                        {
                            "time": time.time(),
                            "model_calls": self.ctx.calls,
                            "native_turns": self.ctx.iteration,
                            "summaries": self.ctx.summaries,
                            "memory_updates": len(
                                self.ctx.debug["memory_events"]
                            ),
                            "last_response_has_tools": bool(
                                self.last.get("tool_calls")
                            ),
                        },
                        indent=2,
                    )
                )
                return reply
            except BaseException as e:
                self.failure = e
                log(
                    self.out / "failure.jsonl.gz",
                    {
                        "time": time.time(),
                        "type": type(e).__name__,
                        "error": str(e),
                        "model_calls": self.ctx.calls,
                        "is_method_budget": isinstance(e, MethodBudget),
                    },
                )
                raise
