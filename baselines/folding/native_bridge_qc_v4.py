"""QC-only lifecycle correction: preserve folded MAIN across genuine user turns.

Unchanged official FoldAgent per turn; cumulative model-call/window/native task
budgets are NOT reset. No caller-history reconstruction or silent fresh restart.
"""

import asyncio
import copy
import gzip
import hashlib
import json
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
    NativeSession as BaseSession,
)


class NativeSession(BaseSession):
    """Carry the genuine folded MAIN checkpoint across QwenClaw user turns."""

    def __init__(self, *args, **kwargs):
        """Bind one native task history to its persistent actor state."""
        self.finished_main_chat = None
        self.native_user_turn = 1
        super().__init__(*args, **kwargs)

    async def run(self) -> None:
        """Save the completed MAIN checkpoint for the next native user turn."""
        await super().run()
        if (
            self.bench != "qwenclaw"
            or not self.terminal
            or self.failure is not None
        ):
            return
        with gzip.open(self.out / "official.jsonl.gz", "rt") as stream:
            record = json.loads(list(stream)[-1])
        main = [o for o in record["outputs"] if o.get("agent_name") == "main"]
        if len(main) != 1:
            raise BridgeProtocol(
                "Cannot uniquely identify finished official MAIN checkpoint"
            )
        self.finished_main_chat = copy.deepcopy(main[0]["messages"])

    def delta(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Accept exact history or plain-text boundary whitespace changes."""
        try:
            return super().delta(body)
        except BridgeProtocol:
            # OpenClaw may strip boundary whitespace in a plain final text.
            # Never relax
            # tool names/arguments, observations, or non-whitespace text
            # differences.
            last = self.last_outer_message or {}
            if last.get("tool_calls"):
                raise
            for i in range(len(body["messages"]) - 1, -1, -1):
                message = body["messages"][i]
                if (
                    message.get("role") == "assistant"
                    and not message.get("tool_calls")
                    and visible(message.get("content")).strip()
                    == visible(last.get("content")).strip()
                ):
                    log(
                        self.out / "text_boundary_normalization.jsonl.gz",
                        {
                            "rule": "OpenClaw plain assistant boundary whitespace only"
                        },
                    )
                    return body["messages"][i + 1 :]
            raise

    async def handle(self, body: dict[str, Any]) -> dict[str, Any]:
        """Continue MAIN without resetting cumulative calls or tool budgets."""
        async with self.lock:
            fingerprint = key(body)
            if fingerprint in self.cache:
                return self.cache[fingerprint]
            if self.failure is not None:
                raise self.failure
            if self.bench == "qwenclaw" and self.terminal:
                await self.task
                if self.failure is not None:
                    raise self.failure
                if self.finished_main_chat is None:
                    raise BridgeProtocol(
                        "Missing genuine completed MAIN checkpoint"
                    )
                delta = self.delta(body)
                if not delta or any(m.get("role") != "user" for m in delta):
                    raise BridgeProtocol(
                        "New QC turn requires genuine user messages after exact previous assistant"
                    )
                if self.api.calls >= self.max_calls:
                    raise MethodBudget(
                        "Cumulative native model-call budget exhausted across user turns"
                    )
                checkpoint = copy.deepcopy(self.finished_main_chat)
                self.initial_chat = checkpoint + [
                    self.codec.fixed_message(m) for m in delta
                ]
                log(
                    self.out / "native_turn_continuation.jsonl.gz",
                    {
                        "native_user_turn": self.native_user_turn + 1,
                        "previous_model_calls": self.api.calls,
                        "remaining_model_calls": self.max_calls
                        - self.api.calls,
                        "checkpoint_sha256": hashlib.sha256(
                            json.dumps(checkpoint, sort_keys=True).encode()
                        ).hexdigest(),
                        "genuine_user_messages": len(delta),
                        "private_main_preserved": True,
                    },
                )
                self.native_user_turn += 1
                self.terminal = False
                self.last_outer_message = None
                self.api.main_uid = None
                self.api.last_uid = None
                self.api.last_native_error = None
                self.api.http = httpx.AsyncClient(trust_env=False, timeout=900)
                self.task = asyncio.create_task(self.run())
            elif self.last_outer_message is not None:
                delta = self.delta(body)
                if not delta:
                    raise BridgeProtocol(
                        "Missing genuine native tool observations"
                    )
                await self.incoming.put(delta)
            reply = await self.outgoing.get()
            if isinstance(reply, BaseException):
                raise reply
            self.cache[fingerprint] = reply
            return reply
