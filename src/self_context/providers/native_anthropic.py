"""Restore native Anthropic metadata and signed blocks.

The core receives conversation and tool data; the sidecar restores opaque
provider-signed blocks and native metadata for Anthropic requests and replies.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from self_context.engine.proxy.ptypes import UpstreamReply
from self_context.engine.proxy.session import Session, SessionStore
from self_context.protocols import codec_for
from self_context.protocols.base import CanonicalRequest, Content

from .base import ModelBackend, ProviderError
from .metadata import reconcile_stop, sum_counters

THINKING = {"thinking", "redacted_thinking"}


def _blocks(content: Any) -> list[dict]:
    """Normalize native content to an ordered list of blocks."""
    return (
        [{"type": "text", "text": content}]
        if isinstance(content, str)
        else content or []
    )


def _core_blocks(blocks: list[Content]) -> list[Content]:
    """Convert native blocks to the engine's portable message form."""
    output = []
    for block in blocks:
        if block.kind in THINKING:
            continue
        block.cache_control = None
        # Retain native-only fields in the sidecar.
        block.extras = {}
        if isinstance(block.content, list):
            block.content = _core_blocks(block.content)
        output.append(block)
    return output


class NativeSidecar:
    """A snapshot of the incoming native request and its provider replies."""

    def __init__(
        self,
        incoming: dict,
        canonical: CanonicalRequest,
        remembered: dict[str, list[dict]] | None = None,
    ):
        """Copy the incoming request and remembered reply bindings."""
        self.incoming = deepcopy(incoming)
        self.canonical = deepcopy(canonical)
        self.remembered = deepcopy(remembered or {})
        self.replies: list[dict] = []
        self.codec = codec_for("anthropic")
        self.openai = codec_for("openai")

    def core_request(self) -> dict:
        """Build the engine request while retaining native-only metadata."""
        request = deepcopy(self.canonical)
        request.extras = {}
        for message in request.messages:
            message.extras = {}
            message.content = _core_blocks(message.content)
            message.content_format = None
            texts = [block for block in message.content if block.kind == "text"]
            if len(texts) > 1:
                first = texts[0]
                first.text = "".join(block.text or "" for block in texts)
                message.content = [
                    block
                    for block in message.content
                    if block.kind != "text" or block is first
                ]
        for tool in request.tools or []:
            tool.extras, tool.cache_control = {}, None
        return self.openai.encode_request(request)

    def restore_request(self, native: dict) -> dict:
        """Reattach native content and metadata to the rewritten request."""
        native = deepcopy(native)
        # Restore native options; the core supplies messages, limits, and tools.
        for key, value in self.canonical.extras.items():
            native[key] = deepcopy(value)
        native["system"] = self._restore_system(native.get("system"))
        if native["system"] is None:
            native.pop("system")
        original_tools = {
            tool["name"]: tool for tool in self.incoming.get("tools", [])
        }
        for tool in native.get("tools") or []:
            original = original_tools.get(tool["name"], {})
            for key, value in original.items():
                if key not in tool or key == "cache_control":
                    tool[key] = deepcopy(value)
        original_messages = self.incoming["messages"]
        by_call, by_result = {}, {}
        for message in original_messages:
            blocks = _blocks(message["content"])
            for block in blocks:
                if block["type"] == "tool_use":
                    by_call[block["id"]] = blocks
                elif block["type"] == "tool_result":
                    by_result[block["tool_use_id"]] = block
        for message in native["messages"]:
            blocks = _blocks(message["content"])
            source = None
            for block in blocks:
                if block["type"] == "tool_use":
                    source = by_call.get(block["id"])
                    cached = self.remembered.get(block["id"])
                    if cached and not any(
                        b["type"] in THINKING for b in source or []
                    ):
                        prior = next(
                            (b for b in cached if b.get("id") == block["id"]),
                            {},
                        )
                        if prior.get("name") == block.get("name") and prior.get(
                            "input"
                        ) == block.get("input"):
                            source = cached
                    if source:
                        original = next(
                            (b for b in source if b.get("id") == block["id"]),
                            {},
                        )
                        self._restore_metadata(block, original)
                elif block["type"] == "tool_result":
                    self._restore_metadata(
                        block, by_result.get(block["tool_use_id"], {})
                    )
            if source is None and message["role"] == "assistant":
                text = "".join(
                    b.get("text", "") for b in blocks if b["type"] == "text"
                )
                source = next(
                    (
                        _blocks(m["content"])
                        for m in original_messages
                        if m["role"] == "assistant"
                        and text
                        and text
                        == "".join(
                            b.get("text", "")
                            for b in _blocks(m["content"])
                            if b["type"] == "text"
                        )
                    ),
                    None,
                )
            # Preserve opaque signed blocks in their original relative order.
            if source and not any(
                block["type"] in THINKING for block in blocks
            ):
                blocks = self._weave(source, blocks)
            for block in blocks:
                if block["type"] in {"text", "image"}:
                    field = "text" if block["type"] == "text" else "source"
                    for original_message in original_messages:
                        for original in _blocks(original_message["content"]):
                            if original.get("type") == block[
                                "type"
                            ] and original.get(field) == block.get(field):
                                self._restore_metadata(block, original)
            message["content"] = blocks
        return native

    @classmethod
    def _restore_metadata(cls, block: dict, original: dict) -> None:
        # Restore metadata while retaining core-edited content and inputs.
        """Restore metadata on retained native content."""
        for key, value in original.items():
            if key not in {
                "type",
                "text",
                "content",
                "input",
                "id",
                "tool_use_id",
                "name",
            }:
                block[key] = deepcopy(value)
        current, source = block.get("content"), original.get("content")
        if isinstance(current, list) and isinstance(source, list):
            for child in current:
                for prior in source:
                    field = "source" if child.get("type") == "image" else "text"
                    if child.get("type") == prior.get("type") and child.get(
                        field
                    ) == prior.get(field):
                        cls._restore_metadata(child, prior)
                        break

    def _restore_system(self, system):
        """Restore native system-block metadata in the provider request."""
        if system is None:
            return None
        blocks = deepcopy(_blocks(system))
        originals = _blocks(self.incoming.get("system"))
        # Core appends its protocol to the system text. Split off the exact
        # original prefix to retain its cache boundary without caching new text.
        remaining = "".join(b.get("text", "") for b in blocks)
        prefix = "".join(b.get("text", "") for b in originals)
        if originals and remaining.startswith(prefix):
            tail = remaining[len(prefix) :]
            return deepcopy(originals) + (
                [{"type": "text", "text": tail}] if tail else []
            )
        return blocks

    def core_response(self, native: dict) -> dict:
        """Convert a native reply to the engine's OpenAI-shaped response."""
        self.codec.decode_response(
            native
        )  # validate before adapting provider data
        self.replies.append(deepcopy(native))
        safe = deepcopy(native)
        thinking = [b for b in safe["content"] if b["type"] in THINKING]
        safe["content"] = [
            b for b in safe["content"] if b["type"] not in THINKING
        ]
        if not safe["content"]:
            safe["content"] = [{"type": "text", "text": ""}]
        canonical = self.codec.decode_response(safe)
        canonical.message.content_format = None
        canonical.extras, canonical.message.extras = {}, {}
        if canonical.usage:
            canonical.usage.extras = {}
        for block in canonical.message.content:
            block.cache_control, block.extras = None, {}
        normalized = self.openai.encode_response(canonical)
        msg = normalized["choices"][0]["message"]
        if isinstance(msg.get("content"), list):
            msg["content"] = (
                "".join(b.get("text", "") for b in msg["content"]) or None
            )
        if thinking:
            msg["reasoning_content"] = "".join(
                b.get("thinking", "") for b in thinking
            )
        normalized.setdefault("created", 0)
        return normalized

    def harness_response(self, core: dict) -> dict:
        """Combine the core action and text with opaque provider blocks."""
        canonical = self.openai.decode_response(
            reconcile_stop(self._without_reasoning(core))
        )
        encoded = self.codec.encode_response(canonical)
        if not self.replies:
            return encoded
        actual = deepcopy(self.replies[-1])
        actual["content"] = self._weave(actual["content"], encoded["content"])
        actual["stop_reason"] = encoded["stop_reason"]
        actual["stop_sequence"] = encoded.get("stop_sequence")
        # Account for all native model calls, including cached input.
        actual["usage"] = sum_counters(
            [reply.get("usage") or {} for reply in self.replies]
        )
        return actual

    @classmethod
    def _weave(cls, original: list[dict], rendered: list[dict]) -> list[dict]:
        """Reinsert native blocks around rewritten portable content."""
        pending, result = deepcopy(rendered), []
        for block in original:
            if block["type"] in THINKING:
                result.append(deepcopy(block))
                continue
            index = next(
                (
                    i
                    for i, candidate in enumerate(pending)
                    if candidate["type"] == block["type"]
                    and (
                        block["type"] != "tool_use"
                        or candidate.get("id") == block.get("id")
                    )
                ),
                None,
            )
            if index is not None:
                current = pending.pop(index)
                cls._restore_metadata(current, block)
                result.append(current)
        return result + pending

    @staticmethod
    def _without_reasoning(core: dict) -> dict:
        """Remove private reasoning from a response copy."""
        core = deepcopy(core)
        core["choices"][0]["message"].pop("reasoning_content", None)
        return core

    def update_bindings(self, target: dict[str, list[dict]]) -> None:
        """Commit native reply bindings after a successful context turn."""
        for reply in self.replies:
            for block in reply["content"]:
                if block["type"] == "tool_use":
                    target[block["id"]] = deepcopy(reply["content"])


class BoundAnthropicBackend(ModelBackend):
    """Request-local sidecar adapter over a shared backend."""

    protocol = "anthropic"

    def __init__(self, backend, sidecar: NativeSidecar):
        """Bind this request's native sidecar to the shared provider backend."""
        self.backend, self.sidecar = backend, sidecar
        self.model, self.max_tokens = backend.model, backend.max_tokens

    async def raw(self, body):
        """Restore native fields and capture the provider reply."""
        canonical = self.sidecar.openai.decode_request(body)
        canonical.stream = False
        canonical.model = self.model or canonical.model
        canonical.max_tokens = canonical.max_tokens or self.max_tokens
        native = self.sidecar.restore_request(
            self.sidecar.codec.encode_request(canonical)
        )
        status, data = await self.backend.native_raw(native)
        if status >= 400:
            raise ProviderError(status)
        return status, self.sidecar.core_response(data)

    async def chat(
        self,
        messages,
        *,
        model=None,
        max_tokens=None,
        temperature=None,
        stop=None,
        extra=None,
        tools=None,
        tool_choice=None,
    ):
        """Generate through this request's native sidecar."""
        body = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
        }
        for key, value in (
            ("temperature", temperature),
            ("stop", stop),
            ("tools", tools),
            ("tool_choice", tool_choice),
        ):
            if value is not None:
                body[key] = value
        body.update(self.backend.extra)
        body.update(extra or {})
        _, data = await self.raw(body)
        msg, usage = data["choices"][0]["message"], data.get("usage") or {}
        return UpstreamReply(
            text=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            raw=data,
            tool_calls=list(msg.get("tool_calls") or []),
            request_body=body,
        )

    async def aclose(self):
        # The factory closes the shared backend.
        """Leave the shared provider under gateway ownership."""
        return


class ResolvedStore:
    """Reuse a resolved session for pipeline operations."""

    def __init__(self, store: SessionStore, session: Session, match: str):
        """Retain the session already resolved for this native request."""
        self.store, self.session, self.match = store, session, match

    def resolve(self, *unused_args, **unused_kwargs):
        """Return the session already resolved for this native request."""
        return self.session, self.match

    def register(self, *args, **kwargs):
        """Register the delivered conversation in the shared store."""
        return self.store.register(*args, **kwargs)

    def begin(self, session):
        """Delegate request ownership to the underlying session store."""
        return self.store.begin(session)

    def end(self, session):
        """Release request ownership in the underlying session store."""
        return self.store.end(session)
