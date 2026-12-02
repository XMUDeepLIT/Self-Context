"""Native SSE byte capture, delta assembly, and full-trace recording."""

from __future__ import annotations

import base64
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field

from self_context.engine.proxy.adapters import commit_from_upstream_calls
from self_context.engine.proxy.ptypes import TurnResult, UpstreamReply
from self_context.engine.proxy.settings import (
    ContextSettings,
    current_settings,
    use_settings,
)
from self_context.engine.proxy.sse import assemble_sse


def b64(data: bytes) -> str:
    """Encode captured wire bytes as ASCII base64."""
    return base64.b64encode(data).decode("ascii")


def sha256(data: bytes) -> str:
    """Hash the captured bytes for trace correlation."""
    return hashlib.sha256(data).hexdigest()


@dataclass
class StreamEvidence:
    """Capture streamed provider bytes and reconstruct the original reply."""

    source_request: dict
    provider_request_bytes: bytes | None
    status: int | None = None
    provider_chunks: list[bytes] = field(default_factory=list)
    harness_chunks: list[bytes] = field(default_factory=list)
    provider_eof: bool = False
    error: str | None = None
    origin: str = "live-captured-SSE"
    context_settings: ContextSettings = field(
        default_factory=current_settings, repr=False
    )
    wire_capture: dict | None = None
    sources: list[dict] = field(default_factory=list)
    provider_body_format: str = "decoded-sse"
    harness_body_format: str = "decoded-sse"
    harness_observed: bool = True

    _parsed_bytes: bytes | None = field(default=None, init=False, repr=False)
    _parsed: dict | None = field(default=None, init=False, repr=False)

    def assembled(self) -> dict:
        """Reuse parsing until captured provider bytes change.

        Return an independent value so consumers cannot mutate cached evidence.
        """
        provider = b"".join(self.provider_chunks)
        if self._parsed is None or self._parsed_bytes != provider:
            self._parsed = assemble_sse(provider)
            self._parsed_bytes = provider
        return deepcopy(self._parsed)

    def provider_body(self) -> dict | None:
        """Decode the actual request bytes sent to the provider."""
        if self.provider_request_bytes is None:
            return None
        try:
            body = json.loads(self.provider_request_bytes)
        except (ValueError, UnicodeError):
            return None
        return body if isinstance(body, dict) else None

    def raw(self) -> dict:
        """Return the captured raw response representation."""
        provider, harness = (
            b"".join(self.provider_chunks),
            b"".join(self.harness_chunks),
        )
        parsed = self.assembled()
        usage = parsed["usage"]
        return {
            "record_kind": (
                "captured-openai-sse"
                if self.provider_body_format == "decoded-sse"
                else "captured-http-error"
            ),
            "record_origin": self.origin,
            "choices_representation": (
                "captured-stream-choice-fragments-not-nonstream-response"
            ),
            "choices": parsed["choices"],
            "events": parsed["events"],
            "assembled_message": parsed["message"],
            "assembled_message_is_verbatim_response": False,
            "usage": usage,
            "usage_reporting": "reported" if usage is not None else "unknown",
            "unknown_usage_fields": [
                key
                for key in ("prompt_tokens", "completion_tokens")
                if usage is None or key not in usage
            ],
            "source_request": deepcopy(self.source_request),
            "provider_request_bytes_base64": (
                b64(self.provider_request_bytes)
                if self.provider_request_bytes is not None
                else None
            ),
            "provider_request_capture": (
                "actual-httpx-request-body"
                if self.provider_request_bytes is not None
                else "not-captured"
            ),
            "provider_status": self.status,
            "provider_eof": self.provider_eof,
            "done_observed": parsed["done_observed"],
            "error_events": parsed["error_events"],
            "error": self.error,
            "provider_sse_decoded_bytes_base64": b64(provider),
            "provider_sse_decoded_sha256": sha256(provider),
            "harness_sse_decoded_bytes_base64": b64(harness),
            "harness_sse_decoded_sha256": sha256(harness),
            "provider_body_format": self.provider_body_format,
            "harness_body_format": self.harness_body_format,
            "harness_response_observed": self.harness_observed,
            "harness_capture_point": (
                "offered-to-ASGI-not-client-acknowledged"
                if self.harness_observed
                else "not-observed"
            ),
            "provider_wire_capture": deepcopy(self.wire_capture),
            "recovery_sources": deepcopy(self.sources),
        }

    def reply(self) -> UpstreamReply:
        """Return the assembled reply with its recorded usage."""
        raw = self.raw()
        message, usage = raw["assembled_message"], raw["usage"] or {}
        return UpstreamReply(
            text=message["content"] or "",
            reasoning=message["reasoning_content"],
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            raw=raw,
            tool_calls=list(message["tool_calls"] or []),
            request_body=self.provider_body(),
        )

    def result(self, req, session, match: str) -> TurnResult:
        """Summarize the completed stream without inventing missing usage."""
        reply = self.reply()
        result = TurnResult(
            commit=commit_from_upstream_calls(reply),
            reply=reply,
            mode=req.mode,
            session_id=session.session_id,
            session_match=match,
            n_ops=0,
        )
        result.upstream_bodies, result.upstream_raws = (
            [self.provider_body()],
            [reply.raw],
        )
        return result

    def record_full(self, req, session, match: str, row: dict) -> None:
        """Write evidence using the policy captured when the stream was opened.

        Streaming and cancellation callbacks can run after the route's settings
        scope ends, including when the response is closed before iteration.
        """
        if not self.context_settings.runtime.full_trace_path:
            return
        # Import the full-record writer only when recording is enabled.
        # Avoid an engine/stream-evidence import cycle.
        # pylint: disable-next=import-outside-toplevel
        from self_context.engine.proxy.pipeline import write_full_trace

        with use_settings(self.context_settings):
            write_full_trace(
                req, session, self.result(req, session, match), row
            )
