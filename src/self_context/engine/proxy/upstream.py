"""OpenAI-compatible upstream client and offline protocol-aware mock."""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol

import httpx

from .ptypes import UpstreamReply
from .settings import RuntimeSettings, current_settings
from .sse import assemble_sse


def _with_priority(headers: dict, priority: str | None = None) -> dict:
    """Apply the configured router priority to upstream headers."""
    prio = (
        (
            current_settings().runtime.upstream_priority
            if priority is None
            else priority
        )
        .strip()
        .lower()
    )
    if prio in ("high", "low"):
        headers["x-router-priority"] = prio
    return headers


class ChatClient(Protocol):
    """Normalized chat interface shared by live and offline clients."""

    async def chat(self, messages: list[dict], **kwargs: Any) -> UpstreamReply:
        """Generate a reply with its original transport and usage data."""
        ...


class RawChatClient(ChatClient, Protocol):
    """Chat transport that can also forward unchanged OpenAI request bodies."""

    model: str

    async def raw(self, body: dict) -> tuple[int, dict | str]:
        """Return HTTP status and the original provider response."""
        ...


class UpstreamError(RuntimeError):
    """An upstream transport or response failed after its retry policy."""


class Upstream:
    """OpenAI-compatible chat completions, with the site proxy disabled."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        runtime: RuntimeSettings | None = None,
        stream: bool | None = None,
    ) -> None:
        """Configure model transport and retain a fixed retry policy."""
        runtime = runtime or current_settings().runtime
        self.priority = runtime.upstream_priority
        self.retries = runtime.upstream_retries
        self.stream = (
            os.environ.get("SELF_CONTEXT_UPSTREAM_STREAM") == "1"
            if stream is None
            else bool(stream)
        )
        # Must not be shorter than the harness's own read deadline: a proxy
        # timeout on a
        # long thinking turn surfaces to the harness as an error the direct path
        # would
        # not have produced. ACM uses 900 s.
        timeout = timeout or float(
            os.environ.get("SELF_CONTEXT_UPSTREAM_TIMEOUT", "900")
        )
        self.base_url = (
            base_url
            or runtime.upstream_url
            or os.environ.get("SELF_CONTEXT_UPSTREAM_URL")
            or "http://127.0.0.1:8000/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get(
            "SELF_CONTEXT_UPSTREAM_KEY", "EMPTY"
        )
        self.model = model or os.environ.get("SELF_CONTEXT_UPSTREAM_MODEL", "")
        # Provider-specific body fields, e.g. '{"chat_template_kwargs":
        # {"enable_thinking": false}}' for a Qwen server, whose thinking mode
        # would
        # otherwise route the whole reply -- operations included -- into
        # reasoning_content. Kept as configuration so DeepSeek needs no code
        # change.
        try:
            self.extra = json.loads(
                os.environ.get("SELF_CONTEXT_UPSTREAM_EXTRA") or "{}"
            )
        except (TypeError, ValueError):
            self.extra = {}
        # Leave connection-pool capacity to the upstream service and router.
        self._client = httpx.AsyncClient(
            timeout=timeout,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=None, max_keepalive_connections=200
            ),
        )

    async def aclose(self) -> None:
        """Release pooled HTTP connections owned by this client."""
        await self._client.aclose()

    def _headers(self) -> dict:
        return _with_priority(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            self.priority,
        )

    async def _send(
        self, body: dict, *, headers: dict | None = None
    ) -> httpx.Response:
        """Retry buffered requests on transport and transient HTTP failures."""
        retries = self.retries
        for attempt in range(retries + 1):
            try:
                response = await self._client.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    headers=self._headers() if headers is None else headers,
                )
            # Cancellation is a BaseException, outside this retry boundary.
            # Transport failures preserve the provider-independent retry policy.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:
                if attempt >= retries:
                    raise UpstreamError(f"{type(exc).__name__}: {exc}") from exc
            else:
                if attempt >= retries or not (
                    response.status_code >= 500 or response.status_code == 429
                ):
                    return response
            await asyncio.sleep(min(60, 2**attempt))
        raise UpstreamError("unreachable")

    async def _send_stream_as_json(
        self, body: dict, *, headers: dict | None = None
    ) -> tuple[int, dict | str]:
        """Stream an upstream completion internally to avoid idle timeouts."""
        send_body = dict(body, stream=True)
        if "stream_options" not in send_body:
            send_body["stream_options"] = {"include_usage": True}
        req_headers = self._headers() if headers is None else headers
        retries = self.retries
        for attempt in range(retries + 1):
            try:
                async with self._client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=send_body,
                    headers=req_headers,
                ) as response:
                    status = response.status_code
                    raw_bytes = b"".join(
                        [chunk async for chunk in response.aiter_bytes()]
                    )
                    content_type = response.headers.get(
                        "content-type", ""
                    ).lower()
            # Cancellation is a BaseException, outside this retry boundary.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:
                if attempt >= retries:
                    raise UpstreamError(f"{type(exc).__name__}: {exc}") from exc
            else:
                if status >= 500 or status == 429:
                    if attempt >= retries:
                        text = raw_bytes.decode("utf-8", "replace")
                        return status, text
                elif status >= 400 or "text/event-stream" not in content_type:
                    text = raw_bytes.decode("utf-8", "replace")
                    try:
                        return status, json.loads(text)
                    except ValueError:
                        return status, text
                else:
                    parsed = assemble_sse(raw_bytes)
                    if parsed["error_events"]:
                        err_msg = json.dumps(parsed["error_events"][0])
                        if attempt >= retries:
                            raise UpstreamError(
                                f"upstream stream error: {err_msg[:400]}"
                            )
                    else:
                        first = next(
                            (
                                ev
                                for ev in parsed["events"]
                                if isinstance(ev, dict)
                            ),
                            {},
                        )
                        finish = next(
                            (
                                choice.get("finish_reason")
                                for choice in reversed(parsed["choices"])
                                if choice.get("finish_reason")
                            ),
                            None,
                        )
                        assembled = parsed["message"]
                        msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": assembled["content"],
                        }
                        if assembled.get("reasoning_content"):
                            msg["reasoning_content"] = assembled[
                                "reasoning_content"
                            ]
                        if assembled.get("tool_calls"):
                            msg["tool_calls"] = assembled["tool_calls"]
                        usage = parsed["usage"] or {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                        }
                        return 200, {
                            "id": first.get("id", "chatcmpl-stream"),
                            "object": "chat.completion",
                            "created": first.get("created", 0),
                            "model": first.get("model", body.get("model")),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg,
                                    "finish_reason": finish
                                    or (
                                        "tool_calls"
                                        if assembled.get("tool_calls")
                                        else "stop"
                                    ),
                                }
                            ],
                            "usage": usage,
                        }
            await asyncio.sleep(min(60, 2**attempt))
        raise UpstreamError("unreachable")

    async def raw(self, body: dict) -> tuple[int, dict | str]:
        """Post an unchanged body and return status with JSON or raw text."""
        if self.stream and not body.get("stream"):
            return await self._send_stream_as_json(body)
        response = await self._send(body)
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, response.text

    def stream_raw(
        self, body: dict
    ) -> AbstractAsyncContextManager[httpx.Response]:
        """Async context manager streaming the upstream SSE bytes unchanged."""
        return self._client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=body,
            headers=self._headers(),
        )

    async def chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
        extra: dict | None = None,
        tools: list | None = None,
        tool_choice: object = None,
    ) -> UpstreamReply:
        """Generate a reply with its original transport and usage data."""
        body: dict = {"model": model or self.model, "messages": messages}
        if tools:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if stop:
            body["stop"] = stop
        if self.extra:
            body.update(self.extra)
        if extra:
            body.update(extra)
        if self.stream:
            status, payload = await self._send_stream_as_json(
                body, headers=self._headers()
            )
            if status >= 500 or status == 429:
                raise UpstreamError(f"upstream {status}: {str(payload)[:400]}")
            if status >= 400:
                err = UpstreamError(f"upstream {status}: {str(payload)[:400]}")
                err.request_body = body
                raise err
            if not isinstance(payload, dict):
                raise UpstreamError("Model provider returned invalid JSON")
            data = payload
        else:
            r = await self._send(body, headers=self._headers())
            if r.status_code >= 500 or r.status_code == 429:
                raise UpstreamError(f"upstream {r.status_code}: {r.text[:400]}")
            if r.status_code >= 400:
                err = UpstreamError(f"upstream {r.status_code}: {r.text[:400]}")
                # retain the rejected request in the trace
                err.request_body = body
                raise err
            data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        return UpstreamReply(
            text=msg.get("content") or "",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            # DeepSeek's reasoner and sglang's reasoning parser both split
            # thinking
            # into its own field. If the operations ever land there, the parser
            # sees
            # an empty reply and the method silently stops working -- so it is
            # captured and reported rather than dropped.
            reasoning=msg.get("reasoning_content") or "",
            raw=data,
            tool_calls=list(msg.get("tool_calls") or []),
            request_body=body,
        )


class MockUpstream:
    """Offline client that answers from the supplied protocol context."""

    def __init__(self, model: str = "mock") -> None:
        """Configure model transport and retain a fixed retry policy."""
        self.model = model
        self.calls: list[list[dict]] = []

    async def aclose(self) -> None:
        """Match the live-client lifecycle without network resources."""

    async def chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
        extra: dict | None = None,
        tools: list | None = None,
        tool_choice: object = None,
    ) -> UpstreamReply:
        """Generate a reply with its original transport and usage data."""
        # Offline replies are deterministic but accept the live chat interface.
        del model, max_tokens, temperature, stop, extra, tool_choice
        self.calls.append(messages)
        if tools:  # passthrough with declared tools: answer with a native call
            fn = tools[0].get("function", {})
            req = (fn.get("parameters") or {}).get("required") or []
            return UpstreamReply(
                text="",
                prompt_tokens=1,
                completion_tokens=1,
                tool_calls=[
                    {
                        "id": "call_mock",
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": json.dumps({k: "mock" for k in req}),
                        },
                    }
                ],
            )
        system = next(
            (m["content"] for m in messages if m["role"] == "system"), ""
        )
        user = next((m["content"] for m in messages if m["role"] == "user"), "")

        tool = None
        m = re.search(
            r"^\s{2}([A-Za-z_][A-Za-z0-9_.\-]*) \{", system, re.MULTILINE
        )
        if m:
            tool = m.group(1)
        required = re.search(r"required: (.+)$", system, re.MULTILINE)
        args = {}
        if required:
            for key in [
                k.strip() for k in required.group(1).split(",") if k.strip()
            ]:
                args[key] = "mock"

        n = len(re.findall(r'<step n="\d+"', user)) + len(
            re.findall(r'id="o\d+"', user)
        )
        wrapper = "graph" if "<graph>" in system else "operations"
        ops = ""
        if (
            "CONTEXT PROTOCOL" in system
            and "<commit>ACTION</commit>" in system
            and (wrapper == "graph" or "<operations>" in system)
        ):
            ops = (
                f"<{wrapper}>\n"
                f'  <node op="add" id="b{n + 1}" type="belief" parents="g">'
                f"mock note {n + 1}</node>\n"
                f"</{wrapper}>\n"
            )
        action = (
            f"{tool} {json.dumps(args, ensure_ascii=False)}"
            if tool
            else f"mock action {n + 1}"
        )
        text = f"{ops}<commit>{action}</commit>"
        return UpstreamReply(
            text=text,
            prompt_tokens=len(str(messages)) // 4,
            completion_tokens=len(text) // 4,
        )


async def _mock_raw(self, body: dict) -> tuple[int, dict]:
    """Wrap an offline reply in a provider-shaped response."""
    r = await self.chat(body.get("messages") or [], tools=body.get("tools"))
    msg = {
        "role": "assistant",
        "content": r.text or None,
        "reasoning_content": "mock reasoning",
    }
    if r.tool_calls:
        msg["tool_calls"] = [
            dict(
                c,
                function=dict(c["function"], arguments='{ "query" :  "mock" }'),
            )
            for c in r.tool_calls
        ]
    return 200, {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model"),
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": "tool_calls" if r.tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        },
        "system_fingerprint": "mock-fp",
    }


MockUpstream.raw = _mock_raw
