"""Drop-in FastAPI gateway decoupling agent harnesses from upstream providers.

Any OpenAI (``/v1/chat/completions``) or Anthropic (``/v1/messages``) client can
point its ``base_url`` at a ``create_app(GatewayConfig(...))`` instance without
changing agent loop code or tool implementations:

    Agent Harness (OpenAI or Anthropic wire)
           │
           ▼
    [Self-Context Gateway]  ── SessionStore + Graph G_t + Fold set F_t
           │
           ▼
    Model Provider (OpenAI-compatible vLLM/SGLang or Anthropic Messages API)

Modes can be selected globally via ``GatewayConfig.default_mode``, per-request
via ``X-Self-Context-Mode``, or via a ``+<mode>`` model suffix (e.g.,
``Qwen3.8-27B+self_context`` or ``Qwen3.8-27B+passthrough``).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import secrets
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from self_context.engine.proxy.adapters import (
    build_openai_response,
    parse_anthropic_request,
    parse_openai_request,
)
from self_context.engine.proxy.checkpoint import SessionCheckpoint
from self_context.engine.proxy.disconnect import CancelOnDisconnect
from self_context.engine.proxy.pipeline import passthrough_openai, run_turn
from self_context.engine.proxy.ptypes import MODES, pick_mode
from self_context.engine.proxy.record import Recorder
from self_context.engine.proxy.rewrite import DEFAULT_BUDGET
from self_context.engine.proxy.session import SessionStore
from self_context.engine.proxy.settings import (
    ContextSettings,
    current_settings,
    use_settings,
)
from self_context.engine.proxy.sse import (
    anthropic_stream,
    event,
    openai_stream,
)
from self_context.engine.proxy.upstream import UpstreamError

from .protocols import ProtocolError, codec_for
from .providers import (
    AnthropicBackend,
    ModelBackend,
    OpenAIBackend,
    ProviderError,
    WireTrace,
)
from .providers.full_journal import ASGIArchive, FullJournal
from .providers.metadata import reconcile_stop, restore_usage_details
from .providers.native_anthropic import (
    BoundAnthropicBackend,
    NativeSidecar,
    ResolvedStore,
)
from .providers.relay import ClosingStreamResponse, relay_openai
from .providers.transport import HTTPTransport


@dataclass(frozen=True)
class GatewayConfig:
    """Provider transport and app-local context policy for one gateway."""

    provider: str = "openai"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = field(default="EMPTY", repr=False)
    model: str = ""
    max_tokens: int | None = None
    anthropic_version: str = "2023-06-01"
    timeout: float = 900
    default_mode: str = "self_context"
    budget: int = DEFAULT_BUDGET
    audit_dir: str = ""
    trace_path: str | None = None
    gateway_api_key: str = field(default="", repr=False)
    session_file: str | None = None
    snapshot_interval: float = 60
    stream_keepalive: float = 15
    upstream_stream: bool = False
    context_settings: ContextSettings = field(default_factory=current_settings)
    provider_extra: dict = field(default_factory=dict)

    def __post_init__(self):
        """Validate the periodic session checkpoint and keepalive intervals."""
        if (
            not math.isfinite(self.snapshot_interval)
            or self.snapshot_interval <= 0
        ):
            raise ValueError(
                "Session snapshot_interval must be finite and positive"
            )
        if (
            not math.isfinite(self.stream_keepalive)
            or self.stream_keepalive < 0
        ):
            raise ValueError(
                "Stream keepalive interval must be finite and non-negative"
            )

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None
    ) -> GatewayConfig:
        """Convert launch configuration once without changing process state."""
        environ = os.environ if environ is None else environ
        provider = environ.get("SELF_CONTEXT_PROVIDER", "openai")
        try:
            provider_extra = json.loads(
                environ.get("SELF_CONTEXT_UPSTREAM_EXTRA") or "{}"
            )
        except (TypeError, ValueError):
            if provider == "anthropic":
                raise ValueError(
                    "SELF_CONTEXT_UPSTREAM_EXTRA must be a JSON object"
                ) from None
            provider_extra = {}
        if not isinstance(provider_extra, dict):
            # This validates a decoded environment string, not a Python API
            # type.
            raise ValueError(  # noqa: TRY004
                "SELF_CONTEXT_UPSTREAM_EXTRA must be a JSON object"
            )
        raw_max_tokens = environ.get("SELF_CONTEXT_MAX_OUTPUT_TOKENS") or (
            environ.get("SELF_CONTEXT_ANTHROPIC_MAX_TOKENS")
            if provider == "anthropic"
            else None
        )
        return cls(
            provider=provider,
            base_url=environ.get(
                "SELF_CONTEXT_UPSTREAM_URL", "http://127.0.0.1:8000/v1"
            ),
            api_key=environ.get("SELF_CONTEXT_UPSTREAM_KEY", "EMPTY"),
            model=environ.get("SELF_CONTEXT_UPSTREAM_MODEL", ""),
            max_tokens=int(raw_max_tokens) if raw_max_tokens else None,
            anthropic_version=environ.get(
                "SELF_CONTEXT_ANTHROPIC_VERSION", "2023-06-01"
            ),
            timeout=float(environ.get("SELF_CONTEXT_UPSTREAM_TIMEOUT", "900")),
            default_mode=environ.get("SELF_CONTEXT_MODE", "self_context"),
            budget=int(environ.get("SELF_CONTEXT_BUDGET", str(DEFAULT_BUDGET))),
            audit_dir=environ.get("SELF_CONTEXT_AUDIT_DIR", ""),
            trace_path=environ.get("SELF_CONTEXT_TRACE"),
            gateway_api_key=environ.get("GATEWAY_API_KEY", ""),
            session_file=environ.get("SELF_CONTEXT_SESSION_FILE")
            or (
                environ["SELF_CONTEXT_TRACE"] + ".sessions.pkl"
                if environ.get("SELF_CONTEXT_TRACE")
                else None
            ),
            snapshot_interval=float(
                environ.get("SELF_CONTEXT_SESSION_SNAPSHOT_INTERVAL", "60")
            ),
            stream_keepalive=float(
                environ.get("SELF_CONTEXT_SSE_KEEPALIVE", "15")
            ),
            upstream_stream=environ.get("SELF_CONTEXT_UPSTREAM_STREAM") == "1",
            context_settings=ContextSettings.from_environment(environ),
            provider_extra=provider_extra,
        )

    @classmethod
    def from_env(cls) -> GatewayConfig:
        """Read process configuration for the uvicorn factory entry point."""
        return cls.from_environment()


def _error(wire: str, status: int, message: str) -> JSONResponse:
    """Build a payload-free error in the harness's wire protocol."""
    kind = (
        "authentication_error"
        if status == 401
        else "invalid_request_error"
        if status == 400
        else "api_error"
    )
    payload = {"error": {"type": kind, "message": message}}
    if wire == "anthropic":
        payload["type"] = "error"
    return JSONResponse(payload, status_code=status)


def _session_headers(mode: str, session_id: str, match: str) -> dict[str, str]:
    """Build diagnostic response headers identifying the active session."""
    return {
        "X-Self-Context-Mode": mode,
        "X-Self-Context-Session": session_id,
        "X-Self-Context-Match": match,
    }


def _is_authorized(request: Request, wire: str, gateway_api_key: str) -> bool:
    """Compare harness credentials without exposing provider credentials."""
    if not gateway_api_key:
        return True
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    supplied = token if scheme.lower() == "bearer" else ""
    if wire == "anthropic":
        supplied = request.headers.get("x-api-key") or supplied
    return secrets.compare_digest(supplied.encode(), gateway_api_key.encode())


def _build_backend(
    config: GatewayConfig,
    audit: WireTrace,
    transport: httpx.AsyncBaseTransport | None,
) -> ModelBackend:
    """Construct the configured model provider backend."""
    options = {
        "base_url": config.base_url,
        "api_key": config.api_key,
        "timeout": config.timeout,
        "transport": transport,
        "trace": audit,
    }
    if config.provider == "openai":
        return OpenAIBackend(
            model=config.model,
            max_tokens=config.max_tokens,
            runtime=config.context_settings.runtime,
            stream_upstream=config.upstream_stream,
            extra=config.provider_extra,
            **options,
        )
    if config.max_tokens is None:
        raise ValueError("SELF_CONTEXT_ANTHROPIC_MAX_TOKENS is required")
    http = HTTPTransport(
        version=config.anthropic_version,
        retries=config.context_settings.runtime.upstream_retries,
        **options,
    )
    return AnthropicBackend(
        model=config.model,
        max_tokens=config.max_tokens,
        transport=http,
        extra=config.provider_extra,
    )


class ContextPolicyMiddleware:
    """Keep app policy bound through response streaming and cancellation."""

    def __init__(self, app: ASGIApp, *, settings: ContextSettings) -> None:
        """Bind the app's immutable policy without changing process defaults."""
        self.app = app
        self.settings = settings

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """Scope policy over the full ASGI exchange, including SSE cleanup."""
        with use_settings(self.settings):
            await self.app(scope, receive, send)


class _HeaderCapturingStore:
    """Capture session diagnostic headers as soon as a turn resolves them."""

    def __init__(self, store: SessionStore, headers: dict[str, str]) -> None:
        self.store = store
        self.headers = headers

    def resolve(self, *args, **kwargs):
        """Resolve the active session and record its diagnostic headers."""
        session, match = self.store.resolve(*args, **kwargs)
        self.headers.update(
            _session_headers(session.mode, session.session_id, match)
        )
        return session, match

    def get(self, session_id: str):
        """Look up an active session in the underlying store."""
        return self.store.get(session_id)

    def register(self, *args, **kwargs):
        """Register the delivered conversation in the underlying store."""
        return self.store.register(*args, **kwargs)

    def begin(self, session):
        """Mark the session in-flight in the underlying store."""
        return self.store.begin(session)

    def end(self, session):
        """Release the in-flight session in the underlying store."""
        return self.store.end(session)


def _sse_error_chunk(wire: str, message: str) -> str:
    """Frame an in-stream failure event after SSE headers have started."""
    err = {"type": "api_error", "message": message}
    if wire == "anthropic":
        return event("error", {"type": "error", "error": err})
    return "data: " + json.dumps({"error": err}, ensure_ascii=False) + "\n\n"


class _GatewayRuntime:
    """Request dispatcher binding session state, audit logs, and provider."""

    def __init__(
        self,
        *,
        config: GatewayConfig,
        backend: ModelBackend,
        store: SessionStore,
        recorder: Recorder,
        audit: WireTrace,
        checkpoint: SessionCheckpoint,
        native_bindings: dict[str, dict[str, list[dict]]],
    ) -> None:
        """Initialize the app-scoped gateway runtime."""
        self.config = config
        self.backend = backend
        self.store = store
        self.recorder = recorder
        self.audit = audit
        self.checkpoint = checkpoint
        self.native_bindings = native_bindings

    def authorized(self, request: Request, wire: str) -> bool:
        """Check request authorization for the given wire protocol."""
        return _is_authorized(request, wire, self.config.gateway_api_key)

    def prepare(self, req, request: Request):
        """Resolve context mode and attach explicit session hints."""
        req.model, req.mode = pick_mode(
            req.model,
            request.headers.get("x-self-context-mode"),
            self.config.default_mode,
        )
        req.session_key_hint = request.headers.get("x-self-context-session")
        req.episode_key = request.headers.get(
            "x-self-context-episode"
        ) or request.headers.get("x-session-id")
        return req

    async def native_anthropic(
        self, body: dict, request: Request, store: Any = None
    ):
        """Relay native Anthropic passthrough while recording its session."""
        active_store = self.store if store is None else store
        req = self.prepare(parse_anthropic_request(body), request)
        session, match = active_store.resolve(
            req.messages,
            req.mode,
            req.model,
            req.system,
            [tool.name for tool in req.tools],
            hint=req.session_key_hint,
            episode=req.episode_key,
        )
        session.n_turns += 1
        status, payload = await self.backend.native_raw(body)
        if status < 400:
            codec_for("anthropic").decode_response(payload)
            active_store.register(
                session,
                req.messages,
                {"role": "assistant", "content": payload["content"]},
            )
        usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
        self.recorder.turn(
            {
                "ts": time.time(),
                "wire": "anthropic",
                "mode": req.mode,
                "session_id": session.session_id,
                "session_match": match,
                "turn": session.n_turns,
                "upstream_status": status,
                "prompt_tokens": sum(
                    usage.get(key, 0)
                    for key in (
                        "input_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    )
                ),
                "completion_tokens": usage.get("output_tokens", 0),
            }
        )
        return (
            status,
            payload,
            _session_headers(req.mode, session.session_id, match),
        )

    async def native_method(
        self, body: dict, canonical, request: Request, store: Any = None
    ):
        """Run context management with native Anthropic payload bindings."""
        active_store = self.store if store is None else store
        sidecar = NativeSidecar(body, canonical)
        req = self.prepare(
            parse_openai_request(sidecar.core_request()), request
        )
        session, match = active_store.resolve(
            req.messages,
            req.mode,
            req.model,
            req.system,
            [tool.name for tool in req.tools],
            hint=req.session_key_hint,
            episode=req.episode_key,
        )
        for sid in list(self.native_bindings):
            if active_store.get(sid) is None:
                self.native_bindings.pop(sid)
        remembered = self.native_bindings.setdefault(session.session_id, {})
        sidecar.remembered = remembered.copy()
        bound = BoundAnthropicBackend(self.backend, sidecar)
        result = await run_turn(
            req,
            ResolvedStore(active_store, session, match),
            bound,
            self.recorder,
            self.config.budget,
        )
        sidecar.update_bindings(remembered)
        core = result.raw_openai or build_openai_response(
            result.commit,
            req,
            result.reply.prompt_tokens,
            result.reply.completion_tokens,
        )
        return (
            200,
            sidecar.harness_response(core),
            _session_headers(
                result.mode, result.session_id, result.session_match
            ),
        )

    async def _run_buffered(
        self,
        *,
        body: dict,
        canonical,
        request: Request,
        wire: str,
        mode: str,
        codec,
        core_body: dict | None,
        req,
        store: Any,
    ) -> tuple[int, Any, dict[str, str]]:
        """Execute a buffered turn and return status, payload, and headers."""
        if wire == "anthropic" and self.backend.protocol == "anthropic":
            if mode == "passthrough":
                return await self.native_anthropic(body, request, store=store)
            return await self.native_method(
                body, canonical, request, store=store
            )
        assert core_body is not None and req is not None
        if mode == "passthrough":
            req.raw_body = (
                dict(core_body, stream=False) if canonical.stream else core_body
            )
            status, payload, result = await passthrough_openai(
                req, store, self.backend, self.recorder
            )
        else:
            result = await run_turn(
                req,
                store,
                self.backend,
                self.recorder,
                self.config.budget,
            )
            status = 200
            payload = result.raw_openai or build_openai_response(
                result.commit,
                req,
                result.reply.prompt_tokens,
                result.reply.completion_tokens,
            )
        headers = (
            {}
            if result is None
            else _session_headers(
                result.mode, result.session_id, result.session_match
            )
        )
        if (
            status < 400
            and result is not None
            and (wire != "openai" or self.backend.protocol != "openai")
        ):
            payload = reconcile_stop(
                restore_usage_details(payload, result.upstream_raws)
            )
        if status < 400 and wire != "openai":
            payload = codec.encode_response(
                codec_for("openai").decode_response(payload)
            )
        return status, payload, headers

    async def handle(self, request: Request, wire: str):
        """Validate, dispatch, and record one harness request."""
        if not self.authorized(request, wire):
            return _error(wire, 401, "Invalid gateway credentials")
        body, payload = None, None
        try:
            try:
                body = await request.json()
            except (ValueError, UnicodeError):
                raise ProtocolError("Expected a JSON request object") from None
            self.audit.write(
                "audit.jsonl", stage="request", wire=wire, harness_request=body
            )
            codec = codec_for(wire)
            canonical = codec.decode_request(body)
            _, mode = pick_mode(
                canonical.model,
                request.headers.get("x-self-context-mode"),
                self.config.default_mode,
            )
            core_body, req = None, None
            if not (
                wire == "anthropic" and self.backend.protocol == "anthropic"
            ):
                core_body = codec_for("openai").encode_request(canonical)
                req = self.prepare(parse_openai_request(core_body), request)
                if (
                    wire == "openai"
                    and self.backend.protocol == "openai"
                    and mode == "passthrough"
                    and canonical.stream
                ):
                    return await relay_openai(
                        req,
                        body,
                        self.backend,
                        self.store,
                        self.recorder,
                        self.audit,
                    )
                if mode != "passthrough" and self.backend.protocol != wire:
                    target_request = deepcopy(canonical)
                    if (
                        self.backend.protocol == "anthropic"
                        and target_request.max_tokens is None
                    ):
                        target_request.max_tokens = self.backend.max_tokens
                    codec_for(self.backend.protocol).encode_request(
                        target_request
                    )

            options = canonical.stream_options
            include_usage = (
                options is not None and options.include_usage is True
            )
            if canonical.stream and self.config.stream_keepalive > 0:
                early_headers: dict[str, str] = {"X-Self-Context-Mode": mode}
                tracked_store = _HeaderCapturingStore(self.store, early_headers)
                turn_task = asyncio.create_task(
                    self._run_buffered(
                        body=body,
                        canonical=canonical,
                        request=request,
                        wire=wire,
                        mode=mode,
                        codec=codec,
                        core_body=core_body,
                        req=req,
                        store=tracked_store,
                    )
                )
                interval = self.config.stream_keepalive
                try:
                    done, _ = await asyncio.wait({turn_task}, timeout=interval)
                except asyncio.CancelledError:
                    turn_task.cancel()
                    raise
                if turn_task not in done:

                    async def close_turn() -> None:
                        if not turn_task.done():
                            turn_task.cancel()
                            with suppress(
                                asyncio.CancelledError,
                                ProtocolError,
                                UpstreamError,
                                httpx.HTTPError,
                                json.JSONDecodeError,
                            ):
                                await turn_task

                    async def keepalive_stream():
                        yield ": keepalive\n\n"
                        while not turn_task.done():
                            await asyncio.wait({turn_task}, timeout=interval)
                            if not turn_task.done():
                                yield ": keepalive\n\n"
                        try:
                            st, pl, _ = turn_task.result()
                            if st < 400 and not isinstance(pl, dict):
                                raise ProviderError(
                                    502,
                                    "Model provider returned invalid JSON",
                                )
                        except ProtocolError as exc:
                            self.audit.write(
                                "audit.jsonl",
                                wire=wire,
                                harness_request=body,
                                error=str(exc),
                                status=400,
                            )
                            yield _sse_error_chunk(wire, str(exc))
                            return
                        except (
                            UpstreamError,
                            httpx.HTTPError,
                            json.JSONDecodeError,
                        ) as exc:
                            err_status = getattr(exc, "status", 502)
                            self.audit.write(
                                "audit.jsonl",
                                wire=wire,
                                harness_request=body,
                                error="Model provider request failed",
                                status=err_status,
                            )
                            yield _sse_error_chunk(
                                wire, "Model provider request failed"
                            )
                            return
                        self.audit.write(
                            "audit.jsonl",
                            wire=wire,
                            harness_request=body,
                            harness_response=pl,
                            status=st,
                        )
                        if st >= 400:
                            yield _sse_error_chunk(
                                wire, "Model provider request failed"
                            )
                            return
                        inner = (
                            openai_stream(pl, include_usage=include_usage)
                            if wire == "openai"
                            else anthropic_stream(pl)
                        )
                        async for frame in inner:
                            yield frame

                    return ClosingStreamResponse(
                        keepalive_stream(),
                        close=close_turn,
                        media_type="text/event-stream",
                        headers=early_headers,
                    )
                status, payload, headers = turn_task.result()
            else:
                status, payload, headers = await self._run_buffered(
                    body=body,
                    canonical=canonical,
                    request=request,
                    wire=wire,
                    mode=mode,
                    codec=codec,
                    core_body=core_body,
                    req=req,
                    store=self.store,
                )
            if status < 400 and not isinstance(payload, dict):
                raise ProviderError(502, "Model provider returned invalid JSON")
            self.audit.write(
                "audit.jsonl",
                wire=wire,
                harness_request=body,
                harness_response=payload,
                status=status,
            )
            if status >= 400:
                return _error(wire, status, "Model provider request failed")
            if canonical.stream:
                stream = (
                    openai_stream(payload, include_usage=include_usage)
                    if wire == "openai"
                    else anthropic_stream(payload)
                )
                return StreamingResponse(
                    stream, media_type="text/event-stream", headers=headers
                )
            return JSONResponse(payload, status_code=status, headers=headers)
        except ProtocolError as exc:
            self.audit.write(
                "audit.jsonl",
                wire=wire,
                harness_request=body,
                error=str(exc),
                status=400,
            )
            return _error(wire, 400, str(exc))
        except (UpstreamError, httpx.HTTPError, json.JSONDecodeError) as exc:
            status = getattr(exc, "status", 502)
            self.audit.write(
                "audit.jsonl",
                wire=wire,
                harness_request=body,
                error="Model provider request failed",
                status=status,
            )
            return _error(wire, status, "Model provider request failed")


def create_app(
    config: GatewayConfig | None = None,
    *,
    backend: ModelBackend | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create an isolated gateway; injected backends remain caller-owned."""
    config = config or GatewayConfig.from_env()
    if config.provider not in ("openai", "anthropic"):
        raise ValueError("Provider must be openai or anthropic")
    audit = WireTrace(config.audit_dir)
    store, recorder = SessionStore(), Recorder(config.trace_path)
    native_bindings: dict[str, dict[str, list[dict]]] = {}
    checkpoint = SessionCheckpoint(
        store,
        native_bindings,
        config.session_file
        or (config.trace_path + ".sessions.pkl" if config.trace_path else None),
        config.snapshot_interval,
    )
    owned = backend is None
    resolved_backend = (
        _build_backend(config, audit, transport) if owned else backend
    )
    runtime = _GatewayRuntime(
        config=config,
        backend=resolved_backend,
        store=store,
        recorder=recorder,
        audit=audit,
        checkpoint=checkpoint,
        native_bindings=native_bindings,
    )

    @asynccontextmanager
    async def lifespan(unused_app):
        """Own checkpoint scheduling and release gateway-owned transports."""
        try:
            await checkpoint.start()
            yield
        finally:
            try:
                await checkpoint.stop()
            finally:
                if owned:
                    await resolved_backend.aclose()

    app = FastAPI(title="Self-Context gateway", lifespan=lifespan)
    app.add_middleware(CancelOnDisconnect)
    if audit.directory is not None:
        app.add_middleware(
            ASGIArchive,
            journal=FullJournal(audit.directory / "harness.full.jsonl"),
        )
    app.add_middleware(
        ContextPolicyMiddleware, settings=config.context_settings
    )
    app.state.store, app.state.recorder, app.state.provider = (
        store,
        recorder,
        resolved_backend,
    )
    app.state.config, app.state.audit = config, audit
    app.state.context_settings = config.context_settings
    app.state.checkpoint, app.state.native_bindings = (
        checkpoint,
        native_bindings,
    )

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        """Handle OpenAI requests with this app's context policy."""
        return await runtime.handle(request, "openai")

    @app.post("/v1/messages")
    async def messages(request: Request):
        """Handle Anthropic requests with this app's context policy."""
        return await runtime.handle(request, "anthropic")

    @app.get("/health")
    async def health():
        """Report the configured provider and default mode."""
        return {
            "ok": True,
            "provider": resolved_backend.protocol,
            "default_mode": config.default_mode,
        }

    @app.get("/v1/models")
    async def models(request: Request):
        """List the provider model with supported context-mode suffixes."""
        if not runtime.authorized(request, "openai") and not runtime.authorized(
            request, "anthropic"
        ):
            return _error("openai", 401, "Invalid gateway credentials")
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "self-context",
                }
                for name in [resolved_backend.model]
                + [f"{resolved_backend.model}+{mode}" for mode in MODES]
            ],
        }

    @app.get("/self-context/stats")
    async def stats(request: Request):
        """Report authorized session, trace, and checkpoint diagnostics."""
        if not runtime.authorized(request, "openai") and not runtime.authorized(
            request, "anthropic"
        ):
            return _error("openai", 401, "Invalid gateway credentials")
        return dict(
            recorder.stats(),
            sessions=store.summary(),
            budget_chars=config.budget,
            default_mode=config.default_mode,
            upstream=type(resolved_backend).__name__,
            session_checkpoint=checkpoint.status(),
        )

    return app
