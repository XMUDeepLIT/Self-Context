# Gateway and provider boundary

**English** | [简体中文](zh/gateway.md)

The gateway serves OpenAI Chat Completions at `/v1/chat/completions` and
Anthropic Messages at `/v1/messages`. Configure the provider independently of
the harness endpoint. All four harness/provider combinations are supported,
subject to the mappings in [protocols](protocols.md).

## Run

Use the installed CLI rather than assembling low-level engine flags. It selects
`self_context` mode and the full context profile by default.

For an OpenAI-compatible model server:

```sh
self-context-gateway --upstream http://127.0.0.1:8000/v1 \
  --model Qwen3.8-27B --provider openai \
  --tokenizer /path/to/models/Qwen/Qwen3.8-27B-FP8 \
  --context-window 131072 --port 8700 --log-dir outputs/gateway-openai
```

For an Anthropic provider, set `MODEL_API_KEY` privately first:

```sh
self-context-gateway --upstream https://api.anthropic.com/v1 \
  --model "$ANTHROPIC_MODEL" --provider anthropic --max-output-tokens 8192 \
  --tokenizer /path/to/actor-tokenizer --port 8700 \
  --log-dir outputs/gateway-anthropic
```

`--upstream`, `--model`, `--tokenizer`, and `--log-dir` are required.
The upstream is an HTTP(S) API base including `/v1`, never a completion endpoint
or a URL containing credentials, query or fragment. `MODEL_API_KEY` supplies the
provider key; `SELF_CONTEXT_UPSTREAM_KEY` can override it.

| Option | Default / contract |
|---|---|
| `--provider` | `openai`; also accepts `anthropic` |
| `--method` | `self-context`; also `vanilla`, `sla`, `graph-only`, `fold-only`, `flat-xml` |
| `--context-window` | 262144; must be positive |
| `--max-output-tokens` | Positive fallback/ceiling; required for `anthropic`, optional ceiling for `openai` |
| `--no-delivery-guard` | Disable `delivery_guard` (`SELF_CONTEXT_DELIVERY_GUARD=0`) and forward harness `max_tokens` unchanged |
| `--upstream-stream` | Stream OpenAI provider completions internally (`SELF_CONTEXT_UPSTREAM_STREAM=1`) to avoid idle read timeouts on long reasoning turns |
| `--host`, `--port` | `127.0.0.1`, 8420; non-loopback binds require `GATEWAY_API_KEY` |
| `--dry-run` | Print configuration without requests, log creation or server startup |
| `--resume` | Append only to a compatible stopped run with matching manifest |

Use a new log directory for a new run. It contains `gateway.json`, `trace.jsonl`,
`trace.full.jsonl.gz`, `wire/`, and `sessions.pkl` as recording proceeds. Resume
requires an owned, non-symlink directory, an identical gateway manifest and no
live checkpoint owner. The CLI derives these paths and selects the context
profile; see [trajectories](trajectories.md) for semantic engine settings.

Anthropic requires a positive `SELF_CONTEXT_ANTHROPIC_MAX_TOKENS` (or
`SELF_CONTEXT_MAX_OUTPUT_TOKENS`) as the fallback for core calls without an
explicit limit. On OpenAI providers, upstream generation is deliberately
uncapped by default when `delivery_guard` is active so `<graph>` operations and
reasoning tokens do not consume the harness's deliverable token budget (the
gateway strips `<graph>` first and then token-caps the deliverable reply); pass
`--max-output-tokens` (exported as `SELF_CONTEXT_MAX_OUTPUT_TOKENS`) to set an
optional upstream safety ceiling, or `--no-delivery-guard`
(`SELF_CONTEXT_DELIVERY_GUARD=0`) to forward the harness budget directly.
Per-request limits take precedence. Provider URLs include `/v1`; transports
append `chat/completions` or `messages`.

Harness SDK base URLs differ:

```python
from openai import OpenAI
from anthropic import Anthropic

openai_client = OpenAI(base_url="http://127.0.0.1:8700/v1", api_key="local-client-key")
anthropic_client = Anthropic(base_url="http://127.0.0.1:8700", api_key="local-client-key")
```

The Anthropic SDK appends `/v1/messages`. `SELF_CONTEXT_UPSTREAM_TIMEOUT` defaults to
900 seconds. `SELF_CONTEXT_UPSTREAM_RETRIES` defaults to six retries for connection
failures, HTTP 429, and HTTP 5xx, with exponential backoff capped at 60 seconds.
Other HTTP 4xx responses return directly.

Python integration:

```python
from self_context.gateway import GatewayConfig, create_app

app = create_app(GatewayConfig(
    provider="anthropic", base_url="https://api.anthropic.com/v1",
    api_key="…", model="…", max_tokens=8192,
    default_mode="self_context", audit_dir="logs/wire",
))
```

## Authentication and ownership

Set `GATEWAY_API_KEY` or `GatewayConfig(gateway_api_key=...)` to require harness
authentication. OpenAI clients send `Authorization: Bearer ...`; Anthropic clients
send `x-api-key` or a Bearer token. Invalid credentials return a protocol-shaped
HTTP 401 before body processing. Health is public; models and stats require
credentials when configured.

Gateway and provider keys are separate. Configuration reprs and local audit
headers exclude credentials. Each app factory owns its session store, recorder,
and provider client, closing owned resources at lifespan shutdown. An injected
`backend=` remains caller-owned; `transport=` accepts an HTTPX transport.

## Sessions and checkpoints

Mode precedence is model `+mode` suffix, then `X-Self-Context-Mode`, then
`SELF_CONTEXT_MODE`. Session headers are `X-Self-Context-Session`, `X-Self-Context-Episode`,
and `X-Session-ID`.

`SELF_CONTEXT_SESSION_FILE` selects the local pickle checkpoint. Its fallback is
`SELF_CONTEXT_TRACE + ".sessions.pkl"`; with neither setting, checkpointing is disabled.
The gateway restores state at startup, saves every 60 seconds by default, and
saves at shutdown. Python configuration uses `session_file` and `snapshot_interval`;
`SELF_CONTEXT_SESSION_SNAPSHOT_INTERVAL` sets the environment factory's interval.

Checkpoints store graph versions, folded turns and notes, response restoration
state, and session indexes. An owner marker, app token, and file lock coordinate
writers. Saves run off the request loop; shutdown joins active writes before its
final save. `/self-context/stats` reports checkpoint counters and errors. A corrupt
trusted checkpoint is reported while the gateway continues serving new sessions.

Anthropic reply bindings use `<session_file>.anthropic.json`, paired with the
pickle by SHA-256. This sidecar stores model content blocks and signatures.
Checkpoint files use mode `0600`; temporary pickles use a private `0700` directory.

**Load only trusted local checkpoints. Pickle can execute Python code.** The cache
directory and files must belong to the running UID, be non-symlinks, and exclude
group/world write access. Use directory mode `0700` or `0755`. Unsafe locations
fail startup. Checkpoint restoration is local; there is no HTTP upload endpoint.
Protect checkpoints as sensitive task data.

## Protocol handling

The OpenAI backend uses the core upstream client for chat, raw, and streaming
requests. Native Anthropic handling retains thinking/signatures, tool IDs and
error flags, cache directives, and generation settings. In active Self-Context,
a request-local `NativeSidecar` supplies the core conversation view and restores
native fields at the provider boundary. Session-bound reply blocks can restore
omitted thinking for an echoed tool action when its ID, name, and input match.
Restoration applies only to retained turns.

The pipeline builds working context, applies graph and fold operations, and
selects the harness action. Anthropic output combines that action with the
provider's opaque blocks. Input-token accounting includes uncached input, cache
reads, and cache creation.

Cross-provider conversion validates representability before dispatch. Signed or
redacted thinking, cache directives, foreign generation options, and incompatible
tool/reasoning policies return HTTP 400 when the target cannot represent them.
Tool-result errors use a versioned JSON envelope in OpenAI tool content; cache
creation and stop metadata use response extensions. See [protocols](protocols.md)
for the exact mappings.

Provider HTTP failures retain their status with a generic protocol-shaped error.
Connection and invalid-JSON failures return HTTP 502. Public errors exclude
provider response bodies, prompts, and credentials; local wire records retain
failure bodies. A response conversion failure is recorded locally and returned
without retrying generation.

## Streaming

OpenAI-to-OpenAI passthrough relays successful SSE bytes and accumulates deltas
for session matching and usage. HTTP errors are checked before response headers.
Client disconnect closes the provider response. Partial streams remain marked
incomplete and are excluded from completed conversation-prefix registration.
Read errors after headers produce a safe OpenAI SSE error event.

Method streams and other protocol combinations buffer a non-stream provider
response before emitting harness SSE. OpenAI SSE includes role, text, tool calls,
finish reason, and `[DONE]`. A terminal usage-only chunk requires explicit
`stream_options.include_usage=true`. Anthropic SSE includes its required usage,
message, content-block, tool-input, thinking, and signature events. Immediate
buffered failures return HTTP errors before SSE starts; if a buffered
`stream=true` turn runs longer than `SELF_CONTEXT_SSE_KEEPALIVE` (default `15`
seconds; `0` disables), the gateway emits periodic `: keepalive` SSE comment
heartbeats until generation finishes so clients and proxies do not hit idle read
timeouts. For multi-minute reasoning models on OpenAI-compatible servers, enable
`--upstream-stream` (`SELF_CONTEXT_UPSTREAM_STREAM=1`) so the upstream leg also
streams token-by-token internally before `<graph>` stripping.

## Recording and observability

- `SELF_CONTEXT_TRACE`: turn summaries with shortened previews.
- `SELF_CONTEXT_TRACE_FULL`: gzip JSONL trajectory records; see
  [trajectories](trajectories.md) for fields and partial-stream handling.
- `SELF_CONTEXT_AUDIT_DIR/audit.jsonl`: harness requests and responses, or outgoing
  SSE for native OpenAI relay.
- `SELF_CONTEXT_AUDIT_DIR/provider-wire.jsonl`: provider HTTP attempts, including
  retries and failures. `request_bytes_base64` and `response_bytes_base64` store
  transport bodies, including compressed or non-UTF-8 data. Readable
  `request`/`response` fields provide text views. Cancelled streams carry the
  received prefix and an interruption marker.

Enable `SELF_CONTEXT_AUDIT_DIR` separately from `SELF_CONTEXT_TRACE_FULL`. Records exclude
authentication headers and URL query/userinfo. Bodies may contain sensitive task
data; protect the recording directory. `/health`, `/v1/models`, and
`/self-context/stats` expose app health, model IDs, and counters.
