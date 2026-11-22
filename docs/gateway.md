# Gateway and provider boundary

The gateway serves OpenAI Chat Completions at `/v1/chat/completions` and
Anthropic Messages at `/v1/messages`. Configure the provider independently of
the harness endpoint. All four harness/provider combinations are supported,
subject to the mappings in [protocols](protocols.md).

## Run

For an OpenAI-compatible model server:

```sh
export SELF_CONTEXT_PROVIDER=openai
export TREEFLOW_UPSTREAM_URL=http://127.0.0.1:8000/v1
export TREEFLOW_UPSTREAM_KEY=EMPTY
export TREEFLOW_UPSTREAM_MODEL=Qwen3.8-27B
export TREEFLOW_TOKENIZER=/path/to/models/Qwen/Qwen3.8-27B-FP8
export TREEFLOW_MODE=treeflow3
export TREEFLOW_SELF=1
export TREEFLOW_V105=1
export TREEFLOW_EVENT_CKPT=1
export TREEFLOW_WINDOW=131072
export TREEFLOW_BUDGET=0
export TREEFLOW_TRACE=logs/turns.jsonl
export TREEFLOW_TRACE_FULL=logs/trace.full.jsonl.gz
export TREEFLOW_AUDIT_DIR=logs/wire
python -m uvicorn self_context.gateway:create_app --factory --host 127.0.0.1 --port 8700
```

For an Anthropic provider, replace the provider settings:

```sh
export SELF_CONTEXT_PROVIDER=anthropic
export TREEFLOW_UPSTREAM_URL=https://api.anthropic.com/v1
export TREEFLOW_UPSTREAM_KEY="${ANTHROPIC_API_KEY}"
export TREEFLOW_UPSTREAM_MODEL="${ANTHROPIC_MODEL}"
export SELF_CONTEXT_ANTHROPIC_MAX_TOKENS=8192
export SELF_CONTEXT_ANTHROPIC_VERSION=2023-06-01
python -m uvicorn self_context.gateway:create_app --factory --host 127.0.0.1 --port 8700
```

Set the core flags before importing `treeflow`; see [trajectories](trajectories.md)
for their behavior. The factory defaults to `treeflow2`; use `TREEFLOW_MODE=treeflow3`
for the configuration above. `TREEFLOW_TRACE_FULL` takes a file path.

Anthropic requires a positive `SELF_CONTEXT_ANTHROPIC_MAX_TOKENS` as the fallback
for core calls without an explicit limit. Per-request limits take precedence.
Provider URLs include `/v1`; transports append `chat/completions` or `messages`.

Harness SDK base URLs differ:

```python
from openai import OpenAI
from anthropic import Anthropic

openai_client = OpenAI(base_url="http://127.0.0.1:8700/v1", api_key="local-client-key")
anthropic_client = Anthropic(base_url="http://127.0.0.1:8700", api_key="local-client-key")
```

The Anthropic SDK appends `/v1/messages`. `TREEFLOW_UPSTREAM_TIMEOUT` defaults to
900 seconds. `TREEFLOW_UPSTREAM_RETRIES` defaults to six retries for connection
failures, HTTP 429, and HTTP 5xx, with exponential backoff capped at 60 seconds.
Other HTTP 4xx responses return directly.

Python integration:

```python
from self_context.gateway import GatewayConfig, create_app

app = create_app(GatewayConfig(
    provider="anthropic", base_url="https://api.anthropic.com/v1",
    api_key="…", model="…", max_tokens=8192,
    default_mode="treeflow3", audit_dir="logs/wire",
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

Mode precedence is model `+mode` suffix, then `X-TreeFlow-Mode`, then
`TREEFLOW_MODE`. Session headers are `X-TreeFlow-Session`, `X-TreeFlow-Episode`,
and `X-Session-ID`.

`TREEFLOW_SESSION_FILE` selects the local pickle checkpoint. Its fallback is
`TREEFLOW_TRACE + ".sessions.pkl"`; with neither setting, checkpointing is disabled.
The gateway restores state at startup, saves every 60 seconds by default, and
saves at shutdown. Python configuration uses `session_file` and `snapshot_interval`;
`TREEFLOW_SESSION_SNAPSHOT_INTERVAL` sets the environment factory's interval.

Checkpoints store graph versions, folded turns and notes, response restoration
state, and session indexes. An owner marker, app token, and file lock coordinate
writers. Saves run off the request loop; shutdown joins active writes before its
final save. `/treeflow/stats` reports checkpoint counters and errors. A corrupt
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
message, content-block, tool-input, thinking, and signature events. Buffered
failures return HTTP errors before SSE starts.

## Recording and observability

- `TREEFLOW_TRACE`: turn summaries with shortened previews.
- `TREEFLOW_TRACE_FULL`: gzip JSONL trajectory records; see
  [trajectories](trajectories.md) for fields and partial-stream handling.
- `TREEFLOW_AUDIT_DIR/audit.jsonl`: harness requests and responses, or outgoing
  SSE for native OpenAI relay.
- `TREEFLOW_AUDIT_DIR/provider-wire.jsonl`: provider HTTP attempts, including
  retries and failures. `request_bytes_base64` and `response_bytes_base64` store
  transport bodies, including compressed or non-UTF-8 data. Readable
  `request`/`response` fields provide text views. Cancelled streams carry the
  received prefix and an interruption marker.

Enable `TREEFLOW_AUDIT_DIR` separately from `TREEFLOW_TRACE_FULL`. Records exclude
authentication headers and URL query/userinfo. Bodies may contain sensitive task
data; protect the recording directory. `/health`, `/v1/models`, and
`/treeflow/stats` expose app health, model IDs, and counters.
