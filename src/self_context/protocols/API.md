# Codec API

**English** | [简体中文](API_zh.md)

```python
from self_context.protocols import codec_for, ProtocolError

codec = codec_for("openai")  # or "anthropic"
```

`codec_for` returns a stateless `MessageCodec`: `OpenAICodec` for Chat Completions
or `AnthropicCodec` for Messages. Select harness and provider codecs independently.

| Method | Input | Output |
|---|---|---|
| `decode_request` | `dict` | `CanonicalRequest` |
| `encode_request` | `CanonicalRequest` | `dict` |
| `decode_response` | `dict` | `CanonicalResponse` |
| `encode_response` | `CanonicalResponse` | `dict` |

Canonical dataclasses are defined in `base.py`. Requests contain model, messages,
tools, generation settings, `stream`, and optional `stream_options`. Responses
expose `messages`, `.message`, `usage`, `stop_reason`, `stop_sequence`, `id`, and
`model`. Tool calls live in assistant `Message.content`; tool results use
`tool_use_id`, nested `content`, and optional `is_error`.

## Integration flow

1. Decode the harness payload.
2. Set any required target settings, including `request.max_tokens` when
   translating an unlimited OpenAI request to Anthropic.
3. Encode the provider request and handle `ProtocolError` before dispatch.
4. Send through the transport, decode the assembled response, and encode it for
   the harness.

The transport owns authentication, network operations, retries, SSE framing, and
partial-stream state. Codecs take complete messages and assembled tool arguments.
Exclude credentials from canonical message data and recording headers.

## Preservation and conversion

Source snapshots support same-wire dictionary replay, including extra fields and
nulls. Canonical edits invalidate replay; edited tool arguments are serialized.
Cross-wire request encoding rejects foreign options and unsupported constructs.
Signed/redacted thinking requires the Anthropic wire. Anthropic request cache
hints require a compatible target; validate before sending.

Explicit tool-result `is_error` uses the reserved OpenAI tool-content envelope
`{"$self_context":"urn:self-context:tool-result:v1","is_error":true,"content":...}`.
The decoder restores its original string/block content and flag.

Canonical input tokens include cache reads and creation. Anthropic decode adds
these counters; encode subtracts them. OpenAI cache creation uses
`prompt_tokens_details.cache_creation_tokens`. Reasoning tokens are a subset of
output tokens and are excluded from additional totals.

Response extensions carry portable metadata:

- `self_context_stop`: version, stop reason, and sequence; preserves Anthropic
  stop-sequence, pause, and refusal reasons on OpenAI responses.
- `self_context_response_metadata`: versioned provider diagnostics with
  `envelope`, `choice`, `message`, `usage`, and `content` scopes. Numeric stop IDs,
  log probabilities, reasoning extras, and content annotations retain their types.

`CanonicalResponse.choice_extras` and `.provider_metadata` hold diagnostics.
Keep response metadata separate from subsequent request parameters.

## Streaming and errors

`StreamOptions.include_usage` accepts true, false, or unspecified. The gateway
emits buffered OpenAI terminal usage chunks only for explicit true. Anthropic
encoding omits this OpenAI transport preference; retain it from the harness
request for SSE output. Anthropic SSE includes mandatory usage. Unknown stream
options require native OpenAI handling or fail cross-provider encoding.

`ProtocolError` is a `ValueError` with a payload-free message. Codecs validate
structure and target representability. Applications supply JSON Schema checks,
conversation-wide tool pairing, signature verification, and image retrieval.
Partial histories are accepted; SSE fragments require transport assembly.

See [message protocols](../../../docs/protocols.md) for exact mappings and limits,
and [gateway](../../../docs/gateway.md) for buffering and HTTP error behavior.
