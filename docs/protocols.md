# Message protocols

**English** | [简体中文](zh/protocols.md)

Harness and provider codecs are selected independently with `openai` or
`anthropic`. `OpenAICodec` implements Chat Completions; `AnthropicCodec` implements
Messages. All four combinations use the same canonical types.

## Interface

```python
from self_context.protocols import codec_for

harness_codec = codec_for("openai")
provider_codec = codec_for("anthropic")
request = harness_codec.decode_request(harness_payload)
provider_payload = provider_codec.encode_request(request)
# Send provider_payload through the transport to obtain provider_reply.
response = provider_codec.decode_response(provider_reply)
harness_reply = harness_codec.encode_response(response)
```

`MessageCodec` defines `decode_request`, `encode_request`, `decode_response`, and
`encode_response`. Instances are stateless. Codecs process assembled JSON
messages; the transport handles authentication, URLs, retries, HTTP errors, SSE
framing, and chunk assembly. Pass complete tool arguments to the codec.

## Canonical types

The dataclasses in `self_context.protocols.base` include:

- `CanonicalRequest`: model, ordered messages, tools, token limit, sampling,
  stops, tool choice, parallel-tool policy, stream mode, and `StreamOptions`.
- `Message`: role, ordered content blocks, optional name, and source content
  representation (`string`, `list`, or `null`).
- `Content`: `kind` is `text`, `image`, `tool_use`, `tool_result`, `thinking`,
  `redacted_thinking`, or source-only `opaque`. Tool uses contain `id`, `name`,
  parsed `arguments`, and optional original `arguments_json`. Tool results use
  `tool_use_id`, string/block `content`, and optional `is_error`. Thinking stores
  text and signature separately; redacted thinking stores data.
- `Tool`: name, description, input schema, and optional cache control.
- `CanonicalResponse`: one assistant message, ID, model, stop reason/sequence,
  usage, `choice_extras`, and `provider_metadata`. `.message` accesses the message.
- `Usage`: inclusive input tokens, output tokens, cache-read/cache-creation input
  tokens, optional total tokens, and optional reasoning tokens.

`Content.kind` is an internal discriminator; encoders choose the wire `type`.
Anthropic top-level `system` becomes a leading system message. Tool calls are
content blocks. For Anthropic, adjacent OpenAI tool-result messages combine into
a user turn. For OpenAI, mixed Anthropic user/tool-result blocks split into tool
messages while retaining ordinary text in relative order. Tool IDs retain their
values.

## Source preservation and edits

Decoded objects keep a deep-copy source dictionary and canonical snapshot.
Encoding an unedited object to its source protocol replays that dictionary,
including extra fields, nulls, omitted fields, signatures, and argument JSON
formatting. Payloads are independent copies; HTTP serialization is transport-owned.
Nested edits invalidate snapshot replay. Tool arguments retain their JSON string
while parsed arguments match; edited arguments are serialized.

`source` and `extras` retain provider data. Same-wire encoding retains extras and
opaque blocks. Cross-wire request encoding rejects unknown provider options and
unrepresentable content. Validate the target request before dispatch.

## Cross-wire mappings

Supported mappings include text, leading system instructions, function-tool
schemas, parallel tool calls, tool IDs/results, supported images, sampling, stop
strings, and automatic/required/named tool choice. Anthropic `any` maps to OpenAI
`required`; `disable_parallel_tool_use` is the inverse of `parallel_tool_calls`.

OpenAI `max_tokens` or `max_completion_tokens` maps to Anthropic's required
positive `max_tokens`. Supplying both is rejected. When translating an unlimited
OpenAI request, set `request.max_tokens` explicitly. The mapping transfers the
numeric cap; provider reasoning-budget rules remain provider-specific.

Images map between OpenAI `image_url` and Anthropic URL/base64 sources. OpenAI
image detail `auto` is supported; explicit `high` or `low` is rejected for
Anthropic.

Signed and redacted thinking are supported on the Anthropic wire only. Request
cache directives also require a target representation; Chat Completions cannot
represent Anthropic block/tool cache hints. Preserve these features on their
native wire or select a compatible provider. The gateway's native Anthropic
sidecar retains them through context processing.

Developer-role instructions, interleaved system messages, named messages,
non-function tools, multiple OpenAI choices, unsupported image attributes, and
provider-specific generation settings require a separate integration policy.
The codec rejects unsupported target constructs. Opaque preservation on a source
wire leaves provider acceptance to that provider.

### Tool-result errors

An explicit `is_error` flag, true or false, uses this OpenAI tool-content string:

```json
{"$self_context":"urn:self-context:tool-result:v1","is_error":true,"content":"Original tool output\n"}
```

`content` retains the source string or Anthropic content-block array. The OpenAI
decoder recognizes this reserved marker and schema and restores the flag and
content. Native tools emitting this exact envelope opt into its semantics.
Other tool strings retain whitespace and line endings. Envelope decoding applies
to tool results only.

### Stop reasons

OpenAI `stop`, `length`, and `tool_calls` map to canonical `end_turn`,
`max_tokens`, and `tool_use`. OpenAI content filtering has no Anthropic mapping.
Anthropic stop-sequence, pause, and refusal reasons use OpenAI
`finish_reason: "stop"` with a response extension:

```json
{"self_context_stop":{"version":1,"stop_reason":"stop_sequence","stop_sequence":"..."}}
```

`pause_turn` and `refusal` use their respective reason with a null sequence.
Decoding restores the canonical reason and sequence.

### Usage

Canonical input tokens follow OpenAI's inclusive convention. Anthropic decoding
adds cache reads and creation to uncached input; encoding subtracts both from the
inclusive count. OpenAI cache reads use `prompt_tokens_details.cached_tokens`;
cache creation uses the response extension
`prompt_tokens_details.cache_creation_tokens`. Both are already included in
`prompt_tokens`.

OpenAI `completion_tokens_details.reasoning_tokens` and SGLang's
`usage.reasoning_tokens` map to `Usage.reasoning_tokens`. The detailed OpenAI count
takes precedence when both exist. Reasoning tokens are a subset of output tokens;
exclude them from additional token totals. Optional null cache counts normalize
to zero for conversion, and null tool calls normalize to absent calls. Source
replay retains the source nulls.

## Response metadata

Cross-wire diagnostics use a response-only extension:

```json
{
  "self_context_response_metadata": {
    "version": 1,
    "providers": {
      "openai": {
        "envelope": {"metadata": {"weight_version": "default"}},
        "choice": {"matched_stop": 248046, "logprobs": null},
        "message": {"reasoning_content": null},
        "usage": {"reasoning_tokens": 0}
      }
    }
  }
}
```

Scopes are `envelope`, `choice`, `message`, `usage`, and `content`. Content entries
use zero-based block paths such as `0` or `1.content.0`. Values retain their JSON
types; numeric `matched_stop` stays a token ID. Reasoning text in metadata stays
metadata. `CanonicalResponse.provider_metadata` receives the extension, while
`choice_extras` retains source choice diagnostics. Keep these fields on responses
when constructing subsequent requests.

Cross-wire OpenAI responses concatenate adjacent assistant text blocks into a
string. If the source lacks a creation timestamp, `created` uses bridge encoding
time. Source-dictionary replay requires the retained source snapshot.

## Streaming preferences

`CanonicalRequest.stream` records stream mode. `StreamOptions.include_usage`
records the OpenAI harness preference as true, false, or unspecified. Native
OpenAI encoding retains its options; Anthropic encoding omits this transport
preference while the gateway keeps it for harness SSE emission. Non-boolean
values are rejected. Unknown option fields stay native extras and fail
cross-provider encoding.

Buffered OpenAI SSE emits a terminal usage-only chunk only for explicit
`stream_options.include_usage=true`. Anthropic SSE carries mandatory usage.
OpenAI-to-OpenAI passthrough relays native SSE; other paths buffer the provider
response. See [gateway](gateway.md).

## Validation and errors

`ProtocolError` extends `ValueError` with a payload-free message. Validation covers
JSON containers, roles, positive integer token limits (excluding booleans), finite
sampling parameters, tool IDs/names, object-valued tool arguments, nonnegative
usage, response cardinality, and target representability. Empty or malformed
responses raise errors.

Applications handle JSON Schema validation and conversation-wide tool pairing.
Partial histories are accepted. Thinking signature verification and image fetching
belong to provider/integration layers. Authentication is transport-owned and
excluded from canonical message data.
