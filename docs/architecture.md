# Architecture

**English** | [简体中文](zh/architecture.md)

The gateway separates message formats, model transport, and context management.
[Shared implementation ownership](code-structure.md) maps each common concern
to its canonical module and describes the method-specific boundaries.

```text
Harness request                         Model service
  OpenAI or Anthropic                    OpenAI or Anthropic
          │                                      ▲
          ▼                                      │
     MessageCodec                           ModelBackend
          │                                      ▲
          └──── gateway ── context core ───────────┘
                    │                    │
                wire records        graph + history state
```

## Message formats

[`MessageCodec`](../src/self_context/protocols/base.py) defines `decode_request`,
`encode_request`, `decode_response`, and `encode_response`. `OpenAICodec` and
`AnthropicCodec` map messages, content blocks, tools, generation settings, and
metadata to canonical types.

The endpoint selects the harness format; provider configuration selects the
model format. Same-format encoding can replay source fields and tool-argument
formatting. Cross-format encoding applies explicit mappings and rejects
unrepresentable request features. See [protocols](protocols.md).

## Model access

[`ModelBackend`](../src/self_context/providers/base.py) connects the context core
to the model. Its OpenAI implementation delegates to the upstream client; its
Anthropic implementation translates at the boundary and retains native content
through a sidecar.

`ModelTransport` handles authentication, connections, retries, and wire recording.
Each gateway factory owns its sessions and backend resources. Injected backends
remain caller-owned.

## Context management

`src/self_context/engine` contains the graph, parser, serializer, history builder
and turn pipeline. The native history records original interaction turns
$(h_t,a_t,o_t)$. History management applies Fold and Unfold to construct the
critical history; graph management applies edits to the working graph. The next
model input combines the critical history with the serialized working graph.
The harness executes the original tool calls. Protocol adapters handle wire
representation separately from context policy.

Graph and fold ablations use `ContextProfile` in the same engine to configure
intervention prompts and execution masks. No import overlays are required.
Keep policy, prompt, and budget changes in separate experiment configurations.

## Experiments and resources

The experiment registry identifies model, benchmark, method, and repetition.
Site configuration supplies paths and service addresses.
[`Listener`](../src/self_context/network.py) distinguishes host-local readiness
addresses from addresses reachable inside a sandbox. A VM's `127.0.0.1` refers
to that VM.

Each launch owns its output directory and child services. Baseline integrations
supply their runtime and budget settings; third-party code is pinned and
attributed. See [gateway](gateway.md) for service configuration and
[trajectories](trajectories.md) for output records.
