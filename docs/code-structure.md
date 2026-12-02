# Shared implementation ownership

**English** | [简体中文](zh/code-structure.md)

Implement behavior once at the layer that owns it. Method folders and public
compatibility modules may select defaults or export names; they do not maintain
another controller, parser, retry loop, installer, or token-counting cache.

| Responsibility | Canonical implementation | Callers |
|---|---|---|
| Context mode selection | `self_context.engine.proxy.ptypes.pick_mode` | Gateway |
| OpenAI HTTP retry loop | `self_context.engine.proxy.upstream.Upstream._send` | Buffered raw and chat requests |
| Buffered wire encoding / OpenAI SSE assembly | `self_context.engine.proxy.sse` | Gateway and stream evidence |
| Session checkpoint ownership and scheduling | `self_context.engine.proxy.checkpoint` | Gateway app factories |
| Full streamed evidence | `self_context.providers.stream_record` | Relay summaries and full records |
| Exact model-window counting | `self_context.window_count` | Window gate and Spell router |
| Mem1 / Self-Compact controllers and native transport | `baselines.context_policies` | Method-specific CLI/import entries |
| Folding native bridge | `baselines.context_policies.folding_bridge` | Native/TB/QC variants |
| OpenClaw policy patches | `baselines.context_policies.openclaw` | Mem1 / Self-Compact model variants |
| Spell BCP execution | `baselines.spell.bcp.spell_bcp_runtime` | Qwen3.6/Qwen3.8 entry defaults |
| ACM installed agent | `harnesses.native.acm.AcmSmokeAgent` | Native launcher and baseline import |

## Boundaries

The proxy core does not import the gateway application. The shared SSE leaf
uses the standard library; checkpoint persistence depends on the session store,
not on a provider or app factory. Native byte forwarding stays separate from
buffered encoding: it must preserve provider bytes and HTTP cancellation.

Each wire has one canonical encoder. The stream assembler
selects choice zero for an actor action, retains every original fragment for
evidence, and caches parsing only while the captured bytes are unchanged.

Mem1 and Self-Compact share transport, controller mechanics, and CLI plumbing;
their actual policy decisions remain different. Folding variants retain the
specific native-tool binding and auxiliary-call behavior they need. Qwen model
entrypoints select their defaults without duplicating the execution loop.

Pinned third-party source snapshots and their license files remain unchanged.
Shared first-party glue does not rewrite or merge upstream algorithms.

## Tests

The shared-runtime tests exercise configuration differences, call budgets,
request bodies, emitted protocol bytes, recording, process cleanup, and resource
ownership. Existing public import and CLI paths remain usable from an installed
wheel, outside the checkout. `make check` runs the normal formatting, lint and
behavior gates; distribution tests additionally use freshly installed wheels.
