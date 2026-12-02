# Trajectories

**English** | [简体中文](zh/trajectories.md)

## Core configuration

Prefer a named `ContextProfile` selected by `self-context-gateway --method` or
`self-context run --method`. `ContextSettings.for_profile(...)` is the typed
Python API in `self_context.engine.proxy.settings`. Configuration is scoped to
an app/request rather than mutated as algorithm state.

| Setting | Behavior |
|---|---|
| `SELF_CONTEXT_PROFILE=self_context` | Full model-controlled graph and history policy. |
| `SELF_CONTEXT_PROFILE=graph_only` | Graph operations only. |
| `SELF_CONTEXT_PROFILE=fold_only` | Fold/unfold history operations only. |
| `SELF_CONTEXT_CHECKPOINTS=1` | Enable Self-Context checkpoint handling. |
| `SELF_CONTEXT_BLOCK_REPEATS=1` | Enable the repeat-action guard. |
| `SELF_CONTEXT_BUDGET=0` | Disable fixed-budget graph/history trimming. |

Use `SELF_CONTEXT_MODE=self_context` for the full gateway policy. Profile defaults
already select the release behavior; independent semantic settings are for
explicit experiments, not required onboarding flags. See [ablations](ablations.md).

## Output records

Give each run its own recording paths:

| Record | Configuration | Contents |
|---|---|---|
| Turn summary | `SELF_CONTEXT_TRACE` | Session matches, operation counts, token totals, shortened previews |
| Full trace | `SELF_CONTEXT_TRACE_FULL` | Incoming message deltas, upstream bodies and responses, returned action, graph state, folded turn IDs |
| Wire records | `SELF_CONTEXT_AUDIT_DIR` | Harness requests/responses and provider HTTP attempts, including failures |

`SELF_CONTEXT_TRACE_FULL` takes a gzip JSONL file path. Enable wire recording
separately to retain whole requests when a harness rewrites earlier history.
Keep harness artifacts alongside proxy logs: actor transcripts, tool outputs,
verifier stdout/stderr, rewards, exit status, and failure reasons. The harness
records tool executions after the last model response.

Include helper, advisor, summary, repair, and rejected calls in cost accounting.
Count actor turns separately when plotting behavior. Record model failures,
budget exhaustion, transport failures, actor exit, and verifier grades as
separate fields.

## Native OpenAI streaming records

Native OpenAI passthrough writes full records using the sent provider request.
`upstream_raws` stores captured SSE fragments with `choices_representation` and a
derived `assembled_message`. Provider and outgoing harness SSE are base64 encoded
separately. `provider_wire_capture` contains transport bytes and content encoding.
EOF, `[DONE]`, interruptions, and partial bytes are recorded explicitly.

Usage depends on provider reporting; OpenAI callers can request it with
`stream_options.include_usage=true`. Missing usage is represented by `usage: null`,
`usage_reporting: "unknown"`, and unknown token fields.

```sh
self-context check-trace outputs/<run>/trace.full.jsonl.gz
```

The checker validates record schema and upstream payload pairing. Token totals
are `null` if any physical call has unknown or incomplete usage;
`usage_complete`, `usage_unknown_calls`, `known_prompt_tokens`, and
`known_completion_tokens` describe coverage and observed subtotals. Reported
zero usage remains zero. Inspect stream completion and benchmark grades in their
respective records. Preserve call IDs when joining logs; replayed frontend events
refer to the existing model call.

## Data handling

Logs can contain benchmark answers and private task contents. Store them in
protected local directories, review dataset licenses, and redact secrets before
sharing. Authentication headers are excluded from wire records; request and
response bodies still require review.
