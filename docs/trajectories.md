# Trajectories

## Core configuration

Set these flags before importing the context core:

| Setting | Behavior |
|---|---|
| `TREEFLOW_SELF=1` | Enable model-controlled context management. |
| `TREEFLOW_V105=1` | Enable event-checkpoint handling in self mode and the repeat-action guard. |
| `TREEFLOW_EVENT_CKPT=1` | Include stall guidance at event checkpoints. |
| `TREEFLOW_BUDGET=0` | Disable fixed-budget graph/history trimming. |

Use `TREEFLOW_MODE=treeflow3` for the gateway configuration in [gateway](gateway.md).

## Output records

Give each run its own recording paths:

| Record | Configuration | Contents |
|---|---|---|
| Turn summary | `TREEFLOW_TRACE` | Session matches, operation counts, token totals, shortened previews |
| Full trace | `TREEFLOW_TRACE_FULL` | Incoming message deltas, upstream bodies and responses, returned action, graph state, folded turn IDs |
| Wire records | `TREEFLOW_AUDIT_DIR` | Harness requests/responses and provider HTTP attempts, including failures |

`TREEFLOW_TRACE_FULL` takes a gzip JSONL file path. Enable wire recording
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
