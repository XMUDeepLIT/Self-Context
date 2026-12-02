# Context windows

**English** | [简体中文](zh/context-windows.md)

| Benchmark | Model request window |
| --- | --- |
| BrowseComp-Plus | 131,072 tokens |
| Terminal-Bench 2.1 | 262,144 tokens |
| QwenClawBench | 262,144 tokens |

These limits apply to both Qwen models and all methods and ablations, including
requested completion tokens. The shared model server can remain at 262144.
The experiment launcher starts one run-owned BCP gate and routes actor model
requests through it, including direct baselines and Spell. Retrieval and judge
requests use their own endpoints.

`SELF_CONTEXT_WINDOW` configures a policy proxy, not a direct client's model server.
Manual BCP runs therefore also need a 131072-token model gate.

## Manual gate

Install tokenizer dependencies with the `data` extra. Set the raw model URL,
actor tokenizer directory, an unused port, and a private run output directory:

```sh
RELEASE_ROOT="$(python -m self_context.resources)"
RAW_MODEL_BASE_URL=http://model-server:8000/v1
ACTOR_TOKENIZER_DIR="$MODEL_DIR/Qwen3.8-27B-FP8"
BCP_GATE_PORT=18491
RUN_OUTPUT=/path/to/new/run
mkdir -p "$RUN_OUTPUT"
chmod 700 "$RUN_OUTPUT"
python "$RELEASE_ROOT/scripts/serve_window_gate.py" \
  --upstream "$RAW_MODEL_BASE_URL" \
  --tokenizer "$ACTOR_TOKENIZER_DIR" \
  --host 127.0.0.1 --port "$BCP_GATE_PORT" \
  --window 131072 --priority normal --timeout 21600 \
  --trace-full "$RUN_OUTPUT/window-gate-full.jsonl"
```

Use the actor tokenizer, not a retrieval, bookkeeping, or judge tokenizer.
The gate loads it before opening the listener. HTTP and HTTPS upstreams are
supported; HTTPS verifies certificates. URLs must not contain credentials,
queries, or fragments. The gate forwards the caller's authorization header and
sets `x-router-priority`.

Wait for `/health`, then point model-facing clients at
`http://127.0.0.1:18491/v1`. Configure the policy proxy's raw upstream to that URL
while retaining its actor-facing address. Direct clients use the gate URL;
`SELF_CONTEXT_MODEL_URL` uses its `/chat/completions` path. Do not route retrieval
or judge requests through the gate. Never point it at itself or chain two gates.
Start it before the actor and stop it after the run. For another network
namespace, use a reachable listener address and network access controls.
TB and QC continue to use their 262144-token endpoint.

## Request policy

- A size estimate selects explicit-limit requests for token counting. Missing or
  zero completion limits always trigger counting.
- Counts include the actor chat template, tools, generation prompt, and
  `chat_template_kwargs`. `max_completion_tokens` takes precedence over
  `max_tokens`.
- Oversize requests receive HTTP 400 before model dispatch. A missing or zero
  completion limit is filled with the window minus counted prompt tokens.
- The gate checks returned server usage. For a filled limit, exceeding the
  server-reported remaining room, or a length finish with a mismatched estimate,
  triggers one refill request using the exact remaining room, at least one token.

## Traces

`--trace-full` appends JSONL request, response, and error records correlated by
request ID, including refill attempts. Bodies include readable UTF-8 and Base64;
headers are excluded. Pre-dispatch rejections make no upstream call. Trace write
failures do not change responses or retry decisions.

Full payloads can contain sensitive task content. Restrict access to output
directories and keep credentials out of message bodies. Expose `/health` only
within the operational network.
