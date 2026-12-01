# History management

Self-Context maintains the native history $H_t$, the critical history $F_t$ and
an editable working graph $G_t$. The native history records interaction turns
$(h_t,a_t,o_t)$: assistant content, tool calls and tool results. The model proposes
history and graph operations alongside its task response. Self-Context applies
these operations before constructing the next model input from $F_t$ and $G_t$.

## Fold and Unfold

Fold replaces a selected interaction turn with one assistant summary in the
critical history. It hides the original assistant content, every tool call and
its arguments, and the corresponding tool results. The placeholder contains no
executable `tool_calls`. Any reasoning fields retained by a harness are also
hidden rather than left alongside the summary.

Native tool-call IDs must be nonempty, unique and completely paired with their
results before a turn can be folded. Initial task instructions, system
instructions, the working graph and turn numbering are preserved. A turn
containing additional system or developer instructions cannot be folded.

The summary note is supplied by the model and is at most 400 characters. No
additional summarizer is invoked. If no note is supplied, the placeholder
explicitly records that no summary was supplied.

Folding changes the model-facing critical history, not the harness's original
history. Unfold restores the retained original interaction turn without
executing tools again. Restoration requires the original history to remain
available and is subject to the context budget.

## Try it offline

```sh
git clone https://github.com/XMUDeepLIT/Self-Context.git
cd Self-Context
uv sync --locked
uv run --no-sync python quick_start.py
```

The deterministic demo exercises the actual graph and history-management code.
Its character counts and character-based token estimates are not billed model
tokens or benchmark results.

### A native turn and its folded placeholder

The demo's second reply records a finding and folds turn 1 before the next model
request. The harness retains the original history. To restore turn 1, the
model can put `<node op="unfold" turns="1"/>` inside `<graph>`.

```text
assistant.content:
<graph>
  <node op="add" id="f2" type="finding" parents="f1" source="archive:vale">Mira Vale was born in Larkspur.</node>
  <node op="fold" turns="1">archive:vale: birthplace Larkspur; retained in f2.</node>
</graph>
assistant.tool_calls:
[{"id":"call_2","type":"function","function":{"name":"retrieve","arguments":"{\"document\": \"archive:larkspur\"}"}}]
next request, folded turn:
{"role":"assistant",
 "content":"[Turn 1 folded by you] archive:vale: birthplace Larkspur; retained in f2. [Original assistant text, reasoning, tool calls and observations hidden. Restore with <node op=\"unfold\" turns=\"1\"/>.]"}
```

## Gateway

Start a model endpoint separately, then point the gateway at it:

```sh
uv run --no-sync self-context-gateway \
  --upstream http://127.0.0.1:8000/v1 --model MODEL \
  --tokenizer /path/to/local/tokenizer \
  --log-dir /path/to/new-run/gateway --port 8700
```

The gateway also supports Anthropic native messages. Select `--provider
anthropic`, its API base and an output-token limit. Keep provider credentials
private and use a fresh run-owned directory.

## Experiments and recording

After configuring the site paths, inspect a plan before launching a run:

```sh
uv run --no-sync self-context run --model qwen38 --benchmark tb21 \
  --method self-context --seed 0 --dry-run
```

Gateway auditing writes full-body `wire/upstream.full.jsonl` and
`wire/harness.full.jsonl` archives. They retain received bytes, rejected responses,
retries and transport errors with lengths, SHA-256 hashes and explicit
completeness flags. Existing preview logs are not substitutes for these files.

A gateway cannot observe a client's final tool result unless the client submits
it, nor can it record an independent judge process. Preserve native benchmark
trajectories, final client histories, verifier outputs and judge evidence
separately, including failures. A successful last gateway request alone does not
establish complete recording. A received prefix from a failed connection is not
a complete response.

Check recordings without making model calls:

```sh
uv run --no-sync self-context check-recording /path/to/run \
  --benchmark tb21 --model qwen38 --method self-context
```

Missing final histories or verifier artifacts must remain explicit failures or
coverage limitations. Keep full journals private and reserve space before
launching. See [implementation provenance](../benchmarks/configs/provenance/whole-turn-fold.md) for
reference hashes and precise recording boundaries, and
[execution environments](execution-environments.md) for backend preparation.
