# History management implementation and recording provenance

## Current runtime contract

Self-Context has one Fold operation: replace a selected native interaction turn
`(h_i, a_i, o_i)` with one assistant summary note in the critical history. This
hides assistant content (and any retained reasoning fields), all native tool
calls/arguments and all associated tool results together. The note has no
executable `tool_calls`. Unfold restores original retained units without
reexecuting tools. The working graph, initial task, and original turn numbering
remain available. Units containing system/developer instructions are refused.

The actor supplies the summary note, normalized to at most 400 characters; no
additional summarizer is called. A missing note is explicitly identified, never
presented as an automatically generated semantic summary. Native tool-call IDs
must be nonempty, unique and completely paired with results before folding.

Fold always operates on complete interaction turns. Fresh run-owned roots
separate new experiments from existing result evidence. Paper scores and result
files have not been rewritten or relabeled.

New runtime plans, gateway manifests, session checkpoints and run manifests use
`history_schema: whole-turn-v1`. Missing/incompatible schema is rejected for
runtime restoration or recording validation, not interpreted as a selectable
legacy behavior. Post-run validation also requires the requested model,
benchmark, method and seed to match `run.json`.

The implementation follows the manuscript's native history, critical history,
history management, working graph and finding terminology. The manuscript
revision `bdbd0dfe303789f54a9402626e0843073d055e2c` explicitly defines Fold as
replacing each selected history `(h_i,a_i,o_i)` with a brief summary note and
Unfold as restoring that original history. Reasoning retained by a particular
harness is handled as an implementation extension, not as a universal component
of the manuscript's native history. The manuscript was inspected read-only.

## Source attribution

The owner explicitly authorized publishing whole-turn `(h_t, a_t, o_t)` folding.
This ordinary implementation ports the owner-supplied validation reference into
`self_context.engine`, not an installed research namespace or process-local
adapter. Reference artifacts are identified without private workspace paths:

| Reference artifact | SHA-256 |
| --- | --- |
| `variant.py` | `e6087be83c31495f8e6e2512973ab6b17102a5f2c4971384156c8d0501e828d0` |
| `test_variant.py` | `184b474ffad4bf8799f01c7c1ad9f8610c7ff58b62183e78a318cd3fa432d69e` |
| `full_journal.py` | `a7304895aefa1f5cecdb68348f3fd545c2262b6ab6988630f49b0ab31267a64e` |
| `test_full_journal.py` | `4b28bd7e623a3860e926ad7e36f6038cc00fdb4b17382b1c011715f80fd76410` |
| `run_client.py` | `8502c609d380c29fce4cb01ef426f0c6b86321099c09bf79ebc6151c0c257743` |
| `test_client_runtime.py` | `d691467d0b89497e4c8cea0a4b5859f473f8abc90ab8852661848e4d9c517e8e` |
| `HANDOFF.md` | `43351db828b4c746d0e1c64d8aa8dd00090b10d9df69a22ed3eba304f98473bc` |

`native_history.fold_turn` derives atomic replacement, ID validation and summary
notes from reference `collapse`. The builder directly preserves original turn
slots; it needs no monkeypatch or additional active-target context variable.
Protocol templates describe whole turns in every instruction family.

`providers/full_journal.py` ports byte integrity, per-path locks, independently
closed gzip members and the ASGI tee. Public transports use ordinary composition;
reference `send` decorators and coroutine-frame inspection were not ported.
The BCP loop owns its actual history and sends detached records to a synchronous
observer/final-history callback. Archiving never executes a tool again.

The original algorithm-reference fixture remains byte-identical. Current
protocol tests check whole-turn semantics and a separately reviewed byte
contract across all 3,840 policy combinations in
`tests/fixtures/history_protocol_contract.json` (SHA-256
`3636e52c8cbfce268c75ce57db368510c46c29036ec3d13528b659cb40fb2807`).
Unchanged parsing regexes, algorithm ASTs and baseline source/support manifests
retain their original checks.

## Usage and evidence boundaries

```sh
python -m self_context.demo
self-context-gateway --upstream http://127.0.0.1:8000/v1 --model MODEL \
  --tokenizer /path/to/local/tokenizer --log-dir /path/to/fresh/gateway

# Offline plans only: substitute qwenclaw for tb21 as appropriate.
self-context run --model qwen38 --benchmark tb21 --method self-context \
  --seed 0 --limit 1 --dry-run
```

Planning does not stage native assets, create sandboxes or call models. Existing
asset-preparation workflows still supply native profiles and task/template
resources. History management does not replace task-asset preparation.

Gateway auditing adds `wire/upstream.full.jsonl` and `wire/harness.full.jsonl`.
Each provider HTTP attempt has request and response/error events, including
retries, rejected HTTP bodies and streaming prefixes. Length, SHA-256 and exact
UTF-8/base64 bodies are retained. Headers and URL queries are excluded to protect
authentication; body and exception details may still contain sensitive data.
ASGI captures consumed request bytes and response bytes offered to the server,
not acknowledgement by a remote client. Network prefixes are marked incomplete.

```sh
RUN=/path/to/fresh-bcp-run
python -m self_context.engine.proxy.react_client \
  --proxy http://127.0.0.1:8420/v1 --model MODEL+self_context \
  --tasks /path/to/tasks830.jsonl --limit 0 --concurrency 60 \
  --record-dir "$RUN/client-recording" --out "$RUN/episodes.jsonl"
python -m self_context.engine.proxy.react_recording \
  --check "$RUN/client-recording"
```

BCP client evidence comprises:

- `episodes.full.jsonl.gz`: each attempt's actual final harness messages,
  result/error and observed completion state, including the final tool result.
- `react.full.jsonl.gz`: full configuration, attempt, tool-action/result/error
  events with exact serialized payload length and SHA-256.
- `http/upstream.full.jsonl`: every client-to-gateway HTTP attempt and error;
  bodyless transport/read exceptions are explicitly distinguished from bodies.
- `http/provider-wire.jsonl`: compatible readable transport evidence.

Recorded text-mode tool failures retain the received assistant reply before the
tool is invoked. Ordered result validation consumes distinct occurrences and
native IDs; repeated result text cannot conceal a missing later result.

`--concurrency` is an optional fixed episode cap, incompatible with router pacing;
`--max-window` must be absent or equal. Without it, adaptive scheduling is retained.
Recorded CLI runs reserve fresh recording directories and summary files; no
active file is overwritten. Summary accounting, parsing, sampling, tool budgets
and retry decisions are unchanged. BCP proxy run plans request client recordings.

`EpisodeObserver` callbacks receive detached data. `ReactJournal(on_final=...)`
can forward final histories. Cooperative cancellation drains an already-started
local executor tool once, appends the real result, records the failed attempt
and then propagates cancellation. A stuck tool can delay cancellation. Forced
process death or repeated forced cancellation cannot guarantee final records.
Archive failures abort instead of becoming task grades. File locks coordinate
one process, not independent processes sharing output paths; no power-loss
fsync guarantee is claimed.

```sh
self-context check-recording /path/to/run \
  --benchmark tb21 --model qwen38 --method self-context
```

This read-only hook checks identity/schema and existing artifact validators. It
never calls a model or judge. External QC final tool-complete client histories
and BCP independent judge full per-attempt transport capture remain unproven and
are explicitly reported. QC's existing run-owned judge-wire checks remain.
Coverage limitations yield `INCOMPLETE`/nonzero from the hook and
`incomplete-recording` from the launcher, retaining actual grades without claiming
a fully recorded successful run. Prepared environments and complete gateway logs
alone are not benchmark acceptance or evidence of the final external tool.
