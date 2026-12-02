# SPELL recording and cancellation

**English** | [简体中文](zh/spell-retention.md)

The TB/QwenClaw selector uses `harnesses.native.spell_agent:SpellTBAgent`, which
extends `baselines.spell.spell_tb_agent:SpellTBAgent` with remote I/O recording,
response synchronization, and cancellation cleanup. BCP uses a separate entrypoint.

## Dispatch and response handoff

The actor supplies the prompt, provider, sampling, depth, dollar budget, shell
timeout, JVM options, and `spell.benchmark-api` entrypoint. Installation uploads
I/O assets to `/opt/self-context-spell-io`; the launcher loads `retention.clj`
with Clojure's `-i` before `-m spell.benchmark-api`.

After Harbor resolves user, working directory, and environment, and AgentENV maps
the environment, the wrapper intercepts the actor dispatch. It uses `exec` so the
remote command handle owns the JVM directly.

`SpellResponseEnvironment` waits for a terminal `ExecResult`, downloads the remote
`spell-response.json` through `download_file(source_path, target_path)`, and
atomically publishes its bytes on the host before the actor resumes its response
check. Dispatch exceptions and cancellation take the cleanup path instead.
Transfer failures and invalid JSON raise an I/O synchronization error with unknown
call count. Invalid response bytes are retained for diagnosis.

## Cancellation flow

The wrapper retains the remote handle, including handles returned during
cancellation. It shields the SDK wait to keep the event reader available for
cleanup. Before propagating `CancelledError`, it:

1. Stops the owned PID, writes a cancellation marker, sends SIGTERM, and resumes
   the process so JVM shutdown hooks can run. The marker blocks new instrumented
   model and tool invocations.
2. Waits up to eight seconds for shutdown and export.
3. Sends SIGKILL to the owned handle if the deadline expires. The JVM shutdown
   hook terminates its descendants, including blocked `io/sh` subprocesses.
4. Writes the cancellation receipt and rethrows cancellation, allowing Harbor's
   log collection to follow cleanup.

A dispatch that stalls before returning a handle is recorded as
`dispatch-handle-pending-unknown`; a late handle is killed when received. An
unreachable sandbox leaves an explicit cleanup failure in the receipt.

## Journal and artifacts

`/logs/agent/spell-retention/` contains:

- `events.ednlog`: synced append-only EDN records for node checkpoints, provider
  invocations/returns/errors/usage, and `io` invocations/returns/errors. Invocation
  IDs associate arguments and results. Entries describe the invoked API; for
  example, `io/sh-test` can return a thunk whose execution is a separate event.
- `trace-checkpoint.edn`: an atomic snapshot of the native trace atom, including
  unfinished nodes.
- Recording-start and JVM-shutdown events. A hard kill may leave pending
  invocations and omit the shutdown event. Read complete journal entries before
  a torn final record.

SPELL writes its final `spell-trace` and `spell-response.json`; the journal
provides intermediate state. `spell-retention.json` records command ownership and
cleanup outcome. When the final usage summary is absent, post-run call, token,
and cost fields are null. Completed exchanges and pending invocations are tracked
separately. A recorded zero local cost requires a price source for monetary
accounting. Transport byte records are configured at the model transport layer.

## Local runtime check

With a compiled runtime, use a new private output directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python -B scripts/verify_spell_retention_jvm.py \
  --runtime /path/to/compiled/spell --output /private/new-spell-io-check
```

The helper runs the compiled runtime against a loopback HTTP mock, covering
success, provider/tool work pending at SIGTERM, and SIGKILL retention. It reads
the supplied runtime and writes requests, logs, traces, and receipts under the
output directory.
