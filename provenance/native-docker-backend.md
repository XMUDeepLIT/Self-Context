# Native Docker fallback: implementation boundary and CPU evidence

The explicit selection is `NATIVE_BACKEND=docker`, only for Self-Context on
`tb21` and `qwenclaw`. Unset means AgentENV; no automatic fallback occurs.
Other methods are rejected rather than silently rerouted. BCP retains its
existing independent backend selection. No upstream baseline files changed.

## Paths

TB retains its existing Harbor job, offline MiniSwe actor, task export,
sampling, timeouts, context policy, concurrency, single attempt and zero retries.
Only the environment class changes to
`harnesses.native.docker:NativeDockerEnvironment`, a subclass of Harbor's own
DockerEnvironment. It builds the original task Dockerfiles and clears `/tests`
before the actor starts. Harbor subsequently uploads and runs the original
verifier. Project fixtures under task workspace directories are untouched.

QC Self-Context still invokes the original QC OpenClaw runner, NOT an installed
mini-swe actor substituted for OpenClaw. A small owned-container transport
implements the commands and verified file archive transfers already used by the
AgentENV adapter. The same configuration staging, original workspace setup,
OpenClaw arguments, final transcript collector, workspace snapshot and official
host grader remain in use. Actor configuration is copied, not host-mounted.
Only the actor runtime env file enters the container, not host judge credentials.
The existing independent judge transport and recording requirements remain.

QC requires `QWENCLAW_DOCKER_IMAGE` as either `repo@sha256:...` or a local
`sha256:IMAGE_ID`. Before output reservation, local read-only image inspection
must prove that it equals the single FROM image in the verified converted task
export. Missing images or mismatches fail; the adapter does not pull arbitrary
images. The image must contain its normal POSIX shell and `timeout` utility;
commands use an in-container deadline so timing out the Docker client cannot
leave a task command running. This is important: an unrelated image containing an OpenClaw executable
is not an equivalent environment. QC task-export Dockerfiles and manifests are
not rewritten. Existing vetted AgentENV resource profiles may be reused for
their task/dependency/dataset manifests; their template maps are still validated
as assets but are not contacted on the Docker route. Do not add an unsupported
`backend=docker` field to the TB/QC resource profile schema.

## Commands/configuration for an authorized Linux lab controller

Use the existing site configuration and vetted full native resource profile.
Set `NATIVE_BACKEND=docker`, a local UNIX `DOCKER_HOST` (or the default local
socket), and `NATIVE_ADVERTISE_HOST` reachable from task containers. Docker CLI,
Compose, existing daemon access, prepared task base images, CPU/memory/disk
capacity and build dependencies are required. No daemon restart, privileged
mode, GPU allocation or global cleanup is part of this route.

TB additionally requires `TB21_PROFILE`, `NATIVE_PYTHON` (the pinned Harbor
0.20.0/actor environment), and the original offline actor assets referenced by
that profile. QC requires `QWENCLAW_PROFILE`, `QWENCLAW_PYTHON`,
`QWENCLAW_OPENCLAW_HOME` (minimal vetted openclaw.json), `QWENCLAW_PROVIDER`,
`QWENCLAW_DOCKER_IMAGE`, and private `JUDGE_API_KEY`/`JUDGE_BASE_URL`/`JUDGE_MODEL`.
Both retain normal `MODEL_BASE_URL`, tokenizer `MODEL_DIR`, `OUTPUT_DIR`, and
model/gateway authentication configuration. Do not publish credential values.
No E2B API credentials or AgentENV service connectivity are required for this
selection. The profile's explicit owner remains part of its asset contract.

```
NATIVE_BACKEND=docker python -m self_context.cli run --root /path/to/release \
  --model qwen36 --benchmark tb21 --method self-context --seed 0 --limit 1
NATIVE_BACKEND=docker python -m self_context.cli run --root /path/to/release \
  --model qwen36 --benchmark qwenclaw --method self-context --seed 0 --limit 1
```

`--limit 1` is explicitly smoke-only. Omit it for the unchanged canonical task
set. Neither command claims the missing model/judge services are available.
Use `--dry-run` first for resource diagnostics; it performs no daemon operations.

## Local verification on 2026-11-26

```
SELF_CONTEXT_DOCKER_TRIAL=1 .venv/Scripts/python -m pytest \
  tests/test_native_docker_backend.py -q
```

Seven tests passed against local Docker 29.9.3 and Harbor 0.20.0, including:

* A real Harbor JobConfig and complete Harbor Trial with a small synthetic CPU
  actor: task image build, original Harbor lifecycle, workspace input and output,
  pre-actor verifier exclusion and verifier-only synthetic judge credential,
  final history including the last tool result, reward, trial result, and
  synthetic grading/transcript files. Requested resources: 1 CPU, 128 MiB,
  zero GPUs. This is not merely an Environment API invocation.
* The real QC Docker adapter through the unchanged upstream workspace setup,
  task execution, final JSONL collector, snapshot and official automated grader,
  using a deliberately synthetic OpenClaw CLI fixture image. The final tool
  result and workspace both receive score 1 from the official automated grader.
  E2B connection variables are removed for this exercise. Deliberate exit 7 and
  an in-container command timeout are also checked. Owned containers are
  released. The synthetic CLI is not an implementation of OpenClaw.
* Generated TB job equivalence except for backend selection, explicit/default
  backend constraints, immutable QC image requirements, wrong-base rejection,
  and cleanup by exact owned ID when Docker startup fails.

An additional 61 native credential/canonical reward/egress regression tests
passed. A broader Windows run had 195 passes and six platform-specific failures
(POSIX modes, symlink privilege, socket exclusivity and separator expectations);
those were not fixed by changing unrelated code. Targeted Ruff checks passed.

These CPU tests do NOT establish real model inference, a real OpenClaw run,
LLM judge responses, full recording acceptance for a benchmark, image coverage
for all 89/100 tasks, lab-host runtime readiness, or simultaneous capacity.
Synthetic judge log files are not evidence of a real judge API call. The next
lab action is to run these opt-in CPU tests with the pinned environment, then
prepare/inspect the exact QC base image and TB task image builds, then run one
real model/judge task with the existing check-recording gate. No remote machine
was contacted or mutated for this implementation.

## Explicit QC Docker network selection

With `NATIVE_BACKEND=docker`, `QWENCLAW_DOCKER_NETWORK` accepts:

* `default` (also the unset default): no Docker `--network` argument.
* `none`: `--network none`; `HostConfig.NetworkMode` must equal `none` before
  start.
* A pre-existing, operator-owned name matching the entire pattern
  `sc-qc-[a-z0-9][a-z0-9_-]*`. The exact name must list one full network ID.
  Inspection by ID must show that exact name and ID, `Scope=local`,
  `Driver=bridge`, `Internal=true`, `EnableIPv4=true`, `EnableIPv6=false`,
  and `Labels["org.selfcontext.network"]="qc"`. The bridge must have no actor
  or other container attached before create. The harness passes only the full
  ID to `docker create --network`. Before start it requires an inspect result
  for the owned actor, `HostConfig.NetworkMode` equal to the full ID, and one
  endpoint keyed by the verified name or ID. The endpoint's `NetworkID` must
  be either that full ID or an explicit empty string (as observed on lab60
  before Docker initialized the endpoint); a missing field is rejected. The
  harness re-inspects the bridge before start to check for other containers.
  Immediately after starting the inert `sleep` entrypoint, it inspects the
  same owned actor again and requires the sole endpoint's `NetworkID` to
  equal the full ID, with no blank allowance, before any exec or workspace
  setup.

Host networking, `container:...`, explicit `bridge`, arbitrary names and raw
IDs are not accepted. Wrong-label, external, ambiguous, shared, and other
unsupported bridges fail closed; failures after create remove only the owned
container. The harness does not create or remove networks, change daemon
defaults or firewall rules, or disconnect other containers. Run-local native
evidence still records the requested selector, not a network ID or an
attestation. AgentENV and TB Docker networking are unchanged.

For the CPU synthetic QC adapter test, the fixture now explicitly selects
`none`. Run:

```
SELF_CONTEXT_DOCKER_TRIAL=1 python -m pytest tests/test_native_docker_backend.py \
  -q -k actual_qc_workspace
```

The local CPU synthetic adapter/official automated grader test passed with
network-none, including final transcript, workspace, exit-code and timeout
checks. Offline tests cover the default/no-flag path, environment settings,
unsupported modes, and inspect mismatch cleanup without any container start.
Named-network tests are offline mocks; they cover resolution, inspect policy,
ID pinning, the observed blank-before/exact-after transition, and fail-closed
cleanup before exec. No named-network Docker operations, remote actions, or
real benchmark runs were performed for this change.

**Before main deployment:** The prior lab60 disposable internal-bridge probe
verified a cached QC image could reach a temporary controller despite missing
`docker0`; it did not exercise this harness or the production model/judge.
Retry the harness on the target Engine/API and confirm explicit IPv4 metadata
and the full post-start endpoint ID. Missing metadata is rejected, with no
fallback. Use a
trusted local Docker context and reserve a separately provisioned bridge for
one actor at a time. Membership checks are snapshots, not a lock against
concurrent launches or daemon-side changes. Validate the controller's bind and
advertised address from the bridge, then a real model/judge smoke with the
recording gate before a main run. `none` cannot reach the model endpoint.
