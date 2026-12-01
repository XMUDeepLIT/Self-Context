# Execution environments

Self-Context manages the model-facing critical history and working graph. The
harness executes task tools in a separate environment. Choosing an environment
does not change Fold or Unfold: Fold replaces a selected interaction history
$(h_t,a_t,o_t)$ with a summary note; Unfold restores the original history without
executing tools again.

Three deployment routes are considered here. Host feasibility, a successful
sandbox test and a complete benchmark integration are separate checks.

## AgentENV and aenv

The repository's current native Terminal-Bench and QwenClawBench integration
uses AgentENV through the E2B SDK. The `aenv` provisioning CLI is not itself a
Python environment, an authenticated E2B connection or a prepared template.

A client needs reachable API and sandbox endpoints, its own authorized
credentials, an explicit owner and the required templates. A local server also
needs its documented kernel, virtualization, block-device and storage
prerequisites. The tested AgentENV 0.2.4 server requires Linux 6.8 or later and
usable KVM/ublk facilities. A 5.15 host can still be a client of a compatible
remote server; installing Docker does not upgrade its host kernel.

Validate this route in order:

1. Verify client/server versions and authenticated access without publishing keys.
2. Verify that every selected task maps to an available template.
3. Start one small sandbox, execute a command and check file upload/download.
4. Validate the actual task environment and verifier dependencies.
5. Check CPU, memory, disk and sandbox admission before increasing concurrency.

A healthy service without client credentials is not a passed sandbox test.
Template inventory coverage is not simultaneous execution capacity. See
[AgentENV setup](agentenv.md) for profiles, manifests and E2B configuration.

## Docker-in-Docker

DinD runs a separate Docker daemon inside a container. Its image store,
containers and networks must be owned by the new run. It normally requires a
privileged outer container, adequate storage and working nested networking and
filesystem support. Do not change the shared host daemon or reuse another
run's data directory.

The harness must connect to the inner daemon through an explicitly selected
socket or endpoint. Installing the Docker CLI in a container while mounting
`/var/run/docker.sock` is **host Docker access**, not DinD. DinD still shares the
host kernel and does not bypass AgentENV's kernel requirements.

Verify daemon health, a resource-limited child container, command exit codes,
file transfer, networking and the task-image build path. A successful inner
`docker info` alone does not establish benchmark readiness.

## Direct host Docker

Direct Docker uses the existing host daemon without an additional daemon. It
does not require a privileged outer DinD container. The invoking account must
already have authorized daemon access. Docker socket access is highly
privileged; expose it only to trusted controllers.

Use unique run-owned names and labels. Limit CPU, memory and process counts,
and do not request GPU devices for sandbox preparation. Never restart the
shared daemon, prune images or remove unrelated containers or networks.

Verify a small container, file transfer, a deliberate nonzero exit and cleanup
of only the test resources. Then validate the actual Harbor environment and
task images. Loopback and host-network addresses must refer to the machine
running the daemon, not an unrelated controller or nested container.

BCP CLM supports host Docker and optional AgentENV. For Self-Context on TB or
QC, set `NATIVE_BACKEND=docker` to select the local Docker fallback explicitly.
AgentENV remains the default, and other methods do not silently reroute.
Use the [native Docker instructions](../benchmarks/configs/provenance/native-docker-backend.md)
for required settings and a one-task smoke command. QC requires an immutable
OpenClaw image matching the verified task export. A Docker smoke test does not
validate that image, the task profiles, or the model and judge endpoints.

For offline TB staging, obtain task-image archives from an authorized source.
Record the task-to-image mapping, archive byte counts and SHA-256 hashes, and
the immutable image identities. Verify the archives before loading, check that
existing tags do not point to different images, and confirm the platform and
identity on the destination daemon. Docker backends can report different IDs:
a legacy image ID can identify the config, while a containerd-backed store can
report the OCI manifest digest. Verify the manifest-to-config relationship
rather than treating these digests as interchangeable. A no-pull boot checks
local image availability; a real harness task and verifier are separate gates.
Keep archives, site-specific manifests and credentials out of the source tree.

## Four-host preparation checks

CPU-only checks on 2026-11-26 used private run directories and did not start
models, allocate GPUs or run the complete benchmarks. Host labels below are
anonymized; machine-specific paths and receipts remain private.

| Host profile | AgentENV local-server route | DinD | Direct host Docker |
| --- | --- | --- | --- |
| A: Linux 6.8, A100/A800 | Existing service healthy; authorized client credentials missing | Child-container smoke passed | Harbor DockerEnvironment API smoke passed |
| B: Linux 5.15, A800 | Current server kernel prerequisite unmet | Child-container smoke passed | Harbor DockerEnvironment API smoke passed |
| C: Linux 5.15, A800 | Current server kernel prerequisite unmet | Child-container smoke passed | Harbor DockerEnvironment API smoke passed |
| D: Linux 6.8, A800 | ublk/KVM host setup and authorization pending | Child-container smoke passed | Harbor DockerEnvironment API smoke passed |

All four received checksummed private aenv 0.2.4 clients without importing
credentials. Remote AgentENV access was not established. The DinD checks used
Docker 27.5.1 and Compose 2.33.0 with a separate UNIX socket, `vfs` storage and
no GPU devices. Some outer containers used network-none; nested networking and
iptables were disabled. These are isolated CPU smoke results, not proof of guest
egress, task-image builds or a working TB/QC DinD adapter.

Direct-Docker checks enforced 0.5 CPU, 128 MiB and 64 PIDs with no privilege,
network or GPU requests. They checked file roundtrips and deliberate nonzero
exits. The initial checks used Harbor 0.20.0's DockerEnvironment API. Follow-up checks
completed a synthetic Harbor Trial on each host: a local test agent wrote a file,
the native verifier checked it, and Harbor retained the result and reward. These
were complete synthetic trials, not Terminal-Bench or QwenClawBench runs. Test
containers were removed and preexisting container IDs were preserved.

The 89 TB tasks, 100 QC tasks and dependency exports were staged and hash-checked.
Initial draft profiles exposed two asset-contract issues. Five original TB tasks
intentionally provide project tests to the actor; their bytes match the
canonical task export. These inputs must be preserved under narrowly verified
fixture attestations, not deleted or permitted through a blanket verifier
exception. The raw task export also differs from the canonical offline verifier
shell setup, so the two exports are not interchangeable reproduction claims.

Historical converted QC configurations contain private proxy/judge settings and
a literal judge credential. Treat those snapshots as sensitive, do not publish
them and do not reuse their runtime configuration. Fresh conversion must use the
vetted raw dataset, preserve legitimate workspace fixtures, and obtain proxy and
judge settings from private runtime configuration. Judge credential validity was
not tested. A checksummed historical export is not automatically a portable or
secret-free task profile.

Fresh QC profiles now pass offline validation on all four hosts: 100 tasks and
2,287 derived files, preserving eight legitimate project `.env` fixtures. The
identical derived manifest has SHA-256
`fcbc25b23aefe7c531d7e88166854f3831accd506c1013b5fab6237b2215c231`.
TB89 profiles also pass offline validation on all four hosts with the exact
five-tree, 76-file [actor-input attestations](../benchmarks/configs/provenance/tb-actor-fixtures.md).
Each host passed 41 targeted positive/negative checks. This establishes checked
local assets, not remote template access, benchmark execution or complete
model/judge recording.

In this preparation, direct Docker is the strongest demonstrated fallback at
the environment-API level. AgentENV remains the current native integration but
requires service access and template validation. DinD is viable for an isolated
Docker daemon on the tested hosts, with its task adapter and networking still
unverified. None of these smoke results establishes a complete TB/QC run.

## Preparation evidence

For each route, retain versions, resolved image digests, resource limits, command
outputs, exit codes and cleanup results. Record whether the test exercised the
host daemon, an inner daemon or an AgentENV sandbox. Report missing credentials,
unreachable services and unsupported kernels as distinct blockers.

Preparation does not include a full benchmark run. Terminal-Bench 2.1 has 89
tasks and QwenClawBench v1.1 has 100; a single sandbox test proves neither full
task coverage nor capacity to run every task concurrently.

Model readiness is independent. Pinned checkpoint hashes, installed serving
dependencies, a valid four-GPU allocation and actual inference must be checked
before calling a TP4 configuration ready. On SM80 A100/A800 hardware, the
reviewed serving path uses FP8 weights with BF16 activations through Marlin;
this is not native FP8 GEMM. Configuration and CPU import checks do not establish
successful model startup.

Full evaluation records must include model transport attempts, original final
harness histories, tool results, verifier outputs and judge evidence, including
failures and retries. Missing records remain explicit coverage limitations;
preview logs and successful last responses cannot substitute for them.
