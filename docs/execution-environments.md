# Execution environments

**English** | [简体中文](zh/execution-environments.md)

Self-Context manages the model-facing critical history $F_t$ and editable
working graph $G_t$, while the native harness executes task tools in a separate
sandbox environment. Selecting an environment backend does not alter history
management ($\mathcal{T}$) or graph management ($\mathcal{G}$): `fold` replaces
a selected turn $(h_i,a_i,o_i)$ with a concise summary note in $F_t$, and
`unfold` restores the original turn from native history $H_t$ without
re-executing tools.

## AgentENV

Terminal-Bench 2.1 and QwenClawBench v1.1 default to AgentENV sandboxes via the
E2B SDK.

A client requires reachable API and sandbox endpoints, valid credentials, an
explicit owner, and prepared task templates. Local AgentENV 0.2.4 servers
additionally require Linux 6.8+ with KVM/ublk support (older hosts can still
connect as clients to a remote AgentENV service).

Recommended readiness sequence:

1. Verify client/server versions and authenticated API access.
2. Confirm that every selected task ID maps to a prepared template.
3. Boot a minimal sandbox, run a command, and check file upload/download.
4. Validate task runtime dependencies, verifiers, and concurrency limits.

See [AgentENV setup](agentenv.md) for profile schemas, SHA-256 manifests, and
E2B environment variables.

## Docker-in-Docker

DinD runs an isolated Docker daemon inside an outer container with its own image
store, containers, and networks. Connect the harness to the inner daemon socket
explicitly (mounting `/var/run/docker.sock` from the host accesses the host
daemon rather than DinD). Verify daemon startup, resource limits, exit codes,
file roundtrips, networking, and image loading before running tasks.

## Direct host Docker

Direct Docker connects to an existing host Docker daemon without nested
virtualization. Expose the daemon socket only to trusted controllers, assign
unique run-owned names and resource limits (CPU, memory, PIDs), and clean up
only containers owned by the run.

BrowseComp-Plus CLM supports host Docker and optional AgentENV. For
Self-Context on Terminal-Bench 2.1 or QwenClawBench v1.1, set
`NATIVE_BACKEND=docker` to select the local host-Docker backend explicitly while
keeping AgentENV as the default. See the
[native Docker instructions](../benchmarks/configs/provenance/native-docker-backend.md)
for configuration details and a single-task smoke command, and
[actor-input attestations](../benchmarks/configs/provenance/tb-actor-fixtures.md)
for Terminal-Bench fixture verification.

For offline Terminal-Bench image staging, verify archive byte counts, SHA-256
digests, and OCI manifest/config identities before loading, and keep site
archives and credentials outside the repository.
