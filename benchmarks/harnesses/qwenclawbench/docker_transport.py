"""Owned local-Docker transport for the unchanged QC container adapter.

Implements only the command/file operations the native adapter uses. No host
workspace or private configuration is mounted into the actor container.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

from harnesses.native.docker_isolation import verify_container

_QC_NETWORK_NAME = re.compile(r"sc-qc-[a-z0-9][a-z0-9_-]*")
_QC_NETWORK_LABEL = "org.selfcontext.network"
_DOCKER_ID = re.compile(r"[0-9a-f]{64}")


def validate_network(network: str) -> str:
    """Check syntax only; named networks are verified on the actor's daemon."""
    if network not in {"default", "none"} and not _QC_NETWORK_NAME.fullmatch(
        network
    ):
        raise ValueError(
            "QWENCLAW_DOCKER_NETWORK must be default or none, or match "
            "sc-qc-[a-z0-9][a-z0-9_-]*"
        )
    return network


def _verify_named_attachment(
    inspected, actor: str, name: str, network_id: str, *, started: bool
) -> None:
    if (
        not isinstance(inspected, list)
        or len(inspected) != 1
        or not isinstance(inspected[0], dict)
        or inspected[0].get("Id") != actor
    ):
        raise RuntimeError("QC Docker did not inspect the owned actor")
    config = inspected[0]
    host = config.get("HostConfig")
    settings = config.get("NetworkSettings")
    networks = settings.get("Networks") if isinstance(settings, dict) else None
    if (
        isinstance(host, dict)
        and host.get("NetworkMode") == network_id
        and isinstance(networks, dict)
        and len(networks) == 1
    ):
        key, endpoint = next(iter(networks.items()))
        endpoint_id = (
            endpoint.get("NetworkID") if isinstance(endpoint, dict) else None
        )
        # Docker can leave the endpoint ID explicitly blank until start.
        if key in (name, network_id) and (
            endpoint_id == network_id or (not started and endpoint_id == "")
        ):
            return
    raise RuntimeError("QC Docker did not retain the sole verified network ID")


def validate_image(image: str) -> str:
    """Require a content-addressed prepared OpenClaw image, never a tag."""
    if not re.fullmatch(r"(?:[^\s@]+@)?sha256:[0-9a-f]{64}", image):
        raise ValueError(
            "QWENCLAW_DOCKER_IMAGE requires IMAGE@sha256:DIGEST "
            "or sha256:IMAGE_ID"
        )
    return image


def validate_profile_image(
    profile_path: Path, profile: dict, image: str
) -> None:
    """Bind the actor image to the unchanged exported QC Dockerfile base.

    Inspection is read-only and local: operators must prepare images before
    launch. A content-addressed but unrelated OpenClaw image is not equivalent.
    """
    validate_image(image)
    tasks = profile_path.resolve().parent / profile["tasks"]
    bases = set()
    for task in tasks.iterdir():
        if not task.is_dir():
            continue
        text = (task / "environment/Dockerfile").read_text()
        matches = re.findall(r"(?im)^FROM\s+(\S+)\s*$", text)
        if len(matches) != 1 or "$" in matches[0]:
            raise ValueError(
                "QC Docker requires one explicit exported base image"
            )
        bases.add(matches[0])
    if len(bases) != 1:
        raise ValueError("QC OpenClaw requires one shared exported base image")

    def inspect(reference):
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", reference],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        value = result.stdout.strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
            raise ValueError(
                "Docker did not return a content-addressed image ID"
            )
        return value

    if inspect(image) != inspect(next(iter(bases))):
        raise ValueError(
            "QC Docker image differs from the verified task export base"
        )


class DockerSandbox:
    """Synchronous transport owned by its unique returned container ID."""

    def __init__(
        self,
        *,
        image: str,
        envs: dict[str, str],
        cpu: int,
        memory_mb: int,
        network: str = "default",
    ):
        """Create a resource-limited actor without host configuration mounts."""
        validate_image(image)
        validate_network(network)
        if cpu <= 0 or memory_mb <= 0:
            raise ValueError(
                "QC Docker requires positive CPU and memory limits"
            )
        if any(key.startswith("JUDGE_") for key in envs):
            raise ValueError("Judge configuration must not enter the actor")
        self.sandbox_id = ""
        self.commands = self
        self.files = self
        # Never place credentials on the process command line.
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / "runtime.env"
            for key, value in envs.items():
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or any(
                    c in value for c in "\r\n"
                ):
                    raise ValueError("Invalid Docker environment entry")
            env_file.write_text("".join(f"{k}={v}\n" for k, v in envs.items()))
            env_file.chmod(0o600)
            named = network not in {"default", "none"}
            network_ref = self._resolve_network(network) if named else network
            result = self._call(
                [
                    "create",
                    *(
                        ["--network", network_ref]
                        if network != "default"
                        else []
                    ),
                    "--pull=never",
                    "--runtime",
                    "runc",
                    "--env",
                    "NVIDIA_VISIBLE_DEVICES=void",
                    "--name",
                    "sc-qc-" + uuid.uuid4().hex,
                    "--label",
                    "self-context.native=qc",
                    "--cpus",
                    str(cpu),
                    "--memory",
                    str(memory_mb) + "m",
                    "--pids-limit",
                    "1024",
                    "--env-file",
                    str(env_file),
                    "--user",
                    "0",
                    "--workdir",
                    "/",
                    "--no-healthcheck",
                    "--entrypoint",
                    "sleep",
                    image,
                    "infinity",
                ],
                timeout=300,
            )
        self.sandbox_id = result.stdout.strip()
        if not _DOCKER_ID.fullmatch(self.sandbox_id):
            raise RuntimeError("Docker did not return a container ID")
        try:
            inspected = json.loads(
                self._call(["inspect", self.sandbox_id]).stdout
            )
            if named:
                _verify_named_attachment(
                    inspected,
                    self.sandbox_id,
                    network,
                    network_ref,
                    started=False,
                )
            config = inspected[0]
            verify_container(config, cpu=cpu)
            if (
                network == "none"
                and config["HostConfig"].get("NetworkMode") != "none"
            ):
                raise RuntimeError("QC Docker did not retain network=none")
            for entry in config["Config"].get("Env") or []:
                key, _, value = entry.partition("=")
                if key.startswith("JUDGE_") and value:
                    raise ValueError(
                        "QC image contains baked judge configuration"
                    )
            if named:
                self._inspect_network(
                    network, network_ref, actor=self.sandbox_id
                )
            self._call(["start", self.sandbox_id], timeout=120)
            if named:
                # Only the inert sleep entrypoint may run before this check.
                inspected = json.loads(
                    self._call(["inspect", self.sandbox_id]).stdout
                )
                _verify_named_attachment(
                    inspected,
                    self.sandbox_id,
                    network,
                    network_ref,
                    started=True,
                )
            self._call(
                [
                    "exec",
                    "--user",
                    "0",
                    self.sandbox_id,
                    "sh",
                    "-c",
                    "command -v timeout >/dev/null",
                ]
            )
        except BaseException:
            self.kill()
            raise

    def _resolve_network(self, name: str) -> str:
        # Reject duplicate exact names even on daemons that resolve one match.
        ids = self._call(
            [
                "network",
                "ls",
                "--no-trunc",
                "--filter",
                f"name=^{name}$",
                "--format",
                "{{.ID}}",
            ],
            timeout=30,
        ).stdout.splitlines()
        if len(ids) != 1 or not _DOCKER_ID.fullmatch(ids[0]):
            raise RuntimeError(
                "QC Docker requires one full ID for the named network"
            )
        self._inspect_network(name, ids[0])
        return ids[0]

    def _inspect_network(
        self, name: str, network_id: str, *, actor: str | None = None
    ) -> None:
        inspected = json.loads(
            self._call(["network", "inspect", network_id], timeout=30).stdout
        )
        if (
            not isinstance(inspected, list)
            or len(inspected) != 1
            or not isinstance(inspected[0], dict)
        ):
            raise RuntimeError("QC Docker requires one inspected named network")
        network = inspected[0]
        labels = network.get("Labels")
        if (
            network.get("Id") != network_id
            or network.get("Name") != name
            or network.get("Driver") != "bridge"
            or network.get("Scope") != "local"
            or network.get("Internal") is not True
            or network.get("EnableIPv4") is not True
            or network.get("EnableIPv6") is not False
            or network.get("Ingress")
            or network.get("ConfigOnly")
            or not isinstance(labels, dict)
            or labels.get(_QC_NETWORK_LABEL) != "qc"
        ):
            raise RuntimeError(
                "QC Docker requires a local internal IPv4-only bridge labeled "
                f"{_QC_NETWORK_LABEL}=qc"
            )
        members = network.get("Containers")
        if not isinstance(members, dict) or any(
            cid != actor for cid in members
        ):
            raise RuntimeError("QC Docker requires an unshared named network")

    @staticmethod
    def _call(args, *, timeout=120, check=True):
        return subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )

    def run(self, command, *, user, cwd, timeout, request_timeout=None):
        """Preserve exit codes, stdout and stderr, including failures."""
        del request_timeout
        try:
            result = self._call(
                [
                    "exec",
                    "--user",
                    user,
                    "--workdir",
                    cwd,
                    self.sandbox_id,
                    "timeout",
                    "-k",
                    "5",
                    str(timeout),
                    "sh",
                    "-c",
                    command,
                ],
                timeout=timeout + 30,
                check=False,
            )
            stderr = result.stderr
            if result.returncode in {124, 137, 143}:
                stderr += "\ncommand timed out"
            return SimpleNamespace(
                exit_code=result.returncode,
                stdout=result.stdout,
                stderr=stderr,
            )
        except subprocess.TimeoutExpired as exc:
            # Container is destroyed by the upstream task's finally block.
            partial = exc.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", errors="replace")
            return SimpleNamespace(
                exit_code=124,
                stdout=partial,
                stderr="command timed out",
            )

    def write(self, target, data, *, user):
        """Copy one chunk to the owned container."""
        del user
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload"
            path.write_bytes(data)
            self._call(
                ["cp", str(path), self.sandbox_id + ":" + target], timeout=300
            )

    # Match the E2B files.read keyword interface used by the shared adapter.
    # pylint: disable-next=redefined-builtin
    def read(self, target, *, format, user, request_timeout):
        """Read one archive from the owned container."""
        del format, user
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload"
            self._call(
                ["cp", self.sandbox_id + ":" + target, str(path)],
                timeout=request_timeout,
            )
            return path.read_bytes()

    def kill(self):
        """Remove only the exact container created by this instance."""
        if self.sandbox_id:
            self._call(["rm", "-f", self.sandbox_id], timeout=120)
            self.sandbox_id = ""
