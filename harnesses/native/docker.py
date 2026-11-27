"""Harbor's original Docker lifecycle with native actor isolation guards.

Task Dockerfiles, mounts, uploads and verifiers remain owned by Harbor.
"""

import asyncio
import json
import subprocess

import yaml
from harbor.environments.docker.docker import DockerEnvironment

from harnesses.native.docker_isolation import verify_container


class NativeDockerEnvironment(DockerEnvironment):
    """Run unchanged CPU-only tasks on the authorized local Docker daemon."""

    @property
    def _docker_compose_paths(self):
        """Append isolation settings after task-authored overrides."""
        paths = super()._docker_compose_paths
        services = {"main"}
        for path in paths:
            document = yaml.safe_load(path.read_text()) or {}
            for name, service in (document.get("services") or {}).items():
                services.add(name)
                reservations = (
                    (service.get("deploy") or {}).get("resources") or {}
                ).get("reservations") or {}
                if (
                    service.get("devices")
                    or service.get("gpus")
                    or service.get("privileged")
                    or reservations.get("devices")
                    or service.get("device_cgroup_rules")
                ):
                    raise ValueError(
                        "Native Docker does not permit device access"
                    )
        if self.task_env_config.gpus:
            raise ValueError("Native Docker fallback supports CPU tasks only")
        cpu = self.task_env_config.cpus
        memory = self.task_env_config.memory_mb
        if not cpu or cpu <= 0 or not memory or memory <= 0:
            raise ValueError(
                "Native Docker requires task CPU and memory limits"
            )
        overlay = {
            name: {
                "runtime": "runc",
                "privileged": False,
                "environment": {"NVIDIA_VISIBLE_DEVICES": "void"},
            }
            for name in services
        }
        overlay["main"].update(cpus=float(cpu), mem_limit=f"{memory}m")
        path = self.trial_paths.trial_dir / "native-docker-isolation.json"
        path.write_text(json.dumps({"services": overlay}))
        return [*paths, path]

    async def start(self, force_build: bool):
        """Enforce actual isolation before any actor or verifier executes."""
        try:
            await super().start(force_build)
            containers = await self._run_docker_compose_command(["ps", "-q"])
            ids = containers.stdout.split()
            if not ids:
                raise RuntimeError("Native Docker started no containers")
            inspected = await asyncio.to_thread(
                subprocess.run,
                ["docker", "inspect", *ids],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            for config in json.loads(inspected.stdout):
                labels = config["Config"].get("Labels") or {}
                cpu = (
                    self.task_env_config.cpus
                    if labels.get("com.docker.compose.service") == "main"
                    else None
                )
                verify_container(config, cpu=cpu)
            result = await self.exec("rm -rf /tests", user="root", cwd="/")
            if result.return_code:
                raise RuntimeError(
                    "Could not remove preinstalled verifier tests"
                )
        except BaseException:
            await self.stop(delete=True)
            raise
