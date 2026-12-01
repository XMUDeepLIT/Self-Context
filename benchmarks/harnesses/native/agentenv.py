"""AgentENV transport with explicit owners and verified task templates."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from harbor.environments.e2b import E2BEnvironment

from harnesses.native.uploads import VerifiedUploads

_ENV_KEYS = ("E2B_API_URL", "E2B_SANDBOX_URL", "E2B_API_KEY")
_PROXY_VARS = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "all_proxy",
)
_TEMPLATE_ENV = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "PIP_TRUSTED_HOST",
    "NPM_CONFIG_REGISTRY",
    "npm_config_registry",
    "GOPROXY",
    "GOSUMDB",
    "GONOSUMDB",
    "GOPRIVATE",
)


def _load_connection() -> None:
    """Validate explicit AgentENV connection and owner inputs."""
    # Resolve native SDK and resource types at sandbox setup time.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import validate_connection

    validate_connection(os.environ)


def _shq(s: str) -> str:
    """Quote a value for the remote POSIX shell."""
    return "'" + s.replace("'", "'\\''") + "'"


def _drop_proxies() -> None:
    """Exclude local HTTP proxies from the configured AgentENV connection."""
    for k in _PROXY_VARS:
        os.environ.pop(k, None)
    host = re.sub(r"^https?://", "", os.environ.get("E2B_API_URL", "")).split(
        ":"
    )[0]
    for k in ("NO_PROXY", "no_proxy"):
        cur = [h for h in os.environ.get(k, "").split(",") if h and h != "*"]
        if host and host not in cur:
            cur.append(host)
        os.environ[k] = ",".join(cur)


class AgentEnvEnvironment(VerifiedUploads, E2BEnvironment):
    """Use explicit AgentENV templates and verified uploads."""

    @classmethod
    def preflight(cls) -> None:
        """Validate AgentENV connection settings before Harbor's preflight."""
        _load_connection()
        _drop_proxies()
        super().preflight()

    def __init__(self, *args, **kwargs):
        """Bind the trial's verified template and explicit sandbox owner."""
        _load_connection()
        _drop_proxies()
        super().__init__(*args, **kwargs)
        task_dir = Path(self.environment_dir).resolve().parent.name
        # an explicit task -> template map (AGENTENV_TEMPLATE_MAP, JSON) wins:
        # existing shared templates that
        # were verified against the official images; otherwise our own build of
        # the task's Dockerfile

        # Resolve native SDK and resource types at sandbox setup time.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.assets import validate_template_map

        tmap = validate_template_map(Path(os.environ["AGENTENV_TEMPLATE_MAP"]))
        if task_dir not in tmap:
            raise ValueError(f"No explicit verified template for {task_dir}")
        self._template_name = tmap[task_dir]
        self._owner = os.environ["AGENTENV_OWNER"]
        # AgentENV's envd replaces the image's ENV PATH with a fixed default (Go
        # images then have no `go`;
        # Sandbox.create(envs=) / commands.run(envs=) do not override it). The
        # image PATH, read from the
        # registry config (AGENTENV_PATH_MAP, JSON task -> PATH), is exported at
        # the head of every command.
        self._image_path = None
        if os.environ.get("AGENTENV_PATH_MAP"):

            self._image_path = json.loads(
                Path(os.environ["AGENTENV_PATH_MAP"]).read_text(
                    encoding="utf-8"
                )
            ).get(task_dir)

    async def _dispatch_command(self, command: str, **kw):
        # Shared with the Harbor16 CLM subclass. Merge before calculating the
        # explicitly supplied keys, so template cleanup preserves operator
        # egress.
        # Resolve native SDK and resource types at sandbox setup time.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.native.egress import command_egress_env

        original_env = kw.get("env")
        guest_env = command_egress_env(original_env)
        if guest_env is not original_env:
            kw["env"] = guest_env
        prefix = ""
        if self._image_path:
            prefix += "export PATH=" + _shq(self._image_path) + "; "
        # Shared templates bake proxy / package-mirror ENV (HTTP(S)_PROXY,
        # NO_PROXY without
        # localhost, PIP_INDEX_URL, NPM/GO mirrors, UV_*, HARBOR_NEXUS_*) that
        # the docker runs never had: drop
        # them unless harbor passes the variable explicitly for this command
        # (e.g. the agent's egress proxy).
        if os.environ.get("AGENTENV_CLEAN_TEMPLATE_ENV", "1") == "1":
            given = set((kw.get("env") or {}).keys())
            drop = [v for v in _TEMPLATE_ENV if v not in given]
            if drop:
                prefix += "unset " + " ".join(drop) + "; "
            prefix += (
                "for _v in $(env | grep -oE '^(UV_|HARBOR_NEXUS_)[A-Za-z0-9"
                '_]*\'); do case " $GIVEN_ENV " in *" $_v "*) ;; *) '
                'unset "$_v";; esac; done; '
            ).replace("$GIVEN_ENV", " ".join(sorted(given)))
        return await super()._dispatch_command(prefix + command, **kw)

    async def start(self, force_build: bool):
        """Start the sandbox and clear inherited template proxies."""
        if force_build:
            raise ValueError("Native evaluation never builds templates")
        workspace = Path(self.environment_dir) / "workspace"
        if workspace.is_dir():
            if not await self._does_template_exist():
                raise RuntimeError(
                    "Explicit verified OpenClaw template unavailable"
                )
            await self._create_sandbox()
            try:
                # Envd validates cwd before executing a command. The configured
                # QC cwd may not exist in a fresh template, so bootstrap it from
                # / before ensure_dirs (which uses the configured default cwd).
                result = await self.exec(
                    "mkdir -p /home/node/workspace", user="root", cwd="/"
                )
                if result.return_code:
                    raise RuntimeError("Workspace directory creation failed")
                await self.ensure_dirs(self._mount_targets(writable_only=True))
                await self.upload_dir(workspace, "/home/node/workspace")
                result = await self.exec(
                    "chown -R node:node /home/node/workspace", user="root"
                )
                if result.return_code:
                    raise RuntimeError("Workspace ownership setup failed")
            except BaseException:
                await self.stop(delete=True)
                raise
        else:
            await super().start(False)
        # Shared templates may carry a pre-baked /tests (fail-to-pass names,
        # gold checkout command): never let
        # the agent see it. The verifier uploads the task's own tests/ at
        # verification time.
        result = await self.exec("rm -rf /tests", user="root")
        if result.return_code:
            await self.stop(delete=True)
            raise RuntimeError(
                "Could not remove verifier tests before actor startup"
            )

    async def _create_template(self):
        raise RuntimeError(
            f"AgentENV template "
            f"{self._template_name!r}"
            f" unavailable; supply a verified prebuilt template"
        )

    async def _create_sandbox(self):
        # same as E2BEnvironment._create_sandbox, plus the owner tag
        # Resolve native SDK and resource types at sandbox setup time.
        # pylint: disable=import-outside-toplevel
        from e2b import AsyncSandbox
        from harbor.models.task.config import NetworkMode
        # pylint: enable=import-outside-toplevel

        self._sandbox = await AsyncSandbox.create(
            template=self._template_name,
            metadata={
                "environment_name": self.environment_name,
                "session_id": self.session_id,
                "owner": self._owner,
            },
            envs=self._startup_env(),
            timeout=86_400,
            allow_internet_access=(
                self.network_policy.network_mode != NetworkMode.NO_NETWORK
            ),
            network=self._sandbox_create_network_options(),
        )
