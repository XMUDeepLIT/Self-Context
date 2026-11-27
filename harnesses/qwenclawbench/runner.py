"""Run QwenClawBench with configured task assets and sandbox transport."""

import functools
import hashlib
import io
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid

from harnesses.native.assets import validate_connection
from harnesses.qwenclawbench.docker_transport import DockerSandbox
from harnesses.qwenclawbench.settings import QwenClawSettings

SETTINGS = globals().get("NATIVE_SETTINGS")
if SETTINGS is None:
    SETTINGS = QwenClawSettings.from_environment(os.environ)
if SETTINGS.backend == "agentenv":
    from e2b.sandbox.commands.command_handle import CommandExitException

    validate_connection(os.environ)
else:
    # Never load E2B or require its connection credentials on the Docker route.
    class CommandExitException(Exception):
        """Unused compatibility exception on the Docker transport."""


MODEL = SETTINGS.model
PROVIDER = SETTINGS.provider
ROOT = pathlib.Path(__file__).resolve().parent / "upstream"
sys.path.insert(0, str(ROOT))
# Register sandbox patches before importing upstream entry points.
# pylint: disable-next=wrong-import-position
import lib_docker

lib_docker.OPENCLAW_HOME = SETTINGS.openclaw_home
lib_docker.ENV_FILE = SETTINGS.runtime_environment
# Never invoke upstream docker cleanup. Each owned sandbox is killed in stop().
_owned_containers = set()


def cleanup_owned():
    """Delete only the sandboxes tracked by this actor run."""
    count = 0
    for container in list(_owned_containers):
        container.stop()
        count += 1
    return count


lib_docker.cleanup_containers = cleanup_owned


def create_sync(factory, **kwargs):
    """Create the explicit AgentENV sandbox used by the native actor."""
    return factory(**kwargs)


class AgentEnvContainer:
    """Adapt the upstream container API to an owned sandbox."""

    def __init__(
        self,
        container_name,
        # The upstream container factory always supplies an image argument.
        # pylint: disable-next=unused-argument
        image=None,
        env_file=None,
        openclaw_home=None,
    ):
        """Bind the run's model, sandbox, and native OpenClaw configuration."""
        self.container_name = container_name
        self.home = openclaw_home or lib_docker.OPENCLAW_HOME
        self.env_file = env_file or lib_docker.ENV_FILE
        self.sandbox = None

    def start(self):
        """Start the owned sandbox and prepare the native OpenClaw runtime."""
        env = {}
        if self.env_file.exists():
            for line in self.env_file.read_text().splitlines():
                if (
                    not line.strip()
                    or line.lstrip().startswith("#")
                    or "=" not in line
                ):
                    continue
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        if SETTINGS.backend == "docker":
            self.sandbox = DockerSandbox(
                image=SETTINGS.docker_image,
                envs=env,
                cpu=SETTINGS.requested_cpu,
                memory_mb=SETTINGS.requested_memory_mb,
                network=SETTINGS.docker_network,
            )
        else:
            self.sandbox = self._create_agentenv(env)
        _owned_containers.add(self)
        try:
            if SETTINGS.backend == "docker":
                result = self.exec(["rm", "-rf", "/tests"], user="0")
                if result.returncode:
                    raise RuntimeError(
                        "Could not remove preinstalled verifier tests"
                    )
            with tempfile.TemporaryDirectory() as td:
                dest = pathlib.Path(td) / "openclaw"
                dest.mkdir()
                for f in self.home.iterdir():
                    if f.name in ("agents", ".env"):
                        continue

                    if f.is_dir():
                        shutil.copytree(f, dest / f.name)
                    else:
                        shutil.copy2(f, dest / f.name)
                cfg = dest / "openclaw.json"
                d = json.loads(cfg.read_text())
                provider = d["models"]["providers"][PROVIDER]
                provider["baseUrl"] = SETTINGS.base_url
                provider["headers"] = {
                    **provider.get("headers", {}),
                    "X-Session-ID": (
                        SETTINGS.policy
                        + "-"
                        + self.container_name
                        + "-"
                        + self.sandbox.sandbox_id
                    ),
                }
                provider["models"][0]["id"] = provider["models"][0]["name"] = (
                    MODEL
                )
                provider["models"][0]["contextWindow"] = SETTINGS.context_window
                d["agents"]["defaults"]["model"]["primary"] = (
                    PROVIDER + "/" + MODEL
                )
                cfg.write_text(json.dumps(d, ensure_ascii=False))
                # Docker normally mounts over the image's existing home; do not
                # nest the copy.
                r = self.exec(["rm", "-rf", "/home/node/.openclaw"], user="0")
                if r.returncode:
                    raise RuntimeError("could not replace sandbox config")
                self.copy_to(dest, "/home/node/.openclaw")
            r = self.exec(
                ["chown", "-R", "1000:1000", "/home/node/.openclaw"], user="0"
            )
            if r.returncode:
                raise RuntimeError(
                    "openclaw configuration chown failed: " + r.stderr
                )
            if SETTINGS.policy in ("selfcompact", "mem1"):
                # Delegation is loaded only after native sandbox initialization.
                # pylint: disable-next=import-outside-toplevel
                from harnesses.qwenclawbench.delegation import apply

                apply(self, settings=SETTINGS)
                self._delegate_ready = True
        except BaseException:
            self.stop()
            raise

    def _create_agentenv(self, env):
        # E2B is optional and must not load on the Docker route.
        # pylint: disable-next=import-outside-toplevel
        from e2b import Sandbox

        return create_sync(
            Sandbox.create,
            template=SETTINGS.template,
            timeout=SETTINGS.sandbox_timeout,
            metadata={
                "owner": SETTINGS.owner,
                "project": SETTINGS.policy,
                "run_name": SETTINGS.run_name,
                "model": MODEL,
                "environment_name": self.container_name,
                "requested_cpu": str(SETTINGS.requested_cpu),
                "requested_memory_mb": str(SETTINGS.requested_memory_mb),
            },
            envs=env,
            allow_internet_access=True,
            request_timeout=SETTINGS.request_timeout,
        )

    def exec(self, cmd, timeout=None, workdir=None, user=None):
        """Execute a command and retain native exit metadata."""
        if getattr(self, "_delegate_ready", False) and any(
            "openclaw" in str(x) for x in cmd
        ):
            cmd = [
                "env",
                "NB_EXACT_CONTEXT_ADMISSION_BRIDGE=131072",
                "NB_EXTERNAL_POLICY_OWNS_RAW_CONTEXT=131072",
                "NB_EXTERNAL_POLICY_METHOD=" + SETTINGS.policy,
                *cmd,
            ]
        command = shlex.join([str(x) for x in cmd])
        who = "root" if user == "0" else "node"
        try:
            r = self.sandbox.commands.run(
                command,
                user=who,
                cwd=workdir or "/",
                timeout=timeout or 120,
                request_timeout=(timeout or 120) + 30,
            )
            return subprocess.CompletedProcess(
                cmd, r.exit_code, r.stdout or "", r.stderr or ""
            )
        except CommandExitException as e:
            return subprocess.CompletedProcess(
                cmd, e.exit_code, e.stdout or "", e.stderr or ""
            )
        # Translate SDK command failures to the native container result.
        # Always release the native sandbox when initialization fails.
        # pylint: disable-next=broad-exception-caught
        except Exception as e:  # noqa: BLE001
            return subprocess.CompletedProcess(
                cmd, -1, "", f"{SETTINGS.backend} execution error: {e!r}"
            )

    def _put(self, data: bytes, target: str) -> None:
        """Verify uploaded chunks and their assembled content digest."""
        # Chunk and verify: AgentENV may silently acknowledge incomplete writes.
        chunk = 1024 * 1024
        directory = "/tmp/qc-upload-" + uuid.uuid4().hex
        r = self.exec(["mkdir", "-p", directory], user="0")
        if r.returncode:
            raise RuntimeError("staging mkdir failed")
        n = (len(data) + chunk - 1) // chunk
        missing = list(range(n))
        for _ in range(8):
            for i in missing:
                self.sandbox.files.write(
                    f"{directory}/{i:05d}",
                    data[i * chunk : (i + 1) * chunk],
                    user="root",
                )
            r = self.exec(
                [
                    "sh",
                    "-c",
                    (
                        f'for f in {shlex.quote(directory)}/*; do [ -f "$f" ] '
                        f'&& stat -c "%n %s" "$f"; done'
                    ),
                ],
                user="0",
            )
            found = {}
            for line in r.stdout.splitlines():
                try:
                    k, v = line.rsplit(" ", 1)
                    found[int(pathlib.Path(k).name)] = int(v)
                except ValueError:
                    pass
            missing = [
                i
                for i in range(n)
                if found.get(i) != min(chunk, len(data) - i * chunk)
            ]
            if not missing:
                break
        if missing:
            raise RuntimeError(
                f"AgentENV upload chunks missing: {len(missing)}"
            )
        digest = hashlib.sha256(data).hexdigest()
        cmd = (
            f"cat {shlex.quote(directory)}/* > {shlex.quote(target)} && test "
            f'"$(wc -c < {shlex.quote(target)})" -eq {len(data)} && test '
            f"\"$(sha256sum {shlex.quote(target)} | cut -d ' ' -f1)\" = "
            f"{digest} && rm -rf {shlex.quote(directory)}"
        )
        r = self.exec(["sh", "-c", cmd], user="0")
        if r.returncode:
            raise RuntimeError("AgentENV uploaded file validation failed")

    def copy_to(self, local_path, container_path):
        """Upload and verify an archive before extracting it."""
        p = pathlib.Path(local_path)
        remote = "/tmp/qc-" + uuid.uuid4().hex + ".tar.gz"
        with io.BytesIO() as f:
            with tarfile.open(fileobj=f, mode="w:gz") as t:
                t.add(p, arcname=p.name)
            payload = f.getvalue()
        dest = pathlib.PurePosixPath(container_path)
        parent = str(dest.parent)
        r = self.exec(["mkdir", "-p", parent], user="0")
        if r.returncode:
            raise RuntimeError("destination mkdir failed")
        for _ in range(4):
            self._put(payload, remote)
            # Docker cp to a nonexistent destination renames the top-level
            # source to dest.
            tmp = "/tmp/qc-extract-" + uuid.uuid4().hex
            cmd = (
                f"mkdir -p {shlex.quote(tmp)} && tar -xzf "
                f"{shlex.quote(remote)} -C {shlex.quote(tmp)} && mv "
                f"{shlex.quote(tmp + "/" + p.name)} "
                f"{shlex.quote(container_path)} && rm -rf {shlex.quote(tmp)} "
                f"{shlex.quote(remote)}"
            )
            r = self.exec(["sh", "-c", cmd], user="0", timeout=300)
            if not r.returncode:
                return
        raise RuntimeError("AgentENV copy_to failed: " + r.stderr)

    def copy_from(self, container_path, local_path):
        """Download and extract the original workspace archive."""
        remote = "/tmp/qc-download-" + uuid.uuid4().hex + ".tar.gz"
        # The official runner uses this to copy workspace contents (path ends in
        # /.); archive contents, not the directory.
        path = container_path.removesuffix("/.")
        r = self.exec(
            ["tar", "-czf", remote, "-C", path, "."], user="0", timeout=300
        )
        if r.returncode:
            raise RuntimeError("AgentENV workspace archive failed: " + r.stderr)
        data = self.sandbox.files.read(
            remote, format="bytes", user="root", request_timeout=300
        )
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(local_path, filter="data")
        self.exec(["rm", "-f", remote], user="0")

    def stop(self):
        """Close only the actor's owned resources and sandbox."""
        if self.sandbox:
            try:
                self.sandbox.kill()
            finally:
                self.sandbox = None
                _owned_containers.discard(self)


lib_docker.DockerContainer = AgentEnvContainer

# Register sandbox patches before importing upstream entry points.
# pylint: disable-next=wrong-import-position
import lib_grading

# Bind the upstream private loader to this run-owned environment.
# pylint: disable-next=protected-access
lib_grading._load_openclaw_env = functools.partial(
    # Bind the upstream private loader to this run-owned environment.
    # pylint: disable-next=protected-access
    lib_grading._load_openclaw_env,
    env_file=SETTINGS.runtime_environment,
)
# Upstream parses --judge but does not forward it to grade_task. Explicitly
# pass the requested judge without changing the grading algorithm.
# Register sandbox patches before importing upstream entry points.
# pylint: disable-next=wrong-import-position
import benchmark

if "--judge" in sys.argv:
    judge_index = sys.argv.index("--judge")
    if judge_index + 1 >= len(sys.argv):
        raise SystemExit("--judge requires a model")
    benchmark.grade_task = functools.partial(
        benchmark.grade_task, judge_model=sys.argv[judge_index + 1]
    )
if __name__ == "__main__":
    benchmark.main()
