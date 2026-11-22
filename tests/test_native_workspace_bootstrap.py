"""Stateful, capture-only QC workspace startup; never creates a real sandbox."""

import asyncio
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = "/home/node/workspace"


@contextmanager
def fake_adapters():

    class E2BEnvironment:

        async def exec(self, command, *, cwd=None, user=None):
            return await self._dispatch_command(
                command,
                cwd=cwd or WORKSPACE,
                env=None,
                timeout_sec=None,
                user=user,
            )

        async def _dispatch_command(self, command, **kw):
            return await self._sandbox.commands.run(
                cmd=command,
                cwd=kw["cwd"],
                user=kw["user"],
                envs=kw["env"],
                background=True,
                timeout=0,
            )

        async def ensure_dirs(self, targets):
            self.state["events"].append(("ensure_dirs", list(targets)))
            if not self.state["workspace_exists"]:
                raise AssertionError(
                    "ensure_dirs ran before default cwd existed"
                )
            if self.state["fail"] == "ensure":
                raise RuntimeError("mock ensure failure")
            await self.exec("mkdir -p /logs/agent /logs/verifier", user="root")

        async def stop(self, delete):
            self.state["deleted"] = delete

    fake = ModuleType("harbor.environments.e2b")
    fake.E2BEnvironment = E2BEnvironment
    names = ("harnesses.native.agentenv", "harnesses.native.agentenv16")
    saved = {name: sys.modules.get(name) for name in names}
    for name in names:
        sys.modules.pop(name, None)
    try:
        with (
            patch.dict(sys.modules, {"harbor.environments.e2b": fake}),
            patch.dict("os.environ", {}, clear=True),
        ):
            shared = importlib.import_module(names[0])
            clm = importlib.import_module(names[1])
            yield (shared.AgentEnvEnvironment, clm.ClmAgentEnv)
    finally:
        for name in names:
            sys.modules.pop(name, None)
            if saved[name] is not None:
                sys.modules[name] = saved[name]


def environment_for(cls, root, fail=None):
    environment = object.__new__(cls)
    environment.environment_dir = root / "environment"
    workspace = environment.environment_dir / "workspace"
    for name, contents in (
        ("tests/public.txt", b"original public fixture"),
        ("logs/static.txt", b"original static fixture"),
    ):
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    environment._image_path = None
    environment.state = {
        "workspace_exists": False,
        "events": [],
        "calls": [],
        "fail": fail,
        "copied": None,
        "owner": None,
        "root_tests": True,
        "deleted": False,
    }
    state = environment.state

    async def run(**kwargs):
        state["calls"].append(kwargs)
        state["events"].append(("dispatch", kwargs["cwd"]))
        if kwargs["cwd"] != "/" and (not state["workspace_exists"]):
            raise RuntimeError("mock envd: configured cwd does not exist")
        command = kwargs["cmd"]
        if command.endswith("mkdir -p " + WORKSPACE):
            if fail == "bootstrap":
                return SimpleNamespace(return_code=1)
            state["workspace_exists"] = True
        elif command.endswith("chown -R node:node " + WORKSPACE):
            if state["copied"] is None:
                raise AssertionError("ownership before fixture upload")
            if fail == "ownership":
                return SimpleNamespace(return_code=1)
            state["owner"] = "node:node"
        elif command.endswith("rm -rf /tests"):
            if fail == "root_tests":
                return SimpleNamespace(return_code=1)
            state["root_tests"] = False
        return SimpleNamespace(return_code=0)

    async def exists():
        return True

    async def create():
        state["events"].append(("create", None))
        environment._sandbox = SimpleNamespace(
            commands=SimpleNamespace(run=run)
        )

    def mount_targets(*, writable_only):
        if writable_only is not True:
            raise AssertionError(
                "read-only verifier mount must not be provisioned for the actor"
            )
        state["events"].append(("mount_targets", writable_only))
        return ["/logs/agent", "/logs/verifier"]

    async def upload_dir(source, target):
        if not state["workspace_exists"] or not any(
            event[0] == "ensure_dirs" for event in state["events"]
        ):
            raise AssertionError("upload before bootstrap/mount setup")
        if target != WORKSPACE:
            raise AssertionError("workspace target changed")
        if fail == "upload":
            raise RuntimeError("mock upload failure")
        state["copied"] = {
            str(path.relative_to(source)): path.read_bytes()
            for path in source.rglob("*")
            if path.is_file()
        }
        state["events"].append(("upload", target))

    environment._does_template_exist = exists
    environment._create_sandbox = create
    environment._mount_targets = mount_targets
    environment.upload_dir = upload_dir
    return environment


class TestWorkspaceBootstrap:

    @pytest.mark.parametrize("adapter_index", [0, 1])
    def test_root_bootstrap_precedes_default_cwd_and_preserves_fixtures_for_both_versions(
        self, adapter_index
    ):
        with fake_adapters() as classes:
            assert classes[0].start is classes[1].start
            with TemporaryDirectory() as temp:
                environment = environment_for(
                    classes[adapter_index], Path(temp)
                )
                asyncio.run(environment.start(False))
                state = environment.state
                first = state["calls"][0]
                assert first["cwd"] == "/"
                assert first["user"] == "root"
                assert first["cmd"].endswith("mkdir -p " + WORKSPACE)
                assert state["events"][:3] == [
                    ("create", None),
                    ("dispatch", "/"),
                    ("mount_targets", True),
                ]
                for call in state["calls"][1:]:
                    assert call["cwd"] == WORKSPACE
                assert state["copied"] == {
                    "tests/public.txt": b"original public fixture",
                    "logs/static.txt": b"original static fixture",
                }
                assert state["owner"] == "node:node"
                assert not state["root_tests"]
                assert not state["deleted"]
                assert state["calls"][-1]["cmd"].endswith("rm -rf /tests")

    @pytest.mark.parametrize("adapter_index", [0, 1])
    @pytest.mark.parametrize(
        "failure", ("bootstrap", "ensure", "upload", "ownership", "root_tests")
    )
    def test_owned_sandbox_cleanup_on_each_startup_failure_for_both_versions(
        self, adapter_index, failure
    ):
        with fake_adapters() as classes, TemporaryDirectory() as temp:
            environment = environment_for(
                classes[adapter_index], Path(temp), fail=failure
            )
            with pytest.raises(RuntimeError):
                asyncio.run(environment.start(False))
            assert environment.state["deleted"]
            assert environment.state["calls"][0]["cwd"] == "/"
            if failure == "bootstrap":
                assert not any(
                    event[0] == "ensure_dirs"
                    for event in environment.state["events"]
                )
                assert len(environment.state["calls"]) == 1
