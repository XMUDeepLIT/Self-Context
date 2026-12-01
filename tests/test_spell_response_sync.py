"""Actual pinned Original.run + owned adapter, using local mock SDK/files only."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from harnesses.native.spell_response import SpellResponseSyncError

ROOT = Path(__file__).resolve().parents[1]
# Deliberately noncanonical whitespace: the adapter must preserve actual bytes.
RESPONSE = b'{ "ok":true, "usage": {"total":{"calls":33,"uncached_input_tokens":340235,"visible_output_tokens":111664}}, "result":"native result" }\n'


@pytest.fixture
def actors(monkeypatch):
    """Import unmodified source, isolating optional Harbor dependencies with stubs."""

    class Base:

        def __init__(self, logs_dir, model_name=None, **kwargs):
            self.logs_dir = logs_dir
            self.model_name = model_name

        def render_instruction(self, instruction):
            return instruction

    class NonZeroAgentExitCodeError(RuntimeError):
        pass

    leaves = {
        "harbor.agents.installed.base": {
            "BaseInstalledAgent": Base,
            "NonZeroAgentExitCodeError": NonZeroAgentExitCodeError,
        },
        "harbor.models.agent.context": {"AgentContext": SimpleNamespace},
        "harbor.models.trial.paths": {
            "EnvironmentPaths": SimpleNamespace(agent_dir="/logs/agent")
        },
    }
    for name, values in leaves.items():
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("SELF_CONTEXT_SHIM", "/mock-shim")
    monkeypatch.setenv("SELF_CONTEXT_API_BASE", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "mock-only-not-used")

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    original = load(
        "_spell_original_sync_test",
        "benchmarks/baselines/spell/spell_tb_agent.py",
    )
    monkeypatch.setitem(sys.modules, "baselines.spell.spell_tb_agent", original)
    owned = load(
        "_spell_owned_sync_test", "benchmarks/harnesses/native/spell_agent.py"
    )
    assert owned.OriginalSpellTBAgent is original.SpellTBAgent
    return original.SpellTBAgent, owned.SpellTBAgent, NonZeroAgentExitCodeError


class CommandExit(Exception):
    pass


class Environment:

    def __init__(self, response=RESPONSE, exit_code=0, pending=False):
        self.response = response
        self.exit_code = exit_code
        self.finished = False
        self.downloads = []
        self.commands = []
        self.release = asyncio.Event()
        if not pending:
            self.release.set()

    async def _dispatch_command(self, command, **kwargs):
        self.commands.append((command, kwargs))
        environment = self
        if len(self.commands) > 1:
            return SimpleNamespace(pid=876, wait=self.cleanup_wait)

        class Handle:
            pid = 12345

            async def wait(self):
                await environment.release.wait()
                environment.finished = True
                if environment.exit_code:
                    raise CommandExit()
                return SimpleNamespace(stdout="", stderr="", exit_code=0)

            async def kill(self):
                environment.release.set()

        return Handle()

    async def cleanup_wait(self):
        self.release.set()
        return SimpleNamespace(stdout="", stderr="", exit_code=0)

    async def exec(self, command, **kwargs):
        handle = await self._dispatch_command(command, **kwargs)
        try:
            await handle.wait()
        except CommandExit:
            pass  # Actual Harbor16/20 convert a terminal SDK exit to ExecResult.
        return SimpleNamespace(stdout="", stderr="", return_code=self.exit_code)

    async def download_file(self, source_path, target_path):
        assert (
            self.finished
        ), "response downloaded before actual command termination"
        self.downloads.append((source_path, Path(target_path)))
        assert source_path == "/logs/agent/spell-response.json"
        if self.response is None:
            raise FileNotFoundError(source_path)
        Path(target_path).write_bytes(self.response)


def test_pinned_original_reproduces_precollection_false_exit(actors, tmp_path):
    original, _, error = actors

    async def scenario():
        environment = Environment()
        actor = original(logs_dir=tmp_path, model_name="Qwen3.6-27B")
        with pytest.raises(error, match="Spell made no model call"):
            await actor.run("unchanged task", environment, SimpleNamespace())
        assert environment.finished and not environment.downloads
        assert not (tmp_path / "spell-response.json").exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("exit_code", [0, 17])
def test_owned_adapter_syncs_actual_33_call_response_before_original_read(
    actors,
    tmp_path,
    exit_code,
):
    _, owned, _ = actors

    async def scenario():
        environment = Environment(exit_code=exit_code, pending=True)
        actor = owned(logs_dir=tmp_path, model_name="Qwen3.6-27B")
        task = asyncio.create_task(
            actor.run("unchanged task", environment, SimpleNamespace())
        )
        while not environment.commands:
            await asyncio.sleep(0)
        assert not environment.finished
        assert not environment.downloads
        assert not (tmp_path / "spell-response.json").exists()
        environment.release.set()
        await task
        assert len(environment.downloads) == 1
        assert (tmp_path / "spell-response.json").read_bytes() == RESPONSE
        assert not list(tmp_path.glob(".spell-response-*.download"))
        context = SimpleNamespace(metadata=None)
        actor.populate_context_post_run(context)
        assert context.metadata["n_lm_calls"] == 33
        assert context.n_input_tokens == 340235
        assert context.n_output_tokens == 111664
        assert context.cost_usd is None
        request = json.loads((tmp_path / "spell-request.json").read_text())
        assert request["depth"] == 100 and request["budget"] == 0
        assert request["prompt"] == "unchanged task"
        receipt = json.loads((tmp_path / "spell-retention.json").read_text())
        assert receipt["response_sync"] == "downloaded-native-bytes"
        assert receipt["command_return_code"] == exit_code
        assert receipt["state"] == "returned"

    asyncio.run(scenario())


@pytest.mark.parametrize("response", [None, b"not valid JSON\n", b"[]\n"])
def test_missing_or_invalid_native_response_is_unknown_not_model_zero(
    actors, tmp_path, response
):
    _, owned, _ = actors

    async def scenario():
        environment = Environment(response=response)
        actor = owned(logs_dir=tmp_path, model_name="Qwen3.6-27B")
        with pytest.raises(
            SpellResponseSyncError, match="model-call count unknown"
        ):
            await actor.run("unchanged task", environment, SimpleNamespace())
        assert len(environment.downloads) == 1
        if response is not None:
            assert (tmp_path / "spell-response.json").read_bytes() == response
        else:
            assert not (tmp_path / "spell-response.json").exists()
        assert not list(tmp_path.glob(".spell-response-*.download"))

    asyncio.run(scenario())


def test_cancelled_owned_run_does_not_download_or_fake_return(actors, tmp_path):
    _, owned, _ = actors

    async def scenario():
        environment = Environment(pending=True)
        actor = owned(logs_dir=tmp_path, model_name="Qwen3.6-27B")
        task = asyncio.create_task(
            actor.run("unchanged task", environment, SimpleNamespace())
        )
        while not environment.commands:
            await asyncio.sleep(0)
        task.cancel("native-deadline")
        with pytest.raises(asyncio.CancelledError, match="native-deadline"):
            await task
        assert not environment.downloads
        assert not (tmp_path / "spell-response.json").exists()
        assert (
            json.loads((tmp_path / "spell-retention.json").read_text())["state"]
            == "cancelled"
        )

    asyncio.run(scenario())


def test_unknown_dispatch_failure_never_attempts_response_transfer(
    actors, tmp_path
):
    _, owned, _ = actors

    async def scenario():
        class FailedEnvironment(Environment):

            async def _dispatch_command(self, command, **kwargs):
                raise ConnectionError("dispatch outcome unknown")

        environment = FailedEnvironment()
        actor = owned(logs_dir=tmp_path, model_name="Qwen3.6-27B")
        with pytest.raises(ConnectionError, match="outcome unknown"):
            await actor.run("unchanged task", environment, SimpleNamespace())
        assert not environment.downloads

    asyncio.run(scenario())


def test_cancellation_during_transfer_never_publishes_partial_response(
    actors, tmp_path
):
    _, owned, _ = actors

    async def scenario():
        entered = asyncio.Event()

        class SlowDownload(Environment):

            async def download_file(self, source_path, target_path):
                assert self.finished
                self.downloads.append((source_path, Path(target_path)))
                Path(target_path).write_bytes(b'{"ok":')
                entered.set()
                await asyncio.Event().wait()

        environment = SlowDownload()
        actor = owned(logs_dir=tmp_path, model_name="Qwen3.6-27B")
        task = asyncio.create_task(
            actor.run("unchanged task", environment, SimpleNamespace())
        )
        await entered.wait()
        task.cancel("deadline-during-transfer")
        with pytest.raises(
            asyncio.CancelledError, match="deadline-during-transfer"
        ):
            await task
        assert len(environment.downloads) == 1
        assert not (tmp_path / "spell-response.json").exists()
        assert not list(tmp_path.glob(".spell-response-*.download"))
        assert (
            json.loads((tmp_path / "spell-retention.json").read_text())["state"]
            == "cancelled"
        )

    asyncio.run(scenario())


def test_response_bridge_is_in_release_asset_catalog():
    spec = importlib.util.spec_from_file_location(
        "_spell_sync_catalog", ROOT / "scripts/release_build.py"
    )
    catalog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(catalog)
    assert "benchmarks/harnesses/native/spell_response.py" in set(
        catalog.asset_files()
    )
