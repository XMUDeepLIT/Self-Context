"""Shared window counting and ACM installation behavior without model access."""

import asyncio
import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from baselines.spell.bcp.llmrouter import window
from self_context import window_count
from self_context.resources import resource_root

ROOT = resource_root()


def test_window_public_functions_are_shared():
    for name in window.__all__:
        assert getattr(window, name) is getattr(window_count, name)


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ('{"x":1}', {"x": 1}),
        ("", {}),
        ("[1,2]", {"value": [1, 2]}),
        ("null", {"value": None}),
        ("bad json", {"raw": "bad json"}),
        ({"x": 2}, {"x": 2}),
    ],
)
def test_shared_template_count_and_cache(monkeypatch, arguments, expected):
    calls = []

    class Tokenizer:

        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return {"input_ids": [1, 2, 3]}

    monkeypatch.setattr(window_count, "_TOKENIZERS", {"local": Tokenizer()})
    body = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"function": {"arguments": arguments}}],
            }
        ],
        "tools": [{"type": "function"}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    original = copy.deepcopy(body)
    assert window.count_tokens("local", body) == 3
    assert window.ready("local")
    messages, kwargs = calls[0]
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == expected
    assert kwargs == {
        "tools": body["tools"],
        "add_generation_prompt": True,
        "tokenize": True,
        "enable_thinking": False,
    }
    assert body == original


def test_tokenizer_load_is_cached_at_canonical_module(monkeypatch):
    loads = []
    tokenizer = object()

    def load(path):
        loads.append(path)
        return tokenizer

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load)),
    )
    monkeypatch.setattr(window_count, "_TOKENIZERS", {})
    assert window_count._tokenizer("local") is tokenizer
    assert window_count._tokenizer("local") is tokenizer
    assert window.ready("local")
    assert loads == ["local"]


def test_preload_uses_one_shared_cache(monkeypatch):
    jobs = []
    monkeypatch.setattr(window_count, "_TOKENIZERS", {})
    monkeypatch.setattr(window_count, "_LOADING", {})
    monkeypatch.setattr(
        window_count,
        "_POOL",
        SimpleNamespace(submit=lambda *args: jobs.append(args) or "job"),
    )
    window.preload("local")
    window_count.preload("local")
    assert jobs == [(window_count._tokenizer, "local")]
    assert window_count._LOADING == {"local": "job"}
    window_count._TOKENIZERS["local"] = object()
    window.preload("local")
    assert window.ready("local") and len(jobs) == 1


def test_check_default_patch_custom_counter_and_deferral(monkeypatch):
    async def exercise():
        loop = asyncio.get_running_loop()
        return await window.check(loop, "local", b"{}", {}, 10)

    monkeypatch.setattr(window_count, "_TOKENIZERS", {})
    loads = []
    monkeypatch.setattr(window_count, "preload", loads.append)
    assert asyncio.run(exercise()) is None
    assert loads == ["local"]
    monkeypatch.setattr(window_count, "count_tokens", lambda *_: 11)
    assert asyncio.run(exercise()) == window.error_body(11, 0, 10)

    async def custom(counter, size=10):
        return await window.check(
            asyncio.get_running_loop(),
            "local",
            b"{}",
            {"max_tokens": 2},
            size,
            counter=counter,
        )

    assert asyncio.run(custom(lambda *_: 9)) == window.error_body(9, 2, 10)
    assert asyncio.run(custom(lambda *_: 9, 0)) is None
    assert asyncio.run(custom(lambda *_: 9, 10000)) is None

    def fail(*_):
        raise ValueError("unsupported template")

    assert asyncio.run(custom(fail)) is None


def test_window_boundaries_and_error_text():
    assert (
        window.max_completion({"max_completion_tokens": 2, "max_tokens": 4})
        == 2
    )
    assert window.maybe_oversize(7, {"max_tokens": 3}, 2010)
    assert not window.maybe_oversize(6, {"max_tokens": 3}, 2010)
    assert window.error_body(10, 0, 10) is None
    assert window.error_body(11, 0, 10) == {
        "object": "error",
        "message": "The input (11 tokens) is longer than the model's context length (10 tokens).",
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    }
    assert window.error_body(8, 3, 10)["message"] == (
        "Requested token count exceeds the model's maximum context length of 10 "
        "tokens. You requested a total of 11 tokens: 8 tokens from the input "
        "messages and 3 tokens for the completion. Please reduce the number of "
        "tokens in the input messages or the completion to fit within the limit."
    )


@pytest.mark.parametrize(
    "module,cwd",
    [
        ("self_context.window_count", ROOT),
        ("llmrouter.window", ROOT / "benchmarks/baselines/spell/bcp"),
    ],
)
def test_cli_help_from_installed_package(module, cwd):
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", module, "--help"],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "tokenizer" in result.stdout and "body" in result.stdout
    imports = {
        line.rsplit("|", 1)[-1].strip().split(".", 1)[0]
        for line in result.stderr.splitlines()
    }
    assert not imports.intersection({"transformers", "torch", "numpy"})


@pytest.mark.parametrize("probe_code", [0, 1])
def test_acm_shared_class_real_install_with_fake_environment(
    monkeypatch, tmp_path, probe_code
):
    payload = tmp_path / "payload"
    payload.mkdir()
    for name in ("harbor_acm.py", "harbor_hooked_agent.py"):
        (payload / name).write_text("# controller\n", encoding="utf-8")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "install.sh").write_text(
        "# offline installer\n", encoding="utf-8"
    )
    monkeypatch.setenv("NATIVE_POLICY_PAYLOAD", str(payload))
    monkeypatch.setenv("HARBOR_AGENT_OFFLINE_BUNDLE", str(bundle))
    from baselines.acm.adapter import AcmSmokeAgent
    from harnesses.native import acm, mini_swe_agent, policy_agent

    actor_source = tmp_path / "mini-swe-agent"
    actor_source.mkdir()
    monkeypatch.setattr(
        mini_swe_agent, "LOCAL_MINI_SWE_AGENT_DIR", actor_source
    )
    assert AcmSmokeAgent is acm.AcmSmokeAgent
    assert AcmSmokeAgent.__bases__ == (policy_agent.MiniSweAgentOurs,)
    uploads = []
    commands = []

    class Environment:

        async def upload_dir(self, source, destination):
            assert Path(source).is_dir()
            uploads.append((Path(source), destination))

    async def execute(self, environment, *, command, timeout_sec):
        commands.append((command, timeout_sec))
        return SimpleNamespace(return_code=probe_code, stderr="probe failed")

    monkeypatch.setattr(AcmSmokeAgent, "exec_as_root", execute)
    actor = object.__new__(AcmSmokeAgent)
    if probe_code:
        with pytest.raises(RuntimeError, match="probe failed"):
            asyncio.run(actor.install(Environment()))
    else:
        asyncio.run(actor.install(Environment()))
    assert uploads == [
        (bundle, "/tmp/brx-agent-offline"),
        (
            mini_swe_agent.LOCAL_MINI_SWE_AGENT_DIR,
            mini_swe_agent.REMOTE_MINI_SWE_AGENT_DIR,
        ),
        (payload.resolve(), policy_agent.REMOTE_CONFIG_DIR),
        (payload.resolve(), "/opt/harbor-acm-payload"),
    ]
    assert commands[0][1] == 600
    assert commands[1] == (
        (
            '/opt/harbor-agent-local/bin/python -c "import site; from pathlib import Path; '
            "Path(site.getsitepackages()[0], 'harbor_acm_payload.pth').write_text('/opt/harbor-acm-payload\\n')\" && "
            "/opt/harbor-agent-local/bin/python -c 'import harbor_acm, harbor_hooked_agent; print(harbor_acm.__file__)'"
        ),
        60,
    )
    assert actor.get_version_command() == (
        "/opt/harbor-agent-local/bin/python -c 'import minisweagent; "
        'print("mini-swe-agent v" + minisweagent.__version__)\''
    )


def test_acm_validation_precedes_upload(monkeypatch, tmp_path):
    monkeypatch.setenv("NATIVE_POLICY_PAYLOAD", str(tmp_path))
    from harnesses.native.acm import AcmSmokeAgent

    actor = object.__new__(AcmSmokeAgent)
    with pytest.raises(FileNotFoundError, match="Missing ACM payload"):
        asyncio.run(actor.install(SimpleNamespace()))
