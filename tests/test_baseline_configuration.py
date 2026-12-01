"""CPU-only tests for baseline deployment configuration and tool admission."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path, monkeypatch):
    """Load a pure support module under an isolated test name."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def folding_driver_definitions(monkeypatch):
    """Execute real driver definitions without importing the GPU-only runtime."""
    import ast
    from collections.abc import Mapping
    from dataclasses import dataclass

    path = ROOT / "benchmarks/baselines/folding/run_bcp.py"
    tree = ast.parse(path.read_text())
    names = {
        "PodSettings",
        "BudgetExhausted",
        "admitted_run_action",
        "main_async",
        "main",
    }
    tree.body = [
        node for node in tree.body if getattr(node, "name", None) in names
    ]
    module = types.ModuleType("folding_driver_definitions")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.__dict__.update(
        Mapping=Mapping,
        dataclass=dataclass,
        asyncio=asyncio,
        argparse=types.SimpleNamespace(Namespace=object),
        __file__=str(path),
    )
    # Execute only the repository-owned AST after its heavy imports are replaced.
    exec(compile(tree, str(path), "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.fixture
def pod_settings(monkeypatch):
    """Import deployment settings without loading the FoldAgent runtime."""
    return folding_driver_definitions(monkeypatch).PodSettings


def test_pod_settings_use_supplied_environment_without_mutation(pod_settings):
    """Deployment parsing reads only the supplied environment mapping."""
    environment = {
        "FOLD_ENDPOINT": "https://model.example/v1",
        "FOLD_CPU_REQUEST": "96",
        "FOLD_TOOL_WORKERS": "48",
    }
    original = dict(environment)
    settings = pod_settings.from_environment(environment)
    assert settings.endpoint == "https://model.example/v1"
    assert settings.capacity == 48
    assert settings.cpu_request == 96
    assert environment == original


def test_pod_settings_keep_native_worker_default(pod_settings):
    """Default physical capacity remains 64 workers."""
    settings = pod_settings.from_environment(
        {"FOLD_ENDPOINT": "http://model.example/v1", "FOLD_CPU_REQUEST": "64"}
    )
    assert settings.capacity == 64


@pytest.mark.parametrize("workers", ["0", "-1", "65", "invalid"])
def test_pod_settings_reject_invalid_worker_capacity(pod_settings, workers):
    """Worker capacity must be positive and fit the requested CPUs."""
    with pytest.raises(ValueError):
        pod_settings.from_environment(
            {
                "FOLD_ENDPOINT": "http://model.example/v1",
                "FOLD_CPU_REQUEST": "64",
                "FOLD_TOOL_WORKERS": workers,
            }
        )


def test_pod_settings_require_http_endpoint(pod_settings):
    """Deployment endpoints must use the supported HTTP transports."""
    with pytest.raises(ValueError, match="HTTP"):
        pod_settings.from_environment(
            {"FOLD_ENDPOINT": "file:///model", "FOLD_CPU_REQUEST": "64"}
        )


def test_physical_tool_permit_survives_waiter_cancellation(monkeypatch):
    """Cancellation cannot release a permit while its worker is running."""
    module = load_module(
        "folding_physical_pool_test",
        ROOT / "benchmarks/baselines/folding/physical_tool_lease.py",
        monkeypatch,
    )
    started = threading.Event()
    finish = threading.Event()

    def blocking_tool():
        started.set()
        if not finish.wait(timeout=5):
            raise TimeoutError("Test worker was not released")
        return "complete"

    async def exercise():
        events = []
        pool = module.PhysicalToolPool(capacity=1, observer=events.append)
        admitted = asyncio.Event()

        async def first_action():
            async with pool.action():
                await pool.run(blocking_tool)

        async def second_action():
            async with pool.action():
                admitted.set()
                assert await pool.run(lambda: "next") == "next"

        first = asyncio.create_task(first_action())
        second = None
        try:
            assert await asyncio.to_thread(started.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(second_action())
            await asyncio.sleep(0)
            assert not admitted.is_set()
            finish.set()
            await asyncio.wait_for(second, timeout=5)
            assert admitted.is_set()
        finally:
            finish.set()
            if not first.done():
                first.cancel()
            if second is not None and not second.done():
                second.cancel()
            await pool.aclose()
        kinds = [event["event"] for event in events]
        assert kinds.index("actual_finished") < kinds.index("released")

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "external,over_budget", [(True, False), (False, False), (True, True)]
)
def test_folding_admits_before_native_action_timer(
    monkeypatch, external, over_budget
):
    """Only executable corpus calls acquire a lease, before native timing starts."""
    import time
    from contextlib import asynccontextmanager

    module = folding_driver_definitions(monkeypatch)
    events = []

    @asynccontextmanager
    async def action(**kwargs):
        events.append("admit")
        assert kwargs["metadata"]["task_id"] == "task"
        yield
        events.append("release")

    async def native(env, response):
        events.append("native_timer")
        return {"observation": "unchanged"}

    module._POOL = types.SimpleNamespace(action=action)
    module._NATIVE_ACTION = native
    module.time = time
    module.env_bcp = types.SimpleNamespace(MAX_TOOL_CALLS=30)
    module.extract_fn_call = lambda response: [
        {"function": "search" if external else "finish"}
    ]
    env = types.SimpleNamespace(
        external_calls=30 if over_budget else 0,
        physical_deadline=time.monotonic() + 5400,
        instance_info={"instance_id": "task"},
    )
    assert asyncio.run(module.admitted_run_action(env, "response")) == {
        "observation": "unchanged"
    }
    assert events == (
        ["admit", "native_timer", "release"]
        if external and not over_budget
        else ["native_timer"]
    )


def test_folding_session_deadline_includes_admission(monkeypatch):
    """An expired session never reaches native action execution."""
    module = folding_driver_definitions(monkeypatch)
    module.extract_fn_call = lambda response: [{"function": "open_page"}]
    module.env_bcp = types.SimpleNamespace(MAX_TOOL_CALLS=30)
    module.time = types.SimpleNamespace(monotonic=lambda: 5401)
    env = types.SimpleNamespace(external_calls=0, physical_deadline=5400)
    with pytest.raises(module.BudgetExhausted, match="before tool admission"):
        asyncio.run(module.admitted_run_action(env, "response"))


def test_folding_thread_entrypoint_binds_and_records_sources(
    monkeypatch, tmp_path
):
    """The public entrypoint binds tokenizers before starting the Pod driver."""
    import hashlib
    import json

    module = folding_driver_definitions(monkeypatch)
    events = []
    output = tmp_path / "actor"
    module.Path = Path
    module.hashlib = hashlib
    module.json = json
    module.env_bcp = object()
    module.parse_args = lambda: types.SimpleNamespace(out=output)
    module.install = lambda env: events.append(("install", env))

    async def driver(args):
        events.append(("driver", args.out))
        receipt = json.loads(
            output.with_name("actor.thread_transport.json").read_text()
        )
        assert receipt["source_hashes"] == {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(module.__file__),
                Path(module.__file__).with_name("canonical_thread_tools.py"),
            )
        }

    module.main_async = driver
    asyncio.run(module.main())
    assert events == [("install", module.env_bcp), ("driver", output)]
    with pytest.raises(FileExistsError):
        asyncio.run(module.main())


@pytest.mark.parametrize("observer_error", [False, True])
def test_folding_driver_uses_validated_capacity_and_receipts(
    monkeypatch, tmp_path, observer_error
):
    """Configured physical capacity reaches the pool without changing budgets."""
    import hashlib
    import json
    import time

    module = folding_driver_definitions(monkeypatch)
    for relative in (
        "upstream/agents/fold_agent.py",
        "upstream/agents/utils.py",
        "upstream/envs/local_search.py",
        "src/self_context/engine/env_bcp.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source")
    module.__dict__.update(
        Path=Path,
        hashlib=hashlib,
        json=json,
        time=time,
        ROOT=tmp_path,
        UPSTREAM=tmp_path / "upstream",
        os=types.SimpleNamespace(
            environ={
                "FOLD_ENDPOINT": "https://pod.test/v1",
                "FOLD_CPU_REQUEST": "8",
                "FOLD_TOOL_WORKERS": "3",
                "HOSTNAME": "cpu-pod",
            }
        ),
        PodAPI=types.SimpleNamespace(),
        fold_agent=types.SimpleNamespace(),
    )
    args = types.SimpleNamespace(
        out=tmp_path / "actor",
        resume_root=None,
        replay_only=False,
        workers=7,
        ids="",
        limit=7,
    )
    lifecycle = []

    class Pool:

        def __init__(self, capacity, observer):
            assert capacity == 3
            self.capacity = capacity
            self.observer_errors = ["failed audit"] if observer_error else []
            self.observer = observer

        async def __aenter__(self):
            lifecycle.append("enter")
            return self

        async def __aexit__(self, *exc):
            lifecycle.append("drain")

    async def tasks(received):
        assert received is args
        assert module._POOL.capacity == 3
        assert module.fold_agent.run_action is module.admitted_run_action
        assert module.PodAPI.endpoint == "https://pod.test/v1"
        lifecycle.append("tasks")

    module.PhysicalToolPool = Pool
    module.run_tasks = tasks
    module.append_json = lambda *args: None
    if observer_error:
        with pytest.raises(RuntimeError, match="audit observer failed"):
            asyncio.run(module.main_async(args))
    else:
        asyncio.run(module.main_async(args))
        assert module._POOL is None
    assert lifecycle == ["enter", "tasks", "drain"]
    pod = json.loads((tmp_path / "actor.pod_transport.json").read_text())
    transport = json.loads((tmp_path / "actor.transport.json").read_text())
    assert (
        pod["physical_workers"],
        pod["cpu_request"],
        pod["agent_producers"],
    ) == (3, "8", 7)
    assert (
        pod["model_call_limit"],
        pod["tool_call_limit"],
        pod["session_timeout"],
        pod["action_timeout"],
    ) == (36, 30, 5400, 120)
    assert transport["physical_workers"] == 3
    assert transport["admission_inside_session_horizon"]
    assert transport["timed_out_thread_permit_held_until_real_completion"]
    assert str(Path(module.__file__).resolve()) in transport["source_hashes"]


def test_folding_tokenizers_are_thread_local_exact_clones(monkeypatch):
    """Each worker owns a clone while encode/decode retain exact options."""
    module = load_module(
        "folding_thread_tools_test",
        ROOT / "benchmarks/baselines/folding/canonical_thread_tools.py",
        monkeypatch,
    )

    class Tokenizer:

        def __init__(self):
            self.threads = set()

        def encode(self, text, **kwargs):
            assert kwargs == {"add_special_tokens": False}
            self.threads.add(threading.get_ident())
            assert len(self.threads) == 1
            return [ord(c) for c in text]

        def decode(self, ids):
            self.threads.add(threading.get_ident())
            assert len(self.threads) == 1
            return "".join(chr(i) for i in ids)

    template = Tokenizer()
    common = types.ModuleType("common")
    common.tokenizer = lambda: template
    monkeypatch.setitem(sys.modules, "common", common)
    warmed = []
    env = types.SimpleNamespace(prewarm=lambda: warmed.append(True))
    module.install(env)
    from concurrent.futures import ThreadPoolExecutor

    barrier = threading.Barrier(2)

    def work():
        barrier.wait(timeout=5)
        ids = env._encode(template, "exact text")
        return env._decode(template, ids), module._local.tokenizer

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(work) for _ in range(2)]
        results = [future.result(timeout=5) for future in futures]
    assert warmed == [True]
    assert [text for text, _ in results] == ["exact text", "exact text"]
    assert results[0][1] is not results[1][1]
    assert not template.threads


@pytest.fixture
def payload_modules(monkeypatch):
    """Load ACM integration code with an inert native actor dependency surface."""
    from pydantic import BaseModel

    for name in (
        "minisweagent",
        "minisweagent.agents",
        "minisweagent.models",
        "minisweagent.models.utils",
    ):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    class ActorConfig(BaseModel):
        pass

    class Actor:
        pass

    class FormatError(Exception):
        pass

    def install_module(name, **exports):
        module = types.ModuleType(name)
        module.__dict__.update(exports)
        monkeypatch.setitem(sys.modules, name, module)

    install_module(
        "minisweagent.agents.interactive",
        InteractiveAgent=Actor,
        InteractiveAgentConfig=ActorConfig,
    )
    install_module(
        "minisweagent.models.utils.content_string",
        get_content_string=lambda message: message.get("content", ""),
    )
    install_module("minisweagent.exceptions", FormatError=FormatError)
    install_module("minisweagent.models.litellm_model", LitellmModel=Actor)
    install_module("minisweagent.models.utils.actions_toolcall", BASH_TOOL={})
    install_module("litellm")
    directory = ROOT / "benchmarks/baselines/acm/payload"
    hooked = load_module(
        "harbor_hooked_agent", directory / "harbor_hooked_agent.py", monkeypatch
    )
    acm = load_module("harbor_acm", directory / "harbor_acm.py", monkeypatch)
    return types.SimpleNamespace(
        hooked=hooked, acm=acm, FormatError=FormatError
    )


def native_tool_response(name, arguments, call_id="call_1"):
    """Create a native response object without invoking any SDK transport."""
    return types.SimpleNamespace(
        choices=[
            types.SimpleNamespace(
                message=types.SimpleNamespace(
                    tool_calls=[
                        types.SimpleNamespace(
                            id=call_id,
                            function=types.SimpleNamespace(
                                name=name, arguments=arguments
                            ),
                        )
                    ]
                )
            )
        ]
    )


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        (
            "bash",
            '{"command":"printf hello"}',
            {"command": "printf hello", "tool_call_id": "call_1"},
        ),
        (
            "manage_context",
            "{}",
            {
                "command": "manage_context()",
                "tool": "manage_context",
                "args": {},
                "tool_call_id": "call_1",
            },
        ),
        (
            "query_memory",
            '{"summary_id":2,"query":"evidence"}',
            {
                "command": "query_memory(2)",
                "tool": "query_memory",
                "args": {"summary_id": 2, "query": "evidence"},
                "tool_call_id": "call_1",
            },
        ),
    ],
)
def test_acm_parser_preserves_native_action_shapes(
    payload_modules, name, arguments, expected
):
    """Memory routing retains the native shell and tool-call action fields."""
    actions = payload_modules.acm.parse_acm_actions(
        native_tool_response(name, arguments),
        format_error_template="{{ error }}",
        template_kwargs={},
    )
    assert actions == [expected]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("bash", "{}"), ("query_memory", "{}"), ("manage_context", "[]")],
)
def test_acm_parser_rejects_missing_or_nonobject_arguments(
    payload_modules, name, arguments
):
    """Malformed native tool calls remain format errors, not shell actions."""
    with pytest.raises(payload_modules.FormatError):
        payload_modules.acm.parse_acm_actions(
            native_tool_response(name, arguments),
            format_error_template="{{ error }}",
            template_kwargs={},
        )


def test_acm_manage_context_archives_before_removing_history(
    payload_modules, tmp_path
):
    """A clean range is archived before its messages leave working history."""
    import json

    module = payload_modules.acm
    agent = object.__new__(module.AcmAgent)
    agent.config = types.SimpleNamespace(
        acm=module.AcmConfig(summary_dir=str(tmp_path))
    )
    agent._setup_compressor()
    agent.extra_template_vars = {"task": "Find the evidence"}
    agent.messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "Search",
            "tool_calls": [{"id": "search_1"}],
        },
        {"role": "tool", "tool_call_id": "search_1", "content": "evidence"},
        {"role": "assistant", "content": "manage_context"},
    ]
    archived = agent.messages[2:4]
    summary = "Evidence retained for future reasoning. " * 3
    prompts = []

    def summarize(prompt):
        prompts.append(prompt)
        return f"<memory>{summary}</memory>"

    agent._llm = summarize
    result = agent._handle_manage_context({})
    assert json.loads((tmp_path / "summary_1.json").read_text()) == archived
    assert [message["content"] for message in agent.messages] == [
        "system",
        "task",
        "manage_context",
    ]
    assert result == {
        "output": "[summary_id: 1] " + summary.strip(),
        "returncode": 0,
        "exception_info": "",
    }
    assert agent._boundary == 4
    assert agent._acm_stats["messages_archived"] == 2
    assert "[tool] evidence" in prompts[0]


def test_acm_manage_context_keeps_unpaired_history(payload_modules, tmp_path):
    """An unanswered native tool call prevents archive removal."""
    module = payload_modules.acm
    agent = object.__new__(module.AcmAgent)
    agent.config = types.SimpleNamespace(
        acm=module.AcmConfig(summary_dir=str(tmp_path))
    )
    agent._setup_compressor()
    agent.messages = [
        {"role": "system"},
        {"role": "user"},
        {"role": "assistant", "tool_calls": [{"id": "pending"}]},
        {"role": "assistant", "content": "manage_context"},
    ]
    original = list(agent.messages)
    result = agent._handle_manage_context({})
    assert agent.messages == original
    assert result["output"].startswith("Error:")
    assert not list(tmp_path.iterdir())


def test_observation_compressor_cache_preserves_usage(
    payload_modules, tmp_path
):
    """Repeated observations reuse the stored summary and its original token usage."""
    module = payload_modules.hooked
    compressor = module.ObsCompressor(
        module.ObsCompressConfig(
            enabled=True, min_tokens=1, cache_dir=str(tmp_path)
        ),
        default_model="provider/native-model",
    )
    calls = []

    def complete(**request):
        calls.append(request)
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content="summary")
                )
            ],
            usage=types.SimpleNamespace(
                prompt_tokens=20,
                completion_tokens=3,
                completion_tokens_details={"reasoning_tokens": 0},
            ),
        )

    compressor._complete = complete
    arguments = ("bash", {"command": "cat file"}, "task", "long output " * 10)
    assert compressor.compress(*arguments) == "summary"
    assert compressor.compress(*arguments) == "summary"
    assert len(calls) == 1
    assert calls[0]["temperature"] == 0.0
    assert calls[0]["seed"] == 0
    assert calls[0]["max_tokens"] == 512
    assert calls[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert compressor.stats["sum_in"] == 40
    assert compressor.stats["sum_out"] == 6


def test_payload_credential_scrubbing_is_recursive(payload_modules):
    """Nested serialized configuration never retains API-key fields."""
    config = {
        "api_key": "outer",
        "nested": [{"api_key": "inner", "value": 3}],
        "model": "native-model",
    }
    payload_modules.hooked._scrub_api_keys(config)
    assert config == {"nested": [{"value": 3}], "model": "native-model"}


def test_compressor_failover_reuses_transport_configuration(
    payload_modules, monkeypatch
):
    """Endpoint failover changes only the base URL, not native request settings."""
    module = payload_modules.hooked
    transports = []
    requests = []

    class ConnectionFailure(Exception):
        pass

    class RequestTimeout(Exception):
        pass

    class ServerFailure(Exception):
        pass

    def make_client(**configuration):
        transports.append(configuration)

        def complete(**request):
            requests.append(request)
            if configuration["base_url"] == "https://first.example/v1":
                raise ConnectionFailure("offline test transport")
            return "complete"

        return types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=complete)
            )
        )

    sdk = types.ModuleType("openai")
    sdk.OpenAI = make_client
    sdk.APIConnectionError = ConnectionFailure
    sdk.APITimeoutError = RequestTimeout
    sdk.InternalServerError = ServerFailure
    monkeypatch.setitem(sys.modules, "openai", sdk)
    compressor = module.ObsCompressor(
        module.ObsCompressConfig(
            api_base="https://first.example/v1,https://second.example/v1",
            api_key="test-key",
            timeout=77,
            connect_timeout=9,
        )
    )
    compressor.client()
    assert (
        compressor._complete(model="native-model", max_tokens=12) == "complete"
    )
    assert len(transports) == 2
    assert [item["base_url"] for item in transports] == [
        "https://first.example/v1",
        "https://second.example/v1",
    ]
    for transport in transports:
        assert transport["api_key"] == "test-key"
        assert transport["max_retries"] == 3
        assert transport["timeout"].read == 77
        assert transport["timeout"].connect == 9
    assert requests == [
        {"model": "native-model", "max_tokens": 12},
        {"model": "native-model", "max_tokens": 12},
    ]


@pytest.mark.parametrize("operation", ["search", "get_document", "finish"])
def test_clm_executable_routes_to_shared_http_bridge(monkeypatch, operation):
    """Each executable delegates its original operation to the shared caller."""
    import runpy

    operations = []
    caller = types.ModuleType("_bcp_call")
    caller.call = operations.append
    monkeypatch.setitem(sys.modules, "_bcp_call", caller)
    monkeypatch.setattr(sys, "path", list(sys.path))
    runpy.run_path(str(ROOT / "benchmarks/baselines/clm/bcp_skill" / operation))
    assert operations == [operation]
