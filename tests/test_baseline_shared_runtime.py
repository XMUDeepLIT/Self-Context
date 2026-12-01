"""Behavior contracts for the shared native context-policy runtime."""

from __future__ import annotations

import asyncio
import copy
import gzip
import importlib
import importlib.util
import json
import runpy
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest

from baselines.context_policies import controllers, native_bridge
from baselines.context_policies import native_cli_evidence as evidence
from self_context.resources import resource_root

ROOT = resource_root()


class Tokenizer:
    """Offline tokenizer that records the actual counting boundary."""

    def __init__(self, length: int = 32) -> None:
        self.length = length
        self.deliveries: list[dict[str, Any]] = []

    def apply_chat_template(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> list[int]:
        self.deliveries.append(copy.deepcopy(dict(messages=messages, **kwargs)))
        return [0] * self.length


def completion(
    content: str = "answer", calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = copy.deepcopy(calls)
    return {
        "id": "native-response",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        },
    }


def tool_call(arguments: str = '{"path":"x"}') -> dict[str, Any]:
    return {
        "id": "call_one",
        "type": "function",
        "function": {"name": "read", "arguments": arguments},
    }


def read_events(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


@pytest.fixture
def actor_tokenizer(monkeypatch: pytest.MonkeyPatch) -> Tokenizer:
    tokenizer = Tokenizer()
    monkeypatch.setattr(controllers, "tokenizer", lambda model: tokenizer)
    monkeypatch.setenv(
        "SELF_CONTEXT_MODEL_URL", "https://model.test/v1/chat/completions"
    )
    return tokenizer


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
def test_memory_entrypoints_share_real_implementation(policy: str) -> None:
    old = importlib.import_module(f"baselines.{policy}.controllers")
    bridge = importlib.import_module(f"baselines.{policy}.native_bridge")
    capture = importlib.import_module(f"baselines.{policy}.native_cli_evidence")
    assert old.Context is controllers.Context
    assert old.OfficialPolicy is controllers.OfficialPolicy
    assert old.MethodBudget is controllers.MethodBudget
    assert old.TOKENIZERS is controllers.TOKENIZERS
    assert old.PROMPTS is controllers.PROMPTS
    assert bridge.NativeSession is native_bridge.NativeSession
    assert bridge.BridgeProtocol is controllers.ProtocolFailure
    assert bridge.InfrastructureFailure is controllers.InfrastructureFailure
    assert bridge.get_tokenizers is native_bridge.get_tokenizers
    assert capture.capture_once is evidence.capture_once
    # The actual gateway's file-loader path must see the same class too.
    path = ROOT / "benchmarks/baselines" / policy / "controllers.py"
    spec = importlib.util.spec_from_file_location("file_loaded_policy", path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    assert loaded.Context is controllers.Context
    assert runpy.run_path(str(path))["Context"] is controllers.Context


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
def test_bridge_does_not_import_ambient_controllers(
    policy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "controllers", ModuleType("unrelated"))
    namespace = runpy.run_path(
        str(ROOT / "benchmarks/baselines" / policy / "native_bridge.py")
    )
    assert namespace["NativeSession"] is native_bridge.NativeSession


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
def test_common_budget_window_usage_and_native_request(
    policy: str, actor_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    async def scenario() -> None:
        delivered: list[dict[str, Any]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            delivered.append(json.loads(request.content))
            assert request.headers["X-Session-ID"] == "task-session"
            return httpx.Response(200, json=completion())

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as client:
            template = {
                "temperature": 0.7,
                "tools": ["old"],
                "tool_choice": "required",
                "max_completion_tokens": 9,
                "stream_options": {"include_usage": True},
                "parallel_tool_calls": True,
            }
            original = copy.deepcopy(template)
            context = controllers.Context(
                policy,
                "model",
                [{"role": "user", "content": "task"}],
                [],
                tmp_path,
                "task-session",
                client=client,
                native_template=template,
            )
            assert context.selfcheck_min_tokens == 40000
            assert context.selfcheck_min_round == 3
            assert context.selfcheck_period == 2
            assert context.max_output == 32768
            context.calls = 99
            messages = [{"role": "assistant", "content": "x", "reasoning": "r"}]
            await context.call_server(messages, no_tool_calls=True)
            assert context.calls == 100
            assert (context.prompt_tokens, context.completion_tokens) == (11, 7)
            assert delivered[0]["max_tokens"] == 32768
            assert delivered[0]["temperature"] == 0.7
            assert delivered[0]["messages"][0]["reasoning_content"] == "r"
            assert "tool_choice" not in delivered[0]
            assert "stream_options" not in delivered[0]
            assert "tools" not in delivered[0]
            assert template == original
            assert "reasoning" in messages[0]
            with pytest.raises(
                controllers.MethodBudget, match="100 total model calls"
            ):
                await context.call_server(messages)
            context.calls = 0
            actor_tokenizer.length = 131057
            with pytest.raises(
                controllers.MethodBudget, match="context window"
            ):
                await context.call_server(messages)
            assert context.calls == 0
            await context.close()
            assert not client.is_closed
        assert len(delivered) == 1
        assert len(read_events(tmp_path / "requests.jsonl.gz")) == 1
        assert (
            read_events(tmp_path / "responses.jsonl.gz")[0]["response"][
                "usage"
            ]["total_tokens"]
            == 18
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
def test_transport_failure_is_charged_without_retry(
    policy: str, actor_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    del actor_tokenizer

    async def scenario() -> None:
        seen = []

        def respond(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(503, text="unavailable")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as client:
            context = controllers.Context(
                policy, "model", [], [], tmp_path, "s", client=client
            )
            with pytest.raises(controllers.InfrastructureFailure):
                await context.call_server([], max_tries=17)
            assert context.calls == 1
            assert len(seen) == 1
            assert (
                read_events(tmp_path / "responses.jsonl.gz")[0]["http_status"]
                == 503
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
def test_retention_policy_is_not_collapsed(
    policy: str,
    actor_tokenizer: Tokenizer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del actor_tokenizer

    async def scenario() -> None:
        async with httpx.AsyncClient() as client:
            context = controllers.Context(
                policy,
                "model",
                [{"role": "user", "content": "task"}],
                [],
                tmp_path,
                "s",
                client=client,
            )
            old = {"role": "user", "content": "older observation"}
            latest = {"role": "assistant", "content": "<IS>latest state</IS>"}
            observations = [
                {
                    "role": "tool",
                    "tool_call_id": "call_one",
                    "content": "real output",
                }
            ]
            context.last_assistant = copy.deepcopy(latest)
            context.history += [old, latest]
            checks: list[tuple[Any, ...]] = []

            async def decide(*args: Any) -> tuple[bool, str, None]:
                checks.append(args)
                return False, "threshold not reached", None

            monkeypatch.setattr(context, "_decide_compaction", decide)
            await context.observe(observations)
            assert context.history[-1] == observations[0]
            if policy == "mem1":
                assert old not in context.history
                assert (
                    context.history == context.prefix + [latest] + observations
                )
                assert context.debug["memory_events"][0][
                    "kept_latest_assistant_only"
                ]
                assert not checks
            else:
                assert old in context.history
                assert len(checks) == 1
                assert not context.debug["memory_events"]
            observations[0]["content"] = "mutated caller"
            assert context.history[-1]["content"] == "real output"

    asyncio.run(scenario())


def test_counting_copies_and_rejected_calls_keep_original_budget(
    actor_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    async def scenario() -> None:
        responses = iter(
            [completion(calls=[tool_call("[")]), completion("final")]
        )
        requests: list[dict[str, Any]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=next(responses))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as client:
            context = controllers.Context(
                "mem1", "model", [], [], tmp_path, "s", client=client
            )
            good = [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [tool_call()],
                }
            ]
            saved = copy.deepcopy(good)
            context.count_tokens(good)
            assert good == saved
            assert isinstance(
                actor_tokenizer.deliveries[-1]["messages"][0]["tool_calls"][0][
                    "function"
                ]["arguments"],
                dict,
            )
            reply = await context.sample()
            assert reply["choices"][0]["message"]["content"] == "final"
            assert context.calls == 2
            assert context.iteration == 1
            assert len(requests) == 2
            assert (
                "No native tool was executed"
                in requests[1]["messages"][-1]["content"]
            )
            assert read_events(tmp_path / "rejections.jsonl.gz")[0]["call"] == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
def test_session_entrypoint_compatibility_and_cached_failure(
    policy: str,
    actor_tokenizer: Tokenizer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del actor_tokenizer
    monkeypatch.setenv("NB_METHOD", policy)

    async def scenario() -> None:
        module = importlib.import_module(f"baselines.{policy}.native_bridge")
        session = module.NativeSession(
            "session",
            {"model": "model", "messages": [], "max_completion_tokens": 1024},
            "tb",
            tmp_path / "session",
            object(),
            object(),
            backend=None,
            max_calls=100,
        )
        assert session.ctx.max_output == 1024
        attempts = 0

        async def sample() -> dict[str, Any]:
            nonlocal attempts
            attempts += 1
            reply = completion()
            session.ctx.last_assistant = copy.deepcopy(
                reply["choices"][0]["message"]
            )
            return reply

        monkeypatch.setattr(session.ctx, "sample", sample)
        body = {"messages": []}
        first = await session.handle(body)
        assert await session.handle(body) is first
        assert attempts == 1
        failure = asyncio.CancelledError("caller stopped")

        async def fail() -> dict[str, Any]:
            raise failure

        monkeypatch.setattr(session.ctx, "sample", fail)
        continuation = {
            "messages": [
                first["choices"][0]["message"],
                {"role": "user", "content": "next"},
            ]
        }
        with pytest.raises(asyncio.CancelledError) as caught:
            await session.handle(continuation)
        assert caught.value is failure
        assert session.failure is failure
        with pytest.raises(asyncio.CancelledError) as repeated:
            await session.handle(continuation)
        assert repeated.value is failure
        assert await session.handle(body) is first
        await session.ctx.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("bad", ["missing", "duplicate", "changed"])
def test_shared_session_requires_exact_native_tool_observations(
    bad: str, tmp_path: Path
) -> None:
    session = native_bridge.NativeSession.__new__(native_bridge.NativeSession)
    session.bench = "qwenclaw"
    session.out = tmp_path
    call = tool_call()
    session.last = {"role": "assistant", "tool_calls": [call]}
    received = copy.deepcopy(call)
    received["id"] = "callone"
    assistant = {"role": "assistant", "tool_calls": [received]}
    observation = {
        "role": "tool",
        "tool_call_id": "callone",
        "content": "actual",
    }
    body = {"messages": [assistant, observation]}
    assert session.delta(body) == [dict(observation, tool_call_id="call_one")]
    assert body["messages"][1]["tool_call_id"] == "callone"
    if bad == "missing":
        body["messages"].pop()
    elif bad == "duplicate":
        body["messages"].append(observation)
    else:
        received["function"]["arguments"] = '{"path":"invented"}'
    with pytest.raises(controllers.ProtocolFailure):
        session.delta(body)


@pytest.mark.parametrize("outcome", ["return", "exception", "cancel"])
def test_cli_evidence_preserves_exact_delegate_outcome(
    outcome: str, tmp_path: Path
) -> None:
    result = SimpleNamespace(
        returncode=3, stdout="real stdout", stderr="real stderr"
    )
    error: BaseException = (
        asyncio.CancelledError("cancel")
        if outcome == "cancel"
        else RuntimeError("failure")
    )
    calls = 0

    def delegate() -> Any:
        nonlocal calls
        calls += 1
        if outcome != "return":
            raise error
        return result

    kwargs = {
        "directory": tmp_path / "private",
        "sandbox_id": "sandbox",
        "run_name": "run",
        "timeout": 123.5,
    }
    command = ["/app/openclaw", "agent", "--json"]
    if outcome == "return":
        assert evidence.capture_once(delegate, command, **kwargs) is result
    else:
        with pytest.raises(type(error)) as caught:
            evidence.capture_once(delegate, command, **kwargs)
        assert caught.value is error
    assert calls == 1
    files = list((tmp_path / "private").iterdir())
    assert len(files) == 1
    assert files[0].stat().st_mode & 0o777 == 0o600
    record = json.loads(files[0].read_text())
    assert record["requested_timeout_unchanged"] == 123.5
    assert record["sandbox_id"] == "sandbox"
    assert record["delegate_exception_type"] == (
        type(error).__name__ if outcome != "return" else None
    )


def test_cli_evidence_failure_never_changes_actor_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = object()

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("storage full")

    monkeypatch.setattr(evidence, "_persist", broken)
    assert (
        evidence.capture_once(
            lambda: result,
            ["openclaw", "agent"],
            directory=tmp_path,
            sandbox_id="s",
            run_name="r",
        )
        is result
    )
    assert (
        evidence.capture_once(
            lambda: result,
            ["other", "agent"],
            directory=tmp_path,
            sandbox_id="s",
            run_name="r",
        )
        is result
    )


@pytest.fixture
def folding_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[ModuleType]:
    """Stub only external FoldAgent interfaces, exercising real shared glue."""
    modules = (
        "baselines.context_policies.folding_bridge",
        "baselines.folding.native_bridge",
        "baselines.folding.native_bridge_tb",
        "baselines.folding.native_bridge_qc",
    )
    for name in modules:
        monkeypatch.delitem(sys.modules, name, raising=False)
    agents = ModuleType("agents")
    agents.__path__ = []
    fold_agent = ModuleType("agents.fold_agent")
    utils = ModuleType("agents.utils")

    class CallAPI:

        async def create_completion(self, input_ids: Any, **kwargs: Any) -> Any:
            return input_ids

    utils.CallAPI = CallAPI
    utils.TaskContext = SimpleNamespace
    agents.fold_agent = fold_agent
    verl = ModuleType("verl")
    verl.DataProto = SimpleNamespace
    omegaconf = ModuleType("omegaconf")
    omegaconf.OmegaConf = SimpleNamespace(
        create=lambda value: value, to_container=lambda value: value
    )
    for module in (agents, fold_agent, utils, verl, omegaconf):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv(
        "SELF_CONTEXT_FOLDAGENT_PATH", str(tmp_path / "FoldAgent")
    )
    # The existing upstream import path insertion is part of this adapter.
    monkeypatch.setattr(sys, "path", list(sys.path))
    core = importlib.import_module(modules[0])
    yield core
    for name in modules:
        sys.modules.pop(name, None)


def test_folding_variants_share_core_without_erasing_configuration(
    folding_runtime: ModuleType,
) -> None:
    core = folding_runtime
    base = importlib.import_module("baselines.folding.native_bridge")
    strict = importlib.import_module("baselines.folding.native_bridge_tb")
    qc = importlib.import_module("baselines.folding.native_bridge_qc")
    for name in (
        "Codec",
        "NativeAPI",
        "NativeEnvironment",
        "get_tokenizers",
        "MethodBudget",
        "BridgeProtocol",
        "SESSIONS",
        "TOKENIZERS",
    ):
        assert getattr(base, name) is getattr(core, name)
        assert getattr(strict, name) is getattr(core, name)
    assert base.NativeSession is core.NativeSession
    assert not base.NativeSession.strict_tool_binding
    assert strict.NativeSession.strict_tool_binding
    assert qc.BaseSession is core.NativeSession
    assert (
        qc.BaseSession.__init__.__globals__["get_tokenizers"]
        is core.get_tokenizers
    )
    assert qc.NativeSession.__mro__[1] is core.NativeSession
    assert not qc.NativeSession.strict_tool_binding


def test_folding_codec_restores_exact_native_payloads(
    folding_runtime: ModuleType,
) -> None:
    codec = folding_runtime.Codec()
    assistant = {
        "role": "assistant",
        "content": "reason",
        "tool_calls": [tool_call()],
    }
    encoded = codec.fixed_message(assistant, assistant=True)
    observation = [
        {
            "role": "tool",
            "tool_call_id": "call_one",
            "content": "original result",
        }
    ]
    marker = codec.observation(observation)
    restored = codec.decode([encoded, {"role": "user", "content": marker}])
    assert restored == [assistant, *observation]
    restored[0]["tool_calls"][0]["function"]["arguments"] = "changed"
    assert codec.decode([encoded])[0] == assistant


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("kind", ["malformed", "no_tool", "empty"])
def test_folding_binding_guard_is_variant_specific(
    folding_runtime: ModuleType, strict: bool, kind: str, tmp_path: Path
) -> None:
    core = folding_runtime

    async def scenario() -> None:
        message = completion(
            "answer" if kind != "empty" else "",
            [tool_call("[")] if kind == "malformed" else None,
        )
        variant = importlib.import_module(
            "baselines.folding.native_bridge_tb"
            if strict
            else "baselines.folding.native_bridge"
        )
        session = variant.NativeSession.__new__(variant.NativeSession)
        session.__dict__.update(
            last_raw=message,
            bench="tb",
            out=tmp_path,
            api=SimpleNamespace(last_uid="main", main_uid="main", calls=9),
            outgoing=asyncio.Queue(),
            incoming=asyncio.Queue(),
            codec=core.Codec(),
            terminal=False,
        )
        await session.incoming.put([{"role": "tool", "content": "real output"}])
        env = core.NativeEnvironment(None, None, None)
        env.session = session
        response = await env.run_action("upstream encoded action")
        if strict:
            assert "No native tool was executed" in response["observation"]
            assert session.outgoing.empty()
            assert env.stats["native_actions"] == 0
            assert session.api.calls == 9
            assert (
                len(
                    read_events(
                        tmp_path / "native_response_rejections.jsonl.gz"
                    )
                )
                == 1
            )
        else:
            assert await session.outgoing.get() == message
            assert "NATIVE_OBSERVATION" in response["observation"]
            assert env.stats["native_actions"] == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("strict", [False, True])
def test_folding_api_keeps_native_history_but_sanitizes_only_strict_actor_view(
    folding_runtime: ModuleType, strict: bool, tmp_path: Path
) -> None:
    core = folding_runtime

    async def scenario() -> None:
        requests: list[dict[str, Any]] = []
        raw = completion("bad request", [tool_call("[")])

        async def backend(body: dict[str, Any]) -> dict[str, Any]:
            requests.append(body)
            return raw

        tokenizer = Tokenizer(131052)
        session = SimpleNamespace(
            model="model",
            tokenizer=tokenizer,
            config={},
            native_tokenizer=tokenizer,
            template={
                "temperature": 0.2,
                "max_tokens": 300,
                "stream_options": {},
            },
            native_tools=[],
            codec=core.Codec(),
            backend=backend,
            out=tmp_path,
            sid="s",
            strict_tool_binding=strict,
            max_calls=100,
        )
        api = core.NativeAPI(session)
        try:
            result = await api.create_native(
                messages=[{"role": "user", "content": "task"}]
            )
            assert requests[0]["max_completion_tokens"] == 20
            assert requests[0]["tools"] == core.VIRTUAL_TOOLS
            assert session.last_raw == raw
            assert session.last_raw is not raw
            encoded = result.choices[0].message.content
            recovered = session.codec.decode(
                [{"role": "assistant", "content": encoded}]
            )[0]
            if strict:
                assert "tool_calls" not in recovered
                assert "original data follows" in recovered["content"]
            else:
                assert (
                    recovered["tool_calls"]
                    == raw["choices"][0]["message"]["tool_calls"]
                )
            api.calls = 100
            with pytest.raises(core.MethodBudget):
                await api.create_completion("encoded prompt")
            assert api.calls == 100
            assert len(requests) == 1
            api.calls = 0
            tokenizer.length = 131057
            with pytest.raises(core.MethodBudget, match="128K"):
                await api.create_native(messages=[])
            assert len(requests) == 1
        finally:
            await api.http.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("late_deadline", [False, True])
def test_folding_wait_preserves_native_deadline_cancellation_boundary(
    folding_runtime: ModuleType,
    late_deadline: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    core = folding_runtime

    async def scenario() -> None:
        now = [0.0]
        monkeypatch.setattr(core, "time", SimpleNamespace(time=lambda: now[0]))
        session = SimpleNamespace(
            last_raw=completion(calls=[tool_call()]),
            strict_tool_binding=False,
            bench="tb",
            out=tmp_path,
            api=SimpleNamespace(last_uid="main", main_uid="main"),
            outgoing=asyncio.Queue(),
            incoming=asyncio.Queue(),
            codec=core.Codec(),
        )
        env = core.NativeEnvironment(None, None, None)
        env.session = session
        task = asyncio.create_task(env.run_action("encoded"))
        await session.outgoing.get()
        now[0] = 120.0 if late_deadline else 1.0
        task.cancel()
        await asyncio.sleep(0)
        if late_deadline:
            assert not task.done()
            await session.incoming.put(
                [{"role": "tool", "content": "real late result"}]
            )
            result = await task
            assert "real late result" in result["observation"]
        else:
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_qc_auxiliary_counts_once_without_mutating_actor(
    folding_runtime: ModuleType, tmp_path: Path
) -> None:
    core = folding_runtime
    module = importlib.import_module("baselines.folding.native_bridge_qc")

    async def scenario() -> None:
        requests: list[dict[str, Any]] = []

        async def backend(body: dict[str, Any]) -> dict[str, Any]:
            requests.append(body)
            await asyncio.sleep(
                0
            )  # Concurrent duplicate must wait for the lock.
            return completion("summary")

        session = module.NativeSession.__new__(module.NativeSession)
        session.bench = "qwenclaw"
        session.model = "model"
        session.sid = "s"
        session.out = tmp_path
        session.cache = {}
        session.failure = None
        session.lock = asyncio.Lock()
        session.max_calls = 100
        session.api = SimpleNamespace(calls=99)
        session.backend = backend
        session.native_tokenizer = Tokenizer()
        session.last_outer_message = {
            "role": "assistant",
            "content": "actual actor",
        }
        session.last_raw = completion("actual actor")
        session.initial_chat = [{"role": "user", "content": "private MAIN"}]
        before = copy.deepcopy(
            (session.last_raw, session.last_outer_message, session.initial_chat)
        )
        body = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a context summarization assistant.",
                },
                {
                    "role": "user",
                    "content": "<conversation>real history</conversation>",
                },
            ],
            "max_tokens": 100,
        }
        assert module.is_auxiliary(body)
        reply, concurrent = await asyncio.gather(
            session.handle(body), session.handle(body)
        )
        assert concurrent is reply
        assert await session.handle(body) is reply
        assert session.api.calls == 100
        assert len(requests) == 1
        assert (
            session.last_raw,
            session.last_outer_message,
            session.initial_chat,
        ) == before
        changed = copy.deepcopy(body)
        changed["messages"][1]["content"] += " next"
        with pytest.raises(core.MethodBudget, match="including auxiliary"):
            await session.handle(changed)
        assert len(requests) == 1

    asyncio.run(scenario())


def test_qc_finished_main_checkpoint_is_saved_from_official_output(
    folding_runtime: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    core = folding_runtime
    module = importlib.import_module("baselines.folding.native_bridge_qc")
    checkpoint = [{"role": "user", "content": "genuine folded MAIN"}]

    async def original_run(actor: Any) -> None:
        core.log(
            actor.out / "official.jsonl.gz",
            {
                "outputs": [
                    {
                        "agent_name": "branch",
                        "messages": [{"content": "not MAIN"}],
                    },
                    {"agent_name": "main", "messages": checkpoint},
                ]
            },
        )

    monkeypatch.setattr(core.NativeSession, "run", original_run)
    session = module.NativeSession.__new__(module.NativeSession)
    session.bench = "qwenclaw"
    session.out = tmp_path
    session.terminal = True
    session.failure = None
    session.api = SimpleNamespace(calls=43)
    asyncio.run(session.run())
    assert session.finished_main_chat == checkpoint
    assert session.api.calls == 43
    checkpoint[0]["content"] = "caller changed"
    assert session.finished_main_chat[0]["content"] == "genuine folded MAIN"


def test_qc_continuation_uses_finished_main_without_resetting_calls(
    folding_runtime: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    core = folding_runtime
    module = importlib.import_module("baselines.folding.native_bridge_qc")

    async def scenario() -> None:
        session = module.NativeSession.__new__(module.NativeSession)
        session.bench = "qwenclaw"
        session.out = tmp_path
        session.lock = asyncio.Lock()
        session.cache = {}
        session.failure = None
        session.terminal = True
        session.last_outer_message = {
            "role": "assistant",
            "content": "previous final",
        }
        session.api = SimpleNamespace(
            calls=43,
            main_uid="old-main",
            last_uid="old-branch",
            last_native_error=None,
        )
        session.max_calls = 100
        session.native_user_turn = 1
        session.codec = core.Codec()
        session.finished_main_chat = [
            {"role": "user", "content": "folded MAIN checkpoint"}
        ]
        session.outgoing = asyncio.Queue()
        session.task = asyncio.create_task(asyncio.sleep(0))
        await session.task
        response = completion("next final")

        async def run(actor: Any) -> None:
            await actor.outgoing.put(response)

        monkeypatch.setattr(core.NativeSession, "run", run)
        body = {
            "messages": [
                session.last_outer_message,
                {"role": "user", "content": "next genuine request"},
            ]
        }
        assert await session.handle(body) is response
        await session.task
        assert session.api.calls == 43
        assert session.native_user_turn == 2
        assert session.initial_chat[0]["content"] == "folded MAIN checkpoint"
        assert (
            session.codec.decode(session.initial_chat)[1]["content"]
            == "next genuine request"
        )
        assert session.api.main_uid is None
        assert session.api.last_uid is None
        assert (
            read_events(tmp_path / "native_turn_continuation.jsonl.gz")[0][
                "remaining_model_calls"
            ]
            == 57
        )
        await session.api.http.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
def test_bcp_entrypoints_share_episode_and_cli(policy: str) -> None:
    from baselines.context_policies import run_bcp

    entry = importlib.import_module(f"baselines.{policy}.run_bcp")
    assert entry.episode is run_bcp.episode
    assert entry.main is run_bcp.main
    assert entry.cli is run_bcp.cli
    assert run_bcp.Context is controllers.Context
    assert "search" == run_bcp.TOOLS[0]["function"]["name"]
    assert "get_document" == run_bcp.TOOLS[1]["function"]["name"]


@pytest.mark.parametrize("policy", ["mem1", "selfcompact"])
@pytest.mark.parametrize("model", ["q36", "q38"])
def test_native_patch_entrypoints_use_shared_code_and_exact_model_gate(
    policy: str, model: str
) -> None:
    from baselines.context_policies import openclaw

    helper = importlib.import_module(
        f"baselines.{policy}.adapters.apply_cli_patch"
    )
    preflight = importlib.import_module(
        f"baselines.{policy}.adapters.openclaw_preflight"
    )
    patch = importlib.import_module(
        f"baselines.{policy}.adapters.openclaw_compaction_{model}"
    )
    assert helper.patch_text is openclaw.patch_text
    assert preflight.PATCH_OLD is openclaw.PREFLIGHT_OLD
    assert preflight.PATCH_NEW is openclaw.PREFLIGHT_NEW
    assert patch.NEW == openclaw.compaction_patch(
        "qwen3.6-27b" if model == "q36" else "qwen3.8-27b"
    )
    assert patch.NEW.startswith(patch.OLD)
    assert patch.PINNED == "/app/dist/cli-compaction-DNsNw_k8.js"
    assert 'NB_EXTERNAL_POLICY_OWNS_RAW_CONTEXT === "131072"' in patch.NEW
    assert 'NB_EXACT_CONTEXT_ADMISSION_BRIDGE === "131072"' in patch.NEW
    assert (
        '["selfcompact", "mem1"].includes(process.env.NB_EXTERNAL_POLICY_METHOD)'
        in patch.NEW
    )
    assert (
        helper.patch_text("prefix " + patch.OLD, patch.OLD, patch.NEW)
        == "prefix " + patch.NEW
    )
    with pytest.raises(ValueError, match="exactly once"):
        helper.patch_text(patch.OLD + patch.OLD, patch.OLD, patch.NEW)


@pytest.mark.parametrize("variant", ["native_bridge", "native_bridge_tb"])
def test_folding_constructor_preserves_session_and_budget_configuration(
    folding_runtime: ModuleType,
    variant: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = folding_runtime
    module = importlib.import_module(f"baselines.folding.{variant}")

    async def scenario() -> None:
        async def idle(actor: Any) -> None:
            await asyncio.sleep(0)

        monkeypatch.setattr(core.NativeSession, "run", idle)
        tokenizer = Tokenizer(50)
        original = {
            "model": "model",
            "messages": [{"role": "user", "content": "real task"}],
            "tools": [],
        }
        before = copy.deepcopy(original)
        session = module.NativeSession(
            "sid",
            original,
            "tb",
            tmp_path / "session",
            tokenizer,
            tokenizer,
            max_calls=73,
        )
        await session.task
        assert core.SESSIONS["sid"] is session
        assert session.max_calls == 73
        assert session.api.calls == 0
        assert session.config["prompt_length"] == 66
        assert session.config["response_length"] == 131072 - 66
        assert session.config["plugin"]["max_turn"] == 73
        assert session.config["plugin"]["val_max_turn"] == 73
        assert session.strict_tool_binding == (variant == "native_bridge_tb")
        assert original == before
        decoded = session.codec.decode(session.initial_chat)
        assert decoded[0]["content"] == core.INSTRUCTIONS
        assert decoded[1] == original["messages"][0]
        manifest = json.loads((session.out / "manifest.json").read_text())
        assert manifest["max_model_calls"] == 73
        assert manifest["native_window"] == 131072
        await session.api.http.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("strict", [False, True])
def test_folding_original_submission_is_the_terminal_boundary(
    folding_runtime: ModuleType, strict: bool, tmp_path: Path
) -> None:
    core = folding_runtime

    async def scenario() -> None:
        submit = tool_call(
            '{"command":"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}'
        )
        submit["function"]["name"] = "bash"
        raw = completion("", [submit])
        session = SimpleNamespace(
            last_raw=raw,
            strict_tool_binding=strict,
            bench="tb",
            out=tmp_path,
            api=SimpleNamespace(last_uid="main", main_uid="main", calls=1),
            outgoing=asyncio.Queue(),
            incoming=asyncio.Queue(),
            terminal=False,
        )
        env = core.NativeEnvironment(None, None, None)
        env.session = session
        assert await env.run_action("original action") == {"action": "finish"}
        assert session.terminal
        assert await session.outgoing.get() == raw
        assert session.incoming.empty()
        session.api.last_uid = "branch"
        session.terminal = False
        rejection = await env.run_action("original action")
        assert "You are in BRANCH" in rejection["observation"]
        assert session.outgoing.empty()
        assert not session.terminal

    asyncio.run(scenario())
