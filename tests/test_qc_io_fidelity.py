"""Offline caller compatibility and run-owned judge I/O evidence."""

import asyncio
import base64
import copy
import json
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from self_context.config import Site
from self_context.execution import (
    environment,
    judge_transport,
    planning,
    processes,
    qc_runtime,
    servers,
    staging,
)
from self_context.execution.transport_trace import WireTrace
from self_context.experiments import Experiment

ROOT = Path(__file__).resolve().parents[1]


def make_site(tmp_path):
    return Site(
        ROOT,
        "http://actor.invalid/v1",
        tmp_path / "models",
        tmp_path / "data",
        tmp_path / "outputs",
        "secret-actor-A",
        "http://judge.invalid/v1",
        "judge-model",
    )


@pytest.mark.parametrize(
    "method",
    [
        "self-context",
        "sla",
        "graph-only",
        "fold-only",
        "flat-xml",
        "vanilla",
        "self-compacting",
        "mem1",
        "context-folding",
    ],
)
@pytest.mark.parametrize(
    "compat",
    [None, {"supportsUsageInStreaming": False, "supportsDeveloperRole": False}],
)
def test_actual_staging_opts_into_stream_usage_only_for_buffered_gateway(
    tmp_path, monkeypatch, method, compat
):
    site = make_site(tmp_path)
    home = tmp_path / "original-home"
    home.mkdir()
    model = {
        "id": "original",
        "contextWindow": 262144,
        "maxTokens": 32768,
        "reasoning": True,
        "compat": compat,
        "cost": {"input": 0, "output": 0},
    }
    source = {
        "models": {
            "providers": {
                "actor": {
                    "api": "openai-completions",
                    "apiKey": "${OPENAI_API_KEY}",
                    "headers": {},
                    "models": [model],
                }
            }
        },
        "agents": {
            "defaults": {
                "params": {
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "maxTokens": 32768,
                    "extra_body": {
                        "top_k": 20,
                        "min_p": 0,
                        "chat_template_kwargs": {"enable_thinking": True},
                    },
                }
            }
        },
    }
    path = home / "openclaw.json"
    path.write_text(json.dumps(source))
    original_bytes = path.read_bytes()
    monkeypatch.setenv("QWENCLAW_OPENCLAW_HOME", str(home))
    monkeypatch.setenv("QWENCLAW_PROVIDER", "actor")
    output = tmp_path / "run"
    output.mkdir()
    staging.prepare(
        Experiment("qwen38", "qwenclaw", method, 0), site, {}, {}, output, {}
    )
    staged = json.loads((output / "qc-actor/home/openclaw.json").read_text())
    expected = copy.deepcopy(source)
    if method in qc_runtime.BUFFERED_GATEWAY_METHODS:
        expected["models"]["providers"]["actor"]["models"][0]["compat"] = dict(
            compat or {}, supportsUsageInStreaming=True
        )
    # Every other model, agent, sampling and prompt field is byte-identical when serialized equally.
    assert (
        json.dumps(staged, sort_keys=True).encode()
        == json.dumps(expected, sort_keys=True).encode()
    )
    assert path.read_bytes() == original_bytes
    assert qc_runtime.config_for_actor(home, "actor") == source


def test_qc_judge_is_run_owned_guest_routable_and_host_credentials_are_separate(
    tmp_path, monkeypatch
):
    site = make_site(tmp_path)
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "2001:db8::5")
    monkeypatch.setenv("GATEWAY_API_KEY", "secret-ingress-G")
    monkeypatch.setenv("JUDGE_API_KEY", "secret-judge-J")
    experiment = Experiment("qwen38", "qwenclaw", "self-context", 0)
    plan = planning.plan_launch(experiment, site, 1, 19470, 19471, 19472)
    env = environment.for_run(
        experiment, site, Path(plan["output"]), 19470, 19471, 19472
    )
    assert env["JUDGE_BASE_URL"] == "http://[::1]:19472/v1"
    assert env["NATIVE_JUDGE_BASE_URL"] == "http://[2001:db8::5]:19472/v1"
    assert env["JUDGE_API_KEY"] == "secret-ingress-G"
    assert env["MODEL_API_KEY"] == site.api_key
    assert "secret-judge-J" not in json.dumps(env)
    assert all(
        secret not in json.dumps(plan)
        for secret in (site.api_key, "secret-judge-J", "secret-ingress-G")
    )
    entry = next(row for row in plan["commands"] if row["role"] == "judge")
    argv = entry["argv"]
    assert argv[argv.index("--host") + 1] == "::"
    assert argv[argv.index("--upstream") + 1] == site.judge_base_url
    assert argv[argv.index("--trace-full") + 1] == str(
        Path(plan["output"]) / "judge-wire.full.jsonl"
    )
    captured = []

    @contextmanager
    def service(command, child_env, output, port, role):
        assert role == "judge" and port == 19472
        assert child_env["MODEL_API_KEY"] == "secret-judge-J"
        assert child_env["SELF_CONTEXT_TRANSPORT_ROLE"] == "judge"
        captured.append(role)
        yield

    def actor(command, **kwargs):
        assert captured == ["judge"]
        assert kwargs["env"]["MODEL_API_KEY"] == site.api_key
        assert kwargs["env"]["JUDGE_API_KEY"] == "secret-ingress-G"
        assert "secret-judge-J" not in json.dumps(kwargs["env"])

    monkeypatch.setattr(processes, "service", service)
    monkeypatch.setattr(processes.subprocess, "run", actor)
    output = tmp_path / "execution"
    output.mkdir()
    from self_context.network import Listener

    processes.execute(
        [entry, {"role": "actor", "argv": ["not-executed"]}],
        env,
        output,
        Listener(19470),
        Listener(19471),
    )
    assert judge_transport.port_for(65535, 1) == 2


def test_judge_raw_bytes_retries_missing_usage_and_safe_errors_are_recorded(
    tmp_path, monkeypatch
):
    import httpx
    import uvicorn
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SELF_CONTEXT_TRANSPORT_ROLE", "judge")
    monkeypatch.setenv("MODEL_API_KEY", "secret-judge-J")
    monkeypatch.setenv("GATEWAY_API_KEY", "secret-ingress-G")
    apps, calls = [], []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    replies = [
        (
            503,
            b"not JSON: temporarily unavailable\xff",
            "application/octet-stream",
        ),
        (
            200,
            b'{"choices":[{"message":{"content":"grade"}}], "usage":{"prompt_tokens":11,"completion_tokens":3}}',
            "application/json",
        ),
        (
            200,
            b'{"choices":[{"message":{"content":"grade without usage"}}]}',
            "application/json",
        ),
        httpx.ConnectError(
            "do not record secret-judge-J or any exception detail"
        ),
    ]

    class Client:

        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        @asynccontextmanager
        async def stream(self, method, url, **kwargs):
            response = await self.request(method, url, **kwargs)

            async def chunks():
                yield response.content

            response.aiter_bytes = chunks
            yield response

        async def request(self, method, url, **kwargs):
            assert url == "http://judge.invalid/v1/chat/completions"
            assert kwargs["headers"]["Authorization"] == "Bearer secret-judge-J"
            assert "secret-ingress-G" not in json.dumps(kwargs["headers"])
            calls.append(kwargs)
            reply = replies[len(calls) - 1]
            if isinstance(reply, Exception):
                raise reply
            status, content, media = reply
            return SimpleNamespace(
                status_code=status,
                content=content,
                headers={"content-type": media},
            )

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    path = tmp_path / "judge-wire.full.jsonl"
    servers.forward_server("http://judge.invalid/v1", 19473, path, "0.0.0.0")
    raw = b'{"model":"original-judge", "messages":[{"role":"user","content":"unaltered rubric"}],"temperature":0,"max_tokens":400,"stream":false}'
    with TestClient(apps[0]) as client:
        assert (
            client.post("/v1/chat/completions", content=raw).status_code == 401
        )
        assert not calls and path.read_text() == ""
        for index in range(4):
            response = client.post(
                "/v1/chat/completions",
                content=raw,
                headers={
                    "Authorization": "Bearer secret-ingress-G",
                    "x-api-key": "secret-ingress-G",
                },
            )
            if index < 3:
                assert response.status_code == replies[index][0]
                assert response.content == replies[index][1]
            else:
                assert response.status_code == 502
    assert len(calls) == 4 and all(call["content"] == raw for call in calls)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 8 and len({row["call_id"] for row in rows}) == 4
    assert all(
        base64.b64decode(row["request_bytes_b64"]) == raw for row in rows
    )
    responses = [row for row in rows if row["phase"] == "response"]
    assert [
        base64.b64decode(row["response_bytes_b64"]) for row in responses
    ] == [reply[1] for reply in replies[:3]]
    assert rows[-1]["error"] == {
        "type": "ConnectError",
        "complete_response_received": False,
    }
    assert all(
        secret not in path.read_text()
        for secret in ("secret-judge-J", "secret-ingress-G")
    )
    assert path.stat().st_mode & 0o777 == 0o600
    grades = tmp_path / "grades.json"
    canonical = b'[{"score":0},{"score":0.24},{"score":1}]\n'
    grades.write_bytes(canonical)
    existing_usage = {
        "actor": {"prompt_tokens": 500},
        "management": {"completion_tokens": 40},
    }
    (tmp_path / "usage.json").write_text(json.dumps(existing_usage))
    report = judge_transport.publish_usage(tmp_path)
    assert (
        report["requests"] == 4
        and report["responses"] == 3
        and report["failed_requests"] == 1
    )
    assert (
        report["http_error_responses"] == 1
        and report["incomplete_requests"] == 0
    )
    assert report["availability"] == "partial"
    assert (
        report["prompt_tokens"] is None and report["completion_tokens"] is None
    )
    assert (
        report["observed_prompt_tokens"] == 11
        and report["observed_completion_tokens"] == 3
    )
    usage = json.loads((tmp_path / "usage.json").read_text())
    assert (
        usage["actor"] == existing_usage["actor"]
        and usage["management"] == existing_usage["management"]
    )
    assert grades.read_bytes() == canonical


def test_incomplete_and_usage_omission_are_unknown_not_zero(tmp_path):
    path = tmp_path / "judge-wire.full.jsonl"
    trace = WireTrace(path, journal=True)

    async def write():
        first = await trace.begin(b'{"messages":[]}', "chat/completions")
        await trace.finish(first, b'{"choices":[]}', 200)
        await trace.begin(b'{"messages":[]}', "chat/completions")

    asyncio.run(write())
    report = judge_transport.summary(path)
    assert report["availability"] == "unknown" and report["requests"] == 2
    assert report["incomplete_requests"] == 1
    assert report["prompt_tokens"] is report["completion_tokens"] is None
    assert (
        report["observed_prompt_tokens"]
        is report["observed_completion_tokens"]
        is None
    )


def test_complete_usage_counts_all_retries_not_just_final_response(tmp_path):
    path = tmp_path / "judge-wire.full.jsonl"
    trace = WireTrace(path, journal=True)

    async def write():
        for index, status in enumerate([500, 200]):
            row = await trace.begin(b'{"messages":[]}', "chat/completions")
            await trace.finish(
                row,
                json.dumps(
                    {
                        "usage": {
                            "prompt_tokens": 5 + index,
                            "completion_tokens": 2,
                        }
                    }
                ).encode(),
                status,
            )

    asyncio.run(write())
    report = judge_transport.summary(path)
    assert report["availability"] == "complete" and report["requests"] == 2
    assert report["prompt_tokens"] == 11 and report["completion_tokens"] == 4


def test_stream_usage_opt_in_does_not_rewrite_other_wire_protocols(tmp_path):
    source = {
        "models": {
            "providers": {
                "p": {
                    "api": "anthropic-messages",
                    "apiKey": "${OPENAI_API_KEY}",
                    "headers": {},
                    "models": [{"compat": None}],
                }
            }
        }
    }
    (tmp_path / "openclaw.json").write_text(json.dumps(source))
    assert (
        qc_runtime.config_for_actor(tmp_path, "p", streaming_usage=True)
        == source
    )


def test_interrupted_judge_body_keeps_actual_partial_bytes(
    tmp_path, monkeypatch
):
    import httpx
    import uvicorn
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SELF_CONTEXT_TRANSPORT_ROLE", "judge")
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))

    class Client:

        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        @asynccontextmanager
        async def stream(self, *args, **kwargs):
            async def chunks():
                yield b'{"incomplete":'
                raise httpx.ReadError("private upstream failure detail")

            yield SimpleNamespace(
                status_code=200, headers={}, aiter_bytes=chunks
            )

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    path = tmp_path / "judge-wire.full.jsonl"
    servers.forward_server("http://judge.invalid/v1", 19474, path, "0.0.0.0")
    with TestClient(apps[0]) as client:
        assert (
            client.post(
                "/v1/chat/completions", json={"messages": []}
            ).status_code
            == 502
        )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["phase"] == "error" and rows[-1]["status"] == 200
    assert base64.b64decode(rows[-1]["response_bytes_b64"]) == b'{"incomplete":'
    assert rows[-1]["error"]["type"] == "ReadError"
    report = judge_transport.summary(path)
    assert report["failed_requests"] == report["incomplete_responses"] == 1
    assert report["prompt_tokens"] is report["completion_tokens"] is None
    assert "private upstream failure detail" not in path.read_text()


@pytest.mark.parametrize("upstream", ["secret-actor-A", "secret-judge-J"])
def test_qc_clm_rejects_either_host_secret_reused_as_guest_judge_key(
    tmp_path, monkeypatch, upstream
):
    site = make_site(tmp_path)
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    monkeypatch.setenv("JUDGE_API_KEY", "secret-judge-J")
    monkeypatch.setenv("GATEWAY_API_KEY", upstream)
    with pytest.raises(ValueError, match="must differ") as error:
        environment.for_run(
            Experiment("qwen38", "qwenclaw", "clm", 0),
            site,
            tmp_path / "run",
            19490,
        )
    assert upstream not in str(error.value)


def test_stale_internal_judge_role_cannot_change_actor_transport(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("NATIVE_ADVERTISE_HOST", "sandbox-host.example")
    monkeypatch.setenv("SELF_CONTEXT_TRANSPORT_ROLE", "judge")
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    env = environment.for_run(
        Experiment("qwen38", "qwenclaw", "vanilla", 0),
        make_site(tmp_path),
        tmp_path / "run",
        19490,
    )
    assert env["SELF_CONTEXT_TRANSPORT_ROLE"] == "model"
    assert (
        judge_transport.service_environment(env)["SELF_CONTEXT_TRANSPORT_ROLE"]
        == "judge"
    )
