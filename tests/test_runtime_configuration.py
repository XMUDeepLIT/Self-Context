"""Method policies are explicit and do not mutate a launcher's environment."""

import os
from unittest import mock

import pytest

from self_context.config import Site
from self_context.engine.proxy.settings import ContextProfile, ContextSettings
from self_context.experiments import ABLATIONS, METHODS, MODELS, Experiment
from self_context.gateway import GatewayConfig
from self_context.runner import proxy_environment
from self_context.runtime_configuration import (
    clean_launch_environment,
    method_profile,
)


def test_environment_isolation_preserves_baseline_resources():
    resources = {
        "SELF_CONTEXT_ROOT": "/path/to/source",
        "SELF_CONTEXT_FOLDAGENT_PATH": "/path/to/foldagent",
        "SELF_CONTEXT_QWEN_TOKENIZER_ROOT": "/path/to/tokenizers/",
        "SELF_CONTEXT_FOLDING_BOOKKEEPING_TOKENIZER": "/path/to/bookkeeping",
        "SELF_CONTEXT_API_BASE": "http://127.0.0.1:8000/v1",
        "SELF_CONTEXT_ANTHROPIC_VERSION": "2023-06-01",
        "MODEL_API_KEY": "runtime-value",
    }
    inherited = {
        **resources,
        "SELF_CONTEXT_PROFILE": "fold_only",
        "SELF_CONTEXT_CONCISE_NODES": "1",
        "SELF_CONTEXT_MODE": "sla",
        "SELF_CONTEXT_TRACE": "previous-run.jsonl",
        "REACT_THINKING": "1",
    }
    before = dict(inherited)
    assert clean_launch_environment(inherited) == resources
    assert inherited == before


@pytest.mark.parametrize("method", [*METHODS, *ABLATIONS])
@pytest.mark.parametrize("model", ["qwen36", "qwen38"])
@pytest.mark.parametrize("benchmark", ["bcp", "tb21", "qwenclaw"])
def test_method_policy_survives_subprocess_boundary(
    tmp_path, method, model, benchmark
):
    site = Site(
        tmp_path,
        "http://localhost:8000/v1",
        tmp_path / "models",
        tmp_path / "data",
        tmp_path / "outputs",
    )
    before = dict(os.environ)
    environment = proxy_environment(
        Experiment(model, benchmark, method, 0), site, tmp_path / "run", 8420
    )
    policy = ContextSettings.from_environment(environment)
    expected = method_profile(method).context_settings()
    assert policy.profile == expected.profile
    assert policy.self_managed_context == expected.self_managed_context
    assert policy.event_checkpoints == expected.event_checkpoints
    assert policy.repeat_earlier_actions == expected.repeat_earlier_actions
    assert policy.delivery.tokenizer_path == str(
        site.model_dir / f"{MODELS[model]}-FP8"
    )
    assert policy.runtime.upstream_url == site.model_base_url
    assert dict(os.environ) == before


def test_gateway_environment_is_explicit_and_app_local():
    with mock.patch.dict(
        os.environ, {"SELF_CONTEXT_UPSTREAM_MODEL": "inherited"}
    ):
        first = GatewayConfig.from_environment(
            {
                "SELF_CONTEXT_PROFILE": "self_context",
                "SELF_CONTEXT_UPSTREAM_MODEL": "first",
                "SELF_CONTEXT_WINDOW": "131072",
            }
        )
        second = GatewayConfig.from_environment({})
    assert first.model == "first"
    assert first.context_settings.profile == ContextProfile.SELF_CONTEXT
    assert first.context_settings.runtime.model_window == 131072
    assert second.model == ""
    assert not second.context_settings.self_managed_context


def test_unknown_method_is_configuration_error():
    with pytest.raises(ValueError, match="Unsupported experiment method"):
        method_profile("not-a-method")


def test_gateway_settings_capture_transport_policy(tmp_path):
    """Separate apps retain their own retries and full-trajectory destinations."""
    import httpx

    from self_context.gateway import create_app

    first = GatewayConfig.from_environment(
        {
            "SELF_CONTEXT_UPSTREAM_RETRIES": "0",
            "SELF_CONTEXT_UPSTREAM_PRIORITY": "low",
            "SELF_CONTEXT_TRACE": str(tmp_path / "first.jsonl"),
            "SELF_CONTEXT_TRACE_FULL": str(tmp_path / "first.full.jsonl.gz"),
        }
    )
    second = GatewayConfig.from_environment(
        {
            "SELF_CONTEXT_UPSTREAM_RETRIES": "2",
            "SELF_CONTEXT_UPSTREAM_PRIORITY": "normal",
            "SELF_CONTEXT_TRACE": str(tmp_path / "second.jsonl"),
            "SELF_CONTEXT_TRACE_FULL": str(tmp_path / "second.full.jsonl.gz"),
        }
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    first_app = create_app(first, transport=transport)
    second_app = create_app(second, transport=transport)
    assert first_app.state.provider.upstream.retries == 0
    assert second_app.state.provider.upstream.retries == 2
    assert first_app.state.provider.upstream.priority == "low"
    assert second_app.state.provider.upstream.priority == "normal"
    assert (
        first_app.state.config.context_settings.runtime.full_trace_path
        == str(tmp_path / "first.full.jsonl.gz")
    )
    import asyncio

    async def close():
        """Release the mock clients without dispatching model requests."""
        await first_app.state.provider.aclose()
        await second_app.state.provider.aclose()

    asyncio.run(close())


def test_native_settings_capture_resources_without_mutating_environment(
    tmp_path,
):
    """Native resources are captured once, with the original launch limits."""
    from harnesses.qwenclawbench.settings import QwenClawSettings

    environment = {
        "NATIVE_MODEL": "Qwen3.8-27B",
        "NATIVE_PROVIDER": "openai",
        "NATIVE_POLICY": "selfcompact",
        "NATIVE_RUN_NAME": "run",
        "NATIVE_BASE_URL": "http://actor.invalid/v1",
        "NATIVE_OPENCLAW_HOME": str(tmp_path / "home"),
        "NATIVE_OPENCLAW_ENV_FILE": str(tmp_path / "runtime.env"),
        "NATIVE_QC_TEMPLATE": "prepared-template",
        "AGENTENV_OWNER": "owner",
        "NATIVE_EXACT_CONTEXT_DELEGATE": "131072",
        "NATIVE_PATCH_RECEIPTS": str(tmp_path / "receipts"),
    }
    original = dict(environment)
    settings = QwenClawSettings.from_environment(environment)
    environment["NATIVE_POLICY"] = "vanilla"
    assert settings.policy == "selfcompact"
    assert settings.context_window == 131072
    assert settings.sandbox_timeout == 86400
    assert settings.requested_cpu == 4
    assert settings.requested_memory_mb == 8192
    assert settings.runtime_environment == tmp_path / "runtime.env"
    assert settings.patch_receipts == tmp_path / "receipts"
    environment["NATIVE_POLICY"] = "selfcompact"
    assert environment == original


def test_site_accepts_explicit_environment_without_process_credentials(
    tmp_path,
):
    """A launch mapping does not inherit a previous process's site settings."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='local'\n")
    with mock.patch.dict(os.environ, {"MODEL_API_KEY": "old-key"}):
        site = Site.from_environment(
            environ={
                "SELF_CONTEXT_ROOT": str(tmp_path),
                "MODEL_BASE_URL": "https://provider.invalid/v1",
                "MODEL_API_KEY": "explicit-key",
            }
        )
    assert site.root == tmp_path
    assert site.api_key == "explicit-key"
    assert "explicit-key" not in repr(site)
    assert site.model_base_url == "https://provider.invalid/v1"


def test_request_policy_lives_through_native_sse_finalization(tmp_path):
    """Full traces use the app policy even after the route returns a stream."""
    import asyncio
    import gzip
    import json

    import httpx

    from self_context.engine.proxy.settings import current_settings
    from self_context.gateway import create_app

    full_trace = tmp_path / "stream.full.jsonl.gz"
    config = GatewayConfig.from_environment(
        {
            "SELF_CONTEXT_MODE": "passthrough",
            "SELF_CONTEXT_UPSTREAM_MODEL": "mock-model",
            "SELF_CONTEXT_TRACE": str(tmp_path / "trace.jsonl"),
            "SELF_CONTEXT_TRACE_FULL": str(full_trace),
            "SELF_CONTEXT_UPSTREAM_RETRIES": "0",
        }
    )
    wire = (
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":2,'
        b'"completion_tokens":1,"total_tokens":3}}\n\n'
        b"data: [DONE]\n\n"
    )
    app = create_app(
        config,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=wire, headers={"content-type": "text/event-stream"}
            )
        ),
    )
    initial_settings = current_settings()

    async def exercise():
        """Consume the whole mocked provider stream through ASGI."""
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            )
            assert response.content == wire

    asyncio.run(exercise())
    assert current_settings() is initial_settings
    with gzip.open(full_trace, "rt") as trace:
        rows = [json.loads(line) for line in trace]
    assert len(rows) == 1
    assert rows[0]["upstream_raws"][0]["record_kind"] == "captured-openai-sse"
    assert rows[0]["upstream_raws"][0]["usage"]["prompt_tokens"] == 2
