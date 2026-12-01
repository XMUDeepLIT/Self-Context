"""Offline wrapper execution with a capture-only environment; no SDK/VM/model calls."""

import asyncio
import importlib.util
import io
import json
import logging
import sys
import types
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


class TestNativeCredential:

    def run_wrapper(self, *, model, ingress, key_names=None):
        captures = []
        modules = {}
        for name in (
            "harbor",
            "harbor.agents",
            "harbor.agents.installed",
            "harbor.environments",
            "harbor.models",
            "harbor.models.agent",
            "harbor.models.trial",
            "harbor.utils",
            "harbor.agents.installed.base",
            "harbor.agents.utils",
            "harbor.environments.base",
            "harbor.models.agent.context",
            "harbor.models.trajectories",
            "harbor.models.trial.paths",
            "harbor.utils.logger",
            "yaml",
        ):
            modules[name] = types.ModuleType(name)
        base = modules["harbor.agents.installed.base"]
        base.BaseInstalledAgent = type("BaseInstalledAgent", (), {})
        base.CliFlag = lambda *args, **kw: types.SimpleNamespace(**kw)
        base.with_prompt_template = lambda fn: fn
        modules["harbor.environments.base"].BaseEnvironment = object
        modules["harbor.models.agent.context"].AgentContext = object
        for name in (
            "Agent",
            "FinalMetrics",
            "Metrics",
            "Observation",
            "ObservationResult",
            "Step",
            "ToolCall",
            "Trajectory",
        ):
            setattr(modules["harbor.models.trajectories"], name, object)
        modules["harbor.models.trial.paths"].EnvironmentPaths = (
            types.SimpleNamespace(agent_dir=PurePosixPath("/logs/agent"))
        )
        log = io.StringIO()
        logger = logging.getLogger("native-credential-capture")
        logger.addHandler(logging.StreamHandler(log))
        modules["harbor.utils.logger"].logger = logger
        modules["yaml"].safe_dump = lambda value, **kw: json.dumps(value) + "\n"

        def lookup(name):
            if key_names is not None:
                return key_names
            provider = name.split("/", 1)[0]
            if provider not in ("openai", "anthropic"):
                raise ValueError("Unknown provider")
            return [
                "OPENAI_API_KEY"
                if provider == "openai"
                else "ANTHROPIC_API_KEY"
            ]

        modules["harbor.agents.utils"].get_api_key_var_names_from_model_name = (
            lookup
        )
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location(
                "credential_wrapper_under_test",
                ROOT / "benchmarks/harnesses/native/mini_swe_agent.py",
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            agent = object.__new__(module.MiniSweAgentLocal)
            agent.model_name = model
            agent.mcp_servers = []
            agent.session_id = "offline-capture"
            agent._reasoning_effort = None
            agent._max_tokens = None
            agent._max_tool_output_bytes = 131072
            config = {
                "agent": {
                    "step_limit": 100,
                    "system_template": "Original system prompt",
                },
                "model": {
                    "model_kwargs": {
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "max_tokens": 32768,
                        "extra_body": {
                            "chat_template_kwargs": {"enable_thinking": True}
                        },
                    }
                },
            }
            original_yaml = json.dumps(config)
            agent._config_yaml = original_yaml
            host = {
                "MSWEA_API_KEY": ingress,
                "GATEWAY_API_KEY": ingress,
                "OPENAI_API_KEY": "REAL_HOST_PROVIDER_SECRET",
                "ANTHROPIC_API_KEY": "REAL_HOST_PROVIDER_SECRET",
                "MODEL_API_KEY": "REAL_HOST_UPSTREAM_SECRET",
                "OPENAI_BASE_URL": "http://gateway.invalid/v1",
            }
            agent._get_env = host.get
            agent.build_cli_flags = lambda: "--cost-limit 0"

            async def capture(environment, *, command, env):
                captures.append((command, dict(env)))
                return types.SimpleNamespace(
                    stdout="uid=0\ngid=0\ngroups=0\nusername=root\nhome=/root\n"
                )

            agent.exec_as_agent = capture
            agent.exec_as_root = capture
            try:
                asyncio.run(
                    agent.run(
                        "Original unchanged task instruction",
                        object(),
                        object(),
                    )
                )
            except ValueError:
                assert (
                    captures == []
                ), "provider validation must precede guest execution"
                raise
            assert agent._config_yaml == original_yaml
            assert original_yaml in captures[1][0]
            assert "Original unchanged task instruction" in captures[1][0]
            return (captures, log.getvalue())

    @pytest.mark.parametrize(
        "model",
        ("openai/Qwen3.6-27B", "openai/Qwen3.8-27B", "anthropic/fixture"),
    )
    @pytest.mark.parametrize("ingress", ("FAKE_GATEWAY_INGRESS", "EMPTY"))
    def test_ingress_reaches_litellm_provider_env_not_host_secret(
        self, model, ingress
    ):
        captures, log = self.run_wrapper(model=model, ingress=ingress)
        assert len(captures) == 3
        provider_key = (
            "OPENAI_API_KEY"
            if model.startswith("openai/")
            else "ANTHROPIC_API_KEY"
        )
        for command, env in captures:
            assert env[provider_key] == ingress
            assert env["MSWEA_API_KEY"] == ingress
            assert "MODEL_API_KEY" not in env
            assert "REAL_HOST_PROVIDER_SECRET" not in json.dumps(env)
            assert "REAL_HOST_UPSTREAM_SECRET" not in json.dumps(env)
            for secret in (
                ingress,
                "REAL_HOST_PROVIDER_SECRET",
                "REAL_HOST_UPSTREAM_SECRET",
            ):
                assert secret not in command
                assert secret not in log
        assert "mini-swe-agent --yolo --model=" + model in captures[-1][0]
        other_key = (
            "ANTHROPIC_API_KEY"
            if provider_key == "OPENAI_API_KEY"
            else "OPENAI_API_KEY"
        )
        assert other_key not in captures[-1][1]

    @pytest.mark.parametrize(
        "model,key_names",
        (
            ("unknown/fixture", None),
            (
                "azure/fixture",
                ["AZURE_API_KEY", "AZURE_API_BASE", "AZURE_API_VERSION"],
            ),
            ("vertex_ai/fixture", ["VERTEXAI_PROJECT"]),
            ("openai/fixture", []),
        ),
    )
    def test_unknown_or_non_api_key_provider_fails_without_guest_calls(
        self, model, key_names
    ):
        with pytest.raises(ValueError):
            self.run_wrapper(
                model=model, ingress="FAKE_GATEWAY_INGRESS", key_names=key_names
            )
