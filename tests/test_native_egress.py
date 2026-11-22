"""Optional guest egress: pure validation and capture-only Harbor16/20 dispatch."""

import asyncio
import importlib
import re
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
from harnesses.native.egress import command_egress_env


class TestEgress:

    def test_off_is_exact_identity_and_ignores_host_proxy_settings(self):
        operator = {
            "HTTP_PROXY": "http://host-only.invalid:3128",
            "NO_PROXY": "*",
            "AGENTENV_EGRESS_NO_PROXY": "ignored",
            "NATIVE_ADVERTISE_HOST": "not a host",
        }
        for env in (
            None,
            {},
            {"http_proxy": "original", "MSWEA_API_KEY": "EMPTY"},
        ):
            assert command_egress_env(env, operator) is env
            assert (
                command_egress_env(
                    env, operator | {"AGENTENV_EGRESS_PROXY": ""}
                )
                is env
            )

    def test_default_scope_and_no_mutation_or_host_credentials(self):
        operator = {
            "AGENTENV_EGRESS_PROXY": "http://operator.invalid:3128",
            "NATIVE_ADVERTISE_HOST": "gateway.invalid",
            "NO_PROXY": "*",
            "no_proxy": "*",
            "MODEL_API_KEY": "HOST_SECRET",
        }
        env = {"MSWEA_API_KEY": "EMPTY", "OPENAI_API_KEY": "EMPTY"}
        before = deepcopy((operator, env))
        result = command_egress_env(env, operator)
        assert (operator, env) == before
        assert result is not env
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            assert result[key] == operator["AGENTENV_EGRESS_PROXY"]
        assert result["NO_PROXY"] == "localhost,127.0.0.1,::1,gateway.invalid"
        assert result["no_proxy"] == result["NO_PROXY"]
        assert result["ALL_PROXY"] == ""
        assert result["all_proxy"] == ""
        assert "MODEL_API_KEY" not in result
        assert "AGENTENV_EGRESS_PROXY" not in result
        assert "HOST_SECRET" not in str(result)

    def test_caller_precedence_covers_case_aliases_and_clear_all_proxy(self):
        operator = {"AGENTENV_EGRESS_PROXY": "https://operator.invalid:443"}
        supplied = {
            "HTTP_PROXY": "http://caller.invalid",
            "https_proxy": "",
            "no_proxy": "caller.invalid",
            "all_proxy": "socks5://explicit-caller.invalid:1080",
        }
        result = command_egress_env(supplied, operator)
        for key, value in supplied.items():
            assert result[key] == value
        assert result["http_proxy"] == supplied["HTTP_PROXY"]
        assert result["HTTPS_PROXY"] == ""
        assert result["NO_PROXY"] == "caller.invalid"
        assert result["ALL_PROXY"] == supplied["all_proxy"]
        both = supplied | {"http_proxy": "different-explicit-value"}
        result = command_egress_env(both, operator)
        assert result["HTTP_PROXY"] == both["HTTP_PROXY"]
        assert result["http_proxy"] == both["http_proxy"]

    def test_explicit_no_proxy_override_is_honored_including_empty_and_star(
        self,
    ):
        for value in (
            "",
            "*",
            "gateway.invalid,.example.invalid",
            "localhost,::1",
        ):
            result = command_egress_env(
                None,
                {
                    "AGENTENV_EGRESS_PROXY": "http://operator.invalid",
                    "AGENTENV_EGRESS_NO_PROXY": value,
                },
            )
            assert result["NO_PROXY"] == value
            assert result["no_proxy"] == value

    @pytest.mark.parametrize(
        "proxy",
        (
            "socks5://SECRET.invalid",
            "http://user:SECRET@proxy.invalid",
            "http://proxy.invalid?SECRET",
            "http://proxy.invalid#SECRET",
            "http://proxy.invalid:SECRET",
            "http://proxy.invalid:65536",
            "http://proxy.invalid/private/SECRET",
            "http://",
            "http://bad host/SECRET",
            "http://[SECRET",
        ),
    )
    def test_url_validation_never_echoes_credentials_or_bad_values(self, proxy):
        with pytest.raises(ValueError) as caught:
            command_egress_env(None, {"AGENTENV_EGRESS_PROXY": proxy})
        assert "SECRET" not in str(caught.value)
        assert proxy not in str(caught.value)
        assert caught.value.__suppress_context__
        for key, value in (
            ("AGENTENV_EGRESS_NO_PROXY", "SECRET\ninvalid"),
            ("NATIVE_ADVERTISE_HOST", "SECRET/path"),
        ):
            with pytest.raises(ValueError) as caught:
                command_egress_env(
                    None,
                    {
                        "AGENTENV_EGRESS_PROXY": "http://operator.invalid",
                        key: value,
                    },
                )
            assert "SECRET" not in str(caught.value)

    def test_valid_proxy_urls_include_https_and_ipv6(self):
        for proxy in (
            "http://operator.invalid",
            "https://operator.invalid:443/",
            "http://[2001:db8::2]:3128",
        ):
            result = command_egress_env(
                None,
                {
                    "AGENTENV_EGRESS_PROXY": proxy,
                    "NATIVE_ADVERTISE_HOST": "2001:db8::1",
                },
            )
            assert result["HTTP_PROXY"] == proxy
            assert result["NO_PROXY"] == "localhost,127.0.0.1,::1,2001:db8::1"

    def test_same_per_command_sdk_env_for_harbor20_and_inherited_harbor16(self):
        sdk_calls, upstream_calls = ([], [])

        class E2BEnvironment:

            async def _dispatch_command(self, command, **kw):
                upstream_calls.append((command, kw.copy()))
                return await self._sandbox.commands.run(
                    cmd=command,
                    background=True,
                    cwd=kw.get("cwd"),
                    envs=kw.get("env"),
                    timeout=kw.get("timeout_sec") or 0,
                    user=kw.get("user"),
                )

        fake = ModuleType("harbor.environments.e2b")
        fake.E2BEnvironment = E2BEnvironment

        async def run(**kw):
            sdk_calls.append(kw)
            return "captured-only"

        names = ("harnesses.native.agentenv", "harnesses.native.agentenv16")
        saved = {name: sys.modules.get(name) for name in names}
        for name in names:
            sys.modules.pop(name, None)
        try:
            with patch.dict(sys.modules, {"harbor.environments.e2b": fake}):
                module = importlib.import_module(names[0])
                clm = importlib.import_module(names[1])
                assert (
                    clm.ClmAgentEnv._dispatch_command
                    is module.AgentEnvEnvironment._dispatch_command
                )
                for cls in (module.AgentEnvEnvironment, clm.ClmAgentEnv):
                    instance = object.__new__(cls)
                    instance._image_path = None
                    instance._sandbox = SimpleNamespace(
                        commands=SimpleNamespace(run=run)
                    )
                    env = {"OPENAI_API_KEY": "EMPTY", "MSWEA_API_KEY": "EMPTY"}
                    original = env.copy()
                    with patch.dict("os.environ", {}, clear=True):
                        asyncio.run(
                            instance._dispatch_command(
                                "echo ready",
                                env=env,
                                cwd="/task",
                                timeout_sec=7,
                                user="root",
                            )
                        )
                    off_command, off_kw = upstream_calls[-1]
                    assert off_kw["env"] is env
                    assert set(off_kw) == {"env", "cwd", "timeout_sec", "user"}
                    assert "unset HTTP_PROXY HTTPS_PROXY" in off_command
                    given = set(env)
                    expected = (
                        "unset "
                        + " ".join(
                            v for v in module._TEMPLATE_ENV if v not in given
                        )
                        + "; "
                    )
                    expected += 'for _v in $(env | grep -oE \'^(UV_|HARBOR_NEXUS_)[A-Za-z0-9_]*\'); do case " $GIVEN_ENV " in *" $_v "*) ;; *) unset "$_v";; esac; done; '.replace(
                        "$GIVEN_ENV", " ".join(sorted(given))
                    )
                    assert off_command == expected + "echo ready"
                    with patch.dict(
                        "os.environ",
                        {
                            "AGENTENV_EGRESS_PROXY": "http://operator.invalid:3128",
                            "NATIVE_ADVERTISE_HOST": "gateway.invalid",
                            "NO_PROXY": "*",
                            "MODEL_API_KEY": "HOST_SECRET",
                        },
                        clear=True,
                    ):
                        asyncio.run(
                            instance._dispatch_command(
                                "echo ready",
                                env=env,
                                cwd="/task",
                                timeout_sec=7,
                                user="root",
                            )
                        )
                    call = sdk_calls[-1]
                    assert env == original
                    assert (
                        call["envs"]["HTTP_PROXY"]
                        == "http://operator.invalid:3128"
                    )
                    assert (
                        call["envs"]["NO_PROXY"]
                        == "localhost,127.0.0.1,::1,gateway.invalid"
                    )
                    assert call["envs"]["ALL_PROXY"] == ""
                    assert call["timeout"] == 7
                    assert call["cwd"] == "/task"
                    assert call["background"]
                    assert "operator.invalid" not in call["cmd"]
                    assert "HOST_SECRET" not in str(call)
                    dropped = (
                        re.search("unset ([^;]+);", call["cmd"])
                        .group(1)
                        .split()
                    )
                    for key in (
                        "HTTP_PROXY",
                        "HTTPS_PROXY",
                        "http_proxy",
                        "https_proxy",
                        "NO_PROXY",
                        "no_proxy",
                        "ALL_PROXY",
                        "all_proxy",
                    ):
                        assert key not in dropped
                    with patch.dict(
                        "os.environ",
                        {
                            "AGENTENV_EGRESS_PROXY": "http://operator.invalid:3128",
                            "AGENTENV_CLEAN_TEMPLATE_ENV": "0",
                        },
                        clear=True,
                    ):
                        asyncio.run(
                            instance._dispatch_command(
                                "echo ready",
                                cwd="/task",
                                timeout_sec=7,
                                user="root",
                            )
                        )
                    assert sdk_calls[-1]["cmd"] == "echo ready"
                    assert sdk_calls[-1]["envs"]["all_proxy"] == ""
                    with patch.dict(
                        "os.environ",
                        {"AGENTENV_CLEAN_TEMPLATE_ENV": "0"},
                        clear=True,
                    ):
                        asyncio.run(
                            instance._dispatch_command(
                                "echo ready",
                                cwd="/task",
                                timeout_sec=7,
                                user="root",
                            )
                        )
                    assert "env" not in upstream_calls[-1][1]
        finally:
            for name in names:
                sys.modules.pop(name, None)
                if saved[name] is not None:
                    sys.modules[name] = saved[name]
