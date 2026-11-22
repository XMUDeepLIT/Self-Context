"""Stage OpenClaw ingress without copying private credentials."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .. import runner
from . import security, settings

BUFFERED_GATEWAY_METHODS = frozenset(
    {"self-context", "sla", "graph-only", "fold-only", "flat-xml"}
)


def config_for_actor(
    source: Path,
    provider: str,
    provider_key: str = "",
    *,
    streaming_usage: bool = False,
) -> dict:
    """Build the OpenClaw actor configuration for the selected method."""
    config = json.loads((source / "openclaw.json").read_text())
    selected = config["models"]["providers"][provider]
    if streaming_usage and selected.get("api") == "openai-completions":
        for model in selected.get("models", []):
            model["compat"] = dict(
                model.get("compat") or {}, supportsUsageInStreaming=True
            )
    selected["apiKey"] = "${OPENAI_API_KEY}"
    selected["headers"] = {
        name: value
        for name, value in selected.get("headers", {}).items()
        if name.lower() not in {"authorization", "x-api-key"}
    }
    config["models"]["providers"] = {provider: selected}

    def check(value):
        """Reject credentials outside the selected OpenClaw provider."""
        if isinstance(value, dict):
            for name, child in value.items():
                credential_name = name.lower() in {
                    "apikey",
                    "api_key",
                    "authorization",
                    "password",
                    "secret",
                    "token",
                }
                runtime_reference = (
                    isinstance(child, str)
                    and child.startswith("${")
                    and child.endswith("}")
                )
                if credential_name and child and not runtime_reference:
                    raise runner.RunConfigurationError(
                        "OpenClaw config contains an unstaged credential "
                        "outside the selected provider"
                    )
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)

    check(config)
    if provider_key not in {"", "EMPTY"} and provider_key in json.dumps(
        config, ensure_ascii=False
    ):
        raise runner.RunConfigurationError(
            "OpenClaw actor configuration still contains the host "
            "provider credential"
        )
    return config


def stage(
    source: Path,
    output: Path,
    provider: str,
    provider_key: str,
    *,
    streaming_usage: bool = False,
) -> None:
    """Prepare the run-local OpenClaw home and runtime environment."""
    config = config_for_actor(
        source, provider, provider_key, streaming_usage=streaming_usage
    )
    key = security.actor_key(provider_key)
    if key.strip() != key or any(char in key for char in "\r\n\"'\\"):
        raise runner.RunConfigurationError(
            "Gateway credential cannot be represented in the native "
            "runtime env format"
        )
    home, runtime = settings.qc_actor_paths(output)
    home.mkdir(parents=True, mode=0o700)
    for path, content in (
        (
            home / "openclaw.json",
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        ),
        (runtime, "OPENAI_API_KEY=" + key + "\n"),
    ):
        with open(
            path,
            "x",
            opener=lambda name, flags: os.open(name, flags, 0o600),
            encoding="utf-8",
        ) as handle:
            handle.write(content)
