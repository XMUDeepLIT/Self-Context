"""Check that local ASGI requests retain full actor and provider payloads."""

import asyncio
import importlib
import json
from dataclasses import replace

import httpx
import pytest

from self_context.traces import check_full_trace, read_jsonl
from treeflow.proxy.record import Recorder
from treeflow.proxy.session import SessionStore
from treeflow.proxy.settings import (
    ContextProfile,
    ContextSettings,
    DeliverySettings,
    RuntimeSettings,
)
from treeflow.proxy.upstream import MockUpstream


@pytest.fixture
def recording_proxy(tmp_path, monkeypatch):
    """Configure an in-process proxy with a recorded mock provider."""
    proxy = importlib.import_module("treeflow.proxy.app")
    upstream = MockUpstream()
    original_chat = upstream.chat

    async def recorded_mock(messages, **kwargs):
        reply = await original_chat(messages, **kwargs)
        reply.request_body = {
            "model": kwargs.get("model"),
            "messages": messages,
            "tools": kwargs.get("tools"),
        }
        reply.raw = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": reply.text,
                        "tool_calls": reply.tool_calls,
                    }
                }
            ],
            "usage": {
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
            },
        }
        return reply

    monkeypatch.setattr(upstream, "chat", recorded_mock)
    monkeypatch.setattr(proxy, "UPSTREAM", upstream)
    monkeypatch.setattr(proxy, "STORE", SessionStore())
    monkeypatch.setattr(
        proxy, "RECORDER", Recorder(str(tmp_path / "trace.jsonl"))
    )
    monkeypatch.setattr(proxy, "AUDIT_DIR", str(tmp_path / "wire"))
    settings = replace(
        ContextSettings.for_profile(ContextProfile.SELF_CONTEXT),
        delivery=DeliverySettings(enabled=False),
        runtime=RuntimeSettings(
            full_trace_path=str(tmp_path / "trace.full.jsonl.gz")
        ),
    )
    monkeypatch.setattr(proxy.app.state, "context_settings", settings)
    return proxy.app


def test_proxy_writes_complete_payloads_in_local_asgi_roundtrip(
    tmp_path, recording_proxy
):
    body = {
        "model": "Qwen3.8-27B+treeflow3",
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "Use search to inspect the test fixture.",
            },
            {
                "role": "user",
                "content": "Find a fixture entry. "
                + "x" * 12000
                + " END_OF_FIXTURE",
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search fixture",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ],
    }

    async def roundtrip():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=recording_proxy),
            base_url="http://local",
        ) as client:
            response = await client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200, response.text
            assert response.json()["choices"][0]["message"]["tool_calls"]

    asyncio.run(roundtrip())
    report = check_full_trace(tmp_path / "trace.full.jsonl.gz")
    assert report["status"] == "PASS", report
    assert report["turns"] == 1
    assert report["upstream_calls"] >= 1
    full = next(iter(read_jsonl(tmp_path / "trace.full.jsonl.gz")))
    assert full["graph_nodes"]
    audit = json.loads((tmp_path / "wire/audit.jsonl").read_text())
    incoming = audit["harness_request"]["messages"][1]["content"]
    assert incoming.startswith("Find a fixture entry.")
    assert len(incoming) > 12000
    assert incoming.endswith("END_OF_FIXTURE")
    assert "END_OF_FIXTURE" in json.dumps(full["upstream_bodies"])
    assert audit["harness_response"]["choices"][0]["message"]["tool_calls"]
