"""Whole-turn scope across real gateway/provider protocol boundaries."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest

from self_context.engine.proxy.native import parse_graph_ops
from self_context.engine.proxy.native_ops import _take_folds
from self_context.engine.proxy.settings import (
    DeliverySettings,
    RuntimeSettings,
    use_settings,
)
from self_context.gateway import GatewayConfig, create_app
from self_context.protocols import codec_for
from tests.protocol_builders import anthropic_reply, openai_reply
from tests.test_fold_scope import history, policy
from tests.test_full_journal import records


@pytest.mark.parametrize("wire", ["openai", "anthropic"])
def test_native_gateway_fold_and_model_unfold_restore_complete_original(
    wire, tmp_path
):
    messages = history()[:5]
    if wire == "anthropic":
        messages[2].pop("reasoning_content")
    core = {"model": "actor", "max_tokens": 100, "messages": messages}
    body = codec_for(wire).encode_request(
        codec_for("openai").decode_request(core)
    )
    if wire == "anthropic":
        next(m for m in body["messages"] if m["role"] == "assistant")[
            "content"
        ].insert(
            0,
            {
                "type": "thinking",
                "thinking": "PRIVATE signed reasoning",
                "signature": "PRIVATE signature",
            },
        )
    before = deepcopy(body)
    seen = []

    def serve(request):
        seen.append(json.loads(request.content))
        reply = (openai_reply if wire == "openai" else anthropic_reply)()
        text = '<graph><node op="unfold" turns="1"/></graph>hello'
        if wire == "openai":
            reply["choices"][0]["message"]["content"] = text
        else:
            reply["content"][0]["text"] = text
        return httpx.Response(200, json=reply)

    settings = replace(
        policy(),
        delivery=DeliverySettings(enabled=False),
        runtime=RuntimeSettings(upstream_retries=0),
    )
    app = create_app(
        GatewayConfig(
            provider=wire,
            base_url="http://up/v1",
            model="actor",
            max_tokens=100,
            context_settings=settings,
            default_mode="self_context",
            audit_dir=str(tmp_path),
        ),
        transport=httpx.MockTransport(serve),
    )
    session, _ = app.state.store.resolve([], "self_context", "actor", "", [])
    with use_settings(settings):
        _take_folds(
            session,
            parse_graph_ops(
                '<graph><node op="fold" turns="1">retained finding</node></graph>'
            ),
        )

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            endpoint = (
                "/v1/chat/completions" if wire == "openai" else "/v1/messages"
            )
            headers = {"x-self-context-session": session.session_id}
            response = await client.post(endpoint, json=body, headers=headers)
            assert response.status_code == 200, response.text
            assert not session.folded
            response = await client.post(endpoint, json=body, headers=headers)
            assert response.status_code == 200, response.text

    asyncio.run(run())
    assert body == before
    assert len(seen) == 2
    assert "PRIVATE" not in str(seen[0])
    assert "PRIVATE" in str(seen[1])
    folded_assistant = next(
        m for m in seen[0]["messages"] if m["role"] == "assistant"
    )
    assert "tool_calls" not in folded_assistant
    if wire == "anthropic":
        assert [b["type"] for b in folded_assistant["content"]] == ["text"]
        restored = next(
            m for m in seen[1]["messages"] if m["role"] == "assistant"
        )
        original = next(m for m in body["messages"] if m["role"] == "assistant")
        assert restored == original
    else:
        assert (
            next(m for m in seen[1]["messages"] if m["role"] == "assistant")
            == messages[2]
        )
    incoming = records(tmp_path / "harness.full.jsonl")
    outgoing = records(tmp_path / "upstream.full.jsonl")
    assert sum(e["event"] == "http_request" for e in outgoing) == 2
    assert all(e["complete"] for e in incoming + outgoing)
    assert "PRIVATE" in incoming[0]["body_utf8"]
    assert "PRIVATE" not in outgoing[0]["body_utf8"]
