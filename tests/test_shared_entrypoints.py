"""The gateway shares mode policy and checkpoint ownership with the engine."""

import asyncio
from contextlib import nullcontext

import pytest

from self_context import gateway
from self_context.engine.proxy.checkpoint import (
    SessionCheckpoint as SharedCheckpoint,
)
from self_context.engine.proxy.ptypes import pick_mode
from self_context.providers.checkpoint import SessionCheckpoint


@pytest.mark.parametrize(
    ("model", "header", "default", "expected"),
    [
        ("model", None, "self_context", ("model", "self_context")),
        ("model", None, "invalid", ("model", "self_context")),
        ("model", " flat_xml ", "self_context", ("model", "flat_xml")),
        ("model+sla", "self_context", "flat_xml", ("model", "sla")),
        ("model+unknown", "sla", "self_context", ("model", "sla")),
        ("model", "invalid", "self_context", ("model", "self_context")),
        (
            "namespace+model+self_context",
            "sla",
            "flat_xml",
            ("namespace+model", "self_context"),
        ),
        (
            "namespace+model+self-context",
            "sla",
            "flat_xml",
            ("namespace+model", "self_context"),
        ),
    ],
)
def test_gateway_resolves_modes_with_shared_engine_policy(
    model, header, default, expected
):
    assert gateway.pick_mode is pick_mode
    assert pick_mode(model, header, default) == expected


def test_checkpoint_ownership_policy_has_one_implementation():
    assert SessionCheckpoint is SharedCheckpoint
    assert gateway.SessionCheckpoint is SharedCheckpoint


@pytest.mark.parametrize("failure", [None, "start", "stop"])
@pytest.mark.parametrize("owned", [True, False])
def test_gateway_lifespan_closes_only_owned_backend_when_checkpoint_fails(
    monkeypatch, failure, owned
):
    calls = []
    store = object()

    class Checkpoint:

        def __init__(self, actual_store, bindings, path, interval):
            assert actual_store is store
            assert bindings == {}
            assert path == "run-owned-checkpoint"
            assert interval == 60

        async def start(self):
            calls.append("start")
            if failure == "start":
                raise RuntimeError("start")

        async def stop(self):
            calls.append("stop")
            if failure == "stop":
                raise RuntimeError("stop")

    class Backend:

        async def aclose(self):
            calls.append("close")

    backend = Backend()
    monkeypatch.setattr(gateway, "SessionStore", lambda: store)
    monkeypatch.setattr(gateway, "SessionCheckpoint", Checkpoint)
    monkeypatch.setattr(gateway, "OpenAIBackend", lambda **unused: backend)
    app = gateway.create_app(
        gateway.GatewayConfig(session_file="run-owned-checkpoint"),
        backend=None if owned else backend,
    )

    async def exercise():
        async with app.router.lifespan_context(app):
            calls.append("serving")

    expected = (
        pytest.raises(RuntimeError, match=failure) if failure else nullcontext()
    )
    with expected:
        asyncio.run(exercise())
    assert calls == (
        ["start", "stop"]
        if failure == "start"
        else ["start", "serving", "stop"]
    ) + (["close"] if owned else [])
