"""Entry points share context-mode and checkpoint policy implementations."""

import asyncio
from contextlib import nullcontext

import pytest

from self_context import gateway
from self_context.providers.checkpoint import SessionCheckpoint
from treeflow.proxy import app as legacy
from treeflow.proxy.checkpoint import SessionCheckpoint as SharedCheckpoint
from treeflow.proxy.ptypes import pick_mode


@pytest.mark.parametrize(
    ("model", "header", "default", "expected"),
    [
        ("model", None, "treeflow3", ("model", "treeflow3")),
        ("model", None, "invalid", ("model", "treeflow2")),
        ("model", " flat_xml ", "treeflow3", ("model", "flat_xml")),
        ("model+sla", "treeflow3", "flat_xml", ("model", "sla")),
        ("model+unknown", "sla", "treeflow3", ("model", "sla")),
        ("model", "invalid", "treeflow3", ("model", "treeflow3")),
        (
            "namespace+model+treeflow3",
            "sla",
            "flat_xml",
            ("namespace+model", "treeflow3"),
        ),
    ],
)
def test_both_entrypoints_resolve_modes_with_one_policy(
    monkeypatch, model, header, default, expected
):
    monkeypatch.setattr(legacy, "DEFAULT_MODE", default)
    assert gateway.pick_mode is pick_mode
    assert pick_mode(model, header, default) == expected
    assert legacy._pick_mode(model, header) == expected


def test_checkpoint_ownership_policy_has_one_implementation():
    assert SessionCheckpoint is SharedCheckpoint
    assert legacy.SessionCheckpoint is SharedCheckpoint


@pytest.mark.parametrize("failure", [None, "start", "stop"])
def test_legacy_lifespan_closes_upstream_when_checkpoint_fails(
    monkeypatch, failure
):
    calls = []
    store = object()

    class Checkpoint:

        def __init__(self, actual_store, bindings, path):
            assert actual_store is store
            assert bindings == {}
            assert path == "run-owned-checkpoint"

        async def start(self):
            calls.append("start")
            if failure == "start":
                raise RuntimeError("start")

        async def stop(self):
            calls.append("stop")
            if failure == "stop":
                raise RuntimeError("stop")

    class Upstream:

        async def aclose(self):
            calls.append("close")

    async def exercise():
        async with legacy._lifespan(legacy.app):
            calls.append("serving")

    monkeypatch.setattr(legacy, "STORE", store)
    monkeypatch.setattr(legacy, "_SESS_FILE", "run-owned-checkpoint")
    monkeypatch.setattr(legacy, "SessionCheckpoint", Checkpoint)
    monkeypatch.setattr(legacy, "UPSTREAM", Upstream())
    expected = (
        pytest.raises(RuntimeError, match=failure) if failure else nullcontext()
    )
    with expected:
        asyncio.run(exercise())
    assert calls == (
        ["start", "stop", "close"]
        if failure == "start"
        else ["start", "serving", "stop", "close"]
    )
