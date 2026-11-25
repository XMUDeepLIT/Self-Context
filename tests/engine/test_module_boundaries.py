"""Exercise physical ownership rather than facade monkeypatch forwarding."""

import asyncio
from dataclasses import replace

from self_context.engine.graph import Graph
from self_context.engine.proxy import (
    delivery,
    native,
    native_context,
    native_history,
    native_limits,
    native_ops,
    native_parser,
    native_protocol,
    pipeline,
    sla_turn,
    turn_record,
)
from self_context.engine.proxy.adapters import parse_openai_request
from self_context.engine.proxy.record import Recorder
from self_context.engine.proxy.session import SessionStore
from self_context.engine.proxy.settings import (
    ContextSettings,
    NodeGuidance,
    use_settings,
)
from self_context.engine.proxy.upstream import MockUpstream


def test_native_facade_exports_real_implementation_functions():
    assert native.build_native is native_context.build_native
    assert native.parse_graph_ops is native_parser.parse_graph_ops
    assert native.restore_originals is native_history.restore_originals
    assert pipeline._full_record is turn_record._full_record
    assert sla_turn._sla_turn.__module__ == "self_context.engine.proxy.sla_turn"


def test_private_guidance_helpers_read_the_scoped_semantic_policy():
    for guidance in NodeGuidance:
        for enabled in (False, True):
            settings = replace(
                ContextSettings(),
                node_guidance=guidance,
                redirect_stalled_actions=enabled,
                verify_terminal_actions=enabled,
            )
            with use_settings(settings):
                assert native_protocol._optional_fact_guidance() == (
                    guidance == NodeGuidance.OPTIONAL_FACTS
                )
                assert native_protocol._required_fact_guidance() == (
                    guidance == NodeGuidance.REQUIRED_FACTS
                )
                assert native_protocol._redirect_stalled_actions() == enabled
                assert native_protocol._verify_terminal_actions() == enabled
                assert (
                    native._optional_fact_guidance
                    is native_protocol._optional_fact_guidance
                )


def test_dispatcher_uses_model_window_owner(monkeypatch, tmp_path):
    monkeypatch.setattr(native_limits, "_WINDOW", 12345)
    settings = ContextSettings.for_profile("self_context")
    settings = replace(
        settings, delivery=replace(settings.delivery, enabled=False)
    )
    req = parse_openai_request(
        {"model": "mock", "messages": [{"role": "user", "content": "task"}]}
    )
    req.mode = "self_context"
    store = SessionStore()
    upstream = MockUpstream()
    with use_settings(settings):
        assert native_limits._model_window() == 12345
        result = asyncio.run(
            pipeline.run_turn(
                req, store, upstream, Recorder(str(tmp_path / "trace.jsonl")), 0
            )
        )
    assert result.mode == "self_context"
    assert result.graph_stats["n_nodes"] == 1
    assert len(result.upstream_raws) == 1
    assert not store.active_sessions()[0].in_flight


def test_history_and_graph_operation_owners_keep_order_and_notes():
    operations = native_parser.parse_graph_ops(
        '<graph><node op="add" id="a">fact</node></graph><graph><node op="fold" turns="2">short note</node><node op="unfold" turns="3"/></graph>'
    )
    graph_ops, fold, unfold = native_history.split_folds(operations)
    assert [op["id"] for op in graph_ops] == ["a"]
    assert fold == {2} and unfold == {3}
    assert native_history.fold_notes(operations) == {2: "short note"}
    assert (
        native_ops._fresh_ops({native_ops._op_sig(graph_ops[0])}, operations)
        == operations[1:]
    )
    graph = Graph()
    assert graph.apply(graph_ops, 1) == []
    assert graph.nodes["a"].content == "fact"


def test_delivery_owner_repairs_and_caps_in_original_order(monkeypatch):
    class CharacterTokenizer:

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return list(text)

        def decode(self, tokens):
            return "".join(tokens)

    monkeypatch.setattr(delivery, "_TOK", [CharacterTokenizer()])
    assert (
        delivery.delivery_problem("length", "", [], 2, has_tools=True)
        == "length"
    )
    assert (
        delivery.delivery_problem("stop", "", [], 2, has_tools=True) == "empty"
    )
    assert (
        delivery.delivery_problem("stop", "<tool_call>", [], 2, has_tools=True)
        == "malformed"
    )
    with use_settings(ContextSettings()):
        assert delivery.cap_delivery("abcd", [], 2) == ("ab", [], True)
