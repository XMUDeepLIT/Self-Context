"""Request-local policy conversion and native operation behavior."""

import asyncio
from dataclasses import replace

import pytest

from self_context.engine.graph import Graph
from self_context.engine.proxy import (
    delivery,
    native,
    native_limits,
    native_ops,
)
from self_context.engine.proxy.session import Session
from self_context.engine.proxy.settings import (
    ContextProfile,
    ContextSettings,
    DeliverySettings,
    NodeGuidance,
    RuntimeSettings,
    current_settings,
    use_settings,
)


def test_native_defaults_do_not_enable_self_context():
    settings = ContextSettings.from_environment({})
    assert settings == ContextSettings()
    assert not settings.self_managed_context
    assert not settings.self_context_checkpoints
    assert settings.delivery.enabled
    assert settings.delivery.retries == 2


@pytest.mark.parametrize(
    "profile,graph_enabled,folding_enabled",
    [
        (ContextProfile.SELF_CONTEXT, True, True),
        (ContextProfile.GRAPH_ONLY, True, False),
        (ContextProfile.FOLD_ONLY, False, True),
    ],
)
def test_release_profiles(profile, graph_enabled, folding_enabled):
    settings = ContextSettings.for_profile(profile)
    assert settings.self_managed_context
    assert settings.event_checkpoints
    assert settings.self_context_checkpoints
    assert settings.block_self_context_repeats
    assert not settings.repeat_earlier_actions
    assert settings.graph_enabled == graph_enabled
    assert settings.folding_enabled == folding_enabled
    assert (
        ContextSettings.from_environment(settings.to_environment()) == settings
    )


@pytest.mark.parametrize(
    "key,field",
    [
        ("SELF_CONTEXT_CHECKPOINTS", "self_context_checkpoints"),
        ("SELF_CONTEXT_BLOCK_REPEATS", "block_self_context_repeats"),
        ("SELF_CONTEXT_REDIRECT_STALLED", "redirect_stalled_actions"),
        ("SELF_CONTEXT_CONCISE_NODES", "concise_nodes"),
        ("SELF_CONTEXT_RETAIN_DISPROVED_NODES", "retain_disproved_nodes"),
        ("SELF_CONTEXT_FREE_REVIEW", "free_checkpoint_review"),
        ("SELF_CONTEXT_VERIFY_TERMINAL", "verify_terminal_actions"),
    ],
)
def test_semantic_protocol_options_roundtrip_explicit_false(key, field):
    for value in ("0", "1"):
        settings = ContextSettings.from_environment(
            {"SELF_CONTEXT_PROFILE": "self_context", key: value}
        )
        assert getattr(settings, field) == (value == "1")
        assert (
            ContextSettings.from_environment(settings.to_environment())
            == settings
        )


def test_environment_conversion_is_explicit_and_does_not_mutate(monkeypatch):
    environment = {"SELF_CONTEXT_SELF": "1", "SELF_CONTEXT_OUT_BUDGET": "900"}
    before = environment.copy()
    settings = ContextSettings.from_environment(environment)
    assert environment == before
    with use_settings(settings):
        monkeypatch.setenv("SELF_CONTEXT_SELF", "0")
        monkeypatch.setenv("SELF_CONTEXT_OUT_BUDGET", "1")
        assert native.self_mode()
        assert native.out_budget() == 900


def test_nested_scopes_restore_after_exception():
    initial = current_settings()
    main = ContextSettings.for_profile(ContextProfile.SELF_CONTEXT)
    with use_settings(main):
        with (
            pytest.raises(ValueError, match="scope failure"),
            use_settings(ContextSettings()),
        ):
            assert not native.self_mode()
            raise ValueError("scope failure")
        assert current_settings() is main
    assert current_settings() is initial


def test_concurrent_tasks_keep_distinct_policies():
    async def worker(profile):
        settings = ContextSettings.for_profile(profile)
        with use_settings(settings):
            await asyncio.sleep(0)
            return current_settings(), native.protocol_text()

    async def run():
        return await asyncio.gather(
            worker(ContextProfile.GRAPH_ONLY),
            worker(ContextProfile.FOLD_ONLY),
        )

    graph, fold = asyncio.run(run())
    assert graph[0].profile == ContextProfile.GRAPH_ONLY
    assert fold[0].profile == ContextProfile.FOLD_ONLY
    assert "--- WORKING GRAPH ---" in graph[1]
    assert "--- CONVERSATION MANAGEMENT ---" in fold[1]
    assert '<node op="fold"' not in graph[1]
    assert "No working graph is maintained." in fold[1]


def test_guidance_and_removal_policies_are_semantic():
    settings = replace(
        ContextSettings(),
        node_guidance=NodeGuidance.OPTIONAL_FACTS,
        retain_disproved_nodes=True,
    )
    operation = {"op": "remove", "id": "h1"}
    with use_settings(settings):
        assert native.protocol_text().startswith(native.OPTIONAL_FACTS_PROTOCOL)
        assert native.no_delete([operation]) == [
            {"op": "edit", "id": "h1", "status": "dead"}
        ]
    assert operation == {"op": "remove", "id": "h1"}


@pytest.mark.parametrize(
    "profile,expected_graph,expected_folded",
    [
        (ContextProfile.SELF_CONTEXT, True, {3}),
        (ContextProfile.GRAPH_ONLY, True, set()),
        (ContextProfile.FOLD_ONLY, False, {3}),
    ],
)
def test_native_operation_gates(profile, expected_graph, expected_folded):
    session = Session("policy-test", "self_context", Graph(), 0.0, 0.0)
    operations = native.parse_graph_ops(
        '<graph><node op="add" id="f1" type="finding">evidence</node>'
        '<node op="fold" turns="3">result note</node></graph>'
    )
    with use_settings(ContextSettings.for_profile(profile)):
        graph_operations = native_ops._take_folds(session, operations)
    assert bool(graph_operations) == expected_graph
    assert session.folded == expected_folded
    if expected_folded:
        assert session.fold_notes[3] == "result note"
    else:
        assert session.fold_notes == {}


def test_fold_only_native_context_has_no_graph_state():
    graph = Graph()
    graph.apply([{"op": "add", "id": "private", "content": "hidden graph"}], 1)
    with use_settings(ContextSettings.for_profile(ContextProfile.FOLD_ONLY)):
        messages, dropped = native.build_native(
            [{"role": "user", "content": "solve the task"}], graph, 10000, []
        )
    assert dropped == 0
    assert "hidden graph" not in str(messages)
    assert "Current working graph:" not in str(messages)
    assert "fold or unfold operations" in messages[-1]["content"]


def test_token_and_window_options_are_scoped(monkeypatch):
    monkeypatch.setattr(native_limits, "_WINDOW", 111)
    settings = ContextSettings(
        runtime=RuntimeSettings(model_window=4096, output_token_budget=2048),
        delivery=DeliverySettings(enabled=False, retries=3),
    )
    with use_settings(settings):
        assert native_limits._model_window() == 4096
        assert native.out_budget() == 2048
        assert not delivery._guard_on()
        assert delivery._guard_tries() == 3
    with use_settings(ContextSettings()):
        assert native_limits._model_window() == 111


def test_bad_profile_and_invalid_runtime_integer_are_rejected():
    with pytest.raises(ValueError):
        ContextSettings.from_environment({"SELF_CONTEXT_PROFILE": "unknown"})
    with pytest.raises(ValueError):
        ContextSettings.from_environment({"SELF_CONTEXT_WINDOW": "many"})
    assert (
        ContextSettings.from_environment(
            {"SELF_CONTEXT_OUT_BUDGET": "unspecified"}
        ).runtime.output_token_budget
        == 0
    )


@pytest.mark.parametrize(
    "environment,path,expected",
    [
        ({"SELF_CONTEXT_DELIVERY_GUARD": "0"}, "delivery.enabled", False),
        ({"SELF_CONTEXT_DELIVERY_RETRIES": "4"}, "delivery.retries", 4),
        (
            {"SELF_CONTEXT_UPSTREAM_MAX": "8192"},
            "delivery.upstream_max_tokens",
            8192,
        ),
        (
            {"SELF_CONTEXT_NO_ACTION_MAX_CHARS": "180"},
            "delivery.no_action_max_chars",
            180,
        ),
        (
            {"SELF_CONTEXT_TOKENIZER": "/tokenizer"},
            "delivery.tokenizer_path",
            "/tokenizer",
        ),
        (
            {"SELF_CONTEXT_REQUIRE_TOOL_CALL": "1"},
            "delivery.require_tool_call",
            True,
        ),
        ({"SELF_CONTEXT_WINDOW": "32768"}, "runtime.model_window", 32768),
        (
            {"SELF_CONTEXT_OUT_BUDGET": "12000"},
            "runtime.output_token_budget",
            12000,
        ),
        (
            {"SELF_CONTEXT_UPSTREAM_URL": "https://actor/v1"},
            "runtime.upstream_url",
            "https://actor/v1",
        ),
        (
            {"SELF_CONTEXT_UPSTREAM_PRIORITY": "low"},
            "runtime.upstream_priority",
            "low",
        ),
        ({"SELF_CONTEXT_UPSTREAM_RETRIES": "9"}, "runtime.upstream_retries", 9),
        (
            {"SELF_CONTEXT_TRACE_FULL": "/trace.gz"},
            "runtime.full_trace_path",
            "/trace.gz",
        ),
        ({"SLA_BASELINE_DIR": "/sla"}, "runtime.baseline_directory", "/sla"),
        (
            {"SELF_CONTEXT_FORMAT_PATTERNS": "first||||second"},
            "runtime.format_patterns",
            ("first", "second"),
        ),
        ({"REACT_OUT_BUDGET": "20000"}, "react.output_token_budget", 20000),
        ({"REACT_THINKING": "1"}, "react.thinking", True),
        ({"REACT_RTO_INIT": "612.5"}, "react.initial_timeout", 612.5),
        ({"REACT_RTO_MIN": "300"}, "react.minimum_timeout", 300.0),
        ({"REACT_RTO_MAX": "2400"}, "react.maximum_timeout", 2400.0),
        ({"REACT_MAX_ATTEMPTS": "2"}, "react.max_attempts", 2),
        ({"REACT_INITIAL_WINDOW": "5"}, "react.initial_concurrency", 5.0),
        ({"SELF_CONTEXT_LEADS": "1"}, "follow_source_leads", True),
        ({"SELF_CONTEXT_FOLD_NOTE": "1"}, "fold_summary_notes", True),
        ({"SELF_CONTEXT_NO_FINISH_HINT": "1"}, "omit_finish_hint", True),
        ({"SELF_CONTEXT_SHED_WARN": "1"}, "warn_before_shedding", True),
        ({"SELF_CONTEXT_OUT_FACT": "1"}, "report_output_usage", True),
        ({"SELF_CONTEXT_REPEAT_EARLIER": "1"}, "repeat_earlier_actions", True),
    ],
)
def test_all_runtime_fields_convert_and_roundtrip(environment, path, expected):
    settings = ContextSettings.from_environment(environment)
    value = settings
    for field in path.split("."):
        value = getattr(value, field)
    assert value == expected
    assert (
        ContextSettings.from_environment(settings.to_environment()) == settings
    )


@pytest.mark.parametrize(
    "key",
    [
        "SELF_CONTEXT_WINDOW",
        "SELF_CONTEXT_DELIVERY_RETRIES",
        "SELF_CONTEXT_UPSTREAM_MAX",
        "SELF_CONTEXT_NO_ACTION_MAX_CHARS",
        "SELF_CONTEXT_UPSTREAM_RETRIES",
        "REACT_OUT_BUDGET",
        "REACT_MAX_ATTEMPTS",
        "REACT_RTO_INIT",
        "REACT_RTO_MIN",
        "REACT_RTO_MAX",
        "REACT_INITIAL_WINDOW",
    ],
)
def test_invalid_runtime_numbers_report_configuration_error(key):
    with pytest.raises(ValueError):
        ContextSettings.from_environment({key: "not-a-number"})


def test_semantic_flags_preserve_exact_boolean_and_terminal_name_rules():
    settings = ContextSettings.from_environment(
        {
            "SELF_CONTEXT_SELF": "true",
            "SELF_CONTEXT_NODE_GUIDANCE": "optional_facts",
            "SELF_CONTEXT_TERMINAL_ACTIONS": " Finish , ,SUBMIT, finish ",
        }
    )
    assert not settings.self_managed_context
    assert settings.node_guidance == NodeGuidance.OPTIONAL_FACTS
    assert settings.terminal_actions == frozenset({"finish", "submit"})
    with use_settings(settings):
        assert native.protocol_text().startswith(native.OPTIONAL_FACTS_PROTOCOL)


def test_semantic_options_roundtrip_independently_of_legacy_grouping():
    settings = replace(
        ContextSettings.for_profile(ContextProfile.SELF_CONTEXT),
        self_context_checkpoints=True,
        block_self_context_repeats=False,
        redirect_stalled_actions=True,
        concise_nodes=False,
        retain_disproved_nodes=False,
    )
    assert (
        ContextSettings.from_environment(settings.to_environment()) == settings
    )


@pytest.mark.parametrize(
    "name,profile",
    [
        ("Main", ContextProfile.SELF_CONTEXT),
        ("selfcontext", ContextProfile.SELF_CONTEXT),
        ("GraphOnly", ContextProfile.GRAPH_ONLY),
        ("fold-only", ContextProfile.FOLD_ONLY),
        ("flatxml", ContextProfile.FLAT_XML),
        ("vanilla", ContextProfile.NONE),
    ],
)
def test_profile_names_have_readable_boundary_aliases(name, profile):
    assert ContextSettings.for_profile(name).profile == profile


@pytest.mark.parametrize(
    "key",
    [
        "SELF_CONTEXT_DELIVERY_RETRIES",
        "SELF_CONTEXT_UPSTREAM_MAX",
        "SELF_CONTEXT_NO_ACTION_MAX_CHARS",
        "SELF_CONTEXT_UPSTREAM_RETRIES",
        "REACT_MAX_ATTEMPTS",
        "REACT_RTO_INIT",
        "REACT_RTO_MIN",
        "REACT_RTO_MAX",
        "REACT_INITIAL_WINDOW",
    ],
)
def test_empty_required_numeric_options_remain_invalid(key):
    with pytest.raises(ValueError):
        ContextSettings.from_environment({key: ""})


def test_empty_optional_budgets_remain_disabled():
    settings = ContextSettings.from_environment(
        {
            "SELF_CONTEXT_WINDOW": "",
            "SELF_CONTEXT_OUT_BUDGET": "",
            "REACT_OUT_BUDGET": "",
        }
    )
    assert settings.runtime.model_window == 0
    assert settings.runtime.output_token_budget == 0
    assert settings.react.output_token_budget == 0


def test_legacy_numeric_values_are_not_silently_clamped():
    settings = ContextSettings.from_environment(
        {
            "SELF_CONTEXT_DELIVERY_RETRIES": "-1",
            "SELF_CONTEXT_WINDOW": "-4",
            "SELF_CONTEXT_OUT_BUDGET": "-2",
            "REACT_OUT_BUDGET": "-3",
        }
    )
    assert settings.delivery.retries == -1
    assert settings.runtime.model_window == -4
    assert settings.runtime.output_token_budget == -2
    assert settings.react.output_token_budget == -3


def test_injected_tokenizer_counts_and_caps_without_a_model(monkeypatch):
    class CharacterTokenizer:

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return list(text)

        def decode(self, tokens):
            return "".join(tokens)

    monkeypatch.setattr(delivery, "_TOK", [CharacterTokenizer()])
    with use_settings(ContextSettings()):
        assert delivery._deliverable_tokens("abcd", None) == 4
        assert delivery.cap_delivery("abcd", None, 2) == ("ab", [], True)


def test_tokenizer_cache_is_keyed_by_request_configuration(monkeypatch):
    class FixedTokenizer:

        def __init__(self, count):
            self.count = count

        def encode(self, _text, *, add_special_tokens):
            assert not add_special_tokens
            return [0] * self.count

    monkeypatch.setattr(delivery, "_TOK", [None])
    monkeypatch.setattr(delivery, "_TOK_STARTED", True)
    monkeypatch.setattr(
        delivery,
        "_TOKENIZERS",
        {
            "first": FixedTokenizer(3),
            "second": FixedTokenizer(7),
        },
    )
    first = ContextSettings(delivery=DeliverySettings(tokenizer_path="first"))
    second = ContextSettings(delivery=DeliverySettings(tokenizer_path="second"))
    with use_settings(first):
        assert delivery._deliverable_tokens("same text", None) == 3
        with use_settings(second):
            assert delivery._deliverable_tokens("same text", None) == 7
        assert delivery._deliverable_tokens("same text", None) == 3


def test_example_filter_uses_evaluated_templates_and_profile_local_cache(
    monkeypatch,
):
    monkeypatch.setattr(native_ops, "_EXAMPLE_SIGS", {})
    fold_example = native.parse_graph_ops(
        '<graph><node op="fold" turns="3,5">one-line note about these results'
        "</node></graph>"
    )[0]
    note_example = native.parse_graph_ops(
        "<graph>" + native.FOLD_NOTE_RULE + "</graph>"
    )[0]
    with use_settings(ContextSettings.for_profile(ContextProfile.SELF_CONTEXT)):
        assert native_ops._op_sig(note_example) in native_ops._example_sigs()
        assert (
            native_ops._op_sig(fold_example) not in native_ops._example_sigs()
        )
    with use_settings(ContextSettings.for_profile(ContextProfile.FOLD_ONLY)):
        assert native_ops._op_sig(fold_example) in native_ops._example_sigs()
    with use_settings(ContextSettings.for_profile(ContextProfile.SELF_CONTEXT)):
        assert (
            native_ops._op_sig(fold_example) not in native_ops._example_sigs()
        )
