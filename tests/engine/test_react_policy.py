"""The four ablation client differences are explicit, independent policy."""

from dataclasses import replace

import pytest

from self_context.engine.proxy import react_client
from self_context.engine.proxy.settings import (
    ContextProfile,
    ContextSettings,
    use_settings,
)


@pytest.mark.parametrize("profile", list(ContextProfile))
def test_four_client_switches_are_selected_only_for_ablations(profile):
    settings = ContextSettings.for_profile(profile)
    enabled = profile in {ContextProfile.GRAPH_ONLY, ContextProfile.FOLD_ONLY}
    assert settings.react.process_session_ids == enabled
    assert settings.react.retry_upstream_errors == enabled
    assert settings.react.honor_initial_concurrency == enabled
    assert settings.react.resume_success_wins == enabled
    assert (
        ContextSettings.from_environment(settings.to_environment()) == settings
    )


@pytest.mark.parametrize(
    "profile",
    [
        ContextProfile.SELF_CONTEXT,
        ContextProfile.GRAPH_ONLY,
        ContextProfile.FOLD_ONLY,
    ],
)
def test_client_episode_ids_include_process_id_only_for_ablations(profile):
    settings = ContextSettings.for_profile(profile)
    with use_settings(settings):
        key = react_client.episode_key("m", "task")
        assert key == (
            f"m:task:{react_client.RUN_ID}"
            if settings.react.process_session_ids
            else "m:task"
        )
        assert react_client.episode_key("m", "task", 2) == key + ":retry2"
        assert react_client.episode_key("m", "task") == key


@pytest.mark.parametrize(
    "profile",
    [
        ContextProfile.SELF_CONTEXT,
        ContextProfile.GRAPH_ONLY,
        ContextProfile.FOLD_ONLY,
    ],
)
def test_upstream_error_gap_and_resume_conflict_policy(profile):
    settings = ContextSettings.for_profile(profile)
    with use_settings(settings):
        assert (
            "upstream_error" in react_client.resume_gaps()
        ) == settings.react.retry_upstream_errors
        done = set()
        react_client.update_completed_task_ids(
            done, {"task_id": "a", "arm": "other"}, "arm"
        )
        assert not done
        react_client.update_completed_task_ids(
            done, {"task_id": "a", "arm": "arm"}, "arm"
        )
        react_client.update_completed_task_ids(
            done, {"task_id": "a", "arm": "arm", "error": "abnormal"}, "arm"
        )
        assert ("a" in done) == settings.react.resume_success_wins
        react_client.update_completed_task_ids(
            done,
            {"task_id": "b", "arm": "arm", "error": "upstream_error"},
            "arm",
        )
        assert ("b" in done) != settings.react.retry_upstream_errors
        react_client.update_completed_task_ids(
            done, {"task_id": "a", "arm": "arm"}, "arm"
        )
        assert "a" in done


@pytest.mark.parametrize(
    "profile",
    [
        ContextProfile.SELF_CONTEXT,
        ContextProfile.GRAPH_ONLY,
        ContextProfile.FOLD_ONLY,
    ],
)
@pytest.mark.parametrize("maximum,expected", [(0, 7.0), (3, 3.0)])
def test_initial_concurrency_is_honored_and_capped_only_for_ablations(
    profile, maximum, expected
):
    settings = ContextSettings.for_profile(profile)
    settings = replace(
        settings, react=replace(settings.react, initial_concurrency=7)
    )
    with use_settings(settings):
        window = react_client.Window(maximum)
        assert window.cwnd == (
            expected if settings.react.honor_initial_concurrency else 1.0
        )


def test_explicit_false_react_switches_roundtrip_on_ablation_profile():
    settings = ContextSettings.for_profile(ContextProfile.GRAPH_ONLY)
    react = replace(
        settings.react,
        process_session_ids=False,
        retry_upstream_errors=False,
        honor_initial_concurrency=False,
        resume_success_wins=False,
    )
    settings = replace(settings, react=react)
    assert (
        ContextSettings.from_environment(settings.to_environment()) == settings
    )
