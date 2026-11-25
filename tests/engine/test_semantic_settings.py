"""Settings expose semantic policy rather than numbered revision bundles."""

from self_context.engine.proxy.settings import ContextSettings, NodeGuidance


def test_environment_exports_have_no_numbered_revision_bundles():
    environment = ContextSettings().to_environment()
    assert not any(
        name.removeprefix("SELF_CONTEXT_").startswith("V")
        and name.removeprefix("SELF_CONTEXT_")[1:2].isdigit()
        for name in environment
    )


def test_unknown_environment_options_do_not_change_policy():
    assert (
        ContextSettings.from_environment({"SELF_CONTEXT_UNKNOWN_OPTION": "1"})
        == ContextSettings()
    )


def test_fact_guidance_uses_one_semantic_enum_and_roundtrips():
    for guidance in NodeGuidance:
        settings = ContextSettings.from_environment(
            {"SELF_CONTEXT_NODE_GUIDANCE": guidance.value}
        )
        assert settings.node_guidance == guidance
        assert (
            ContextSettings.from_environment(settings.to_environment())
            == settings
        )
