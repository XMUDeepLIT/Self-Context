"""Named method policies shared by the experiment and gateway launchers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from self_context.engine.proxy.settings import ContextProfile, ContextSettings

_GATEWAY_ENVIRONMENT = {
    "SELF_CONTEXT_UPSTREAM",
    "SELF_CONTEXT_UPSTREAM_MODEL",
    "SELF_CONTEXT_UPSTREAM_KEY",
    "SELF_CONTEXT_UPSTREAM_TIMEOUT",
    "SELF_CONTEXT_UPSTREAM_EXTRA",
    "SELF_CONTEXT_MODE",
    "SELF_CONTEXT_BUDGET",
    "SELF_CONTEXT_TRACE",
    "SELF_CONTEXT_AUDIT_DIR",
    "SELF_CONTEXT_SESSION_FILE",
    "SELF_CONTEXT_SESSION_SNAPSHOT_INTERVAL",
}


def clean_launch_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Remove inherited engine policy without dropping baseline resources.

    The public package and baseline resource settings share a prefix with the
    engine. Remove the typed policy keys rather than the entire prefix, so
    tokenizer roots, runtime interpreters and supplied source paths survive.
    """
    policy_keys = set(ContextSettings().to_environment()) | _GATEWAY_ENVIRONMENT
    return {
        key: value
        for key, value in environ.items()
        if key not in policy_keys and not key.startswith("REACT_")
    }


@dataclass(frozen=True)
class MethodProfile:
    """Context policy and actor limits for one supported experiment method.

    These settings describe algorithm behavior. Credentials, resource paths, and
    provider transport options belong to the launch site instead.
    """

    mode: str
    context_profile: ContextProfile = ContextProfile.NONE
    request_timeout: int | None = None
    maximum_context_windows: int | None = None

    def context_settings(self) -> ContextSettings:
        """Return a fresh immutable context policy for this method."""
        return ContextSettings.for_profile(self.context_profile)

    def subprocess_environment(
        self, *, include_actor_timeouts: bool = True
    ) -> dict[str, str]:
        """Serialize method policy for a child process."""
        defaults = ContextSettings().to_environment()
        environment = {
            name: value
            for name, value in self.context_settings().to_environment().items()
            if value != defaults.get(name)
        }
        # Always replace an inherited profile, including for Vanilla Harness.
        environment["SELF_CONTEXT_PROFILE"] = self.context_profile.value
        if include_actor_timeouts and self.request_timeout is not None:
            timeout = str(self.request_timeout)
            environment.update(
                REACT_RTO_INIT=timeout,
                REACT_RTO_MIN=timeout,
                REACT_RTO_MAX=timeout,
                SELF_CONTEXT_UPSTREAM_TIMEOUT=timeout,
            )
        return environment


METHOD_PROFILES = {
    "self-context": MethodProfile(
        "self_context", ContextProfile.SELF_CONTEXT, 21600, 64
    ),
    "graph-only": MethodProfile(
        "self_context", ContextProfile.GRAPH_ONLY, 21600, 64
    ),
    "fold-only": MethodProfile(
        "self_context", ContextProfile.FOLD_ONLY, 21600, 64
    ),
    "flat-xml": MethodProfile("flat_xml", ContextProfile.FLAT_XML),
    "vanilla": MethodProfile("passthrough"),
    "sla": MethodProfile("sla"),
    "acm": MethodProfile("self_context"),
    "spell": MethodProfile("self_context"),
    "clm": MethodProfile("self_context"),
    "context-folding": MethodProfile("self_context"),
    "self-compacting": MethodProfile("self_context"),
    "mem1": MethodProfile("self_context"),
}


def method_profile(method: str) -> MethodProfile:
    """Resolve a method name, rejecting unsupported launch configurations.

    Args:
        method: Public method name used by the experiment matrix.

    Returns:
        The method's immutable policy.

    Raises:
        ValueError: If the method has no supported policy.
    """
    try:
        return METHOD_PROFILES[method]
    except KeyError:
        raise ValueError(f"Unsupported experiment method: {method}") from None
