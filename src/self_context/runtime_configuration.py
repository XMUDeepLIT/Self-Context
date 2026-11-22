"""Named method policies shared by the experiment and gateway launchers."""

from __future__ import annotations

from dataclasses import dataclass

from treeflow.proxy.settings import ContextProfile, ContextSettings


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
                TREEFLOW_UPSTREAM_TIMEOUT=timeout,
            )
        return environment


METHOD_PROFILES = {
    "self-context": MethodProfile(
        "treeflow3", ContextProfile.SELF_CONTEXT, 21600, 64
    ),
    "graph-only": MethodProfile(
        "treeflow3", ContextProfile.GRAPH_ONLY, 21600, 64
    ),
    "fold-only": MethodProfile(
        "treeflow3", ContextProfile.FOLD_ONLY, 21600, 64
    ),
    "flat-xml": MethodProfile("flat_xml", ContextProfile.FLAT_XML),
    "vanilla": MethodProfile("passthrough"),
    "sla": MethodProfile("sla"),
    "acm": MethodProfile("treeflow3"),
    "spell": MethodProfile("treeflow3"),
    "clm": MethodProfile("treeflow3"),
    "context-folding": MethodProfile("treeflow3"),
    "self-compacting": MethodProfile("treeflow3"),
    "mem1": MethodProfile("treeflow3"),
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
