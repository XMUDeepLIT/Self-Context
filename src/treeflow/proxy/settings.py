"""Typed context policy and request-local runtime configuration.

Environment variables are a launch boundary, not mutable algorithm state.
Convert an environment once, then pass settings or scope calls with
``use_settings``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import StrEnum


class ContextProfile(StrEnum):
    """Logical experiment configurations, independent of protocol revisions."""

    NONE = "none"
    SELF_CONTEXT = "self_context"
    GRAPH_ONLY = "graph_only"
    FOLD_ONLY = "fold_only"
    FLAT_XML = "flat_xml"


class NodeGuidance(StrEnum):
    """Instruction families supported by the native graph protocol."""

    ORIGINAL = "original"
    OPTIONAL_FACTS = "optional_facts"
    REQUIRED_FACTS = "required_facts"


@dataclass(frozen=True)
class DeliverySettings:
    """Repair and token-counting policy for content delivered to a harness."""

    enabled: bool = True
    retries: int = 2
    upstream_max_tokens: int = 65536
    no_action_max_chars: int = 400
    tokenizer_path: str = ""
    require_tool_call: bool = False


@dataclass(frozen=True)
class RuntimeSettings:
    """Model limits, resource locations, and trace destinations."""

    model_window: int = 0
    output_token_budget: int = 0
    upstream_url: str = ""
    upstream_priority: str = ""
    upstream_retries: int = 6
    baseline_directory: str = ""
    full_trace_path: str = ""
    format_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReActSettings:
    """Budget and congestion policy for the standalone BrowseComp client."""

    output_token_budget: int = 0
    thinking: bool = False
    initial_timeout: float = 600.0
    minimum_timeout: float = 600.0
    maximum_timeout: float = 3600.0
    max_attempts: int = 3
    initial_concurrency: float = 1.0


@dataclass(frozen=True)
class ContextSettings:
    """Context-management behavior; defaults preserve the native vanilla policy.

    Use ``for_profile`` for a release experiment. In particular, constructing an
    empty settings object never enables Self-Context for a vanilla harness.
    Historical protocol revisions map to independent semantic options here.
    """

    profile: ContextProfile = ContextProfile.NONE
    node_guidance: NodeGuidance = NodeGuidance.ORIGINAL
    self_managed_context: bool = False
    event_checkpoints: bool = False
    self_context_checkpoints: bool = False
    block_self_context_repeats: bool = False
    repeat_earlier_actions: bool = False
    concise_nodes: bool = False
    retain_disproved_nodes: bool = False
    redirect_stalled_actions: bool = False
    free_checkpoint_review: bool = False
    verify_terminal_actions: bool = False
    follow_source_leads: bool = False
    folded_result_notes: bool = False
    omit_finish_hint: bool = False
    warn_before_shedding: bool = False
    report_output_usage: bool = False
    terminal_actions: frozenset[str] = frozenset(
        {"finish", "submit", "final_answer", "answer", "done"}
    )
    delivery: DeliverySettings = field(default_factory=DeliverySettings)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    react: ReActSettings = field(default_factory=ReActSettings)

    @property
    def graph_enabled(self) -> bool:
        """Whether native replies may update a working graph."""
        return self.profile != ContextProfile.FOLD_ONLY

    @property
    def folding_enabled(self) -> bool:
        """Whether native replies may fold or unfold conversation turns."""
        return self.profile != ContextProfile.GRAPH_ONLY

    @classmethod
    def for_profile(cls, profile: ContextProfile | str) -> ContextSettings:
        """Build an explicit main or ablation policy with release defaults."""
        aliases = {
            "main": ContextProfile.SELF_CONTEXT,
            "selfcontext": ContextProfile.SELF_CONTEXT,
            "graphonly": ContextProfile.GRAPH_ONLY,
            "foldonly": ContextProfile.FOLD_ONLY,
            "flatxml": ContextProfile.FLAT_XML,
            "vanilla": ContextProfile.NONE,
        }
        normalized = str(profile).lower().replace("-", "_")
        profile = aliases.get(normalized, normalized)
        profile = ContextProfile(profile)
        enabled = profile in {
            ContextProfile.SELF_CONTEXT,
            ContextProfile.GRAPH_ONLY,
            ContextProfile.FOLD_ONLY,
        }
        return cls(
            profile=profile,
            self_managed_context=enabled,
            event_checkpoints=enabled,
            self_context_checkpoints=enabled,
            block_self_context_repeats=enabled,
        )

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> ContextSettings:
        """Translate a legacy launch environment without mutating it.

        Missing options retain native defaults, or the explicitly selected
        ``SELF_CONTEXT_PROFILE`` defaults. Legacy flags remain independent so
        historical combinations continue to select their original behavior.

        Raises:
            ValueError: A profile name or integer runtime option is invalid.
        """
        profile = environ.get("SELF_CONTEXT_PROFILE", "none")
        ablation = environ.get("TREEFLOW_ABLATION", "")
        if ablation:
            profile = ablation
        settings = cls.for_profile(profile)
        delivery = settings.delivery
        runtime = settings.runtime
        react = settings.react

        def flag(name: str, default: bool = False) -> bool:
            return environ.get(name, "1" if default else "0") == "1"

        def integer(name: str, default: int) -> int:
            return int(environ.get(name, str(default)))

        def optional_integer(name: str) -> int:
            return int(environ.get(name, "0") or 0)

        guidance = settings.node_guidance
        if flag("TREEFLOW_V103"):
            guidance = NodeGuidance.OPTIONAL_FACTS
        elif flag("TREEFLOW_V104"):
            guidance = NodeGuidance.REQUIRED_FACTS
        stalled = flag("TREEFLOW_V106")
        try:
            output_budget = optional_integer("TREEFLOW_OUT_BUDGET")
        except ValueError:
            output_budget = (
                0  # Preserve the historical optional-budget fallback.
            )
        return replace(
            settings,
            node_guidance=guidance,
            self_managed_context=flag(
                "TREEFLOW_SELF", settings.self_managed_context
            ),
            event_checkpoints=flag(
                "TREEFLOW_EVENT_CKPT", settings.event_checkpoints
            ),
            self_context_checkpoints=flag(
                "SELF_CONTEXT_CHECKPOINTS",
                flag("TREEFLOW_V105", settings.self_context_checkpoints),
            ),
            block_self_context_repeats=flag(
                "SELF_CONTEXT_BLOCK_REPEATS",
                flag("TREEFLOW_V105", settings.block_self_context_repeats),
            ),
            repeat_earlier_actions=flag("TREEFLOW_REPEAT_EARLIER"),
            concise_nodes=flag(
                "SELF_CONTEXT_CONCISE_NODES", stalled or flag("TREEFLOW_V107")
            ),
            retain_disproved_nodes=flag(
                "SELF_CONTEXT_RETAIN_DISPROVED_NODES",
                stalled or flag("TREEFLOW_V107_NODEL"),
            ),
            redirect_stalled_actions=stalled,
            free_checkpoint_review=flag("TREEFLOW_V107_FREE"),
            verify_terminal_actions=flag("TREEFLOW_V106C"),
            follow_source_leads=flag("TREEFLOW_LEADS"),
            folded_result_notes=flag("TREEFLOW_FOLD_NOTE"),
            omit_finish_hint=flag("TREEFLOW_NO_FINISH_HINT"),
            warn_before_shedding=flag("TREEFLOW_SHED_WARN"),
            report_output_usage=flag("TREEFLOW_OUT_FACT"),
            terminal_actions=frozenset(
                name.strip().lower()
                for name in environ.get(
                    "TREEFLOW_TERMINAL_ACTIONS",
                    ",".join(sorted(settings.terminal_actions)),
                ).split(",")
                if name.strip()
            ),
            react=ReActSettings(
                output_token_budget=optional_integer("REACT_OUT_BUDGET"),
                thinking=flag("REACT_THINKING"),
                initial_timeout=float(
                    environ.get("REACT_RTO_INIT", str(react.initial_timeout))
                ),
                minimum_timeout=float(
                    environ.get("REACT_RTO_MIN", str(react.minimum_timeout))
                ),
                maximum_timeout=float(
                    environ.get("REACT_RTO_MAX", str(react.maximum_timeout))
                ),
                max_attempts=integer("REACT_MAX_ATTEMPTS", react.max_attempts),
                initial_concurrency=float(
                    environ.get(
                        "REACT_INITIAL_WINDOW", str(react.initial_concurrency)
                    )
                ),
            ),
            delivery=DeliverySettings(
                enabled=flag("TREEFLOW_DELIVERY_GUARD", delivery.enabled),
                retries=integer("TREEFLOW_DELIVERY_RETRIES", delivery.retries),
                upstream_max_tokens=integer(
                    "TREEFLOW_UPSTREAM_MAX", delivery.upstream_max_tokens
                ),
                no_action_max_chars=integer(
                    "TREEFLOW_NO_ACTION_MAX_CHARS", delivery.no_action_max_chars
                ),
                tokenizer_path=environ.get(
                    "TREEFLOW_TOKENIZER", delivery.tokenizer_path
                ),
                require_tool_call=flag("TREEFLOW_REQUIRE_TOOL_CALL"),
            ),
            runtime=RuntimeSettings(
                model_window=optional_integer("TREEFLOW_WINDOW"),
                output_token_budget=output_budget,
                upstream_url=environ.get("TREEFLOW_UPSTREAM_URL", ""),
                upstream_priority=environ.get("TREEFLOW_UPSTREAM_PRIORITY", ""),
                upstream_retries=integer(
                    "TREEFLOW_UPSTREAM_RETRIES", runtime.upstream_retries
                ),
                baseline_directory=environ.get("SLA_BASELINE_DIR", ""),
                full_trace_path=environ.get("TREEFLOW_TRACE_FULL", ""),
                format_patterns=tuple(
                    pattern
                    for pattern in environ.get(
                        "TREEFLOW_FORMAT_PATTERNS", ""
                    ).split("||")
                    if pattern
                ),
            ),
        )

    def to_environment(self) -> dict[str, str]:
        """Return subprocess launch overrides without touching process state."""
        flags = {
            "TREEFLOW_SELF": self.self_managed_context,
            "TREEFLOW_EVENT_CKPT": self.event_checkpoints,
            "TREEFLOW_V105": self.self_context_checkpoints,
            "SELF_CONTEXT_CHECKPOINTS": self.self_context_checkpoints,
            "SELF_CONTEXT_BLOCK_REPEATS": self.block_self_context_repeats,
            "TREEFLOW_REPEAT_EARLIER": self.repeat_earlier_actions,
            "TREEFLOW_V103": self.node_guidance == NodeGuidance.OPTIONAL_FACTS,
            "TREEFLOW_V104": self.node_guidance == NodeGuidance.REQUIRED_FACTS,
            "TREEFLOW_V106": self.redirect_stalled_actions,
            "TREEFLOW_V107": self.concise_nodes,
            "SELF_CONTEXT_CONCISE_NODES": self.concise_nodes,
            "SELF_CONTEXT_RETAIN_DISPROVED_NODES": self.retain_disproved_nodes,
            "TREEFLOW_V107_NODEL": self.retain_disproved_nodes,
            "TREEFLOW_V107_FREE": self.free_checkpoint_review,
            "TREEFLOW_V106C": self.verify_terminal_actions,
            "TREEFLOW_LEADS": self.follow_source_leads,
            "TREEFLOW_FOLD_NOTE": self.folded_result_notes,
            "TREEFLOW_NO_FINISH_HINT": self.omit_finish_hint,
            "TREEFLOW_SHED_WARN": self.warn_before_shedding,
            "TREEFLOW_OUT_FACT": self.report_output_usage,
            "TREEFLOW_DELIVERY_GUARD": self.delivery.enabled,
            "TREEFLOW_REQUIRE_TOOL_CALL": self.delivery.require_tool_call,
        }
        return {
            **{key: "1" if value else "0" for key, value in flags.items()},
            "SELF_CONTEXT_PROFILE": self.profile.value,
            "TREEFLOW_ABLATION": self.profile.value
            if self.profile
            in {ContextProfile.GRAPH_ONLY, ContextProfile.FOLD_ONLY}
            else "",
            "TREEFLOW_TERMINAL_ACTIONS": ",".join(
                sorted(self.terminal_actions)
            ),
            "TREEFLOW_DELIVERY_RETRIES": str(self.delivery.retries),
            "TREEFLOW_UPSTREAM_MAX": str(self.delivery.upstream_max_tokens),
            "TREEFLOW_NO_ACTION_MAX_CHARS": str(
                self.delivery.no_action_max_chars
            ),
            "TREEFLOW_TOKENIZER": self.delivery.tokenizer_path,
            "TREEFLOW_WINDOW": str(self.runtime.model_window),
            "TREEFLOW_OUT_BUDGET": str(self.runtime.output_token_budget),
            "TREEFLOW_UPSTREAM_URL": self.runtime.upstream_url,
            "TREEFLOW_UPSTREAM_PRIORITY": self.runtime.upstream_priority,
            "TREEFLOW_UPSTREAM_RETRIES": str(self.runtime.upstream_retries),
            "SLA_BASELINE_DIR": self.runtime.baseline_directory,
            "TREEFLOW_TRACE_FULL": self.runtime.full_trace_path,
            "TREEFLOW_FORMAT_PATTERNS": "||".join(self.runtime.format_patterns),
            "REACT_OUT_BUDGET": str(self.react.output_token_budget),
            "REACT_THINKING": "1" if self.react.thinking else "0",
            "REACT_RTO_INIT": str(self.react.initial_timeout),
            "REACT_RTO_MIN": str(self.react.minimum_timeout),
            "REACT_RTO_MAX": str(self.react.maximum_timeout),
            "REACT_MAX_ATTEMPTS": str(self.react.max_attempts),
            "REACT_INITIAL_WINDOW": str(self.react.initial_concurrency),
        }


_DEFAULT_SETTINGS = ContextSettings()
_ACTIVE_SETTINGS: ContextVar[ContextSettings | None] = ContextVar(
    "treeflow_context_settings", default=None
)


def current_settings() -> ContextSettings:
    """Return the task-local policy or the initialized launch default."""
    active = _ACTIVE_SETTINGS.get()
    return _DEFAULT_SETTINGS if active is None else active


def initialize_settings(environ: Mapping[str, str]) -> ContextSettings:
    """Initialize process defaults once at an application or CLI boundary."""
    global _DEFAULT_SETTINGS
    _DEFAULT_SETTINGS = ContextSettings.from_environment(environ)
    return _DEFAULT_SETTINGS


@contextmanager
def use_settings(settings: ContextSettings) -> Iterator[ContextSettings]:
    """Scope settings to this execution context, restoring them on exit."""
    token = _ACTIVE_SETTINGS.set(settings)
    try:
        yield settings
    finally:
        _ACTIVE_SETTINGS.reset(token)
