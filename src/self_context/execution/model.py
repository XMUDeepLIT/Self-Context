"""The JSON launch contract and explicit inputs shared by benchmark adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from ..config import Site
from ..experiments import Experiment
from ..network import Listener


class Command(TypedDict):
    """An owned process's role and argument vector."""

    role: str
    argv: list[str]


class Resource(TypedDict):
    """A local file, directory, or socket required by a run."""

    path: str
    purpose: str
    kind: str
    available: bool


class EnvironmentRequirement(TypedDict):
    """A named launch input and its local availability."""

    name: str
    purpose: str
    available: bool


class ListenerDescription(TypedDict):
    """Bind, readiness, local, and sandbox-facing listener addresses."""

    port: int
    bind_host: str
    probe_base_url: str
    local_api_url: str
    public_api_url: str | None


class RunPlan(TypedDict):
    """Serializable commands, resources, limits, and readiness for one run."""

    history_schema: str
    listener: ListenerDescription
    status: str
    experiment: dict[str, Any]
    output: str
    task_limit: int
    selected_tasks: int
    resources: list[Resource]
    required_environment: list[EnvironmentRequirement]
    commands: list[Command]
    proxy_port: int
    gate_port: int
    judge_port: NotRequired[int]
    recording_validation: NotRequired[dict[str, Any]]
    full_trajectory_requested: bool
    grading: str
    budgets: dict[str, Any]
    python_requirements: list[dict[str, Any]]
    environment: dict[str, str]
    ready: bool
    backend: NotRequired[str]
    staged_profile: NotRequired[str]


@dataclass(frozen=True)
class PlanContext:
    """Explicit experiment and resource inputs passed to a benchmark adapter."""

    experiment: Experiment
    site: Site
    output: Path
    listener: Listener
    gate_listener: Listener
    limit: int


class NativeJob(TypedDict):
    """Harbor job settings and the environment needed to execute them."""

    job: dict[str, Any]
    environment: dict[str, str]
    argv_prefix: list[str]
    artifact_contract: list[str]
    evidence: NotRequired[dict[str, Any]]
    host_grading_required: NotRequired[bool]


class RunResult(TypedDict):
    """Completed launch status and locations of its results."""

    status: str
    output: str
    grades: str
