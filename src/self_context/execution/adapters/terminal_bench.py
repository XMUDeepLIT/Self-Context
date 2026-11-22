"""Terminal-Bench installed-actor and original-verifier planning."""

from ..model import PlanContext, RunPlan
from . import native
from .base import BenchmarkAdapter


class TerminalBenchAdapter(BenchmarkAdapter):
    """Plan Terminal-Bench runs with native AgentENV actors."""

    def plan(self, context: PlanContext, plan: RunPlan) -> None:
        """Add Terminal-Bench commands and actor resources."""
        native.require_connection(context, plan)
        command = native.installed_command(context, plan)
        native.add_services(context, plan)
        native.finish(context, plan, command)
