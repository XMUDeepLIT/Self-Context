"""Benchmark-specific resources, commands, and budget planning."""

from abc import ABC, abstractmethod

from ..model import PlanContext, RunPlan


class BenchmarkAdapter(ABC):
    """Contract for adding benchmark-specific commands and resources."""

    @abstractmethod
    def plan(self, context: PlanContext, plan: RunPlan) -> None:
        """Add the benchmark's actual resources, services, actor and budgets."""
