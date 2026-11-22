"""The three supported benchmark recipes."""

from .base import BenchmarkAdapter
from .bcp import BrowseCompAdapter
from .qwenclaw import QwenClawAdapter
from .terminal_bench import TerminalBenchAdapter

_ADAPTERS: dict[str, BenchmarkAdapter] = {
    "bcp": BrowseCompAdapter(),
    "tb21": TerminalBenchAdapter(),
    "qwenclaw": QwenClawAdapter(),
}


def for_benchmark(benchmark: str) -> BenchmarkAdapter:
    """Resolve the benchmark's command and resource planner."""
    return _ADAPTERS[benchmark]
