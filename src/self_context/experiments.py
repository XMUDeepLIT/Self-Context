"""The paper's model, benchmark, and method registry."""

from dataclasses import asdict, dataclass
from itertools import product

MODELS = {"qwen36": "Qwen3.6-27B", "qwen38": "Qwen3.8-27B"}


@dataclass(frozen=True)
class Benchmark:
    """Task count, metric, and generation policy for one benchmark."""

    tasks: int
    metric: str
    temperature: float
    max_output_tokens: int
    thinking: bool


BENCHMARKS = {
    "bcp": Benchmark(830, "accuracy", 0.0, 1024, False),
    "tb21": Benchmark(89, "success_rate", 0.6, 32768, True),
    "qwenclaw": Benchmark(100, "mean_score", 0.6, 32768, True),
}
METHODS = {
    "self-context": "Self-Context",
    "vanilla": "Vanilla Harness",
    "sla": "SLA",
    "clm": "CLM",
    "spell": "SPELL",
    "acm": "ACM-Style",
    "context-folding": "Context-Folding",
    "self-compacting": "Self-Compacting",
    "mem1": "MEM1",
}
ABLATIONS = {
    "graph-only": "Without history management",
    "fold-only": "Without graph management",
    "flat-xml": "Without both modules (XML control)",
}
PROXY_MODES = {
    "self-context": "self_context",
    "vanilla": "passthrough",
    "sla": "sla",
    "flat-xml": "flat_xml",
}


@dataclass(frozen=True)
class Experiment:
    """A model, benchmark, method, and seed identifying one run."""

    model: str
    benchmark: str
    method: str
    seed: int

    def __post_init__(self):
        """Validate registry names and the nonnegative experiment seed."""
        if self.model not in MODELS:
            raise ValueError(f"Unknown model: {self.model}")
        if self.benchmark not in BENCHMARKS:
            raise ValueError(f"Unknown benchmark: {self.benchmark}")
        if self.method not in METHODS | ABLATIONS:
            raise ValueError(f"Unknown method: {self.method}")
        if self.seed < 0:
            raise ValueError("Seed must be nonnegative")

    @property
    def name(self) -> str:
        """Return the relative output path identifying this experiment."""
        return f"{self.model}/{self.benchmark}/{self.method}/seed-{self.seed}"

    def to_dict(self) -> dict:
        """Serialize the experiment with its benchmark's generation defaults."""
        return {
            **asdict(self),
            "model_name": MODELS[self.model],
            "benchmark_defaults": asdict(BENCHMARKS[self.benchmark]),
        }


def matrix(kind: str, seeds: tuple[int, ...] = (0, 1, 2)) -> list[Experiment]:
    """Build the experiment matrix for the requested seeds."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct nonnegative seeds")
    if kind == "main":
        combinations = product(MODELS, BENCHMARKS, METHODS, seeds)
    elif kind == "ablation":
        combinations = product(
            ("qwen38",), BENCHMARKS, ("self-context", *ABLATIONS), seeds
        )
    else:
        raise ValueError(f"Unknown experiment matrix: {kind}")
    return [Experiment(*values) for values in combinations]
