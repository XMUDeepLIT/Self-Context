"""Expose bundled benchmark adapters as an importable Python namespace.

Adapters and their adjacent runtime files share the release resource tree in
both checkouts and installed wheels. Keep their relative resource paths intact
without adding the resource tree to the process-wide module search path.
"""

from self_context.resources import benchmarks_root

__path__ = [str(benchmarks_root() / "harnesses")]
