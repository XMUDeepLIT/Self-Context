"""Expose bundled baseline integrations alongside their runtime resources.

Native adapters import these integrations by their public package names. Only
this package's search path points into the release assets; the process-wide
module search path and environment remain unchanged.
"""

from self_context.resources import benchmarks_root

__path__ = [str(benchmarks_root() / "baselines")]
