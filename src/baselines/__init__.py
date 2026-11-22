"""Expose bundled baseline integrations alongside their runtime resources.

Native adapters import these integrations by their public package names. Only
this package's search path points into the release assets; the process-wide
module search path and environment remain unchanged.
"""

from self_context.resources import resource_root

__path__ = [str(resource_root() / "baselines")]
