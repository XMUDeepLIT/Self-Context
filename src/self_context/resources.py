"""Resolve a checkout or the wheel's source-shaped, read-only resource root."""

import os
from collections.abc import Mapping
from pathlib import Path


def resource_root(
    root: Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Locate release resources from a checkout or installed wheel.

    Args:
        root: An explicit resource root, overriding the launch environment.
        environ: Launch environment; defaults to the process environment.

    Returns:
        The resolved resource directory containing pyproject.toml.

    Raises:
        ValueError: If the selected directory is not a release resource root.
    """
    environ = os.environ if environ is None else environ
    explicit = root or environ.get("SELF_CONTEXT_ROOT")
    if explicit:
        resolved = Path(explicit).resolve()
    else:
        checkout = Path(__file__).resolve().parents[2]
        resolved = (
            checkout
            if (checkout / "pyproject.toml").is_file()
            else packaged_root()
        )
    if not (resolved / "pyproject.toml").is_file():
        raise ValueError(
            "Set SELF_CONTEXT_ROOT to the extracted release directory"
        )
    return resolved


def benchmarks_root(
    root: Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Return the bundled benchmarks directory under the release root."""
    return resource_root(root, environ=environ) / "benchmarks"


def packaged_root() -> Path:
    """Return the wheel's source-shaped resource location."""
    module = Path(__file__).resolve()
    # Native SDK children can import the shadow source copy via root/src.
    shadow_root = module.parents[2]
    if (
        shadow_root.name == "_assets"
        and shadow_root.parent.name == "self_context"
    ):
        return shadow_root
    return module.parent / "_assets"


def writable_root(root: Path) -> Path:
    """Choose checkout-relative or caller-relative writable defaults.

    Explicit DATA_DIR, MODEL_DIR and OUTPUT_DIR continue to override these
    defaults.
    Merely loading configuration never creates directories.
    """
    return Path.cwd() if root.resolve() == packaged_root().resolve() else root


if __name__ == "__main__":
    print(resource_root())
