"""Setuptools hooks for the explicit, source-only release payload.

No runtime files are generated in the checkout. Both distributions use the same
catalog; the wheel carries a source-shaped resource root for native
interpreters.
"""

import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path

from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

ROOT = Path(__file__).resolve().parent
ASSET_TREES = (
    "src",
    "baselines",
    "harnesses",
    "scripts",
    "tools",
    "configs",
    "environments",
    "provenance",
    "vendor",
    "docs",
    "assets",
    ".github",
)
ROOT_FILES = (
    "pyproject.toml",
    "README.md",
    "CONTRIBUTING.md",
    ".env.example",
    ".gitignore",
    ".gitattributes",
    "LICENSE",
    "NOTICE",
    "uv.lock",
    ".python-version",
    ".pylintrc",
    "Makefile",
    "setup.py",
    "release_build.py",
    "quick_start.py",
)
SUFFIXES = {
    ".py",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
    ".sh",
    ".patch",
    ".clj",
    ".edn",
    ".spl",
    ".svg",
    ".png",
    ".tex",
}
EXTENSIONLESS = {
    "LICENSE",
    "NOTICE",
    "finish",
    "get_document",
    "search",
    "spell-bench-local",
    ".spell-skills-root",
    "uv.lock",
}
EXCLUDED = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "build",
    "dist",
    "outputs",
    "models",
    "logs",
    "node_modules",
    "tests-generated",
    "privateconfigs",
}


def tree_files(tree: str) -> Iterator[str]:
    """Yield distributable files under a source tree, rejecting symlinks.

    Args:
        tree: Source-tree path relative to the release root.

    Yields:
        POSIX paths suitable for the source and wheel resource inventories.

    Raises:
        ValueError: If a source asset is a symlink.
    """
    for path in sorted((ROOT / tree).rglob("*")):
        relative = path.relative_to(ROOT)
        if any(
            part in EXCLUDED
            or part.endswith(".egg-info")
            or part.startswith(".env")
            for part in relative.parts
        ):
            continue
        if path.is_symlink():
            raise ValueError(f"Release assets must not be symlinks: {relative}")
        if path.is_file() and (
            path.suffix in SUFFIXES or path.name in EXTENSIONLESS
        ):
            yield relative.as_posix()


def asset_files() -> Iterator[str]:
    """Yield source-shaped runtime assets and their dependency configuration."""
    yield from ROOT_FILES
    for tree in ASSET_TREES:
        yield from tree_files(tree)


def source_files() -> Iterator[str]:
    """Yield the complete source distribution, including local unit tests."""
    yield from asset_files()
    yield from tree_files("tests")


class ResourceBuild(build_py):
    """Build importable packages and a self-contained release resource tree."""

    def run(self) -> None:
        """Copy the explicit asset inventory, removing stale resource files."""
        super().run()
        target = Path(self.build_lib) / "self_context" / "_assets"
        # A rebuilt wheel must not retain deleted resources from an earlier
        # build.
        if target.exists():
            shutil.rmtree(target)
        for name in asset_files():
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)


class SourceArchive(sdist):
    """Build an sdist from the explicit source inventory."""

    def make_release_tree(self, base_dir: str, files: Sequence[str]) -> None:
        """Populate the explicit source distribution inventory."""
        # Ignore setuptools' implicit discovery (including local editable
        # artifacts).
        super().make_release_tree(base_dir, list(source_files()))
