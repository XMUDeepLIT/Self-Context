"""Distribution-only hooks; project metadata lives in pyproject.toml."""

from pathlib import Path
from runpy import run_path

from setuptools import setup

hooks = run_path(
    str(Path(__file__).resolve().parent / "scripts" / "release_build.py")
)
setup(
    cmdclass={
        "build_py": hooks["ResourceBuild"],
        "sdist": hooks["SourceArchive"],
    }
)
