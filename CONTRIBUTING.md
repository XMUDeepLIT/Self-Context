# Contributing

**English** | [简体中文](CONTRIBUTING_zh.md)

## Environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv sync --locked --extra data --group dev
make check
```

uv selects Python 3.12 from `.python-version`, downloads Python when needed, and
creates a project-local `.venv`. The `data` extra installs dataset libraries;
the `dev` group includes test, build, formatting and lint tools and the native
Harbor SDK used by offline tests. No model or sandbox service is started.

## Code style

Follow the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).
Use Pyink with 80-column lines and four-space indentation, Ruff with Google-style
docstrings, and Pylint with the Google configuration in `.pylintrc`.

```sh
make format
make format-check
make lint
make pylint
```

Checks cover first-party source, scripts, tests, harnesses and baseline
glue. Upstream snapshots retain their original style and are excluded by path in
`pyproject.toml`. Pytest tests need not repeat their test names in docstrings.
Describe public contracts and side effects in docstrings, and explain nonobvious
decisions in comments.

Keep formatting changes separate from changes to prompts, parsers, context
limits, sampling parameters or call accounting. Add focused tests for behavior
changes. Keep credentials, private workspaces, model weights and benchmark
answers out of patches.

## Dependencies and tests

Change dependencies in `pyproject.toml`, run `uv lock`, and commit `uv.lock`.
Use `uv sync --locked --extra data --group dev` to install the resolved versions.
Native CLM and Spell environments are separate from this developer environment;
see [baseline setup](docs/baselines.md).

Run offline tests and distribution checks as described in
[testing](docs/validation.md). Live tests require explicit model and sandbox
configuration. Build and test from an extracted source archive and install the
wheel into a fresh environment when changing packaging.

## Licenses

First-party contributions use Apache-2.0. Preserve third-party source references,
licenses and notices when adding or changing bundled components. CLM remains
CC BY-NC 4.0; do not relabel third-party code as Apache-2.0.

## Documentation

Keep local Markdown links valid, align method and component names with the paper,
and distinguish source-checkout commands from installed-wheel resource discovery
(`SELF_CONTEXT_ROOT` unset). Use `ContextProfile` for component ablations rather
than maintaining parallel engine copies.
