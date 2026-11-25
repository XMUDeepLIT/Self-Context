# Contributing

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
Native CLM and SPELL environments are separate from this developer environment;
see [baseline setup](docs/baselines.md).

Run offline tests and distribution checks as described in
[testing](docs/validation.md). Live tests require explicit model and sandbox
configuration. Build and test from an extracted source archive and install the
wheel into a fresh environment when changing packaging.

## Licenses

First-party contributions use Apache-2.0. Preserve third-party source references,
licenses and notices when adding or changing bundled components. CLM remains
CC BY-NC 4.0; do not relabel third-party code as Apache-2.0.

## Documentation design

The onboarding order takes inspiration from the read-only reference
[AgentFlow README](https://github.com/lupantech/AgentFlow/blob/main/README.md),
its [quick start](https://github.com/lupantech/AgentFlow/blob/main/quick_start.py),
[environment checks](https://github.com/lupantech/AgentFlow/blob/main/assets/doc/test_env.md)
and [log guide](https://github.com/lupantech/AgentFlow/blob/main/assets/doc/logs.md).
We borrow the separation of a runnable first experience, environment diagnostics,
own-model configuration and an artifact map. We do not copy its promotional
language, training claims, scores or unrelated output layout. Our offline demo
uses scripted replies and real engine state; it is not evidence of live model
quality. Document only actual runner artifacts and verified citation metadata.

Keep local Markdown links valid and distinguish source-checkout commands from
wheel resource discovery. Never present illustrative output as captured terminal
evidence, estimated counts as exact billing, or missing usage as zero. Use
`ContextProfile` for component controls rather than a parallel engine copy.
