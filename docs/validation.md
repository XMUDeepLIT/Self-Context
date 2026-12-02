# Testing

**English** | [简体中文](zh/validation.md)

## Offline checks

Install the locked environment and run all checks:

```sh
uv sync --locked --extra data --group dev
make check
```

Individual commands are available as `make format-check`, `make lint`,
`make pylint` and `make test`. Apply formatting with `make format`.
Pyink uses 80 columns and four-space indentation. Ruff checks Google-style
docstrings, with pytest-specific docstring exceptions. Pylint uses the Google
style guide configuration in `.pylintrc` for both `src/self_context` and
`src/self_context/engine`. Upstream snapshots are excluded from first-party formatting and
Ruff checks by their actual paths in `pyproject.toml`.

Tests cover graph operations, context reconstruction, message codecs, model
backends, streaming, recording, dataset handling, launch commands and results.
The developer environment includes Harbor for native SDK import tests. Offline
tests do not require model weights, a GPU, a VM, or live model/judge services.
CLM and Spell production dependencies use their separate native environments;
see [baseline setup](baselines.md).

## Release hygiene

Before building, scan the source tree for credentials and private/generated
artifacts (potential credential values are never printed):

```sh
python -B scripts/check_release.py
```

Repeat the scan from the extracted source archive. CI checks both inventories.
This heuristic scan is not proof that a release contains no secrets; review the
actual payload and third-party license notices before publication.

## Clean-install checks

Build the distributions, then test the extracted source archive with a new
project-local environment:

```sh
uv run --no-sync python -m build
SOURCE_CHECK=$(mktemp -d)
tar -xzf dist/self_context-0.1.0.tar.gz -C "$SOURCE_CHECK"
(cd "$SOURCE_CHECK/self_context-0.1.0" && \
  uv sync --locked --extra data --group dev && make check)
```

Install the wheel into a different environment and run commands outside the
checkout:

```sh
WHEEL=$(realpath dist/self_context-0.1.0-py3-none-any.whl)
WHEEL_CHECK=$(mktemp -d)
uv venv --python 3.12 "$WHEEL_CHECK/venv"
uv pip install --python "$WHEEL_CHECK/venv/bin/python" --no-compile \
  "${WHEEL}[data]"
(cd "$WHEEL_CHECK" && \
  env -u SELF_CONTEXT_ROOT "$WHEEL_CHECK/venv/bin/self-context" --help && \
  env -u SELF_CONTEXT_ROOT "$WHEEL_CHECK/venv/bin/self-context" matrix --kind main)
```

Check native imports with the interpreter used by that baseline; see
[installation](installation.md). CI runs offline checks, source-archive checks
and fresh wheel installation.

## Optional live GPU portability probe

`scripts/validate_gpu_portability.py` runs an end-to-end local Hugging Face
inference smoke check through the Self-Context gateway using an in-process HTTPX
transport. Use a separate Linux GPU environment with CUDA-enabled
PyTorch/Transformers, Accelerate, and optionally bitsandbytes (`--load-in-8bit`):

```sh
python scripts/validate_gpu_portability.py \
  --repo-dir "$PWD" \
  --model-dir /path/to/local/checkpoint \
  --output-dir /path/to/private/new-gpu-evidence \
  --load-in-8bit --max-new-tokens 768
```

For an installed wheel, omit `--repo-dir` and locate the packaged script via
`RELEASE_ROOT="$(python -m self_context.resources)"`. Both `--model-dir` (local
checkpoint) and `--output-dir` (new or empty directory) are required.

The probe verifies generated `<graph>` `add` operations, gateway state updates,
trace logging, and a separate two-turn fold/unfold roundtrip, writing
`report.json` and private session artifacts to `--output-dir`. Keep output
directories private and do not load untrusted pickle checkpoints.

## Live checks

Prepare model services, data and sandbox profiles explicitly, then use a
separate output root for a one-task run:

```sh
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1 --dry-run
uv run --no-sync self-context run --model qwen38 --benchmark bcp \
  --method self-context --seed 0 --limit 1
```

Check the original verifier output, actor status and recording status separately.
Use [result aggregation](results.md) to inspect grades and usage, and
[trajectory tools](trajectories.md) to inspect captured calls. For full runs,
omit `--limit` and select the desired matrix in [running experiments](running.md).
