# Testing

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
CLM and SPELL production dependencies use their separate native environments;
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

`scripts/validate_gpu_portability.py` runs a small, real local Hugging Face
inference probe through the Self-Context gateway using an in-process HTTPX
transport backed by actual model generation, not an SGLang server. It is **not**
a benchmark reproduction, an FP8 validation, or evidence of model-controlled
folding.
It does not use canned model completions, download checkpoints, or fall back to
CPU execution.

Use a separate Linux GPU environment with this package installed, a compatible
CUDA-enabled PyTorch/Transformers stack, Accelerate for device mapping, and
optionally bitsandbytes for `--load-in-8bit`. These GPU dependencies are not
installed by the base package. The independent successful probe used an A800
80 GB, PyTorch 2.6.0+cu124 and Transformers 5.24.0 with a Qwen3.8-27B BF16
checkpoint loaded using bitsandbytes INT8. That Transformers version is outside
the locked `data` extra's `<5` constraint; do not silently replace the locked
reproduction environment. Compatibility of other GPU stacks is not established
by that run.

From an extracted source directory, using the GPU environment's interpreter:

```sh
python scripts/validate_gpu_portability.py \
  --repo-dir "$PWD" \
  --model-dir /path/to/local/checkpoint \
  --output-dir /path/to/private/new-gpu-evidence \
  --load-in-8bit --max-new-tokens 768
```

For a wheel installation, omit `--repo-dir` and locate the packaged script:

```sh
RELEASE_ROOT="$(python -m self_context.resources)"
python "$RELEASE_ROOT/scripts/validate_gpu_portability.py" --help
```

Both `--model-dir` and `--output-dir` are required. The output directory must be
new or empty. Without `--load-in-8bit`, the checkpoint's native loading behavior
is used; the successful INT8 run does not validate this alternative. All model
files must already be local. The probe requires CUDA/BF16 support and refuses
parameters placed on CPU or disk.

The live assertions check actual generated graph-add operations, gateway
acceptance of the finding node containing the computed result, graph traces,
usage, and the cleaned answer `56` for `7*8`; a separate vanilla request checks
the same answer. Delivery repair is disabled. Separately, a deterministic,
provider-free two-observation test verifies fold visibility and exact restore.
Its success must not be described as model-generated fold/unfold behavior.

The script writes `report.json`, provider exchanges, traces, and local session
checkpoints, returning nonzero when an assertion or execution fails. These
artifacts can contain prompts, completions, local paths and trusted-only pickle
state: keep them private, do not commit them, and never load untrusted session
checkpoints. Inspect the report's model, software and hardware fields before
comparing results. Offline tests of this tool cover CLI parsing and deterministic
engine behavior only; they do not constitute live GPU validation. Full FP8
benchmark reproduction still requires the model services, datasets, sandboxes,
judges and experiment matrix described below.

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
