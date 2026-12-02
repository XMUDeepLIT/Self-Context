# Native actor environments

**English** | [简体中文](zh/native-environments.md)

Native actors use two independent uv projects. Install them from the extracted
release or checkout, alongside the main Self-Context environment:

```sh
scripts/setup_native.sh
```

The command runs `uv sync --locked` for each project. It requires uv 0.13.9 or
newer and selects Python 3.12 by default. uv can provision Python when necessary.
To use an existing compatible interpreter or install only one profile:

```sh
scripts/setup_native.sh --only native --python /path/to/python3.12
scripts/setup_native.sh --only clm --python /path/to/python3.12
```

`--only` accepts exactly `native` or `clm`. Omit it to install both. The script
works from any working directory and always creates the environments at the
paths below, including when `UV_PROJECT_ENVIRONMENT` is set by the caller.
It does not activate a shell environment, change `.env`, or export launch
variables into the calling shell.

If upgrading from a checkout with top-level actor environments, rerun the
installer rather than moving the old virtual environments. Update
`NATIVE_PYTHON` and `CLM_PYTHON` to the newly printed paths.

## Profiles

| Project | Interpreter relative to release root | Installed actor SDKs |
| --- | --- | --- |
| `benchmarks/configs/environments/native` | `benchmarks/configs/environments/native/.venv/bin/python` | `harbor[e2b]==0.20.0`, `e2b==2.64.0`, `mini-swe-agent==2.4.6` |
| `benchmarks/configs/environments/clm` | `benchmarks/configs/environments/clm/.venv/bin/python` | `harbor[e2b]==0.16.1`, `e2b==2.64.0` |

## Offline installation

For a prepared wheel directory, pass `--wheelhouse`:

```sh
scripts/setup_native.sh --wheelhouse /path/to/wheelhouse \
  --python /path/to/python3.12
scripts/setup_native.sh --only clm --wheelhouse /path/to/wheelhouse
```

The directory must contain compatible wheels for the selected interpreter and
platform, covering the selected profile's locked requirements. The script
exports the unchanged lock with hashes, creates the profile's uv environment,
and installs with `uv pip sync --require-hashes --no-index --offline`. It then
runs `uv sync --locked --offline` with the wheel directory visible through
`UV_FIND_LINKS`. All installation and export commands in this mode are offline.
Supply an existing Python interpreter if it is not already available locally.
Temporary requirements exports are removed on success or failure.

No lockfile is rewritten, and the wheel directory is not added to project
configuration. A missing wheel or a hash mismatch stops installation. The native
projects do not build a local Python package.

## Python dependencies

Both profiles support Python `>=3.12,<3.14`. This matches the CLM actor's Python
range and the main project's Python minimum. Each profile has its own
`pyproject.toml` and complete `uv.lock`, using the public PyPI index and hashed
artifacts. Harbor versions are never combined in one environment. Each profile
also pins LiteLLM, OpenAI, PyYAML and tiktoken. The CLM SDK profile installs
locked dependencies, not the CLM actor package. `benchmarks/baselines/clm/pyproject.toml`
describes that separate package and its entry point. Its optional Hugging Face
tokenizer extra is not required for the default tiktoken path.

The E2B extra installs the E2B SDK and Dockerfile parser used by Harbor's E2B
transport. The native profile also installs mini-swe-agent for its local-agent
and model modules. Neither profile installs Torch, a model server, or model
weights. Importing `minisweagent.models` does not require a GPU runtime.
The main project's development environment alone does not supply these two
native actor environments.

## Configure the launch interpreters

The installer prints absolute `NATIVE_PYTHON` and `CLM_PYTHON` paths. Set those
values explicitly in your launch configuration, or in the shell used to launch
Self-Context:

```sh
# Run from the release root.
export NATIVE_PYTHON="$PWD/benchmarks/configs/environments/native/.venv/bin/python"
export CLM_PYTHON="$PWD/benchmarks/configs/environments/clm/.venv/bin/python"
```

Keep the `.venv/bin/python` paths intact. Resolving their symlinks to the base
Python executable loses the isolated environment's package selection. Native
launches select `NATIVE_PYTHON` for Harbor 0.20.0 actors and `CLM_PYTHON` for CLM.
The release's launch boundary supplies the harness and actor source paths.
If invoking modules manually, supply those paths explicitly:

```sh
PYTHONPATH="$PWD:$PWD/src" "$NATIVE_PYTHON" -c \
  'from harnesses.native.agentenv import AgentEnvEnvironment'
PYTHONPATH="$PWD:$PWD/src" "$CLM_PYTHON" -c \
  'from harnesses.native.agentenv16 import ClmAgentEnv'
```

These imports require no AgentENV token and do not create sandboxes. A direct
CLM actor import additionally needs the fetched CLM source directory on
`PYTHONPATH`, as described in [baseline setup](baselines.md).

## Prepare native resources separately

Installing Python packages does not fetch benchmark tasks, actor source trees,
offline runtime bundles, SPELL bundles, or sandbox templates. Prepare the
appropriate Harbor-version resource profile using [native launch](native-launch.md)
and [AgentENV setup](agentenv.md). Those profiles describe benchmark assets and
ownership; the uv projects here describe Python dependencies.

Before a real launch, configure the relevant resource-profile path, the explicit
AgentENV connection and owner, and the model and judge endpoints. CLM's BCP
Docker route uses the CLM interpreter with the host Docker setup described in
[BCP CLM](bcp-clm.md). Installing this profile does not start Docker, AgentENV,
model serving, retrieval, or a judge.

## Source and CI smoke checks

From the release root, check each environment's dependency consistency:

```sh
for profile in native clm; do
  uv pip check --python "benchmarks/configs/environments/$profile/.venv/bin/python"
done
```

With `NATIVE_PYTHON` and `CLM_PYTHON` set as above, import the source harness and
installed SDK classes. These commands make no service calls:

```sh
PYTHONPATH="$PWD:$PWD/src" "$NATIVE_PYTHON" - <<'PY'
import minisweagent.models
from harbor.environments.base import BaseEnvironment
from harbor.environments.e2b import E2BEnvironment
from harbor.environments.capabilities import EnvironmentResourceCapabilities
from harnesses.native.agentenv import AgentEnvEnvironment
from self_context.resources import resource_root

assert issubclass(AgentEnvEnvironment, E2BEnvironment)
assert issubclass(AgentEnvEnvironment, BaseEnvironment)
assert EnvironmentResourceCapabilities(cpu_request=True).cpu_request
assert resource_root().is_dir()
PY
PYTHONPATH="$PWD:$PWD/src" "$CLM_PYTHON" - <<'PY'
from e2b import AsyncSandbox, Sandbox
from harbor.environments.e2b import E2BEnvironment
from harnesses.native.agentenv16 import ClmAgentEnv

assert issubclass(ClmAgentEnv, E2BEnvironment)
assert callable(AsyncSandbox.create)
assert callable(Sandbox.create)
PY
```

## Inspect or refresh dependencies

Inspect the installed SDK versions without invoking any remote service:

```sh
for profile in native clm; do
  "benchmarks/configs/environments/$profile/.venv/bin/python" -c \
    'from importlib.metadata import version; print({p: version(p) for p in ("harbor", "e2b", "litellm", "openai")})'
done
```

To repeat installation without changing dependencies, rerun the installer. To
intentionally change dependencies, edit only the selected profile's
`pyproject.toml`, regenerate that profile's lock, and reinstall:

```sh
uv lock --project benchmarks/configs/environments/native --python 3.12
scripts/setup_native.sh --only native
```

Review the dependency changes and test the corresponding actor imports and
transport APIs before launching jobs. Share both the project file and lockfile
when distributing an updated profile.
