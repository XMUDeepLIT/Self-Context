#!/usr/bin/env sh
# Install Python dependencies, optionally using a verified offline wheelhouse.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
INSTALL_NATIVE=0
WHEELHOUSE=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --native) INSTALL_NATIVE=1; shift ;;
    --wheelhouse)
      if [ "$#" -lt 2 ] || [ ! -d "$2" ]; then
        printf '%s\n' '--wheelhouse requires an existing directory' >&2
        exit 2
      fi
      WHEELHOUSE=$(CDPATH= cd -- "$2" && pwd)
      shift 2
      ;;
    --help|-h)
      printf '%s\n' 'Usage: scripts/setup.sh [--native] [--wheelhouse DIRECTORY]'
      printf '%s\n' 'Add --native to install both isolated actor SDK environments.'
      exit 0
      ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done
if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' 'Install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2
  exit 1
fi
cd "$ROOT"
if [ -n "$WHEELHOUSE" ]; then
  REQUIREMENTS=$(mktemp)
  trap 'rm -f "$REQUIREMENTS"' EXIT HUP INT TERM
  ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-"$ROOT/.venv"}
  uv export --locked --extra data --group dev --no-emit-project \
    --format requirements-txt --output-file "$REQUIREMENTS" >/dev/null
  uv venv --allow-existing --python 3.12 "$ENVIRONMENT"
  uv pip sync --python "$ENVIRONMENT/bin/python" --require-hashes \
    --no-index --offline --find-links "$WHEELHOUSE" \
    "$REQUIREMENTS"
  # The editable build also obtains its build backend from the wheelhouse.
  UV_FIND_LINKS="$WHEELHOUSE" uv sync \
    --locked --extra data --group dev --offline
else
  uv sync --locked --extra data --group dev
fi
if [ "$INSTALL_NATIVE" -eq 1 ]; then
  if [ -n "$WHEELHOUSE" ]; then
    "$ROOT/scripts/setup_native.sh" --wheelhouse "$WHEELHOUSE"
  else
    "$ROOT/scripts/setup_native.sh"
  fi
fi
printf '\n%s\n' 'Environment ready. Run: uv run --no-sync self-context --help'
