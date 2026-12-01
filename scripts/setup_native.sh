#!/usr/bin/env sh
# Install isolated native actor SDKs without starting benchmark services.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ONLY=all
PYTHON=3.12
WHEELHOUSE=
REQUIREMENTS=

cleanup() {
  if [ -n "$REQUIREMENTS" ]; then
    rm -f -- "$REQUIREMENTS"
  fi
}
trap cleanup 0
trap 'exit 130' INT
trap 'exit 143' TERM HUP

usage() {
  cat <<'EOF'
Usage: scripts/setup_native.sh [OPTIONS]

Install both locked actor environments, or select one with --only.
  --only native|clm       Install just the selected profile.
  --python INTERPRETER   Python version or executable (default: 3.12).
  --wheelhouse DIRECTORY Install offline from hash-checked locked wheels.
Requires uv >=0.13.9 on PATH. Does not download models or prepare task assets.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --only)
      if [ "$#" -lt 2 ]; then
        printf '%s\n' '--only requires native or clm' >&2
        exit 2
      fi
      ONLY=$2
      case "$ONLY" in
        native|clm) ;;
        *) printf '%s\n' '--only requires native or clm' >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --python)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        printf '%s\n' '--python requires an interpreter or version' >&2
        exit 2
      fi
      PYTHON=$2
      shift 2
      ;;
    --wheelhouse)
      if [ "$#" -lt 2 ] || [ -z "$2" ] || [ ! -d "$2" ]; then
        printf '%s\n' '--wheelhouse requires an existing directory' >&2
        exit 2
      fi
      WHEELHOUSE=$(CDPATH= cd -- "$2" && pwd)
      shift 2
      ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' \
    'Install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2
  exit 1
fi

# Keep stable destinations if the caller sets UV_PROJECT_ENVIRONMENT.
for profile in native clm; do
  if [ "$ONLY" != all ] && [ "$ONLY" != "$profile" ]; then
    continue
  fi
  project="$ROOT/benchmarks/configs/environments/$profile"
  if [ -n "$WHEELHOUSE" ]; then
    REQUIREMENTS=$(mktemp "${TMPDIR:-/tmp}/self-context-native.XXXXXX")
    UV_PROJECT_ENVIRONMENT="$project/.venv" uv export \
      --locked --project "$project" --python "$PYTHON" --offline \
      --no-emit-project --format requirements-txt \
      --output-file "$REQUIREMENTS" >/dev/null
    uv venv --allow-existing --offline --python "$PYTHON" "$project/.venv"
    uv pip sync --python "$project/.venv/bin/python" \
      --require-hashes --no-index --offline --find-links "$WHEELHOUSE" \
      "$REQUIREMENTS"
    UV_FIND_LINKS="$WHEELHOUSE" UV_PROJECT_ENVIRONMENT="$project/.venv" \
      uv sync --locked --offline --project "$project" --python "$PYTHON"
    cleanup
    REQUIREMENTS=
  else
    UV_PROJECT_ENVIRONMENT="$project/.venv" uv sync \
      --locked --project "$project" --python "$PYTHON"
  fi
  case "$profile" in
    native) printf '\nNATIVE_PYTHON=%s/.venv/bin/python\n' "$project" ;;
    clm) printf '\nCLM_PYTHON=%s/.venv/bin/python\n' "$project" ;;
  esac
done
printf '\n%s\n' \
  'Set the printed interpreter paths in your launch configuration.'
