.PHONY: setup format format-check lint pylint test check build

# Upstream snapshots keep their own formatting; exclusions live in pyproject.toml.
PYTHON_PATHS = src scripts tests ablations harnesses baselines tools setup.py release_build.py \
	baselines/clm/bcp_skill/search baselines/clm/bcp_skill/get_document baselines/clm/bcp_skill/finish
UV = uv run --no-sync

setup:
	uv sync --locked --extra data --group dev

format:
	$(UV) pyink $(PYTHON_PATHS)

format-check:
	$(UV) pyink --check $(PYTHON_PATHS)

lint:
	$(UV) ruff check $(PYTHON_PATHS)

pylint:
	$(UV) pylint --rcfile=.pylintrc src/self_context src/treeflow src/harnesses src/baselines \
		baselines/context_policies baselines/spell/bcp/spell_bcp_runtime.py harnesses/native/acm.py

test:
	PYTHONDONTWRITEBYTECODE=1 $(UV) python -B -m pytest -p no:cacheprovider

check: format-check lint pylint test

build:
	$(UV) python -m build
