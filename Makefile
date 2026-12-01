.PHONY: setup format format-check lint pylint test check build

# Upstream snapshots keep their own formatting; exclusions live in pyproject.toml.
PYTHON_PATHS = src scripts tests benchmarks/harnesses benchmarks/baselines setup.py quick_start.py \
	benchmarks/baselines/clm/bcp_skill/search benchmarks/baselines/clm/bcp_skill/get_document benchmarks/baselines/clm/bcp_skill/finish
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
	$(UV) pylint --rcfile=.pylintrc --recursive=y \
		src scripts benchmarks/baselines benchmarks/harnesses setup.py quick_start.py

test:
	PYTHONDONTWRITEBYTECODE=1 $(UV) python -B -m pytest -p no:cacheprovider

check: format-check lint pylint test

build:
	$(UV) python -m build
