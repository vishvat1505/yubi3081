PYTHON ?= python3
PORT ?= 8000
VENV := .venv
BIN := $(VENV)/bin
export PYTHONPATH := src

.PHONY: status-csv run run-full evaluate serve test lint check benchmark data docker-build docker-run lock clean

# One command: install pinned deps, simulate, report, then serve the dashboard.
# Fast profile: 3 evaluation seeds, benchmark up to 10,000 steps.
run: $(VENV)/.runtime
	$(BIN)/python -m market_maker.main all --quick --serve --port $(PORT)

# Full profile (8 seeds, up to 100,000 steps), then serve.
run-full: $(VENV)/.runtime
	$(BIN)/python -m market_maker.main all --serve --port $(PORT)

# Full profile that exits when finished (for automated evaluation).
evaluate: $(VENV)/.runtime
	$(BIN)/python -m market_maker.main all

serve: $(VENV)/.runtime
	$(BIN)/python -m market_maker.main serve --port $(PORT)

$(VENV)/.runtime: requirements.lock
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -q --disable-pip-version-check --require-hashes -r requirements.lock
	touch $@

$(VENV)/.dev: requirements-dev.lock $(VENV)/.runtime
	$(BIN)/pip install -q --disable-pip-version-check --require-hashes -r requirements-dev.lock
	touch $@

test: $(VENV)/.dev
	$(BIN)/python -m pytest -q

lint: $(VENV)/.dev
	$(BIN)/ruff check src tests scripts
	$(BIN)/mypy

check: lint test

benchmark: $(VENV)/.runtime
	$(BIN)/python -m market_maker.main benchmark

data: $(VENV)/.runtime
	$(BIN)/python scripts/generate_data.py

docker-build:
	docker build -t market-maker .

docker-run: docker-build
	docker run --rm -it -p 127.0.0.1:$(PORT):8000 market-maker

status-csv: $(VENV)/.runtime
	$(BIN)/python scripts/make_status_examples.py

lock:
	uv lock
	uv export --frozen --no-dev --no-emit-project -o requirements.lock
	uv export --frozen --only-dev --no-emit-project -o requirements-dev.lock

clean:
	rm -rf $(VENV) outputs .pytest_cache .ruff_cache .mypy_cache .hypothesis
