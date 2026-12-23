PY = .venv/bin/python
PIP = .venv/bin/pip
RUFF = .venv/bin/ruff

.PHONY: setup data test run lint clean

# Create the virtual environment and install pinned dependencies.
setup:
	python3 -m venv .venv
	$(PIP) install -r requirements.txt

# Build the tidy dataset from the cached raw files and print its shape.
data:
	$(PY) scripts/build_dataset.py

# Run the unit tests (target, features, leakage).
test:
	$(PY) -m pytest -q

# Run the whole pipeline end to end and write all tables and figures.
run:
	$(PY) run_all.py

# Lint the code.
lint:
	$(RUFF) check .

# Remove generated outputs and caches.
clean:
	rm -f outputs/tables/*.csv outputs/figures/*.png
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
