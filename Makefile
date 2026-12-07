ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python
else
PY := .venv/bin/python
endif

.PHONY: setup lock lint test

setup:
	uv venv --allow-existing --python 3.12 .venv
	uv pip sync --python .venv --torch-backend cpu requirements.lock

lock:
	uv pip compile --universal --python-version 3.12 --torch-backend cpu --emit-index-url --no-header requirements.txt -o requirements.lock

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

test:
	$(PY) -m pytest -m "not gpu"
