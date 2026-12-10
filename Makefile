ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python
else
PY := .venv/bin/python
endif

.PHONY: setup lock lint test analyze report reproduce-analysis publish

setup:
	uv venv --allow-existing --python 3.12 .venv
	uv pip sync --python .venv --torch-backend cpu requirements.lock

# Cut-off keeps transitive packages contemporary with the pinned vLLM release.
COMPILE := uv pip compile --python-version 3.12 --no-header --exclude-newer 2025-10-15
COMPILE += --exclude-newer-package math-verify=2026-02-01
COMPILE += --exclude-newer-package latex2sympy2-extended=2026-02-01
COMPILE += --exclude-newer-package ruff=2026-12-07
COMPILE += --exclude-newer-package triton=2026-12-07
CPU_FLAGS := --universal --torch-backend cpu --emit-index-url
CPU_FLAGS += --exclude-newer-package torch=2026-12-07
GPU_PLATFORM := --python-platform x86_64-manylinux_2_28

lock:
	$(COMPILE) $(CPU_FLAGS) requirements.txt -o requirements.lock
	$(COMPILE) $(GPU_PLATFORM) requirements-gpu.txt -o requirements-gpu.lock
	$(COMPILE) $(GPU_PLATFORM) requirements-vllm.txt -o requirements-vllm.lock
	$(COMPILE) $(GPU_PLATFORM) requirements-quant.txt -o requirements-quant.lock

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

test:
	$(PY) -m pytest -m "not gpu"

# Both run on the CPU from the outputs under results/runs.
analyze:
	$(PY) -m scripts.report.analyze
	$(PY) -m scripts.report.control

report: analyze
	$(PY) -m scripts.report.figures
	$(PY) -m scripts.report.tex --zip paper-overleaf --readme README.md

# Tables and figures from the released generations, without a GPU.
reproduce-analysis:
	$(PY) -c "from huggingface_hub import snapshot_download; 	  snapshot_download('Bartu0nder/longcot-noise-floor-generations', 	  repo_type='dataset', local_dir='results')"
	$(MAKE) report

# Dry run: stages and scans what would be uploaded.
publish:
	$(PY) -m scripts.publish
