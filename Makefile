.PHONY: generate-data test run

PYTHON ?= python
OUTPUT_DIR ?= data/sample
VAL_OUTPUT_DIR ?= outputs
SEED ?= 42

generate-data:
	$(PYTHON) data/generate_sample.py --output-dir $(OUTPUT_DIR) --seed $(SEED)

test:
	pytest -v

run: generate-data
	$(PYTHON) -m src.pipeline --data-dir $(OUTPUT_DIR) --output-dir $(VAL_OUTPUT_DIR)
