.PHONY: generate-data test run

PYTHON ?= python
OUTPUT_DIR ?= data/sample
SEED ?= 42

generate-data:
	$(PYTHON) data/generate_sample.py --output-dir $(OUTPUT_DIR) --seed $(SEED)

test:
	pytest -v

run: generate-data
	$(PYTHON) -c "import csv, pathlib; from src.schemas import YieldCurvePoint, BondStatic, TradeRecord; \
	d = pathlib.Path('$(OUTPUT_DIR)'); \
	yc = [YieldCurvePoint(**r) for r in csv.DictReader((d / 'yield_curve.csv').open())]; \
	bonds = [BondStatic(**r) for r in csv.DictReader((d / 'bonds_universe.csv').open())]; \
	trades = [TradeRecord(**r) for r in csv.DictReader((d / 'historical_trades.csv').open())]; \
	print(f'Validated {len(yc)} yield curve points, {len(bonds)} bonds, {len(trades)} trades.')"
	$(MAKE) test
