# Illiquid Asset Valuation & Uncertainty Calibration (Yubi Challenge - Problem 2)

Production-grade fixed-income valuation and uncertainty calibration foundation.  
**Phase 1** establishes the reproducible repository scaffolding, strictly pinned Python 3.11+ dependencies, strict Pydantic v2 data contracts, deterministic synthetic corporate bond & sparse secondary-market trade simulator, and automated invariant tests.

## Repository Structure

```text
yubi-challenge-prob2/
├── README.md                 # Overview and one-command execution instructions
├── SUBMISSION.md             # Technical write-up template (8 required sections)
├── Dockerfile                # Reproducible slim Python 3.11 container
├── Makefile                  # `make generate-data`, `make test`, and `make run`
├── pyproject.toml            # Strictly pinned dependencies (exact versions)
├── data/
│   └── generate_sample.py    # Deterministic synthetic fixed-income market simulator
├── src/
│   ├── __init__.py
│   └── schemas.py            # Strict Pydantic v2 validation schemas
└── tests/
    ├── __init__.py
    └── test_phase1_data.py   # Pytest suite validating schemas & market invariants
```

## Quick Start (One-Command Execution)

### Local Execution (`make run`)

Generates synthetic market data into `data/sample/` (`yield_curve.csv`, `bonds_universe.csv`, `historical_trades.csv`) and validates all records against the Pydantic v2 contracts:

```bash
make run
```

Additional Make targets:

```bash
make generate-data   # Generate deterministic synthetic data (seed=42)
make test            # Run the full pytest invariant suite
```

### Without `make` (Direct Python)

```bash
python data/generate_sample.py --output-dir data/sample --seed 42
pytest -v
```

### Containerized Execution (`docker`)

Zero external network calls are required at runtime:

```bash
docker build -t yubi-prob2 .
docker run --rm yubi-prob2
```
