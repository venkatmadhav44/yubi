@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Yubi Challenge Problem 2 - Phase 1 Project Runner
echo ============================================================
echo.

echo [1/3] Generating deterministic synthetic market data (seed=42)...
python data\generate_sample.py --output-dir data\sample --seed 42
if errorlevel 1 (
    echo [ERROR] Data generation failed.
    pause
    exit /b 1
)
echo.

echo [2/3] Validating generated CSVs against Pydantic v2 schemas...
python -c "import csv, pathlib; from src.schemas import YieldCurvePoint, BondStatic, TradeRecord; d = pathlib.Path('data/sample'); yc = [YieldCurvePoint(**r) for r in csv.DictReader((d / 'yield_curve.csv').open(encoding='utf-8'))]; bonds = [BondStatic(**r) for r in csv.DictReader((d / 'bonds_universe.csv').open(encoding='utf-8'))]; trades = [TradeRecord(**r) for r in csv.DictReader((d / 'historical_trades.csv').open(encoding='utf-8'))]; print(f'Validated {len(yc)} yield curve points, {len(bonds)} bonds, {len(trades)} trades.')"
if errorlevel 1 (
    echo [ERROR] Schema validation failed.
    pause
    exit /b 1
)
echo.

echo [3/3] Running automated pytest invariant suite...
python -m pytest -v
if errorlevel 1 (
    echo [ERROR] One or more tests failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   PROJECT RUN COMPLETED SUCCESSFULLY
echo ============================================================
pause
