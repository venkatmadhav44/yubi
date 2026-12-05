# Illiquid Asset Valuation & Uncertainty Calibration (Yubi Challenge — Problem 2)

A deterministic, production-grade fixed-income valuation and uncertainty calibration engine. Rather than predicting raw bond prices directly—which fails under sovereign yield-curve drift and pull-to-par—the system decomposes valuation into **exact discounted cash-flow (DCF) pricing** over a smooth sovereign spot curve plus **Liquidity-Adaptive Conformalized Quantile Regression (CQR)** over corporate Z-spreads.

## System Architecture

```text
  yield_curve.csv ──► YieldCurve (Natural Cubic Spline + Flat Extrapolation)
                            │
  bonds_universe.csv ───────┼──► Point-in-Time Feature Engine (k=5 Liquid Peer Matrix Pricing,
  historical_trades.csv ────┘    Strict Causality <= as_of_date, Staleness & Structural Features)
                                        │
                                        ▼
                            IlliquidBondValuationEngine
                    (3x HistGradientBoosting Quantile Regressors
                     + Recency-Weighted Liquidity-Adaptive CQR)
                                        │
                                        ▼
                       [s_low, s_mid, s_high] (Z-spread bps)
                                        │
                                        ▼ (Inverse Spread-to-Price DCF + No-Arbitrage Guardrails)
                       outputs/valuations.csv + outputs/metrics_report.json
```

## One-Command Execution

### Local Execution

```bash
# Generate synthetic market data, train/calibrate CQR, enforce invariants, and output valuations
make run

# Run the full automated unit, parity, property-based, and stress test suite
make test
```

### Containerized Execution (Zero Runtime Network Calls)

```bash
docker build -t yubi-prob2 . && docker run --rm yubi-prob2
```

## External / Out-of-Sample Evaluation Interface

Run the valuation engine directly against any unseen evaluation dataset directory:

```bash
python -m src.pipeline \
  --data-dir /path/to/eval_data \
  --output-dir /path/to/outputs \
  --alpha 0.10 \
  --as-of-date 2026-12-01
```

### CLI Flags
- `--data-dir`: Directory containing the three input CSVs (default: `data/sample`).
- `--output-dir`: Directory where `valuations.csv` and `metrics_report.json` are written (default: `outputs`).
- `--alpha`: Miscoverage level in `(0, 1)` (default: `0.10` for `90%` prediction intervals).
- `--as-of-date`: Target valuation date in `YYYY-MM-DD` ISO format (default: `2026-12-01`).

### Input CSV Contracts (Validated via Pydantic v2)

| File | Required Columns |
| :--- | :--- |
| `yield_curve.csv` | `tenor_years` (`float > 0`), `spot_rate` (`float`, e.g. `0.065`) |
| `bonds_universe.csv` | `bond_id`, `issuer`, `sector`, `credit_rating`, `coupon_rate` (`>= 0`), `coupon_freq` (`1\|2\|4`), `issue_date`, `maturity_date`, `face_value` (`> 0`), `issue_size_cr` (`> 0`), `is_callable` (`bool`) |
| `historical_trades.csv` | `trade_id`, `bond_id`, `trade_date`, `clean_price` (`> 0`), `yield_to_maturity`, `trade_volume_cr` (`> 0`) |

### Output Artifacts
- `outputs/valuations.csv`: Validated `ValuationOutput` records (`bond_id`, `as_of_date`, `predicted_spread_bps`, `spread_lower_bps`, `spread_upper_bps`, `predicted_clean_price`, `price_lower`, `price_upper`, `confidence_level`, `days_since_last_trade`).
- `outputs/metrics_report.json`: Hold-out backtest `picp`, `mpiw_price`, `mpiw_spread_bps`, `winkler_score`, `point_mae_price`, `point_rmse_price`, `point_mae_spread_bps`, liquidity-bucketed coverage, invariant audit status, and per-bond latency.
- `outputs/dashboard.html`: Self-contained, 100% offline interactive HTML Quantitative Risk & Calibration Dashboard (inline SVG charts + vanilla-JS bond explorer).

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| [src/schemas.py](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/src/schemas.py) | Immutable Pydantic v2 contracts & interval ordering validators |
| [src/curve_engine.py](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/src/curve_engine.py) | Cubic-spline spot curve, ACT/365 & 30/360 schedules, `brentq` YTM/Z-spread solvers, analytical duration/convexity |
| [src/features.py](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/src/features.py) | Point-in-time (`<= as_of_date`) $k=5$ liquid peer matrix pricing & staleness features |
| [src/valuation_model.py](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/src/valuation_model.py) | Quantile GBDT + recency-weighted Liquidity-Adaptive CQR engine |
| [src/invariants.py](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/src/invariants.py) | No-arbitrage cash-flow ceiling/floor projection, ordering & scaling audits, calibration metrics |
| [src/pipeline.py](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/src/pipeline.py) | End-to-end Typer CLI runner and benchmark reporter |
| [data/generate_sample.py](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/data/generate_sample.py) | Deterministic synthetic fixed-income market simulator (Nelson-Siegel curve, bimodal liquidity, +45 bps regime shock) |
| [tests/](file:///e:/interview%20project/Yuba%20project/yubi-challenge-prob2/tests/) | Phase 1–3 pytest & Hypothesis suites (23 tests covering schemas, parity, zero leakage, calibration, and stress scenarios) |
