Submission Header: Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: [FILL IN FULL NAME]
Institution & Roll Identifier: [FILL IN COLLEGE | ROLL NUMBER]
GitHub Repository Link: [FILL IN GITHUB URL]
Target Commit Hash: [FILL IN FINAL COMMIT SHA BEFORE 5:00 PM IST]

## 1. Problem Definition
Corporate bond markets are illiquid: ~65% of issues trade fewer than three times in six months. Predicting clean prices directly fails because prices are non-stationary under yield-curve shifts and pull-to-par convergence. We instead predict credit **Z-spreads** (bps) with calibrated uncertainty bounds and map them deterministically to clean prices via discounted cash-flow (DCF) math.

## 2. Solution Approach with Use Case
Risk desks ingest sovereign curves, bond term sheets, and sparse trades to produce `[price_lower, predicted_clean_price, price_upper]`:
1. Validate CSV inputs against strict Pydantic v2 contracts.
2. Invert historical trade prices into Z-spreads via exact DCF root-finding.
3. Engineer point-in-time (`<= as_of_date`) features combining $k=5$ liquid peer matrix pricing and staleness.
4. Train quantile gradient-boosted trees on early dates and calibrate Liquidity-Adaptive Conformalized Quantile Regression (CQR) on recent dates.
5. Map spread bounds inversely to clean prices, enforce no-arbitrage bounds, and emit `valuations.csv` and `metrics_report.json`.

## 3. User Interface Design
A headless Typer CLI (`python -m src.pipeline --data-dir ... --output-dir ... --alpha 0.10 --as-of-date 2026-12-01`) and one-command `make run` / `docker run` entrypoints emit validated `valuations.csv` and `metrics_report.json` for risk desks and automated evaluation harnesses.

## 4. System Architecture & Technical Approach
- **Curve & DCF Engine (`src/curve_engine.py`)**: Natural `CubicSpline` with flat boundary extrapolation over `YieldCurvePoint` tenors; `ACT/365` and `30/360` schedules, `scipy.optimize.brentq` (`xtol=1e-10`) YTM/Z-spread inversion, and analytical Modified Duration and Convexity.
- **Matrix Pricing (`src/features.py`)**: Identifies $k=5$ nearest liquid peers (self-excluded) using rating distance (`AAA=1` to `CCC=11`), sector penalty (`1.5`), and duration distance to compute inverse-distance weighted peer spread mean, dispersion, and drift since last trade.
- **Liquidity-Adaptive CQR (`src/valuation_model.py`)**: Chronological 75%/25% train/calibration split. Fits three seeded `HistGradientBoostingRegressor` quantile models (`alpha/2`, `0.50`, `1-alpha/2`) with row-wise sorting. Computes normalized scores $E_i = \max(\hat{q}_{\text{low}} - y_i, y_i - \hat{q}_{\text{high}}) / \sigma(X_i)$ with $\sigma(X) = 1 + 0.35\log(1 + \text{days\_since\_last\_trade}) + 0.15\mathbb{I}(\text{no\_history})$, using recency-weighted empirical quantiles ($\hat{Q}$) for regime-shift adaptation.

## 5. Invariants, Concurrency & Edge Conditions
Enforced at runtime in `src/invariants.py` and verified via Hypothesis property tests:
1. **Inverse Spread-to-Price Monotonicity**: $s_{\text{low}} \le \hat{s} \le s_{\text{high}} \iff P_{\text{upper}} \ge \hat{P} \ge P_{\text{lower}}$ via cross-mapping $P_{\text{lower}} = P(s_{\text{high}})$ and $P_{\text{upper}} = P(s_{\text{low}})$.
2. **No-Arbitrage Cash-Flow Ceiling & Floor**: Non-callable clean prices are bounded by $0.01 \le P_{\text{lower}} \le P_{\text{upper}} \le \sum CF_t - AI$.
3. **Zero Future Leakage**: Strict `trade_date <= as_of_date` filtering; mutating future trades yields bit-identical features.
4. **Adversarial Stress Coverage**: Verified on zero-trade bonds (`days=999`), 3-day pull-to-par maturities, and `+250 bps` parallel curve shocks.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on deterministic synthetic data (`seed=42`, 1,500 bonds, 19,638 trades over 180 days ending `2026-12-01`, including a `+45 bps` spread shock on `BBB` and lower ratings in the final 20 days):

| Metric | Observed Value | Notes |
| :--- | :--- | :--- |
| Hold-Out PICP (90% Target) | **0.8729** | `n=2,195` out-of-time trades in shock window (`0.8839` liquid, `0.8432` moderate) |
| MPIW (Price / Spread) | **2.8878 / 59.32 bps** | Calibrated `cqr_q_hat = 1.9132` |
| Winkler Score | **4.4506** | Proper interval scoring rule (`alpha=0.10`) |
| Point MAE / RMSE (Price) | **0.3548 / 0.5973** | Spread MAE: **7.23 bps** |
| Illiquid / Liquid Width Ratio | **1.34x** | `74.03 bps` (`>60d`) vs. `55.07 bps` (`<=7d`) |
| End-to-End Runtime / Latency | **64.18s / 15.26 ms/bond** | 100% invariant compliance across 1,500 bonds |

## 7. Trade-Off Analysis & Scalability Limits
- **Split CQR vs. Full Conformal**: Split CQR sacrifices 25% of training dates for calibration in exchange for $O(1)$ calibration overhead and distribution-free coverage guarantees.
- **10× Scale Bottlenecks**: At 15,000+ bonds, brute-force $O(N^2)$ peer distance lookups and serial Python DCF root-finding become bottlenecks. Remediation: `BallTree` spatial indexing over `(rating, sector, duration)` and Cython/Rust vectorized Newton-Raphson solvers.

## 8. AI Assistance Audit Log
- **AI Tools Used**: Antigravity (Gemini) for scaffolding, numerical solver optimization, and pytest/Hypothesis test generation.
- **Flaw Diagnosed & Fixed**: An initial AI-generated spread-to-price mapping naively mapped lower spread bounds ($s_{\text{low}}$) to lower price bounds ($P_{\text{lower}}$), violating inverse yield-price convexity and triggering `ValidationError` on inverted intervals. Diagnosed via `ValuationOutput` interval assertions and fixed by cross-mapping $P_{\text{lower}} = P(s_{\text{high}})$ and $P_{\text{upper}} = P(s_{\text{low}})$.
