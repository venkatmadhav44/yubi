"""Phase 3 tests: Liquidity-Adaptive CQR calibration, invariants, and adversarial stress."""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from data.generate_sample import main as generate_main
from src.curve_engine import YieldCurve, price_from_z_spread
from src.features import build_feature_matrix
from src.invariants import (
    compute_calibration_metrics,
    compute_no_arbitrage_ceiling,
    enforce_no_arbitrage_bounds,
    verify_illiquidity_uncertainty_scaling,
    verify_interval_ordering,
    verify_no_arbitrage_bounds,
)
from src.pipeline import _fast_enrich_z_spreads, build_causal_historical_dataset
from src.schemas import BondStatic, TradeRecord, ValuationOutput, YieldCurvePoint
from src.valuation_model import IlliquidBondValuationEngine

AS_OF_DATE = date(2026, 12, 1)


@pytest.fixture(scope="module")
def market_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Load or generate sample market data and build causal historical dataset once."""
    sample_dir = Path("data/sample")
    if not (sample_dir / "bonds_universe.csv").is_file():
        sample_dir = tmp_path_factory.mktemp("phase3_market")
        generate_main(output_dir=sample_dir, seed=42, n_bonds=1500, as_of_date_str=AS_OF_DATE.isoformat())

    with (sample_dir / "yield_curve.csv").open(newline="", encoding="utf-8") as f:
        yc_points = [YieldCurvePoint(**r) for r in csv.DictReader(f)]
    curve = YieldCurve(yc_points)

    with (sample_dir / "bonds_universe.csv").open(newline="", encoding="utf-8") as f:
        bonds = [BondStatic(**r) for r in csv.DictReader(f)]
    bonds_by_id = {b.bond_id: b for b in bonds}

    with (sample_dir / "historical_trades.csv").open(newline="", encoding="utf-8") as f:
        trades_validated = [TradeRecord(**r) for r in csv.DictReader(f)]
    trades_df = pd.DataFrame([t.model_dump() for t in trades_validated])
    trades_df["trade_date"] = trades_df["trade_date"].astype(str)

    enriched = _fast_enrich_z_spreads(trades_df, bonds_by_id, curve)
    hist_df = build_causal_historical_dataset(bonds_by_id, enriched, curve)
    return {
        "curve": curve,
        "bonds": bonds,
        "bonds_by_id": bonds_by_id,
        "enriched_trades": enriched,
        "hist_df": hist_df,
    }


@settings(max_examples=50, deadline=None)
@given(
    s_mid=st.floats(min_value=-50.0, max_value=1500.0, allow_nan=False, allow_infinity=False),
    hw=st.floats(min_value=0.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    mat_days=st.integers(min_value=30, max_value=5000),
    coupon=st.floats(min_value=0.0, max_value=0.12, allow_nan=False, allow_infinity=False),
    staleness=st.integers(min_value=0, max_value=999),
)
def test_property_based_invariants_hypothesis(
    s_mid: float,
    hw: float,
    mat_days: int,
    coupon: float,
    staleness: int,
) -> None:
    """Arbitrary spreads, coupons, maturities, and staleness never violate ordering or ceilings."""
    curve = YieldCurve(
        [
            YieldCurvePoint(tenor_years=0.25, spot_rate=0.064),
            YieldCurvePoint(tenor_years=5.0, spot_rate=0.069),
            YieldCurvePoint(tenor_years=30.0, spot_rate=0.071),
        ]
    )
    bond = BondStatic(
        bond_id="HYP_BOND",
        issuer="Hyp Issuer",
        sector="Financials",
        credit_rating="AA",
        coupon_rate=coupon,
        coupon_freq=2,
        issue_date=AS_OF_DATE - timedelta(days=365),
        maturity_date=AS_OF_DATE + timedelta(days=mat_days),
        face_value=100.0,
        issue_size_cr=500.0,
        is_callable=False,
    )
    s_low = s_mid - hw
    s_high = s_mid + hw

    p_low = price_from_z_spread(bond, AS_OF_DATE, curve, s_high)
    p_mid = price_from_z_spread(bond, AS_OF_DATE, curve, s_mid)
    p_high = price_from_z_spread(bond, AS_OF_DATE, curve, s_low)

    s_low, s_mid, s_high, p_low, p_mid, p_high = enforce_no_arbitrage_bounds(
        bond, AS_OF_DATE, curve, s_low, s_mid, s_high, p_low, p_mid, p_high
    )
    val = ValuationOutput(
        bond_id=bond.bond_id,
        as_of_date=AS_OF_DATE,
        predicted_spread_bps=s_mid,
        spread_lower_bps=s_low,
        spread_upper_bps=s_high,
        predicted_clean_price=p_mid,
        price_lower=p_low,
        price_upper=p_high,
        confidence_level=0.90,
        days_since_last_trade=staleness,
    )
    ceiling = compute_no_arbitrage_ceiling(bond, AS_OF_DATE)
    assert 0.01 <= val.price_lower <= val.predicted_clean_price <= val.price_upper
    assert val.price_upper <= ceiling + 1e-6


def test_empirical_calibration_guarantee_under_regime_shift(
    market_artifacts: dict[str, object],
) -> None:
    """CQR must achieve >= 0.85 out-of-sample coverage and outperform uncalibrated quantiles."""
    curve: YieldCurve = market_artifacts["curve"]  # type: ignore[assignment]
    bonds_by_id: dict[str, BondStatic] = market_artifacts["bonds_by_id"]  # type: ignore[assignment]
    hist_df: pd.DataFrame = market_artifacts["hist_df"]  # type: ignore[assignment]

    unique_dates = sorted(hist_df["trade_date"].unique())
    cutoff = unique_dates[int(len(unique_dates) * 0.90)]
    dev_df = hist_df[hist_df["trade_date"] < cutoff].copy()
    test_df = hist_df[hist_df["trade_date"] >= cutoff].copy()

    engine = IlliquidBondValuationEngine(alpha=0.10, random_state=42)
    engine.fit(dev_df)

    # Calibrated CQR predictions
    s_low_cqr, s_mid_cqr, s_high_cqr = engine.predict_spread_intervals(test_df)
    # Uncalibrated raw quantile predictions
    s_low_raw, s_mid_raw, s_high_raw = engine.predict_raw_quantiles(test_df)

    def _map_prices(sl: np.ndarray, sm: np.ndarray, sh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pl = np.empty(len(test_df), dtype=np.float64)
        pm = np.empty(len(test_df), dtype=np.float64)
        ph = np.empty(len(test_df), dtype=np.float64)
        for i, row in enumerate(test_df.itertuples(index=False)):
            b = bonds_by_id[str(row.bond_id)]
            t_d = date.fromisoformat(str(row.trade_date))
            pl[i] = price_from_z_spread(b, t_d, curve, float(sh[i]))
            pm[i] = price_from_z_spread(b, t_d, curve, float(sm[i]))
            ph[i] = price_from_z_spread(b, t_d, curve, float(sl[i]))
        return pl, pm, ph

    p_low_cqr, p_mid_cqr, p_high_cqr = _map_prices(s_low_cqr, s_mid_cqr, s_high_cqr)
    p_low_raw, p_mid_raw, p_high_raw = _map_prices(s_low_raw, s_mid_raw, s_high_raw)

    cqr_metrics = compute_calibration_metrics(
        y_true_price=test_df["clean_price"].to_numpy(dtype=np.float64),
        p_low=p_low_cqr,
        p_mid=p_mid_cqr,
        p_high=p_high_cqr,
        y_true_spread_bps=test_df["z_spread_bps"].to_numpy(dtype=np.float64),
        s_low=s_low_cqr,
        s_mid=s_mid_cqr,
        s_high=s_high_cqr,
        days_since_last_trade=test_df["days_since_last_trade"].to_numpy(dtype=np.int64),
        alpha=0.10,
    )
    raw_metrics = compute_calibration_metrics(
        y_true_price=test_df["clean_price"].to_numpy(dtype=np.float64),
        p_low=p_low_raw,
        p_mid=p_mid_raw,
        p_high=p_high_raw,
        y_true_spread_bps=test_df["z_spread_bps"].to_numpy(dtype=np.float64),
        s_low=s_low_raw,
        s_mid=s_mid_raw,
        s_high=s_high_raw,
        days_since_last_trade=test_df["days_since_last_trade"].to_numpy(dtype=np.int64),
        alpha=0.10,
    )

    assert float(cqr_metrics["picp"]) >= 0.85  # type: ignore[arg-type]
    assert float(cqr_metrics["picp"]) >= float(raw_metrics["picp"])  # type: ignore[arg-type]


def test_liquidity_uncertainty_monotonicity_universe(
    market_artifacts: dict[str, object],
) -> None:
    """Illiquid bonds (>=60d) must have strictly wider spread intervals than liquid bonds (<=7d)."""
    curve: YieldCurve = market_artifacts["curve"]  # type: ignore[assignment]
    bonds: list[BondStatic] = market_artifacts["bonds"]  # type: ignore[assignment]
    bonds_by_id: dict[str, BondStatic] = market_artifacts["bonds_by_id"]  # type: ignore[assignment]
    enriched: pd.DataFrame = market_artifacts["enriched_trades"]  # type: ignore[assignment]
    hist_df: pd.DataFrame = market_artifacts["hist_df"]  # type: ignore[assignment]

    engine = IlliquidBondValuationEngine(alpha=0.10, random_state=42).fit(hist_df)
    feat_df = build_feature_matrix(bonds, enriched, curve, as_of_date=AS_OF_DATE)
    valuations = engine.predict_valuations(feat_df, bonds_by_id, curve, AS_OF_DATE)

    verify_interval_ordering(valuations)
    verify_no_arbitrage_bounds(valuations, bonds_by_id, AS_OF_DATE)
    audit = verify_illiquidity_uncertainty_scaling(valuations)
    assert audit["illiquid_mean_spread_width_bps"] > audit["liquid_mean_spread_width_bps"]


def test_adversarial_stress_scenarios(market_artifacts: dict[str, object]) -> None:
    """Test zero-history bonds, 3-day pull-to-par bonds, and +250 bps curve shock."""
    curve: YieldCurve = market_artifacts["curve"]  # type: ignore[assignment]
    enriched: pd.DataFrame = market_artifacts["enriched_trades"]  # type: ignore[assignment]
    hist_df: pd.DataFrame = market_artifacts["hist_df"]  # type: ignore[assignment]

    engine = IlliquidBondValuationEngine(alpha=0.10, random_state=42).fit(hist_df)

    # 1. Zero historical trades (days_since_last_trade = 999) + 2. Bond maturing in 3 days
    zero_trade_bond = BondStatic(
        bond_id="ADV_ZERO_TRADE",
        issuer="Adversarial Corp",
        sector="Infrastructure",
        credit_rating="BBB",
        coupon_rate=0.09,
        coupon_freq=2,
        issue_date=date(2023, 1, 1),
        maturity_date=date(2030, 1, 1),
        face_value=100.0,
        issue_size_cr=100.0,
        is_callable=False,
    )
    near_mat_bond = BondStatic(
        bond_id="ADV_3D_MATURITY",
        issuer="Short Term PSU",
        sector="PSU",
        credit_rating="AAA",
        coupon_rate=0.075,
        coupon_freq=2,
        issue_date=date(2021, 12, 4),
        maturity_date=AS_OF_DATE + timedelta(days=3),
        face_value=100.0,
        issue_size_cr=1500.0,
        is_callable=False,
    )

    adv_bonds = [zero_trade_bond, near_mat_bond]
    adv_by_id = {b.bond_id: b for b in adv_bonds}

    # Include liquid peers from sample data so matrix pricing has neighbors
    sample_bonds: list[BondStatic] = market_artifacts["bonds"]  # type: ignore[assignment]
    all_bonds = adv_bonds + sample_bonds[:200]
    all_by_id = {b.bond_id: b for b in all_bonds}

    # 3. Extreme +250 bps parallel shift in yield curve
    shocked_curve = YieldCurve(
        [
            YieldCurvePoint(tenor_years=t, spot_rate=curve.spot_rate(t) + 0.0250)
            for t in [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0]
        ]
    )

    subset_trades = enriched[enriched["bond_id"].isin(all_by_id.keys())].copy()
    feat_df = build_feature_matrix(all_bonds, subset_trades, shocked_curve, as_of_date=AS_OF_DATE)
    adv_feat = feat_df[feat_df["bond_id"].isin(adv_by_id.keys())].copy()

    valuations = engine.predict_valuations(adv_feat, adv_by_id, shocked_curve, AS_OF_DATE)
    assert len(valuations) == 2
    verify_interval_ordering(valuations)
    verify_no_arbitrage_bounds(valuations, adv_by_id, AS_OF_DATE)

    val_map = {v.bond_id: v for v in valuations}
    assert val_map["ADV_ZERO_TRADE"].days_since_last_trade == 999
    # 3-day pull-to-par bond must price very close to par (100.0)
    assert 98.0 <= val_map["ADV_3D_MATURITY"].predicted_clean_price <= 102.0
