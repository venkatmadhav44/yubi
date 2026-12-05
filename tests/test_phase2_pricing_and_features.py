"""Phase 2 tests: exact pricing parity, monotonicity, zero leakage, and matrix pricing."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.generate_sample import main as generate_main
from src.curve_engine import (
    DayCountConvention,
    YieldCurve,
    compute_duration_and_convexity,
    price_from_yield,
    price_from_z_spread,
    ytm_from_price,
    z_spread_from_price,
)
from src.features import build_feature_matrix
from src.schemas import BondStatic, YieldCurvePoint


@pytest.fixture(scope="module")
def sample_curve() -> YieldCurve:
    """Construct a realistic sovereign spot curve for pricing tests."""
    points = [
        YieldCurvePoint(tenor_years=0.25, spot_rate=0.0640),
        YieldCurvePoint(tenor_years=0.50, spot_rate=0.0645),
        YieldCurvePoint(tenor_years=1.00, spot_rate=0.0655),
        YieldCurvePoint(tenor_years=2.00, spot_rate=0.0670),
        YieldCurvePoint(tenor_years=5.00, spot_rate=0.0690),
        YieldCurvePoint(tenor_years=10.0, spot_rate=0.0705),
        YieldCurvePoint(tenor_years=30.0, spot_rate=0.0712),
    ]
    return YieldCurve(points)


def _make_test_bonds() -> list[BondStatic]:
    """Create coupon, zero-coupon, and near-maturity bonds for parity tests."""
    return [
        BondStatic(
            bond_id="COUPON_5Y",
            issuer="Test Bank",
            sector="Financials",
            credit_rating="AA",
            coupon_rate=0.0825,
            coupon_freq=2,
            issue_date=date(2024, 3, 15),
            maturity_date=date(2029, 3, 15),
            face_value=100.0,
            issue_size_cr=1000.0,
            is_callable=False,
        ),
        BondStatic(
            bond_id="ZERO_COUPON_3Y",
            issuer="Test Infra",
            sector="Infrastructure",
            credit_rating="A+",
            coupon_rate=0.0,
            coupon_freq=1,
            issue_date=date(2023, 6, 1),
            maturity_date=date(2028, 6, 1),
            face_value=100.0,
            issue_size_cr=500.0,
            is_callable=False,
        ),
        BondStatic(
            bond_id="NEAR_MATURITY_45D",
            issuer="Test PSU",
            sector="PSU",
            credit_rating="AAA",
            coupon_rate=0.0750,
            coupon_freq=4,
            issue_date=date(2022, 1, 15),
            maturity_date=date(2027, 1, 15),
            face_value=100.0,
            issue_size_cr=2500.0,
            is_callable=False,
        ),
    ]


@pytest.mark.parametrize("day_count", ["ACT/365", "30/360"])
@pytest.mark.parametrize("clean_price", [88.5, 100.0, 106.25])
def test_exact_round_trip_numerical_parity(
    sample_curve: YieldCurve,
    day_count: DayCountConvention,
    clean_price: float,
) -> None:
    """Verify price_from_z_spread(z_spread_from_price(P)) == P and YTM round-trip within 1e-7."""
    settlement = date(2026, 12, 1)
    for bond in _make_test_bonds():
        # Skip deeply unrealistic clean price for 45-day bond if needed, or test realistic range
        z_bps = z_spread_from_price(bond, settlement, sample_curve, clean_price, day_count=day_count)
        reconstructed_z = price_from_z_spread(
            bond, settlement, sample_curve, z_bps, day_count=day_count
        )
        assert abs(reconstructed_z - clean_price) < 1e-7

        ytm = ytm_from_price(bond, settlement, clean_price, day_count=day_count)
        reconstructed_y = price_from_yield(bond, settlement, ytm, day_count=day_count)
        assert abs(reconstructed_y - clean_price) < 1e-7


def test_inverse_price_spread_monotonicity(sample_curve: YieldCurve) -> None:
    """Higher Z-spread and higher YTM must strictly produce lower clean prices."""
    settlement = date(2026, 12, 1)
    for bond in _make_test_bonds():
        p_base = price_from_z_spread(bond, settlement, sample_curve, 120.0)
        p_wide = price_from_z_spread(bond, settlement, sample_curve, 170.0)
        assert p_wide < p_base

        p_y_base = price_from_yield(bond, settlement, 0.080)
        p_y_wide = price_from_yield(bond, settlement, 0.085)
        assert p_y_wide < p_y_base

        dur, conv = compute_duration_and_convexity(bond, settlement, 0.080)
        assert dur > 0.0
        assert conv > 0.0


def test_self_exclusion_in_matrix_pricing(sample_curve: YieldCurve) -> None:
    """A liquid bond must never use itself as one of its own k=5 comparable neighbors."""
    as_of = date(2026, 12, 1)
    target_bond = BondStatic(
        bond_id="BOND_TARGET",
        issuer="Target Corp",
        sector="Financials",
        credit_rating="AA",
        coupon_rate=0.08,
        coupon_freq=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        face_value=100.0,
        issue_size_cr=1000.0,
        is_callable=False,
    )
    peers = [
        BondStatic(
            bond_id=f"PEER_{i}",
            issuer=f"Peer {i}",
            sector="Financials",
            credit_rating="AA",
            coupon_rate=0.08,
            coupon_freq=2,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            face_value=100.0,
            issue_size_cr=1000.0,
            is_callable=False,
        )
        for i in range(5)
    ]

    trade_date = date(2026, 11, 28)
    target_price = price_from_z_spread(target_bond, trade_date, sample_curve, 900.0)
    peer_price = price_from_z_spread(peers[0], trade_date, sample_curve, 100.0)

    trades = [
        {
            "trade_id": "T_TARGET",
            "bond_id": "BOND_TARGET",
            "trade_date": trade_date.isoformat(),
            "clean_price": target_price,
            "yield_to_maturity": ytm_from_price(target_bond, trade_date, target_price),
            "trade_volume_cr": 5.0,
        }
    ]
    for i, p in enumerate(peers):
        trades.append(
            {
                "trade_id": f"T_PEER_{i}",
                "bond_id": p.bond_id,
                "trade_date": trade_date.isoformat(),
                "clean_price": peer_price,
                "yield_to_maturity": ytm_from_price(p, trade_date, peer_price),
                "trade_volume_cr": 5.0,
            }
        )

    feat_df = build_feature_matrix(
        bonds=[target_bond, *peers],
        trades_df=pd.DataFrame(trades),
        curve=sample_curve,
        as_of_date=as_of,
    )
    target_row = feat_df.loc[feat_df["bond_id"] == "BOND_TARGET"].iloc[0]
    assert target_row["own_last_spread_bps"] == pytest.approx(900.0, abs=1e-4)
    assert target_row["comp_spread_mean_bps"] == pytest.approx(100.0, abs=1e-4)


def test_zero_data_leakage_invariant(tmp_path: Path) -> None:
    """Modifying trades strictly after as_of_date must produce bit-for-bit identical features."""
    generate_main(output_dir=tmp_path, seed=42, n_bonds=120, as_of_date_str="2026-12-01")
    with (tmp_path / "yield_curve.csv").open(newline="", encoding="utf-8") as f:
        curve = YieldCurve([YieldCurvePoint(**r) for r in csv.DictReader(f)])

    bonds_df = pd.read_csv(tmp_path / "bonds_universe.csv")
    trades_df = pd.read_csv(tmp_path / "historical_trades.csv")

    as_of = date(2026, 11, 10)
    feat_orig = build_feature_matrix(bonds_df, trades_df, curve, as_of_date=as_of)

    # Corrupt all future trades strictly after as_of_date
    corrupted_trades = trades_df.copy()
    future_mask = pd.to_datetime(corrupted_trades["trade_date"]).dt.date > as_of
    assert future_mask.sum() > 0
    corrupted_trades.loc[future_mask, "clean_price"] = 42.0
    corrupted_trades.loc[future_mask, "yield_to_maturity"] = 0.45

    feat_corrupted = build_feature_matrix(bonds_df, corrupted_trades, curve, as_of_date=as_of)
    pd.testing.assert_frame_equal(feat_orig, feat_corrupted)


def test_end_to_end_feature_generation_on_sample_data(tmp_path: Path) -> None:
    """Feature pipeline runs cleanly on 1,500-bond sample data with zero NaN or inf values."""
    sample_dir = Path("data/sample")
    if not (sample_dir / "bonds_universe.csv").is_file():
        sample_dir = tmp_path
        generate_main(output_dir=sample_dir, seed=42, n_bonds=1500, as_of_date_str="2026-12-01")

    with (sample_dir / "yield_curve.csv").open(newline="", encoding="utf-8") as f:
        curve = YieldCurve([YieldCurvePoint(**r) for r in csv.DictReader(f)])

    bonds_df = pd.read_csv(sample_dir / "bonds_universe.csv")
    trades_df = pd.read_csv(sample_dir / "historical_trades.csv")

    feat_df = build_feature_matrix(
        bonds=bonds_df,
        trades_df=trades_df,
        curve=curve,
        as_of_date=date(2026, 12, 1),
    )

    assert len(feat_df) == len(bonds_df)
    numeric_cols = feat_df.select_dtypes(include=[np.number]).columns
    assert not feat_df[numeric_cols].isna().any().any()
    assert np.isfinite(feat_df[numeric_cols].to_numpy()).all()
