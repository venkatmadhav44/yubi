"""Automated pytest suite validating Phase 1 schemas and synthetic market invariants."""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st
from pydantic import ValidationError

from data.generate_sample import main as generate_main
from data.generate_sample import nelson_siegel_spot_rate
from src.schemas import BondStatic, TradeRecord, ValuationOutput, YieldCurvePoint

AS_OF_DATE = date(2026, 12, 1)


@pytest.fixture(scope="module")
def sample_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate deterministic synthetic market data into a temporary directory."""
    out_dir = tmp_path_factory.mktemp("sample_market")
    generate_main(output_dir=out_dir, seed=42, n_bonds=1500, as_of_date_str=AS_OF_DATE.isoformat())
    return out_dir


def test_generated_csvs_pass_pydantic_validation(sample_data_dir: Path) -> None:
    """Every row in the 3 generated CSVs must pass strict Pydantic v2 validation."""
    with (sample_data_dir / "yield_curve.csv").open(newline="", encoding="utf-8") as f:
        yc_points = [YieldCurvePoint(**row) for row in csv.DictReader(f)]
    assert len(yc_points) == 10

    with (sample_data_dir / "bonds_universe.csv").open(newline="", encoding="utf-8") as f:
        bonds = [BondStatic(**row) for row in csv.DictReader(f)]
    assert len(bonds) == 1500

    with (sample_data_dir / "historical_trades.csv").open(newline="", encoding="utf-8") as f:
        trades = [TradeRecord(**row) for row in csv.DictReader(f)]
    assert len(trades) > 10_000


def test_credit_spread_monotonicity(sample_data_dir: Path) -> None:
    """Average observed credit spread must increase strictly as rating degrades: AAA < AA < A < BBB."""
    bonds_df = pd.read_csv(sample_data_dir / "bonds_universe.csv")
    trades_df = pd.read_csv(sample_data_dir / "historical_trades.csv")

    merged = trades_df.merge(
        bonds_df[["bond_id", "credit_rating", "maturity_date"]],
        on="bond_id",
        how="inner",
    )
    trade_dates = pd.to_datetime(merged["trade_date"])
    maturity_dates = pd.to_datetime(merged["maturity_date"])
    years_to_mat = (maturity_dates - trade_dates).dt.days / 365.25

    rf_rates = years_to_mat.apply(nelson_siegel_spot_rate)
    merged["spread_bps"] = (merged["yield_to_maturity"] - rf_rates) * 10_000.0

    avg_spread_by_rating = merged.groupby("credit_rating")["spread_bps"].mean()
    assert avg_spread_by_rating["AAA"] < avg_spread_by_rating["AA"]
    assert avg_spread_by_rating["AA"] < avg_spread_by_rating["A"]
    assert avg_spread_by_rating["A"] < avg_spread_by_rating["BBB"]


def test_bimodal_liquidity_and_zero_trade_bonds(sample_data_dir: Path) -> None:
    """Illiquid bonds must have much higher days_since_last_trade, and some bonds have 0 trades."""
    bonds_df = pd.read_csv(sample_data_dir / "bonds_universe.csv")
    trades_df = pd.read_csv(sample_data_dir / "historical_trades.csv")

    trade_stats = (
        trades_df.groupby("bond_id")
        .agg(
            trade_count=("trade_id", "count"),
            last_trade_date=("trade_date", "max"),
        )
        .reset_index()
    )
    universe = bonds_df[["bond_id"]].merge(trade_stats, on="bond_id", how="left")
    universe["trade_count"] = universe["trade_count"].fillna(0).astype(int)

    # Some bonds must have zero trades in the 180-day window
    zero_trade_bonds = universe[universe["trade_count"] == 0]
    assert len(zero_trade_bonds) > 0

    def _days_since(val: object) -> int:
        if pd.isna(val):
            return 181
        return (AS_OF_DATE - date.fromisoformat(str(val))).days

    universe["days_since_last_trade"] = universe["last_trade_date"].apply(_days_since)

    liquid = universe[universe["trade_count"] >= 15]
    illiquid = universe[universe["trade_count"] <= 3]

    # Roughly 35% liquid, 65% illiquid
    assert 0.25 <= len(liquid) / len(universe) <= 0.45
    assert 0.55 <= len(illiquid) / len(universe) <= 0.75

    # Illiquid bonds have significantly higher days_since_last_trade than liquid bonds
    assert liquid["days_since_last_trade"].max() <= 5
    assert illiquid["days_since_last_trade"].min() >= 30
    assert illiquid["days_since_last_trade"].mean() > liquid["days_since_last_trade"].mean() + 50.0


def test_regime_shift_spread_widening_in_last_20_days(sample_data_dir: Path) -> None:
    """BBB and lower ratings must exhibit spread widening in the final 20 days."""
    bonds_df = pd.read_csv(sample_data_dir / "bonds_universe.csv")
    trades_df = pd.read_csv(sample_data_dir / "historical_trades.csv")
    merged = trades_df.merge(
        bonds_df[["bond_id", "credit_rating", "maturity_date"]],
        on="bond_id",
        how="inner",
    )

    trade_dates = pd.to_datetime(merged["trade_date"])
    maturity_dates = pd.to_datetime(merged["maturity_date"])
    years_to_mat = (maturity_dates - trade_dates).dt.days / 365.25
    rf_rates = years_to_mat.apply(nelson_siegel_spot_rate)
    merged["spread_bps"] = (merged["yield_to_maturity"] - rf_rates) * 10_000.0

    shock_cutoff = pd.Timestamp(AS_OF_DATE - timedelta(days=20))
    bbb_lower = merged[merged["credit_rating"].isin(["BBB", "BBB-", "BB", "CCC"])]

    pre_shock = bbb_lower[pd.to_datetime(bbb_lower["trade_date"]) < shock_cutoff]["spread_bps"].mean()
    post_shock = bbb_lower[pd.to_datetime(bbb_lower["trade_date"]) >= shock_cutoff]["spread_bps"].mean()
    assert post_shock > pre_shock + 25.0


def test_deterministic_generation(tmp_path: Path) -> None:
    """Running the generator twice with the same seed must yield byte-identical CSVs."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    generate_main(output_dir=dir_a, seed=42, n_bonds=100, as_of_date_str=AS_OF_DATE.isoformat())
    generate_main(output_dir=dir_b, seed=42, n_bonds=100, as_of_date_str=AS_OF_DATE.isoformat())

    for fname in ("yield_curve.csv", "bonds_universe.csv", "historical_trades.csv"):
        assert (dir_a / fname).read_text(encoding="utf-8") == (dir_b / fname).read_text(encoding="utf-8")


def test_valuation_output_raises_on_inverted_price_interval() -> None:
    """ValuationOutput must raise ValidationError if price_lower > predicted_clean_price."""
    with pytest.raises(ValidationError, match="Price interval invariant violated"):
        ValuationOutput(
            bond_id="BOND_0001",
            as_of_date=AS_OF_DATE,
            predicted_spread_bps=120.0,
            spread_lower_bps=100.0,
            spread_upper_bps=140.0,
            predicted_clean_price=98.50,
            price_lower=99.10,
            price_upper=100.50,
            confidence_level=0.90,
            days_since_last_trade=45,
        )


def test_valuation_output_raises_on_inverted_spread_interval() -> None:
    """ValuationOutput must raise ValidationError if spread_lower_bps > predicted_spread_bps."""
    with pytest.raises(ValidationError, match="Spread interval invariant violated"):
        ValuationOutput(
            bond_id="BOND_0001",
            as_of_date=AS_OF_DATE,
            predicted_spread_bps=120.0,
            spread_lower_bps=125.0,
            spread_upper_bps=140.0,
            predicted_clean_price=98.50,
            price_lower=97.00,
            price_upper=100.00,
            confidence_level=0.90,
            days_since_last_trade=45,
        )


def test_bond_static_rejects_maturity_before_issue() -> None:
    """BondStatic must reject maturity_date <= issue_date."""
    with pytest.raises(ValidationError, match="maturity_date"):
        BondStatic(
            bond_id="BOND_BAD",
            issuer="Test Issuer",
            sector="Financials",
            credit_rating="AAA",
            coupon_rate=0.075,
            coupon_freq=2,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2025, 1, 1),
            face_value=100.0,
            issue_size_cr=500.0,
            is_callable=False,
        )


@given(
    pred_price=st.floats(min_value=50.0, max_value=150.0, allow_nan=False, allow_infinity=False),
    half_width=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    pred_spread=st.floats(min_value=10.0, max_value=1500.0, allow_nan=False, allow_infinity=False),
    spread_hw=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
def test_valuation_output_valid_intervals_hypothesis(
    pred_price: float,
    half_width: float,
    pred_spread: float,
    spread_hw: float,
) -> None:
    """Property-based check that valid non-crossing intervals always construct cleanly."""
    val = ValuationOutput(
        bond_id="BOND_HYP",
        as_of_date=AS_OF_DATE,
        predicted_spread_bps=pred_spread,
        spread_lower_bps=pred_spread - spread_hw,
        spread_upper_bps=pred_spread + spread_hw,
        predicted_clean_price=pred_price,
        price_lower=pred_price - half_width,
        price_upper=pred_price + half_width,
        confidence_level=0.90,
        days_since_last_trade=10,
    )
    assert val.price_lower <= val.predicted_clean_price <= val.price_upper
    assert val.spread_lower_bps <= val.predicted_spread_bps <= val.spread_upper_bps
