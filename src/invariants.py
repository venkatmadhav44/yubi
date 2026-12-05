"""Non-negotiable financial invariants, no-arbitrage guardrails, and calibration metrics."""

from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np

from src.curve_engine import (
    YieldCurve,
    compute_accrued_interest,
    generate_cash_flows,
    z_spread_from_price,
)
from src.schemas import BondStatic, ValuationOutput


def compute_no_arbitrage_ceiling(bond: BondStatic, settlement_date: date) -> float:
    """Compute undiscounted sum of remaining cash flows minus accrued interest."""
    cash_flows = generate_cash_flows(bond, settlement_date)
    if not cash_flows:
        return bond.face_value
    accrued = compute_accrued_interest(bond, settlement_date)
    return float(sum(cf for _, cf in cash_flows) - accrued)


def enforce_no_arbitrage_bounds(
    bond: BondStatic,
    settlement_date: date,
    curve: YieldCurve,
    s_low: float,
    s_mid: float,
    s_high: float,
    p_low: float,
    p_mid: float,
    p_high: float,
    price_floor: float = 0.01,
) -> tuple[float, float, float, float, float, float]:
    """Project price/spread bounds onto physical no-arbitrage cash-flow limits."""
    p_ceiling = compute_no_arbitrage_ceiling(bond, settlement_date)
    p_ceiling = max(price_floor, p_ceiling)

    if p_high > p_ceiling:
        p_high = p_ceiling
        s_low = z_spread_from_price(bond, settlement_date, curve, p_high)
    if p_mid > p_ceiling:
        p_mid = p_ceiling
        s_mid = z_spread_from_price(bond, settlement_date, curve, p_mid)
    if p_low > p_ceiling:
        p_low = p_ceiling
        s_high = z_spread_from_price(bond, settlement_date, curve, p_low)

    if p_low < price_floor:
        p_low = price_floor
        s_high = z_spread_from_price(bond, settlement_date, curve, p_low)
    if p_mid < price_floor:
        p_mid = price_floor
        s_mid = z_spread_from_price(bond, settlement_date, curve, p_mid)
    if p_high < price_floor:
        p_high = price_floor
        s_low = z_spread_from_price(bond, settlement_date, curve, p_high)

    # Guarantee strict ordering despite any 1e-12 floating-point solver tolerances
    p_low = min(p_low, p_mid)
    p_high = max(p_high, p_mid)
    s_low = min(s_low, s_mid)
    s_high = max(s_high, s_mid)

    return s_low, s_mid, s_high, p_low, p_mid, p_high


def verify_interval_ordering(valuations: Sequence[ValuationOutput]) -> None:
    """Assert 100% compliance with price and spread interval ordering invariants."""
    for v in valuations:
        if not (v.spread_lower_bps <= v.predicted_spread_bps <= v.spread_upper_bps):
            raise AssertionError(f"Spread interval ordering violated for {v.bond_id}.")
        if not (v.price_lower <= v.predicted_clean_price <= v.price_upper):
            raise AssertionError(f"Price interval ordering violated for {v.bond_id}.")


def verify_no_arbitrage_bounds(
    valuations: Sequence[ValuationOutput],
    bonds_by_id: dict[str, BondStatic],
    as_of_date: date,
) -> None:
    """Assert physical price floor (>= 0.01) and undiscounted cash-flow ceiling."""
    for v in valuations:
        if v.price_lower < 0.01:
            raise AssertionError(f"Price floor violated for {v.bond_id}: {v.price_lower}")
        bond = bonds_by_id[v.bond_id]
        if not bond.is_callable:
            ceiling = compute_no_arbitrage_ceiling(bond, as_of_date)
            if v.price_upper > ceiling + 1e-3:
                raise AssertionError(
                    f"No-arbitrage ceiling violated for {v.bond_id}: "
                    f"price_upper={v.price_upper} > ceiling={ceiling}"
                )


def verify_illiquidity_uncertainty_scaling(
    valuations: Sequence[ValuationOutput],
) -> dict[str, float]:
    """Assert stale illiquid bonds (>60d) have wider mean spread intervals than liquid bonds (<=7d)."""
    liquid_widths = [
        v.spread_upper_bps - v.spread_lower_bps
        for v in valuations
        if v.days_since_last_trade <= 7
    ]
    illiquid_widths = [
        v.spread_upper_bps - v.spread_lower_bps
        for v in valuations
        if v.days_since_last_trade > 60
    ]

    if not liquid_widths or not illiquid_widths:
        raise AssertionError("Both liquid (<=7d) and illiquid (>60d) bonds are required.")

    liquid_mean = float(np.mean(liquid_widths))
    illiquid_mean = float(np.mean(illiquid_widths))

    if illiquid_mean <= liquid_mean:
        raise AssertionError(
            f"Illiquidity uncertainty scaling violated: "
            f"illiquid_mean={illiquid_mean:.2f} bps <= liquid_mean={liquid_mean:.2f} bps"
        )

    return {
        "liquid_mean_spread_width_bps": round(liquid_mean, 4),
        "illiquid_mean_spread_width_bps": round(illiquid_mean, 4),
        "width_ratio_illiquid_to_liquid": round(illiquid_mean / max(1e-9, liquid_mean), 4),
    }


def compute_calibration_metrics(
    y_true_price: np.ndarray,
    p_low: np.ndarray,
    p_mid: np.ndarray,
    p_high: np.ndarray,
    y_true_spread_bps: np.ndarray,
    s_low: np.ndarray,
    s_mid: np.ndarray,
    s_high: np.ndarray,
    days_since_last_trade: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, object]:
    """Compute PICP, MPIW, Winkler score, point MAE/RMSE, and liquidity-bucketed coverage."""
    covered = (y_true_price >= p_low) & (y_true_price <= p_high)
    price_widths = p_high - p_low
    spread_widths = s_high - s_low

    below_miss = np.maximum(0.0, p_low - y_true_price)
    above_miss = np.maximum(0.0, y_true_price - p_high)
    winkler = price_widths + (2.0 / alpha) * (below_miss + above_miss)

    price_err = y_true_price - p_mid
    spread_err = y_true_spread_bps - s_mid

    buckets = {
        "liquid_le_7d": days_since_last_trade <= 7,
        "moderate_8_to_60d": (days_since_last_trade > 7) & (days_since_last_trade <= 60),
        "illiquid_gt_60d": days_since_last_trade > 60,
    }
    bucket_metrics: dict[str, dict[str, float | int]] = {}
    for name, mask in buckets.items():
        cnt = int(np.sum(mask))
        if cnt == 0:
            bucket_metrics[name] = {
                "count": 0,
                "picp": 0.0,
                "mpiw_price": 0.0,
                "mpiw_spread_bps": 0.0,
            }
        else:
            bucket_metrics[name] = {
                "count": cnt,
                "picp": round(float(np.mean(covered[mask])), 4),
                "mpiw_price": round(float(np.mean(price_widths[mask])), 4),
                "mpiw_spread_bps": round(float(np.mean(spread_widths[mask])), 4),
            }

    return {
        "n_samples": int(len(y_true_price)),
        "target_coverage": round(1.0 - alpha, 4),
        "picp": round(float(np.mean(covered)), 4),
        "mpiw_price": round(float(np.mean(price_widths)), 4),
        "mpiw_spread_bps": round(float(np.mean(spread_widths)), 4),
        "winkler_score": round(float(np.mean(winkler)), 4),
        "point_mae_price": round(float(np.mean(np.abs(price_err))), 4),
        "point_rmse_price": round(float(np.sqrt(np.mean(price_err**2))), 4),
        "point_mae_spread_bps": round(float(np.mean(np.abs(spread_err))), 4),
        "coverage_by_liquidity_bucket": bucket_metrics,
    }
