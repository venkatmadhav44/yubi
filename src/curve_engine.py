"""Deterministic fixed-income yield curve, cash-flow schedule, and pricing engine."""

from __future__ import annotations

import calendar
import math
from datetime import date
from typing import Literal, Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from src.schemas import BondStatic, YieldCurvePoint

DayCountConvention = Literal["ACT/365", "30/360"]


def _add_months(d: date, months: int) -> date:
    """Shift a date by an integer number of months, clamping to month end."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def year_fraction(
    start_date: date,
    end_date: date,
    day_count: DayCountConvention = "ACT/365",
) -> float:
    """Compute year fraction between two dates under ACT/365 or 30/360."""
    if end_date <= start_date:
        return 0.0
    if day_count == "ACT/365":
        return (end_date - start_date).days / 365.0
    if day_count == "30/360":
        d1 = min(start_date.day, 30)
        d2 = 30 if (end_date.day == 31 and d1 == 30) else end_date.day
        days_360 = (
            360 * (end_date.year - start_date.year)
            + 30 * (end_date.month - start_date.month)
            + (d2 - d1)
        )
        return days_360 / 360.0
    raise ValueError(f"Unsupported day_count convention: {day_count}")


class YieldCurve:
    """Smooth sovereign spot yield curve with cubic spline interpolation and flat extrapolation."""

    def __init__(self, points: Sequence[YieldCurvePoint]) -> None:
        if not points:
            raise ValueError("YieldCurve requires at least one YieldCurvePoint.")

        sorted_pts = sorted(points, key=lambda p: p.tenor_years)
        tenors = np.array([p.tenor_years for p in sorted_pts], dtype=np.float64)
        rates = np.array([p.spot_rate for p in sorted_pts], dtype=np.float64)

        if np.any(np.diff(tenors) <= 0.0):
            raise ValueError("YieldCurve tenors must be strictly increasing without duplicates.")

        self._tenors = tenors
        self._rates = rates
        self._min_tenor = float(tenors[0])
        self._max_tenor = float(tenors[-1])
        self._spline: CubicSpline | None = (
            CubicSpline(tenors, rates, bc_type="natural") if len(tenors) >= 3 else None
        )

    def spot_rate(self, tenor: float) -> float:
        """Return continuously compounded spot rate at ``tenor`` years (flat-extrapolated)."""
        if tenor <= 0.0:
            raise ValueError(f"Tenor must be strictly positive, got {tenor}.")
        if tenor <= self._min_tenor:
            return float(self._rates[0])
        if tenor >= self._max_tenor:
            return float(self._rates[-1])
        if self._spline is not None:
            return float(self._spline(tenor))
        return float(np.interp(tenor, self._tenors, self._rates))

    def discount_factor(self, tenor: float) -> float:
        """Return continuous discount factor DF(t) = exp(-r(t) * t)."""
        if tenor <= 0.0:
            return 1.0
        r = self.spot_rate(tenor)
        return math.exp(-r * tenor)


def _coupon_schedule_dates(bond: BondStatic) -> list[date]:
    """Generate full coupon payment dates backwards from maturity_date after issue_date."""
    step_months = 12 // bond.coupon_freq
    dates_rev: list[date] = []
    k = 0
    while True:
        cf_date = _add_months(bond.maturity_date, -k * step_months)
        if cf_date <= bond.issue_date:
            break
        dates_rev.append(cf_date)
        k += 1
    dates_rev.reverse()
    return dates_rev


def compute_accrued_interest(
    bond: BondStatic,
    settlement_date: date,
    day_count: DayCountConvention = "ACT/365",
) -> float:
    """Compute accrued interest on ``settlement_date``."""
    if bond.coupon_rate == 0.0 or settlement_date >= bond.maturity_date or settlement_date <= bond.issue_date:
        return 0.0

    schedule = _coupon_schedule_dates(bond)
    prev_date = bond.issue_date
    next_date = bond.maturity_date

    for d in schedule:
        if d > settlement_date:
            next_date = d
            break
        prev_date = d

    period_len = year_fraction(prev_date, next_date, day_count)
    if period_len <= 0.0:
        return 0.0

    elapsed = year_fraction(prev_date, settlement_date, day_count)
    coupon_cf = bond.face_value * (bond.coupon_rate / bond.coupon_freq)
    return coupon_cf * (elapsed / period_len)


def generate_cash_flows(
    bond: BondStatic,
    settlement_date: date,
    day_count: DayCountConvention = "ACT/365",
) -> list[tuple[float, float]]:
    """Compute future (time_years, cash_flow_amount) pairs strictly after ``settlement_date``."""
    if settlement_date >= bond.maturity_date:
        return []

    if bond.coupon_rate == 0.0:
        t_mat = year_fraction(settlement_date, bond.maturity_date, day_count)
        return [(t_mat, float(bond.face_value))] if t_mat > 0.0 else []

    schedule = _coupon_schedule_dates(bond)
    coupon_cf = bond.face_value * (bond.coupon_rate / bond.coupon_freq)
    cash_flows: list[tuple[float, float]] = []

    for cf_date in schedule:
        if cf_date <= settlement_date:
            continue
        t_i = year_fraction(settlement_date, cf_date, day_count)
        amount = coupon_cf + (bond.face_value if cf_date == bond.maturity_date else 0.0)
        cash_flows.append((t_i, float(amount)))

    return cash_flows


def price_from_yield(
    bond: BondStatic,
    settlement_date: date,
    ytm: float,
    day_count: DayCountConvention = "ACT/365",
) -> float:
    """Return exact clean price given a periodic Yield-to-Maturity."""
    cash_flows = generate_cash_flows(bond, settlement_date, day_count=day_count)
    if not cash_flows:
        raise ValueError(
            f"Bond {bond.bond_id} has no remaining cash flows after {settlement_date}."
        )

    freq = bond.coupon_freq
    base = 1.0 + ytm / freq
    if base <= 0.0:
        raise ValueError(f"Invalid YTM {ytm} for coupon frequency {freq}.")

    dirty_price = sum(cf * (base ** (-freq * t_i)) for t_i, cf in cash_flows)
    accrued = compute_accrued_interest(bond, settlement_date, day_count=day_count)
    return float(dirty_price - accrued)


def ytm_from_price(
    bond: BondStatic,
    settlement_date: date,
    clean_price: float,
    day_count: DayCountConvention = "ACT/365",
) -> float:
    """Solve for exact periodic Yield-to-Maturity from clean price using Brent's method."""
    cash_flows = generate_cash_flows(bond, settlement_date, day_count=day_count)
    if not cash_flows:
        raise ValueError(
            f"Bond {bond.bond_id} has no remaining cash flows after {settlement_date}."
        )

    accrued = compute_accrued_interest(bond, settlement_date, day_count=day_count)
    target_dirty = clean_price + accrued
    freq = bond.coupon_freq

    def _dirty_error(y: float) -> float:
        base = 1.0 + y / freq
        dirty = sum(cf * (base ** (-freq * t_i)) for t_i, cf in cash_flows)
        return dirty - target_dirty

    return float(brentq(_dirty_error, -0.50, 2.00, xtol=1e-10, rtol=1e-10, maxiter=100))


def price_from_z_spread(
    bond: BondStatic,
    settlement_date: date,
    curve: YieldCurve,
    z_spread_bps: float,
    day_count: DayCountConvention = "ACT/365",
) -> float:
    """Return clean price by discounting each cash flow at spot_rate(t_i) + z_spread."""
    cash_flows = generate_cash_flows(bond, settlement_date, day_count=day_count)
    if not cash_flows:
        raise ValueError(
            f"Bond {bond.bond_id} has no remaining cash flows after {settlement_date}."
        )

    z = z_spread_bps / 10000.0
    dirty_price = sum(
        cf * math.exp(-(curve.spot_rate(t_i) + z) * t_i) for t_i, cf in cash_flows
    )
    accrued = compute_accrued_interest(bond, settlement_date, day_count=day_count)
    return float(dirty_price - accrued)


def z_spread_from_price(
    bond: BondStatic,
    settlement_date: date,
    curve: YieldCurve,
    clean_price: float,
    day_count: DayCountConvention = "ACT/365",
) -> float:
    """Solve for exact Z-spread in basis points (bps) from clean price using Brent's method."""
    cash_flows = generate_cash_flows(bond, settlement_date, day_count=day_count)
    if not cash_flows:
        raise ValueError(
            f"Bond {bond.bond_id} has no remaining cash flows after {settlement_date}."
        )

    accrued = compute_accrued_interest(bond, settlement_date, day_count=day_count)
    target_dirty = clean_price + accrued
    spot_rates = [curve.spot_rate(t_i) for t_i, _ in cash_flows]

    def _dirty_error(z_bps: float) -> float:
        z = z_bps / 10000.0
        dirty = sum(
            cf * math.exp(-(r_i + z) * t_i)
            for (t_i, cf), r_i in zip(cash_flows, spot_rates)
        )
        return dirty - target_dirty

    return float(brentq(_dirty_error, -5000.0, 20000.0, xtol=1e-10, rtol=1e-10, maxiter=100))


def compute_duration_and_convexity(
    bond: BondStatic,
    settlement_date: date,
    ytm: float,
    day_count: DayCountConvention = "ACT/365",
) -> tuple[float, float]:
    """Compute analytical Modified Duration and Convexity under periodic compounding."""
    cash_flows = generate_cash_flows(bond, settlement_date, day_count=day_count)
    if not cash_flows:
        raise ValueError(
            f"Bond {bond.bond_id} has no remaining cash flows after {settlement_date}."
        )

    freq = bond.coupon_freq
    base = 1.0 + ytm / freq
    if base <= 0.0:
        raise ValueError(f"Invalid YTM {ytm} for coupon frequency {freq}.")

    dirty_price = 0.0
    weighted_t = 0.0
    weighted_t2 = 0.0

    for t_i, cf in cash_flows:
        pv_i = cf * (base ** (-freq * t_i))
        dirty_price += pv_i
        weighted_t += t_i * pv_i
        weighted_t2 += t_i * (t_i + 1.0 / freq) * pv_i

    mod_duration = weighted_t / (dirty_price * base)
    convexity = weighted_t2 / (dirty_price * (base ** 2))
    return float(mod_duration), float(convexity)
