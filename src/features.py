"""Point-in-time matrix pricing and liquidity feature engineering pipeline."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Final

import numpy as np
import pandas as pd

from src.curve_engine import (
    YieldCurve,
    compute_duration_and_convexity,
    year_fraction,
    z_spread_from_price,
)
from src.schemas import BondStatic, SectorType

RATING_TO_NUMERIC: Final[dict[str, int]] = {
    "AAA": 1,
    "AA+": 2,
    "AA": 3,
    "AA-": 4,
    "A+": 5,
    "A": 6,
    "BBB+": 7,
    "BBB": 8,
    "BBB-": 9,
    "BB": 10,
    "CCC": 11,
}

SECTORS: Final[tuple[SectorType, ...]] = (
    "Financials",
    "Energy",
    "Infrastructure",
    "Manufacturing",
    "Telecom",
    "PSU",
)


def _to_date(val: object) -> date:
    """Parse ISO date string or datetime/date object into ``datetime.date``."""
    if isinstance(val, date) and not hasattr(val, "hour"):
        return val
    return date.fromisoformat(str(val)[:10])


def enrich_trades_with_z_spread(
    trades_df: pd.DataFrame,
    bonds_by_id: dict[str, BondStatic],
    curve: YieldCurve,
) -> pd.DataFrame:
    """Compute observed Z-spread (bps) for each historical trade via exact DCF inversion."""
    if trades_df.empty:
        out = trades_df.copy()
        out["z_spread_bps"] = pd.Series(dtype=np.float64)
        return out

    enriched = trades_df.copy()
    if "z_spread_bps" in enriched.columns:
        return enriched

    spreads = np.empty(len(enriched), dtype=np.float64)
    for i, row in enumerate(enriched.itertuples(index=False)):
        bond = bonds_by_id[str(row.bond_id)]
        t_date = _to_date(row.trade_date)
        spreads[i] = z_spread_from_price(
            bond=bond,
            settlement_date=t_date,
            curve=curve,
            clean_price=float(row.clean_price),
        )
    enriched["z_spread_bps"] = spreads
    return enriched


def _compute_liquid_peer_table(
    causal_trades: pd.DataFrame,
    target_date: date,
    lookback_days: int,
    bonds_by_id: dict[str, BondStatic],
    curve: YieldCurve,
) -> pd.DataFrame:
    """Compute recency-weighted Z-spread and structural coordinates for recently traded bonds."""
    window_start = target_date - timedelta(days=lookback_days)
    recent = causal_trades[
        (causal_trades["trade_date_obj"] >= window_start)
        & (causal_trades["trade_date_obj"] <= target_date)
    ]
    if recent.empty:
        return pd.DataFrame(
            columns=["bond_id", "rating_num", "sector", "duration", "recency_spread_bps"]
        )

    age_days = np.array(
        [(target_date - d).days for d in recent["trade_date_obj"]], dtype=np.float64
    )
    weights = np.exp(-age_days / 5.0)

    tmp = pd.DataFrame(
        {
            "bond_id": recent["bond_id"].values,
            "weighted_spread": recent["z_spread_bps"].values * weights,
            "weight": weights,
        }
    )
    agg = tmp.groupby("bond_id", as_index=False).sum()
    agg["recency_spread_bps"] = agg["weighted_spread"] / agg["weight"]

    rows: list[dict[str, object]] = []
    for row in agg.itertuples(index=False):
        b = bonds_by_id[str(row.bond_id)]
        ttm = year_fraction(target_date, b.maturity_date, "ACT/365")
        if ttm <= 0.0:
            continue
        ytm_proxy = curve.spot_rate(ttm) + float(row.recency_spread_bps) / 10000.0
        ytm_proxy = max(0.005, ytm_proxy)
        dur, _ = compute_duration_and_convexity(b, target_date, ytm_proxy)
        rows.append(
            {
                "bond_id": b.bond_id,
                "rating_num": float(RATING_TO_NUMERIC[b.credit_rating]),
                "sector": b.sector,
                "duration": dur,
                "recency_spread_bps": float(row.recency_spread_bps),
            }
        )
    return pd.DataFrame(rows)


def _matrix_price_neighbors(
    target_bond_id: str,
    target_rating_num: float,
    target_sector: str,
    target_duration: float,
    peer_table: pd.DataFrame,
    k: int = 5,
) -> tuple[float, float, float]:
    """Find k nearest liquid peers (excluding target_bond_id) and compute weighted spread stats."""
    peers = peer_table[peer_table["bond_id"] != target_bond_id]
    if peers.empty:
        return 0.0, 0.0, 999.0

    rating_dist = np.abs(peers["rating_num"].to_numpy(dtype=np.float64) - target_rating_num)
    sector_penalty = np.where(peers["sector"].to_numpy() == target_sector, 0.0, 1.5)
    dur_dist = np.abs(peers["duration"].to_numpy(dtype=np.float64) - target_duration)
    distances = rating_dist + sector_penalty + dur_dist

    k_eff = min(k, len(distances))
    nearest_idx = np.argpartition(distances, k_eff - 1)[:k_eff]
    nearest_dists = distances[nearest_idx]
    nearest_spreads = peers["recency_spread_bps"].to_numpy(dtype=np.float64)[nearest_idx]

    inv_weights = 1.0 / (nearest_dists + 1e-4)
    norm_weights = inv_weights / inv_weights.sum()

    comp_mean = float(np.dot(norm_weights, nearest_spreads))
    comp_var = float(np.dot(norm_weights, (nearest_spreads - comp_mean) ** 2))
    comp_std = float(np.sqrt(max(0.0, comp_var)))
    min_dist = float(np.min(nearest_dists))
    return comp_mean, comp_std, min_dist


def build_feature_matrix(
    bonds: list[BondStatic] | pd.DataFrame,
    trades_df: pd.DataFrame,
    curve: YieldCurve,
    as_of_date: date,
    lookback_days: int = 14,
    k_neighbors: int = 5,
) -> pd.DataFrame:
    """Build point-in-time feature matrix on ``as_of_date`` with zero future data leakage."""
    if isinstance(bonds, pd.DataFrame):
        bond_objs = [BondStatic(**row) for row in bonds.to_dict(orient="records")]
    else:
        bond_objs = list(bonds)

    bonds_by_id: dict[str, BondStatic] = {b.bond_id: b for b in bond_objs}

    # Strict point-in-time causality filter: NEVER read trades after as_of_date
    trades = trades_df.copy()
    if not trades.empty:
        trades["trade_date_obj"] = trades["trade_date"].apply(_to_date)
        causal_trades = trades[trades["trade_date_obj"] <= as_of_date].copy()
        causal_trades = enrich_trades_with_z_spread(causal_trades, bonds_by_id, curve)
        causal_trades = causal_trades.sort_values(["trade_date_obj", "trade_id"]).reset_index(
            drop=True
        )
    else:
        causal_trades = pd.DataFrame(
            columns=[
                "trade_id",
                "bond_id",
                "trade_date",
                "clean_price",
                "yield_to_maturity",
                "trade_volume_cr",
                "trade_date_obj",
                "z_spread_bps",
            ]
        )

    current_peer_table = _compute_liquid_peer_table(
        causal_trades=causal_trades,
        target_date=as_of_date,
        lookback_days=lookback_days,
        bonds_by_id=bonds_by_id,
        curve=curve,
    )

    # Pre-compute per-bond historical summaries strictly <= as_of_date
    trailing_start = as_of_date - timedelta(days=30)
    last_trade_by_bond: dict[str, tuple[date, float, float]] = {}
    t30_counts: dict[str, int] = {}
    t30_volumes: dict[str, float] = {}

    if not causal_trades.empty:
        last_rows = causal_trades.groupby("bond_id", as_index=False).last()
        for row in last_rows.itertuples(index=False):
            last_trade_by_bond[str(row.bond_id)] = (
                row.trade_date_obj,
                float(row.z_spread_bps),
                float(row.yield_to_maturity),
            )

        t30 = causal_trades[causal_trades["trade_date_obj"] > trailing_start]
        if not t30.empty:
            t30_agg = t30.groupby("bond_id", as_index=False).agg(
                cnt=("trade_id", "count"),
                vol=("trade_volume_cr", "sum"),
            )
            for row in t30_agg.itertuples(index=False):
                t30_counts[str(row.bond_id)] = int(row.cnt)
                t30_volumes[str(row.bond_id)] = float(row.vol)

    # Cache peer tables by historical last-trade date for spread_delta_since_own_trade_bps
    hist_peer_cache: dict[date, pd.DataFrame] = {}

    feature_rows: list[dict[str, object]] = []
    for b in bond_objs:
        ttm = year_fraction(as_of_date, b.maturity_date, "ACT/365")
        if ttm <= 0.0:
            continue

        rating_num = float(RATING_TO_NUMERIC[b.credit_rating])
        last_info = last_trade_by_bond.get(b.bond_id)

        # Structural duration/convexity proxy (strictly causal)
        if last_info is not None:
            ytm_for_dur = max(0.005, last_info[2])
        else:
            ytm_for_dur = max(0.005, curve.spot_rate(ttm) + 0.015)

        mod_dur, convexity = compute_duration_and_convexity(b, as_of_date, ytm_for_dur)

        comp_mean, comp_std, comp_min_dist = _matrix_price_neighbors(
            target_bond_id=b.bond_id,
            target_rating_num=rating_num,
            target_sector=b.sector,
            target_duration=mod_dur,
            peer_table=current_peer_table,
            k=k_neighbors,
        )

        if last_info is not None:
            last_trade_date, own_last_spread, _ = last_info
            days_since = (as_of_date - last_trade_date).days
            has_history = 1

            if last_trade_date not in hist_peer_cache:
                hist_peer_cache[last_trade_date] = _compute_liquid_peer_table(
                    causal_trades=causal_trades,
                    target_date=last_trade_date,
                    lookback_days=lookback_days,
                    bonds_by_id=bonds_by_id,
                    curve=curve,
                )
            hist_ttm = max(1e-4, year_fraction(last_trade_date, b.maturity_date, "ACT/365"))
            hist_ytm = max(0.005, curve.spot_rate(hist_ttm) + own_last_spread / 10000.0)
            hist_dur, _ = compute_duration_and_convexity(b, last_trade_date, hist_ytm)
            hist_comp_mean, _, _ = _matrix_price_neighbors(
                target_bond_id=b.bond_id,
                target_rating_num=rating_num,
                target_sector=b.sector,
                target_duration=hist_dur,
                peer_table=hist_peer_cache[last_trade_date],
                k=k_neighbors,
            )
            spread_delta = comp_mean - hist_comp_mean
        else:
            days_since = 999
            has_history = 0
            own_last_spread = comp_mean
            spread_delta = 0.0

        row_dict: dict[str, object] = {
            "bond_id": b.bond_id,
            "as_of_date": as_of_date.isoformat(),
            "comp_spread_mean_bps": comp_mean,
            "comp_spread_std_bps": comp_std,
            "comp_min_distance": comp_min_dist,
            "days_since_last_trade": days_since,
            "log_days_since_last_trade": float(np.log1p(days_since)),
            "own_last_spread_bps": own_last_spread,
            "has_own_trade_history": has_history,
            "spread_delta_since_own_trade_bps": spread_delta,
            "trailing_30d_trade_count": t30_counts.get(b.bond_id, 0),
            "trailing_30d_volume_cr": t30_volumes.get(b.bond_id, 0.0),
            "log_issue_size_cr": float(np.log1p(b.issue_size_cr)),
            "time_to_maturity_years": ttm,
            "modified_duration": mod_dur,
            "convexity": convexity,
            "coupon_rate": b.coupon_rate,
            "rating_numeric": int(rating_num),
            "is_callable": int(b.is_callable),
        }
        for sec in SECTORS:
            row_dict[f"sector_{sec}"] = int(b.sector == sec)

        feature_rows.append(row_dict)

    return pd.DataFrame(feature_rows)
