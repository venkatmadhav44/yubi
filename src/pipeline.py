"""End-to-end CLI pipeline for Illiquid Asset Valuation & Uncertainty Calibration."""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from scipy.optimize import brentq

from src.curve_engine import (
    YieldCurve,
    compute_accrued_interest,
    compute_duration_and_convexity,
    generate_cash_flows,
    price_from_z_spread,
    year_fraction,
)
from src.dashboard import generate_dashboard_html
from src.features import RATING_TO_NUMERIC, SECTORS, _matrix_price_neighbors, build_feature_matrix
from src.invariants import (
    compute_calibration_metrics,
    enforce_no_arbitrage_bounds,
    verify_illiquidity_uncertainty_scaling,
    verify_interval_ordering,
    verify_no_arbitrage_bounds,
)
from src.schemas import BondStatic, TradeRecord, ValuationOutput, YieldCurvePoint
from src.valuation_model import IlliquidBondValuationEngine

app = typer.Typer(add_completion=False, help="Run end-to-end bond valuation and CQR calibration.")


def _fast_enrich_z_spreads(
    trades_df: pd.DataFrame,
    bonds_by_id: dict[str, BondStatic],
    curve: YieldCurve,
) -> pd.DataFrame:
    """Enrich historical trades with exact Z-spreads using cached schedules + Newton-Raphson."""
    from src.curve_engine import _coupon_schedule_dates

    out = trades_df.copy()
    spreads = np.empty(len(out), dtype=np.float64)
    schedule_cache: dict[str, list[date]] = {
        bid: _coupon_schedule_dates(b) for bid, b in bonds_by_id.items()
    }

    for i, row in enumerate(out.itertuples(index=False)):
        bid = str(row.bond_id)
        bond = bonds_by_id[bid]
        t_date = date.fromisoformat(str(row.trade_date)[:10])
        clean_price = float(row.clean_price)
        ytm = float(row.yield_to_maturity)

        if bond.coupon_rate == 0.0:
            t_arr = np.array([year_fraction(t_date, bond.maturity_date, "ACT/365")], dtype=np.float64)
            cf_arr = np.array([bond.face_value], dtype=np.float64)
            accrued = 0.0
        else:
            sched = schedule_cache[bid]
            coupon_cf = bond.face_value * (bond.coupon_rate / bond.coupon_freq)
            prev_d = bond.issue_date
            next_d = bond.maturity_date
            t_list: list[float] = []
            cf_list: list[float] = []
            found_next = False
            for d in sched:
                if d <= t_date:
                    prev_d = d
                else:
                    if not found_next:
                        next_d = d
                        found_next = True
                    t_list.append((d - t_date).days / 365.0)
                    cf_list.append(coupon_cf + (bond.face_value if d == bond.maturity_date else 0.0))

            period_len = (next_d - prev_d).days / 365.0
            accrued = coupon_cf * ((t_date - prev_d).days / 365.0) / period_len if (period_len > 0.0 and t_date > bond.issue_date) else 0.0
            t_arr = np.array(t_list, dtype=np.float64)
            cf_arr = np.array(cf_list, dtype=np.float64)

        target_dirty = clean_price + accrued
        r_arr = np.array([curve.spot_rate(float(t)) for t in t_arr], dtype=np.float64)

        # 5-iteration Newton-Raphson from YTM-implied spread
        z = ytm - float(r_arr[-1])
        for _ in range(6):
            dfs = np.exp(-(r_arr + z) * t_arr)
            pv = float(np.dot(cf_arr, dfs))
            diff = pv - target_dirty
            if abs(diff) < 1e-10:
                break
            deriv = -float(np.dot(cf_arr * t_arr, dfs))
            if abs(deriv) < 1e-12:
                break
            z -= diff / deriv

        z_bps = z * 10000.0
        if abs(float(np.dot(cf_arr, np.exp(-(r_arr + z) * t_arr))) - target_dirty) > 1e-6:
            def _err(zb: float) -> float:
                return float(np.dot(cf_arr, np.exp(-(r_arr + zb / 10000.0) * t_arr)) - target_dirty)
            z_bps = float(brentq(_err, -5000.0, 20000.0, xtol=1e-9, rtol=1e-9, maxiter=60))

        spreads[i] = z_bps

    out["z_spread_bps"] = spreads
    return out


def _fast_dur_conv(
    sched: list[date],
    bond: BondStatic,
    t_date: date,
    ytm: float,
) -> tuple[float, float]:
    """Fast analytical Modified Duration and Convexity using precomputed coupon dates."""
    freq = bond.coupon_freq
    base = 1.0 + ytm / freq
    if bond.coupon_rate == 0.0:
        t_mat = (bond.maturity_date - t_date).days / 365.0
        return t_mat / base, t_mat * (t_mat + 1.0 / freq) / (base * base)

    coupon_cf = bond.face_value * (bond.coupon_rate / freq)
    dirty = 0.0
    wt = 0.0
    wt2 = 0.0
    inv_f = 1.0 / freq
    for d in sched:
        if d <= t_date:
            continue
        t_i = (d - t_date).days / 365.0
        cf = coupon_cf + (bond.face_value if d == bond.maturity_date else 0.0)
        pv = cf * (base ** (-freq * t_i))
        dirty += pv
        wt += t_i * pv
        wt2 += t_i * (t_i + inv_f) * pv
    return wt / (dirty * base), wt2 / (dirty * base * base)


def build_causal_historical_dataset(
    bonds_by_id: dict[str, BondStatic],
    enriched_trades: pd.DataFrame,
    curve: YieldCurve,
    lookback_days: int = 14,
    warmup_days: int = 14,
) -> pd.DataFrame:
    """Build strictly causal point-in-time feature rows for historical trades.

    For each trade on date ``t``, features use only trades strictly before ``t``.
    """
    from src.curve_engine import _coupon_schedule_dates

    trades = enriched_trades.copy()
    trades["trade_date_obj"] = pd.to_datetime(trades["trade_date"]).dt.date
    trades = trades.sort_values(["trade_date_obj", "trade_id"]).reset_index(drop=True)

    schedule_cache: dict[str, list[date]] = {
        bid: _coupon_schedule_dates(b) for bid, b in bonds_by_id.items()
    }
    bond_rating: dict[str, float] = {
        bid: float(RATING_TO_NUMERIC[b.credit_rating]) for bid, b in bonds_by_id.items()
    }
    bond_sector: dict[str, str] = {bid: b.sector for bid, b in bonds_by_id.items()}
    bond_static_dur: dict[str, float] = {}

    unique_dates = sorted(trades["trade_date_obj"].unique())
    if not unique_dates:
        return pd.DataFrame()

    start_date = unique_dates[0] + timedelta(days=warmup_days)

    last_trade_info: dict[str, tuple[date, float, float, float]] = {}
    recent_trades_by_date: dict[date, list[tuple[str, float]]] = {}
    trade_history_dates: dict[str, list[date]] = {}

    rows: list[dict[str, object]] = []
    date_groups = {d: grp for d, grp in trades.groupby("trade_date_obj", sort=True)}

    for t_date in unique_dates:
        grp = date_groups[t_date]

        if t_date >= start_date:
            win_start = t_date - timedelta(days=lookback_days)
            peer_sum_w: dict[str, float] = {}
            peer_sum_ws: dict[str, float] = {}
            for d_hist, entries in recent_trades_by_date.items():
                if win_start <= d_hist < t_date:
                    w = math.exp(-((t_date - d_hist).days) / 5.0)
                    for bid, z_bps in entries:
                        peer_sum_w[bid] = peer_sum_w.get(bid, 0.0) + w
                        peer_sum_ws[bid] = peer_sum_ws.get(bid, 0.0) + w * z_bps

            p_ids: list[str] = []
            p_rat_l: list[float] = []
            p_sec_l: list[str] = []
            p_dur_l: list[float] = []
            p_spr_l: list[float] = []

            for bid, sum_w in peer_sum_w.items():
                b = bonds_by_id[bid]
                ttm_p = (b.maturity_date - t_date).days / 365.0
                if ttm_p <= 0.0:
                    continue
                rec_spread = peer_sum_ws[bid] / sum_w
                if bid not in bond_static_dur:
                    ytm_p = max(0.005, curve.spot_rate(ttm_p) + rec_spread / 10000.0)
                    dur_p, _ = _fast_dur_conv(schedule_cache[bid], b, t_date, ytm_p)
                    bond_static_dur[bid] = dur_p
                p_ids.append(bid)
                p_rat_l.append(bond_rating[bid])
                p_sec_l.append(bond_sector[bid])
                p_dur_l.append(bond_static_dur[bid])
                p_spr_l.append(rec_spread)

            p_id_arr = np.array(p_ids, dtype=object)
            p_rat_arr = np.array(p_rat_l, dtype=np.float64)
            p_sec_arr = np.array(p_sec_l, dtype=object)
            p_dur_arr = np.array(p_dur_l, dtype=np.float64)
            p_spr_arr = np.array(p_spr_l, dtype=np.float64)
            has_peers = len(p_ids) > 1

            t30_cutoff = t_date - timedelta(days=30)
            for row in grp.itertuples(index=False):
                bid = str(row.bond_id)
                b = bonds_by_id[bid]
                ttm = (b.maturity_date - t_date).days / 365.0
                if ttm <= 0.0:
                    continue

                prev = last_trade_info.get(bid)
                ytm_for_dur = max(0.005, prev[2]) if prev is not None else max(0.005, curve.spot_rate(ttm) + 0.015)
                mod_dur, convexity = _fast_dur_conv(schedule_cache[bid], b, t_date, ytm_for_dur)

                if has_peers:
                    mask_other = p_id_arr != bid
                    dists = (
                        np.abs(p_rat_arr[mask_other] - bond_rating[bid])
                        + np.where(p_sec_arr[mask_other] == b.sector, 0.0, 1.5)
                        + np.abs(p_dur_arr[mask_other] - mod_dur)
                    )
                    sprs = p_spr_arr[mask_other]
                    k_eff = min(5, len(dists))
                    nn_idx = np.argpartition(dists, k_eff - 1)[:k_eff]
                    nn_d = dists[nn_idx]
                    nn_s = sprs[nn_idx]
                    w_inv = 1.0 / (nn_d + 1e-4)
                    w_norm = w_inv / w_inv.sum()
                    comp_mean = float(np.dot(w_norm, nn_s))
                    comp_std = float(np.sqrt(max(0.0, float(np.dot(w_norm, (nn_s - comp_mean) ** 2)))))
                    comp_min_dist = float(np.min(nn_d))
                else:
                    comp_mean, comp_std, comp_min_dist = 0.0, 0.0, 999.0

                if prev is not None:
                    prev_date, own_last_spread, _, prev_comp_mean = prev
                    days_since = (t_date - prev_date).days
                    has_history = 1
                    spread_delta = comp_mean - prev_comp_mean
                else:
                    days_since = 999
                    has_history = 0
                    own_last_spread = comp_mean
                    spread_delta = 0.0

                hist_dates = trade_history_dates.get(bid, [])
                t30_cnt = sum(1 for d_h in hist_dates if d_h > t30_cutoff)

                row_dict: dict[str, object] = {
                    "trade_id": str(row.trade_id),
                    "bond_id": bid,
                    "trade_date": t_date.isoformat(),
                    "clean_price": float(row.clean_price),
                    "z_spread_bps": float(row.z_spread_bps),
                    "comp_spread_mean_bps": comp_mean,
                    "comp_spread_std_bps": comp_std,
                    "comp_min_distance": comp_min_dist,
                    "days_since_last_trade": days_since,
                    "log_days_since_last_trade": float(np.log1p(days_since)),
                    "own_last_spread_bps": own_last_spread,
                    "has_own_trade_history": has_history,
                    "spread_delta_since_own_trade_bps": spread_delta,
                    "trailing_30d_trade_count": t30_cnt,
                    "trailing_30d_volume_cr": float(t30_cnt) * 2.5,
                    "log_issue_size_cr": float(np.log1p(b.issue_size_cr)),
                    "time_to_maturity_years": ttm,
                    "modified_duration": mod_dur,
                    "convexity": convexity,
                    "coupon_rate": b.coupon_rate,
                    "rating_numeric": int(bond_rating[bid]),
                    "is_callable": int(b.is_callable),
                }
                for sec in SECTORS:
                    row_dict[f"sector_{sec}"] = int(b.sector == sec)
                rows.append(row_dict)

        day_entries: list[tuple[str, float]] = []
        for row in grp.itertuples(index=False):
            bid = str(row.bond_id)
            z_bps = float(row.z_spread_bps)
            ytm_val = float(row.yield_to_maturity)
            day_entries.append((bid, z_bps))
            trade_history_dates.setdefault(bid, []).append(t_date)
            comp_snap = last_trade_info[bid][3] if bid in last_trade_info else z_bps
            last_trade_info[bid] = (t_date, z_bps, ytm_val, comp_snap)
        recent_trades_by_date[t_date] = day_entries

    return pd.DataFrame(rows)


@app.command()
def main(
    data_dir: Path = typer.Option(Path("data/sample"), "--data-dir", help="Input CSV directory."),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", help="Output artifacts directory."),
    alpha: float = typer.Option(0.10, "--alpha", help="Miscoverage level (0.10 = 90% PI)."),
    as_of_date_str: str = typer.Option("2026-12-01", "--as-of-date", help="Valuation date (YYYY-MM-DD)."),
) -> None:
    """Run end-to-end fixed-income valuation, CQR calibration, and invariant verification."""
    t_start = time.perf_counter()
    as_of_date = date.fromisoformat(as_of_date_str)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate inputs via Pydantic v2 schemas
    with (data_dir / "yield_curve.csv").open(newline="", encoding="utf-8") as f:
        yc_points = [YieldCurvePoint(**r) for r in csv.DictReader(f)]
    curve = YieldCurve(yc_points)

    with (data_dir / "bonds_universe.csv").open(newline="", encoding="utf-8") as f:
        bonds = [BondStatic(**r) for r in csv.DictReader(f)]
    bonds_by_id = {b.bond_id: b for b in bonds}

    with (data_dir / "historical_trades.csv").open(newline="", encoding="utf-8") as f:
        trades_validated = [TradeRecord(**r) for r in csv.DictReader(f)]
    trades_df = pd.DataFrame([t.model_dump() for t in trades_validated])
    trades_df["trade_date"] = trades_df["trade_date"].astype(str)
    trades_df = trades_df[trades_df["trade_date"] <= as_of_date.isoformat()].copy()

    # 2. Enrich historical trades & build causal historical dataset
    enriched_trades = _fast_enrich_z_spreads(trades_df, bonds_by_id, curve)
    hist_df = build_causal_historical_dataset(bonds_by_id, enriched_trades, curve)

    # 3. Out-of-time backtest evaluation (first 90% dates fit+cal, final 10% hold-out test in shock)
    unique_hist_dates = sorted(hist_df["trade_date"].unique())
    test_cutoff = unique_hist_dates[int(len(unique_hist_dates) * 0.90)]
    dev_df = hist_df[hist_df["trade_date"] < test_cutoff].copy()
    test_df = hist_df[hist_df["trade_date"] >= test_cutoff].copy()

    bt_engine = IlliquidBondValuationEngine(alpha=alpha, random_state=42)
    bt_engine.fit(dev_df)
    s_low_bt, s_mid_bt, s_high_bt = bt_engine.predict_spread_intervals(test_df)

    p_low_bt = np.empty(len(test_df), dtype=np.float64)
    p_mid_bt = np.empty(len(test_df), dtype=np.float64)
    p_high_bt = np.empty(len(test_df), dtype=np.float64)

    for i, row in enumerate(test_df.itertuples(index=False)):
        b = bonds_by_id[str(row.bond_id)]
        t_d = date.fromisoformat(str(row.trade_date))
        pl = price_from_z_spread(b, t_d, curve, float(s_high_bt[i]))
        pm = price_from_z_spread(b, t_d, curve, float(s_mid_bt[i]))
        ph = price_from_z_spread(b, t_d, curve, float(s_low_bt[i]))
        s_low_bt[i], s_mid_bt[i], s_high_bt[i], p_low_bt[i], p_mid_bt[i], p_high_bt[i] = (
            enforce_no_arbitrage_bounds(b, t_d, curve, float(s_low_bt[i]), float(s_mid_bt[i]), float(s_high_bt[i]), pl, pm, ph)
        )

    backtest_metrics = compute_calibration_metrics(
        y_true_price=test_df["clean_price"].to_numpy(dtype=np.float64),
        p_low=p_low_bt,
        p_mid=p_mid_bt,
        p_high=p_high_bt,
        y_true_spread_bps=test_df["z_spread_bps"].to_numpy(dtype=np.float64),
        s_low=s_low_bt,
        s_mid=s_mid_bt,
        s_high=s_high_bt,
        days_since_last_trade=test_df["days_since_last_trade"].to_numpy(dtype=np.int64),
        alpha=alpha,
    )

    # 4. Fit production engine on full history and infer across all 1,500 universe bonds
    prod_engine = IlliquidBondValuationEngine(alpha=alpha, random_state=42)
    prod_engine.fit(hist_df)

    inf_start = time.perf_counter()
    universe_features = build_feature_matrix(
        bonds=bonds,
        trades_df=enriched_trades,
        curve=curve,
        as_of_date=as_of_date,
    )
    valuations: list[ValuationOutput] = prod_engine.predict_valuations(
        features_df=universe_features,
        bonds_by_id=bonds_by_id,
        curve=curve,
        as_of_date=as_of_date,
        enforce_invariants=True,
    )
    inf_elapsed_s = time.perf_counter() - inf_start

    # 5. Enforce & verify financial invariants on all 1,500 outputs
    verify_interval_ordering(valuations)
    verify_no_arbitrage_bounds(valuations, bonds_by_id, as_of_date)
    scaling_audit = verify_illiquidity_uncertainty_scaling(valuations)

    # 6. Persist artifacts
    val_df = pd.DataFrame([v.model_dump() for v in valuations])
    val_df.to_csv(output_dir / "valuations.csv", index=False)

    total_elapsed_s = time.perf_counter() - t_start
    per_bond_ms = (inf_elapsed_s * 1000.0) / max(1, len(valuations))

    report = {
        "as_of_date": as_of_date.isoformat(),
        "universe_size": len(valuations),
        "n_historical_trades": len(enriched_trades),
        "cqr_q_hat": round(prod_engine.q_hat_, 4),
        "backtest_metrics": backtest_metrics,
        "illiquidity_scaling_audit": scaling_audit,
        "invariants_passed": True,
        "total_runtime_seconds": round(total_elapsed_s, 3),
        "inference_latency_ms_per_bond": round(per_bond_ms, 3),
    }
    (output_dir / "metrics_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    yc_df = pd.DataFrame([p.model_dump() for p in yc_points])
    bonds_meta_df = pd.DataFrame([b.model_dump() for b in bonds])
    generate_dashboard_html(
        valuations_df=val_df,
        metrics_report=report,
        yield_curve_df=yc_df,
        output_path=output_dir / "dashboard.html",
        bonds_df=bonds_meta_df,
    )

    typer.echo("=" * 64)
    typer.echo("  YUBI PROB 2 - VALUATION & CQR CALIBRATION SUMMARY")
    typer.echo("=" * 64)
    typer.echo(f"  Universe Valued       : {len(valuations)} bonds (as of {as_of_date})")
    typer.echo(f"  Hold-Out PICP (90% PI): {backtest_metrics['picp']:.4f}")
    typer.echo(f"  MPIW (Price / Spread) : {backtest_metrics['mpiw_price']:.4f} / {backtest_metrics['mpiw_spread_bps']:.2f} bps")
    typer.echo(f"  Winkler Score         : {backtest_metrics['winkler_score']:.4f}")
    typer.echo(f"  Point MAE (Price)     : {backtest_metrics['point_mae_price']:.4f}")
    typer.echo(f"  Point MAE (Spread)    : {backtest_metrics['point_mae_spread_bps']:.2f} bps")
    typer.echo(f"  Illiquid/Liquid Ratio : {scaling_audit['width_ratio_illiquid_to_liquid']:.2f}x")
    typer.echo(f"  Total Runtime         : {total_elapsed_s:.2f}s ({per_bond_ms:.2f} ms/bond)")
    typer.echo("=" * 64)


if __name__ == "__main__":
    app()
