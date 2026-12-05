"""Self-contained, offline-capable interactive HTML Quantitative Risk & Calibration Dashboard."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RATING_ORDER: tuple[str, ...] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "BBB+",
    "BBB",
    "BBB-",
    "BB",
    "CCC",
)


def _svg_yield_curve(yield_curve_df: pd.DataFrame) -> str:
    """Render an inline SVG chart for the sovereign G-Sec spot curve."""
    df = yield_curve_df.sort_values("tenor_years").reset_index(drop=True)
    w, h = 560, 240
    pad_l, pad_r, pad_t, pad_b = 54, 24, 24, 38
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    tenors = df["tenor_years"].to_numpy(dtype=np.float64)
    rates = df["spot_rate"].to_numpy(dtype=np.float64) * 100.0
    t_min, t_max = float(tenors.min()), float(tenors.max())
    r_min = float(rates.min()) - 0.15
    r_max = float(rates.max()) + 0.15
    r_span = max(1e-6, r_max - r_min)
    t_span = max(1e-6, t_max - t_min)

    pts: list[tuple[float, float, float, float]] = []
    for t, r in zip(tenors, rates):
        x = pad_l + ((t - t_min) / t_span) * plot_w
        y = pad_t + plot_h - ((r - r_min) / r_span) * plot_h
        pts.append((float(x), float(y), float(t), float(r)))

    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
    area_pts = f"{pad_l:.1f},{pad_t + plot_h:.1f} {poly_pts} {pts[-1][0]:.1f},{pad_t + plot_h:.1f}"

    grid_lines = []
    for i in range(5):
        frac = i / 4.0
        gy = pad_t + plot_h - frac * plot_h
        val = r_min + frac * r_span
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#263147" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" fill="#8b9bb4" font-size="10" text-anchor="end">{val:.2f}%</text>'
        )

    dots = []
    for x, y, t, r in pts:
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5">'
            f'<title>{t:.2f}Y: {r:.3f}%</title></circle>'
        )
        if t in (0.25, 2.0, 5.0, 10.0, 15.0, 30.0):
            dots.append(
                f'<text x="{x:.1f}" y="{h - 12}" fill="#8b9bb4" font-size="10" text-anchor="middle">{t:g}Y</text>'
            )

    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Sovereign Yield Curve">'
        f'<defs><linearGradient id="ycGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#38bdf8" stop-opacity="0.30"/>'
        f'<stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>'
        f'</linearGradient></defs>'
        + "".join(grid_lines)
        + f'<polygon points="{area_pts}" fill="url(#ycGrad)"/>'
        + f'<polyline points="{poly_pts}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>'
        + "".join(dots)
        + "</svg>"
    )


def _svg_liquidity_scaling(df: pd.DataFrame) -> str:
    """Render inline SVG bar chart of mean spread interval width by staleness bucket."""
    buckets = [
        ("0-7d", (df["days_since_last_trade"] <= 7)),
        ("8-30d", (df["days_since_last_trade"] > 7) & (df["days_since_last_trade"] <= 30)),
        ("31-60d", (df["days_since_last_trade"] > 30) & (df["days_since_last_trade"] <= 60)),
        ("61-120d", (df["days_since_last_trade"] > 60) & (df["days_since_last_trade"] <= 120)),
        ("121-180d", (df["days_since_last_trade"] > 120) & (df["days_since_last_trade"] <= 180)),
        (">180d", (df["days_since_last_trade"] > 180)),
    ]

    widths = df["spread_upper_bps"] - df["spread_lower_bps"]
    stats: list[tuple[str, float, int]] = []
    for label, mask in buckets:
        cnt = int(mask.sum())
        mean_w = float(widths[mask].mean()) if cnt > 0 else 0.0
        stats.append((label, mean_w, cnt))

    w, h = 560, 240
    pad_l, pad_r, pad_t, pad_b = 54, 20, 24, 40
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max([s[1] for s in stats] + [10.0]) * 1.15

    bars = []
    n = len(stats)
    slot_w = plot_w / n
    bar_w = slot_w * 0.58

    for i in range(5):
        frac = i / 4.0
        gy = pad_t + plot_h - frac * plot_h
        val = frac * max_val
        bars.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#263147" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" fill="#8b9bb4" font-size="10" text-anchor="end">{val:.0f}</text>'
        )

    for idx, (label, mean_w, cnt) in enumerate(stats):
        bx = pad_l + idx * slot_w + (slot_w - bar_w) / 2.0
        bh = (mean_w / max_val) * plot_h
        by = pad_t + plot_h - bh
        color = "#22d3ee" if idx == 0 else ("#818cf8" if idx < 3 else "#f59e0b")
        bars.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}" opacity="0.9">'
            f'<title>{label}: {mean_w:.1f} bps (n={cnt})</title></rect>'
            f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" fill="#e2e8f0" font-size="10" text-anchor="middle">{mean_w:.1f}</text>'
            f'<text x="{bx + bar_w / 2:.1f}" y="{h - 14}" fill="#8b9bb4" font-size="10" text-anchor="middle">{label}</text>'
        )

    return f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Liquidity Scaling">{"".join(bars)}</svg>'


def _svg_rating_ladder(df: pd.DataFrame) -> str:
    """Render inline SVG chart of median spread and 90% PI across credit ratings."""
    if "credit_rating" not in df.columns:
        return '<div class="empty-note">Credit rating metadata unavailable.</div>'

    stats: list[tuple[str, float, float, float]] = []
    for rating in RATING_ORDER:
        sub = df[df["credit_rating"] == rating]
        if sub.empty:
            continue
        stats.append(
            (
                rating,
                float(sub["spread_lower_bps"].median()),
                float(sub["predicted_spread_bps"].median()),
                float(sub["spread_upper_bps"].median()),
            )
        )

    if not stats:
        return '<div class="empty-note">No rating data available.</div>'

    w, h = 560, 240
    pad_l, pad_r, pad_t, pad_b = 54, 20, 24, 38
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    y_min = min(0.0, min(s[1] for s in stats))
    y_max = max(s[3] for s in stats) * 1.10
    y_span = max(1e-6, y_max - y_min)

    elems = []
    for i in range(5):
        frac = i / 4.0
        gy = pad_t + plot_h - frac * plot_h
        val = y_min + frac * y_span
        elems.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#263147" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" fill="#8b9bb4" font-size="10" text-anchor="end">{val:.0f}</text>'
        )

    slot_w = plot_w / len(stats)
    for idx, (rating, lo, mid, hi) in enumerate(stats):
        cx = pad_l + idx * slot_w + slot_w / 2.0
        y_lo = pad_t + plot_h - ((lo - y_min) / y_span) * plot_h
        y_mid = pad_t + plot_h - ((mid - y_min) / y_span) * plot_h
        y_hi = pad_t + plot_h - ((hi - y_min) / y_span) * plot_h

        elems.append(
            f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#38bdf8" stroke-width="4" opacity="0.45"/>'
            f'<circle cx="{cx:.1f}" cy="{y_mid:.1f}" r="4.5" fill="#f8fafc" stroke="#38bdf8" stroke-width="2">'
            f'<title>{rating}: {mid:.1f} bps [{lo:.1f}, {hi:.1f}]</title></circle>'
            f'<text x="{cx:.1f}" y="{h - 12}" fill="#8b9bb4" font-size="10" text-anchor="middle">{rating}</text>'
        )

    return f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Credit Rating Spread Ladder">{"".join(elems)}</svg>'


def generate_dashboard_html(
    valuations_df: pd.DataFrame,
    metrics_report: dict[str, Any],
    yield_curve_df: pd.DataFrame,
    output_path: Path,
    bonds_df: pd.DataFrame | None = None,
) -> Path:
    """Generate a self-contained, zero-CDN interactive HTML risk & calibration dashboard."""
    df = valuations_df.copy()
    if bonds_df is not None and {"bond_id", "credit_rating", "sector"}.issubset(bonds_df.columns):
        df = df.merge(
            bonds_df[["bond_id", "credit_rating", "sector"]].drop_duplicates("bond_id"),
            on="bond_id",
            how="left",
        )
    if "credit_rating" not in df.columns:
        df["credit_rating"] = "N/A"
    if "sector" not in df.columns:
        df["sector"] = "N/A"

    bt = metrics_report.get("backtest_metrics", {})
    picp = float(bt.get("picp", 0.0))
    target_cov = float(bt.get("target_coverage", 0.90))
    mpiw_p = float(bt.get("mpiw_price", 0.0))
    mpiw_s = float(bt.get("mpiw_spread_bps", 0.0))
    winkler = float(bt.get("winkler_score", 0.0))
    mae_p = float(bt.get("point_mae_price", 0.0))
    mae_s = float(bt.get("point_mae_spread_bps", 0.0))
    runtime_s = float(metrics_report.get("total_runtime_seconds", 0.0))
    latency_ms = float(metrics_report.get("inference_latency_ms_per_bond", 0.0))
    scaling = metrics_report.get("illiquidity_scaling_audit", {})
    ratio = float(scaling.get("width_ratio_illiquid_to_liquid", 0.0))

    buckets = bt.get("coverage_by_liquidity_bucket", {})
    mod_cov = float(buckets.get("moderate_8_to_60d", {}).get("picp", 0.0))
    liq_cov = float(buckets.get("liquid_le_7d", {}).get("picp", 0.0))
    illiquid_share = float((df["days_since_last_trade"] > 30).mean()) * 100.0

    cov_pass = picp >= 0.85
    badge_cls = "badge-pass" if cov_pass else "badge-warn"
    badge_txt = "CALIBRATED" if cov_pass else "UNDER-TARGET"

    svg_yc = _svg_yield_curve(yield_curve_df)
    svg_liq = _svg_liquidity_scaling(df)
    svg_rat = _svg_rating_ladder(df)

    # Embed top 500 bonds (sorted by staleness descending then bond_id) for instant client-side filtering (renders top 100)
    explorer_cols = [
        "bond_id",
        "credit_rating",
        "sector",
        "days_since_last_trade",
        "predicted_spread_bps",
        "spread_lower_bps",
        "spread_upper_bps",
        "predicted_clean_price",
        "price_lower",
        "price_upper",
    ]
    explorer_df = df.sort_values(["days_since_last_trade", "bond_id"], ascending=[False, True])[
        explorer_cols
    ].head(500)
    records_json = json.dumps(explorer_df.to_dict(orient="records"))

    sectors = sorted(str(s) for s in df["sector"].dropna().unique())
    ratings = [r for r in RATING_ORDER if r in set(df["credit_rating"].astype(str))] or sorted(
        str(r) for r in df["credit_rating"].dropna().unique()
    )

    sector_opts = "".join(f'<option value="{html.escape(s)}">{html.escape(s)}</option>' for s in sectors)
    rating_opts = "".join(f'<option value="{html.escape(r)}">{html.escape(r)}</option>' for r in ratings)

    as_of = html.escape(str(metrics_report.get("as_of_date", "N/A")))
    universe_n = int(metrics_report.get("universe_size", len(df)))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Yubi Prob 2 — Illiquid Bond Valuation &amp; CQR Risk Desk</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
    --green: #10b981; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.35rem; font-weight: 600; letter-spacing: -0.01em; }}
  .subtitle {{ color: var(--muted); font-size: 0.85rem; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }}
  .kpi-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-value {{ font-size: 1.45rem; font-weight: 700; margin: 4px 0; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.8rem; }}
  .badge-pass {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem;
    font-weight: 600; background: rgba(16, 185, 129, 0.16); color: var(--green); margin-left: 6px;
  }}
  .badge-warn {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem;
    font-weight: 600; background: rgba(245, 158, 11, 0.16); color: var(--amber); margin-left: 6px;
  }}
  .charts-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 16px; margin-bottom: 22px;
  }}
  .panel {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }}
  .panel h2 {{ margin: 0 0 10px 0; font-size: 0.98rem; font-weight: 600; color: #e2e8f0; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center;
  }}
  input, select {{
    background: #0f172a; color: var(--text); border: 1px solid #334155;
    border-radius: 6px; padding: 7px 10px; font-size: 0.85rem;
  }}
  label.chk {{ display: flex; align-items: center; gap: 6px; font-size: 0.85rem; color: var(--muted); cursor: pointer; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }}
  tr:hover {{ background: rgba(56, 189, 248, 0.05); }}
  .table-wrap {{ overflow-x: auto; max-height: 460px; overflow-y: auto; }}
  .empty-note {{ color: var(--muted); padding: 24px; text-align: center; }}
</style>
</head>
<body>
  <header>
    <div>
      <h1>Illiquid Fixed-Income Valuation &amp; CQR Risk Desk</h1>
      <div class="subtitle">Yubi Challenge Problem 2 &bull; As-of Date: {as_of} &bull; Universe: {universe_n:,} Corporate Bonds</div>
    </div>
    <div class="subtitle">100% Offline Self-Contained Artifact</div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Empirical Coverage (PICP) <span class="{badge_cls}">{badge_txt}</span></div>
      <div class="kpi-value">{picp * 100:.2f}%</div>
      <div class="kpi-sub">Target: {target_cov * 100:.1f}% &bull; Liquid: {liq_cov * 100:.1f}% &bull; Stale: {mod_cov * 100:.1f}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Illiquid Universe (&gt;30d Stale)</div>
      <div class="kpi-value">{illiquid_share:.1f}%</div>
      <div class="kpi-sub">Illiquid/Liquid Spread Width Ratio: {ratio:.2f}x</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Mean Interval Width (MPIW)</div>
      <div class="kpi-value">{mpiw_s:.2f} bps</div>
      <div class="kpi-sub">Price Width: {mpiw_p:.4f}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Winkler Score &amp; Point MAE</div>
      <div class="kpi-value">{winkler:.4f}</div>
      <div class="kpi-sub">Price MAE: {mae_p:.4f} &bull; Spread MAE: {mae_s:.2f} bps</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Pipeline Runtime &amp; Latency</div>
      <div class="kpi-value">{runtime_s:.2f}s</div>
      <div class="kpi-sub">Inference Latency: {latency_ms:.2f} ms / bond</div>
    </div>
  </section>

  <section class="charts-grid">
    <div class="panel">
      <h2>Interval Width (bps) vs. Days Since Last Trade</h2>
      {svg_liq}
    </div>
    <div class="panel">
      <h2>Credit Rating Spread Ladder (Median &amp; 90% PI)</h2>
      {svg_rat}
    </div>
    <div class="panel">
      <h2>Benchmark Sovereign G-Sec Spot Curve (0.25Y–30Y)</h2>
      {svg_yc}
    </div>
  </section>

  <section class="panel">
    <h2>Interactive Bond Valuation Explorer (Top 100 Matching Bonds)</h2>
    <div class="controls">
      <input id="qBond" type="text" placeholder="Search Bond ID..." />
      <select id="qSector"><option value="">All Sectors</option>{sector_opts}</select>
      <select id="qRating"><option value="">All Ratings</option>{rating_opts}</select>
      <label class="chk"><input id="qIlliquid" type="checkbox" /> Illiquid Only (&gt;30d)</label>
      <span id="qCount" class="subtitle"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Bond ID</th><th>Rating</th><th>Sector</th><th>Days Since Trade</th>
            <th>Pred Spread (bps)</th><th>90% Spread Interval</th>
            <th>Pred Clean Price</th><th>90% Price Interval [Low, High]</th>
          </tr>
        </thead>
        <tbody id="bondRows"></tbody>
      </table>
    </div>
  </section>

<script>
(function() {{
  const DATA = {records_json};
  const qBond = document.getElementById("qBond");
  const qSector = document.getElementById("qSector");
  const qRating = document.getElementById("qRating");
  const qIlliquid = document.getElementById("qIlliquid");
  const tbody = document.getElementById("bondRows");
  const qCount = document.getElementById("qCount");

  function render() {{
    const term = qBond.value.trim().toLowerCase();
    const sec = qSector.value;
    const rat = qRating.value;
    const illiq = qIlliquid.checked;

    const filtered = DATA.filter(r => {{
      if (term && !String(r.bond_id).toLowerCase().includes(term)) return false;
      if (sec && r.sector !== sec) return false;
      if (rat && r.credit_rating !== rat) return false;
      if (illiq && Number(r.days_since_last_trade) <= 30) return false;
      return true;
    }});

    const slice = filtered.slice(0, 100);
    qCount.textContent = "Showing " + slice.length + " of " + filtered.length + " indexed bonds";
    tbody.innerHTML = "";
    for (const r of slice) {{
      const tr = document.createElement("tr");
      const cells = [
        r.bond_id,
        r.credit_rating,
        r.sector,
        String(r.days_since_last_trade),
        Number(r.predicted_spread_bps).toFixed(2),
        "[" + Number(r.spread_lower_bps).toFixed(1) + ", " + Number(r.spread_upper_bps).toFixed(1) + "]",
        Number(r.predicted_clean_price).toFixed(4),
        "[" + Number(r.price_lower).toFixed(2) + ", " + Number(r.price_upper).toFixed(2) + "]"
      ];
      for (const txt of cells) {{
        const td = document.createElement("td");
        td.textContent = txt;
        tr.appendChild(td);
      }}
      tbody.appendChild(tr);
    }}
  }}

  qBond.addEventListener("input", render);
  qSector.addEventListener("change", render);
  qRating.addEventListener("change", render);
  qIlliquid.addEventListener("change", render);
  render();
}})();
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
