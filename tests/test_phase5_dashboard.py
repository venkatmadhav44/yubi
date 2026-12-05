"""Phase 5 tests: offline self-contained HTML dashboard generation and audit."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.dashboard import generate_dashboard_html


def test_dashboard_html_offline_and_metrics_rendered(tmp_path: Path) -> None:
    """Verify dashboard.html renders >10 KB valid HTML with zero external HTTP/HTTPS dependencies."""
    outputs_dir = Path("outputs")
    if (outputs_dir / "valuations.csv").is_file() and (outputs_dir / "metrics_report.json").is_file():
        valuations_df = pd.read_csv(outputs_dir / "valuations.csv")
        metrics_report = json.loads((outputs_dir / "metrics_report.json").read_text(encoding="utf-8"))
        yield_curve_df = pd.read_csv("data/sample/yield_curve.csv")
        bonds_df = pd.read_csv("data/sample/bonds_universe.csv")
    else:
        valuations_df = pd.DataFrame(
            [
                {
                    "bond_id": f"BOND_{i:04d}",
                    "as_of_date": "2026-12-01",
                    "predicted_spread_bps": 100.0 + i,
                    "spread_lower_bps": 80.0 + i,
                    "spread_upper_bps": 120.0 + i,
                    "predicted_clean_price": 99.5,
                    "price_lower": 98.2,
                    "price_upper": 100.8,
                    "confidence_level": 0.90,
                    "days_since_last_trade": 5 if i % 2 == 0 else 90,
                }
                for i in range(60)
            ]
        )
        bonds_df = pd.DataFrame(
            [
                {
                    "bond_id": f"BOND_{i:04d}",
                    "credit_rating": "AA" if i % 2 == 0 else "BBB",
                    "sector": "Financials" if i % 2 == 0 else "Energy",
                }
                for i in range(60)
            ]
        )
        yield_curve_df = pd.DataFrame(
            [
                {"tenor_years": 0.25, "spot_rate": 0.064},
                {"tenor_years": 5.0, "spot_rate": 0.069},
                {"tenor_years": 30.0, "spot_rate": 0.071},
            ]
        )
        metrics_report = {
            "as_of_date": "2026-12-01",
            "universe_size": 60,
            "total_runtime_seconds": 12.34,
            "inference_latency_ms_per_bond": 4.56,
            "illiquidity_scaling_audit": {"width_ratio_illiquid_to_liquid": 1.34},
            "backtest_metrics": {
                "picp": 0.8729,
                "target_coverage": 0.90,
                "mpiw_price": 2.8878,
                "mpiw_spread_bps": 59.32,
                "winkler_score": 4.4506,
                "point_mae_price": 0.3548,
                "point_mae_spread_bps": 7.23,
                "coverage_by_liquidity_bucket": {
                    "liquid_le_7d": {"picp": 0.8839},
                    "moderate_8_to_60d": {"picp": 0.8432},
                },
            },
        }

    out_html = tmp_path / "dashboard.html"
    generate_dashboard_html(
        valuations_df=valuations_df,
        metrics_report=metrics_report,
        yield_curve_df=yield_curve_df,
        output_path=out_html,
        bonds_df=bonds_df,
    )

    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    assert len(content.encode("utf-8")) > 10_240
    assert "<!DOCTYPE html>" in content
    assert "<svg" in content
    assert "Empirical Coverage (PICP)" in content
    assert "Winkler Score" in content
    assert "Interactive Bond Valuation Explorer" in content

    # Zero external HTTP/HTTPS script, stylesheet, or link dependencies
    assert re.search(r"https?://", content, flags=re.IGNORECASE) is None
