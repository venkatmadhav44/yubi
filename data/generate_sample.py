"""Deterministic synthetic corporate bond and secondary-market trade simulator."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import typer
from scipy.optimize import brentq

app = typer.Typer(add_completion=False, help="Generate deterministic synthetic fixed-income market data.")

# Sovereign benchmark tenors (years)
BENCHMARK_TENORS: Final[list[float]] = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0]

# Nelson-Siegel parameters calibrated to ~6.4% short end -> ~7.1% long end
NS_BETA0: Final[float] = 0.0715
NS_BETA1: Final[float] = -0.0080
NS_BETA2: Final[float] = 0.0020
NS_LAMBDA: Final[float] = 2.0

SECTORS: Final[list[str]] = [
    "Financials",
    "Energy",
    "Infrastructure",
    "Manufacturing",
    "Telecom",
    "PSU",
]

SECTOR_WEIGHTS: Final[list[float]] = [0.28, 0.14, 0.18, 0.16, 0.10, 0.14]

SECTOR_SPREAD_ADJ_BPS: Final[dict[str, float]] = {
    "PSU": -10.0,
    "Financials": 5.0,
    "Energy": 10.0,
    "Manufacturing": 15.0,
    "Telecom": 20.0,
    "Infrastructure": 25.0,
}

RATINGS: Final[list[str]] = [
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
]

RATING_WEIGHTS: Final[list[float]] = [
    0.16,  # AAA
    0.11,  # AA+
    0.13,  # AA
    0.10,  # AA-
    0.10,  # A+
    0.11,  # A
    0.09,  # BBB+
    0.08,  # BBB
    0.05,  # BBB-
    0.05,  # BB
    0.02,  # CCC
]

BASE_CREDIT_SPREAD_BPS: Final[dict[str, float]] = {
    "AAA": 45.0,
    "AA+": 70.0,
    "AA": 95.0,
    "AA-": 120.0,
    "A+": 165.0,
    "A": 210.0,
    "BBB+": 280.0,
    "BBB": 340.0,
    "BBB-": 410.0,
    "BB": 580.0,
    "CCC": 950.0,
}

SHOCKED_RATINGS: Final[frozenset[str]] = frozenset({"BBB", "BBB-", "BB", "CCC"})

ISSUERS_BY_SECTOR: Final[dict[str, list[str]]] = {
    "Financials": [
        "HDFC Bank Ltd",
        "ICICI Bank Ltd",
        "Bajaj Finance Ltd",
        "Axis Bank Ltd",
        "Kotak Mahindra Prime Ltd",
        "Shriram Finance Ltd",
    ],
    "Energy": [
        "Reliance Industries Ltd",
        "Tata Power Co Ltd",
        "Adani Green Energy Ltd",
        "JSW Energy Ltd",
        "Torrent Power Ltd",
    ],
    "Infrastructure": [
        "Larsen & Toubro Ltd",
        "IRB Infrastructure Developers Ltd",
        "GMR Airports Infrastructure Ltd",
        "Adani Ports and SEZ Ltd",
        "Dilip Buildcon Ltd",
    ],
    "Manufacturing": [
        "Tata Steel Ltd",
        "JSW Steel Ltd",
        "UltraTech Cement Ltd",
        "Hindalco Industries Ltd",
        "Bharat Forge Ltd",
    ],
    "Telecom": [
        "Bharti Airtel Ltd",
        "Reliance Jio Infocomm Ltd",
        "Vodafone Idea Ltd",
        "Indus Towers Ltd",
    ],
    "PSU": [
        "State Bank of India",
        "NTPC Ltd",
        "Power Grid Corp of India Ltd",
        "REC Ltd",
        "Power Finance Corp Ltd",
        "NHAI",
    ],
}


def nelson_siegel_spot_rate(tenor_years: float) -> float:
    """Evaluate the Nelson-Siegel parametric spot rate for a positive tenor."""
    x = tenor_years / NS_LAMBDA
    factor1 = (1.0 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)
    return float(NS_BETA0 + NS_BETA1 * factor1 + NS_BETA2 * factor2)


def build_yield_curve() -> pd.DataFrame:
    """Construct the sovereign benchmark G-Sec spot curve DataFrame."""
    rows = [
        {
            "tenor_years": tenor,
            "spot_rate": round(nelson_siegel_spot_rate(tenor), 6),
        }
        for tenor in BENCHMARK_TENORS
    ]
    return pd.DataFrame(rows)


def compute_true_credit_spread_bps(
    rating: str,
    sector: str,
    maturity_years: float,
) -> float:
    """Compute deterministic structural credit spread in basis points."""
    base_bps = BASE_CREDIT_SPREAD_BPS[rating]
    sector_adj = SECTOR_SPREAD_ADJ_BPS[sector]
    term_adj = 2.5 * maturity_years
    return base_bps + sector_adj + term_adj


def compute_liquidity_premium_bps(issue_size_cr: float) -> float:
    """Compute illiquidity premium in basis points as a decreasing function of issue size."""
    return float(40.0 * np.exp(-issue_size_cr / 1000.0))


def bond_dirty_price_and_accrued(
    coupon_rate: float,
    coupon_freq: int,
    face_value: float,
    years_to_maturity: float,
    ytm: float,
) -> tuple[float, float]:
    """Compute exact discounted cash-flow dirty price and accrued interest.

    Uses standard periodic compounding at ``coupon_freq`` payments per year.
    """
    period_years = 1.0 / coupon_freq
    num_remaining = max(1, int(np.ceil(years_to_maturity * coupon_freq)))

    # Time in years from settlement to each future coupon/principal cash flow
    first_cf_time = years_to_maturity - (num_remaining - 1) * period_years
    if first_cf_time <= 1e-9:
        first_cf_time = period_years
        num_remaining = max(1, num_remaining - 1)

    cf_times = first_cf_time + np.arange(num_remaining, dtype=np.float64) * period_years
    coupon_cf = face_value * (coupon_rate / coupon_freq)
    cash_flows = np.full(num_remaining, coupon_cf, dtype=np.float64)
    cash_flows[-1] += face_value

    discount_factors = np.power(1.0 + ytm / coupon_freq, -coupon_freq * cf_times)
    dirty_price = float(np.dot(cash_flows, discount_factors))

    elapsed_fraction = max(0.0, (period_years - first_cf_time) / period_years)
    accrued_interest = coupon_cf * elapsed_fraction
    return dirty_price, accrued_interest


def solve_ytm_from_clean_price(
    clean_price: float,
    coupon_rate: float,
    coupon_freq: int,
    face_value: float,
    years_to_maturity: float,
) -> float:
    """Invert clean price to yield-to-maturity via Brent's root-finding method."""
    period_years = 1.0 / coupon_freq
    num_remaining = max(1, int(np.ceil(years_to_maturity * coupon_freq)))
    first_cf_time = years_to_maturity - (num_remaining - 1) * period_years
    if first_cf_time <= 1e-9:
        first_cf_time = period_years
        num_remaining = max(1, num_remaining - 1)

    cf_times = first_cf_time + np.arange(num_remaining, dtype=np.float64) * period_years
    coupon_cf = face_value * (coupon_rate / coupon_freq)
    cash_flows = np.full(num_remaining, coupon_cf, dtype=np.float64)
    cash_flows[-1] += face_value

    elapsed_fraction = max(0.0, (period_years - first_cf_time) / period_years)
    target_dirty_price = clean_price + coupon_cf * elapsed_fraction

    def price_error(y: float) -> float:
        dfs = np.power(1.0 + y / coupon_freq, -coupon_freq * cf_times)
        return float(np.dot(cash_flows, dfs) - target_dirty_price)

    return float(brentq(price_error, -0.05, 0.50, xtol=1e-7, maxiter=60))


def generate_bonds_universe(
    rng: np.random.Generator,
    n_bonds: int,
    as_of_date: date,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate the synthetic corporate bond universe and liquid/illiquid flags."""
    sectors = rng.choice(SECTORS, size=n_bonds, p=SECTOR_WEIGHTS)
    ratings = rng.choice(RATINGS, size=n_bonds, p=RATING_WEIGHTS)
    coupon_freqs = rng.choice([1, 2, 4], size=n_bonds, p=[0.45, 0.45, 0.10])
    is_liquid = rng.random(n_bonds) < 0.35

    rows: list[dict[str, object]] = []
    for i in range(n_bonds):
        sector = str(sectors[i])
        rating = str(ratings[i])
        freq = int(coupon_freqs[i])
        liquid = bool(is_liquid[i])

        issuer_pool = ISSUERS_BY_SECTOR[sector]
        issuer = str(issuer_pool[int(rng.integers(0, len(issuer_pool)))])

        # Issue size correlates mildly with liquidity
        if liquid:
            issue_size_cr = float(np.round(rng.uniform(400.0, 5000.0), 2))
        else:
            issue_size_cr = float(np.round(rng.uniform(50.0, 1200.0), 2))

        # Issued 200 to 1,825 days prior to as_of_date so all bonds span the 180-day window
        issue_offset_days = int(rng.integers(200, 1826))
        issue_date = as_of_date - timedelta(days=issue_offset_days)

        # Remaining maturity from as_of_date between 0.5Y and 15.0Y
        rem_maturity_years = float(rng.uniform(0.5, 15.0))
        maturity_date = as_of_date + timedelta(days=int(round(rem_maturity_years * 365.25)))

        # Coupon rate: ~8% zero-coupon bonds, otherwise realistic 5.5% to 11.5%
        if rng.random() < 0.08:
            coupon_rate = 0.0
        else:
            rf = nelson_siegel_spot_rate(rem_maturity_years)
            spread = compute_true_credit_spread_bps(rating, sector, rem_maturity_years) / 10000.0
            raw_coupon = rf + spread + float(rng.normal(0.0, 0.005))
            coupon_rate = float(np.round(np.clip(raw_coupon, 0.045, 0.115), 4))

        rows.append(
            {
                "bond_id": f"BOND_{i + 1:04d}",
                "issuer": issuer,
                "sector": sector,
                "credit_rating": rating,
                "coupon_rate": coupon_rate,
                "coupon_freq": freq,
                "issue_date": issue_date.isoformat(),
                "maturity_date": maturity_date.isoformat(),
                "face_value": 100.0,
                "issue_size_cr": issue_size_cr,
                "is_callable": bool(rng.random() < 0.20),
            }
        )

    return pd.DataFrame(rows), is_liquid


def simulate_historical_trades(
    rng: np.random.Generator,
    bonds_df: pd.DataFrame,
    is_liquid: np.ndarray,
    as_of_date: date,
    lookback_days: int = 180,
) -> pd.DataFrame:
    """Simulate 180 days of secondary-market trades with bimodal liquidity and regime shock."""
    trade_rows: list[dict[str, object]] = []
    trade_counter = 1
    shock_start_date = as_of_date - timedelta(days=20)

    for idx, bond in bonds_df.iterrows():
        liquid = bool(is_liquid[idx])
        maturity_date = date.fromisoformat(str(bond["maturity_date"]))
        rating = str(bond["credit_rating"])
        sector = str(bond["sector"])
        coupon_rate = float(bond["coupon_rate"])
        coupon_freq = int(bond["coupon_freq"])
        face_value = float(bond["face_value"])
        issue_size_cr = float(bond["issue_size_cr"])

        if liquid:
            n_trades = int(rng.integers(15, 51))
            # Ensure at least one trade in the last 5 days [0..4 days ago]
            recent_offset = int(rng.integers(0, 5))
            other_offsets = rng.integers(0, lookback_days, size=n_trades - 1)
            offsets = np.concatenate(([recent_offset], other_offsets))
        else:
            # Illiquid: 0-3 trades, all between 30 and 180 days ago
            n_trades = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.35, 0.25, 0.15]))
            if n_trades == 0:
                continue
            offsets = rng.integers(30, lookback_days + 1, size=n_trades)

        # Sort chronologically (oldest first)
        offsets = np.sort(offsets)[::-1]

        for offset in offsets:
            t_date = as_of_date - timedelta(days=int(offset))
            years_to_mat = (maturity_date - t_date).days / 365.25
            if years_to_mat <= 0.05:
                continue

            rf_spot = nelson_siegel_spot_rate(years_to_mat)
            credit_spread_bps = compute_true_credit_spread_bps(rating, sector, years_to_mat)
            liq_premium_bps = compute_liquidity_premium_bps(issue_size_cr)

            # Regime shift shock: +45 bps on BBB and lower ratings in the final 20 days
            regime_shock_bps = 45.0 if (t_date >= shock_start_date and rating in SHOCKED_RATINGS) else 0.0
            noise_bps = float(rng.normal(0.0, 4.0))

            true_yield = rf_spot + (credit_spread_bps + liq_premium_bps + regime_shock_bps + noise_bps) / 10000.0
            true_yield = max(0.01, true_yield)

            dirty_price, accrued = bond_dirty_price_and_accrued(
                coupon_rate=coupon_rate,
                coupon_freq=coupon_freq,
                face_value=face_value,
                years_to_maturity=years_to_mat,
                ytm=true_yield,
            )
            clean_price = max(1.0, dirty_price - accrued)

            # Solve YTM from clean price using brentq to guarantee exact DCF consistency
            ytm = solve_ytm_from_clean_price(
                clean_price=clean_price,
                coupon_rate=coupon_rate,
                coupon_freq=coupon_freq,
                face_value=face_value,
                years_to_maturity=years_to_mat,
            )

            trade_vol = float(np.round(rng.lognormal(mean=1.2 if liquid else 0.2, sigma=0.7), 2))
            trade_vol = max(0.05, trade_vol)

            trade_rows.append(
                {
                    "trade_id": f"TRD_{trade_counter:06d}",
                    "bond_id": str(bond["bond_id"]),
                    "trade_date": t_date.isoformat(),
                    "clean_price": round(clean_price, 4),
                    "yield_to_maturity": round(ytm, 6),
                    "trade_volume_cr": trade_vol,
                }
            )
            trade_counter += 1

    trades_df = pd.DataFrame(trade_rows)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(["trade_date", "trade_id"]).reset_index(drop=True)
    return trades_df


@app.command()
def main(
    output_dir: Path = typer.Option(
        Path("data/sample"),
        "--output-dir",
        help="Directory where generated CSV files will be written.",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for deterministic market simulation.",
    ),
    n_bonds: int = typer.Option(
        1500,
        "--n-bonds",
        help="Number of corporate bonds to generate in the universe.",
    ),
    as_of_date_str: str = typer.Option(
        "2026-12-01",
        "--as-of-date",
        help="Simulation end date in ISO format (YYYY-MM-DD).",
    ),
) -> None:
    """Generate yield_curve.csv, bonds_universe.csv, and historical_trades.csv."""
    as_of_date = date.fromisoformat(as_of_date_str)
    rng = np.random.default_rng(seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    yield_curve_df = build_yield_curve()
    bonds_df, is_liquid = generate_bonds_universe(rng=rng, n_bonds=n_bonds, as_of_date=as_of_date)
    trades_df = simulate_historical_trades(
        rng=rng,
        bonds_df=bonds_df,
        is_liquid=is_liquid,
        as_of_date=as_of_date,
    )

    yield_curve_df.to_csv(output_dir / "yield_curve.csv", index=False)
    bonds_df.to_csv(output_dir / "bonds_universe.csv", index=False)
    trades_df.to_csv(output_dir / "historical_trades.csv", index=False)

    typer.echo(
        f"Generated {len(yield_curve_df)} yield curve points, "
        f"{len(bonds_df)} bonds, and {len(trades_df)} trades in {output_dir}"
    )


if __name__ == "__main__":
    app()
