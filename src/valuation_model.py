"""Liquidity-Adaptive Conformalized Quantile Regression (CQR) valuation engine."""

from __future__ import annotations

import math
from datetime import date
from typing import Final

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.curve_engine import YieldCurve, price_from_z_spread
from src.invariants import enforce_no_arbitrage_bounds
from src.schemas import BondStatic, ValuationOutput

FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "comp_spread_mean_bps",
    "comp_spread_std_bps",
    "comp_min_distance",
    "days_since_last_trade",
    "log_days_since_last_trade",
    "own_last_spread_bps",
    "has_own_trade_history",
    "spread_delta_since_own_trade_bps",
    "trailing_30d_trade_count",
    "trailing_30d_volume_cr",
    "log_issue_size_cr",
    "time_to_maturity_years",
    "modified_duration",
    "convexity",
    "coupon_rate",
    "rating_numeric",
    "is_callable",
    "sector_Financials",
    "sector_Energy",
    "sector_Infrastructure",
    "sector_Manufacturing",
    "sector_Telecom",
    "sector_PSU",
)


def compute_illiquidity_scale(df: pd.DataFrame) -> np.ndarray:
    """Compute positive difficulty/illiquidity scale sigma(X_i) >= 1.0."""
    days = df["days_since_last_trade"].to_numpy(dtype=np.float64)
    no_history = (df["has_own_trade_history"].to_numpy(dtype=np.float64) == 0.0).astype(
        np.float64
    )
    return 1.0 + 0.35 * np.log1p(np.maximum(0.0, days)) + 0.15 * no_history


class IlliquidBondValuationEngine:
    """Quantile GBDT + Liquidity-Adaptive CQR engine for Z-spread and bond price intervals."""

    def __init__(
        self,
        alpha: float = 0.10,
        random_state: int = 42,
        calib_fraction: float = 0.25,
        max_iter: int = 150,
        max_depth: int = 4,
        learning_rate: float = 0.06,
        min_samples_leaf: int = 30,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        if not (0.05 <= calib_fraction <= 0.50):
            raise ValueError(f"calib_fraction must be in [0.05, 0.50], got {calib_fraction}.")

        self.alpha = alpha
        self.random_state = random_state
        self.calib_fraction = calib_fraction
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.learning_rate = learning_rate

        self._model_low = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha / 2.0,
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self._model_mid = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.50,
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self._model_high = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=1.0 - alpha / 2.0,
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )

        self.q_hat_: float = 0.0
        self.n_train_: int = 0
        self.n_cal_: int = 0
        self.is_fitted_: bool = False

    def _extract_X(self, df: pd.DataFrame) -> np.ndarray:
        """Extract ordered numeric feature matrix."""
        return df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)

    def fit(
        self,
        df: pd.DataFrame,
        y_spread_col: str = "z_spread_bps",
        date_col: str = "trade_date",
    ) -> IlliquidBondValuationEngine:
        """Fit base quantile regressors on early dates and calibrate CQR on recent dates."""
        if df.empty:
            raise ValueError("Cannot fit IlliquidBondValuationEngine on an empty DataFrame.")

        ordered = df.sort_values(date_col).reset_index(drop=True)
        unique_dates = ordered[date_col].unique()

        if len(unique_dates) >= 4:
            split_idx = max(1, int(math.floor(len(unique_dates) * (1.0 - self.calib_fraction))))
            split_idx = min(split_idx, len(unique_dates) - 1)
            cutoff_date = unique_dates[split_idx]
            train_mask = ordered[date_col] < cutoff_date
            cal_mask = ~train_mask
        else:
            split_row = max(1, int(math.floor(len(ordered) * (1.0 - self.calib_fraction))))
            split_row = min(split_row, len(ordered) - 1)
            train_mask = np.zeros(len(ordered), dtype=bool)
            train_mask[:split_row] = True
            cal_mask = ~train_mask

        train_df = ordered.loc[train_mask]
        cal_df = ordered.loc[cal_mask]

        X_train = self._extract_X(train_df)
        y_train = train_df[y_spread_col].to_numpy(dtype=np.float64)

        self._model_low.fit(X_train, y_train)
        self._model_mid.fit(X_train, y_train)
        self._model_high.fit(X_train, y_train)

        # Hold-out conformal calibration
        q_low_cal, _, q_high_cal = self.predict_raw_quantiles(cal_df)
        y_cal = cal_df[y_spread_col].to_numpy(dtype=np.float64)
        sigma_cal = compute_illiquidity_scale(cal_df)

        scores = np.maximum(q_low_cal - y_cal, y_cal - q_high_cal) / sigma_cal
        n_cal = len(scores)

        # Recency-weighted conformal quantile (adapts rapidly to recent regime shifts)
        cal_dates = pd.to_datetime(cal_df[date_col])
        age_days = (cal_dates.max() - cal_dates).dt.days.to_numpy(dtype=np.float64)
        cal_weights = np.exp(-age_days / 7.0)
        cal_weights /= cal_weights.sum()

        order = np.argsort(scores)
        sorted_scores = scores[order]
        sorted_weights = cal_weights[order]
        cum_weights = np.cumsum(sorted_weights)
        target_level = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / max(1, n_cal)))
        q_idx = int(np.searchsorted(cum_weights, target_level, side="left"))
        q_idx = min(q_idx, n_cal - 1)
        self.q_hat_ = float(sorted_scores[q_idx])

        self.n_train_ = len(train_df)
        self.n_cal_ = n_cal
        self.is_fitted_ = True
        return self

    def predict_raw_quantiles(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict uncalibrated quantile spreads with row-wise quantile crossing prevention."""
        X = self._extract_X(df)
        q_low = self._model_low.predict(X)
        q_mid = self._model_mid.predict(X)
        q_high = self._model_high.predict(X)

        sorted_q = np.sort(np.column_stack([q_low, q_mid, q_high]), axis=1)
        return sorted_q[:, 0], sorted_q[:, 1], sorted_q[:, 2]

    def predict_spread_intervals(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict liquidity-adaptive CQR Z-spread intervals (s_low, s_mid, s_high) in bps."""
        if not self.is_fitted_:
            raise RuntimeError("IlliquidBondValuationEngine must be fitted before prediction.")

        q_low, q_mid, q_high = self.predict_raw_quantiles(df)
        sigma = compute_illiquidity_scale(df)
        margin = self.q_hat_ * sigma

        s_low = np.minimum(q_mid, q_low - margin)
        s_high = np.maximum(q_mid, q_high + margin)
        return s_low, q_mid, s_high

    def predict_valuations(
        self,
        features_df: pd.DataFrame,
        bonds_by_id: dict[str, BondStatic],
        curve: YieldCurve,
        as_of_date: date,
        enforce_invariants: bool = True,
    ) -> list[ValuationOutput]:
        """Map calibrated Z-spread intervals to deterministic clean-price ValuationOutputs."""
        s_low_arr, s_mid_arr, s_high_arr = self.predict_spread_intervals(features_df)
        confidence_level = 1.0 - self.alpha

        outputs: list[ValuationOutput] = []
        for idx, row in enumerate(features_df.itertuples(index=False)):
            bond_id = str(row.bond_id)
            bond = bonds_by_id[bond_id]
            s_low = float(s_low_arr[idx])
            s_mid = float(s_mid_arr[idx])
            s_high = float(s_high_arr[idx])

            # Inverse price-spread monotonicity: higher spread -> lower price
            p_low = price_from_z_spread(bond, as_of_date, curve, s_high)
            p_mid = price_from_z_spread(bond, as_of_date, curve, s_mid)
            p_high = price_from_z_spread(bond, as_of_date, curve, s_low)

            if enforce_invariants:
                s_low, s_mid, s_high, p_low, p_mid, p_high = enforce_no_arbitrage_bounds(
                    bond=bond,
                    settlement_date=as_of_date,
                    curve=curve,
                    s_low=s_low,
                    s_mid=s_mid,
                    s_high=s_high,
                    p_low=p_low,
                    p_mid=p_mid,
                    p_high=p_high,
                )

            outputs.append(
                ValuationOutput(
                    bond_id=bond_id,
                    as_of_date=as_of_date,
                    predicted_spread_bps=round(s_mid, 4),
                    spread_lower_bps=round(s_low, 4),
                    spread_upper_bps=round(s_high, 4),
                    predicted_clean_price=round(p_mid, 4),
                    price_lower=round(p_low, 4),
                    price_upper=round(p_high, 4),
                    confidence_level=confidence_level,
                    days_since_last_trade=int(row.days_since_last_trade),
                )
            )
        return outputs
