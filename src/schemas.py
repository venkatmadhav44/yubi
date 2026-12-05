"""Strict Pydantic v2 data contracts for fixed-income valuation and calibration."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SectorType = Literal[
    "Financials",
    "Energy",
    "Infrastructure",
    "Manufacturing",
    "Telecom",
    "PSU",
]

CreditRatingType = Literal[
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


class YieldCurvePoint(BaseModel):
    """Single point on the sovereign benchmark zero/spot yield curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenor_years: float = Field(..., gt=0.0, description="Maturity tenor in years.")
    spot_rate: float = Field(..., description="Continuous/annualized spot rate (e.g. 0.065 for 6.5%).")


class BondStatic(BaseModel):
    """Static reference and term-sheet attributes for a corporate bond."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str = Field(..., min_length=1)
    issuer: str = Field(..., min_length=1)
    sector: SectorType
    credit_rating: CreditRatingType
    coupon_rate: float = Field(..., ge=0.0, description="Annual coupon rate in decimal (e.g. 0.0825).")
    coupon_freq: Literal[1, 2, 4]
    issue_date: date
    maturity_date: date
    face_value: float = Field(default=100.0, gt=0.0)
    issue_size_cr: float = Field(..., gt=0.0, description="Total issue size in INR Crores.")
    is_callable: bool

    @field_validator("coupon_freq", mode="before")
    @classmethod
    def coerce_coupon_freq(cls, value: object) -> object:
        """Coerce stringified integer coupon frequencies (e.g. from CSV) to int."""
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return value

    @model_validator(mode="after")
    def validate_dates(self) -> BondStatic:
        """Ensure bond maturity strictly follows its issue date."""
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after issue_date ({self.issue_date})."
            )
        return self


class TradeRecord(BaseModel):
    """Observed secondary-market corporate bond transaction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_id: str = Field(..., min_length=1)
    bond_id: str = Field(..., min_length=1)
    trade_date: date
    clean_price: float = Field(..., gt=0.0)
    yield_to_maturity: float
    trade_volume_cr: float = Field(..., gt=0.0)


class ValuationOutput(BaseModel):
    """Model valuation point estimate and calibrated conformal prediction intervals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str = Field(..., min_length=1)
    as_of_date: date
    predicted_spread_bps: float
    spread_lower_bps: float
    spread_upper_bps: float
    predicted_clean_price: float
    price_lower: float
    price_upper: float
    confidence_level: float = Field(default=0.90, gt=0.0, lt=1.0)
    days_since_last_trade: int = Field(..., ge=0)

    @model_validator(mode="after")
    def validate_intervals(self) -> ValuationOutput:
        """Enforce non-crossing prediction interval invariants for both price and spread."""
        if not (self.price_lower <= self.predicted_clean_price <= self.price_upper):
            raise ValueError(
                "Price interval invariant violated: expected "
                f"price_lower ({self.price_lower}) <= predicted_clean_price ({self.predicted_clean_price}) "
                f"<= price_upper ({self.price_upper})."
            )
        if not (self.spread_lower_bps <= self.predicted_spread_bps <= self.spread_upper_bps):
            raise ValueError(
                "Spread interval invariant violated: expected "
                f"spread_lower_bps ({self.spread_lower_bps}) <= predicted_spread_bps ({self.predicted_spread_bps}) "
                f"<= spread_upper_bps ({self.spread_upper_bps})."
            )
        return self
