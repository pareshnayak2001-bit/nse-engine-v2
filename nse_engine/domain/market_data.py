"""Canonical market-data domain models."""

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class OHLCVBar(BaseModel):
    """One daily OHLCV observation with explicit provenance."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=1)
    trading_date: date
    open: Decimal = Field(gt=0)
    high: Decimal = Field(gt=0)
    low: Decimal = Field(gt=0)
    close: Decimal = Field(gt=0)
    volume: int = Field(ge=0)
    currency: str = "INR"
    source: str = Field(min_length=1)
    retrieved_at: datetime

    @model_validator(mode="after")
    def validate_price_range(self) -> "OHLCVBar":
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high must be at least open, close and low")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("low must be no greater than open, close and high")
        return self
