"""Corporate-action records required for total-return research."""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CorporateAction(BaseModel):
    """One corporate action with an ex-date and source provenance.

    Split and bonus ratios use new_shares / old_shares. For example, a 1:2
    split (one old share becomes two new shares) is represented as 2.0.
    Cash dividends are represented in rupees per share.
    """

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=1)
    action_type: Literal["split", "bonus", "dividend", "rights", "other"]
    ex_date: date
    record_date: date | None = None
    ratio: Decimal | None = Field(default=None, gt=0)
    cash_amount: Decimal | None = Field(default=None, ge=0)
    currency: str = "INR"
    source: str = Field(min_length=1)
    retrieved_at: datetime

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @model_validator(mode="after")
    def validate_action_value(self) -> "CorporateAction":
        if self.action_type in {"split", "bonus", "rights"} and self.ratio is None:
            raise ValueError("ratio is required for split, bonus and rights actions")
        if self.action_type == "dividend" and self.cash_amount is None:
            raise ValueError("cash_amount is required for dividend actions")
        return self

    @field_validator("source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("source must not be blank")
        return normalized

    @field_validator("retrieved_at")
    @classmethod
    def require_aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware")
        return value
