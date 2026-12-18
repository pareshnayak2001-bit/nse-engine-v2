"""Point-in-time fundamental observation contracts."""

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FundamentalObservation(BaseModel):
    """A reported financial metric with publication and ingestion provenance.

    The publication timestamp determines when information became publicly
    usable in a historical simulation. Restatements must be stored as new
    observations rather than overwriting earlier records.
    """

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    period_end: date
    published_at: datetime
    value: Decimal
    currency: str = "INR"
    source: str = Field(min_length=1)
    retrieved_at: datetime

    @field_validator("published_at", "retrieved_at")
    @classmethod
    def require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def publication_must_follow_period(self) -> "FundamentalObservation":
        if self.published_at.date() < self.period_end:
            raise ValueError("published_at cannot precede the financial period end")
        return self
