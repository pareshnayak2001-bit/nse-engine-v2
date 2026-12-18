"""Instrument master records used to identify listed securities."""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Instrument(BaseModel):
    """Exchange instrument identity and listing metadata."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=1)
    company_name: str = Field(min_length=1)
    exchange: str = "NSE"
    series: str = "EQ"
    isin: str | None = None
    listing_date: date | None = None
    delisting_date: date | None = None
    face_value: Decimal | None = Field(default=None, gt=0)
    lot_size: int = Field(default=1, ge=1)
    source: str = Field(min_length=1)

    @field_validator("symbol", "exchange", "series")
    @classmethod
    def normalize_identifiers(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("identifier must not be blank")
        return normalized

    @field_validator("isin")
    @classmethod
    def normalize_isin(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else None

    @field_validator("company_name")
    @classmethod
    def normalize_company_name(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("company_name must not be blank")
        return normalized

    @field_validator("source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("source must not be blank")
        return normalized

    @field_validator("delisting_date")
    @classmethod
    def delisting_not_before_listing(
        cls, value: date | None, info: object
    ) -> date | None:
        listing_date = getattr(info, "data", {}).get("listing_date")
        if value is not None and listing_date is not None and value < listing_date:
            raise ValueError("delisting_date cannot precede listing_date")
        return value
