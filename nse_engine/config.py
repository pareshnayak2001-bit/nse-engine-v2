"""Typed application configuration."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_prefix="NSE_ENGINE_",
        env_file=".env",
        extra="ignore",
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    timezone: str = "Asia/Kolkata"
    base_currency: str = "INR"
    data_dir: Path = Field(default=Path("data"))


def get_settings() -> AppSettings:
    """Return validated runtime settings."""
    return AppSettings()
