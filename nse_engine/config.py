"""V2 Typed application configuration - separate from V1 config.yaml.

V2 configuration uses pydantic-settings with environment variable support
and .env file loading. All settings are independent of the V1 nse-engine
repository's config.yaml to prevent unintended side effects.

V1 config.yaml remains frozen and unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal

from pydantic import Field, validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Type aliases for configuration values
Environment = Literal["development", "test", "production"]
OutputTarget = Literal["telegram", "whatsapp", "sheet", "disabled"]


@dataclass
class V2Config:
    """V2 configuration data class - represents the settled configuration.

    This dataclass is completely independent of the V1 nse-engine
    repository's config.yaml. Changes to V1 will not affect V2
    and vice versa.
    """

    # Environment and logging
    environment: Environment = "development"
    log_level: str = "INFO"
    timezone: str = "Asia/Kolkata"
    base_currency: str = "INR"

    # Data configuration
    data_dir: Path = field(default=Path("data"))
    history_days: int = 600  # Calendar days of prices kept/used
    screener_top_k: int = 80  # Refresh fundamentals for top-K momentum stocks weekly
    screener_gap_seconds: float = 8.0  # Polite gap between Screener page requests

    # Screening and scoring
    min_price: float = 50.0  # Minimum price filter (Rs)
    min_turnover_cr: float = 10.0  # Minimum 20-day median turnover (Rs crore)
    max_vol_quantile: float = 0.90  # Drop stocks above this 1-year volatility quantile
    near_high_pct: float = 0.75  # Price >= this % of 52-week high
    regime: str = "nifty500_above_200_dma"  # Market regime filter

    # Portfolio configuration
    capital: float = 1000000.0  # Paper capital (Rs)
    cost_per_side: float = 0.003  # Brokerage + STT + stamp + slippage per buy and sell (fraction)

    # Output configuration
    telegram: bool = False  # On when TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID set
    whatsapp: bool = False  # On when WHATSAPP_PHONE + CALLMEBOT_KEY set
    sheet: bool = False  # On when GOOGLE_SA_JSON + SHEET_ID set
    sheet_tab: str = "🚀 V2 RESEARCH"  # Google Sheet tab reserved for this engine
    extra_sheet_ids: list[str] = field(default_factory=list)  # Additional sheets to copy tabs into

    # Walk-forward validation
    wf_train_days: int = 365  # Walk-forward training window (days)
    wf_test_days: int = 60  # Walk-forward test period (days)
    wf_step_days: int = 30  # How many days to roll forward each cycle
    wf_preserve_holdout: bool = True  # Whether to preserve untouched holdout set

    # Risk management
    max_drawdown_guard: float = 25.0  # Maximum drawdown (%) before exposure reduction
    var_confidence: float = 0.95  # VaR confidence level
    max_position_pct: float = 10.0  # Max single position size (%)
    max_sector_exposure: float = 25.0  # Max sector concentration (%)

    # Multibagger screening
    min_eps_growth_cagr: float = 10.0  # Minimum 3Y EPS CAGR (%)
    min_revenue_growth_cagr: float = 8.0  # Minimum 3Y Revenue CAGR (%)
    min_roce: float = 15.0  # Minimum ROCE (%)
    max_leverage: float = 2.0  # Maximum Debt/Equity ratio

    # Configuration provenance - track when/where config was loaded
    _loaded_at: str = field(default_factory=lambda: __import__("datetime").datetime.now().isoformat())
    _load_source: str = field(default="V2 config dataclass, not from env vars")

    def __post_init__(self):
        """Validate configuration values after initialization."""
        # Ensure data_dir is absolute or relative to CWD
        if self.data_dir.is_absolute():
            self.data_dir = self.data_dir
        else:
            # Make relative to the package root
            self.data_dir = Path(__import__("nse_engine").__file__).parent / self.data_dir

        # Validate percentage values
        if not 0 < self.min_turnover_cr:
            raise ValueError("min_turnover_cr must be positive")
        if not 0 < self.max_vol_quantile <= 1:
            raise ValueError("max_vol_quantile must be in (0, 1]")
        if not 0 < self.near_high_pct <= 1:
            raise ValueError("near_high_pct must be in (0, 1]")
        if self.capital <= 0:
            raise ValueError("capital must be positive")
        if not 0 < self.cost_per_side:
            raise ValueError("cost_per_side must be positive")


def load_config_from_env() -> V2Config:
    """Load V2 configuration from environment variables.

    Environment variables use NSE_ENGINE_V2_ prefix.
    Example: export NSE_ENGINE_V2_CAPITAL=5000000

    Returns
        V2Config instance with environment variable overrides applied
    """
    import os

    # Start with defaults
    config = V2Config()

    # Map environment variable names to config fields
    env_mapping: Dict[str, str] = {
        "NSE_ENGINE_V2_ENVIRONMENT": "environment",
        "NSE_ENGINE_V2_LOG_LEVEL": "log_level",
        "NSE_ENGINE_V2_TIMEZONE": "timezone",
        "NSE_ENGINE_V2_MIN_PRICE": "min_price",
        "NSE_ENGINE_V2_MIN_TURNOVER_CR": "min_turnover_cr",
        "NSE_ENGINE_V2_MAX_VOL_QUANTILE": "max_vol_quantile",
        "NSE_ENGINE_V2_NEAR_HIGH_PCT": "near_high_pct",
        "NSE_ENGINE_V2_REGIME": "regime",
        "NSE_ENGINE_V2_CAPITAL": "capital",
        "NSE_ENGINE_V2_COST_PER_SIDE": "cost_per_side",
        "NSE_ENGINE_V2_TELEGRAM": "telegram",
        "NSE_ENGINE_V2_WHATSAPP": "whatsapp",
        "NSE_ENGINE_V2_SHEET": "sheet",
        "NSE_ENGINE_V2_SHEET_TAB": "sheet_tab",
        "NSE_ENGINE_V2_WF_TRAIN_DAYS": "wf_train_days",
        "NSE_ENGINE_V2_WF_TEST_DAYS": "wf_test_days",
        "NSE_ENGINE_V2_WF_STEP_DAYS": "wf_step_days",
        "NSE_ENGINE_V2_PRESERVE_HOLDOUT": "wf_preserve_holdout",
        "NSE_ENGINE_V2_MAX_DD_GUARD": "max_drawdown_guard",
        "NSE_ENGINE_V2_VAR_CONFIDENCE": "var_confidence",
        "NSE_ENGINE_V2_MAX_POSITION_PCT": "max_position_pct",
        "NSE_ENGINE_V2_MAX_SECTOR_EXPOSURE": "max_sector_exposure",
        "NSE_ENGINE_V2_MIN_EPS_GROWTH_CAGR": "min_eps_growth_cagr",
        "NSE_ENGINE_V2_MIN_REVENUE_GROWTH_CAGR": "min_revenue_growth_cagr",
        "NSE_ENGINE_V2_MIN_ROCE": "min_roce",
        "NSE_ENGINE_V2_MAX_LEVERAGE": "max_leverage",
    }

    # Apply environment variable overrides
    for env_var, config_key in env_mapping.items():
        if env_var in os.environ:
            value_str = os.environ[env_var]
            # Type conversion based on config field type
            field_value = getattr(config, config_key)
            field_type = type(field_value)

            try:
                if field_type == bool:
                    value = value_str.lower() in ("true", "1", "yes", "on")
                elif field_type == int:
                    value = int(value_str)
                elif field_type == float:
                    value = float(value_str)
                elif field_type == Path:
                    value = Path(value_str)
                else:
                    value = value_str  # Keep as string

                # Validate the value can be accepted
                setattr(config, config_key, value)
            except (ValueError, TypeError) as e:
                # Log and skip invalid values
                print(f"Warning: Invalid value for {env_var}: {e}")

    # Update load source tracking
    config._load_source = "V2 config with environment variable overrides"

    return config


# Default config instance for easy importing
default_config = V2Config()