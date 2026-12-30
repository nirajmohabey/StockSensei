"""Paths and tunables. All paths are derived from the package root (no hardcoded machine paths)."""

from __future__ import annotations

from pathlib import Path
import re

PACKAGE_ROOT = Path(__file__).resolve().parent
OUTPUTS_ROOT = PACKAGE_ROOT / "outputs"
FORECASTS_DIR = OUTPUTS_ROOT / "forecasts"
SIGNALS_DIR = OUTPUTS_ROOT / "signals"
PLOTS_DIR = OUTPUTS_ROOT / "plots"
CACHE_DIR = OUTPUTS_ROOT / "cache"

DEFAULT_PERIOD = "2y"
MARKET_SYMBOL = "^GSPC"

MA_SHORT = 20
MA_LONG = 50
VOL_WINDOW = 20
MOMENTUM_DAYS = 5
MOMENTUM_COL = f"momentum_{MOMENTUM_DAYS}d"
# Volatility is unusual when it is high for the year and far above the stock's own median.
TRADING_DAYS = 252
EXTREME_VOL_ANNUAL = 0.25
EXTREME_VOL_MULTIPLE = 2.5
# Trading days for relative-strength cumulative return (stock vs ^GSPC).
REL_STRENGTH_DAYS = 30
FORECAST_STEPS_CSV = 5

# Minimum daily rows before running the full signal stack (guardrail).
MIN_HISTORY_ROWS = 50
HISTORY_ROWS = 1280
PERIODS = ("3mo", "6mo", "1y", "2y", "5y")


def ticker(value: str) -> str:
    if not isinstance(value, str) or not value.isascii() or not value.isprintable():
        raise ValueError("Invalid ticker")
    symbol = value.strip().upper()
    if len(symbol) > 20 or not re.fullmatch(r"\^?[A-Z0-9]+(?:[.-][A-Z0-9]+)*", symbol):
        raise ValueError("Invalid ticker")
    if re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", symbol.partition(".")[0]):
        raise ValueError("Reserved ticker")
    return symbol


def history_period(value: str | None) -> str:
    if value is None:
        return DEFAULT_PERIOD
    if not isinstance(value, str) or value not in PERIODS:
        raise ValueError("Unsupported history period")
    return value
