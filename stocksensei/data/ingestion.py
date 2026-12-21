"""Fetch OHLCV via yfinance; optional CSV cache (no database)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from stocksensei.artifacts import fresh, publish
from stocksensei.config import CACHE_DIR, DEFAULT_PERIOD, HISTORY_ROWS, MARKET_SYMBOL, history_period, ticker

logger = logging.getLogger(__name__)


def _ensure_cache_dir() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(symbol: str, period: str) -> Path:
    safe = symbol.replace("^", "IDX_").replace("/", "_")
    return CACHE_DIR / f"{safe}_{period}.csv"


def _date_only_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Naive calendar dates for daily bars; fixes tz-aware CSV reload and yfinance indices."""
    dt = pd.to_datetime(idx, utc=True)
    if not isinstance(dt, pd.DatetimeIndex):
        dt = pd.DatetimeIndex(dt)
    return pd.to_datetime(dt.strftime("%Y-%m-%d"))


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out.columns = [str(c).strip().replace(" ", "_") for c in out.columns]
    colmap = {c.lower(): c for c in out.columns}
    rename = {}
    for want in ("Open", "High", "Low", "Close", "Volume"):
        for key, orig in colmap.items():
            if key == want.lower():
                rename[orig] = want
                break
    out = out.rename(columns=rename)
    if not isinstance(out.index, pd.DatetimeIndex):
        if "Date" in out.columns:
            out = out.set_index("Date")
        elif "date" in out.columns:
            out = out.set_index("date")
    out.index = _date_only_index(out.index)
    out.index.name = "Date"
    out = out.sort_index()
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c not in out.columns:
            logger.warning("Column %s missing after standardize", c)
    return out


def fetch_equity(
    symbol: str,
    period: str = DEFAULT_PERIOD,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Download equity history for `symbol`. Optionally read/write CSV under outputs/cache.
    """
    symbol = ticker(symbol)
    period = history_period(period)
    _ensure_cache_dir()
    path = _cache_path(symbol, period)

    if use_cache and fresh(path):
        logger.info("Loading %s from cache", symbol)
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return _standardize(df.tail(HISTORY_ROWS))

    logger.info("Downloading %s period=%s", symbol, period)
    instrument = yf.Ticker(symbol)
    df = instrument.history(period=period, interval="1d", auto_adjust=True, timeout=8)
    if df.empty:
        raise ValueError(f"No data returned for symbol {symbol!r}")

    df = _standardize(df.tail(HISTORY_ROWS))
    if use_cache:
        with publish(path) as staged:
            df.to_csv(staged, index_label="Date")
    return df


def fetch_market_index(
    period: str = DEFAULT_PERIOD,
    use_cache: bool = True,
) -> pd.DataFrame:
    """S&P 500 proxy via ^GSPC."""
    return fetch_equity(MARKET_SYMBOL, period=period, use_cache=use_cache)
