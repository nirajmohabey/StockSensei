"""Core financial features: returns, MAs, volatility, trend, momentum."""

from __future__ import annotations

import pandas as pd

from stocksensei.config import MA_LONG, MA_SHORT, MOMENTUM_COL, MOMENTUM_DAYS, VOL_WINDOW


def _pct_change(s: pd.Series, periods: int = 1) -> pd.Series:
    """pct_change without deprecated default padding (pandas >= 2.2); fallback for 2.0.x."""
    try:
        return s.pct_change(periods, fill_method=None)
    except TypeError:
        return s.pct_change(periods)


def compute_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Expects index = Date, column 'Close' (and typical OHLCV).
    Adds: return_1d, ma20, ma50, rolling vol, trend_bull (ma20>ma50), momentum column (MOMENTUM_DAYS return).
    """
    if "Close" not in ohlcv.columns:
        raise ValueError("DataFrame must contain 'Close'")

    df = ohlcv.copy()
    close = df["Close"].astype(float)

    df["return_1d"] = _pct_change(close, 1)
    df[f"ma{MA_SHORT}"] = close.rolling(MA_SHORT).mean()
    df[f"ma{MA_LONG}"] = close.rolling(MA_LONG).mean()
    df[f"vol{VOL_WINDOW}"] = df["return_1d"].rolling(VOL_WINDOW).std()
    df["trend_bull"] = df[f"ma{MA_SHORT}"] > df[f"ma{MA_LONG}"]
    df[MOMENTUM_COL] = _pct_change(close, MOMENTUM_DAYS)

    return df
