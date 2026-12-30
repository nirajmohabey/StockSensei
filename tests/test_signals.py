"""Boundary, tie and missing-date checks for the scoring rules."""
import numpy as np
import pandas as pd
import pytest

from stocksensei.analysis.features import compute_features
from stocksensei.analysis.forecasting import run_forecast
from stocksensei.analysis.signals import build_signal

NO_FORECAST = {"ok": False}


def frame(close, end="2026-06-30"):
    index = pd.bdate_range(end=end, periods=len(close))
    return compute_features(pd.DataFrame({"Close": np.asarray(close, dtype=float)}, index=index))


def signal(stock, market):
    return build_signal("TEST", stock, market, NO_FORECAST)


def test_thirty_day_return_starts_thirty_intervals_back():
    # The stock's only gain is the first of the 30 intervals. A 29-interval window misses it.
    stock = [100.0] * 70 + [110.0] * 30
    result = signal(frame(stock), frame([100.0] * 100))
    assert result["explanation"]["relative_strength"].startswith("outperforming")
    # One day later the gain is outside the window.
    result = signal(frame(stock + [110.0]), frame([100.0] * 101))
    assert result["explanation"]["relative_strength"].startswith("inline")


@pytest.mark.parametrize("shared,expected", [(30, "unavailable"), (31, "outperforming")])
def test_thirty_one_shared_closes_are_required(shared, expected):
    stock = frame(np.linspace(100, 150, 80))
    market = frame([100.0] * 80).tail(shared)
    assert signal(stock, market)["explanation"]["relative_strength"].startswith(expected)


def test_missing_dates_are_aligned_before_counting():
    close = pd.Series(np.linspace(100, 160, 90))
    stock, market = frame(close), frame([100.0] * 90)
    market.iloc[[-5, -12], market.columns.get_loc("Close")] = np.nan
    stock = stock.drop(stock.index[-20])
    both = stock["Close"].index.intersection(market["Close"].dropna().index)
    # Put a jump exactly on the 31st shared close from the end.
    start = both[-31]
    stock.loc[stock.index > start, "Close"] = 200.0
    stock.loc[stock.index <= start, "Close"] = 100.0
    assert signal(stock, market)["explanation"]["relative_strength"].startswith("outperforming")


@pytest.mark.parametrize("price", [100.0, 0.1, 333.33])
def test_equal_averages_are_neutral(price):
    # An earlier price change leaves rounding residue in the rolling means.
    flat = frame([7.7, 1234.5678] * 10 + [price] * 80)
    result = signal(flat, flat)
    assert result["explanation"]["trend"] == "neutral (MA20 = MA50)"
    assert result["explanation"]["market"] == "neutral (MA20 = MA50)"
    assert result["explanation"]["relative_strength"].startswith("inline")
    # Only the low-volatility point remains.
    assert result["score"] == 1 and result["signal"] == "HOLD"


@pytest.mark.parametrize("end,label,points", [(200, "bullish", 1), (50, "bearish", -1), (100, "neutral", 0)])
def test_market_score(end, label, points):
    stock = frame(np.linspace(100, 120, 90))
    result = signal(stock, frame(np.linspace(100, end, 90)))
    assert result["explanation"]["market"].startswith(label)
    without = signal(stock, frame([100.0] * 10))
    strength = {"out": 1, "und": -1, "inl": 0}[result["explanation"]["relative_strength"][:3]]
    assert result["score"] == without["score"] + points + strength


def test_volatility_penalty_fires_after_a_shock():
    calm = 100 * np.cumprod(1 + np.tile([0.005, -0.005], 100))
    shock = calm[-1] * np.cumprod(1 + np.tile([0.05, -0.05], 10))
    result = signal(frame(np.r_[calm, shock]), frame([100.0] * 220))
    assert result["explanation"]["volatility"] == "elevated (uncertain)"
    # Five times the usual spread is still calm when the yearly figure stays low.
    small = calm[-1] * np.cumprod(1 + np.tile([0.012, -0.012], 10))
    assert signal(frame(np.r_[calm, small]), frame([100.0] * 220))["explanation"]["volatility"] == "high"


@pytest.mark.parametrize("last,direction", [(100.0, "flat"), (101.0, "up"), (99.0, "down")])
def test_short_history_direction(last, direction):
    assert run_forecast(frame([100.0] * 54 + [last])["Close"])["forecast_direction"] == direction
