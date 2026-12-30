"""The backtest must not see the future, and must charge for trades."""
import numpy as np
import pandas as pd
import pytest

from stocksensei.analysis import backtest as module
from stocksensei.analysis.backtest import backtest, daily_signals


def prices(close):
    return pd.DataFrame({"Close": np.asarray(close, float)}, index=pd.bdate_range("2024-01-01", periods=len(close)))


def noisy(seed, days=140, drift=0.0):
    return prices(100 * np.cumprod(1 + np.random.default_rng(seed).normal(drift, 0.01, days)))


def test_later_prices_do_not_change_earlier_signals():
    stock, market = noisy(1, drift=0.004), noisy(2, drift=0.004)
    before = daily_signals(stock.iloc[:100], market.iloc[:100], use_forecast=False)
    stock.iloc[100:] *= 3
    market.iloc[100:] /= 3
    after = daily_signals(stock, market, use_forecast=False)
    pd.testing.assert_series_equal(before, after.iloc[: len(before)])
    assert len(set(before)) > 1


@pytest.fixture
def fixed(monkeypatch):
    def use(signals, stock):
        index = stock.index[-len(signals):]
        monkeypatch.setattr(module, "daily_signals", lambda *_, **__: pd.Series(signals, index=index, dtype=object))
        return backtest(stock, stock, cost_bps=100)

    return use


def test_returns_start_the_day_after_the_signal(fixed):
    stock = prices([100.0] * 56 + [100, 110, 121, 121, 60.5])
    # Buy at 110, keep on HOLD, sell at 121 before the fall.
    result = fixed(["HOLD", "BUY", "HOLD", "SELL", "HOLD"], stock)
    assert result["trades"] == 2
    assert result["strategy"]["total_return_pct"] == pytest.approx(100 * (1.09 * 0.99 - 1), abs=0.01)
    assert result["buy_and_hold"]["total_return_pct"] == pytest.approx(100 * (1.09 * 1.1 * 0.5 - 1), abs=0.01)
    assert result["buy_and_hold"]["max_drawdown_pct"] == -50
    assert result["beats_buy_and_hold"] is True


def test_no_buy_means_no_trades(fixed):
    result = fixed(["HOLD", "SELL", "HOLD"], noisy(3, 80))
    assert result["trades"] == 0 and result["strategy"]["total_return_pct"] == 0
    assert result["strategy"]["sharpe"] is None


def test_short_history_is_rejected():
    with pytest.raises(ValueError, match="history"):
        backtest(noisy(4, 40), noisy(5, 40))


def test_forecast_is_part_of_the_signal(monkeypatch):
    lengths = []
    monkeypatch.setattr(module, "run_forecast", lambda close: lengths.append(len(close)) or module.NO_FORECAST)
    result = backtest(noisy(6, 60), noisy(7, 60))
    assert lengths == list(range(51, 61)) and result["forecast_included"]
