"""Walk-forward check of the signal rules against buy-and-hold.

Every decision uses only prices known at that close and earns the next day's return:

    python -m stocksensei.analysis.backtest --symbol AAPL --period 5y
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from stocksensei.analysis.features import compute_features
from stocksensei.analysis.forecasting import run_forecast
from stocksensei.analysis.signals import build_signal
from stocksensei.config import MIN_HISTORY_ROWS, PERIODS, TRADING_DAYS

LIVE_ROWS = 2 * TRADING_DAYS  # The live signal reads two years of prices by default.
LOOK_AHEAD = 5
NO_FORECAST = {"ok": False, "forecast_direction": "flat"}


def daily_signals(stock: pd.DataFrame, market: pd.DataFrame, *, use_forecast: bool = True) -> pd.Series:
    """Repeat the live decision at every close, with the prices known by then."""
    stock_features, market_features = compute_features(stock), compute_features(market)
    signals = {}
    for i in range(MIN_HISTORY_ROWS, len(stock_features)):
        day = stock_features.index[i]
        known = stock_features.iloc[max(0, i + 1 - LIVE_ROWS) : i + 1]
        index = market_features.loc[:day].tail(LIVE_ROWS)
        forecast = run_forecast(known["Close"]) if use_forecast else NO_FORECAST
        signals[day] = build_signal("BACKTEST", known, index, forecast)["signal"]
    return pd.Series(signals, dtype=object)


def _summary(returns: pd.Series) -> dict[str, float | None]:
    growth = (1 + returns).cumprod()
    spread = float(returns.std())
    peak = growth.cummax().clip(lower=1.0)
    return {
        "total_return_pct": round(100 * (float(growth.iloc[-1]) - 1), 2),
        "sharpe": round(float(returns.mean()) / spread * TRADING_DAYS**0.5, 2) if spread > 0 else None,
        "max_drawdown_pct": round(100 * float((growth / peak - 1).min()), 2),
    }


def backtest(
    stock: pd.DataFrame,
    market: pd.DataFrame,
    *,
    use_forecast: bool = True,
    cost_bps: float = 5.0,
) -> dict[str, Any]:
    """Hold the stock after BUY, hold cash after SELL and keep the position on HOLD."""
    stock = stock.dropna(subset=["Close"])
    if len(stock) < MIN_HISTORY_ROWS + LOOK_AHEAD + 1:
        raise ValueError("Not enough history for a backtest")
    signals = daily_signals(stock, market, use_forecast=use_forecast)
    close = stock["Close"].astype(float)
    next_day = close.pct_change(fill_method=None).shift(-1).reindex(signals.index)
    later = (close.shift(-LOOK_AHEAD) / close - 1).reindex(signals.index)

    position = signals.map({"BUY": 1.0, "SELL": 0.0}).astype(float).ffill().fillna(0.0)
    trades = position.diff().abs().fillna(position)
    # The last close has no next day yet.
    strategy = (position * next_day - trades * cost_bps / 10_000)[:-1]
    hold = next_day[:-1].copy()
    hold.iloc[0] -= cost_bps / 10_000

    by_signal = {}
    for name in ("BUY", "HOLD", "SELL"):
        after = later[signals == name].dropna()
        by_signal[name] = {
            "days": int(len(after)),
            f"mean_return_next_{LOOK_AHEAD}_days_pct": round(100 * float(after.mean()), 2) if len(after) else None,
            "share_of_rises_pct": round(100 * float((after > 0).mean()), 1) if len(after) else None,
        }
    return {
        "from": str(signals.index[0].date()),
        "to": str(signals.index[-1].date()),
        "forecast_included": use_forecast,
        "cost_per_trade_bps": cost_bps,
        "trades": int((trades > 0).sum()),
        "share_of_days_invested_pct": round(100 * float(position[:-1].mean()), 1),
        "strategy": _summary(strategy),
        "buy_and_hold": _summary(hold),
        "beats_buy_and_hold": bool(np.prod(1 + strategy) > np.prod(1 + hold)),
        "all_days": {
            f"mean_return_next_{LOOK_AHEAD}_days_pct": round(100 * float(later.mean()), 2),
            "share_of_rises_pct": round(100 * float((later.dropna() > 0).mean()), 1),
        },
        "by_signal": by_signal,
        "note": "One stock and one period. A good result here is not evidence of future returns.",
    }


def main() -> None:
    from stocksensei.data.ingestion import fetch_equity, fetch_market_index

    parser = argparse.ArgumentParser(description="Compare the signal with buy-and-hold")
    parser.add_argument("--symbol", "-s", default="AAPL")
    parser.add_argument("--period", default="5y", choices=PERIODS)
    parser.add_argument("--cost-bps", type=float, default=5.0, help="Cost of one trade in basis points")
    parser.add_argument("--no-forecast", action="store_true", help="Skip the daily ARIMA fit, which is slow")
    args = parser.parse_args()
    result = backtest(
        fetch_equity(args.symbol, period=args.period),
        fetch_market_index(period=args.period),
        use_forecast=not args.no_forecast,
        cost_bps=args.cost_bps,
    )
    print(json.dumps({"symbol": args.symbol.upper(), **result}, indent=2))


if __name__ == "__main__":
    main()
