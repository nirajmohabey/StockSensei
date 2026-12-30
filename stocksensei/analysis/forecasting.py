"""Supporting forecast: single univariate ARIMA — next price and direction."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from stocksensei.config import FORECAST_STEPS_CSV

logger = logging.getLogger(__name__)

MIN_POINTS = 60
ARIMA_ORDER = (1, 1, 1)


def run_forecast(close: pd.Series) -> dict[str, Any]:
    """
    Fit ARIMA on levels; return next-step prediction, direction vs last close,
    and a short horizon for optional CSV export.
    """
    s = close.tail(512).dropna().astype(float)
    last = float(s.iloc[-1])

    out: dict[str, Any] = {
        "next_predicted_price": last,
        "forecast_direction": "flat",
        "forecast_dates": [],
        "forecast_values": [],
        "model": "ARIMA",
        "order": ARIMA_ORDER,
        "ok": False,
    }

    if len(s) < MIN_POINTS:
        logger.warning("Insufficient history for ARIMA (%s rows); using naive flat forecast", len(s))
        previous = float(s.iloc[-2]) if len(s) > 1 else last
        out["forecast_direction"] = "up" if last > previous else "down" if last < previous else "flat"
        return out

    try:
        model = ARIMA(s.values, order=ARIMA_ORDER)
        fitted = model.fit(method_kwargs={"maxiter": 50})
        fc = fitted.get_forecast(steps=FORECAST_STEPS_CSV)
        pred_mean = fc.predicted_mean
        n1 = float(pred_mean[0])
        out["next_predicted_price"] = n1
        out["forecast_direction"] = "up" if n1 > last else "down" if n1 < last else "flat"
        out["ok"] = True

        last_date = s.index[-1]
        if not isinstance(last_date, pd.Timestamp):
            last_date = pd.Timestamp(last_date)
        freq = pd.infer_freq(s.index) or "B"
        future_idx = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=FORECAST_STEPS_CSV, freq=freq)
        # Align length in case of mismatch
        vals = np.asarray(pred_mean[:FORECAST_STEPS_CSV], dtype=float)
        out["forecast_dates"] = [d.strftime("%Y-%m-%d") for d in future_idx[: len(vals)]]
        out["forecast_values"] = vals.tolist()
    except Exception:
        logger.warning("ARIMA unavailable")
        out["forecast_direction"] = "flat"

    return out
