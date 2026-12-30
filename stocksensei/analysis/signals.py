"""Rule-based decision engine with explicit scoring and reasoning."""

from __future__ import annotations

from math import isclose, sqrt
from typing import Any

import pandas as pd

from stocksensei.config import (
    EXTREME_VOL_ANNUAL,
    EXTREME_VOL_MULTIPLE,
    MA_LONG,
    MA_SHORT,
    MOMENTUM_COL,
    REL_STRENGTH_DAYS,
    TRADING_DAYS,
    VOL_WINDOW,
)

_REASON_ORDER: tuple[tuple[str, str], ...] = (
    ("Trend", "trend"),
    ("Volatility", "volatility"),
    ("Momentum", "momentum"),
    ("Forecast", "forecast"),
    ("Market", "market"),
    ("Relative strength", "relative_strength"),
)


def _confidence(score: int) -> str:
    a = abs(score)
    if a >= 4:
        return "high"
    if a >= 2:
        return "medium"
    return "low"


def _compare(a: float, b: float) -> int:
    """1, -1 or 0. Rolling means and ratios of equal prices can differ in the last few digits."""
    if isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
        return 0
    return 1 if a > b else -1


def _market_trend(spx: pd.DataFrame) -> int | None:
    """1 when the index MA20 is above MA50, -1 when below, 0 when equal."""
    if spx.empty or "Close" not in spx.columns:
        return None
    c = spx["Close"].astype(float)
    ma_s = c.rolling(MA_SHORT).mean()
    ma_l = c.rolling(MA_LONG).mean()
    row = pd.DataFrame({"ma_s": ma_s, "ma_l": ma_l}).dropna()
    if row.empty:
        return None
    return _compare(row.iloc[-1]["ma_s"], row.iloc[-1]["ma_l"])


def explanation_unavailable() -> dict[str, str]:
    """Structured labels when a factor cannot be assessed."""
    return {
        "trend": "unavailable",
        "volatility": "unavailable",
        "momentum": "unavailable",
        "forecast": "unavailable",
        "market": "unavailable",
        "relative_strength": "unavailable",
    }


def _reasoning_from_explanation(explanation: dict[str, str]) -> list[str]:
    """Single source of truth: narrative lines mirror explanation (non-unavailable only)."""
    out: list[str] = []
    for label, key in _REASON_ORDER:
        val = explanation.get(key, "unavailable")
        if val != "unavailable":
            out.append(f"{label}: {val}")
    return out


def build_signal(
    symbol: str,
    features_stock: pd.DataFrame,
    features_spx: pd.DataFrame,
    forecast: dict[str, Any],
) -> dict[str, Any]:
    """
    Scoring:
      1) Trend: MA20>MA50 -> +2, MA20<MA50 -> -2
      2) Vol: low vs median -> +1 / high -> -1; extreme vol -> additional -1 (penalty in score)
      3) Momentum: positive 5d return -> +1, negative -> -1
      4) Forecast: up/down/0 only if forecast ok
      5) Market ^GSPC MA20 vs MA50: +1 / -1, equal -> 0
      6) Relative strength: return over REL_STRENGTH_DAYS trading days (one more close than days)
    """
    score = 0
    explanation = explanation_unavailable()
    forecast_used = False
    vol_extreme_penalty_applied = False

    sym = symbol.strip().upper()
    vol_col = f"vol{VOL_WINDOW}"

    req = [f"ma{MA_SHORT}", f"ma{MA_LONG}", vol_col, MOMENTUM_COL]
    if not all(c in features_stock.columns for c in req):
        # Same exception as pipeline short-circuit: no factor labels to mirror; fixed line only.
        return {
            "symbol": sym,
            "signal": "HOLD",
            "confidence": "low",
            "score": 0,
            "reasoning": ["Insufficient data to compute features."],
            "explanation": explanation_unavailable(),
            "forecast_used": False,
        }

    fs = features_stock.dropna(subset=req).copy()

    if fs.empty:
        # Same exception: explanation is all-unavailable; fixed line only (see pipeline comment).
        return {
            "symbol": sym,
            "signal": "HOLD",
            "confidence": "low",
            "score": 0,
            "reasoning": ["Insufficient data to compute features."],
            "explanation": explanation_unavailable(),
            "forecast_used": False,
        }

    last = fs.iloc[-1]
    ma_s = last[f"ma{MA_SHORT}"]
    ma_l = last[f"ma{MA_LONG}"]

    trend = _compare(ma_s, ma_l)
    if trend > 0:
        score += 2
        explanation["trend"] = "upward (MA20 > MA50)"
    elif trend < 0:
        score -= 2
        explanation["trend"] = "downward (MA20 < MA50)"
    else:
        explanation["trend"] = "neutral (MA20 = MA50)"

    vol_series = fs[vol_col].dropna()
    vol_now = last[vol_col]
    med = float(vol_series.median()) if vol_series.size > 5 else float("nan")

    if vol_series.size > 5 and pd.notna(vol_now):
        if vol_now <= med:
            score += 1
            explanation["volatility"] = "low"
        else:
            score -= 1
            explanation["volatility"] = "high"
        annual_vol = vol_now * sqrt(TRADING_DAYS)  # vol_now is the spread of daily returns
        if med > 0 and annual_vol > EXTREME_VOL_ANNUAL and vol_now > EXTREME_VOL_MULTIPLE * med:
            score -= 1
            vol_extreme_penalty_applied = True
            explanation["volatility"] = "elevated (uncertain)"
    else:
        explanation["volatility"] = "unavailable"

    mom = last[MOMENTUM_COL]
    if pd.notna(mom):
        if mom > 0:
            score += 1
            explanation["momentum"] = "positive"
        elif mom < 0:
            score -= 1
            explanation["momentum"] = "negative"
        else:
            explanation["momentum"] = "flat"
    else:
        explanation["momentum"] = "unavailable"

    forecast_ok = bool(forecast.get("ok"))
    direction = forecast.get("forecast_direction", "flat")
    if forecast_ok:
        forecast_used = True
        if direction == "up":
            score += 1
            explanation["forecast"] = "expects higher next step"
        elif direction == "down":
            score -= 1
            explanation["forecast"] = "expects lower next step"
        else:
            explanation["forecast"] = "neutral"
    else:
        explanation["forecast"] = "unavailable"

    market = _market_trend(features_spx)
    if market is not None:
        score += market
        explanation["market"] = {1: "bullish", 0: "neutral (MA20 = MA50)", -1: "bearish"}[market]
    else:
        explanation["market"] = "unavailable"

    try:
        sc = features_stock["Close"].astype(float)
        mc = features_spx["Close"].astype(float)
        aligned = pd.concat([sc, mc], axis=1, keys=["stock", "mkt"], join="inner").dropna()
        # A return over N trading days needs N + 1 closes on dates both series have.
        if len(aligned) > REL_STRENGTH_DAYS:
            start = -REL_STRENGTH_DAYS - 1
            r_stock = aligned["stock"].iloc[-1] / aligned["stock"].iloc[start] - 1.0
            r_mkt = aligned["mkt"].iloc[-1] / aligned["mkt"].iloc[start] - 1.0
            strength = _compare(r_stock, r_mkt)
            if strength > 0:
                score += 1
                explanation["relative_strength"] = (
                    f"outperforming S&P 500 ({REL_STRENGTH_DAYS} trading days)"
                )
            elif strength < 0:
                score -= 1
                explanation["relative_strength"] = (
                    f"underperforming S&P 500 ({REL_STRENGTH_DAYS} trading days)"
                )
            else:
                explanation["relative_strength"] = (
                    f"inline with S&P 500 ({REL_STRENGTH_DAYS} trading days)"
                )
        else:
            explanation["relative_strength"] = "unavailable"
    except Exception:
        explanation["relative_strength"] = "unavailable"

    if score >= 3:
        sig = "BUY"
    elif score <= -3:
        sig = "SELL"
    else:
        sig = "HOLD"

    conf = _confidence(score)
    reasoning = _reasoning_from_explanation(explanation)
    if vol_extreme_penalty_applied:
        # Supplemental line: documents the extra −1 score step (distinct from the factor label line).
        reasoning.append("Volatility penalty applied (uncertain conditions)")

    close_series = features_stock["Close"].dropna()
    last_close = float(close_series.iloc[-1]) if not close_series.empty else None

    return {
        "symbol": sym,
        "signal": sig,
        "confidence": conf,
        "score": score,
        "reasoning": reasoning,
        "explanation": explanation,
        "forecast_used": forecast_used,
        "last_close": last_close,
        "next_predicted_price": forecast.get("next_predicted_price"),
        "forecast_direction": forecast.get("forecast_direction"),
    }
