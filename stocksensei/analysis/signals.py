"""Rule-based decision engine with explicit scoring and reasoning."""

from __future__ import annotations

from typing import Any

import pandas as pd

from stocksensei.config import (
    MA_LONG,
    MA_SHORT,
    MOMENTUM_COL,
    REL_STRENGTH_DAYS,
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


def _market_bullish(spx: pd.DataFrame) -> bool | None:
    if spx.empty or "Close" not in spx.columns:
        return None
    c = spx["Close"].astype(float)
    ma_s = c.rolling(MA_SHORT).mean()
    ma_l = c.rolling(MA_LONG).mean()
    row = pd.DataFrame({"ma_s": ma_s, "ma_l": ma_l}).dropna()
    if row.empty:
        return None
    return bool(row.iloc[-1]["ma_s"] > row.iloc[-1]["ma_l"])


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
      5) Market ^GSPC MA20 vs MA50: +1 / -1
      6) Relative strength: REL_STRENGTH_DAYS cumulative return stock vs market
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

    if ma_s > ma_l:
        score += 2
        explanation["trend"] = "upward (MA20 > MA50)"
    elif ma_s < ma_l:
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
        if med > 0 and vol_now > max(0.25, 5.0 * med):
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

    mb = _market_bullish(features_spx)
    if mb is True:
        score += 1
        explanation["market"] = "bullish"
    elif mb is False:
        score -= 1
        explanation["market"] = "bearish"
    else:
        explanation["market"] = "unavailable"

    try:
        sc = features_stock["Close"].astype(float)
        mc = features_spx["Close"].astype(float)
        aligned = pd.concat([sc, mc], axis=1, keys=["stock", "mkt"], join="inner").dropna()
        if len(aligned) >= REL_STRENGTH_DAYS:
            r_stock = aligned["stock"].iloc[-1] / aligned["stock"].iloc[-REL_STRENGTH_DAYS] - 1.0
            r_mkt = aligned["mkt"].iloc[-1] / aligned["mkt"].iloc[-REL_STRENGTH_DAYS] - 1.0
            if r_stock > r_mkt:
                score += 1
                explanation["relative_strength"] = (
                    f"outperforming S&P 500 ({REL_STRENGTH_DAYS} trading days)"
                )
            elif r_stock < r_mkt:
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
