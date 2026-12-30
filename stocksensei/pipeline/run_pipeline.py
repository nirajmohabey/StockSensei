"""Single entry: fetch → features → forecast → signal → artifacts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from stocksensei.analysis.features import compute_features
from stocksensei.artifacts import publish
from stocksensei.analysis.forecasting import run_forecast
from stocksensei.analysis.signals import build_signal, explanation_unavailable
from stocksensei.config import (
    FORECASTS_DIR,
    MA_LONG,
    MA_SHORT,
    MIN_HISTORY_ROWS,
    OUTPUTS_ROOT,
    PLOTS_DIR,
    SIGNALS_DIR,
    history_period,
    ticker,
)
from stocksensei.data.ingestion import fetch_equity, fetch_market_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _ensure_dirs() -> None:
    for d in (OUTPUTS_ROOT, FORECASTS_DIR, SIGNALS_DIR, PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _public_path(path: Path) -> str:
    """Name a file inside the outputs folder. The API must not show where the server keeps it."""
    return f"{path.parent.name}/{path.name}"


def _ensure_output_schema(result: dict[str, Any]) -> None:
    """Guarantee stable JSON shape: full explanation keys, list reasoning, forecast_used bool."""
    ex = result.get("explanation")
    if not isinstance(ex, dict):
        result["explanation"] = explanation_unavailable()
    else:
        for k, v in explanation_unavailable().items():
            ex.setdefault(k, v)
    if "reasoning" not in result or result["reasoning"] is None:
        result["reasoning"] = []
    result.setdefault("forecast_used", False)


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _save_simple_plot(symbol: str, features: pd.DataFrame) -> Path | None:
    fig = None
    try:
        tail = features.dropna(subset=[f"ma{MA_SHORT}", f"ma{MA_LONG}"]).tail(260)
        if tail.empty:
            return None
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(tail.index, tail["Close"], label="Close", color="black", linewidth=1)
        ax.plot(tail.index, tail[f"ma{MA_SHORT}"], label=f"MA{MA_SHORT}", alpha=0.8)
        ax.plot(tail.index, tail[f"ma{MA_LONG}"], label=f"MA{MA_LONG}", alpha=0.8)
        ax.set_title(f"{symbol} — price and moving averages")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        path = PLOTS_DIR / f"{symbol.upper()}.png"
        fig.tight_layout()
        with publish(path) as staged:
            fig.savefig(staged, dpi=120)
        return path
    except Exception:
        logger.warning("Plot unavailable")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def run_pipeline(
    symbol: str,
    *,
    period: str | None = None,
    use_cache: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """
    End-to-end run for one symbol. Returns API-ready dict (JSON-serializable after sanitize).
    """
    period = history_period(period)
    sym = ticker(symbol)
    _ensure_dirs()

    logger.info("Pipeline start symbol=%s period=%s", sym, period)

    stock = fetch_equity(sym, period=period, use_cache=use_cache)
    spx = fetch_market_index(period=period, use_cache=use_cache)

    if len(stock) < MIN_HISTORY_ROWS:
        logger.warning("Only %s rows for %s; minimum is %s", len(stock), sym, MIN_HISTORY_ROWS)
        # Insufficient-history short-circuit: reasoning cannot be built via
        # _reasoning_from_explanation because every factor in `explanation` is
        # intentionally "unavailable" — there is no factor-level narrative to mirror.
        # This is the ONLY pipeline path where reasoning is not derived from explanation.
        result: dict[str, Any] = {
            "symbol": sym,
            "signal": "HOLD",
            "score": 0,
            "confidence": "low",
            "explanation": explanation_unavailable(),
            "reasoning": ["Insufficient historical data"],
            "forecast_used": False,
            "forecast_ok": False,
            "forecast_model": None,
            "next_predicted_price": None,
            "forecast_direction": "flat",
            "period": period,
        }
        _ensure_output_schema(result)
        if save_artifacts:
            sig_path = SIGNALS_DIR / f"{sym}.json"
            with publish(sig_path) as staged:
                staged.write_text(json.dumps(_json_sanitize(result), indent=2), encoding="utf-8")
            logger.info("Insufficient history for %s", sym)
        return _json_sanitize(result)

    feats_s = compute_features(stock)
    feats_m = compute_features(spx)

    fc = run_forecast(feats_s["Close"])
    result = build_signal(sym, feats_s, feats_m, fc)

    result["period"] = period
    result["forecast_model"] = fc.get("model")
    result["forecast_ok"] = fc.get("ok", False)
    _ensure_output_schema(result)

    plot_path = None
    if save_artifacts:
        sig_path = SIGNALS_DIR / f"{sym}.json"
        dates = fc.get("forecast_dates") or []
        vals = fc.get("forecast_values") or []
        if dates and vals:
            fpath = FORECASTS_DIR / f"{sym}_forecast.csv"
            with publish(fpath) as staged:
                pd.DataFrame({"Date": dates, "predicted_close": vals}).to_csv(staged, index=False)
            logger.info("Wrote forecast for %s", sym)
            result["forecast_csv"] = _public_path(fpath)

        plot_path = _save_simple_plot(sym, feats_s)
        if plot_path:
            result["plot_path"] = _public_path(plot_path)
        with publish(sig_path) as staged:
            staged.write_text(json.dumps(_json_sanitize(result), indent=2), encoding="utf-8")

    out = _json_sanitize(result)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="StockSensei pipeline (one command)")
    parser.add_argument("--symbol", "-s", default="AAPL", help="Ticker symbol")
    parser.add_argument("--period", "-p", default=None, help="yfinance period (default from config)")
    parser.add_argument("--no-cache", action="store_true", help="Bypass CSV cache")
    parser.add_argument("--no-save", action="store_true", help="Do not write outputs to disk")
    args = parser.parse_args()

    res = run_pipeline(
        args.symbol,
        period=args.period,
        use_cache=not args.no_cache,
        save_artifacts=not args.no_save,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
