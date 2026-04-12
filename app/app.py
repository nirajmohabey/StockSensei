"""Minimal web UI: form → pipeline → result page (real-time, no static pre-generated decisions)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, send_file, url_for

from stocksensei.config import PLOTS_DIR
from stocksensei.pipeline.run_pipeline import run_pipeline

logger = logging.getLogger(__name__)

_APP_DIR = Path(__file__).resolve().parent
_SYMBOL_RE = re.compile(r"^[A-Z0-9^.\-]{1,20}$")


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_APP_DIR / "templates"),
        static_folder=str(_APP_DIR / "static"),
    )
    app.config.setdefault("SECRET_KEY", "dev-stock-sensei-change-in-production")

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/analyze")
    def analyze():
        raw = (request.form.get("symbol") or "").strip()
        if not raw:
            return (
                render_template(
                    "result.html",
                    error="Please enter a stock symbol.",
                    result=None,
                    chart_url=None,
                ),
                400,
            )

        symbol = raw.upper()
        if not _SYMBOL_RE.match(symbol):
            return (
                render_template(
                    "result.html",
                    error="Invalid symbol format. Use letters (e.g. AAPL, MSFT). Index tickers may use ^ (e.g. ^GSPC).",
                    result=None,
                    chart_url=None,
                ),
                400,
            )

        try:
            result = run_pipeline(symbol, use_cache=True, save_artifacts=True)
        except ValueError as e:
            logger.info("Validation / data error for %s: %s", symbol, e)
            return (
                render_template(
                    "result.html",
                    error=f"No usable data for “{symbol}”. Check the symbol and try again. ({e})",
                    result=None,
                    chart_url=None,
                ),
                404,
            )
        except Exception as e:
            logger.exception("Pipeline failed for %s", symbol)
            return (
                render_template(
                    "result.html",
                    error=f"Something went wrong while analyzing {symbol}. Please try again. ({e})",
                    result=None,
                    chart_url=None,
                ),
                500,
            )

        sym = result.get("symbol", symbol)
        chart_url = None
        plot_path = result.get("plot_path")
        if plot_path and Path(plot_path).is_file():
            chart_url = url_for("chart", symbol=sym)

        return render_template(
            "result.html",
            error=None,
            result=result,
            chart_url=chart_url,
        )

    @app.get("/chart/<symbol>")
    def chart(symbol: str):
        """Serve PNG produced by the last pipeline run for this symbol."""
        sym = symbol.strip().upper()
        if not _SYMBOL_RE.match(sym):
            abort(404)
        path = PLOTS_DIR / f"{sym}.png"
        if not path.is_file():
            abort(404)
        return send_file(path, mimetype="image/png")

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(debug=True, host="127.0.0.1", port=5000)
