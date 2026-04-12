"""Minimal Flask API: run pipeline on demand; JSON only."""

from __future__ import annotations

import logging

from flask import Flask, jsonify, request

from stocksensei.pipeline.run_pipeline import run_pipeline

logger = logging.getLogger(__name__)


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/analyze", methods=["GET", "POST"])
    def analyze():
        symbol = None
        period = None
        use_cache = True
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            symbol = body.get("symbol") or body.get("ticker")
            period = body.get("period")
            use_cache = bool(body.get("use_cache", True))
        symbol = symbol or request.args.get("symbol") or request.args.get("ticker") or "AAPL"
        period = period or request.args.get("period")
        if request.args.get("no_cache", "").lower() in ("1", "true", "yes"):
            use_cache = False

        try:
            result = run_pipeline(
                symbol,
                period=period,
                use_cache=use_cache,
                save_artifacts=True,
            )
            return jsonify(result)
        except Exception as e:
            logger.exception("Analyze failed")
            return jsonify({"error": str(e), "symbol": symbol.upper()}), 500

    @app.get("/plot/<symbol>")
    def plot_file(symbol: str):
        """Serve last generated plot if present."""
        from stocksensei.config import PLOTS_DIR

        path = PLOTS_DIR / f"{symbol.strip().upper()}.png"
        if not path.exists():
            return jsonify({"error": "Plot not found; run /analyze first"}), 404
        from flask import send_file

        return send_file(path, mimetype="image/png")

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(debug=True, host="127.0.0.1", port=5000)
