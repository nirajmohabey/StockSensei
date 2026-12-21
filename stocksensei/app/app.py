"""JSON routes for bounded on-demand analysis."""

import logging

from flask import Flask, jsonify, request

from stocksensei.web import Busy, analyze, send_plot

logger = logging.getLogger(__name__)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 4096

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/analyze", methods=["GET", "POST"], endpoint="analyze")
    def analysis():
        body = request.get_json(silent=True) if request.method == "POST" and request.is_json else {}
        if not isinstance(body, dict):
            return jsonify(error="Expected a JSON object"), 400
        symbol = body.get("symbol", body.get("ticker", request.args.get("symbol", request.args.get("ticker", "AAPL"))))
        period = body.get("period", request.args.get("period"))
        if "period" in body and not isinstance(period, str):
            return jsonify(error="Invalid period"), 400
        try:
            return jsonify(analyze(symbol, period, request.remote_addr))
        except ValueError:
            return jsonify(error="Unsupported symbol or history period"), 400
        except Busy:
            return jsonify(error="Analysis busy. Retry shortly."), 429, {"Retry-After": "60"}
        except TimeoutError:
            return jsonify(error="Analysis timed out"), 504
        except Exception:
            logger.error("Analysis unavailable")
            return jsonify(error="Analysis unavailable"), 503

    app.add_url_rule("/plot/<value>", "plot_file", send_plot)
    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
