"""Browser routes for bounded on-demand analysis."""

import logging
from pathlib import Path

from flask import Flask, render_template, request, url_for

from stocksensei import config
from stocksensei.web import Busy, analyze, send_plot

logger = logging.getLogger(__name__)
_APP_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_APP_DIR / "templates"),
        static_folder=str(_APP_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 4096

    @app.get("/")
    def index():
        return render_template("index.html")

    def error_page(message, status):
        return render_template("result.html", error=message, result=None, chart_url=None), status

    @app.post("/analyze", endpoint="analyze")
    def analysis():
        try:
            result = analyze(request.form.get("symbol"), request.form.get("period"), request.remote_addr)
        except ValueError:
            return error_page("Enter a valid stock symbol and supported period.", 400)
        except Busy:
            page, status = error_page("Analysis busy. Retry shortly.", 429)
            return page, status, {"Retry-After": "60"}
        except TimeoutError:
            return error_page("Analysis timed out. Please retry.", 504)
        except Exception:
            logger.error("Analysis unavailable")
            return error_page("No usable data. Check the symbol and retry.", 503)

        chart_url = None
        if result.get("plot_path") and (config.PLOTS_DIR / Path(result["plot_path"]).name).is_file():
            chart_url = url_for("chart", value=result["symbol"])
        return render_template("result.html", error=None, result=result, chart_url=chart_url)

    app.add_url_rule("/chart/<value>", "chart", send_plot)
    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
