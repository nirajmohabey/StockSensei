"""Offline request, artifact and model checks."""
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import pytest

from app.app import create_app as ui
from stocksensei import artifacts, config, web
from stocksensei.app.app import create_app as api
from stocksensei.data import ingestion

pipeline = import_module("stocksensei.pipeline.run_pipeline")


@pytest.fixture(autouse=True)
def storage(tmp_path, monkeypatch):
    for name in ("OUTPUTS_ROOT", "PLOTS_DIR", "CACHE_DIR", "FORECASTS_DIR", "SIGNALS_DIR"):
        path = tmp_path / name
        path.mkdir()
        for module in (config, ingestion, pipeline):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, path)


def test_validated_requests_and_same_plot_on_both_apps(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assert kwargs["timeout"] == web.DEADLINE
        return subprocess.CompletedProcess(args, 0, b'{"symbol":"AAPL"}')

    monkeypatch.setattr(web.subprocess, "run", run)
    browser, client = ui().test_client(), api().test_client()
    assert browser.get("/").status_code == 200
    assert client.post("/analyze", json={"period": ["1y"]}).status_code == 400
    assert client.get("/analyze?period=10y").status_code == 400
    assert browser.post("/analyze", data={"symbol": "bad name"}).status_code == 400
    assert not calls
    assert client.post("/analyze?no_cache=1", json={"symbol": "aapl", "use_cache": False}).status_code == 200
    assert calls[0][-4:] == ["--symbol", "AAPL", "--period", "2y"]
    path = config.PLOTS_DIR / "AAPL.png"
    path.write_bytes(b"fixture")
    for app, prefix in [(client, "plot"), (browser, "chart")]:
        with app.get(f"/{prefix}/aapl") as response:
            assert response.data == b"fixture"
        assert app.get(f"/{prefix}/invalid%20name").status_code == 404


def test_limits_shared_across_clients_and_duplicates():
    with web._slot("a", "AAPL"):
        for client, symbol in [("a", "IBM"), ("b", "AAPL")]:
            with pytest.raises(web.Busy), web._slot(client, symbol):
                pytest.fail("duplicate symbol or client admitted")
        with web._slot("b", "IBM"), pytest.raises(web.Busy), web._slot("c", "JPM"):
            pytest.fail("too many simultaneous analyses")
    for _ in range(3):
        with web._slot("a", "AAPL"):
            pass
    with pytest.raises(web.Busy), web._slot("a", "IBM"):
        pytest.fail("per-client quota exceeded")
    for i in range(7):
        with web._slot(str(i), "AAPL"):
            pass
    with pytest.raises(web.Busy), web._slot("next", "IBM"):
        pytest.fail("total budget exceeded")


def test_timeout_releases_capacity(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("fixture", 45)
    monkeypatch.setattr(web.subprocess, "run", timeout)
    assert api().test_client().get("/analyze").status_code == 504
    with web._slot("127.0.0.1", "AAPL"):
        pass


def test_atomic_publication_and_expiry(monkeypatch):
    directory = config.CACHE_DIR
    path = directory / "AAPL.csv"
    path.write_bytes(b"prior")
    with pytest.raises(ValueError), artifacts.publish(path) as temp:
        temp.write_bytes(b"partial")
        raise ValueError("interrupted")
    assert list(directory.iterdir()) == [path] and path.read_bytes() == b"prior"
    stale = time.time() - artifacts.TTL - 2
    os.utime(path, (stale, stale))
    assert not artifacts.fresh(path)
    monkeypatch.setattr(artifacts, "MAX_FILES", 1)
    for name in ("IBM", "JPM"):
        with artifacts.publish(directory / f"{name}.csv") as temp:
            temp.write_bytes(b"new")
    assert not path.exists() and len(list(directory.iterdir())) == 1


def test_bounded_real_model_with_fixture_prices_and_signal_reuse(monkeypatch):
    days = pd.bdate_range("2020-01-01", periods=1500)
    close = np.random.default_rng(123).uniform(80, 100, len(days))
    prices = pd.DataFrame({"Close": close, "Open": close, "High": close+2, "Low": close-2,
                           "Volume": 1000}, index=days)

    class Source:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            assert kwargs["timeout"] == 8
            return prices

    monkeypatch.setattr(ingestion.yf, "Ticker", Source)
    assert len(ingestion.fetch_equity("aapl", "1y")) == config.HISTORY_ROWS
    with pytest.raises(ValueError):
        pipeline.run_pipeline("AAPL", period="1y\n")
    result = pipeline.run_pipeline("AAPL", period="1y")
    assert result["symbol"] == "AAPL" and (config.PLOTS_DIR / "AAPL.png").is_file()
    assert result["plot_path"].endswith("/AAPL.png") and str(config.PLOTS_DIR.parent) not in json.dumps(result)
    assert json.loads((config.SIGNALS_DIR / "AAPL.json").read_text())["period"] == "1y"

    def unavailable(*args, **kwargs):
        pytest.fail("fresh result must not restart a worker")

    monkeypatch.setattr(web.subprocess, "run", unavailable)
    assert web.analyze("aapl", "1y", "a")["symbol"] == "AAPL"
    page = ui().test_client().post("/analyze", data={"symbol": "AAPL", "period": "1y"})
    assert page.status_code == 200 and b"/chart/AAPL" in page.data
