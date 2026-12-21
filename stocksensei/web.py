"""Bound analysis work across Flask workers sharing the same output directory."""

from contextlib import closing, contextmanager
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import time

from flask import abort, send_from_directory

from stocksensei import config
from stocksensei.artifacts import fresh, prune_all

logger = logging.getLogger(__name__)
DEADLINE = 45


class Busy(Exception):
    pass


@contextmanager
def _slot(client, symbol):
    # An analysis publishes a single set of files per ticker. Coalesce requests
    # across periods too, so two workers never publish the same ticker at once.
    config.OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)
    client_key = hashlib.sha256((client or "unknown").encode()).hexdigest()
    with closing(sqlite3.connect(config.OUTPUTS_ROOT / "admission.sqlite", timeout=1)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT, client TEXT, symbol TEXT, started REAL, active INTEGER
            )""")
            now = time.time()
            db.execute("DELETE FROM requests WHERE started <= ?", (now - 60,))
            total, personal, running, occupied = db.execute("""
                SELECT count(*), count(*) FILTER (WHERE client=?),
                    count(*) FILTER (WHERE active),
                    count(*) FILTER (WHERE active AND (client=? OR symbol=?))
                FROM requests""", (client_key, client_key, symbol)).fetchone()
            if total >= 12 or personal >= 4 or running >= 2 or occupied:
                logger.warning("Analysis busy requests=%d running=%d", total, running)
                raise Busy
            job = db.execute("INSERT INTO requests(client, symbol, started, active) VALUES(?,?,?,1)",
                             (client_key, symbol, now)).lastrowid
        try:
            yield
        finally:
            with db:
                db.execute("UPDATE requests SET active=0 WHERE id=?", (job,))


def analyze(symbol, period, client):
    symbol = config.ticker(symbol)
    period = config.history_period(period)
    try:
        with _slot(client, symbol):
            prune_all()
            path = config.SIGNALS_DIR / f"{symbol}.json"
            if fresh(path, ttl=300):
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached.get("symbol") == symbol and cached.get("period") == period:
                    return cached
            # The deadline includes data collection, fitting and rendering.
            # subprocess.run kills and reaps a stalled model before releasing the slot.
            started = time.monotonic()
            result = subprocess.run(
                [sys.executable, "run.py", "--symbol", symbol, "--period", period],
                cwd=config.PACKAGE_ROOT.parent, timeout=DEADLINE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, check=False,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"},
            )
            logger.info("Analysis symbol=%s status=%d elapsed=%.2f", symbol, result.returncode,
                        time.monotonic() - started)
            if result.returncode:
                raise RuntimeError("Analysis failed")
            return json.loads(result.stdout)
    except sqlite3.OperationalError as exc:
        raise Busy from exc
    except subprocess.TimeoutExpired as exc:
        logger.warning("Analysis deadline exceeded for %s", symbol)
        raise TimeoutError from exc


def send_plot(value):
    try:
        symbol = config.ticker(value)
    except ValueError:
        abort(404)
    directory = config.PLOTS_DIR.resolve()
    path = directory / f"{symbol}.png"
    if path.resolve().parent != directory or not fresh(path):
        abort(404)
    return send_from_directory(directory, path.name, mimetype="image/png")
