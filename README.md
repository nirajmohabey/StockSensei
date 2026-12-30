# StockSensei

StockSensei compares a ticker’s trend and volatility with the broader market. It returns a rule-based signal and shows which inputs contributed to it.

## 1. Problem

Retail and analyst workflows often jump from raw prices to a single forecast or chart, without a **transparent bridge** from data to **action**. That makes it hard to explain *why* a recommendation might be bullish or bearish, and it over-weights the forecast relative to trend, risk, and the broader market.

This project treats **forecasting as a supporting input** only. The core deliverable is a **rule-based, explainable signal** (BUY / SELL / HOLD) backed by features, market context (S&P 500 via `^GSPC`), and a short written rationale.

## 2. What the system does

- **Ingests** daily OHLCV for any liquid US ticker and for the S&P 500 index (`^GSPC`) using **yfinance**.
- **Engineers** a small, standard feature set: returns, 20/50-day moving averages, rolling volatility (of returns), MA trend, and short-horizon momentum.
- **Runs one lightweight time-series model** (univariate **ARIMA(1,1,1)**) to produce a **next-step price hint** and an **up / down / flat** direction vs the last close.
- **Scores** trend, volatility, momentum, forecast direction, **market regime**, and **relative strength vs the index** into a single integer score.
- **Maps** the score to **BUY / SELL / HOLD** and a **high / medium / low confidence** band.
- **Persists** a JSON decision file, an optional short forecast CSV, and a simple price + MA plot under `stocksensei/outputs/`.
- Exposes a **minimal Flask JSON API** and a **separate minimal browser UI** (HTML form) — both call the same pipeline live (no pre-generated decision files).

## 3. Architecture

```
app/                       # Browser UI (Flask)
├── app.py                 # GET /, POST /analyze, GET /chart/<symbol>
├── templates/             # index.html, result.html
└── static/style.css

stocksensei/
├── config.py              # Paths (package-relative), windows, constants
├── data/ingestion.py      # yfinance + optional CSV cache under outputs/cache
├── analysis/
│   ├── features.py        # Returns, MAs, vol, trend, momentum
│   ├── forecasting.py     # Single ARIMA — supporting signal only
│   ├── signals.py         # Scoring + decision + reasoning strings
│   └── backtest.py        # Walk-forward comparison with buy-and-hold
├── pipeline/run_pipeline.py   # One orchestrated flow + CLI
├── app/app.py             # Flask JSON API: /health, /analyze, /plot/<symbol>
└── outputs/               # forecasts/, signals/, plots/, cache/
```

**Single-command CLI** (from repo root):

```bash
python run.py --symbol AAPL
```

Equivalent:

```bash
python -m stocksensei.pipeline.run_pipeline --symbol AAPL
```

**Web UI** (form → live pipeline → signal, confidence, reasoning, optional chart):

```bash
flask --app app.app:create_app run
```

Then open http://127.0.0.1:5000/ , enter a symbol, submit.

**JSON API** (same `run_pipeline`, JSON responses):

```bash
flask --app stocksensei.app.app:create_app run
```

## 4. Decision logic (key)

Initialization: `score = 0`; each factor sets a slot in **`explanation`**, then **`reasoning`** is built only from those strings (one line per non-`unavailable` factor), so narrative and structure stay aligned.

| Signal | Rule | Score change |
|--------|------|----------------|
| **Trend** | MA20 > MA50 | +2 |
| | MA20 < MA50 | −2 |
| | Equal | 0 |
| **Volatility** | Current rolling vol ≤ historical median (same series) | +1 |
| | Current rolling vol > median | −1 |
| | Additionally: above 25% a year and above 2.5 times its own median | −1 |
| **Momentum** | Positive `MOMENTUM_DAYS` return | +1 |
| | Negative | −1 |
| **Forecast** | Model next step above last close (`forecast_ok`) | +1 |
| | Below (`forecast_ok`) | −1 |
| | Flat (`forecast_ok`) | 0 |
| | Failed fit or skipped | 0 (`forecast_used`: false) |
| **Market (^GSPC)** | Index MA20 > MA50 | +1 |
| | MA20 < MA50 | −1 |
| | Equal | 0 |
| **Relative strength** | Stock return vs index over `REL_STRENGTH_DAYS` trading days | +1 / −1 / 0 |

**Final label**

- `score ≥ 3` → **BUY**
- `score ≤ −3` → **SELL**
- Else → **HOLD**

**Confidence** (from `|score|` only. It is the size of the score, not a measured success rate)

- `≥ 4` → high  
- `≥ 2` → medium  
- Else → low  

Extreme volatility is handled with an **extra −1** on `score` (see table above), not by changing the confidence mapping.

The API and JSON artifact include **`explanation`** (per factor), **`reasoning`** (lines derived only from `explanation`), and **`forecast_used`** (true when the ARIMA path succeeded and the forecast block was applied).

## 5. Market context integration

- The pipeline always fetches **`^GSPC`** over the same **yfinance period** as the stock (default `2y` in `config.py`).
- **Regime**: same MA20/MA50 logic as the stock, applied to the index. Equal averages are neutral.
- **Relative strength**: return over **`REL_STRENGTH_DAYS`** (30) trading days, stock vs index. It needs 31 closes on dates both series have, and is unavailable with fewer. Dates missing from either series are skipped, so a gap makes the window cover more calendar time.

No additional APIs, sentiment models, or alternative indices are used.

## 6. Example output

After `python run.py --symbol MSFT`, `stocksensei/outputs/signals/MSFT.json` looks conceptually like:

```json
{
  "symbol": "MSFT",
  "signal": "HOLD",
  "confidence": "medium",
  "score": 2,
  "reasoning": [
    "Trend: upward (MA20 > MA50)",
    "Volatility: low",
    "Momentum: negative",
    "Forecast: expects higher next step",
    "Market: bearish",
    "Relative strength: outperforming S&P 500 (30 trading days)"
  ],
  "explanation": {
    "trend": "upward (MA20 > MA50)",
    "volatility": "low",
    "momentum": "negative",
    "forecast": "expects higher next step",
    "market": "bearish",
    "relative_strength": "outperforming S&P 500 (30 trading days)"
  },
  "forecast_used": true,
  "last_close": 415.32,
  "next_predicted_price": 416.1,
  "forecast_direction": "up",
  "period": "2y",
  "forecast_model": "ARIMA",
  "forecast_ok": true,
  "forecast_csv": "forecasts/MSFT_forecast.csv",
  "plot_path": "plots/MSFT.png"
}
```

(Exact numbers depend on the run. File names are relative to `stocksensei/outputs/`.)

## 7. Check the signal before you trust it

The points in the score were set by hand. Compare them with buy-and-hold on the stock you care about:

```bash
python -m stocksensei.analysis.backtest --symbol AAPL --period 5y
```

Each day's decision uses only the prices known at that close and earns the next day's return, minus a cost for each trade. The report gives total return, Sharpe ratio and largest loss for both, and what happened in the 5 days after each BUY, HOLD and SELL. Add `--no-forecast` for a quick run without the daily ARIMA fit.

## 8. Signal interpretation

- End-to-end **data pipeline** on **live** (as provided by yfinance) daily OHLCV and a benchmark index.
- **Feature engineering** for time-series context: returns, moving averages, rolling volatility, momentum.
- **Multi-factor decision modeling**: explicit score aggregation with thresholds, not a black box.
- **Market context**: regime and relative strength vs the S&P 500 over the same calendar.
- **Explainable outputs**: structured `explanation` per factor, with `reasoning` lines generated only from those values (plus `forecast_used` for audit).
- **Guardrails**: minimum history check, safe handling of missing vol / failed forecast fit, and an explicit **score** penalty when rolling volatility is extremely elevated vs its own history.

## 9. Failure cases

- **Sideways or choppy markets**: MA crossovers and median-volatility rules flip frequently; labels can oscillate.
- **Shocks and gaps**: sudden moves are not modeled separately; ARIMA and rolling stats react only through observed prices.
- **Forecast**: single-ticker ARIMA(1,1,1) is a **weak, supporting** signal; it is not tuned for accuracy and is omitted from scoring when the fit does not succeed.
- **No fundamentals or news**: earnings, filings, and macro events are out of scope.
- **Data vendor risk**: delayed, corrected, or missing bars from yfinance can distort features and the decision for that run.

## 10. How to run

**Install** (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

**Pipeline** (writes under `stocksensei/outputs/`):

```bash
python run.py --symbol AAPL
python run.py -s JPM --no-cache
```

**Flask**

- **Browser UI:** `flask --app app.app:create_app run` → http://127.0.0.1:5000/
- **JSON API:** `flask --app stocksensei.app.app:create_app run`

**HTTP examples (JSON app)**:

```http
GET /analyze?symbol=AAPL
POST /analyze
Content-Type: application/json

{"symbol": "AAPL", "period": "1y"}
```

**Optional plot URL** (after an analyze run):

```http
GET /plot/AAPL
```

### Request and storage limits

Both Flask entry points require a writable `stocksensei/outputs/` directory shared by workers on one host. SQLite coordinates up to 12 admitted requests per minute overall and four per client IP, with two active workers total and one per client or ticker. A duplicate or excess request receives HTTP 429 and a retry interval. Multiple hosts need equivalent shared limits at the gateway. Configure trusted client address handling at the deployment boundary if using a proxy.

Supported periods are `3mo`, `6mo`, `1y`, `2y` and `5y`. The pipeline keeps up to 1,280 daily rows and fits ARIMA on the latest 512. HTTP requests reuse results for five minutes. Only the command line supports `--no-cache`. Market history requests use an eight-second timeout. The web worker has 45 seconds for the entire analysis, including modeling and rendering.

Generated files are replaced atomically and expire after 24 hours. Each generated directory retains up to 128 files or 16 MiB, with a 1 MiB per-file ceiling. Keep unrelated files outside these directories. Monitor the application logs for busy responses, analysis timeouts, completion times and eviction counts.

Run the offline tests with `python -m pytest -q` after installing pytest and the project requirements.

## 11. Limitations

- **Not investment advice.** The rules are deterministic and simplified for transparency, not optimized for trading P&amp;L.
- **yfinance** is unofficial; data can be delayed, revised, or temporarily unavailable.
- **ARIMA(1,1,1)** is a weak baseline; it is intentionally **not** tuned or validated for accuracy — it only nudges the score.
- **No transaction costs, slippage, liquidity, or portfolio constraints** are modeled.
- **Single-name only** in one run; no correlation or sector structure beyond the index comparison.
- **Regime and vol rules** use simple heuristics (MA cross, median vol); markets can violate these for long stretches.

---

*Built as a small, readable **data → analytics → decision** system suitable for interviews and production-minded experimentation.*
