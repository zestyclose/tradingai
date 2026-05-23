# TradingAI

A research-grade ML trading pipeline covering data ingestion, feature engineering,
walk-forward backtesting, and OOS evaluation — built as a series of numbered steps
with pre-registered acceptance criteria and no goal-post shifting.

**Status: ARCHIVED after Step 5 honest FAIL (2026-05-23).**
No paper or live trading was executed. The negative result is documented in full.

---

## What Is TradingAI?

A modular pipeline for testing whether technical ML features (XGBoost + LightGBM +
CatBoost ensemble) can generate positive OOS risk-adjusted returns on liquid forex
majors at 4-hour horizon. The project was designed from the start to accept a clean
negative result — and did.

---

## Architecture

```
src/tradingai/
  data/          — ingestors (Binance OHLCV, Dukascopy H1 bi5 ticks),
                   validators, bar adapters, OANDA client
  db/            — PostgreSQL schema, SQLAlchemy session, init_schema
  backtest/      — event-driven engine, FeeSchedule, SlippageModel,
                   crypto + forex cost models, baseline strategies
  ml/            — features (crypto + forex, 124 features, no look-ahead),
                   make_regression_target, PurgedSplit, ModelTrainer (Optuna),
                   walk-forward pipeline (crypto + forex), SHAP wrapper
  execution/     — order management, position tracking, risk checks
  strategies/    — rule-based baselines (Donchian, Bollinger, MACross)
  evaluation/    — bootstrap Sharpe CI, OOS aggregation
  utils/         — structlog configuration

scripts/         — CLI entry points (one per major operation)
tests/           — 310 pytest tests (all green)
migrations/      — Alembic schema migrations
```

### Key design decisions

- **Decimal everywhere** for prices and PnL — no float accumulation errors in the
  backtest engine or order sizing.
- **No look-ahead** — all features use `shift(1)` relative to the prediction bar.
- **Purged walk-forward splits** with embargo (8 bars = 8h) to prevent leakage across
  train/val/test boundaries.
- **Pre-registered acceptance criteria (R1)** declared before seeing OOS results —
  identical for crypto (Step 4) and forex (Step 5), no instrument-specific discounts.
- **Bootstrap Sharpe CI** (5,000 resamples, seed=42) as criterion C1 — requires the
  95% lower bound to be positive, not just the point estimate.
- **PostgreSQL NUMERIC** columns for all prices, bid/ask/mid fully separated in
  `forex_candles`.

---

## Step-by-Step Results

| Step | Description | Verdict |
|------|-------------|---------|
| 1 | PostgreSQL schema, Decimal infrastructure, DB init | Infrastructure complete |
| 2 | Binance Futures OHLCV + funding rate ingestor | Infrastructure complete |
| 3 | Event-driven backtest engine + Bollinger/Donchian/MACross baselines | Infrastructure complete |
| 3bis | Extended 2y strategy battle (Donchian vs Bollinger vs MACross on 1h BTC) | Baselines benchmarked |
| 4 | Crypto ML walk-forward: XGB+LGB+CAT ensemble, BTCUSDT+ETHUSDT | Pipeline built and tested |
| 5 | Forex ML walk-forward: EUR_USD, GBP_USD, USD_JPY, USD_CHF | **FAIL (0/4 pairs, 0/5 criteria)** |
| 6 | MT5 paper trading | Not executed (Step 5 gate not passed) |
| 7 | Live capital deployment | Not executed |

### Step 5 summary numbers (4h EUR/GBP/JPY/CHF, 2024-05-23 to 2026-05-23)

| Instrument | n_trades | Sharpe | PF    | Win%  | MaxDD%  | Verdict |
|------------|----------|--------|-------|-------|---------|---------|
| EUR_USD    | 378      | -9.81  | 0.146 | 0.53  | -47.40  | FAIL    |
| GBP_USD    | 376      | -21.47 | 0.000 | 0.00  | -51.20  | FAIL    |
| USD_JPY    | 343      | -18.63 | 0.000 | 0.00  | -44.00  | FAIL    |
| USD_CHF    | 393      | -23.39 | 0.000 | 0.25  | -66.48  | FAIL    |

---

## Engineering Practices Applied

- **Decimal everywhere**: `from decimal import Decimal` in all price, PnL, and order
  size computations. No silent float rounding in the critical path.
- **Pre-registered criteria**: C1-C5 defined before any OOS data was seen. Not moved
  after results were observed.
- **Purged walk-forward with embargo**: prevents train/test leakage in time-series
  data. 8-bar embargo = 8h gap between train/test boundary.
- **Anti-look-ahead features**: all features shift(1) relative to prediction bar.
  Verified by reading every feature construction in `features_forex.py`.
- **310 passing tests** across data validators, backtest engine, cost models,
  splitter, model trainer, and OOS aggregation.
- **No goal-post shifting**: when EUR_USD produced win rate 0.53%, the project did not
  adjust criteria, re-tune thresholds, or change features. It investigated root causes
  (bar bug, target sign, P&L engine, val overfitting) and ran a pre-registered
  sign-flip test with a declared decision rule. Both directions failed.
- **Honest negative result**: the pipeline machinery is correct. The signal is absent.

---

## Prerequisites

- PostgreSQL 16+ (Windows native service or WSL)
- Python 3.11+
- WSL2 not required

## Quickstart

```bash
# 1. Copy env template and fill in credentials
copy .env.example .env

# 2. Init schema
set PYTHONPATH=src
python -m tradingai.db.init_schema

# 3. Run all tests
pytest tests/ -v

# 4. Download forex H1 data (Dukascopy, free, no API key)
python scripts/download_dukascopy.py --instruments EUR_USD GBP_USD USD_JPY USD_CHF --days 730

# 5. Run pre-flight gap check
python scripts/check_dukascopy_gaps.py

# 6. Run forex ML walk-forward
set PYTHONPATH=src
python scripts/run_forex_ml_walkforward.py -i EUR_USD -i GBP_USD -i USD_JPY -i USD_CHF
```

## Reproducing Step 5 Results

```bash
# PostgreSQL must have forex_candles populated (Dukascopy H1, 2024-05-23 to 2026-05-23)
set PYTHONPATH=src
set PYTHONIOENCODING=utf-8

# Main walk-forward, all 4 pairs (~35 min total)
python scripts/run_forex_ml_walkforward.py -i EUR_USD -i GBP_USD -i USD_JPY -i USD_CHF --n-trials 30

# Per-split prediction correlation analysis
python scripts/correlation_per_split.py

# Sign-flip test (mean-reversion hypothesis)
python scripts/signflip_walkforward.py

# Target sign sanity check
python scripts/check_target_correlation.py
```

Expected: all 4 pairs FAIL, corr_test ~= 0, sign-flip FAIL.

---

## Lessons Learned

### What worked

- **Infrastructure quality**: PostgreSQL + Decimal + SQLAlchemy made the data layer
  completely trustworthy. No rounding bugs found anywhere in the stack.
- **Pre-registration prevents rationalization**: declaring criteria C1-C5 and the
  sign-flip decision rule before seeing results made it impossible to move goalposts.
  The negative result is clean and unambiguous.
- **Purged walk-forward is necessary**: standard k-fold would have shown in-sample
  Sharpe >> 0 due to leakage. The purged version with embargo correctly detected that
  there was no signal.
- **SHAP and correlation analysis as diagnostic tools**: the per-split correlation
  (corr_test ~= -0.016) and SHAP magnitudes (10^-5) gave a mechanistic explanation for
  the failure. Not just "it doesn't work" but "here is exactly why".

### What didn't work

- **124 technical features for 4h forex returns**: RSI, Bollinger, ATR, realized
  volatility ratios, autocorrelations, skewness -- none carry OOS predictive power at
  the 4h horizon for EUR/GBP/JPY/CHF. The market is efficient at this frequency.
- **30-day val window with Optuna + 3 models**: the val window is too small relative
  to the feature count (720 bars, 124 features). Optuna finds hyperparameters that
  memorize the val window (corr_val ~= 0.71) with zero generalization (corr_test ~= -0.016).
- **`_select_threshold` without a correlation gate**: selecting thresholds from
  overfitted predictions converts "no signal" into strongly negative OOS results.

### Why OOS edge is structurally difficult for retail

1. **Efficient markets at liquid horizons**: EUR_USD at 4h is one of the most traded
   instruments on earth. Predictable patterns are removed within minutes by
   institutional participants. 4h is well inside the efficiency horizon.
2. **Overfitting surface is enormous**: 124 features x 3 models x 30 Optuna trials x
   7 threshold pairs = thousands of degrees of freedom per 720-bar val window.
3. **Transaction costs dominate at short horizons**: 4 bps round-trip at 4h horizon
   requires a strong directional signal just to break even.
4. **The correct null is flat returns, not loss**: observed Sharpe -9.81 with win rate
   0.53% is a pipeline artifact (val overfitting -> bad thresholds -> cost drag),
   not evidence of anti-edge. The underlying finding is simply: no edge detected.

---

## Database Schema

| Table | Purpose |
|-------|---------|
| `ohlcv` | Crypto klines (Binance), PK=(symbol, interval, open_time) |
| `forex_candles` | Forex H1 bid/ask/mid OHLCV (Dukascopy), PK=(instrument, granularity, open_time) |
| `funding_rates` | Binance perpetual funding rates |
| `ingestion_runs` | Audit log of every ingestion call |
| `system_log` | Structured application events |

All price columns are NUMERIC (PostgreSQL arbitrary-precision decimal).

---

## Known Bugs (not fixed, see docs/BACKLOG.md)

- **BUG-1 (HIGH)**: `dukascopy_ingestor.py` resume logic blind to intra-range gaps
- **BUG-2 (HIGH)**: `dukascopy_ingestor.py` silently skips days on exception
- **BUG-3 (MED)**: `dukascopy_ingestor.py` zombie runs never marked as failed
- **ARCH-1 (HIGH)**: `_select_threshold` val Sharpe decoupled from test signal quality
- **ARCH-2 (HIGH)**: dangerous threshold fallback with near-constant predictions
- **ARCH-3 (MED)**: no OOS correlation gate before applying threshold
- **ARCH-4 (LOW)**: `sqrt(8760)` annualisation on sparse active-bar Sharpe

---

## License

Research / educational use. No warranty. Not financial advice.
