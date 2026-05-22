# TradingAI — ML Walk-Forward Research Platform

Crypto + Forex ML pipeline: data ingestion, feature engineering, walk-forward
backtesting with strict OOS acceptance criteria.

## Stack

- PostgreSQL 16+ (native Windows service) — all prices in NUMERIC, never float
- SQLAlchemy 2.0 + psycopg 3 (sync)
- Binance Futures REST (crypto OHLCV + funding rates)
- Dukascopy datafeed (forex H1, free, no API key)
- XGBoost + LightGBM + CatBoost ensemble, Optuna hyperparameter search
- structlog, pydantic-settings, tenacity, httpx, click

## Prerequisites

- PostgreSQL 16+ installed as a native Windows service
- Python 3.11+ (tested on Python 3.14)
- WSL2 not required

## Quickstart

```
# 1. Copy env and fill in Postgres credentials
copy .env.example .env

# 2. Init schema (creates all tables)
set PYTHONPATH=src
python -m tradingai.db.init_schema

# 3. Run tests
pytest tests/ -v

# 4. Download 90 days of 1h crypto klines
python scripts/download_historical.py --symbols BTCUSDT ETHUSDT --interval 1h --days 90

# 5. Download 730 days of forex H1 (Dukascopy, free)
python scripts/download_dukascopy.py --instruments EUR_USD GBP_USD USD_JPY USD_CHF --days 730

# 6. Health check
python scripts/health_check.py

# 7. Run crypto ML walk-forward (Step 4)
python scripts/run_ml_walkforward.py --symbols BTCUSDT ETHUSDT --interval 1h --days 730

# 8. Run forex ML walk-forward (Step 5)
python scripts/run_forex_ml_walkforward.py --instruments EUR_USD GBP_USD USD_JPY
```

## Schema

- **ohlcv**: crypto klines, PK = (symbol, interval, open_time)
- **forex_candles**: forex H1 bid/ask/mid OHLCV, PK = (instrument, granularity, open_time)
- **funding_rates**: Binance perpetual funding rates
- **ingestion_runs**: audit log of every ingestion call
- **system_log**: structured application events

## Project structure

```
src/tradingai/
  data/          — ingestors (Binance, Dukascopy), validators, bar adapters
  db/            — schema.sql, session, init_schema
  backtest/      — engine, cost models (crypto + forex), baselines
  ml/            — features, targets, splitter, models, pipeline
  utils/         — logging
scripts/         — CLI entry points
tests/           — pytest, 130+ tests, all green
```
