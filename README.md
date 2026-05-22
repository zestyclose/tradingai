# TradingAI — Step 1: Data Infrastructure

This repository contains **only** the data ingestion and storage layer.
No ML, no signals, no backtest, no order execution — those belong to Step 2+.

## Stack

- PostgreSQL 16 (Docker) — all prices in NUMERIC(20,10), never float
- SQLAlchemy 2.0 + psycopg 3 (sync)
- Binance Futures REST API (unauthenticated, public klines endpoint)
- structlog, pydantic-settings, tenacity, httpx, click

## Quickstart

```bash
# 1. Copy env
copy .env.example .env   # Windows
# cp .env.example .env   # Linux/Mac

# 2. Start Postgres
docker compose up -d postgres

# 3. Init schema (creates ohlcv, ingestion_runs, system_log)
docker compose run --rm app python -m tradingai.db.init_schema

# 4. Verify tables
docker compose exec postgres psql -U tradingai -d tradingai -c "\dt"

# 5. Run tests
docker compose run --rm app pytest tests/ -v

# 6. Download 7 days of 1m klines
docker compose run --rm app python scripts/download_historical.py \
  --symbols BTCUSDT ETHUSDT --interval 1m --days 7

# 7. Health check
docker compose run --rm app python scripts/health_check.py

# 8. Scale to 90 days
docker compose run --rm app python scripts/download_historical.py \
  --symbols BTCUSDT ETHUSDT --interval 1m --days 90

# 9. Final health check
docker compose run --rm app python scripts/health_check.py
```

## What NOT to build in this step

- No ML models, features, or signals
- No backtesting engine
- No order execution or paper trading
- No FastAPI / REST endpoints
- No Telegram / Streamlit / dashboard
- No parallelized ingestion (serial only until proven correct)

## Schema

- **ohlcv**: raw kline data, PK = (symbol, interval, open_time), idempotent upsert
- **ingestion_runs**: audit log of every ingest_historical() call
- **system_log**: structured application events
