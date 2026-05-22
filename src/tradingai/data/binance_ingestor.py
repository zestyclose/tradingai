import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import List, Optional

import httpx
from sqlalchemy import text
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from tradingai.config import get_settings
from tradingai.data.validators import KlineBatchError, validate_kline_batch
from tradingai.db.session import session_scope
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "3d": 259_200_000,
    "1w": 604_800_000,
}

BINANCE_MAX_LIMIT = 1500

UPSERT_SQL = text("""
INSERT INTO ohlcv (
    symbol, interval, open_time, close_time,
    open, high, low, close,
    volume, quote_volume, trades,
    taker_buy_base, taker_buy_quote,
    ingested_at, source
) VALUES (
    :symbol, :interval, :open_time, :close_time,
    :open, :high, :low, :close,
    :volume, :quote_volume, :trades,
    :taker_buy_base, :taker_buy_quote,
    NOW(), 'binance_futures'
)
ON CONFLICT (symbol, interval, open_time) DO UPDATE SET
    close_time      = EXCLUDED.close_time,
    open            = EXCLUDED.open,
    high            = EXCLUDED.high,
    low             = EXCLUDED.low,
    close           = EXCLUDED.close,
    volume          = EXCLUDED.volume,
    quote_volume    = EXCLUDED.quote_volume,
    trades          = EXCLUDED.trades,
    taker_buy_base  = EXCLUDED.taker_buy_base,
    taker_buy_quote = EXCLUDED.taker_buy_quote,
    ingested_at     = NOW()
""")


@dataclass(frozen=True)
class Kline:
    symbol: str
    interval: str
    open_time: datetime
    close_time: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    quote_volume: Decimal
    trades: int
    taker_buy_base: Decimal
    taker_buy_quote: Decimal

    @classmethod
    def from_binance_row(cls, row: list, symbol: str, interval: str) -> "Kline":
        return cls(
            symbol=symbol,
            interval=interval,
            open_time=datetime.fromtimestamp(int(row[0]) / 1000, tz=timezone.utc),
            close_time=datetime.fromtimestamp(int(row[6]) / 1000, tz=timezone.utc),
            open=Decimal(row[1]),
            high=Decimal(row[2]),
            low=Decimal(row[3]),
            close=Decimal(row[4]),
            volume=Decimal(row[5]),
            quote_volume=Decimal(row[7]),
            trades=int(row[8]),
            taker_buy_base=Decimal(row[9]),
            taker_buy_quote=Decimal(row[10]),
        )

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "interval": self.interval,
            "open_time": self.open_time,
            "close_time": self.close_time,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "quote_volume": self.quote_volume,
            "trades": self.trades,
            "taker_buy_base": self.taker_buy_base,
            "taker_buy_quote": self.taker_buy_quote,
        }

    def to_validator_dict(self) -> dict:
        return {
            "open_time_ms": int(self.open_time.timestamp() * 1000),
            "close_time_ms": int(self.close_time.timestamp() * 1000),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "quote_volume": self.quote_volume,
            "trades": self.trades,
        }


class BinanceClient:
    def __init__(self) -> None:
        settings = get_settings()
        self._base_url = settings.binance_base_url
        self._client: Optional[httpx.Client] = None

    def __enter__(self) -> "BinanceClient":
        self._client = httpx.Client(base_url=self._base_url, timeout=30.0)
        return self

    def __exit__(self, *args) -> None:
        if self._client:
            self._client.close()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(min=1, max=30),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        limit: int = BINANCE_MAX_LIMIT,
    ) -> List[list]:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": limit,
        }
        resp = self._client.get("/fapi/v1/klines", params=params)
        resp.raise_for_status()
        return resp.json()


def _get_resume_cursor(symbol: str, interval: str, interval_ms: int) -> Optional[int]:
    with session_scope() as sess:
        row = sess.execute(
            text(
                "SELECT EXTRACT(EPOCH FROM MAX(open_time))::BIGINT * 1000 "
                "FROM ohlcv WHERE symbol = :s AND interval = :i"
            ),
            {"s": symbol, "i": interval},
        ).fetchone()
    if row and row[0] is not None:
        return int(row[0]) + interval_ms
    return None


def _create_run(
    symbol: str, interval: str, start: datetime, end: datetime
) -> int:
    with session_scope() as sess:
        result = sess.execute(
            text(
                "INSERT INTO ingestion_runs "
                "(source, symbol, interval, start_time, end_time, status) "
                "VALUES ('binance_futures', :s, :i, :st, :en, 'running') "
                "RETURNING id"
            ),
            {"s": symbol, "i": interval, "st": start, "en": end},
        )
        run_id = result.fetchone()[0]
    return run_id


def _finish_run(run_id: int, status: str, rows_fetched: int, rows_upserted: int, error: str = None) -> None:
    with session_scope() as sess:
        sess.execute(
            text(
                "UPDATE ingestion_runs SET "
                "finished_at = NOW(), status = :status, "
                "rows_fetched = :rf, rows_upserted = :ru, error = :err "
                "WHERE id = :id"
            ),
            {
                "status": status,
                "rf": rows_fetched,
                "ru": rows_upserted,
                "err": error,
                "id": run_id,
            },
        )


def ingest_historical(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
    resume: bool = True,
    sleep_between_calls_s: float = 0.25,
) -> None:
    interval_ms = INTERVAL_MS[interval]
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)

    if resume:
        cursor = _get_resume_cursor(symbol, interval, interval_ms)
        if cursor is not None:
            log.info("resuming ingestion", symbol=symbol, interval=interval, from_ms=cursor)
            start_ms = cursor

    run_id = _create_run(symbol, interval, start, end)
    log.info(
        "ingestion started",
        symbol=symbol,
        interval=interval,
        run_id=run_id,
        start_ms=start_ms,
        end_ms=end_ms,
    )

    rows_fetched = 0
    rows_upserted = 0
    cursor_ms = start_ms

    try:
        with BinanceClient() as client:
            while cursor_ms < end_ms:
                raw_batch = client.fetch_klines(
                    symbol=symbol,
                    interval=interval,
                    start_ms=cursor_ms,
                    end_ms=end_ms,
                    limit=BINANCE_MAX_LIMIT,
                )
                if not raw_batch:
                    log.info("empty batch received, stopping", symbol=symbol, cursor_ms=cursor_ms)
                    break

                klines = [Kline.from_binance_row(r, symbol, interval) for r in raw_batch]
                validator_dicts = [k.to_validator_dict() for k in klines]

                # Validate BEFORE writing — abort whole batch if invalid
                validate_kline_batch(validator_dicts, interval_ms)

                db_rows = [k.to_dict() for k in klines]
                with session_scope() as sess:
                    sess.execute(UPSERT_SQL, db_rows)

                batch_len = len(klines)
                rows_fetched += batch_len
                rows_upserted += batch_len
                last_open_ms = int(klines[-1].open_time.timestamp() * 1000)
                cursor_ms = last_open_ms + interval_ms

                log.info(
                    "batch upserted",
                    symbol=symbol,
                    interval=interval,
                    batch_size=batch_len,
                    last_open_ms=last_open_ms,
                    total_fetched=rows_fetched,
                )

                if batch_len < BINANCE_MAX_LIMIT:
                    log.info("batch < limit, end of available history", symbol=symbol)
                    break

                time.sleep(sleep_between_calls_s)

    except (KlineBatchError, Exception) as exc:
        error_msg = str(exc)
        _finish_run(run_id, "error", rows_fetched, rows_upserted, error_msg)
        log.error("ingestion failed", symbol=symbol, interval=interval, run_id=run_id, error=error_msg)
        raise

    _finish_run(run_id, "ok", rows_fetched, rows_upserted)
    log.info(
        "ingestion complete",
        symbol=symbol,
        interval=interval,
        run_id=run_id,
        rows_fetched=rows_fetched,
        rows_upserted=rows_upserted,
    )
