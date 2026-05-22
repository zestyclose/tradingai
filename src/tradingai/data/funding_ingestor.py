import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import httpx
from sqlalchemy import text
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from tradingai.config import get_settings
from tradingai.db.session import session_scope
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

FUNDING_INTERVAL_MS = 8 * 3600 * 1000  # 8 hours
FUNDING_MAX_LIMIT = 1000

UPSERT_SQL = text("""
INSERT INTO funding_rates (symbol, funding_time, funding_rate, mark_price, ingested_at, source)
VALUES (:symbol, :funding_time, :funding_rate, :mark_price, NOW(), 'binance_futures')
ON CONFLICT (symbol, funding_time) DO UPDATE SET
    funding_rate = EXCLUDED.funding_rate,
    mark_price   = EXCLUDED.mark_price,
    ingested_at  = NOW()
""")


@dataclass(frozen=True)
class FundingEvent:
    symbol: str
    funding_time: datetime
    funding_rate: Decimal
    mark_price: Optional[Decimal]

    @classmethod
    def from_binance_row(cls, row: dict) -> "FundingEvent":
        mp = row.get("markPrice")
        return cls(
            symbol=row["symbol"],
            funding_time=datetime.fromtimestamp(int(row["fundingTime"]) / 1000, tz=timezone.utc),
            funding_rate=Decimal(row["fundingRate"]),
            mark_price=Decimal(mp) if mp else None,
        )

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "funding_time": self.funding_time,
            "funding_rate": self.funding_rate,
            "mark_price": self.mark_price,
        }


class BinanceFundingClient:
    def __init__(self) -> None:
        settings = get_settings()
        self._base_url = settings.binance_base_url
        self._client: Optional[httpx.Client] = None

    def __enter__(self) -> "BinanceFundingClient":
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
    def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
        params = {
            "symbol": symbol,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": FUNDING_MAX_LIMIT,
        }
        resp = self._client.get("/fapi/v1/fundingRate", params=params)
        resp.raise_for_status()
        return resp.json()


def _get_db_bounds(symbol: str) -> tuple[Optional[int], Optional[int]]:
    with session_scope() as sess:
        row = sess.execute(
            text(
                "SELECT "
                "EXTRACT(EPOCH FROM MIN(funding_time))::BIGINT * 1000, "
                "EXTRACT(EPOCH FROM MAX(funding_time))::BIGINT * 1000 "
                "FROM funding_rates WHERE symbol = :s"
            ),
            {"s": symbol},
        ).fetchone()
    if row and row[0] is not None:
        return int(row[0]), int(row[1])
    return None, None


def _fetch_and_upsert(
    client: BinanceFundingClient,
    symbol: str,
    start_ms: int,
    end_ms: int,
    sleep_s: float,
) -> tuple[int, int]:
    rows_fetched = 0
    rows_upserted = 0
    cursor_ms = start_ms

    while cursor_ms < end_ms:
        raw = client.fetch_funding(symbol, cursor_ms, end_ms)
        if not raw:
            break

        events = [FundingEvent.from_binance_row(r) for r in raw]
        db_rows = [e.to_dict() for e in events]

        with session_scope() as sess:
            sess.execute(UPSERT_SQL, db_rows)

        batch_len = len(events)
        rows_fetched += batch_len
        rows_upserted += batch_len
        last_ms = int(events[-1].funding_time.timestamp() * 1000)
        cursor_ms = last_ms + FUNDING_INTERVAL_MS

        log.info("funding batch upserted", symbol=symbol, batch_size=batch_len,
                 last_funding_time=events[-1].funding_time.isoformat(), total_fetched=rows_fetched)

        if batch_len < FUNDING_MAX_LIMIT:
            break

        time.sleep(sleep_s)

    return rows_fetched, rows_upserted


def ingest_funding(
    symbol: str,
    start: datetime,
    end: datetime,
    resume: bool = True,
    sleep_between_calls_s: float = 0.25,
) -> None:
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)

    db_min, db_max = _get_db_bounds(symbol) if resume else (None, None)

    total_fetched = 0
    total_upserted = 0

    with BinanceFundingClient() as client:
        if db_min is None:
            log.info("funding: DB empty, fetching full range", symbol=symbol)
            f, u = _fetch_and_upsert(client, symbol, start_ms, end_ms, sleep_between_calls_s)
            total_fetched += f
            total_upserted += u
        else:
            if start_ms < db_min:
                log.info("funding: backfill", symbol=symbol, from_ms=start_ms, to_ms=db_min)
                f, u = _fetch_and_upsert(client, symbol, start_ms, db_min - 1, sleep_between_calls_s)
                total_fetched += f
                total_upserted += u
            if end_ms > db_max:
                fwd_start = db_max + FUNDING_INTERVAL_MS
                log.info("funding: forward fill", symbol=symbol, from_ms=fwd_start, to_ms=end_ms)
                f, u = _fetch_and_upsert(client, symbol, fwd_start, end_ms, sleep_between_calls_s)
                total_fetched += f
                total_upserted += u

    log.info("funding ingestion complete", symbol=symbol,
             rows_fetched=total_fetched, rows_upserted=total_upserted)
