"""OANDA forex historical candle ingestor."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import text

from tradingai.data.oanda_client import GRANULARITY_SECONDS, OANDA_MAX_CANDLES, OandaCandle, OandaClient
from tradingai.db.session import session_scope
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

UPSERT_SQL = text("""
INSERT INTO forex_candles (
    instrument, granularity, open_time, close_time,
    bid_open, bid_high, bid_low, bid_close,
    ask_open, ask_high, ask_low, ask_close,
    mid_open, mid_high, mid_low, mid_close,
    volume, complete, ingested_at, source
) VALUES (
    :instrument, :granularity, :open_time, :close_time,
    :bid_open, :bid_high, :bid_low, :bid_close,
    :ask_open, :ask_high, :ask_low, :ask_close,
    :mid_open, :mid_high, :mid_low, :mid_close,
    :volume, :complete, NOW(), 'oanda'
)
ON CONFLICT (instrument, granularity, open_time) DO UPDATE SET
    close_time   = EXCLUDED.close_time,
    bid_open     = EXCLUDED.bid_open,
    bid_high     = EXCLUDED.bid_high,
    bid_low      = EXCLUDED.bid_low,
    bid_close    = EXCLUDED.bid_close,
    ask_open     = EXCLUDED.ask_open,
    ask_high     = EXCLUDED.ask_high,
    ask_low      = EXCLUDED.ask_low,
    ask_close    = EXCLUDED.ask_close,
    mid_open     = EXCLUDED.mid_open,
    mid_high     = EXCLUDED.mid_high,
    mid_low      = EXCLUDED.mid_low,
    mid_close    = EXCLUDED.mid_close,
    volume       = EXCLUDED.volume,
    complete     = EXCLUDED.complete,
    ingested_at  = NOW()
""")


class ForexCandleValidationError(Exception):
    pass


def is_forex_open(ts: datetime) -> bool:
    """Return True if ts falls within forex trading hours (not Fri 22:00 – Sun 22:00 UTC)."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    wd = ts.weekday()  # Monday=0, Sunday=6
    h = ts.hour
    if wd == 4 and h >= 22:   # Friday from 22:00 onward
        return False
    if wd == 5:               # All Saturday
        return False
    if wd == 6 and h < 22:   # Sunday before 22:00
        return False
    return True


def is_weekend_gap(t1: datetime, t2: datetime, interval_s: int) -> bool:
    """Return True if every bar slot between t1 and t2 falls in market-closed hours."""
    cursor = t1 + timedelta(seconds=interval_s)
    while cursor < t2:
        if is_forex_open(cursor):
            return False
        cursor += timedelta(seconds=interval_s)
    return True


def _validate_candle(c: OandaCandle) -> None:
    if not (c.bid_open <= c.mid_open <= c.ask_open):
        raise ForexCandleValidationError(f"bid/mid/ask open ordering at {c.open_time}")
    if not (c.bid_high <= c.mid_high <= c.ask_high):
        raise ForexCandleValidationError(f"bid/mid/ask high ordering at {c.open_time}")
    if not (c.bid_low <= c.mid_low <= c.ask_low):
        raise ForexCandleValidationError(f"bid/mid/ask low ordering at {c.open_time}")
    if not (c.bid_close <= c.mid_close <= c.ask_close):
        raise ForexCandleValidationError(f"bid/mid/ask close ordering at {c.open_time}")
    if not (c.mid_high >= c.mid_open and c.mid_high >= c.mid_close):
        raise ForexCandleValidationError(f"mid high < max(open,close) at {c.open_time}")
    if not (c.mid_low <= c.mid_open and c.mid_low <= c.mid_close):
        raise ForexCandleValidationError(f"mid low > min(open,close) at {c.open_time}")
    if not (c.mid_high >= c.mid_low):
        raise ForexCandleValidationError(f"mid high < low at {c.open_time}")


def _get_db_bounds(
    instrument: str, granularity: str
) -> tuple[Optional[datetime], Optional[datetime]]:
    with session_scope() as sess:
        row = sess.execute(
            text(
                "SELECT MIN(open_time), MAX(open_time) FROM forex_candles "
                "WHERE instrument = :i AND granularity = :g"
            ),
            {"i": instrument, "g": granularity},
        ).fetchone()
    if row and row[0] is not None:
        return row[0], row[1]
    return None, None


def _create_run(instrument: str, granularity: str, start: datetime, end: datetime) -> int:
    with session_scope() as sess:
        result = sess.execute(
            text(
                "INSERT INTO ingestion_runs "
                "(source, symbol, interval, start_time, end_time, status) "
                "VALUES ('oanda', :s, :i, :st, :en, 'running') "
                "RETURNING id"
            ),
            {"s": instrument, "i": granularity, "st": start, "en": end},
        )
        return result.fetchone()[0]


def _finish_run(
    run_id: int, status: str, rows_fetched: int, rows_upserted: int, error: str = None
) -> None:
    with session_scope() as sess:
        sess.execute(
            text(
                "UPDATE ingestion_runs SET "
                "finished_at = NOW(), status = :status, "
                "rows_fetched = :rf, rows_upserted = :ru, error = :err "
                "WHERE id = :id"
            ),
            {"status": status, "rf": rows_fetched, "ru": rows_upserted,
             "err": error, "id": run_id},
        )


def _fetch_range(
    client: OandaClient,
    instrument: str,
    granularity: str,
    interval_s: int,
    start_dt: datetime,
    end_dt: datetime,
    sleep_s: float,
) -> tuple[int, int]:
    rows_fetched = 0
    rows_upserted = 0
    cursor = start_dt

    while cursor < end_dt:
        candles = client.fetch_candles(
            instrument=instrument,
            granularity=granularity,
            from_dt=cursor,
            count=OANDA_MAX_CANDLES,
        )
        if not candles:
            log.info("empty batch, stopping", instrument=instrument, cursor=cursor.isoformat())
            break

        # Filter to requested range and validate
        valid: list[OandaCandle] = []
        for c in candles:
            if c.open_time > end_dt:
                break
            try:
                _validate_candle(c)
                valid.append(c)
            except ForexCandleValidationError as exc:
                log.warning("validation error, skipping candle",
                            instrument=instrument, error=str(exc))

        if valid:
            with session_scope() as sess:
                sess.execute(UPSERT_SQL, [c.to_dict() for c in valid])
            rows_fetched += len(valid)
            rows_upserted += len(valid)

        last_open = candles[-1].open_time
        log.info("batch upserted",
                 instrument=instrument, granularity=granularity,
                 batch_size=len(valid), last_open=last_open.isoformat(),
                 total_fetched=rows_fetched)

        if len(candles) < OANDA_MAX_CANDLES:
            log.info("batch < max candles, end of available history", instrument=instrument)
            break

        cursor = last_open + timedelta(seconds=interval_s)
        time.sleep(sleep_s)

    return rows_fetched, rows_upserted


def ingest_historical_forex(
    instrument: str,
    granularity: str,
    start: datetime,
    end: datetime,
    resume: bool = True,
    sleep_between_calls_s: float = 0.3,
) -> None:
    if granularity not in GRANULARITY_SECONDS:
        raise ValueError(f"Unknown granularity: {granularity}")
    interval_s = GRANULARITY_SECONDS[granularity]

    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)

    run_id = _create_run(instrument, granularity, start, end)
    log.info("forex ingestion started",
             instrument=instrument, granularity=granularity,
             run_id=run_id, start=start.isoformat(), end=end.isoformat())

    rows_fetched = 0
    rows_upserted = 0

    try:
        with OandaClient() as client:
            if not resume:
                f, u = _fetch_range(client, instrument, granularity, interval_s,
                                    start, end, sleep_between_calls_s)
                rows_fetched += f
                rows_upserted += u
            else:
                db_min, db_max = _get_db_bounds(instrument, granularity)
                if db_min is None:
                    log.info("resume: DB empty, fetching full range", instrument=instrument)
                    f, u = _fetch_range(client, instrument, granularity, interval_s,
                                        start, end, sleep_between_calls_s)
                    rows_fetched += f
                    rows_upserted += u
                else:
                    db_min = db_min.replace(tzinfo=timezone.utc) if db_min.tzinfo is None else db_min
                    db_max = db_max.replace(tzinfo=timezone.utc) if db_max.tzinfo is None else db_max

                    if start < db_min:
                        log.info("resume: backfill",
                                 instrument=instrument, from_dt=start.isoformat(), to_dt=db_min.isoformat())
                        f, u = _fetch_range(client, instrument, granularity, interval_s,
                                            start, db_min - timedelta(seconds=1),
                                            sleep_between_calls_s)
                        rows_fetched += f
                        rows_upserted += u

                    if end > db_max:
                        fwd_start = db_max + timedelta(seconds=interval_s)
                        log.info("resume: forward fill",
                                 instrument=instrument, from_dt=fwd_start.isoformat(), to_dt=end.isoformat())
                        f, u = _fetch_range(client, instrument, granularity, interval_s,
                                            fwd_start, end, sleep_between_calls_s)
                        rows_fetched += f
                        rows_upserted += u

                    if start >= db_min and end <= db_max:
                        log.info("resume: range fully covered, nothing to fetch",
                                 instrument=instrument, granularity=granularity)

    except Exception as exc:
        error_msg = str(exc)
        _finish_run(run_id, "error", rows_fetched, rows_upserted, error_msg)
        log.error("forex ingestion failed",
                  instrument=instrument, granularity=granularity,
                  run_id=run_id, error=error_msg)
        raise

    _finish_run(run_id, "ok", rows_fetched, rows_upserted)
    log.info("forex ingestion complete",
             instrument=instrument, granularity=granularity,
             run_id=run_id, rows_fetched=rows_fetched, rows_upserted=rows_upserted)
