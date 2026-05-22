"""Dukascopy historical forex H1 ingestor."""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import text

from tradingai.data.dukascopy_client import (
    DB_TO_DUKA,
    DukascopyCandle,
    DukascopyClient,
)
from tradingai.data.oanda_ingestor import is_weekend_gap
from tradingai.db.session import session_scope
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

GRANULARITY = "H1"
INTERVAL_S = 3_600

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
    :volume, :complete, NOW(), 'dukascopy'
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


class ForexValidationError(Exception):
    pass


def _validate(c: DukascopyCandle) -> None:
    if c.bid_open > c.ask_open or c.bid_close > c.ask_close:
        raise ForexValidationError(f"bid > ask at {c.open_time}")
    if c.mid_high < c.mid_open or c.mid_high < c.mid_close:
        raise ForexValidationError(f"high < max(open,close) at {c.open_time}")
    if c.mid_low > c.mid_open or c.mid_low > c.mid_close:
        raise ForexValidationError(f"low > min(open,close) at {c.open_time}")
    if c.mid_high < c.mid_low:
        raise ForexValidationError(f"high < low at {c.open_time}")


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
        db_min = row[0]
        db_max = row[1]
        db_min = db_min.replace(tzinfo=timezone.utc) if db_min.tzinfo is None else db_min
        db_max = db_max.replace(tzinfo=timezone.utc) if db_max.tzinfo is None else db_max
        return db_min, db_max
    return None, None


def _create_run(instrument: str, start: datetime, end: datetime) -> int:
    with session_scope() as sess:
        result = sess.execute(
            text(
                "INSERT INTO ingestion_runs "
                "(source, symbol, interval, start_time, end_time, status) "
                "VALUES ('dukascopy', :s, 'H1', :st, :en, 'running') "
                "RETURNING id"
            ),
            {"s": instrument, "st": start, "en": end},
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
    client: DukascopyClient,
    duka_instrument: str,
    db_instrument: str,
    start_day: date,
    end_day: date,
    sleep_s: float,
) -> tuple[int, int]:
    rows_fetched = 0
    rows_upserted = 0
    cursor_day = start_day

    while cursor_day <= end_day:
        try:
            candles = client.fetch_h1_candles_for_day(duka_instrument, cursor_day)
        except Exception as exc:
            log.warning("failed to fetch day, skipping",
                        instrument=db_instrument, day=str(cursor_day), error=str(exc))
            cursor_day += timedelta(days=1)
            time.sleep(sleep_s)
            continue

        valid: list[DukascopyCandle] = []
        for c in candles:
            try:
                _validate(c)
                valid.append(c)
            except ForexValidationError as exc:
                log.warning("validation error, skipping candle",
                            instrument=db_instrument, error=str(exc))

        if valid:
            with session_scope() as sess:
                sess.execute(UPSERT_SQL, [c.to_dict() for c in valid])
            rows_fetched += len(valid)
            rows_upserted += len(valid)

        if candles:
            log.info("day fetched",
                     instrument=db_instrument, day=str(cursor_day),
                     fetched=len(candles), valid=len(valid),
                     total=rows_fetched)

        cursor_day += timedelta(days=1)
        time.sleep(sleep_s)

    return rows_fetched, rows_upserted


def ingest_historical_dukascopy(
    instrument: str,
    start: datetime,
    end: datetime,
    resume: bool = True,
    sleep_between_days_s: float = 0.3,
) -> None:
    """Ingest H1 forex candles from Dukascopy into forex_candles table.

    instrument: DB format (e.g. EUR_USD).
    """
    duka_instrument = DB_TO_DUKA.get(instrument)
    if duka_instrument is None:
        raise ValueError(f"Unknown instrument: {instrument}. Supported: {list(DB_TO_DUKA)}")

    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)

    run_id = _create_run(instrument, start, end)
    log.info("dukascopy ingestion started",
             instrument=instrument, run_id=run_id,
             start=start.isoformat(), end=end.isoformat())

    rows_fetched = 0
    rows_upserted = 0

    try:
        with DukascopyClient() as client:
            if not resume:
                f, u = _fetch_range(client, duka_instrument, instrument,
                                    start.date(), end.date(), sleep_between_days_s)
                rows_fetched += f
                rows_upserted += u
            else:
                db_min, db_max = _get_db_bounds(instrument, GRANULARITY)
                if db_min is None:
                    log.info("resume: DB empty, fetching full range", instrument=instrument)
                    f, u = _fetch_range(client, duka_instrument, instrument,
                                        start.date(), end.date(), sleep_between_days_s)
                    rows_fetched += f
                    rows_upserted += u
                else:
                    if start < db_min:
                        log.info("resume: backfill",
                                 instrument=instrument, from_d=str(start.date()),
                                 to_d=str((db_min - timedelta(days=1)).date()))
                        f, u = _fetch_range(client, duka_instrument, instrument,
                                            start.date(),
                                            (db_min - timedelta(days=1)).date(),
                                            sleep_between_days_s)
                        rows_fetched += f
                        rows_upserted += u

                    if end > db_max:
                        fwd_start = (db_max + timedelta(days=1)).date()
                        log.info("resume: forward fill",
                                 instrument=instrument, from_d=str(fwd_start),
                                 to_d=str(end.date()))
                        f, u = _fetch_range(client, duka_instrument, instrument,
                                            fwd_start, end.date(), sleep_between_days_s)
                        rows_fetched += f
                        rows_upserted += u

                    if start >= db_min and end <= db_max:
                        log.info("resume: range fully covered",
                                 instrument=instrument)

    except Exception as exc:
        error_msg = str(exc)
        _finish_run(run_id, "error", rows_fetched, rows_upserted, error_msg)
        log.error("dukascopy ingestion failed",
                  instrument=instrument, run_id=run_id, error=error_msg)
        raise

    _finish_run(run_id, "ok", rows_fetched, rows_upserted)
    log.info("dukascopy ingestion complete",
             instrument=instrument, run_id=run_id,
             rows_fetched=rows_fetched, rows_upserted=rows_upserted)
