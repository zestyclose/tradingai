"""Targeted re-fetch for known gap days. Bypasses resume logic.

Fetches only the specific days listed in GAP_DAYS, inserts into DB
with ON CONFLICT DO NOTHING (never overwrites existing valid data).
Rate-limited to 1.5s per .bi5 file as per Dukascopy limits.
"""
from __future__ import annotations

import sys
import time
from datetime import date, datetime, timezone

sys.path.insert(0, "src")

import httpx
from sqlalchemy import text

from tradingai.data.dukascopy_client import (
    BASE_URL,
    DB_TO_DUKA,
    DukascopyCandle,
    DukascopyClient,
    PRICE_FACTOR,
    _DEFAULT_FACTOR,
    _aggregate_to_h1,
    _parse_ticks,
)
from tradingai.data.dukascopy_ingestor import ForexValidationError, _validate
from tradingai.db.session import session_scope

# ---------------------------------------------------------------------------
# Gap days to re-fetch (all confirmed present at Dukascopy source)
# ---------------------------------------------------------------------------
GAP_DAYS: dict[str, list[date]] = {
    "EUR_USD": [
        date(2024, 10, 7),
        date(2024, 10, 8),
        date(2024, 10, 9),
        date(2024, 10, 10),
        date(2024, 10, 11),
    ],
    "USD_CHF": [
        date(2024, 8, 6),
        date(2025, 5, 26),
        date(2025, 5, 27),
        date(2025, 5, 28),
        date(2025, 10, 22),
        date(2026, 1, 26),
        date(2026, 1, 27),
    ],
}

SLEEP_PER_FILE_S = 1.5   # Dukascopy rate limit: max ~1 req/s, using 1.5s
GRANULARITY = "H1"

# Never overwrites existing valid rows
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
ON CONFLICT (instrument, granularity, open_time) DO NOTHING
""")

COUNT_DAY_SQL = text("""
SELECT COUNT(*) FROM forex_candles
WHERE instrument = :inst AND granularity = :gran
  AND open_time >= :day_start AND open_time < :day_end
""")


class _RateLimitedClient(DukascopyClient):
    """Wraps DukascopyClient to add per-file sleep for rate limiting."""

    def __init__(self, sleep_s: float = SLEEP_PER_FILE_S) -> None:
        super().__init__(timeout=30.0)
        self._sleep_s = sleep_s

    def _download(self, url: str) -> bytes:
        # super()._download has @retry — we still benefit from it
        result = super()._download(url)
        time.sleep(self._sleep_s)
        return result


def _count_existing(instrument: str, day: date) -> int:
    day_start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    from datetime import timedelta
    day_end = day_start + timedelta(days=1)
    with session_scope() as sess:
        row = sess.execute(
            COUNT_DAY_SQL,
            {"inst": instrument, "gran": GRANULARITY,
             "day_start": day_start, "day_end": day_end},
        ).fetchone()
    return int(row[0])


def _fetch_and_insert_day(
    client: _RateLimitedClient,
    instrument: str,
    day: date,
) -> tuple[int, int, int]:
    """Fetch one day from Dukascopy and insert into DB.

    Returns (fetched, inserted, skipped_conflict).
    """
    duka = DB_TO_DUKA[instrument]
    url_pattern = (
        f"{BASE_URL}/{duka}/{day.year}/{day.month - 1:02d}/"
        f"{day.day:02d}/XXh_ticks.bi5"
    )

    existing_before = _count_existing(instrument, day)

    candles = client.fetch_h1_candles_for_day(duka, day)

    valid: list[DukascopyCandle] = []
    validation_skipped = 0
    for c in candles:
        try:
            _validate(c)
            valid.append(c)
        except ForexValidationError as exc:
            print(f"    [WARN] validation skip: {exc}")
            validation_skipped += 1

    fetched = len(valid)

    if valid:
        with session_scope() as sess:
            sess.execute(UPSERT_SQL, [c.to_dict() for c in valid])

    existing_after = _count_existing(instrument, day)
    inserted = existing_after - existing_before
    conflict = fetched - inserted

    print(
        f"  {day}  url={url_pattern}"
        f"  fetched={fetched}  inserted={inserted}"
        f"  conflict={conflict}"
        f"  validation_skip={validation_skipped}"
        f"  ts={datetime.now(timezone.utc).isoformat()}"
    )
    return fetched, inserted, conflict


def main() -> None:
    total_fetched = 0
    total_inserted = 0
    total_conflict = 0

    with _RateLimitedClient() as client:
        for instrument, days in GAP_DAYS.items():
            print(f"\n{'='*60}")
            print(f"  {instrument}  ({len(days)} gap days)")
            print(f"{'='*60}")
            for day in days:
                f, i, c = _fetch_and_insert_day(client, instrument, day)
                total_fetched += f
                total_inserted += i
                total_conflict += c

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"  total fetched:   {total_fetched}")
    print(f"  total inserted:  {total_inserted}")
    print(f"  conflicts (DO NOTHING): {total_conflict}  ← should be 0")
    if total_conflict > 0:
        print("  [WARN] Unexpected conflicts — check for pre-existing rows in gap days")
    else:
        print("  [OK]  No conflicts — all inserts were new rows")


if __name__ == "__main__":
    main()
