"""Read-only check: query Dukascopy directly for the suspicious gap dates.
No DB writes. Prints how many ticks/candles exist per day at source."""
from __future__ import annotations

import sys
from datetime import date

sys.path.insert(0, "src")

from tradingai.data.dukascopy_client import DB_TO_DUKA, DukascopyClient

GAP_DAYS: dict[str, list[date]] = {
    "EUR_USD": [
        date(2024, 10, 7),  date(2024, 10, 8),  date(2024, 10, 9),
        date(2024, 10, 10), date(2024, 10, 11), date(2024, 10, 12),
        date(2024, 10, 13),
    ],
    "USD_CHF": [
        # Gap 1: 2024-08-06
        date(2024, 8, 5), date(2024, 8, 6), date(2024, 8, 7),
        # Gap 2: 2025-05-26 to 2025-05-28
        date(2025, 5, 25), date(2025, 5, 26), date(2025, 5, 27),
        date(2025, 5, 28), date(2025, 5, 29),
        # Gap 3: 2025-10-22
        date(2025, 10, 21), date(2025, 10, 22), date(2025, 10, 23),
        # Gap 4: 2026-01-26 to 2026-01-27
        date(2026, 1, 25), date(2026, 1, 26), date(2026, 1, 27), date(2026, 1, 28),
    ],
}

def main() -> None:
    with DukascopyClient(timeout=20.0) as client:
        for instrument, days in GAP_DAYS.items():
            duka = DB_TO_DUKA[instrument]
            print(f"\n=== {instrument} ({duka}) ===")
            for day in days:
                try:
                    candles = client.fetch_h1_candles_for_day(duka, day)
                    n = len(candles)
                    if n == 0:
                        print(f"  {day}  NO DATA at source (Dukascopy returns 0 candles)")
                    else:
                        hours = [c.open_time.strftime("%H:00") for c in candles]
                        print(f"  {day}  {n:2d} candles  hours={hours[0]}..{hours[-1]}")
                except Exception as exc:
                    print(f"  {day}  ERROR: {exc}")

if __name__ == "__main__":
    main()
