"""Dukascopy bi5 tick client — no API key required.

Downloads per-hour tick files, aggregates to H1 OHLCV candles.
Tick format (20 bytes, big-endian per record after LZMA decompress):
  uint32 time_offset_ms  — ms from start of hour
  uint32 ask_price       — price * PRICE_FACTOR
  uint32 bid_price       — price * PRICE_FACTOR
  float32 ask_volume
  float32 bid_volume
"""
from __future__ import annotations

import lzma
import struct
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

BASE_URL = "https://datafeed.dukascopy.com/datafeed"

# Maps DB format (EUR_USD) ↔ Dukascopy format (EURUSD)
DB_TO_DUKA: dict[str, str] = {
    "EUR_USD": "EURUSD",
    "GBP_USD": "GBPUSD",
    "USD_JPY": "USDJPY",
    "USD_CHF": "USDCHF",
    "AUD_USD": "AUDUSD",
    "EUR_GBP": "EURGBP",
    "EUR_JPY": "EURJPY",
}
DUKA_TO_DB: dict[str, str] = {v: k for k, v in DB_TO_DUKA.items()}

# Dukascopy stores prices as integer divided by this factor
PRICE_FACTOR: dict[str, float] = {
    "EURUSD": 100_000.0,
    "GBPUSD": 100_000.0,
    "USDJPY": 1_000.0,
    "USDCHF": 100_000.0,
    "AUDUSD": 100_000.0,
    "EURGBP": 100_000.0,
    "EURJPY": 1_000.0,
}
_DEFAULT_FACTOR = 100_000.0

_TICK_FMT = ">IIIff"  # uint32 ts_ms, uint32 ask, uint32 bid, float32 ask_vol, float32 bid_vol
_TICK_STRUCT = struct.Struct(_TICK_FMT)
_TICK_SIZE = _TICK_STRUCT.size  # 20 bytes


@dataclass(frozen=True)
class DukascopyCandle:
    instrument: str      # DB format, e.g. EUR_USD
    granularity: str     # H1
    open_time: datetime
    close_time: datetime
    bid_open:  Decimal
    bid_high:  Decimal
    bid_low:   Decimal
    bid_close: Decimal
    ask_open:  Decimal
    ask_high:  Decimal
    ask_low:   Decimal
    ask_close: Decimal
    mid_open:  Decimal
    mid_high:  Decimal
    mid_low:   Decimal
    mid_close: Decimal
    volume: int
    complete: bool = True

    def to_dict(self) -> dict:
        return {
            "instrument":  self.instrument,
            "granularity": self.granularity,
            "open_time":   self.open_time,
            "close_time":  self.close_time,
            "bid_open":    self.bid_open,
            "bid_high":    self.bid_high,
            "bid_low":     self.bid_low,
            "bid_close":   self.bid_close,
            "ask_open":    self.ask_open,
            "ask_high":    self.ask_high,
            "ask_low":     self.ask_low,
            "ask_close":   self.ask_close,
            "mid_open":    self.mid_open,
            "mid_high":    self.mid_high,
            "mid_low":     self.mid_low,
            "mid_close":   self.mid_close,
            "volume":      self.volume,
            "complete":    self.complete,
        }


def _parse_ticks(data: bytes, factor: float) -> list[tuple[int, float, float, float, float]]:
    """Decompress LZMA and parse tick records.

    Returns list of (ts_ms, ask, bid, ask_vol, bid_vol).
    """
    if not data:
        return []
    try:
        raw = lzma.decompress(data)
    except lzma.LZMAError:
        raw = data  # Some files may not be compressed

    n = len(raw) // _TICK_SIZE
    out: list[tuple[int, float, float, float, float]] = []
    for i in range(n):
        chunk = raw[i * _TICK_SIZE: (i + 1) * _TICK_SIZE]
        if len(chunk) < _TICK_SIZE:
            break
        ts_ms, ask_raw, bid_raw, ask_vol, bid_vol = _TICK_STRUCT.unpack(chunk)
        out.append((ts_ms, ask_raw / factor, bid_raw / factor, ask_vol, bid_vol))
    return out


def _aggregate_to_h1(
    ticks: list[tuple[int, float, float, float, float]],
    hour_start: datetime,
    db_instrument: str,
) -> Optional[DukascopyCandle]:
    """Aggregate ticks for one hour into a single H1 candle."""
    if not ticks:
        return None

    asks = [t[1] for t in ticks]
    bids = [t[2] for t in ticks]
    total_vol = sum(t[3] + t[4] for t in ticks)

    def _d(x: float) -> Decimal:
        return Decimal(str(round(x, 8)))

    bo, bh, bl, bc = bids[0],  max(bids), min(bids), bids[-1]
    ao, ah, al, ac = asks[0],  max(asks), min(asks), asks[-1]

    mo = _d((bo + ao) / 2)
    mh = _d((bh + ah) / 2)
    ml = _d((bl + al) / 2)
    mc = _d((bc + ac) / 2)

    return DukascopyCandle(
        instrument=db_instrument,
        granularity="H1",
        open_time=hour_start,
        close_time=hour_start + timedelta(hours=1, seconds=-1),
        bid_open=_d(bo),  bid_high=_d(bh),  bid_low=_d(bl),  bid_close=_d(bc),
        ask_open=_d(ao),  ask_high=_d(ah),  ask_low=_d(al),  ask_close=_d(ac),
        mid_open=mo,      mid_high=mh,       mid_low=ml,       mid_close=mc,
        volume=int(round(total_vol)),
    )


class DukascopyClient:
    """Download Dukascopy tick bi5 files, aggregate to H1 OHLCV candles."""

    def __init__(self, timeout: float = 30.0) -> None:
        self._timeout = timeout
        self._http: Optional[httpx.Client] = None

    def __enter__(self) -> "DukascopyClient":
        self._http = httpx.Client(timeout=self._timeout)
        return self

    def __exit__(self, *args) -> None:
        if self._http:
            self._http.close()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(min=1, max=20),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    def _download(self, url: str) -> bytes:
        resp = self._http.get(url)
        resp.raise_for_status()
        return resp.content  # May be empty bytes (0 length)

    def fetch_h1_candles_for_day(
        self,
        duka_instrument: str,
        day: date,
    ) -> list[DukascopyCandle]:
        """Download 24 hourly tick files and aggregate to H1 candles.

        Returns up to 24 DukascopyCandle objects. Hours with no ticks are omitted.
        """
        db_instrument = DUKA_TO_DB.get(duka_instrument, duka_instrument)
        factor = PRICE_FACTOR.get(duka_instrument, _DEFAULT_FACTOR)

        # Dukascopy month is 0-indexed
        y, m0, d = day.year, day.month - 1, day.day
        day_start = datetime(y, day.month, d, 0, 0, 0, tzinfo=timezone.utc)

        candles: list[DukascopyCandle] = []
        for hour in range(24):
            url = f"{BASE_URL}/{duka_instrument}/{y}/{m0:02d}/{d:02d}/{hour:02d}h_ticks.bi5"
            try:
                raw = self._download(url)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    continue  # No data for this hour
                raise

            ticks = _parse_ticks(raw, factor)
            if not ticks:
                continue  # Empty hour (weekend, holiday, or market closed)

            hour_start = day_start + timedelta(hours=hour)
            candle = _aggregate_to_h1(ticks, hour_start, db_instrument)
            if candle is not None:
                candles.append(candle)

        return candles
