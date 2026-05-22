"""OANDA v3 REST client for fetching instrument candles."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from tradingai.config import get_settings
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

OANDA_MAX_CANDLES = 5000

GRANULARITY_SECONDS = {
    "S5":   5,
    "S10":  10,
    "S15":  15,
    "S30":  30,
    "M1":   60,
    "M2":   120,
    "M4":   240,
    "M5":   300,
    "M10":  600,
    "M15":  900,
    "M30":  1_800,
    "H1":   3_600,
    "H2":   7_200,
    "H3":   10_800,
    "H4":   14_400,
    "H6":   21_600,
    "H8":   28_800,
    "H12":  43_200,
    "D":    86_400,
    "W":    604_800,
    "M":    2_592_000,
}


@dataclass(frozen=True)
class OandaCandle:
    instrument: str
    granularity: str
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
    complete: bool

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

    @classmethod
    def from_api_row(
        cls,
        row: dict,
        instrument: str,
        granularity: str,
        interval_s: int,
    ) -> "OandaCandle":
        open_time = datetime.fromisoformat(
            row["time"].replace("Z", "+00:00").replace("000000000", "000000")[:26] + "+00:00"
        )
        if open_time.tzinfo is None:
            open_time = open_time.replace(tzinfo=timezone.utc)
        close_time = datetime.fromtimestamp(
            open_time.timestamp() + interval_s - 1, tz=timezone.utc
        )

        def d(x: str) -> Decimal:
            return Decimal(x)

        b = row["bid"]
        a = row["ask"]
        m = row["mid"]
        return cls(
            instrument=instrument,
            granularity=granularity,
            open_time=open_time,
            close_time=close_time,
            bid_open=d(b["o"]),  bid_high=d(b["h"]),  bid_low=d(b["l"]),  bid_close=d(b["c"]),
            ask_open=d(a["o"]),  ask_high=d(a["h"]),  ask_low=d(a["l"]),  ask_close=d(a["c"]),
            mid_open=d(m["o"]),  mid_high=d(m["h"]),  mid_low=d(m["l"]),  mid_close=d(m["c"]),
            volume=int(row.get("volume", 0)),
            complete=bool(row.get("complete", True)),
        )


class OandaClient:
    """Thin OANDA v3 REST client with retry on HTTPError."""

    def __init__(self) -> None:
        settings = get_settings()
        self._base_url = settings.oanda_base_url.rstrip("/")
        self._token = settings.oanda_api_token
        self._client: Optional[httpx.Client] = None

    def __enter__(self) -> "OandaClient":
        self._client = httpx.Client(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
        )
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
    def fetch_candles(
        self,
        instrument: str,
        granularity: str,
        from_dt: Optional[datetime] = None,
        to_dt: Optional[datetime] = None,
        count: Optional[int] = None,
    ) -> list[OandaCandle]:
        """
        Fetch candles from OANDA.  Provide either (from_dt + to_dt) or count.
        price=BAM returns bid, ask, and mid in a single request.
        """
        interval_s = GRANULARITY_SECONDS[granularity]
        params: dict = {
            "granularity": granularity,
            "price": "BAM",
        }
        if from_dt is not None:
            params["from"] = from_dt.strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
        if to_dt is not None:
            params["to"] = to_dt.strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
        if count is not None:
            params["count"] = min(count, OANDA_MAX_CANDLES)

        url = f"/v3/instruments/{instrument}/candles"
        resp = self._client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        candles = []
        for row in data.get("candles", []):
            try:
                candles.append(OandaCandle.from_api_row(row, instrument, granularity, interval_s))
            except (KeyError, ValueError) as exc:
                log.warning("skipping malformed candle", instrument=instrument, error=str(exc))
        return candles
