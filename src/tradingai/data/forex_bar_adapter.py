"""Adapt forex_candles DB rows into a standard DataFrame for ML feature building."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from sqlalchemy import text

from tradingai.db.session import session_scope

_QUERY = text("""
    SELECT
        open_time,
        mid_open, mid_high, mid_low, mid_close,
        bid_open, bid_high, bid_low, bid_close,
        ask_open, ask_high, ask_low, ask_close,
        volume
    FROM forex_candles
    WHERE instrument = :i AND granularity = :g
      AND open_time >= :start AND open_time <= :end
    ORDER BY open_time ASC
""")

_FLOAT_COLS = [
    "mid_open", "mid_high", "mid_low", "mid_close",
    "bid_open", "bid_high", "bid_low", "bid_close",
    "ask_open", "ask_high", "ask_low", "ask_close",
]


def load_forex_bars(
    instrument: str,
    granularity: str,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    """Load forex bars from DB and return a standard DataFrame.

    Columns: open, high, low, close (mid prices), volume,
             bid_open/high/low/close, ask_open/high/low/close.
    Index: open_time (UTC DatetimeIndex).
    """
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)

    with session_scope() as sess:
        rows = sess.execute(
            _QUERY,
            {"i": instrument, "g": granularity, "start": start, "end": end},
        ).fetchall()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "open_time",
        "mid_open", "mid_high", "mid_low", "mid_close",
        "bid_open", "bid_high", "bid_low", "bid_close",
        "ask_open", "ask_high", "ask_low", "ask_close",
        "volume",
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df = df.set_index("open_time").sort_index()

    for col in _FLOAT_COLS:
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(float)

    # Standard alias: open/high/low/close → mid for compatibility with crypto helpers
    df["open"]  = df["mid_open"]
    df["high"]  = df["mid_high"]
    df["low"]   = df["mid_low"]
    df["close"] = df["mid_close"]

    return df


def forex_bars_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a DataFrame has the standard open/high/low/close alias columns."""
    out = df.copy()
    if "open" not in out.columns and "mid_open" in out.columns:
        out["open"]  = out["mid_open"]
        out["high"]  = out["mid_high"]
        out["low"]   = out["mid_low"]
        out["close"] = out["mid_close"]
    return out
