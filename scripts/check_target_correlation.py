"""
Check: is the pipeline target correlated with actual forward returns?
If correlation ~ +1.0  -> target is correct, signal not the issue
If correlation ~ -1.0  -> target sign is inverted (BUG)
If correlation ~  0.0  -> target is unrelated to actual returns (different bug)
"""
from __future__ import annotations
import sys
from datetime import datetime, timezone

sys.path.insert(0, "src")

import numpy as np
import pandas as pd
from decimal import Decimal
from sqlalchemy import text

from tradingai.db.session import session_scope
from tradingai.ml.targets import make_regression_target

INSTRUMENT = "EUR_USD"
DAYS = 730


def load_bars(instrument: str) -> pd.DataFrame:
    end   = datetime.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=DAYS)
    with session_scope() as sess:
        rows = sess.execute(
            text(
                "SELECT open_time, mid_open, mid_high, mid_low, mid_close, "
                "bid_close, ask_close, volume "
                "FROM forex_candles "
                "WHERE instrument=:i AND granularity='H1' "
                "AND open_time >= :st AND open_time <= :en "
                "ORDER BY open_time ASC"
            ),
            {"i": instrument, "st": start, "en": end},
        ).fetchall()
    records = [{
        "open": float(r[1]), "high": float(r[2]), "low": float(r[3]),
        "close": float(r[4]), "bid_close": float(r[5]),
        "ask_close": float(r[6]), "volume": float(r[7]),
    } for r in rows]
    idx = pd.to_datetime(
        [r[0] if r[0].tzinfo else r[0].replace(tzinfo=timezone.utc) for r in rows],
        utc=True,
    )
    return pd.DataFrame(records, index=idx).rename_axis("open_time").sort_index()


def main():
    print(f"Loading {INSTRUMENT} bars...", flush=True)
    bars = load_bars(INSTRUMENT)
    print(f"Loaded {len(bars)} bars", flush=True)

    # 1. Pipeline target: log(close[t+4] / close[t]) - cost
    target_pipeline = make_regression_target(bars, horizon_bars=4, cost_bps=Decimal("4"))

    # 2. Raw forward return (no cost deduction) for comparison
    raw_fwd_return = np.log(bars["close"].shift(-4) / bars["close"])

    # 3. Align
    df = pd.DataFrame({
        "pipeline_target":   target_pipeline,
        "raw_fwd_return":    raw_fwd_return,
        "close":             bars["close"],
    }).dropna()

    corr = df["pipeline_target"].corr(df["raw_fwd_return"])
    print(f"\nCorrelation  pipeline_target  vs  raw_fwd_return:  {corr:+.8f}")

    if corr > 0.99:
        print("  -> TARGET IS CORRECT: pipeline_target is raw_fwd_return minus a constant cost")
    elif corr < -0.99:
        print("  -> BUG CONFIRMED: target sign is INVERTED")
    else:
        print(f"  -> UNEXPECTED: corr={corr:.4f}, investigate further")

    # Also check: does target have the right sign on a simple up/down day?
    up_days   = df[df["raw_fwd_return"] > 0]
    down_days = df[df["raw_fwd_return"] < 0]
    print(f"\nWhen price goes UP   (n={len(up_days)}): "
          f"pipeline_target mean = {up_days['pipeline_target'].mean():+.8f}")
    print(f"When price goes DOWN (n={len(down_days)}): "
          f"pipeline_target mean = {down_days['pipeline_target'].mean():+.8f}")

    print("\nFirst 20 rows:")
    pd.set_option("display.float_format", "{:.8f}".format)
    print(df[["close", "pipeline_target", "raw_fwd_return"]].head(20).to_string())

    print("\nLast 20 rows:")
    print(df[["close", "pipeline_target", "raw_fwd_return"]].tail(20).to_string())


if __name__ == "__main__":
    main()
