"""Bollinger mean-reversion unit tests — synthetic bars, no DB."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from tradingai.backtest.engine import Bar, Order
from tradingai.strategy.bollinger import BollingerMeanReversionStrategy, BollingerParams

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
LB = 5
ATR_LB = 5


def _bar(i: int, close: str, high: str = None, low: str = None) -> Bar:
    c = Decimal(close)
    h = Decimal(high) if high else c + Decimal("1")
    lo = Decimal(low) if low else c - Decimal("1")
    t = T0 + timedelta(minutes=i)
    return Bar(
        open_time=t, close_time=t + timedelta(seconds=59),
        open=c, high=h, low=lo, close=c,
        volume=Decimal("1000"), quote_volume=Decimal("100000"),
    )


def _make_strat(entry_z="2.0", exit_z="0.5", atr_min="0") -> BollingerMeanReversionStrategy:
    return BollingerMeanReversionStrategy(BollingerParams(
        lookback=LB,
        entry_zscore=Decimal(entry_z),
        exit_zscore=Decimal(exit_z),
        atr_lookback=ATR_LB,
        atr_min_pct=Decimal(atr_min),
        position_size_pct=Decimal("0.20"),
    ))


def _flat_state(pos=0, size=Decimal("0"), cash=Decimal("10000")) -> dict:
    return {
        "cash": cash, "position_side": pos,
        "position_size_quote": size,
        "position_entry_price": Decimal("100"),
        "equity": cash, "bar_index": 0,
    }


def _warmup(strat, n=None, close="100"):
    n = n or max(LB, ATR_LB)
    for i in range(n):
        strat(_flat_state(), _bar(i, close=close))
    return n


# [B1] No signal before lookback bars accumulated
def test_no_signal_before_warmup():
    strat = _make_strat()
    state = _flat_state()
    for i in range(LB - 1):
        order = strat(state, _bar(i, close="100"))
    # should have got only None
    orders = []
    s2 = _make_strat()
    for i in range(LB - 1):
        orders.append(s2(state, _bar(i, close="100")))
    assert all(o is None for o in orders)


# [B2] Long entry when close < mean - entry_zscore * stdev
def test_long_entry_on_oversold():
    strat = _make_strat(entry_z="2.0", exit_z="0.5", atr_min="0")
    # Warmup with close=100 (mean=100, stdev=0)
    # Use closes with small variance so stdev > 0, then go oversold
    closes = ["100", "101", "99", "102", "98"]  # mean ~100, stdev ~1.4
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    # close=96 should be < mean - 2*stdev  (100 - 2*1.4 = 97.2) -> long
    order = strat(_flat_state(), _bar(len(closes), close="95"))
    assert order is not None
    assert order.side == +1


# [B3] Short entry when close > mean + entry_zscore * stdev
def test_short_entry_on_overbought():
    strat = _make_strat(entry_z="2.0", exit_z="0.5", atr_min="0")
    closes = ["100", "101", "99", "102", "98"]
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    # close=106 > mean + 2*stdev (~102.8) -> short
    order = strat(_flat_state(), _bar(len(closes), close="106"))
    assert order is not None
    assert order.side == -1


# [B4] Long exit when close moves back above mean - exit_zscore * stdev
def test_long_exit_toward_mean():
    strat = _make_strat(entry_z="2.0", exit_z="0.5", atr_min="0")
    closes = ["100", "101", "99", "102", "98"]
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    # mean ~100, stdev ~1.4 → exit_level = 100 - 0.5*1.4 = 99.3
    # close=100.5 > exit_level → exit long
    long_state = _flat_state(pos=+1, size=Decimal("2000"))
    order = strat(long_state, _bar(len(closes), close="100.5"))
    assert order is not None
    assert order.side == -1


# [B5] Short exit when close moves back below mean + exit_zscore * stdev
def test_short_exit_toward_mean():
    strat = _make_strat(entry_z="2.0", exit_z="0.5", atr_min="0")
    closes = ["100", "101", "99", "102", "98"]
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    # exit_level = 100 + 0.5*1.4 = 100.7
    # close=99.5 < exit_level → exit short
    short_state = _flat_state(pos=-1, size=Decimal("2000"))
    order = strat(short_state, _bar(len(closes), close="99.5"))
    assert order is not None
    assert order.side == +1


# [B6] ATR filter blocks entry when volatility too low
def test_atr_filter_blocks_entry():
    # atr_min=0.10 (10% of close) — impossible with close~100, range~2
    strat = _make_strat(entry_z="2.0", exit_z="0.5", atr_min="0.10")
    closes = ["100", "101", "99", "102", "98"]
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    order = strat(_flat_state(), _bar(len(closes), close="95"))
    assert order is None


# [B7] No look-ahead: decision uses only history up to bar N-1
def test_no_lookahead():
    """
    With lookback=3: bars 0..2 have close=100 (mean=100, stdev=0).
    Bar 3 has close=50 which WOULD set stdev very high if included.
    Since stdev=0 (from bars 0..2 only), no entry should fire.
    """
    params = BollingerParams(
        lookback=3, entry_zscore=Decimal("2.0"), exit_zscore=Decimal("0.5"),
        atr_lookback=3, atr_min_pct=Decimal("0"),
        position_size_pct=Decimal("0.10"),
    )
    strat = BollingerMeanReversionStrategy(params)
    state = _flat_state()
    for i in range(3):
        strat(state, _bar(i, close="100"))
    # stdev of [100,100,100] = 0 → no entry regardless of close
    order = strat(state, _bar(3, close="50"))
    assert order is None, "stdev=0 from history, cannot compute z-score, no entry"


# [B8] Reset clears state
def test_reset_clears_state():
    strat = _make_strat()
    _warmup(strat)
    strat.reset()
    assert len(strat._closes) == 0
    assert len(strat._trs) == 0
    assert strat._prev_close is None
    # After reset, fewer than lookback bars → no signal
    order = strat(_flat_state(), _bar(0, close="999"))
    assert order is None


# [B9] Position size applied correctly
def test_position_size_applied():
    strat = _make_strat(atr_min="0")
    closes = ["100", "101", "99", "102", "98"]
    state = _flat_state(cash=Decimal("8000"))
    for i, c in enumerate(closes):
        strat(state, _bar(i, close=c))
    order = strat(state, _bar(len(closes), close="95"))
    if order is not None:
        assert order.size_quote == Decimal("8000") * Decimal("0.20")
