"""MA crossover unit tests — synthetic bars, no DB."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from tradingai.backtest.engine import Bar, Order
from tradingai.strategy.macross import MACrossStrategy, MACrossParams

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
FAST = 3
SLOW = 5
ATR_LB = 3


def _bar(i: int, close: str) -> Bar:
    c = Decimal(close)
    t = T0 + timedelta(minutes=i)
    return Bar(
        open_time=t, close_time=t + timedelta(seconds=59),
        open=c, high=c + Decimal("1"), low=c - Decimal("1"), close=c,
        volume=Decimal("1000"), quote_volume=Decimal("100000"),
    )


def _make_strat(atr_min="0", allow_short=True) -> MACrossStrategy:
    return MACrossStrategy(MACrossParams(
        fast_lookback=FAST, slow_lookback=SLOW,
        atr_lookback=ATR_LB,
        atr_min_pct=Decimal(atr_min),
        position_size_pct=Decimal("0.20"),
        allow_short=allow_short,
    ))


def _flat_state(pos=0, size=Decimal("0"), cash=Decimal("10000")) -> dict:
    return {
        "cash": cash, "position_side": pos,
        "position_size_quote": size,
        "position_entry_price": Decimal("100"),
        "equity": cash, "bar_index": 0,
    }


def _feed_slow_below_fast(strat):
    """Feed bars where fast_MA < slow_MA (declining closes) to fill history."""
    # Decreasing: [105,104,103,102,101] → fast=avg(103,102,101)=102, slow=avg all=103
    closes = ["105", "104", "103", "102", "101"]
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    return len(closes)


def _feed_slow_above_fast(strat):
    """Feed bars where fast_MA > slow_MA (rising closes) to fill history."""
    closes = ["101", "102", "103", "104", "105"]
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    return len(closes)


# [MA1] No signal before slow lookback bars accumulated
def test_no_signal_before_warmup():
    strat = _make_strat()
    orders = []
    for i in range(SLOW - 1):
        orders.append(strat(_flat_state(), _bar(i, close="100")))
    assert all(o is None for o in orders)


# [MA2] Long entry when fast > slow (rising price)
def test_long_entry_when_fast_above_slow():
    strat = _make_strat(atr_min="0")
    n = _feed_slow_above_fast(strat)
    # fast_MA (last 3) > slow_MA (all 5) → want long, pos=0 → entry
    order = strat(_flat_state(), _bar(n, close="106"))
    assert order is not None
    assert order.side == +1


# [MA3] Short entry when fast < slow (declining price), allow_short=True
def test_short_entry_when_fast_below_slow():
    strat = _make_strat(atr_min="0", allow_short=True)
    n = _feed_slow_below_fast(strat)
    order = strat(_flat_state(), _bar(n, close="100"))
    assert order is not None
    assert order.side == -1


# [MA4] No short when allow_short=False and fast < slow
def test_no_short_when_disallowed():
    strat = _make_strat(atr_min="0", allow_short=False)
    n = _feed_slow_below_fast(strat)
    order = strat(_flat_state(), _bar(n, close="100"))
    assert order is None


# [MA5] Close long when fast drops below slow (from long state)
def test_close_long_on_death_cross():
    strat = _make_strat(atr_min="0")
    # Fill with declining history
    n = _feed_slow_below_fast(strat)
    # pos=+1, fast < slow → close long
    long_state = _flat_state(pos=+1, size=Decimal("2000"))
    order = strat(long_state, _bar(n, close="100"))
    assert order is not None
    assert order.side == -1


# [MA6] Close short when fast rises above slow (from short state)
def test_close_short_on_golden_cross():
    strat = _make_strat(atr_min="0")
    n = _feed_slow_above_fast(strat)
    short_state = _flat_state(pos=-1, size=Decimal("2000"))
    order = strat(short_state, _bar(n, close="106"))
    assert order is not None
    assert order.side == +1


# [MA7] No look-ahead: MAs computed from history up to bar N-1
def test_no_lookahead_uses_previous_bars():
    """
    History bars 0..4: closes [101,102,103,104,105]
      fast_MA (bars 2..4) = avg(103,104,105) = 104
      slow_MA (bars 0..4) = avg = 103
      fast > slow → want_long = True.
    Bar 5 (current) has close=50 (extreme low).
    Decision uses only bars 0..4 history, so still want_long → no short entry.
    """
    strat = _make_strat(atr_min="0", allow_short=True)
    _feed_slow_above_fast(strat)
    order = strat(_flat_state(), _bar(5, close="50"))
    # want_long from history, pos=0 → long entry (not short)
    assert order is not None
    assert order.side == +1


# [MA8] SMA computed correctly with Decimal (simple average)
def test_sma_decimal_precision():
    strat = _make_strat(atr_min="0")
    # [1, 2, 3, 4, 5] → fast avg(3,4,5)=4, slow avg=3; fast>slow → long
    closes = ["1", "2", "3", "4", "5"]
    for i, c in enumerate(closes):
        strat(_flat_state(), _bar(i, close=c))
    order = strat(_flat_state(), _bar(5, close="5"))
    assert order is not None
    assert order.side == +1


# [MA9] Reset clears state
def test_reset_clears_state():
    strat = _make_strat()
    _feed_slow_above_fast(strat)
    strat.reset()
    assert len(strat._fast) == 0
    assert len(strat._slow) == 0
    assert strat._prev_close is None
    order = strat(_flat_state(), _bar(0, close="999"))
    assert order is None


# [MA10] ATR filter blocks entry in flat market
def test_atr_filter_blocks_entry():
    strat = _make_strat(atr_min="0.10")  # need 10% ATR/close — impossible with range=2, close~100
    n = _feed_slow_above_fast(strat)
    order = strat(_flat_state(), _bar(n, close="106"))
    assert order is None
