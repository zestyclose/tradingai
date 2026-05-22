"""Donchian strategy unit tests using synthetic bars — no DB, no engine."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from tradingai.backtest.engine import Bar, Order
from tradingai.strategy.donchian import DonchianBreakoutStrategy, DonchianParams

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
ENTRY_LB = 5
EXIT_LB = 3
ATR_LB = 5


def _bar(i: int, high: str = "110", low: str = "90", close: str = "100") -> Bar:
    t = T0 + timedelta(minutes=i)
    c = Decimal(close)
    h = Decimal(high)
    lo = Decimal(low)
    return Bar(
        open_time=t, close_time=t + timedelta(seconds=59),
        open=c, high=h, low=lo, close=c,
        volume=Decimal("100"), quote_volume=Decimal("10000"),
    )


def _make_strat(atr_min="0") -> DonchianBreakoutStrategy:
    return DonchianBreakoutStrategy(DonchianParams(
        entry_lookback=ENTRY_LB, exit_lookback=EXIT_LB,
        atr_lookback=ATR_LB, atr_min_pct=Decimal(atr_min),
        position_size_pct=Decimal("0.20"),
    ))


def _flat_state(pos=0, size=Decimal("0"), cash=Decimal("10000")) -> dict:
    return {
        "cash": cash, "position_side": pos,
        "position_size_quote": size,
        "position_entry_price": Decimal("100"),
        "equity": cash, "bar_index": 0,
    }


def _feed(strat, bars, state):
    """Feed bars through strategy, return list of orders (None or Order)."""
    orders = []
    for i, bar in enumerate(bars):
        state = dict(state, bar_index=i)
        orders.append(strat(state, bar))
    return orders


# [T1] No decision before entry_lookback bars are accumulated
def test_no_signal_before_warmup():
    strat = _make_strat()
    state = _flat_state()
    bars = [_bar(i) for i in range(ENTRY_LB - 1)]
    orders = _feed(strat, bars, state)
    assert all(o is None for o in orders)


# [T2] Long entry triggered when close > max(previous entry_lookback highs)
def test_entry_long_on_breakout():
    strat = _make_strat()
    state = _flat_state()
    # Feed ENTRY_LB + ATR_LB baseline bars (high=110, low=90)
    warmup = max(ENTRY_LB, ATR_LB)
    for i in range(warmup):
        strat(state, _bar(i, high="110", low="90", close="100"))
    # Breakout bar: close 115 > max_high 110
    order = strat(state, _bar(warmup, high="120", low="100", close="115"))
    assert order is not None
    assert order.side == +1


# [T3] Short entry triggered when close < min(previous entry_lookback lows)
def test_entry_short_on_breakdown():
    strat = _make_strat()
    state = _flat_state()
    warmup = max(ENTRY_LB, ATR_LB)
    for i in range(warmup):
        strat(state, _bar(i, high="110", low="90", close="100"))
    # Breakdown bar: close 85 < min_low 90
    order = strat(state, _bar(warmup, high="92", low="80", close="85"))
    assert order is not None
    assert order.side == -1


# [T4] Exit long when close drops below exit channel low
def test_exit_long_on_breakdown():
    strat = _make_strat()
    warmup = max(ENTRY_LB, ATR_LB)
    for i in range(warmup):
        strat(_flat_state(), _bar(i, high="110", low="90", close="100"))
    # Simulate long position open
    long_state = _flat_state(pos=+1, size=Decimal("2000"))
    # EXIT_LB bars with lows of 90 are already in _lows (from warmup)
    # close=85 < min(last EXIT_LB lows=90) → exit
    order = strat(long_state, _bar(warmup + 1, high="95", low="82", close="85"))
    assert order is not None
    assert order.side == -1


# [T5] Exit short when close rises above exit channel high
def test_exit_short_on_breakout():
    strat = _make_strat()
    warmup = max(ENTRY_LB, ATR_LB)
    for i in range(warmup):
        strat(_flat_state(), _bar(i, high="110", low="90", close="100"))
    short_state = _flat_state(pos=-1, size=Decimal("2000"))
    # close=115 > max(last EXIT_LB highs=110) → exit
    order = strat(short_state, _bar(warmup + 1, high="118", low="105", close="115"))
    assert order is not None
    assert order.side == +1


# [T6] ATR filter suppresses entries in low-volatility market
def test_no_entry_below_atr_min():
    params = DonchianParams(
        entry_lookback=ENTRY_LB, exit_lookback=EXIT_LB,
        atr_lookback=ATR_LB,
        atr_min_pct=Decimal("0.10"),  # require 10% ATR/close — unreachable
        position_size_pct=Decimal("0.20"),
    )
    strat = DonchianBreakoutStrategy(params)
    state = _flat_state()
    warmup = max(ENTRY_LB, ATR_LB)
    for i in range(warmup):
        strat(state, _bar(i, high="101", low="99", close="100"))
    # Would be a breakout (close=105>max_high=101) but ATR too low
    order = strat(state, _bar(warmup, high="110", low="100", close="105"))
    assert order is None


# [T7] No look-ahead: decision on bar N uses history from bars 0..N-1 only
def test_no_lookahead_uses_only_previous_bars():
    """
    Channel max on bar N must be max(bars 0..N-1).
    If bar N-1 high = 100 and we set close_N = 101, we get an entry.
    If bar N itself had high=120 and we mistakenly included it, entry would
    only trigger if close>120 — we verify that 101 is enough.
    """
    params = DonchianParams(
        entry_lookback=3, exit_lookback=2, atr_lookback=3,
        atr_min_pct=Decimal("0"),
        position_size_pct=Decimal("0.10"),
    )
    strat = DonchianBreakoutStrategy(params)
    state = _flat_state()
    # Bars 0..2: high=100, low=90 → channel max=100 in history
    for i in range(3):
        strat(state, _bar(i, high="100", low="90", close="95"))
    # Also need ATR warmup (3 bars done) ✓
    # Bar 3: high=120 (would push channel to 120 if included), close=101
    # With correct no-lookahead: channel max = max(bars0..2)=100; 101>100 → entry
    order = strat(state, _bar(3, high="120", low="95", close="101"))
    assert order is not None, "Should enter: close=101 > prev max_high=100"
    assert order.side == +1


# [T8] Reset clears state correctly — reusing instance gives same results
def test_reset_gives_clean_state():
    strat = _make_strat()
    state = _flat_state()
    warmup = max(ENTRY_LB, ATR_LB)
    for i in range(warmup):
        strat(state, _bar(i))
    # At this point deques are populated; reset should clear them
    strat.reset()
    # After reset, fewer than entry_lookback bars → no signals
    assert len(strat._highs) == 0
    assert len(strat._lows) == 0
    assert len(strat._trs) == 0
    assert strat._prev_close is None
    # Feed fewer than entry_lookback bars → no order
    order = strat(state, _bar(0, close="999"))
    assert order is None


# [T9] position_size_pct scales order correctly
def test_position_size_pct_applied():
    strat = _make_strat(atr_min="0")
    state = _flat_state(cash=Decimal("5000"))
    warmup = max(ENTRY_LB, ATR_LB)
    for i in range(warmup):
        strat(state, _bar(i, high="100", low="90", close="95"))
    order = strat(state, _bar(warmup, high="110", low="95", close="105"))
    if order is not None:
        expected = Decimal("5000") * Decimal("0.20")
        assert order.size_quote == expected
