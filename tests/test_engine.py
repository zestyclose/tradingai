"""Engine tests using synthetic bars — no DB access."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from tradingai.backtest.costs import FeeSchedule, SlippageModel
from tradingai.backtest.engine import Bar, BacktestEngine, FundingEvent, Order

# Slippage model with zero impact to isolate cost accounting
ZERO_SLIP = SlippageModel(base_bps=Decimal("0"), impact_coefficient=Decimal("0"))
FEE = FeeSchedule(maker_bps=Decimal("4"), taker_bps=Decimal("4"))
HUGE_VOL = Decimal("1_000_000_000")  # so impact ≈ 0 even with real SlippageModel


def _bar(i: int, o: str = "100", h: str = "110", lo: str = "90", c: str = "100",
         qvol: str = "1000000") -> Bar:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i)
    return Bar(
        open_time=t0,
        close_time=t0 + timedelta(seconds=59),
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(lo),
        close=Decimal(c),
        volume=Decimal("10"),
        quote_volume=Decimal(qvol),
    )


def _engine(initial_cash="10000") -> BacktestEngine:
    return BacktestEngine(
        initial_cash=Decimal(initial_cash),
        fee_schedule=FEE,
        slippage_model=ZERO_SLIP,
    )


# [T1] No-action: equity constant, zero trades
def test_no_action_strategy_equity_constant():
    bars = [_bar(i) for i in range(10)]
    result = _engine().run(bars, lambda state, bar: None)
    assert result.n_trades == 0
    assert result.final_equity == Decimal("10000")
    assert result.total_fees == Decimal("0")


# [T2] Long open+close flat market → loses exactly 2 fees
def test_long_open_close_flat_market_loses_exactly_2_fees():
    # bar0: strategy issues long order (executes at bar1 open)
    # bar1: strategy issues close (executes at bar2 open)
    # bar2: close order executes, trade settled
    bars = [_bar(i, o="100", h="110", lo="90", c="100") for i in range(3)]
    size_quote = Decimal("1000")
    calls = [0]

    def strat(state, bar):
        calls[0] += 1
        if state["bar_index"] == 0:
            return Order(side=+1, size_quote=size_quote)
        if state["bar_index"] == 1 and state["position_side"] == +1:
            return Order(side=-1, size_quote=state["position_size_quote"])
        return None

    result = _engine().run(bars, strat)
    expected_fee = size_quote * Decimal("4") / Decimal("10000") * 2
    assert result.n_trades == 1
    loss = Decimal("10000") - result.final_equity
    assert abs(loss - expected_fee) < Decimal("0.01")


# [T3] Long, +10% price → PnL positive minus costs
def test_long_with_10pct_price_increase_pnl_positive_minus_costs():
    bars = [
        _bar(0, o="100", h="110", lo="90", c="100"),
        _bar(1, o="100", h="115", lo="95", c="110"),  # entry executed at open=100
        _bar(2, o="110", h="120", lo="100", c="110"),  # close executed at open=110
    ]
    size_quote = Decimal("5000")

    def strat(state, bar):
        if state["bar_index"] == 0:
            return Order(side=+1, size_quote=size_quote)
        if state["bar_index"] == 1 and state["position_side"] == +1:
            return Order(side=-1, size_quote=state["position_size_quote"])
        return None

    result = _engine().run(bars, strat)
    assert result.total_return_pct > Decimal("0")
    assert result.n_trades == 1
    trade = result.trades[0]
    gross_pnl = size_quote * (trade.exit_price - trade.entry_price) / trade.entry_price
    assert trade.pnl < gross_pnl  # fees reduce PnL


# [T4] Short, -10% price → PnL positive minus costs
def test_short_with_10pct_price_decrease_pnl_positive_minus_costs():
    bars = [
        _bar(0, o="100", c="100"),
        _bar(1, o="100", c="90"),   # entry at open=100 (short)
        _bar(2, o="90",  c="90"),   # close at open=90
    ]
    size_quote = Decimal("5000")

    def strat(state, bar):
        if state["bar_index"] == 0:
            return Order(side=-1, size_quote=size_quote)
        if state["bar_index"] == 1 and state["position_side"] == -1:
            return Order(side=+1, size_quote=state["position_size_quote"])
        return None

    result = _engine().run(bars, strat)
    assert result.total_return_pct > Decimal("0")
    assert result.n_trades == 1
    trade = result.trades[0]
    gross_pnl = size_quote * (trade.entry_price - trade.exit_price) / trade.entry_price
    assert trade.pnl < gross_pnl


# [T5] No look-ahead: entry_price == bar N+1 open (not bar N close)
def test_no_look_ahead_bias():
    bars = [_bar(i, o=str(100 + i), c=str(100 + i)) for i in range(8)]
    trigger_bar_idx = 5
    entry_price_seen = [None]

    def strat(state, bar):
        if state["bar_index"] == trigger_bar_idx and state["position_side"] == 0:
            return Order(side=+1, size_quote=Decimal("1000"))
        return None

    result = _engine().run(bars, strat)
    assert result.n_trades >= 1
    trade = result.trades[0]
    # bar5 close triggers order; it must execute at bar6 open = 100+6 = 106
    expected_entry = Decimal(str(100 + trigger_bar_idx + 1))
    assert trade.entry_price == expected_entry, (
        f"Expected entry at bar {trigger_bar_idx+1} open={expected_entry}, got {trade.entry_price}"
    )


# [T6] Funding reduces cash for long with positive rate
def test_funding_applied_to_open_long_reduces_cash_on_positive_rate():
    bars = [_bar(i) for i in range(4)]
    size_quote = Decimal("5000")

    # Funding time falls between bar1.close_time and bar2.open_time
    bar1_close = bars[1].close_time
    bar2_open = bars[2].open_time
    ft = bar1_close + (bar2_open - bar1_close) / 2

    fundings = {
        ft: [FundingEvent(funding_time=ft, funding_rate=Decimal("0.0001"))]
    }

    cash_after_funding = [None]

    def strat(state, bar):
        if state["bar_index"] == 0:
            return Order(side=+1, size_quote=size_quote)
        if state["bar_index"] == 2:
            cash_after_funding[0] = state["cash"]
        return None

    result = _engine().run(bars, strat, fundings)
    # After funding payment (long, positive rate) cash should decrease
    initial_cash = Decimal("10000")
    fee_entry = size_quote * Decimal("4") / Decimal("10000")
    cash_before_funding = initial_cash - fee_entry
    assert cash_after_funding[0] is not None
    assert cash_after_funding[0] < cash_before_funding


# [T7] equity_curve length == len(bars)
def test_equity_curve_length_equals_bars_length():
    for n in [1, 5, 100]:
        bars = [_bar(i) for i in range(n)]
        result = _engine().run(bars, lambda s, b: None)
        assert len(result.equity_curve) == n


# [T8] Open position auto-closed at end
def test_position_auto_closed_at_end():
    bars = [_bar(i) for i in range(5)]

    def strat(state, bar):
        if state["bar_index"] == 0 and state["position_side"] == 0:
            return Order(side=+1, size_quote=Decimal("1000"))
        return None  # never close explicitly

    result = _engine().run(bars, strat)
    assert result.n_trades >= 1
    # All trades should have exit_price set
    for t in result.trades:
        assert t.exit_price is not None
        assert t.exit_time is not None


# [T9] Same seed + same data → identical result
def test_random_seed_deterministic():
    from tradingai.backtest.baselines import make_random_strategy
    bars = [_bar(i, o=str(100 + i % 10), c=str(100 + (i + 3) % 10)) for i in range(200)]
    eng = BacktestEngine(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(),
        slippage_model=SlippageModel(base_bps=Decimal("1"), impact_coefficient=Decimal("0")),
    )
    r1 = eng.run(bars, make_random_strategy(42))
    r2 = eng.run(bars, make_random_strategy(42))
    assert r1.total_return_pct == r2.total_return_pct


# [T10] max_drawdown_pct <= 0 always
def test_max_drawdown_negative_or_zero():
    from tradingai.backtest.baselines import make_random_strategy
    bars = [_bar(i, o=str(100 + i % 20), c=str(100 + (i + 7) % 20)) for i in range(100)]
    result = _engine().run(bars, make_random_strategy(1))
    assert result.max_drawdown_pct <= Decimal("0")
