"""Tests for walk-forward validator."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

import pytest

from tradingai.backtest.engine import Bar, BacktestEngine, Order
from tradingai.evaluation.walkforward import make_windows, walk_forward, WalkForwardWindow
from tradingai.strategy.donchian import DonchianBreakoutStrategy, DonchianParams

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _make_bars(n: int, interval_minutes: int = 1) -> list[Bar]:
    bars = []
    for i in range(n):
        t = T0 + timedelta(minutes=i * interval_minutes)
        bars.append(Bar(
            open_time=t,
            close_time=t + timedelta(seconds=interval_minutes * 60 - 1),
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100"),
            volume=Decimal("1000"),
            quote_volume=Decimal("100000"),
        ))
    return bars


def _no_action_strategy(state, bar):
    return None


# [W1] make_windows: correct train/test sizes
def test_make_windows_sizes():
    # 3 days at 1m → 4320 bars; train=1d=1440, test=1d=1440 → 1 window (1440+1440=2880 <=3*1440=4320)
    bars = _make_bars(3 * 1440)
    windows = make_windows(bars, train_days=1, test_days=1, interval_minutes=1)
    assert len(windows) >= 1
    train, test = windows[0]
    assert len(train) == 1440
    assert len(test) == 1440


# [W2] make_windows: no gap between train and test
def test_make_windows_no_gap():
    bars = _make_bars(3 * 1440)
    windows = make_windows(bars, train_days=1, test_days=1, interval_minutes=1)
    for train, test in windows:
        # last bar of train immediately before first bar of test
        gap = test[0].open_time - train[-1].close_time
        assert gap == timedelta(seconds=1), f"gap={gap}"


# [W3] make_windows: test windows are non-overlapping
def test_make_windows_no_test_overlap():
    bars = _make_bars(5 * 1440)
    windows = make_windows(bars, train_days=2, test_days=1, interval_minutes=1)
    for i in range(len(windows) - 1):
        _, test_a = windows[i]
        _, test_b = windows[i + 1]
        # test_b must start after test_a ends
        assert test_b[0].open_time > test_a[-1].close_time


# [W4] make_windows: rolling step equals test_days
def test_make_windows_rolling_step():
    bars = _make_bars(5 * 1440)
    windows = make_windows(bars, train_days=2, test_days=1, interval_minutes=1)
    for i in range(len(windows) - 1):
        train_a, _ = windows[i]
        train_b, _ = windows[i + 1]
        step = train_b[0].open_time - train_a[0].open_time
        assert step == timedelta(days=1)


# [W5] walk_forward returns one WalkForwardWindow per window
def test_walk_forward_window_count():
    bars = _make_bars(3 * 1440)
    params = DonchianParams(
        entry_lookback=5, exit_lookback=3, atr_lookback=5,
        atr_min_pct=Decimal("0"), position_size_pct=Decimal("0.10"),
    )
    engine = BacktestEngine(initial_cash=Decimal("10000"))

    windows = walk_forward(
        bars=bars,
        fundings_by_time={},
        param_combinations=[params],
        strategy_factory=lambda p: DonchianBreakoutStrategy(p),
        engine=engine,
        train_days=1,
        test_days=1,
    )
    expected = len(make_windows(bars, train_days=1, test_days=1))
    assert len(windows) == expected


# [W6] walk_forward: best_params is from the provided combinations
def test_walk_forward_best_params_in_grid():
    bars = _make_bars(3 * 1440)
    p1 = DonchianParams(entry_lookback=5, exit_lookback=3, atr_lookback=5,
                        atr_min_pct=Decimal("0"), position_size_pct=Decimal("0.10"))
    p2 = DonchianParams(entry_lookback=10, exit_lookback=5, atr_lookback=5,
                        atr_min_pct=Decimal("0"), position_size_pct=Decimal("0.10"))
    engine = BacktestEngine(initial_cash=Decimal("10000"))

    windows = walk_forward(
        bars=bars,
        fundings_by_time={},
        param_combinations=[p1, p2],
        strategy_factory=lambda p: DonchianBreakoutStrategy(p),
        engine=engine,
        train_days=1,
        test_days=1,
    )
    for w in windows:
        assert w.best_params in (p1, p2)


# [W7] walk_forward: test windows cover disjoint time ranges
def test_walk_forward_test_windows_disjoint():
    bars = _make_bars(4 * 1440)
    params = DonchianParams(entry_lookback=5, exit_lookback=3, atr_lookback=5,
                            atr_min_pct=Decimal("0"), position_size_pct=Decimal("0.10"))
    engine = BacktestEngine(initial_cash=Decimal("10000"))

    windows = walk_forward(
        bars=bars,
        fundings_by_time={},
        param_combinations=[params],
        strategy_factory=lambda p: DonchianBreakoutStrategy(p),
        engine=engine,
        train_days=2,
        test_days=1,
    )
    for i in range(len(windows) - 1):
        assert windows[i + 1].test_start > windows[i].test_end


# [W8] walk_forward: no peeking — changing test bars doesn't affect param selection
def test_walk_forward_param_selection_uses_train_only():
    """
    If param selection used test bars, swapping test bars would change
    which param is chosen. This test verifies it doesn't.
    """
    train_bars = _make_bars(1440)
    # Two different test bars; train bars are identical
    test_bars_a = _make_bars(1440)
    test_bars_b = [Bar(
        open_time=b.open_time + timedelta(days=10),
        close_time=b.close_time + timedelta(days=10),
        open=Decimal("200"), high=Decimal("210"), low=Decimal("190"),
        close=Decimal("200"), volume=b.volume, quote_volume=b.quote_volume,
    ) for b in test_bars_a]

    p1 = DonchianParams(entry_lookback=5, exit_lookback=3, atr_lookback=5,
                        atr_min_pct=Decimal("0"), position_size_pct=Decimal("0.10"))
    p2 = DonchianParams(entry_lookback=10, exit_lookback=5, atr_lookback=5,
                        atr_min_pct=Decimal("0"), position_size_pct=Decimal("0.10"))
    engine = BacktestEngine(initial_cash=Decimal("10000"))

    # Run walk_forward with same train but different test: best_params must be identical
    wa = walk_forward(
        bars=train_bars + test_bars_a,
        fundings_by_time={},
        param_combinations=[p1, p2],
        strategy_factory=lambda p: DonchianBreakoutStrategy(p),
        engine=engine,
        train_days=1,
        test_days=1,
    )
    wb = walk_forward(
        bars=train_bars + test_bars_b,
        fundings_by_time={},
        param_combinations=[p1, p2],
        strategy_factory=lambda p: DonchianBreakoutStrategy(p),
        engine=engine,
        train_days=1,
        test_days=1,
    )
    assert len(wa) == 1 and len(wb) == 1
    assert wa[0].best_params is wb[0].best_params
