"""Walk-forward validator — rolling train/test windows, no peeking."""
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from tradingai.backtest.engine import BacktestEngine, BacktestResult, Bar


@dataclass
class WalkForwardWindow:
    window_id: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    best_params: object          # concrete StrategyParams subclass
    train_sharpe: Optional[float]
    test_result: BacktestResult


def make_windows(
    bars: list[Bar],
    train_days: int,
    test_days: int,
    interval_minutes: int = 1,
) -> list[tuple[list[Bar], list[Bar]]]:
    """
    Split bars into (train, test) pairs using rolling windows.

    Rolling step = test_days (no test-test overlap).
    train_end == test_start (no gap, no overlap).
    """
    train_len = train_days * 24 * 60 // interval_minutes
    test_len = test_days * 24 * 60 // interval_minutes
    window_len = train_len + test_len

    windows: list[tuple[list[Bar], list[Bar]]] = []
    offset = 0
    while offset + window_len <= len(bars):
        train_bars = bars[offset : offset + train_len]
        test_bars = bars[offset + train_len : offset + window_len]
        windows.append((train_bars, test_bars))
        offset += test_len

    return windows


def _filter_fundings(
    fundings_by_time: dict,
    start: datetime,
    end: datetime,
) -> dict:
    return {
        ft: fevents
        for ft, fevents in fundings_by_time.items()
        if start <= ft <= end
    }


def walk_forward(
    bars: list[Bar],
    fundings_by_time: dict,
    param_combinations: list,
    strategy_factory: Callable,
    engine: BacktestEngine,
    train_days: int,
    test_days: int,
    interval_minutes: int = 1,
) -> list[WalkForwardWindow]:
    """
    For each rolling window:
      1. Run every param combination on train bars; pick the one with highest Sharpe.
      2. Apply best params ONCE to test bars (unseen).
      3. Record WalkForwardWindow.

    param_combinations: list of StrategyParams objects.
    strategy_factory: callable(params) -> strategy callable.
    """
    windows_data = make_windows(bars, train_days, test_days, interval_minutes)
    results: list[WalkForwardWindow] = []

    for wid, (train_bars, test_bars) in enumerate(windows_data):
        train_start = train_bars[0].open_time
        train_end = train_bars[-1].close_time
        test_start = test_bars[0].open_time
        test_end = test_bars[-1].close_time

        train_fundings = _filter_fundings(fundings_by_time, train_start, train_end)
        test_fundings = _filter_fundings(fundings_by_time, test_start, test_end)

        # --- select best params on training ---
        best_params = param_combinations[0]
        best_train_sharpe: Optional[float] = None

        for params in param_combinations:
            strat = strategy_factory(params)
            res = engine.run(train_bars, strat, train_fundings)
            s = res.sharpe if res.sharpe is not None else float("-inf")
            if best_train_sharpe is None or s > best_train_sharpe:
                best_train_sharpe = res.sharpe
                best_params = params

        # --- apply once to unseen test ---
        test_strat = strategy_factory(best_params)
        test_result = engine.run(test_bars, test_strat, test_fundings)

        results.append(WalkForwardWindow(
            window_id=wid,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            best_params=best_params,
            train_sharpe=best_train_sharpe,
            test_result=test_result,
        ))

    return results
