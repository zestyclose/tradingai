"""Purged walk-forward splitter — embargo prevents target leakage between segments."""
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd


@dataclass
class PurgedSplit:
    split_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_period: tuple[datetime, datetime]
    val_period: tuple[datetime, datetime]
    test_period: tuple[datetime, datetime]


def make_purged_walkforward_splits(
    timestamps: pd.DatetimeIndex,
    train_days: int,
    val_days: int,
    test_days: int,
    step_days: int,
    embargo_bars: int,
    interval_hours: int = 1,
) -> list[PurgedSplit]:
    """
    Rolling walk-forward split with embargo (purging):

        [TRAIN] [embargo] [VAL] [embargo] [TEST] → step → next window

    embargo_bars: number of bars to skip between segments to prevent the
    target of the last train/val bar from overlapping with the first val/test bar.
    For target_horizon=4, use embargo_bars >= 4.

    Parameters
    ----------
    timestamps : DatetimeIndex of the full dataset
    train_days : length of training segment in days
    val_days   : length of validation segment in days
    test_days  : length of test segment in days
    step_days  : rolling step between windows
    embargo_bars : bars to skip between train→val and val→test
    interval_hours : bar interval (default 1h)
    """
    bars_per_day = 24 // interval_hours
    train_len = train_days * bars_per_day
    val_len = val_days * bars_per_day
    test_len = test_days * bars_per_day
    step_len = step_days * bars_per_day

    n = len(timestamps)
    total_needed = train_len + embargo_bars + val_len + embargo_bars + test_len

    splits: list[PurgedSplit] = []
    split_id = 0
    start = 0

    while start + total_needed <= n:
        train_end = start + train_len
        val_start = train_end + embargo_bars
        val_end = val_start + val_len
        test_start = val_end + embargo_bars
        test_end = test_start + test_len

        if test_end > n:
            break

        train_idx = np.arange(start, train_end)
        val_idx = np.arange(val_start, val_end)
        test_idx = np.arange(test_start, test_end)

        splits.append(PurgedSplit(
            split_id=split_id,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            train_period=(timestamps[start], timestamps[train_end - 1]),
            val_period=(timestamps[val_start], timestamps[val_end - 1]),
            test_period=(timestamps[test_start], timestamps[test_end - 1]),
        ))

        start += step_len
        split_id += 1

    return splits
