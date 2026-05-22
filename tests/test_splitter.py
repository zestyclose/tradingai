"""Tests for tradingai.ml.splitter — purged walk-forward splits with embargo."""
import numpy as np
import pandas as pd
import pytest

from tradingai.ml.splitter import PurgedSplit, make_purged_walkforward_splits

EMBARGO = 8
TRAIN_DAYS = 180
VAL_DAYS = 30
TEST_DAYS = 30
STEP_DAYS = 30
N_BARS = 8000  # enough for 4+ splits (each needs 5776 bars, step=720)


@pytest.fixture(scope="module")
def timestamps():
    return pd.date_range("2020-01-01", periods=N_BARS, freq="1h", tz="UTC")


@pytest.fixture(scope="module")
def splits(timestamps):
    return make_purged_walkforward_splits(
        timestamps=timestamps,
        train_days=TRAIN_DAYS,
        val_days=VAL_DAYS,
        test_days=TEST_DAYS,
        step_days=STEP_DAYS,
        embargo_bars=EMBARGO,
    )


def test_returns_list(splits):
    assert isinstance(splits, list)


def test_at_least_one_split(splits):
    assert len(splits) >= 1


def test_split_id_sequential(splits):
    ids = [s.split_id for s in splits]
    assert ids == list(range(len(splits)))


def test_no_train_val_overlap(splits):
    for s in splits:
        overlap = np.intersect1d(s.train_idx, s.val_idx)
        assert len(overlap) == 0, f"split {s.split_id}: train/val overlap {len(overlap)} bars"


def test_no_train_test_overlap(splits):
    for s in splits:
        overlap = np.intersect1d(s.train_idx, s.test_idx)
        assert len(overlap) == 0, f"split {s.split_id}: train/test overlap {len(overlap)} bars"


def test_no_val_test_overlap(splits):
    for s in splits:
        overlap = np.intersect1d(s.val_idx, s.test_idx)
        assert len(overlap) == 0, f"split {s.split_id}: val/test overlap {len(overlap)} bars"


def test_embargo_train_to_val(splits):
    for s in splits:
        gap = s.val_idx[0] - s.train_idx[-1]
        assert gap >= EMBARGO, f"split {s.split_id}: train->val gap={gap} < {EMBARGO}"


def test_embargo_val_to_test(splits):
    for s in splits:
        gap = s.test_idx[0] - s.val_idx[-1]
        assert gap >= EMBARGO, f"split {s.split_id}: val->test gap={gap} < {EMBARGO}"


def test_indices_in_bounds(splits):
    for s in splits:
        assert s.train_idx.min() >= 0
        assert s.test_idx.max() < N_BARS


def test_split_periods_match_timestamps(splits, timestamps):
    for s in splits:
        assert s.train_period[0] == timestamps[s.train_idx[0]]
        assert s.train_period[1] == timestamps[s.train_idx[-1]]
        assert s.test_period[0] == timestamps[s.test_idx[0]]
        assert s.test_period[1] == timestamps[s.test_idx[-1]]


def test_empty_when_dataset_too_short():
    ts = pd.date_range("2020-01-01", periods=100, freq="1h", tz="UTC")
    result = make_purged_walkforward_splits(ts, TRAIN_DAYS, VAL_DAYS, TEST_DAYS, STEP_DAYS, EMBARGO)
    assert result == []


def test_train_length_correct(splits):
    bars_per_day = 24
    expected_len = TRAIN_DAYS * bars_per_day
    for s in splits:
        assert len(s.train_idx) == expected_len


def test_test_length_correct(splits):
    bars_per_day = 24
    expected_len = TEST_DAYS * bars_per_day
    for s in splits:
        assert len(s.test_idx) == expected_len
