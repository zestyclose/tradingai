"""Tests for tradingai.ml.targets — regression and directional target generation."""
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from tradingai.ml.targets import make_directional_target, make_regression_target

HORIZON = 4


def _make_bars(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    prices = 1000.0 + np.cumsum(rng.standard_normal(n))
    prices = np.maximum(prices, 1.0)
    idx = pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"close": prices}, index=idx)


@pytest.fixture(scope="module")
def bars():
    return _make_bars(200)


# ── Regression target ──────────────────────────────────────────────────────

def test_regression_target_length(bars):
    t = make_regression_target(bars, HORIZON)
    assert len(t) == len(bars)


def test_regression_target_index_matches_bars(bars):
    t = make_regression_target(bars, HORIZON)
    assert t.index.equals(bars.index)


def test_regression_target_last_horizon_bars_are_nan(bars):
    t = make_regression_target(bars, HORIZON)
    assert t.iloc[-HORIZON:].isna().all()


def test_regression_target_cost_subtracted(bars):
    cost_bps = Decimal("12")
    cost_float = float(cost_bps) / 10_000.0
    t = make_regression_target(bars, HORIZON, cost_bps)
    idx = 10
    raw = np.log(bars["close"].iloc[idx + HORIZON] / bars["close"].iloc[idx])
    assert abs(t.iloc[idx] - (raw - cost_float)) < 1e-12


def test_regression_zero_vs_nonzero_cost_differ_by_cost(bars):
    cost_bps = Decimal("12")
    t0 = make_regression_target(bars, HORIZON, Decimal("0"))
    t12 = make_regression_target(bars, HORIZON, cost_bps)
    diff = (t0 - t12).dropna()
    np.testing.assert_allclose(diff.values, float(cost_bps) / 10_000.0, atol=1e-12)


# ── Directional target ─────────────────────────────────────────────────────

def test_directional_target_length(bars):
    t = make_directional_target(bars, HORIZON)
    assert len(t) == len(bars)


def test_directional_target_index_matches_bars(bars):
    t = make_directional_target(bars, HORIZON)
    assert t.index.equals(bars.index)


def test_directional_target_only_valid_values(bars):
    t = make_directional_target(bars, HORIZON)
    valid = {-1.0, 0.0, 1.0}
    got = set(t.dropna().unique())
    assert got.issubset(valid), f"Unexpected values: {got - valid}"


def test_directional_target_last_horizon_zero(bars):
    # np.where on NaN comparisons returns False, so last horizon bars become 0.0
    t = make_directional_target(bars, HORIZON)
    assert (t.iloc[-HORIZON:] == 0.0).all()
