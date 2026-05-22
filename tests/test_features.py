"""Tests for tradingai.ml.features — no-lookahead, warmup, finiteness, calendar encoding."""
import numpy as np
import pandas as pd
import pytest

from tradingai.ml.features import WARMUP_BARS, build_features

N_TEST = 900


def _make_bars(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 1000.0 + np.cumsum(rng.standard_normal(n) * 10.0)
    prices = np.maximum(prices, 10.0)
    highs = prices * (1.0 + rng.uniform(0.001, 0.01, n))
    lows = prices * (1.0 - rng.uniform(0.001, 0.01, n))
    opens = np.maximum(prices * (1.0 + rng.standard_normal(n) * 0.003), 1.0)
    volumes = rng.uniform(100.0, 1000.0, n)
    idx = pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": prices,
            "volume": volumes,
            "quote_volume": volumes * prices,
        },
        index=idx,
    )


def _make_funding(n_bars: int, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_events = n_bars // 8 + 1
    idx = pd.date_range("2020-01-01", periods=n_events, freq="8h", tz="UTC")
    return pd.DataFrame({"funding_rate": rng.standard_normal(n_events) * 0.0001}, index=idx)


@pytest.fixture(scope="module")
def sample_data():
    bars = _make_bars(N_TEST)
    cross = _make_bars(N_TEST, seed=99)
    funding = _make_funding(N_TEST)
    feats = build_features(bars, cross, funding)
    return feats, bars, cross, funding


def test_output_is_dataframe(sample_data):
    feats, _, _, _ = sample_data
    assert isinstance(feats, pd.DataFrame)


def test_feature_count(sample_data):
    feats, _, _, _ = sample_data
    assert feats.shape[1] >= 100, f"Only {feats.shape[1]} columns — expected 100+"


def test_index_matches_bars(sample_data):
    feats, bars, _, _ = sample_data
    assert feats.index.equals(bars.index)


def test_warmup_rows_have_nans(sample_data):
    feats, _, _, _ = sample_data
    warmup_block = feats.iloc[: WARMUP_BARS - 1]
    assert warmup_block.isnull().any().any(), "Expected NaN in warmup rows"


def test_no_nans_after_warmup(sample_data):
    feats, _, _, _ = sample_data
    post = feats.iloc[WARMUP_BARS:]
    cols_with_nan = list(post.columns[post.isnull().any()])
    assert cols_with_nan == [], f"NaN after warmup in: {cols_with_nan[:5]}"


def test_all_features_finite_after_warmup(sample_data):
    feats, _, _, _ = sample_data
    post = feats.iloc[WARMUP_BARS:].values
    assert np.isfinite(post).all(), "inf/-inf found in features after warmup"


def test_calendar_hour_sin_cos_unit_circle(sample_data):
    feats, _, _, _ = sample_data
    r2 = feats["hour_sin"] ** 2 + feats["hour_cos"] ** 2
    np.testing.assert_allclose(r2.values, 1.0, atol=1e-10)


def test_calendar_dow_sin_cos_unit_circle(sample_data):
    feats, _, _, _ = sample_data
    r2 = feats["dow_sin"] ** 2 + feats["dow_cos"] ** 2
    np.testing.assert_allclose(r2.values, 1.0, atol=1e-10)


def test_is_weekend_binary(sample_data):
    feats, _, _, _ = sample_data
    unique_vals = set(feats["is_weekend"].dropna().unique())
    assert unique_vals.issubset({0.0, 1.0})


def test_ret1_no_lookahead(sample_data):
    """ret_1[t] must equal log(close[t-1] / close[t-2])."""
    feats, bars, _, _ = sample_data
    t = WARMUP_BARS + 20
    expected = np.log(bars["close"].iloc[t - 1] / bars["close"].iloc[t - 2])
    assert abs(feats["ret_1"].iloc[t] - expected) < 1e-10


def test_ret1_sign_matches_ret1(sample_data):
    feats, _, _, _ = sample_data
    post = feats.iloc[WARMUP_BARS:]
    np.testing.assert_array_equal(
        post["ret_1_sign"].values,
        np.sign(post["ret_1"].values),
    )


def test_vol_ratio_positive_after_warmup(sample_data):
    feats, _, _, _ = sample_data
    post = feats.iloc[WARMUP_BARS:]
    assert (post["vol_ratio_24"] > 0).all()


def test_no_lookahead_modifying_bar_t(sample_data):
    """Changing close at bar t must leave features at t unchanged but change features at t+1."""
    _, bars, cross, funding = sample_data
    t = WARMUP_BARS + 50

    feats_orig = build_features(bars, cross, funding)

    bars_mod = bars.copy()
    bars_mod.loc[bars_mod.index[t], "close"] *= 2.0
    feats_mod = build_features(bars_mod, cross, funding)

    # Features at t must not change (they use close[t-1] and earlier)
    pd.testing.assert_series_equal(
        feats_orig.iloc[t],
        feats_mod.iloc[t],
        check_names=False,
    )

    # Features at t+1 must change (ret_1 uses close[t] via sc shift)
    assert not feats_orig["ret_1"].iloc[t + 1] == pytest.approx(
        feats_mod["ret_1"].iloc[t + 1]
    )
