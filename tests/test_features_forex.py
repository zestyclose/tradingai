"""Tests for forex feature engineering (Phase 5.3)."""
import numpy as np
import pandas as pd
import pytest

from tradingai.ml.features_forex import WARMUP_BARS, build_forex_features

N_BARS = 1400  # > WARMUP_BARS so we have valid post-warmup features


def _make_bars(n: int = N_BARS, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=n, freq="h", tz="UTC")
    base = 1.0800 + rng.normal(0, 0.00015, n).cumsum()
    spread = 0.00020
    df = pd.DataFrame(
        {
            "open":      base + rng.uniform(-0.00010, 0.00010, n),
            "high":      base + abs(rng.normal(0, 0.00030, n)),
            "low":       base - abs(rng.normal(0, 0.00030, n)),
            "close":     base,
            "bid_close": base - spread / 2,
            "ask_close": base + spread / 2,
            "volume":    rng.integers(500, 15000, n).astype(float),
        },
        index=idx,
    )
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"]  = df[["low",  "open", "close"]].min(axis=1)
    return df


@pytest.fixture(scope="module")
def bars():
    return _make_bars()


@pytest.fixture(scope="module")
def feats(bars):
    return build_forex_features(bars, bars, "EUR_USD", interest_rate_diff_pct=1.5)


# ── Basic shape and content ────────────────────────────────────────────────

def test_feature_matrix_has_rows(feats, bars):
    assert len(feats) == len(bars)


def test_feature_matrix_has_many_columns(feats):
    assert feats.shape[1] >= 100


def test_returns_from_crypto_reused(feats):
    assert "ret_1" in feats.columns
    assert "ret_24" in feats.columns


def test_spread_features_present(feats):
    assert "spread_bps" in feats.columns
    assert "spread_z20" in feats.columns
    assert "spread_rel_5" in feats.columns


def test_session_features_present(feats):
    for col in ["is_tokyo", "is_london", "is_newyork", "overlap_lo", "overlap_tl"]:
        assert col in feats.columns


def test_weekend_gap_features_present(feats):
    assert "is_first_after_weekend" in feats.columns
    assert "weekend_gap_pips" in feats.columns


def test_carry_features_present(feats):
    assert "carry_diff_pct" in feats.columns
    assert "carry_positive" in feats.columns


def test_calendar_features_present(feats):
    assert "hour_sin" in feats.columns
    assert "dow_cos" in feats.columns


# ── No-lookahead property ─────────────────────────────────────────────────

def test_no_lookahead_modifying_bar_t(bars):
    feats_orig = build_forex_features(bars, bars, "EUR_USD")
    t = WARMUP_BARS + 50
    bars_mod = bars.copy()
    bars_mod.loc[bars_mod.index[t], "close"] *= 2.0
    feats_mod = build_forex_features(bars_mod, bars_mod, "EUR_USD")
    # Feature at t must not change
    pd.testing.assert_series_equal(
        feats_orig.iloc[t], feats_mod.iloc[t], check_names=False
    )
    # Feature at t+1 must change
    assert feats_orig["ret_1"].iloc[t + 1] != pytest.approx(feats_mod["ret_1"].iloc[t + 1])


# ── Spread features sanity ────────────────────────────────────────────────

def test_spread_bps_positive_post_warmup(feats):
    post = feats["spread_bps"].iloc[WARMUP_BARS:]
    valid = post.dropna()
    assert (valid > 0).all()


def test_spread_bps_reasonable_magnitude(feats):
    post = feats["spread_bps"].dropna().iloc[WARMUP_BARS:]
    # EUR/USD spread should be in range 1–50 bps
    assert post.median() < 50.0
    assert post.median() > 0.5


# ── Session features sanity ───────────────────────────────────────────────

def test_session_flags_binary(feats):
    for col in ["is_tokyo", "is_london", "is_newyork"]:
        unique_vals = feats[col].dropna().unique()
        assert set(unique_vals).issubset({0.0, 1.0})


def test_london_session_active_daytime_utc(feats):
    # 09:00 UTC bar should be in London session
    london_bars = feats.loc[feats.index.hour == 9, "is_london"]
    assert (london_bars == 1.0).all()


def test_newyork_session_active_afternoon_utc(feats):
    # 15:00 UTC bar should be in New York session
    ny_bars = feats.loc[feats.index.hour == 15, "is_newyork"]
    assert (ny_bars == 1.0).all()


# ── Carry features ────────────────────────────────────────────────────────

def test_carry_diff_constant(feats):
    post = feats["carry_diff_pct"].dropna()
    assert (post == 1.5).all()


def test_carry_positive_flag_when_positive(feats):
    post = feats["carry_positive"].dropna()
    assert (post == 1.0).all()


def test_carry_negative_flag_when_negative(bars):
    feats_neg = build_forex_features(bars, bars, "EUR_USD", interest_rate_diff_pct=-0.5)
    post = feats_neg["carry_positive"].dropna()
    assert (post == 0.0).all()
