"""
Forex feature engineering for ML pipeline.

All features at index t use ONLY data from bars 0..t-1 (no look-ahead),
enforced via shift(1) on raw OHLCV before any aggregation.

Reuses private helpers from features.py (returns, vol, technical indicators,
regime, calendar). Adds forex-specific families: spread, sessions, weekend
gap, carry proxy.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tradingai.ml.features import (
    WARMUP_BARS,
    _adx,
    _atr,
    _bollinger_pos,
    _cci,
    _crossasset_features,
    _macd,
    _regime_features,
    _returns_features,
    _rsi,
    _stoch,
    _volatility_features,
    _williams_r,
)

# Pip sizes per instrument (4-decimal pairs 0.0001, JPY pairs 0.01)
_PIP_SIZES: dict[str, float] = {
    "EUR_USD": 0.0001,
    "GBP_USD": 0.0001,
    "USD_JPY": 0.01,
    "USD_CHF": 0.0001,
    "AUD_USD": 0.0001,
    "EUR_GBP": 0.0001,
    "EUR_JPY": 0.01,
}
_DEFAULT_PIP = 0.0001


def _pip_size(instrument: str) -> float:
    return _PIP_SIZES.get(instrument, _DEFAULT_PIP)


def _spread_features(
    bid_close_s: pd.Series, ask_close_s: pd.Series, mid_close_s: pd.Series
) -> pd.DataFrame:
    """Spread features from pre-shifted bid/ask/mid close series."""
    feats: dict[str, pd.Series] = {}
    spread_raw = ask_close_s - bid_close_s
    spread_bps  = spread_raw / mid_close_s.replace(0.0, np.nan) * 10_000.0

    feats["spread_bps"]   = spread_bps
    feats["spread_z20"]   = (
        (spread_bps - spread_bps.rolling(20).mean())
        / spread_bps.rolling(20).std().replace(0.0, np.nan)
    )
    feats["spread_rel_5"] = spread_bps / spread_bps.rolling(5).mean().replace(0.0, np.nan)
    feats["ba_asym"]      = (mid_close_s - bid_close_s) / spread_raw.replace(0.0, np.nan) - 0.5

    return pd.DataFrame(feats, index=bid_close_s.index)


def _session_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Binary forex session indicators."""
    idx = index.tz_convert("UTC")
    h = idx.hour

    is_tokyo   = pd.Series(((h >= 22) | (h < 9)).astype(float),   index=index)
    is_london  = pd.Series(((h >= 7)  & (h < 16)).astype(float),  index=index)
    is_newyork = pd.Series(((h >= 12) & (h < 21)).astype(float),  index=index)

    feats = {
        "is_tokyo":    is_tokyo,
        "is_london":   is_london,
        "is_newyork":  is_newyork,
        "overlap_lo":  is_london * is_newyork,   # 12:00-16:00 UTC
        "overlap_tl":  is_tokyo  * is_london,    # 07:00-09:00 UTC
    }
    return pd.DataFrame(feats, index=index)


def _weekend_gap_features(
    bars_df: pd.DataFrame,
    so: pd.Series,   # bars_df["open"].shift(1)  — bar t-1's open
    sc2: pd.Series,  # bars_df["close"].shift(2) — bar t-2's close
    instrument: str,
) -> pd.DataFrame:
    """Detect first bar after weekend and measure gap in pips.

    Timestamp-based flag uses bar t's time (calendar, no price lookahead).
    Gap price uses shifted open/close so feature[t] only uses bar t-1 data.
    """
    idx = bars_df.index.tz_convert("UTC")
    pip = _pip_size(instrument)

    wd = pd.Series(idx.weekday, index=bars_df.index)
    h  = pd.Series(idx.hour,    index=bars_df.index)

    # Flag: is current bar the first after weekend (Sunday 22:00 or Monday early)?
    is_first = (((wd == 6) & (h == 22)) | ((wd == 0) & (h < 2))).astype(float)

    # Gap: bar t-1's open vs bar t-2's close (shifted prices, no lookahead)
    gap_raw  = so - sc2
    gap_pips = (gap_raw / pip).where(is_first.shift(1).fillna(0).astype(bool), other=0.0)

    feats = {
        "is_first_after_weekend": is_first,
        "weekend_gap_pips":       gap_pips,
    }
    return pd.DataFrame(feats, index=bars_df.index)


def _carry_features(index: pd.DatetimeIndex, rate_diff_pct: float) -> pd.DataFrame:
    """Constant carry proxy (base CCY rate − quote CCY rate, annualised %)."""
    feats = {
        "carry_diff_pct": pd.Series(rate_diff_pct,           index=index, dtype=float),
        "carry_positive": pd.Series(float(rate_diff_pct > 0), index=index, dtype=float),
    }
    return pd.DataFrame(feats, index=index)


def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    idx  = index.tz_convert("UTC")
    hour = idx.hour.astype(float)
    dow  = idx.dayofweek.astype(float)
    feats = {
        "hour_sin": np.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos": np.cos(2.0 * math.pi * hour / 24.0),
        "dow_sin":  np.sin(2.0 * math.pi * dow  / 7.0),
        "dow_cos":  np.cos(2.0 * math.pi * dow  / 7.0),
    }
    return pd.DataFrame(feats, index=index)


def _technical_features_forex(
    so: pd.Series, sh: pd.Series, sl: pd.Series,
    sc: pd.Series, sv: pd.Series,
) -> pd.DataFrame:
    """Technical indicators on mid prices + tick-volume features."""
    feats: dict[str, pd.Series] = {}
    prev_sc = sc.shift(1)

    for n in [14, 50]:
        feats[f"rsi_{n}"] = _rsi(sc, n)
    feats["rsi_div"]   = feats["rsi_14"] - feats["rsi_50"]
    feats["rsi_14_ob"] = (feats["rsi_14"] > 70).astype(float)
    feats["rsi_14_os"] = (feats["rsi_14"] < 30).astype(float)

    for n in [14, 50]:
        atr_s = _atr(sh, sl, prev_sc, n)
        feats[f"atr_{n}_abs"] = atr_s
        feats[f"atr_{n}_pct"] = atr_s / sc.replace(0.0, np.nan)

    feats["adx_14"] = _adx(sh, sl, prev_sc, 14)

    for n in [14, 50]:
        k, d = _stoch(sh, sl, sc, n)
        feats[f"stoch_k_{n}"] = k
        feats[f"stoch_d_{n}"] = d
        feats[f"stoch_os_{n}"] = (k < 20).astype(float)
        feats[f"stoch_ob_{n}"] = (k > 80).astype(float)

    feats["willr_14"] = _williams_r(sh, sl, sc, 14)

    for n in [14, 50]:
        feats[f"roc_{n}"] = sc.pct_change(n) * 100.0

    for n in [20, 50]:
        feats[f"cci_{n}"] = _cci(sh, sl, sc, n)

    ml, ms, mh = _macd(sc)
    feats["macd_line"]   = ml
    feats["macd_signal"] = ms
    feats["macd_hist"]   = mh

    for n in [20, 50, 200]:
        pos, bw, pctb = _bollinger_pos(sc, n)
        feats[f"boll_pos_{n}"] = pos
        feats[f"boll_bw_{n}"]  = bw
        feats[f"boll_pctb_{n}"] = pctb

    for n in [20, 50, 100, 200]:
        sma = sc.rolling(n).mean()
        feats[f"sma_dist_{n}"] = (sc - sma) / sma.replace(0.0, np.nan)

    for n in [12, 26, 50, 100, 200]:
        feats[f"ema_dist_{n}"] = (sc / sc.ewm(span=n, adjust=False).mean()) - 1.0

    ema12  = sc.ewm(span=12,  adjust=False).mean()
    ema26  = sc.ewm(span=26,  adjust=False).mean()
    ema50  = sc.ewm(span=50,  adjust=False).mean()
    ema200 = sc.ewm(span=200, adjust=False).mean()
    feats["ema_12_26_ratio"]  = ema12 / ema26.replace(0.0,  np.nan) - 1.0
    feats["ema_26_50_ratio"]  = ema26 / ema50.replace(0.0,  np.nan) - 1.0
    feats["ema_50_200_ratio"] = ema50 / ema200.replace(0.0, np.nan) - 1.0

    for lb in [24, 168]:
        ch_high = sh.rolling(lb).max()
        ch_low  = sl.rolling(lb).min()
        rng = (ch_high - ch_low).replace(0.0, np.nan)
        feats[f"channel_pos_{lb}"] = (sc - ch_low) / rng
        feats[f"dist_high_{lb}"]   = (ch_high - sc) / sc.replace(0.0, np.nan)
        feats[f"dist_low_{lb}"]    = (sc - ch_low)  / sc.replace(0.0, np.nan)

    hl_range = sh - sl
    feats["range_expansion_24"] = hl_range / hl_range.rolling(24).mean().replace(0.0, np.nan)

    log_c  = np.log(sc.replace(0.0, np.nan))
    ret1_r = log_c - log_c.shift(1)
    rv24   = ret1_r.rolling(24).std()
    feats["trend_strength_12"] = (log_c - log_c.shift(12)).abs() / rv24.replace(0.0, np.nan)
    feats["trend_strength_24"] = (log_c - log_c.shift(24)).abs() / rv24.replace(0.0, np.nan)

    for lb in [24, 72]:
        feats[f"pct_pos_{lb}"] = (ret1_r > 0).rolling(lb).mean()

    # Tick-volume VWAP proxy (no quote volume in forex)
    vwap_24 = (sc * sv).rolling(24).sum() / sv.rolling(24).sum().replace(0.0, np.nan)
    feats["vwap_dev_24"] = (sc - vwap_24) / sc.replace(0.0, np.nan)

    # Microstructure
    body_top = pd.concat([so, sc], axis=1).max(axis=1)
    body_bot = pd.concat([so, sc], axis=1).min(axis=1)
    feats["hl_range_pct"]   = (sh - sl) / sc.replace(0.0, np.nan)
    feats["body_pct"]       = (sc - so)  / so.replace(0.0, np.nan)
    feats["upper_wick_pct"] = (sh - body_top) / sc.replace(0.0, np.nan)
    feats["lower_wick_pct"] = (body_bot - sl)  / sc.replace(0.0, np.nan)
    feats["gap_pct"]        = (so - prev_sc)    / prev_sc.replace(0.0, np.nan)

    # Tick volume features
    for lb in [24, 72, 168]:
        feats[f"vol_ratio_{lb}"] = sv / sv.rolling(lb).mean().replace(0.0, np.nan)
    vol_mean = sv.rolling(24).mean()
    vol_std  = sv.rolling(24).std()
    feats["vol_zscore"] = (sv - vol_mean) / vol_std.replace(0.0, np.nan)
    log_v  = np.log(sv.replace(0.0, np.nan))
    ret_v  = log_v - log_v.shift(1)
    feats["vol_autocorr_24"] = ret_v.rolling(24).corr(ret_v.shift(1))

    return pd.DataFrame(feats, index=sc.index)


def build_forex_features(
    bars_df: pd.DataFrame,
    cross_bars_df: pd.DataFrame,
    instrument: str,
    interest_rate_diff_pct: float = 0.0,
) -> pd.DataFrame:
    """Build forex feature matrix.

    All features at index t use ONLY data up to bar t-1 (shift(1) applied first).
    bars_df must have columns: open, high, low, close (mid prices),
                               bid_close, ask_close, volume.
    cross_bars_df: same structure for a correlated instrument.
    Returns raw (unscaled) DataFrame; NaN during warmup (WARMUP_BARS rows).
    """
    idx = bars_df.index
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC")
        bars_df = bars_df.copy()
        bars_df.index = idx

    # Shift all bar data by 1: feature at t uses bar t-1
    so = bars_df["open"].shift(1)
    sh = bars_df["high"].shift(1)
    sl = bars_df["low"].shift(1)
    sc = bars_df["close"].shift(1)
    sv = bars_df["volume"].shift(1)

    bid_c = bars_df["bid_close"].shift(1)
    ask_c = bars_df["ask_close"].shift(1)
    mid_c = sc  # already shifted
    sc2   = bars_df["close"].shift(2)   # bar t-2's close for weekend gap

    # Cross-asset: align and shift
    cross_idx = cross_bars_df.index
    if cross_idx.tzinfo is None:
        cross_bars_df = cross_bars_df.copy()
        cross_bars_df.index = cross_idx.tz_localize("UTC")
    cross_sc = cross_bars_df["close"].reindex(idx).shift(1)

    log_sc = np.log(sc.replace(0.0, np.nan))
    ret1   = log_sc - log_sc.shift(1)

    vol_df = _volatility_features(ret1)
    rv24   = vol_df["rv_24"]

    parts = [
        _returns_features(sc),
        vol_df,
        _technical_features_forex(so, sh, sl, sc, sv),
        _crossasset_features(sc, cross_sc),
        _spread_features(bid_c, ask_c, mid_c),
        _session_features(idx),
        _weekend_gap_features(bars_df, so, sc2, instrument),
        _carry_features(idx, interest_rate_diff_pct),
        _calendar_features(idx),
        _regime_features(ret1, rv24),
    ]

    result = pd.concat(parts, axis=1)
    result.index = bars_df.index
    return result
