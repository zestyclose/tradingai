"""
Feature engineering for ML pipeline.

All features at index t use ONLY data from bars 0..t-1 (no look-ahead).
Implemented via shift(1) on raw OHLCV before any aggregation.

NOTE: taker_buy_ratio / taker_buy_ratio_ma_24 are omitted — our DB schema
does not store taker_buy_quote (Binance endpoint field not captured).
"""
import math

import numpy as np
import pandas as pd

# ── Constants ──────────────────────────────────────────────────────────────

# Warmup (in bars at 1h): max lookback before any feature is valid.
# vol_regime needs rv_24 (warmup 25) + rolling 720 = 745.
WARMUP_BARS = 745


# ── Private helpers: technical indicators ─────────────────────────────────

def _rsi(series: pd.Series, n: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _atr(high: pd.Series, low: pd.Series, prev_close: pd.Series, n: int) -> pd.Series:
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def _adx(high: pd.Series, low: pd.Series, prev_close: pd.Series, n: int = 14) -> pd.Series:
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / n, adjust=False).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    dm_plus = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    dm_minus = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    dm_plus_s = pd.Series(dm_plus, index=high.index).ewm(alpha=1.0 / n, adjust=False).mean()
    dm_minus_s = pd.Series(dm_minus, index=high.index).ewm(alpha=1.0 / n, adjust=False).mean()

    di_plus = 100.0 * dm_plus_s / atr_s.replace(0.0, np.nan)
    di_minus = 100.0 * dm_minus_s / atr_s.replace(0.0, np.nan)
    di_sum = (di_plus + di_minus).replace(0.0, np.nan)
    dx = 100.0 * (di_plus - di_minus).abs() / di_sum
    return dx.ewm(alpha=1.0 / n, adjust=False).mean()


def _stoch(high: pd.Series, low: pd.Series, close: pd.Series,
           n: int = 14, d_smooth: int = 3) -> tuple[pd.Series, pd.Series]:
    low_n = low.rolling(n).min()
    high_n = high.rolling(n).max()
    k = 100.0 * (close - low_n) / (high_n - low_n).replace(0.0, np.nan)
    d = k.rolling(d_smooth).mean()
    return k, d


def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    high_n = high.rolling(n).max()
    low_n = low.rolling(n).min()
    return -100.0 * (high_n - close) / (high_n - low_n).replace(0.0, np.nan)


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 20) -> pd.Series:
    tp = (high + low + close) / 3.0
    sma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0.0, np.nan))


def _macd(close: pd.Series, fast: int = 12, slow: int = 26,
          signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return line, sig, hist


def _bollinger_pos(close: pd.Series, n: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (position, bandwidth, pct_b)."""
    sma = close.rolling(n).mean()
    std = close.rolling(n).std()
    upper = sma + 2.0 * std
    lower = sma - 2.0 * std
    pos = (close - sma) / (2.0 * std.replace(0.0, np.nan))
    bw = (upper - lower) / sma.replace(0.0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return pos, bw, pct_b


# ── Feature family builders ────────────────────────────────────────────────

def _returns_features(sc: pd.Series) -> pd.DataFrame:
    """Family A + signs."""
    log_c = np.log(sc.replace(0.0, np.nan))
    feats: dict[str, pd.Series] = {}
    for lb in [1, 4, 12, 24, 72, 168]:
        r = log_c - log_c.shift(lb)
        feats[f"ret_{lb}"] = r
        feats[f"ret_{lb}_sign"] = np.sign(r)
    return pd.DataFrame(feats, index=sc.index)


def _volatility_features(ret1: pd.Series) -> pd.DataFrame:
    feats: dict[str, pd.Series] = {}
    for lb in [24, 72, 168, 336]:
        feats[f"rv_{lb}"] = ret1.rolling(lb).std()
    # skewness and kurtosis
    for lb in [24, 72, 168]:
        feats[f"skew_{lb}"] = ret1.rolling(lb).skew()
        feats[f"kurt_{lb}"] = ret1.rolling(lb).kurt()
    # vol ratios
    feats["rv_ratio_24_168"] = feats["rv_24"] / feats["rv_168"].replace(0.0, np.nan)
    feats["rv_ratio_24_336"] = feats["rv_24"] / feats["rv_336"].replace(0.0, np.nan)
    return pd.DataFrame(feats, index=ret1.index)


def _technical_features(sh: pd.Series, sl: pd.Series, sc: pd.Series,
                         sv: pd.Series) -> pd.DataFrame:
    feats: dict[str, pd.Series] = {}
    prev_sc = sc.shift(1)

    # RSI
    for n in [14, 50]:
        feats[f"rsi_{n}"] = _rsi(sc, n)
    feats["rsi_div"] = feats["rsi_14"] - feats["rsi_50"]
    feats["rsi_14_ob"] = (feats["rsi_14"] > 70).astype(float)
    feats["rsi_14_os"] = (feats["rsi_14"] < 30).astype(float)

    # ATR
    for n in [14, 50]:
        atr_s = _atr(sh, sl, prev_sc, n)
        feats[f"atr_{n}_abs"] = atr_s
        feats[f"atr_{n}_pct"] = atr_s / sc.replace(0.0, np.nan)

    # ADX
    feats["adx_14"] = _adx(sh, sl, prev_sc, 14)

    # Stochastic
    for n in [14, 50]:
        k, d = _stoch(sh, sl, sc, n)
        feats[f"stoch_k_{n}"] = k
        feats[f"stoch_d_{n}"] = d
        feats[f"stoch_os_{n}"] = (k < 20).astype(float)
        feats[f"stoch_ob_{n}"] = (k > 80).astype(float)

    # Williams %R
    feats["willr_14"] = _williams_r(sh, sl, sc, 14)

    # ROC
    for n in [14, 50]:
        feats[f"roc_{n}"] = sc.pct_change(n) * 100.0

    # CCI
    for n in [20, 50]:
        feats[f"cci_{n}"] = _cci(sh, sl, sc, n)

    # MACD
    ml, ms, mh = _macd(sc)
    feats["macd_line"] = ml
    feats["macd_signal"] = ms
    feats["macd_hist"] = mh

    # Bollinger
    for n in [20, 50, 200]:
        pos, bw, pctb = _bollinger_pos(sc, n)
        feats[f"boll_pos_{n}"] = pos
        feats[f"boll_bw_{n}"] = bw
        feats[f"boll_pctb_{n}"] = pctb

    # SMA distance
    for n in [20, 50, 100, 200]:
        sma = sc.rolling(n).mean()
        feats[f"sma_dist_{n}"] = (sc - sma) / sma.replace(0.0, np.nan)

    # EMA distance and cross ratios
    for n in [12, 26, 50, 100, 200]:
        feats[f"ema_dist_{n}"] = (sc / sc.ewm(span=n, adjust=False).mean()) - 1.0

    ema12 = sc.ewm(span=12, adjust=False).mean()
    ema26 = sc.ewm(span=26, adjust=False).mean()
    ema50 = sc.ewm(span=50, adjust=False).mean()
    ema200 = sc.ewm(span=200, adjust=False).mean()
    feats["ema_12_26_ratio"] = ema12 / ema26.replace(0.0, np.nan) - 1.0
    feats["ema_26_50_ratio"] = ema26 / ema50.replace(0.0, np.nan) - 1.0
    feats["ema_50_200_ratio"] = ema50 / ema200.replace(0.0, np.nan) - 1.0

    # OBV momentum
    obv_sign = np.sign(sc - sc.shift(1))
    obv = (obv_sign * sv).cumsum()
    for lb in [24, 168]:
        obv_mom = obv - obv.shift(lb)
        feats[f"obv_mom_{lb}"] = obv_mom

    # Price channel position
    for lb in [24, 168]:
        ch_high = sh.rolling(lb).max()
        ch_low = sl.rolling(lb).min()
        rng = (ch_high - ch_low).replace(0.0, np.nan)
        feats[f"channel_pos_{lb}"] = (sc - ch_low) / rng
        feats[f"dist_high_{lb}"] = (ch_high - sc) / sc.replace(0.0, np.nan)
        feats[f"dist_low_{lb}"] = (sc - ch_low) / sc.replace(0.0, np.nan)

    # Range expansion
    hl_range = sh - sl
    feats["range_expansion_24"] = hl_range / hl_range.rolling(24).mean().replace(0.0, np.nan)

    # Directional strength (trend-vs-vol proxy)
    log_c = np.log(sc.replace(0.0, np.nan))
    ret1_raw = log_c - log_c.shift(1)
    rv24 = ret1_raw.rolling(24).std()
    feats["trend_strength_12"] = (log_c - log_c.shift(12)).abs() / rv24.replace(0.0, np.nan)
    feats["trend_strength_24"] = (log_c - log_c.shift(24)).abs() / rv24.replace(0.0, np.nan)

    # Positive bar count
    for lb in [24, 72]:
        feats[f"pct_pos_{lb}"] = (ret1_raw > 0).rolling(lb).mean()

    # VWAP deviation (rolling 24h)
    vwap_24 = (sc * sv).rolling(24).sum() / sv.rolling(24).sum().replace(0.0, np.nan)
    feats["vwap_dev_24"] = (sc - vwap_24) / sc.replace(0.0, np.nan)

    return pd.DataFrame(feats, index=sc.index)


def _volume_features(sc: pd.Series, sv: pd.Series, sq: pd.Series) -> pd.DataFrame:
    feats: dict[str, pd.Series] = {}
    for lb in [24, 72, 168]:
        feats[f"vol_ratio_{lb}"] = sv / sv.rolling(lb).mean().replace(0.0, np.nan)
    feats["dollar_volume"] = sq
    feats["dollar_volume_ratio_24"] = sq / sq.rolling(24).mean().replace(0.0, np.nan)
    log_v = np.log(sv.replace(0.0, np.nan))
    ret_v = log_v - log_v.shift(1)
    vol_mean = sv.rolling(24).mean()
    vol_std = sv.rolling(24).std()
    feats["vol_zscore"] = (sv - vol_mean) / vol_std.replace(0.0, np.nan)
    feats["vol_autocorr_24"] = ret_v.rolling(24).corr(ret_v.shift(1))
    return pd.DataFrame(feats, index=sc.index)


def _microstructure_features(so: pd.Series, sh: pd.Series,
                               sl: pd.Series, sc: pd.Series) -> pd.DataFrame:
    feats: dict[str, pd.Series] = {}
    prev_sc = sc.shift(1)
    feats["hl_range_pct"] = (sh - sl) / sc.replace(0.0, np.nan)
    feats["body_pct"] = (sc - so) / so.replace(0.0, np.nan)
    body_top = pd.concat([so, sc], axis=1).max(axis=1)
    body_bot = pd.concat([so, sc], axis=1).min(axis=1)
    feats["upper_wick_pct"] = (sh - body_top) / sc.replace(0.0, np.nan)
    feats["lower_wick_pct"] = (body_bot - sl) / sc.replace(0.0, np.nan)
    feats["gap_pct"] = (so - prev_sc) / prev_sc.replace(0.0, np.nan)
    return pd.DataFrame(feats, index=sc.index)


def _crossasset_features(sc: pd.Series, cross_sc: pd.Series) -> pd.DataFrame:
    feats: dict[str, pd.Series] = {}
    log_c = np.log(sc.replace(0.0, np.nan))
    log_xc = np.log(cross_sc.replace(0.0, np.nan))

    for lb in [1, 4, 12, 24]:
        feats[f"cross_ret_{lb}"] = log_xc - log_xc.shift(lb)

    feats["cross_rv_24"] = (log_xc - log_xc.shift(1)).rolling(24).std()
    feats["cross_rv_72"] = (log_xc - log_xc.shift(1)).rolling(72).std()

    ret1 = log_c - log_c.shift(1)
    xret1 = log_xc - log_xc.shift(1)
    feats["corr_ret_72"] = ret1.rolling(72).corr(xret1)
    feats["corr_ret_168"] = ret1.rolling(168).corr(xret1)

    feats["rel_strength_24"] = (log_c - log_c.shift(24)) - (log_xc - log_xc.shift(24))
    feats["rel_strength_72"] = (log_c - log_c.shift(72)) - (log_xc - log_xc.shift(72))

    return pd.DataFrame(feats, index=sc.index)


def _funding_features(bars_index: pd.DatetimeIndex,
                       funding_df: pd.DataFrame) -> pd.DataFrame:
    if funding_df.empty:
        return pd.DataFrame(index=bars_index)

    col = "funding_rate" if "funding_rate" in funding_df.columns else funding_df.columns[0]
    fr = funding_df[col].copy()
    fr.index = pd.to_datetime(fr.index, utc=True)

    # Align funding to bar timestamps via forward-fill
    all_times = bars_index.union(fr.index).sort_values()
    fr_aligned = fr.reindex(all_times).ffill().reindex(bars_index)

    # Shift by 1: feature at t uses funding known up to t-1
    fr_s = fr_aligned.shift(1)

    # Compute funding stats on the raw funding series (not bar-aligned)
    fr_ma8 = fr.rolling(8).mean().reindex(all_times).ffill().reindex(bars_index).shift(1)
    fr_std50 = fr.rolling(50).std().reindex(all_times).ffill().reindex(bars_index).shift(1)
    fr_mean50 = fr.rolling(50).mean().reindex(all_times).ffill().reindex(bars_index).shift(1)

    feats: dict[str, pd.Series] = {
        "funding_current":  fr_s,
        "funding_ma_8":     fr_ma8,
        "funding_momentum": fr_s - fr_ma8,
        "funding_z":        (fr_s - fr_mean50) / fr_std50.replace(0.0, np.nan),
        "funding_std":      fr_std50,
    }
    return pd.DataFrame(feats, index=bars_index)


def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    idx = index.tz_convert("UTC")
    hour = idx.hour.astype(float)
    dow = idx.dayofweek.astype(float)
    feats = {
        "hour_sin":  np.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos":  np.cos(2.0 * math.pi * hour / 24.0),
        "dow_sin":   np.sin(2.0 * math.pi * dow / 7.0),
        "dow_cos":   np.cos(2.0 * math.pi * dow / 7.0),
        "is_weekend": (idx.dayofweek >= 5).astype(float),
    }
    return pd.DataFrame(feats, index=index)


def _regime_features(ret1: pd.Series, rv24: pd.Series) -> pd.DataFrame:
    feats: dict[str, pd.Series] = {}

    # Rolling lag-1 autocorrelation of returns
    for lb in [24, 72, 168]:
        feats[f"autocorr_ret_{lb}"] = ret1.rolling(lb).corr(ret1.shift(1))

    # Vol regime: percentile rank of rv_24 within rolling 720-bar window
    rv24_arr = rv24.values.copy()
    n = len(rv24_arr)
    win = 720
    result = np.full(n, np.nan)
    for i in range(win - 1, n):
        w = rv24_arr[i - win + 1 : i + 1]
        if not np.any(np.isnan(w)):
            result[i] = float(np.mean(w[:-1] < w[-1]))
    feats["vol_regime"] = pd.Series(result, index=ret1.index)

    return pd.DataFrame(feats, index=ret1.index)


# ── Public API ─────────────────────────────────────────────────────────────

def build_features(
    bars_df: pd.DataFrame,
    cross_bars_df: pd.DataFrame,
    funding_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build feature matrix. All features at index t use ONLY data up to bar t-1.
    Index: bars_df.open_time (UTC DatetimeIndex).
    Returns raw (unscaled) features; NaN rows during warmup period.
    """
    # Ensure UTC
    idx = bars_df.index
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC")
        bars_df = bars_df.copy()
        bars_df.index = idx

    # --- Shift all OHLCV by 1: feature at t uses bar t-1 ---
    so = bars_df["open"].shift(1)
    sh = bars_df["high"].shift(1)
    sl = bars_df["low"].shift(1)
    sc = bars_df["close"].shift(1)
    sv = bars_df["volume"].shift(1)
    sq = bars_df["quote_volume"].shift(1)

    # --- Cross-asset: align by index, shift by 1 ---
    cross_idx = cross_bars_df.index
    if cross_idx.tzinfo is None:
        cross_bars_df = cross_bars_df.copy()
        cross_bars_df.index = cross_idx.tz_localize("UTC")
    cross_sc = cross_bars_df["close"].reindex(idx).shift(1)

    # --- Base return series (from shifted close) ---
    log_sc = np.log(sc.replace(0.0, np.nan))
    ret1 = log_sc - log_sc.shift(1)

    # --- Assemble all feature families ---
    parts = [
        _returns_features(sc),
        _volatility_features(ret1),
        _technical_features(sh, sl, sc, sv),
        _volume_features(sc, sv, sq),
        _microstructure_features(so, sh, sl, sc),
        _crossasset_features(sc, cross_sc),
        _funding_features(idx, funding_df),
        _calendar_features(idx),
    ]

    # Regime features need rv_24 from volatility block
    vol_df = parts[1]
    rv24 = vol_df["rv_24"]
    parts.append(_regime_features(ret1, rv24))

    result = pd.concat(parts, axis=1)
    result.index = bars_df.index
    return result
