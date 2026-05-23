"""
Per-split prediction correlation analysis for EUR_USD walk-forward.

For each of the 8 splits, trains the ensemble (XGB+LGBM+CAT, n_trials=5 for speed)
and reports:
  corr(val_preds, val_targets)   -- signal quality on the set used for threshold selection
  corr(test_preds, test_targets) -- signal quality on the held-out test set
  sign consistent?               -- does the signal direction agree between val and test?

This tells us whether the model is learning something at all, and whether
the _select_threshold step is overfitting to noise.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

sys.path.insert(0, "src")

from tradingai.db.session import session_scope
from tradingai.ml.features_forex import build_forex_features
from tradingai.ml.models import ModelTrainer
from tradingai.ml.splitter import make_purged_walkforward_splits
from tradingai.ml.targets import make_regression_target

INSTRUMENT      = "EUR_USD"
CROSS           = "GBP_USD"
RATE_DIFF       = -1.5
DAYS            = 730
HORIZON         = 4
COST_BPS        = Decimal("4")
N_TRIALS        = 5          # low for speed -- same models as v2 run
MODEL_KINDS     = ["xgb", "lgbm", "cat"]

TRAIN_DAYS  = 180
VAL_DAYS    = 30
TEST_DAYS   = 30
STEP_DAYS   = 30
EMBARGO     = 8


def _load_bars(instrument: str, start: datetime, end: datetime) -> pd.DataFrame:
    with session_scope() as sess:
        rows = sess.execute(
            text(
                "SELECT open_time, mid_open, mid_high, mid_low, mid_close, "
                "bid_close, ask_close, volume "
                "FROM forex_candles "
                "WHERE instrument=:i AND granularity='H1' "
                "AND open_time >= :st AND open_time <= :en "
                "ORDER BY open_time ASC"
            ),
            {"i": instrument, "st": start, "en": end},
        ).fetchall()
    if not rows:
        raise ValueError(f"No bars for {instrument}")
    records = []
    for r in rows:
        records.append({
            "open":      float(r[1]),
            "high":      float(r[2]),
            "low":       float(r[3]),
            "close":     float(r[4]),
            "bid_close": float(r[5]),
            "ask_close": float(r[6]),
            "volume":    float(r[7]),
        })
    idx = pd.to_datetime(
        [r[0] if r[0].tzinfo else r[0].replace(tzinfo=timezone.utc) for r in rows],
        utc=True,
    )
    df = pd.DataFrame(records, index=idx)
    df.index.name = "open_time"
    return df.sort_index()


def main() -> None:
    end   = datetime.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=DAYS)

    print(f"Loading {INSTRUMENT} bars...", flush=True)
    bars_df = _load_bars(INSTRUMENT, start, end)
    print(f"  {len(bars_df)} rows", flush=True)

    print(f"Loading {CROSS} bars (cross-asset features)...", flush=True)
    try:
        cross_df = _load_bars(CROSS, start, end)
    except ValueError:
        cross_df = bars_df
    print(f"  {len(cross_df)} rows", flush=True)

    features = build_forex_features(bars_df, cross_df, INSTRUMENT, RATE_DIFF)
    target   = make_regression_target(bars_df, HORIZON, COST_BPS)
    combined = pd.concat([features, target], axis=1).dropna()
    feat_cols = [c for c in combined.columns if c != target.name]
    X_full = combined[feat_cols]
    y_full = combined[target.name]
    print(f"  Features: {X_full.shape[1]} cols, {len(X_full)} rows after dropna.", flush=True)

    splits = make_purged_walkforward_splits(
        timestamps=combined.index,
        train_days=TRAIN_DAYS,
        val_days=VAL_DAYS,
        test_days=TEST_DAYS,
        step_days=STEP_DAYS,
        embargo_bars=EMBARGO,
    )
    print(f"  Walk-forward splits: {len(splits)}", flush=True)
    print()

    trainer = ModelTrainer()
    rows_out: list[dict] = []

    for sp in splits:
        ts = combined.index[sp.test_idx[0]].strftime("%Y-%m-%d")
        te = combined.index[sp.test_idx[-1]].strftime("%Y-%m-%d")
        print(f"Split {sp.split_id}: test {ts} -> {te} ...", flush=True)

        X_tr = X_full.iloc[sp.train_idx]
        y_tr = y_full.iloc[sp.train_idx]
        X_v  = X_full.iloc[sp.val_idx]
        y_v  = y_full.iloc[sp.val_idx]
        X_te = X_full.iloc[sp.test_idx]
        y_te = y_full.iloc[sp.test_idx]

        scaler = StandardScaler()
        X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=feat_cols, index=X_tr.index)
        X_v_s  = pd.DataFrame(scaler.transform(X_v),  columns=feat_cols, index=X_v.index)
        X_te_s = pd.DataFrame(scaler.transform(X_te), columns=feat_cols, index=X_te.index)

        val_preds_all  = []
        test_preds_all = []

        for kind in MODEL_KINDS:
            print(f"  Training {kind}...", flush=True)
            res = trainer.train(X_tr_s, y_tr, X_v_s, y_v,
                                model_kind=kind, n_trials=N_TRIALS, seed=42)
            val_preds_all.append(trainer.predict(res["model"], X_v_s))
            test_preds_all.append(trainer.predict(res["model"], X_te_s))

        ens_val  = np.mean(val_preds_all, axis=0)
        ens_test = np.mean(test_preds_all, axis=0)

        corr_val  = float(np.corrcoef(ens_val,  y_v.values)[0, 1])
        corr_test = float(np.corrcoef(ens_test, y_te.values)[0, 1])
        sign_ok   = (corr_val > 0) == (corr_test > 0)

        print(f"  corr_val={corr_val:+.4f}  corr_test={corr_test:+.4f}  "
              f"sign_consistent={sign_ok}", flush=True)

        rows_out.append({
            "split_id":        sp.split_id,
            "test_start":      ts,
            "test_end":        te,
            "n_val":           len(y_v),
            "n_test":          len(y_te),
            "corr_val":        corr_val,
            "corr_test":       corr_test,
            "sign_consistent": sign_ok,
        })

    # Table
    print()
    hdr = (f"{'split':>6}  {'test_start':>12}  {'test_end':>12}  "
           f"{'n_val':>6}  {'n_test':>6}  "
           f"{'corr_val':>10}  {'corr_test':>10}  {'sign_ok':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows_out:
        sc = "YES" if r["sign_consistent"] else "NO"
        print(f"{r['split_id']:>6}  {r['test_start']:>12}  {r['test_end']:>12}  "
              f"{r['n_val']:>6}  {r['n_test']:>6}  "
              f"{r['corr_val']:>+10.4f}  {r['corr_test']:>+10.4f}  {sc:>8}")

    # Aggregates
    corr_vals  = [r["corr_val"]  for r in rows_out]
    corr_tests = [r["corr_test"] for r in rows_out]
    n_sign_ok  = sum(1 for r in rows_out if r["sign_consistent"])

    print()
    print("Aggregates:")
    print(f"  mean_corr_val   : {np.mean(corr_vals):+.4f}")
    print(f"  mean_corr_test  : {np.mean(corr_tests):+.4f}")
    print(f"  var_corr_val    : {np.var(corr_vals):.6f}")
    print(f"  n_sign_consist  : {n_sign_ok} / {len(rows_out)}")

    if np.mean(corr_tests) > 0.02:
        print("\n  -> SIGNAL EXISTS but threshold is overfitting")
    elif np.mean(np.abs(corr_tests)) < 0.01:
        print("\n  -> NO SIGNAL: features carry essentially zero predictive power")
    else:
        print(f"\n  -> WEAK/MIXED SIGNAL: mean_corr_test={np.mean(corr_tests):+.4f}")


if __name__ == "__main__":
    main()
