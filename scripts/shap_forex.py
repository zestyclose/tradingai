"""
SHAP analysis for the forex ML walk-forward results (Phase 5.6).

For each instrument, takes the best split (highest OOS Sharpe) and
computes SHAP values on its test set using the XGB model.
Writes:
  data/shap_summary_{INSTRUMENT}.txt  (top-20 feature importances, plain text)

Usage:
    set PYTHONPATH=src
    python scripts/shap_forex.py --result-file <path_to_pkl_or_json>
    python scripts/shap_forex.py --run-inline --instruments EUR_USD GBP_USD USD_JPY
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from decimal import Decimal

import click
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from tradingai.db.session import session_scope
from tradingai.ml.features_forex import build_forex_features
from tradingai.ml.models import ModelTrainer
from tradingai.ml.pipeline import check_criteria
from tradingai.ml.pipeline_forex import run_forex_ml_walkforward
from tradingai.ml.splitter import make_purged_walkforward_splits
from tradingai.ml.targets import make_regression_target

INTEREST_RATE_DIFF: dict[str, float] = {
    "EUR_USD": -1.5,
    "GBP_USD":  0.5,
    "USD_JPY":  5.0,
    "USD_CHF":  1.5,
}
CROSS_INSTRUMENT: dict[str, str] = {
    "EUR_USD": "GBP_USD",
    "GBP_USD": "EUR_USD",
    "USD_JPY": "USD_CHF",
    "USD_CHF": "USD_JPY",
}


def _load_forex_bars(instrument: str, start: datetime, end: datetime) -> pd.DataFrame:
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
    records = [{
        "open": float(r[1]), "high": float(r[2]), "low": float(r[3]),
        "close": float(r[4]), "bid_close": float(r[5]),
        "ask_close": float(r[6]), "volume": float(r[7]),
    } for r in rows]
    idx = pd.to_datetime(
        [r[0] if r[0].tzinfo else r[0].replace(tzinfo=timezone.utc) for r in rows],
        utc=True,
    )
    return pd.DataFrame(records, index=idx).rename_axis("open_time").sort_index()


def compute_shap_top20(
    bars_df: pd.DataFrame,
    cross_df: pd.DataFrame,
    instrument: str,
    split_result: dict,
    feat_cols: list[str],
    n_trials: int = 5,
) -> list[tuple[str, float]]:
    """
    Re-train XGB on the split's train+val, compute SHAP on test, return top-20.
    Uses minimal n_trials for speed.
    """
    rate_diff = INTEREST_RATE_DIFF.get(instrument, 0.0)
    features = build_forex_features(bars_df, cross_df, instrument, rate_diff)
    target   = make_regression_target(bars_df, 4, Decimal("4"))
    combined = pd.concat([features, target], axis=1).dropna()
    X_full   = combined[feat_cols]
    y_full   = combined[target.name]

    # Reconstruct split indices from test period
    from tradingai.ml.splitter import make_purged_walkforward_splits
    splits = make_purged_walkforward_splits(
        timestamps=combined.index,
        train_days=180, val_days=30, test_days=30, step_days=30, embargo_bars=8,
    )

    sp = None
    for s in splits:
        if s.split_id == split_result["split_id"]:
            sp = s
            break
    if sp is None:
        sp = splits[0]  # fallback to first split

    X_tr = X_full.iloc[sp.train_idx]
    y_tr = y_full.iloc[sp.train_idx]
    X_v  = X_full.iloc[sp.val_idx]
    y_v  = y_full.iloc[sp.val_idx]
    X_te = X_full.iloc[sp.test_idx]

    scaler   = StandardScaler()
    X_tr_s   = pd.DataFrame(scaler.fit_transform(X_tr), columns=feat_cols, index=X_tr.index)
    X_v_s    = pd.DataFrame(scaler.transform(X_v),  columns=feat_cols, index=X_v.index)
    X_te_s   = pd.DataFrame(scaler.transform(X_te), columns=feat_cols, index=X_te.index)

    trainer  = ModelTrainer()
    res      = trainer.train(X_tr_s, y_tr, X_v_s, y_v, model_kind="xgb", n_trials=n_trials, seed=42)
    model    = res["model"]

    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_te_s)
    mean_abs   = np.abs(shap_vals).mean(axis=0)
    importance = sorted(zip(feat_cols, mean_abs.tolist()), key=lambda x: -x[1])
    return importance[:20]


def write_shap_txt(
    instrument: str, top20: list[tuple[str, float]], out_dir: str = "data"
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"shap_summary_{instrument}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"SHAP top-20 features for {instrument} (XGB, best-Sharpe split)\n")
        f.write("-" * 60 + "\n")
        f.write(f"  {'Rank':>4}  {'Feature':<35}  {'mean|SHAP|':>12}\n")
        f.write("  " + "-" * 56 + "\n")
        for rank, (feat, val) in enumerate(top20, 1):
            f.write(f"  {rank:>4}  {feat:<35}  {val:>12.6f}\n")
    return path


@click.command()
@click.option("--instruments", "-i", multiple=True,
              help="Instruments. Repeat per instrument. Default: EUR_USD GBP_USD USD_JPY.")
@click.option("--days", default=730, type=int, show_default=True)
@click.option("--n-trials", default=5, type=int, show_default=True,
              help="Optuna trials for SHAP re-train (keep low for speed).")
@click.option("--out-dir", default="data", show_default=True)
def main(instruments, days, n_trials, out_dir):
    """Compute SHAP top-20 for each forex instrument and write plain-text reports."""
    targets = list(instruments) if instruments else ["EUR_USD", "GBP_USD", "USD_JPY"]

    end   = datetime.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=days)

    for instrument in targets:
        cross = CROSS_INSTRUMENT.get(instrument, targets[0])
        rate_diff = INTEREST_RATE_DIFF.get(instrument, 0.0)

        print(f"=== {instrument} ===", flush=True)
        try:
            bars_df  = _load_forex_bars(instrument, start, end)
            try:
                cross_df = _load_forex_bars(cross, start, end)
            except ValueError:
                cross_df = bars_df

            # Full walk-forward to get split results
            result = run_forex_ml_walkforward(
                bars_df=bars_df, cross_bars_df=cross_df,
                instrument=instrument, interest_rate_diff_pct=rate_diff,
                n_trials=n_trials, cost_bps=Decimal("4"), verbose=False,
            )
            feat_cols = result["feature_cols"]

            # Best split by test Sharpe
            best_sr = max(
                result["split_results"],
                key=lambda s: s["test_result"].sharpe or -999,
            )
            print(f"  Best split: {best_sr['split_id']} "
                  f"(sharpe={best_sr['test_result'].sharpe:.2f})", flush=True)

            top20 = compute_shap_top20(
                bars_df, cross_df, instrument, best_sr, feat_cols, n_trials=n_trials
            )
            path = write_shap_txt(instrument, top20, out_dir)
            print(f"  Written: {path}")
            print(f"  Top 5 features:")
            for feat, val in top20[:5]:
                print(f"    {feat:<35} {val:.6f}")
            print()

        except Exception as exc:
            print(f"  FAILED: {exc}")
            import traceback
            traceback.print_exc()
            print()


if __name__ == "__main__":
    main()
