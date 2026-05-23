"""
Forex ML walk-forward pipeline.

Reuses crypto infrastructure ([R4]):
  BacktestEngine, PurgedSplit, ModelTrainer, bootstrap evaluator.

Differences from pipeline.py:
  - build_forex_features() instead of build_features()
  - Bars use mid prices; no funding events
  - FeeSchedule set to spread-equivalent bps (2 bps per side for majors)
  - interest_rate_diff_pct replaces funding_df
"""
import time
from decimal import Decimal
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from tradingai.backtest.costs import FeeSchedule, SlippageModel
from tradingai.backtest.engine import BacktestEngine, Bar, Order
from tradingai.ml.features_forex import build_forex_features
from tradingai.ml.models import ModelTrainer
from tradingai.ml.pipeline import (
    MLStrategy,
    _oos_aggregate,
    _select_threshold,
    check_criteria,
)
from tradingai.ml.splitter import make_purged_walkforward_splits
from tradingai.ml.targets import make_regression_target


def _bars_from_forex_df(bars_df: pd.DataFrame, idx: np.ndarray) -> list[Bar]:
    """Build Bar list from forex bars DataFrame using mid prices."""
    rows = bars_df.iloc[idx]
    out = []
    for _, row in rows.iterrows():
        ot = row.name if row.name.tzinfo else row.name.tz_localize("UTC")
        close_time = ot + pd.Timedelta(hours=1, seconds=-1)
        out.append(Bar(
            open_time=ot,
            close_time=close_time,
            open=Decimal(str(round(float(row["open"]), 8))),
            high=Decimal(str(round(float(row["high"]), 8))),
            low=Decimal(str(round(float(row["low"]), 8))),
            close=Decimal(str(round(float(row["close"]), 8))),
            volume=Decimal(str(int(row.get("volume", 0)))),
            quote_volume=Decimal(str(int(row.get("volume", 0)))),
        ))
    return out


def run_forex_ml_walkforward(
    bars_df: pd.DataFrame,
    cross_bars_df: pd.DataFrame,
    instrument: str,
    interest_rate_diff_pct: float = 0.0,
    target_horizon: int = 4,
    train_days: int = 180,
    val_days: int = 30,
    test_days: int = 30,
    step_days: int = 30,
    embargo_bars: int = 8,
    model_kinds: Optional[list] = None,
    n_trials: int = 30,
    cost_bps: Decimal = Decimal("4"),
    verbose: bool = True,
) -> dict:
    """
    Full nested walk-forward ML pipeline for a forex instrument.

    bars_df: indexed by open_time (UTC), columns: open/high/low/close (mid),
             bid_close, ask_close, volume.
    cross_bars_df: same structure for a correlated pair (used in cross-asset features).
    instrument: DB format (e.g. 'EUR_USD') for pip-size computation.
    cost_bps: round-trip cost used in regression target (default 4 bps for majors).
    """
    if model_kinds is None:
        model_kinds = ["xgb", "lgbm", "cat"]

    t0_total = time.time()

    if verbose:
        print("  Building forex feature matrix...", flush=True)

    features = build_forex_features(
        bars_df, cross_bars_df, instrument, interest_rate_diff_pct
    )
    target = make_regression_target(bars_df, target_horizon, cost_bps)

    combined = pd.concat([features, target], axis=1).dropna()
    feat_cols = [c for c in combined.columns if c != target.name]
    X_full = combined[feat_cols]
    y_full = combined[target.name]

    if verbose:
        print(f"  Features: {X_full.shape[1]} cols, {len(X_full)} rows after dropna.", flush=True)

    splits = make_purged_walkforward_splits(
        timestamps=combined.index,
        train_days=train_days,
        val_days=val_days,
        test_days=test_days,
        step_days=step_days,
        embargo_bars=embargo_bars,
    )

    if verbose:
        print(f"  Walk-forward splits: {len(splits)}", flush=True)

    trainer = ModelTrainer()
    # Spread-based cost: 2 bps per side for forex majors (no exchange fee).
    # SlippageModel with small base and low impact (liquid market).
    engine = BacktestEngine(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(
            maker_bps=Decimal("2"),
            taker_bps=Decimal("2"),
        ),
        slippage_model=SlippageModel(
            base_bps=Decimal("0.5"),
            impact_coefficient=Decimal("10"),
        ),
    )

    split_results = []

    for sp in splits:
        t0_split = time.time()
        if verbose:
            ts = combined.index[sp.test_idx[0]]
            te = combined.index[sp.test_idx[-1]]
            print(
                f"  Split {sp.split_id:2d}: test {ts.strftime('%Y-%m-%d')} -> "
                f"{te.strftime('%Y-%m-%d')} ...",
                end=" ", flush=True,
            )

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

        model_results = {}
        test_preds_all = []

        for kind in model_kinds:
            res = trainer.train(X_tr_s, y_tr, X_v_s, y_v,
                                model_kind=kind, n_trials=n_trials, seed=42)
            val_preds = trainer.predict(res["model"], X_v_s)
            te_preds  = trainer.predict(res["model"], X_te_s)
            model_results[kind] = {
                "val_rmse":    res["val_rmse"],
                "best_params": res["best_params"],
                "val_preds":   val_preds,
                "test_preds":  te_preds,
            }
            test_preds_all.append(te_preds)

        ensemble_val  = np.mean([model_results[k]["val_preds"] for k in model_kinds], axis=0)
        ensemble_test = np.mean(test_preds_all, axis=0)

        th_long, th_short = _select_threshold(ensemble_val, y_v.values)
        strat = MLStrategy(ensemble_test, th_long, th_short, position_size_pct=0.20)

        test_bars = _bars_from_forex_df(bars_df, bars_df.index.get_indexer(combined.index[sp.test_idx]))
        test_result = engine.run(test_bars, strat, fundings_by_time={})

        elapsed = time.time() - t0_split
        if verbose:
            print(
                f"sharpe={test_result.sharpe:.2f} "
                f"ret={float(test_result.total_return_pct):.2f}% "
                f"trades={test_result.n_trades} [{elapsed:.0f}s]",
                flush=True,
            )

        split_results.append({
            "split_id":    sp.split_id,
            "test_start":  sp.test_period[0].isoformat(),
            "test_end":    sp.test_period[1].isoformat(),
            "th_long":     th_long,
            "th_short":    th_short,
            "model_results": {
                k: {"val_rmse": v["val_rmse"], "best_params": v["best_params"]}
                for k, v in model_results.items()
            },
            "test_result": test_result,
        })

    total_elapsed = time.time() - t0_total
    agg = _oos_aggregate(split_results)
    criteria = check_criteria(agg)

    return {
        "instrument":           instrument,
        "n_features":           X_full.shape[1],
        "n_rows_after_dropna":  len(X_full),
        "n_splits":             len(splits),
        "split_results":        split_results,
        "oos_aggregate":        agg,
        "criteria":             criteria,
        "total_runtime_s":      total_elapsed,
        "feature_cols":         feat_cols,
    }
