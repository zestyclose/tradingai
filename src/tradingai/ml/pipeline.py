"""
End-to-end ML walk-forward pipeline.

Per ogni split:
  1. build_features  (no-lookahead, shift(1))
  2. make_regression_target
  3. dropna / align
  4. PurgedSplit  (embargo >= horizon)
  5. StandardScaler fit on train only
  6. Optuna tuning per model (xgb/lgbm/cat) on (train, val)
  7. Ensemble = mean of 3 model predictions on test
  8. Threshold selected on val by Sharpe simulation (no peeking on test)
  9. MLStrategy → BacktestEngine on test bars
 10. Collect BacktestResult + OOS metrics
"""
import time
from dataclasses import dataclass
from datetime import timezone
from decimal import Decimal
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from tradingai.backtest.costs import FeeSchedule, SlippageModel
from tradingai.backtest.engine import BacktestEngine, BacktestResult, Bar, Order
from tradingai.evaluation.bootstrap import bootstrap_sharpe_ci
from tradingai.ml.features import build_features
from tradingai.ml.models import ModelTrainer
from tradingai.ml.splitter import PurgedSplit, make_purged_walkforward_splits
from tradingai.ml.targets import make_regression_target


# ── MLStrategy (stateless lookup) ─────────────────────────────────────────

class MLStrategy:
    """
    Wraps pre-computed test predictions into a BacktestEngine-compatible callable.
    Predictions are indexed by bar position within the test window.
    """

    def __init__(
        self,
        preds: np.ndarray,
        threshold_long: float,
        threshold_short: float,
        position_size_pct: float = 0.20,
    ) -> None:
        self._preds = preds
        self._th_long = threshold_long
        self._th_short = threshold_short
        self._pct = position_size_pct
        self._bar_idx = 0

    def reset(self) -> None:
        self._bar_idx = 0

    def __call__(self, state: dict, bar: Bar) -> Optional[Order]:
        if self._bar_idx >= len(self._preds):
            return None

        pred = self._preds[self._bar_idx]
        pos = state["position_side"]
        self._bar_idx += 1

        want_long = pred > self._th_long
        want_short = pred < self._th_short

        cash = state["cash"]
        size_open = state["position_size_quote"]

        if want_long:
            if pos == -1:
                return Order(side=+1, size_quote=size_open)
            elif pos == 0:
                sz = Decimal(str(round(float(cash) * self._pct, 8)))
                if sz > Decimal("0"):
                    return Order(side=+1, size_quote=sz)
        elif want_short:
            if pos == +1:
                return Order(side=-1, size_quote=size_open)
            elif pos == 0:
                sz = Decimal(str(round(float(cash) * self._pct, 8)))
                if sz > Decimal("0"):
                    return Order(side=-1, size_quote=sz)
        else:
            # Flat signal: close any open position
            if pos == +1:
                return Order(side=-1, size_quote=size_open)
            elif pos == -1:
                return Order(side=+1, size_quote=size_open)
        return None


# ── Threshold selection ────────────────────────────────────────────────────

def _select_threshold(
    val_preds: np.ndarray,
    val_targets: np.ndarray,
) -> tuple[float, float]:
    """
    Grid-search threshold pairs on val set, maximising Sharpe of simulated returns.
    Only val data used — no peeking at test.
    """
    quantile_levels_long = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    quantile_levels_short = [0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15]

    th_longs = np.quantile(val_preds, quantile_levels_long)
    th_shorts = np.quantile(val_preds, quantile_levels_short)

    best_sharpe = -np.inf
    best_pair = (float(np.median(val_preds)), float(-np.median(np.abs(val_preds))))

    for th_lo, th_sh in zip(th_longs, th_shorts):
        signal = np.where(val_preds > th_lo, 1.0,
                          np.where(val_preds < th_sh, -1.0, 0.0))
        active = signal != 0
        if active.sum() < 5:
            continue
        returns = signal[active] * val_targets[active]
        mean_r = returns.mean()
        std_r = returns.std()
        if std_r > 1e-12:
            sharpe = mean_r / std_r * np.sqrt(8760)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_pair = (float(th_lo), float(th_sh))

    return best_pair


# ── Bar loading helpers (used by run_ml_walkforward) ──────────────────────

def _bars_from_df(bars_df: pd.DataFrame, idx: np.ndarray) -> list[Bar]:
    rows = bars_df.iloc[idx]
    out = []
    for _, row in rows.iterrows():
        ot = row.name if row.name.tzinfo else row.name.tz_localize("UTC")
        ct = row["close_time"] if row["close_time"].tzinfo else row["close_time"].tz_localize("UTC")
        out.append(Bar(
            open_time=ot, close_time=ct,
            open=Decimal(str(row["open"])),
            high=Decimal(str(row["high"])),
            low=Decimal(str(row["low"])),
            close=Decimal(str(row["close"])),
            volume=Decimal(str(row["volume"])),
            quote_volume=Decimal(str(row["quote_volume"])),
        ))
    return out


def _fundings_for_window(all_fundings: dict, start, end) -> dict:
    return {
        ft: ev for ft, ev in all_fundings.items()
        if start <= ft <= end
    }


def _oos_aggregate(split_results: list[dict]) -> dict:
    """Aggregate metrics across all test splits."""
    all_returns: list[float] = []
    all_pnls: list[float] = []
    n_trades_total = 0
    n_windows_pos = 0
    max_dd = 0.0
    initial_eq = 10000.0
    compound_eq = initial_eq

    for sr in split_results:
        res = sr["test_result"]
        for i in range(1, len(res.equity_curve)):
            prev = float(res.equity_curve[i - 1].equity)
            curr = float(res.equity_curve[i].equity)
            if prev > 0:
                all_returns.append((curr - prev) / prev)
        for t in res.trades:
            all_pnls.append(float(t.pnl))
        n_trades_total += res.n_trades
        if float(res.total_return_pct) > 0:
            n_windows_pos += 1
        if float(res.max_drawdown_pct) < max_dd:
            max_dd = float(res.max_drawdown_pct)
        compound_eq *= 1.0 + float(res.total_return_pct) / 100.0

    n = len(all_returns)
    n_splits = len(split_results)

    if n >= 2:
        arr = np.array(all_returns)
        mean_r = arr.mean()
        std_r = arr.std()
        sharpe = (mean_r / std_r * np.sqrt(8760)) if std_r > 1e-12 else 0.0
        neg = arr[arr < 0]
        if len(neg) > 0:
            ds = np.sqrt((neg ** 2).mean())
            sortino = (mean_r / ds * np.sqrt(8760)) if ds > 1e-12 else 0.0
        else:
            sortino = 999.0
    else:
        sharpe = sortino = 0.0

    total_return_pct = (compound_eq - initial_eq) / initial_eq * 100.0
    ann_return_pct = (np.mean(all_returns) * 8760 * 100.0) if all_returns else 0.0
    calmar = ann_return_pct / abs(max_dd) if max_dd < 0 else 0.0

    wins = [p for p in all_pnls if p > 0]
    losses = [p for p in all_pnls if p <= 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses)) if losses else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0.0
    win_rate = len(wins) / n_trades_total * 100.0 if n_trades_total > 0 else 0.0

    window_neg_rate = (1.0 - n_windows_pos / n_splits) * 100.0 if n_splits > 0 else 100.0

    ci_lo = ci_hi = 0.0
    if n >= 2:
        dec_rets = [Decimal(str(round(r, 10))) for r in all_returns]
        ci_lo_d, ci_hi_d = bootstrap_sharpe_ci(dec_rets, n_resamples=5000, seed=42)
        ci_lo, ci_hi = float(ci_lo_d), float(ci_hi_d)

    return {
        "n_splits": n_splits,
        "n_trades": n_trades_total,
        "total_return_pct": total_return_pct,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "profit_factor": profit_factor,
        "win_rate_pct": win_rate,
        "max_dd_pct": max_dd,
        "window_neg_rate_pct": window_neg_rate,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def check_criteria(agg: dict) -> dict:
    return {
        "C1_ci_lo_positive":   agg["ci_lo"] > 0.0,
        "C2_min_50_trades":    agg["n_trades"] >= 50,
        "C3_pf_gt_1.2":        agg["profit_factor"] > 1.2,
        "C4_dd_gt_minus25":    agg["max_dd_pct"] > -25.0,
        "C5_neg_win_lt_40pct": agg["window_neg_rate_pct"] < 40.0,
    }


def run_ml_walkforward(
    bars_df: pd.DataFrame,
    cross_bars_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    all_fundings: dict,
    target_horizon: int = 4,
    train_days: int = 180,
    val_days: int = 30,
    test_days: int = 30,
    step_days: int = 30,
    embargo_bars: int = 8,
    model_kinds: list = None,
    n_trials: int = 30,
    cost_bps: Decimal = Decimal("12"),
    verbose: bool = True,
) -> dict:
    """
    Full nested walk-forward ML pipeline. Returns dict with split-level results
    and OOS aggregate.
    """
    if model_kinds is None:
        model_kinds = ["xgb", "lgbm", "cat"]

    t0_total = time.time()

    if verbose:
        print("  Building feature matrix...", flush=True)
    features = build_features(bars_df, cross_bars_df, funding_df)
    target = make_regression_target(bars_df, target_horizon, cost_bps)

    # Align features and target, drop NaN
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
    engine = BacktestEngine(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(),
        slippage_model=SlippageModel(),
    )

    split_results = []

    for sp in splits:
        t0_split = time.time()
        if verbose:
            ts = combined.index[sp.test_idx[0]]
            te = combined.index[sp.test_idx[-1]]
            print(f"  Split {sp.split_id:2d}: test {ts.strftime('%Y-%m-%d')} -> {te.strftime('%Y-%m-%d')} ...",
                  end=" ", flush=True)

        X_tr = X_full.iloc[sp.train_idx]
        y_tr = y_full.iloc[sp.train_idx]
        X_v = X_full.iloc[sp.val_idx]
        y_v = y_full.iloc[sp.val_idx]
        X_te = X_full.iloc[sp.test_idx]
        y_te = y_full.iloc[sp.test_idx]

        # StandardScaler: fit on train only
        scaler = StandardScaler()
        X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=feat_cols, index=X_tr.index)
        X_v_s = pd.DataFrame(scaler.transform(X_v), columns=feat_cols, index=X_v.index)
        X_te_s = pd.DataFrame(scaler.transform(X_te), columns=feat_cols, index=X_te.index)

        # Train each model kind, collect test predictions
        model_results = {}
        test_preds_all = []

        for kind in model_kinds:
            res = trainer.train(X_tr_s, y_tr, X_v_s, y_v,
                                model_kind=kind, n_trials=n_trials, seed=42)
            val_preds = trainer.predict(res["model"], X_v_s)
            te_preds = trainer.predict(res["model"], X_te_s)
            model_results[kind] = {
                "val_rmse": res["val_rmse"],
                "best_params": res["best_params"],
                "val_preds": val_preds,
                "test_preds": te_preds,
            }
            test_preds_all.append(te_preds)

        # Ensemble: mean of all model predictions
        ensemble_val = np.mean(
            [model_results[k]["val_preds"] for k in model_kinds], axis=0
        )
        ensemble_test = np.mean(test_preds_all, axis=0)

        # Threshold selection on VAL (no peeking at test)
        th_long, th_short = _select_threshold(ensemble_val, y_v.values)

        # Build ML strategy and run backtest on TEST bars
        strat = MLStrategy(ensemble_test, th_long, th_short, position_size_pct=0.20)

        test_bars = _bars_from_df(bars_df, sp.test_idx)
        test_start = test_bars[0].open_time
        test_end = test_bars[-1].close_time
        test_fundings = _fundings_for_window(all_fundings, test_start, test_end)

        test_result = engine.run(test_bars, strat, test_fundings)

        elapsed = time.time() - t0_split
        if verbose:
            print(f"sharpe={test_result.sharpe:.2f} ret={float(test_result.total_return_pct):.2f}% "
                  f"trades={test_result.n_trades} [{elapsed:.0f}s]", flush=True)

        split_results.append({
            "split_id": sp.split_id,
            "test_start": sp.test_period[0].isoformat(),
            "test_end": sp.test_period[1].isoformat(),
            "th_long": th_long,
            "th_short": th_short,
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
        "n_features": X_full.shape[1],
        "n_rows_after_dropna": len(X_full),
        "n_splits": len(splits),
        "split_results": split_results,
        "oos_aggregate": agg,
        "criteria": criteria,
        "total_runtime_s": total_elapsed,
        "feature_cols": feat_cols,
    }
