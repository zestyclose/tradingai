"""
Diagnostic: dump trade-level data for EUR_USD split 0.
Runs the pipeline for 1 split only (n_trials=5 for speed).
Outputs CSV + prints first 20 rows + answers the key diagnostic question.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal

sys.path.insert(0, "src")

import numpy as np
import pandas as pd
from sqlalchemy import text

from tradingai.backtest.costs import FeeSchedule, SlippageModel
from tradingai.backtest.engine import BacktestEngine, Bar, Order
from tradingai.db.session import session_scope
from tradingai.ml.features_forex import build_forex_features
from tradingai.ml.models import ModelTrainer
from tradingai.ml.pipeline import MLStrategy, _select_threshold
INTEREST_RATE_DIFF: dict[str, float] = {
    "EUR_USD": -1.5, "GBP_USD": 0.5, "USD_JPY": 5.0, "USD_CHF": 1.5,
}
CROSS_INSTRUMENT: dict[str, str] = {
    "EUR_USD": "GBP_USD", "GBP_USD": "EUR_USD",
    "USD_JPY": "USD_CHF", "USD_CHF": "USD_JPY",
}
from tradingai.ml.splitter import make_purged_walkforward_splits
from tradingai.ml.targets import make_regression_target
from sklearn.preprocessing import StandardScaler

INSTRUMENT = "EUR_USD"
N_TRIALS   = 5      # fast — we only need the signal, not best model
DAYS       = 730
OUT_CSV    = "results/step5_forex_ml/diagnose_EUR_USD_split0.csv"


def load_bars(instrument: str, start: datetime, end: datetime) -> pd.DataFrame:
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


def bars_from_df_FIXED(bars_df: pd.DataFrame, combined_iloc_idx: np.ndarray,
                        combined_index: pd.DatetimeIndex) -> list[Bar]:
    """
    FIXED version: uses the timestamp from combined_index (not bare iloc)
    to look up the correct row in bars_df.
    Also returns the original (buggy) bars for comparison.
    """
    # Correct: use the DatetimeIndex to get the right bars_df rows
    timestamps = combined_index[combined_iloc_idx]
    rows = bars_df.loc[timestamps]
    out = []
    for ts, row in rows.iterrows():
        ot = ts if ts.tzinfo else ts.tz_localize("UTC")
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


def bars_from_df_BUGGY(bars_df: pd.DataFrame, iloc_idx: np.ndarray) -> list[Bar]:
    """Original pipeline_forex._bars_from_forex_df — uses iloc directly."""
    rows = bars_df.iloc[iloc_idx]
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


def run_split0_diagnostic():
    end   = datetime.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=DAYS)

    print(f"Loading bars for {INSTRUMENT}...", flush=True)
    bars_df  = load_bars(INSTRUMENT, start, end)
    cross    = CROSS_INSTRUMENT[INSTRUMENT]
    cross_df = load_bars(cross, start, end)
    rate_diff = INTEREST_RATE_DIFF[INSTRUMENT]

    print(f"bars_df rows: {len(bars_df)}", flush=True)

    features = build_forex_features(bars_df, cross_df, INSTRUMENT, rate_diff)
    target   = make_regression_target(bars_df, 4, Decimal("4"))
    combined = pd.concat([features, target], axis=1).dropna()
    feat_cols = [c for c in combined.columns if c != target.name]
    X_full = combined[feat_cols]
    y_full = combined[target.name]

    print(f"combined rows after dropna: {len(combined)}", flush=True)
    print(f"iloc offset (bars_df - combined): {len(bars_df) - len(combined)}", flush=True)

    splits = make_purged_walkforward_splits(
        timestamps=combined.index,
        train_days=180, val_days=30, test_days=30, step_days=30, embargo_bars=8,
    )
    sp = splits[0]
    print(f"\nSplit 0: test {combined.index[sp.test_idx[0]].date()} "
          f"-> {combined.index[sp.test_idx[-1]].date()}", flush=True)

    # --- show timestamp alignment ---
    first_combined_ts = combined.index[sp.test_idx[0]]
    first_bardf_ts_by_iloc = bars_df.index[sp.test_idx[0]]
    print(f"\n[ALIGNMENT CHECK]")
    print(f"  combined.index[test_idx[0]]  = {first_combined_ts}  <- prediction timestamp")
    print(f"  bars_df.iloc[test_idx[0]].ts = {first_bardf_ts_by_iloc}  <- buggy bar timestamp")
    diff_hours = (first_combined_ts - first_bardf_ts_by_iloc).total_seconds() / 3600
    print(f"  Offset: {diff_hours:.0f} hours ({diff_hours/24:.1f} days)")

    # --- train/scale ---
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

    trainer = ModelTrainer()
    preds_per_model = []
    for kind in ["xgb", "lgbm", "cat"]:
        print(f"  Training {kind}...", flush=True)
        res = trainer.train(X_tr_s, y_tr, X_v_s, y_v,
                            model_kind=kind, n_trials=N_TRIALS, seed=42)
        val_p  = trainer.predict(res["model"], X_v_s)
        test_p = trainer.predict(res["model"], X_te_s)
        preds_per_model.append({"val": val_p, "test": test_p})

    ensemble_val  = np.mean([p["val"]  for p in preds_per_model], axis=0)
    ensemble_test = np.mean([p["test"] for p in preds_per_model], axis=0)

    th_long, th_short = _select_threshold(ensemble_val, y_v.values)
    print(f"\nThreshold long={th_long:.6f}  short={th_short:.6f}")
    print(f"Ensemble test preds: min={ensemble_test.min():.6f}  "
          f"max={ensemble_test.max():.6f}  mean={ensemble_test.mean():.6f}")
    n_long_signal  = (ensemble_test > th_long).sum()
    n_short_signal = (ensemble_test < th_short).sum()
    n_flat_signal  = len(ensemble_test) - n_long_signal - n_short_signal
    print(f"Signal distribution: LONG={n_long_signal}  SHORT={n_short_signal}  FLAT={n_flat_signal}")

    # --- backtest with FIXED bars (correct alignment) ---
    engine = BacktestEngine(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(maker_bps=Decimal("2"), taker_bps=Decimal("2")),
        slippage_model=SlippageModel(base_bps=Decimal("0.5"), impact_coefficient=Decimal("10")),
    )

    strat_fixed = MLStrategy(ensemble_test, th_long, th_short, position_size_pct=0.20)
    test_bars_fixed = bars_from_df_FIXED(bars_df, sp.test_idx, combined.index)
    result_fixed = engine.run(test_bars_fixed, strat_fixed, fundings_by_time={})

    strat_buggy = MLStrategy(ensemble_test, th_long, th_short, position_size_pct=0.20)
    test_bars_buggy = bars_from_df_BUGGY(bars_df, sp.test_idx)
    result_buggy = engine.run(test_bars_buggy, strat_buggy, fundings_by_time={})

    print(f"\n[RESULTS COMPARISON]")
    print(f"  FIXED bars:  trades={result_fixed.n_trades}  "
          f"ret={float(result_fixed.total_return_pct):.2f}%  "
          f"sharpe={result_fixed.sharpe:.2f}")
    print(f"  BUGGY bars:  trades={result_buggy.n_trades}  "
          f"ret={float(result_buggy.total_return_pct):.2f}%  "
          f"sharpe={result_buggy.sharpe:.2f}")

    # --- build trade CSV from FIXED bars ---
    bar_ts_list = [b.open_time for b in test_bars_fixed]
    last_bar_close = test_bars_fixed[-1].close_time

    # Map entry_time -> bar index -> prediction
    ts_to_pred = {b.open_time: ensemble_test[i] for i, b in enumerate(test_bars_fixed)}
    ts_to_signal = {}
    for i, b in enumerate(test_bars_fixed):
        pred = ensemble_test[i]
        if pred > th_long:
            ts_to_signal[b.open_time] = "LONG"
        elif pred < th_short:
            ts_to_signal[b.open_time] = "SHORT"
        else:
            ts_to_signal[b.open_time] = "FLAT"

    rows_out = []
    for t in result_fixed.trades:
        entry_ts = t.entry_time
        # prediction at bar whose open_time == entry_ts (where order was submitted on prev bar)
        # The order is submitted at bar N close and executed at bar N+1 open.
        # So we look for the prediction at bar N (the one that triggered the order).
        # entry_time is bar N+1 open. We need pred at bar N.
        if entry_ts in bar_ts_list:
            entry_bar_idx = bar_ts_list.index(entry_ts)
            # pred that triggered this trade was from bar N-1 (fill is at open of next bar)
            trigger_bar_idx = max(0, entry_bar_idx - 1)
            model_pred = float(ensemble_test[trigger_bar_idx])
        else:
            model_pred = float("nan")

        exit_reason = "EOW" if t.exit_time == last_bar_close else "SIGNAL_CLOSE"
        direction   = "LONG" if t.side == 1 else "SHORT"
        pnl         = float(t.pnl)
        is_win      = pnl > 0

        rows_out.append({
            "timestamp_entry":   t.entry_time,
            "entry_price":       float(t.entry_price),
            "direction":         direction,
            "model_prediction":  model_pred,
            "timestamp_exit":    t.exit_time,
            "exit_price":        float(t.exit_price) if t.exit_price else None,
            "exit_reason":       exit_reason,
            "pnl_calculated":    pnl,
            "is_win_flag":       is_win,
        })

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nCSV saved to {OUT_CSV}  ({len(df_out)} trades)")

    print(f"\n{'='*70}")
    print("FIRST 20 TRADES:")
    print(f"{'='*70}")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.6f}".format)
    print(df_out.head(20).to_string(index=False))

    # --- KEY DIAGNOSTIC ---
    print(f"\n{'='*70}")
    print("KEY DIAGNOSTIC: LONG trades where exit > entry (price went UP)")
    print(f"{'='*70}")
    long_price_up = df_out[
        (df_out["direction"] == "LONG") &
        (df_out["exit_price"] > df_out["entry_price"])
    ]
    if len(long_price_up) == 0:
        print("  No LONG trades with exit > entry found.")
        short_price_down = df_out[
            (df_out["direction"] == "SHORT") &
            (df_out["exit_price"] < df_out["entry_price"])
        ]
        print(f"\n  Also checking: SHORT trades where exit < entry (price went DOWN):")
        if len(short_price_down) == 0:
            print("  None found either.")
        else:
            print(short_price_down[["direction","entry_price","exit_price",
                                     "pnl_calculated","is_win_flag"]].head(5).to_string(index=False))
    else:
        sample = long_price_up.head(5)
        print(sample[["direction","entry_price","exit_price",
                       "pnl_calculated","is_win_flag"]].to_string(index=False))

    # Aggregate diagnosis
    print(f"\n{'='*70}")
    print("AGGREGATE DIAGNOSIS:")
    print(f"{'='*70}")
    total = len(df_out)
    wins  = df_out["is_win_flag"].sum()
    longs = (df_out["direction"] == "LONG").sum()
    shorts= (df_out["direction"] == "SHORT").sum()
    long_wins  = df_out[df_out["direction"] == "LONG"]["is_win_flag"].sum()
    short_wins = df_out[df_out["direction"] == "SHORT"]["is_win_flag"].sum()

    price_up_longs  = ((df_out["direction"] == "LONG")  & (df_out["exit_price"] > df_out["entry_price"])).sum()
    price_down_shorts = ((df_out["direction"] == "SHORT") & (df_out["exit_price"] < df_out["entry_price"])).sum()

    print(f"  Total trades : {total}")
    print(f"  LONG  trades : {longs}  wins={long_wins}  ({100*long_wins/longs:.1f}% if longs>0)")
    print(f"  SHORT trades : {shorts}  wins={short_wins}  ({100*short_wins/shorts:.1f}% if shorts>0)")
    print(f"  LONG  + price went UP   : {price_up_longs}")
    print(f"  SHORT + price went DOWN : {price_down_shorts}")

    if price_up_longs > 0:
        sample_lu = df_out[(df_out["direction"] == "LONG") & (df_out["exit_price"] > df_out["entry_price"])].iloc[0]
        pnl_pos = sample_lu["pnl_calculated"] > 0
        print(f"\n  Sample LONG+price_up: pnl={sample_lu['pnl_calculated']:.6f}  is_win={sample_lu['is_win_flag']}")
        if pnl_pos and not sample_lu["is_win_flag"]:
            print("  --> BUG: pnl positive but is_win=False (flag bug, P&L ok)")
        elif not pnl_pos:
            print("  --> BUG: pnl negative on LONG where price went UP (sign bug in P&L)")
        else:
            print("  --> P&L and is_win look correct for this trade")

    # Check if ALL directions are systematically wrong
    n_long_price_up   = ((df_out["direction"] == "LONG")  & (df_out["exit_price"] > df_out["entry_price"])).sum()
    n_long_price_down = ((df_out["direction"] == "LONG")  & (df_out["exit_price"] < df_out["entry_price"])).sum()
    n_short_price_up  = ((df_out["direction"] == "SHORT") & (df_out["exit_price"] > df_out["entry_price"])).sum()
    n_short_price_down= ((df_out["direction"] == "SHORT") & (df_out["exit_price"] < df_out["entry_price"])).sum()

    print(f"\n  LONG  + price UP   : {n_long_price_up}")
    print(f"  LONG  + price DOWN : {n_long_price_down}")
    print(f"  SHORT + price UP   : {n_short_price_up}")
    print(f"  SHORT + price DOWN : {n_short_price_down}")

    if n_long_price_down > n_long_price_up and n_short_price_up > n_short_price_down:
        print("\n  --> CONFIRMED: Signal inversion. LONG when price goes DOWN, SHORT when price goes UP.")
    elif wins == 0:
        print("\n  --> Win rate 0% but unclear direction pattern. Possible P&L sign bug.")


if __name__ == "__main__":
    run_split0_diagnostic()
