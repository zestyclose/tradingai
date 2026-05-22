"""
Forex ML walk-forward pipeline: XGBoost + LightGBM + CatBoost ensemble.

Pre-registered parameters (R2 — set before seeing OOS results):
  train_days=180, val_days=30, test_days=30, step_days=30, embargo=8
  horizon=4, n_trials=30, cost_bps=4 (spread forex majors)
  model_kinds=[xgb, lgbm, cat]

Acceptance criteria (R1 — identical to Step 4 crypto, no discounts):
  C1: bootstrap_sharpe_ci_95 lower > 0
  C2: n_trades OOS >= 50 per instrument
  C3: profit_factor > 1.2
  C4: max_drawdown_pct > -25%
  C5: window_negative_rate < 40%

Usage:
    set PYTHONPATH=src
    python scripts/run_forex_ml_walkforward.py
    python scripts/run_forex_ml_walkforward.py -i EUR_USD -i GBP_USD
    python scripts/run_forex_ml_walkforward.py --n-trials 10
"""
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal

import click
import pandas as pd
from sqlalchemy import text

from tradingai.db.session import session_scope
from tradingai.ml.pipeline import check_criteria
from tradingai.ml.pipeline_forex import run_forex_ml_walkforward

# Interest rate differentials (base CCY - quote CCY, % annualised, approximate)
# Used as a carry feature — not tradeable, just informational
INTEREST_RATE_DIFF: dict[str, float] = {
    "EUR_USD": -1.5,   # EUR rates < USD rates (approximate 2024-2025)
    "GBP_USD":  0.5,   # GBP ~ USD
    "USD_JPY":  5.0,   # USD >> JPY
    "USD_CHF":  1.5,   # USD > CHF
}

# Cross-instrument for cross-asset features
CROSS_INSTRUMENT: dict[str, str] = {
    "EUR_USD": "GBP_USD",
    "GBP_USD": "EUR_USD",
    "USD_JPY": "USD_CHF",
    "USD_CHF": "USD_JPY",
}

DEFAULT_INSTRUMENTS = ["EUR_USD", "GBP_USD", "USD_JPY"]


def _load_forex_bars(
    instrument: str, start: datetime, end: datetime
) -> pd.DataFrame:
    """Load forex H1 bars from DB as float DataFrame indexed by open_time (UTC)."""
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
        raise ValueError(f"No forex bars found for {instrument} [{start}, {end}]")

    records = []
    for r in rows:
        ot = r[0] if r[0].tzinfo else r[0].replace(tzinfo=timezone.utc)
        records.append({
            "open":      float(r[1]),
            "high":      float(r[2]),
            "low":       float(r[3]),
            "close":     float(r[4]),
            "bid_close": float(r[5]),
            "ask_close": float(r[6]),
            "volume":    float(r[7]),
        })

    df = pd.DataFrame(records, index=pd.to_datetime([
        r[0] if r[0].tzinfo else r[0].replace(tzinfo=timezone.utc) for r in rows
    ]))
    df.index.name = "open_time"
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()


def _print_split_table(split_results: list, instrument: str) -> None:
    print(f"\n{instrument} splits:")
    print(f"  {'Split':>6}  {'Test start':>12}  {'Test end':>12}  {'Sharpe':>8}  {'Ret%':>7}  {'Trades':>7}")
    print("  " + "-" * 62)
    for sr in split_results:
        res = sr["test_result"]
        sid = sr["split_id"]
        ts  = sr["test_start"][:10]
        te  = sr["test_end"][:10]
        sh  = res.sharpe if res.sharpe is not None else 0.0
        ret = float(res.total_return_pct)
        nt  = res.n_trades
        print(f"  {sid:>6}  {ts:>12}  {te:>12}  {sh:>8.2f}  {ret:>6.2f}%  {nt:>7}")


def _print_oos(agg: dict, criteria: dict, instrument: str) -> None:
    print(f"\n{instrument} OOS aggregate:")
    print(f"  n_splits          : {agg['n_splits']}")
    print(f"  n_trades          : {agg['n_trades']}")
    print(f"  total_return_pct  : {agg['total_return_pct']:>10.4f}%")
    print(f"  sharpe            : {agg['sharpe']:>10.4f}")
    print(f"  sortino           : {agg['sortino']:>10.4f}")
    print(f"  calmar            : {agg['calmar']:>10.4f}")
    print(f"  profit_factor     : {agg['profit_factor']:>10.4f}")
    print(f"  win_rate_pct      : {agg['win_rate_pct']:>9.2f}%")
    print(f"  max_dd_pct        : {agg['max_dd_pct']:>10.4f}%")
    print(f"  window_neg_rate   : {agg['window_neg_rate_pct']:>9.2f}%")
    print(f"  bootstrap_ci_95   : [{agg['ci_lo']:.4f}, {agg['ci_hi']:.4f}]")
    for k, v in criteria.items():
        status = "PASS" if v else "FAIL"
        print(f"    [{status}] {k}")
    all_pass = all(criteria.values())
    print(f"  VERDICT: {'ALL PASS' if all_pass else 'NOT ALL PASS'}")


@click.command()
@click.option(
    "--instruments", "-i", multiple=True,
    help="Instruments (DB format, e.g. EUR_USD). Repeat for each. "
         "Defaults to EUR_USD GBP_USD USD_JPY.",
)
@click.option("--days", default=730, show_default=True, type=int, help="History days.")
@click.option("--n-trials", default=30, show_default=True, type=int, help="Optuna trials per model.")
@click.option("--horizon", default=4, show_default=True, type=int, help="Target horizon bars.")
@click.option("--verbose/--no-verbose", default=True, show_default=True)
def main(instruments, days, n_trials, horizon, verbose):
    """Run forex ML walk-forward on OANDA/Dukascopy H1 data."""
    targets = list(instruments) if instruments else DEFAULT_INSTRUMENTS

    end   = datetime.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=days)

    print("Forex ML Walk-Forward")
    print(f"Instruments : {targets}")
    print(f"Range       : {start.date()} .. {end.date()}")
    print(f"n_trials    : {n_trials}  horizon : {horizon}h")
    print()

    all_results = {}
    failures    = []

    for instrument in targets:
        cross = CROSS_INSTRUMENT.get(instrument, targets[0] if targets[0] != instrument else targets[-1])
        rate_diff = INTEREST_RATE_DIFF.get(instrument, 0.0)

        print(f"=== {instrument} (cross={cross}, rate_diff={rate_diff:+.1f}%) ===")

        try:
            bars_df = _load_forex_bars(instrument, start, end)
            print(f"  Bars loaded: {len(bars_df)} rows", flush=True)

            try:
                cross_df = _load_forex_bars(cross, start, end)
            except ValueError:
                cross_df = bars_df  # fallback: use same bars

            result = run_forex_ml_walkforward(
                bars_df=bars_df,
                cross_bars_df=cross_df,
                instrument=instrument,
                interest_rate_diff_pct=rate_diff,
                target_horizon=horizon,
                n_trials=n_trials,
                cost_bps=Decimal("4"),
                verbose=verbose,
            )

            all_results[instrument] = result
            if verbose:
                _print_split_table(result["split_results"], instrument)
            _print_oos(result["oos_aggregate"], result["criteria"], instrument)
            print(f"  Runtime: {result['total_runtime_s']:.0f}s\n")

        except Exception as exc:
            failures.append((instrument, str(exc)))
            print(f"  FAILED: {exc}\n")

    # Summary table
    if len(all_results) > 1:
        print("\nSummary:")
        print(f"  {'Instrument':<12}  {'n_trades':>8}  {'Sharpe':>8}  {'PF':>6}  {'DD%':>7}  {'WinNeg%':>8}  {'CI_lo':>8}  {'Verdict':>12}")
        print("  " + "-" * 80)
        for inst, r in all_results.items():
            agg = r["oos_aggregate"]
            crit = r["criteria"]
            verdict = "ALL PASS" if all(crit.values()) else "NOT ALL PASS"
            print(
                f"  {inst:<12}  {agg['n_trades']:>8}  {agg['sharpe']:>8.2f}  "
                f"{agg['profit_factor']:>6.3f}  {agg['max_dd_pct']:>6.2f}%  "
                f"{agg['window_neg_rate_pct']:>7.1f}%  {agg['ci_lo']:>8.2f}  {verdict:>12}"
            )

    if failures:
        print("\nFAILURES:")
        for inst, err in failures:
            print(f"  {inst}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
