"""
Sign-flip walk-forward experiment.

Hypothesis: the ensemble predicts mean-reversion, not momentum.
Test: invert MLStrategy signal direction and see if results improve.

  Original : want_long  = pred > th_long   (momentum)
  Flipped  : want_long  = pred < th_short  (mean-reversion)
             want_short = pred > th_long

NOTHING else changes: same features, same Optuna, same thresholds from _select_threshold.

Pre-registered decision rule (set BEFORE seeing results):
  All 4 PASS  -> mean-reversion edge confirmed, proceed Step 7
  Only EUR/USD PASS, others fail -> overfitting on discovery pair, FAIL
  2-3/4 PASS  -> ambiguous, "promising lead, needs more data", STOP
  EUR/USD FAIL (Step 1)  -> confirmed FAIL, skip validation (save 45 min)

Usage:
    set PYTHONPATH=src
    python scripts/signflip_walkforward.py
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import numpy as np

sys.path.insert(0, "src")

# ── Patch MLStrategy BEFORE importing anything that uses it ──────────────────
import tradingai.ml.pipeline as _pipeline_mod
from tradingai.backtest.engine import Bar, Order


def _signflip_call(self, state: dict, bar: Bar) -> Optional[Order]:
    """Inverted signal: low pred -> LONG, high pred -> SHORT (mean-reversion)."""
    if self._bar_idx >= len(self._preds):
        return None

    pred = self._preds[self._bar_idx]
    pos  = state["position_side"]
    self._bar_idx += 1

    # FLIPPED relative to original
    want_long  = pred < self._th_short
    want_short = pred > self._th_long

    cash      = state["cash"]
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
        if pos == +1:
            return Order(side=-1, size_quote=size_open)
        elif pos == -1:
            return Order(side=+1, size_quote=size_open)
    return None


_pipeline_mod.MLStrategy.__call__ = _signflip_call
# ── End patch ────────────────────────────────────────────────────────────────

import pandas as pd
from sqlalchemy import text

from tradingai.db.session import session_scope
from tradingai.ml.pipeline_forex import run_forex_ml_walkforward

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

DAYS     = 730
N_TRIALS = 30
HORIZON  = 4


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
    print(f"\n{instrument} OOS aggregate [SIGN-FLIP]:")
    print(f"  n_splits       : {agg['n_splits']}")
    print(f"  n_trades       : {agg['n_trades']}")
    print(f"  total_return%  : {agg['total_return_pct']:>10.4f}%")
    print(f"  sharpe         : {agg['sharpe']:>10.4f}")
    print(f"  profit_factor  : {agg['profit_factor']:>10.4f}")
    print(f"  win_rate%      : {agg['win_rate_pct']:>9.2f}%")
    print(f"  max_dd%        : {agg['max_dd_pct']:>10.4f}%")
    print(f"  window_neg%    : {agg['window_neg_rate_pct']:>9.2f}%")
    print(f"  ci_95          : [{agg['ci_lo']:.4f}, {agg['ci_hi']:.4f}]")
    for k, v in criteria.items():
        status = "PASS" if v else "FAIL"
        print(f"    [{status}] {k}")
    all_pass = all(criteria.values())
    print(f"  VERDICT: {'ALL PASS' if all_pass else 'NOT ALL PASS'}")


def _run_instrument(instrument: str, start: datetime, end: datetime) -> dict:
    cross     = CROSS_INSTRUMENT[instrument]
    rate_diff = INTEREST_RATE_DIFF[instrument]

    print(f"\n=== {instrument} (cross={cross}, rate_diff={rate_diff:+.1f}%) [SIGN-FLIP] ===")
    bars_df = _load_bars(instrument, start, end)
    print(f"  Bars loaded: {len(bars_df)} rows", flush=True)

    try:
        cross_df = _load_bars(cross, start, end)
    except ValueError:
        cross_df = bars_df

    result = run_forex_ml_walkforward(
        bars_df=bars_df,
        cross_bars_df=cross_df,
        instrument=instrument,
        interest_rate_diff_pct=rate_diff,
        target_horizon=HORIZON,
        n_trials=N_TRIALS,
        cost_bps=Decimal("4"),
        verbose=True,
    )
    _print_split_table(result["split_results"], instrument)
    _print_oos(result["oos_aggregate"], result["criteria"], instrument)
    print(f"  Runtime: {result['total_runtime_s']:.0f}s")
    return result


def _discovery_passes(result: dict) -> bool:
    agg = result["oos_aggregate"]
    pf  = agg["profit_factor"]
    wr  = agg["win_rate_pct"]
    ok  = pf > 1.2 and wr > 50.0
    print(f"\n--- Step 1 gate: PF={pf:.4f} WR={wr:.2f}%  ->  {'PASS' if ok else 'FAIL'} ---")
    return ok


def main() -> None:
    end   = datetime.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=DAYS)

    print("Sign-flip Walk-Forward Experiment")
    print(f"Range: {start.date()} .. {end.date()}")
    print(f"n_trials={N_TRIALS}  horizon={HORIZON}h")
    print("Signal direction: INVERTED (mean-reversion hypothesis)")
    print("=" * 60)

    # Step 1 — Discovery
    eur_result = _run_instrument("EUR_USD", start, end)

    if not _discovery_passes(eur_result):
        print("\nStep 1 FAILED: PF <= 1.2 or WR <= 50% even with sign-flip.")
        print("VERDICT: Confirmed FAIL. No edge detected in either direction.")
        print("Skipping validation step (saving ~45 min).")
        return

    # Step 2 — Validation
    print("\nStep 1 PASSED. Proceeding to validation on GBP_USD, USD_JPY, USD_CHF.")
    all_results: dict[str, dict] = {"EUR_USD": eur_result}

    for instrument in ["GBP_USD", "USD_JPY", "USD_CHF"]:
        result = _run_instrument(instrument, start, end)
        all_results[instrument] = result

    # Summary table
    print("\n" + "=" * 70)
    print("SIGN-FLIP EXPERIMENT — FINAL SUMMARY")
    print("=" * 70)
    print(f"  {'Instrument':<12}  {'n_trades':>8}  {'Sharpe':>8}  {'PF':>6}  "
          f"{'WR%':>6}  {'DD%':>7}  {'Verdict':>12}")
    print("  " + "-" * 68)

    n_pass = 0
    for inst, r in all_results.items():
        agg    = r["oos_aggregate"]
        crit   = r["criteria"]
        all_ok = all(crit.values())
        if all_ok:
            n_pass += 1
        verdict = "ALL PASS" if all_ok else "NOT ALL PASS"
        print(f"  {inst:<12}  {agg['n_trades']:>8}  {agg['sharpe']:>8.2f}  "
              f"{agg['profit_factor']:>6.3f}  {agg['win_rate_pct']:>5.1f}%  "
              f"{agg['max_dd_pct']:>6.2f}%  {verdict:>12}")

    # Pre-registered decision rule
    print()
    n_total = len(all_results)
    if n_pass == 4:
        print("DECISION: ALL 4 pairs PASS -> mean-reversion edge confirmed.")
        print("          Proceed to Step 7 (MT5 paper trading).")
    elif n_pass == 1 and "EUR_USD" in all_results and all(
        all_results["EUR_USD"]["criteria"].values()
    ):
        print("DECISION: Only EUR_USD passes -> overfitting on discovery pair.")
        print("          NO general edge. Honest FAIL with rich documentation.")
    elif 2 <= n_pass <= 3:
        print(f"DECISION: {n_pass}/4 pairs pass -> ambiguous result.")
        print("          'Promising lead, needs more data'. STOP.")
    else:
        print("DECISION: 0/4 pairs pass -> confirmed FAIL in both directions.")


if __name__ == "__main__":
    main()
