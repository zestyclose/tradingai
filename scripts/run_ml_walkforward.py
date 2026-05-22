"""
ML walk-forward pipeline: XGBoost + LightGBM + CatBoost ensemble on 2y 1h data.

Per symbol:
  1. Load bars + cross-asset bars + funding from DB
  2. run_ml_walkforward (180d train / 30d val / 30d test, 30d step, embargo=8)
  3. Print OOS aggregate with C1-C5 PASS/FAIL

Usage:
    python scripts/run_ml_walkforward.py
    python scripts/run_ml_walkforward.py --symbol BTCUSDT
    python scripts/run_ml_walkforward.py --n-trials 10 --verbose
"""
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal

import click
import pandas as pd
from sqlalchemy import text

from tradingai.backtest.engine import FundingEvent
from tradingai.db.session import session_scope
from tradingai.ml.pipeline import check_criteria, run_ml_walkforward

CROSS_SYMBOL = {
    "BTCUSDT": "ETHUSDT",
    "ETHUSDT": "BTCUSDT",
}


def _load_bars_df(symbol: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Return OHLCV DataFrame indexed by open_time (UTC)."""
    with session_scope() as sess:
        rows = sess.execute(
            text(
                "SELECT open_time, close_time, open, high, low, close, volume, quote_volume "
                "FROM ohlcv WHERE symbol=:s AND interval=:i "
                "AND open_time >= :st AND open_time < :en ORDER BY open_time ASC"
            ),
            {"s": symbol, "i": interval, "st": start, "en": end},
        ).fetchall()

    if not rows:
        raise ValueError(f"No bars found for {symbol} {interval} [{start}, {end})")

    records = []
    for r in rows:
        ot = r[0] if r[0].tzinfo else r[0].replace(tzinfo=timezone.utc)
        ct = r[1] if r[1].tzinfo else r[1].replace(tzinfo=timezone.utc)
        records.append({
            "open_time":   ot,
            "close_time":  ct,
            "open":        float(r[2]),
            "high":        float(r[3]),
            "low":         float(r[4]),
            "close":       float(r[5]),
            "volume":      float(r[6]),
            "quote_volume": float(r[7]),
        })

    df = pd.DataFrame(records)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
    df = df.set_index("open_time").sort_index()
    return df


def _load_funding_df(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Return funding_rate Series indexed by funding_time (UTC)."""
    with session_scope() as sess:
        rows = sess.execute(
            text(
                "SELECT funding_time, funding_rate FROM funding_rates "
                "WHERE symbol=:s AND funding_time >= :st AND funding_time <= :en "
                "ORDER BY funding_time ASC"
            ),
            {"s": symbol, "st": start, "en": end},
        ).fetchall()

    if not rows:
        return pd.DataFrame(columns=["funding_rate"])

    records = []
    for ft, fr in rows:
        if ft.tzinfo is None:
            ft = ft.replace(tzinfo=timezone.utc)
        records.append({"funding_time": ft, "funding_rate": float(fr)})

    df = pd.DataFrame(records)
    df["funding_time"] = pd.to_datetime(df["funding_time"], utc=True)
    df = df.set_index("funding_time").sort_index()
    return df


def _load_all_fundings(symbol: str, start: datetime, end: datetime) -> dict:
    """Return dict[datetime -> list[FundingEvent]] for BacktestEngine."""
    with session_scope() as sess:
        rows = sess.execute(
            text(
                "SELECT funding_time, funding_rate FROM funding_rates "
                "WHERE symbol=:s AND funding_time >= :st AND funding_time <= :en "
                "ORDER BY funding_time ASC"
            ),
            {"s": symbol, "st": start, "en": end},
        ).fetchall()

    result: dict = {}
    for ft, fr in rows:
        if ft.tzinfo is None:
            ft = ft.replace(tzinfo=timezone.utc)
        result.setdefault(ft, []).append(
            FundingEvent(funding_time=ft, funding_rate=Decimal(str(fr)))
        )
    return result


def _print_split_table(split_results: list[dict]) -> None:
    hdr = f"  {'SP':>3}  {'TEST RANGE':>22}  {'SHARPE':>7}  {'RET%':>7}  {'N_TR':>4}  {'TH_LO':>7}  {'TH_SH':>7}"
    click.echo(hdr)
    click.echo(f"  {'-' * 64}")
    for sr in split_results:
        res = sr["test_result"]
        ts = sr["test_start"][:10]
        te = sr["test_end"][:10]
        date_range = f"{ts} / {te}"
        click.echo(
            f"  {sr['split_id']:>3}  {date_range:>22}  "
            f"{res.sharpe:>7.2f}  "
            f"{float(res.total_return_pct):>7.2f}  "
            f"{res.n_trades:>4}  "
            f"{sr['th_long']:>7.4f}  "
            f"{sr['th_short']:>7.4f}"
        )


def _print_aggregate(agg: dict, criteria: dict) -> None:
    click.echo(f"  n_splits         : {agg['n_splits']}")
    click.echo(f"  n_trades         : {agg['n_trades']}")
    click.echo(f"  total_return_pct : {agg['total_return_pct']:>9.4f}%")
    click.echo(f"  sharpe           : {agg['sharpe']:>9.4f}")
    click.echo(f"  sortino          : {agg['sortino']:>9.4f}")
    click.echo(f"  calmar           : {agg['calmar']:>9.4f}")
    click.echo(f"  profit_factor    : {agg['profit_factor']:>9.4f}")
    click.echo(f"  win_rate_pct     : {agg['win_rate_pct']:>9.2f}%")
    click.echo(f"  max_dd_pct       : {agg['max_dd_pct']:>9.4f}%")
    click.echo(f"  window_neg_rate  : {agg['window_neg_rate_pct']:>9.2f}%")
    click.echo(f"  bootstrap_ci_95  : [{agg['ci_lo']:.4f}, {agg['ci_hi']:.4f}]")
    click.echo("")
    click.echo("  CRITERIA:")
    all_pass = True
    for crit, passed in criteria.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        click.echo(f"    [{status}] {crit}")
    verdict = "ALL PASS" if all_pass else "NOT ALL PASS"
    click.echo(f"  VERDICT: {verdict}")


@click.command()
@click.option("--symbol",       multiple=True, default=["BTCUSDT", "ETHUSDT"], show_default=True)
@click.option("--interval",     default="1h",         show_default=True)
@click.option("--start",        default="2024-05-22", show_default=True)
@click.option("--end",          default="2026-05-22", show_default=True)
@click.option("--train-days",   default=180, show_default=True, type=int)
@click.option("--val-days",     default=30,  show_default=True, type=int)
@click.option("--test-days",    default=30,  show_default=True, type=int)
@click.option("--step-days",    default=30,  show_default=True, type=int)
@click.option("--embargo-bars", default=8,   show_default=True, type=int)
@click.option("--horizon",      default=4,   show_default=True, type=int)
@click.option("--n-trials",     default=30,  show_default=True, type=int)
@click.option("--cost-bps",     default=12,  show_default=True, type=int)
@click.option("--verbose/--no-verbose", default=True, show_default=True)
def main(
    symbol, interval, start, end,
    train_days, val_days, test_days, step_days, embargo_bars,
    horizon, n_trials, cost_bps, verbose,
):
    start_dt = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    end_dt   = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)

    click.echo(f"ML walk-forward: {', '.join(symbol)}")
    click.echo(f"  period   : {start} to {end} ({interval})")
    click.echo(f"  splits   : train={train_days}d / val={val_days}d / test={test_days}d / step={step_days}d")
    click.echo(f"  embargo  : {embargo_bars} bars")
    click.echo(f"  horizon  : {horizon} bars")
    click.echo(f"  n_trials : {n_trials} per model")
    click.echo(f"  cost_bps : {cost_bps}")
    click.echo("")

    summary_rows = []

    for sym in symbol:
        cross_sym = CROSS_SYMBOL.get(sym, "BTCUSDT")
        click.echo(f"=== {sym} (cross: {cross_sym}) ===")

        t0 = time.time()
        try:
            bars_df       = _load_bars_df(sym,       interval, start_dt, end_dt)
            cross_df      = _load_bars_df(cross_sym, interval, start_dt, end_dt)
            funding_df    = _load_funding_df(sym, start_dt, end_dt)
            all_fundings  = _load_all_fundings(sym, start_dt, end_dt)
        except ValueError as exc:
            click.echo(f"  [ERROR] {exc}", err=True)
            continue

        click.echo(f"  Bars loaded  : {len(bars_df):,} ({sym}) / {len(cross_df):,} ({cross_sym})")
        click.echo(f"  Funding rows : {len(funding_df):,}")

        result = run_ml_walkforward(
            bars_df=bars_df,
            cross_bars_df=cross_df,
            funding_df=funding_df,
            all_fundings=all_fundings,
            target_horizon=horizon,
            train_days=train_days,
            val_days=val_days,
            test_days=test_days,
            step_days=step_days,
            embargo_bars=embargo_bars,
            n_trials=n_trials,
            cost_bps=Decimal(str(cost_bps)),
            verbose=verbose,
        )

        agg      = result["oos_aggregate"]
        criteria = result["criteria"]
        splits   = result["split_results"]

        click.echo("")
        click.echo(f"  Features : {result['n_features']} cols, {result['n_rows_after_dropna']:,} rows")
        click.echo(f"  Splits   : {result['n_splits']}")
        click.echo("")
        _print_split_table(splits)
        click.echo("")
        click.echo("  OOS AGGREGATE:")
        _print_aggregate(agg, criteria)

        elapsed = time.time() - t0
        click.echo(f"  Total elapsed: {elapsed:.0f}s")
        click.echo("")

        all_pass = all(criteria.values())
        summary_rows.append({
            "symbol":   sym,
            "n_splits": result["n_splits"],
            "n_trades": agg["n_trades"],
            "sharpe":   agg["sharpe"],
            "pf":       agg["profit_factor"],
            "dd":       agg["max_dd_pct"],
            "ci_lo":    agg["ci_lo"],
            "verdict":  "ALL PASS" if all_pass else "NOT ALL PASS",
        })

    if len(summary_rows) > 1:
        click.echo("=== SUMMARY TABLE ===")
        hdr = f"  {'SYM':>8}  {'N_SP':>4}  {'N_TR':>5}  {'SHARPE':>7}  {'PF':>5}  {'DD%':>7}  {'CI_LO':>7}  VERDICT"
        click.echo(hdr)
        click.echo(f"  {'-' * 70}")
        for row in summary_rows:
            click.echo(
                f"  {row['symbol']:>8}  {row['n_splits']:>4}  {row['n_trades']:>5}  "
                f"{row['sharpe']:>7.3f}  {row['pf']:>5.3f}  "
                f"{row['dd']:>7.3f}  {row['ci_lo']:>7.4f}  {row['verdict']}"
            )


if __name__ == "__main__":
    main()
