"""
Donchian walk-forward: 24-param grid, rolling 30d train / 7d test windows.
Usage:
    python scripts/run_donchian_walkforward.py --symbol BTCUSDT
    python scripts/run_donchian_walkforward.py --symbol ETHUSDT
"""
import json
import pathlib
import sys
from datetime import datetime, timezone
from decimal import Decimal

import click
from sqlalchemy import text

from tradingai.backtest.costs import FeeSchedule, SlippageModel
from tradingai.backtest.engine import BacktestEngine, Bar, FundingEvent
from tradingai.db.session import session_scope
from tradingai.evaluation.bootstrap import bootstrap_sharpe_ci
from tradingai.evaluation.walkforward import walk_forward
from tradingai.strategy.donchian import DonchianBreakoutStrategy, DonchianParams
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

# -- Param grid (24 combinations) --
_PARAM_GRID: list[DonchianParams] = [
    DonchianParams(
        entry_lookback=el,
        exit_lookback=xl,
        atr_lookback=60,
        atr_min_pct=Decimal(atr),
        position_size_pct=Decimal("0.20"),
    )
    for el in [30, 60, 120, 240]
    for xl in [15, 30, 60]
    for atr in ["0.001", "0.002"]
]


def _load_bars(symbol: str, interval: str, start: datetime, end: datetime) -> list[Bar]:
    with session_scope() as sess:
        rows = sess.execute(
            text(
                "SELECT open_time, close_time, open, high, low, close, volume, quote_volume "
                "FROM ohlcv WHERE symbol=:s AND interval=:i "
                "AND open_time >= :st AND open_time < :en ORDER BY open_time ASC"
            ),
            {"s": symbol, "i": interval, "st": start, "en": end},
        ).fetchall()
    out = []
    for r in rows:
        ot = r[0] if r[0].tzinfo else r[0].replace(tzinfo=timezone.utc)
        ct = r[1] if r[1].tzinfo else r[1].replace(tzinfo=timezone.utc)
        out.append(Bar(
            open_time=ot, close_time=ct,
            open=Decimal(str(r[2])),  high=Decimal(str(r[3])),
            low=Decimal(str(r[4])),   close=Decimal(str(r[5])),
            volume=Decimal(str(r[6])), quote_volume=Decimal(str(r[7])),
        ))
    return out


def _load_fundings(symbol: str, start: datetime, end: datetime) -> dict:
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
        result.setdefault(ft, []).append(FundingEvent(
            funding_time=ft, funding_rate=Decimal(str(fr)),
        ))
    return result


def _bar_returns_from_equity(equity_curve) -> list[Decimal]:
    rets = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1].equity
        curr = equity_curve[i].equity
        if prev > Decimal("0"):
            rets.append((curr - prev) / prev)
    return rets


def _fmt_params(p: DonchianParams) -> str:
    return (
        f"entry={p.entry_lookback:3d} exit={p.exit_lookback:3d} "
        f"atr_min={p.atr_min_pct}"
    )


@click.command()
@click.option("--symbol", default="BTCUSDT", show_default=True)
@click.option("--interval", default="1m", show_default=True)
@click.option("--start", default="2026-02-21", show_default=True)
@click.option("--end",   default="2026-05-22", show_default=True)
@click.option("--train-days", default=30, show_default=True, type=int)
@click.option("--test-days",  default=7,  show_default=True, type=int)
@click.option("--bootstrap-samples", default=5000, show_default=True, type=int)
def main(symbol, interval, start, end, train_days, test_days, bootstrap_samples):
    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt   = datetime.strptime(end,   "%Y-%m-%d").replace(tzinfo=timezone.utc)

    click.echo(f"\n{'='*70}")
    click.echo(f"Donchian Walk-Forward: {symbol} {interval}  {start} -> {end}")
    click.echo(f"  param_combinations = {len(_PARAM_GRID)}")
    click.echo(f"  train_days={train_days}  test_days={test_days}")
    click.echo(f"{'='*70}")

    click.echo("\nLoading bars...")
    bars = _load_bars(symbol, interval, start_dt, end_dt)
    fundings = _load_fundings(symbol, start_dt, end_dt)
    click.echo(f"  {len(bars)} bars  {sum(len(v) for v in fundings.values())} funding events")

    if not bars:
        click.echo("ERROR: no bars in DB for the requested range.", err=True)
        sys.exit(1)

    engine = BacktestEngine(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(),
        slippage_model=SlippageModel(),
    )

    click.echo("\nRunning walk-forward (this may take a few minutes)...")
    windows = walk_forward(
        bars=bars,
        fundings_by_time=fundings,
        param_combinations=_PARAM_GRID,
        strategy_factory=lambda p: DonchianBreakoutStrategy(p),
        engine=engine,
        train_days=train_days,
        test_days=test_days,
    )
    click.echo(f"  {len(windows)} windows completed")

    # -- Per-window table --
    click.echo(f"\n{'-'*70}")
    click.echo(f"{'WIN':>3}  {'TEST RANGE':>22}  {'TRAIN_SH':>8}  "
               f"{'TEST_SH':>7}  {'RET%':>7}  {'DD%':>6}  {'N_TR':>4}  BEST_PARAMS")
    click.echo(f"{'-'*70}")

    all_test_returns: list[Decimal] = []
    all_test_sharpes: list[float]   = []
    all_win_results = []

    for w in windows:
        tr = w.test_result
        test_ret  = float(tr.total_return_pct)
        test_sh   = tr.sharpe if tr.sharpe is not None else float("nan")
        test_dd   = float(tr.max_drawdown_pct)
        train_sh  = w.train_sharpe if w.train_sharpe is not None else float("nan")

        bar_rets = _bar_returns_from_equity(tr.equity_curve)
        all_test_returns.extend(bar_rets)
        all_test_sharpes.append(test_sh)

        date_range = (
            f"{w.test_start.strftime('%m-%d')} - {w.test_end.strftime('%m-%d')}"
        )
        click.echo(
            f"{w.window_id:>3}  {date_range:>22}  "
            f"{train_sh:>8.2f}  {test_sh:>7.2f}  "
            f"{test_ret:>7.2f}  {test_dd:>6.2f}  {tr.n_trades:>4}  "
            f"{_fmt_params(w.best_params)}"
        )

        all_win_results.append({
            "window_id":      w.window_id,
            "test_start":     w.test_start.isoformat(),
            "test_end":       w.test_end.isoformat(),
            "train_start":    w.train_start.isoformat(),
            "train_end":      w.train_end.isoformat(),
            "best_params":    {
                "entry_lookback":  w.best_params.entry_lookback,
                "exit_lookback":   w.best_params.exit_lookback,
                "atr_lookback":    w.best_params.atr_lookback,
                "atr_min_pct":     str(w.best_params.atr_min_pct),
                "position_size_pct": str(w.best_params.position_size_pct),
            },
            "train_sharpe":   train_sh,
            "test_sharpe":    test_sh,
            "test_return_pct": test_ret,
            "test_max_dd_pct": test_dd,
            "test_n_trades":   tr.n_trades,
        })

    # -- OOS aggregate --
    n_windows = len(windows)
    valid_sharpes = [s for s in all_test_sharpes if s == s]  # filter nan
    mean_sharpe  = sum(valid_sharpes) / len(valid_sharpes) if valid_sharpes else float("nan")
    mean_return  = sum(r["test_return_pct"] for r in all_win_results) / n_windows
    n_pos        = sum(1 for r in all_win_results if r["test_return_pct"] > 0)
    win_rate_pct = n_pos / n_windows * 100

    click.echo(f"\n{'-'*70}")
    click.echo("OOS AGGREGATE")
    click.echo(f"  windows         : {n_windows}")
    click.echo(f"  mean_test_sharpe: {mean_sharpe:.4f}")
    click.echo(f"  mean_test_return: {mean_return:.4f}%")
    click.echo(f"  window_win_rate : {win_rate_pct:.1f}%  ({n_pos}/{n_windows} positive)")

    # -- Bootstrap CI on OOS Sharpe --
    click.echo(f"\nBootstrap Sharpe CI (n={bootstrap_samples}, 95%)...")
    if len(all_test_returns) >= 2:
        ci_lo, ci_hi = bootstrap_sharpe_ci(
            all_test_returns, n_resamples=bootstrap_samples, seed=42,
        )
        click.echo(f"  CI lower (2.5%) : {float(ci_lo):.4f}")
        click.echo(f"  CI upper (97.5%): {float(ci_hi):.4f}")
        ci_lo_f, ci_hi_f = float(ci_lo), float(ci_hi)
    else:
        click.echo("  Insufficient data for bootstrap CI.")
        ci_lo_f, ci_hi_f = float("nan"), float("nan")

    # -- Red flags --
    click.echo(f"\n{'-'*70}")
    click.echo("RED FLAGS")
    flags = []
    if mean_sharpe < 0:
        flags.append(f"  [!] Mean OOS Sharpe is negative ({mean_sharpe:.3f})")
    if win_rate_pct < 50:
        flags.append(f"  [!] Window win rate < 50% ({win_rate_pct:.1f}%)")
    if ci_hi_f < ci_hi_f or (ci_lo_f == ci_lo_f and ci_lo_f < 0):
        if ci_lo_f == ci_lo_f and ci_lo_f < 0:
            flags.append(f"  [!] Bootstrap CI lower bound < 0 ({ci_lo_f:.3f})")
    total_oos_trades = sum(r["test_n_trades"] for r in all_win_results)
    if total_oos_trades < n_windows * 2:
        flags.append(f"  [!] Very few OOS trades ({total_oos_trades} total, {total_oos_trades/n_windows:.1f}/window avg)")
    if not flags:
        flags.append("  None")
    for f in flags:
        click.echo(f)

    # -- Anomalies / modifications --
    click.echo(f"\n{'-'*70}")
    click.echo("ANOMALIES / MODIFICATIONS")
    click.echo("  None - strategy parameters fixed before OOS; no post-OOS tuning.")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out_dir = pathlib.Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"donchian_walkforward_{symbol}.json"
    payload = {
        "symbol":         symbol,
        "interval":       interval,
        "start":          start,
        "end":            end,
        "n_bars":         len(bars),
        "train_days":     train_days,
        "test_days":      test_days,
        "n_param_combos": len(_PARAM_GRID),
        "windows":        all_win_results,
        "oos_aggregate": {
            "n_windows":         n_windows,
            "mean_test_sharpe":  mean_sharpe,
            "mean_test_return_pct": mean_return,
            "window_win_rate_pct": win_rate_pct,
            "bootstrap_ci_lo":   ci_lo_f,
            "bootstrap_ci_hi":   ci_hi_f,
        },
        "red_flags": [f.strip() for f in flags if f.strip() != "None"],
    }
    out_path.write_text(json.dumps(payload, indent=2))
    click.echo(f"\nResults saved -> {out_path}")
    click.echo(f"{'='*70}")


if __name__ == "__main__":
    main()
