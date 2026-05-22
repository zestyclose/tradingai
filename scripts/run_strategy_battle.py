"""
Strategy battle: Donchian vs Bollinger vs MACross on 2y 1h data.
Walk-forward 180d train / 30d test, rolling 30d step.

Usage:
    python scripts/run_strategy_battle.py
    python scripts/run_strategy_battle.py --symbol BTCUSDT --symbol ETHUSDT
"""
import json
import math
import pathlib
import sys
from datetime import datetime, timezone
from decimal import Decimal
from typing import Callable

import click
from sqlalchemy import text

from tradingai.backtest.costs import FeeSchedule, SlippageModel
from tradingai.backtest.engine import BacktestEngine, Bar, FundingEvent
from tradingai.db.session import session_scope
from tradingai.evaluation.bootstrap import bootstrap_sharpe_ci
from tradingai.evaluation.walkforward import walk_forward
from tradingai.strategy.bollinger import BollingerMeanReversionStrategy, BollingerParams
from tradingai.strategy.donchian import DonchianBreakoutStrategy, DonchianParams
from tradingai.strategy.macross import MACrossStrategy, MACrossParams
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

# ============================================================
# Param grids — 6 combos each
# ============================================================

DONCHIAN_GRID: list[DonchianParams] = [
    DonchianParams(
        entry_lookback=el,
        exit_lookback=xl,
        atr_lookback=24,
        atr_min_pct=Decimal("0.005"),
        position_size_pct=Decimal("0.20"),
    )
    for el in [24, 48, 96]
    for xl in [12, 24]
]

BOLLINGER_GRID: list[BollingerParams] = [
    BollingerParams(
        lookback=lb,
        entry_zscore=Decimal(ez),
        exit_zscore=Decimal("0.5"),
        atr_lookback=24,
        atr_min_pct=Decimal("0.005"),
        position_size_pct=Decimal("0.20"),
    )
    for lb in [20, 50]
    for ez in ["2.0", "2.5", "3.0"]
]

MACROSS_GRID: list[MACrossParams] = [
    MACrossParams(
        fast_lookback=fast,
        slow_lookback=slow,
        atr_lookback=24,
        atr_min_pct=Decimal("0.005"),
        position_size_pct=Decimal("0.20"),
        allow_short=allow_short,
    )
    for fast, slow in [(10, 30), (20, 50), (50, 200)]
    for allow_short in [True, False]
]

STRATEGIES: dict[str, tuple[list, Callable]] = {
    "donchian":  (DONCHIAN_GRID,  lambda p: DonchianBreakoutStrategy(p)),
    "bollinger": (BOLLINGER_GRID, lambda p: BollingerMeanReversionStrategy(p)),
    "macross":   (MACROSS_GRID,   lambda p: MACrossStrategy(p)),
}


def _load_bars(symbol, interval, start, end) -> list[Bar]:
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
            open=Decimal(str(r[2])), high=Decimal(str(r[3])),
            low=Decimal(str(r[4])),  close=Decimal(str(r[5])),
            volume=Decimal(str(r[6])), quote_volume=Decimal(str(r[7])),
        ))
    return out


def _load_fundings(symbol, start, end) -> dict:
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


def _bar_returns(equity_curve) -> list[Decimal]:
    rets = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1].equity
        curr = equity_curve[i].equity
        if prev > Decimal("0"):
            rets.append((curr - prev) / prev)
    return rets


def _aggregate(windows) -> dict:
    """Compute OOS aggregate metrics from a list of WalkForwardWindow."""
    all_returns: list[Decimal] = []
    all_pnls: list[Decimal] = []
    n_trades_total = 0
    n_windows_pos = 0
    max_dd = Decimal("0")
    initial = Decimal("10000")
    final = initial

    for w in windows:
        tr = w.test_result
        rets = _bar_returns(tr.equity_curve)
        all_returns.extend(rets)
        for trade in tr.trades:
            all_pnls.append(trade.pnl)
        n_trades_total += tr.n_trades
        if tr.total_return_pct > Decimal("0"):
            n_windows_pos += 1
        if tr.max_drawdown_pct < max_dd:
            max_dd = tr.max_drawdown_pct
        final = final * (Decimal("1") + tr.total_return_pct / Decimal("100"))

    n = len(all_returns)
    n_windows = len(windows)

    if n >= 2:
        mean_r = sum(all_returns, Decimal("0")) / Decimal(n)
        var = sum((r - mean_r) ** 2 for r in all_returns) / Decimal(n)
        std = var.sqrt() if var > Decimal("0") else Decimal("0")
        sharpe = (mean_r / std * Decimal("525600").sqrt()) if std > Decimal("0") else Decimal("0")

        neg = [r for r in all_returns if r < Decimal("0")]
        if neg:
            down_var = sum(r ** 2 for r in neg) / Decimal(len(neg))
            down_std = down_var.sqrt()
            sortino = (mean_r / down_std * Decimal("525600").sqrt()) if down_std > Decimal("0") else Decimal("0")
        else:
            sortino = Decimal("999") if mean_r > Decimal("0") else Decimal("0")
    else:
        sharpe = sortino = Decimal("0")

    total_return_pct = (final - initial) / initial * Decimal("100")
    ann_return_pct = (sum(all_returns, Decimal("0")) / Decimal(n) * Decimal("8760") * Decimal("100")) if n > 0 else Decimal("0")
    calmar = ann_return_pct / abs(max_dd) if max_dd < Decimal("0") else Decimal("0")

    gross_profit = sum((p for p in all_pnls if p > Decimal("0")), Decimal("0"))
    gross_loss = abs(sum((p for p in all_pnls if p <= Decimal("0")), Decimal("0")))
    profit_factor = gross_profit / gross_loss if gross_loss > Decimal("0") else Decimal("0")

    wins = sum(1 for p in all_pnls if p > Decimal("0"))
    win_rate = Decimal(wins) / Decimal(n_trades_total) * Decimal("100") if n_trades_total > 0 else Decimal("0")

    window_neg_rate = (1.0 - n_windows_pos / n_windows) * 100 if n_windows > 0 else 100.0

    ci_lo = ci_hi = Decimal("0")
    if len(all_returns) >= 2:
        ci_lo, ci_hi = bootstrap_sharpe_ci(all_returns, n_resamples=5000, seed=42)

    return {
        "n_windows":        n_windows,
        "n_trades":         n_trades_total,
        "total_return_pct": total_return_pct,
        "sharpe":           sharpe,
        "sortino":          sortino,
        "calmar":           calmar,
        "profit_factor":    profit_factor,
        "win_rate_pct":     win_rate,
        "max_dd_pct":       max_dd,
        "window_neg_rate":  Decimal(str(round(window_neg_rate, 2))),
        "ci_lo":            ci_lo,
        "ci_hi":            ci_hi,
    }


def _check_criteria(agg: dict) -> dict:
    """
    [C1] bootstrap_ci_lo > 0
    [C2] n_trades >= 50
    [C3] profit_factor > 1.2
    [C4] max_dd_pct > -25%
    [C5] window_negative_rate < 40%
    """
    return {
        "C1_ci_lo_positive":    agg["ci_lo"] > Decimal("0"),
        "C2_min_50_trades":     agg["n_trades"] >= 50,
        "C3_pf_gt_1.2":         agg["profit_factor"] > Decimal("1.2"),
        "C4_dd_gt_minus25":     agg["max_dd_pct"] > Decimal("-25"),
        "C5_neg_win_lt_40pct":  float(agg["window_neg_rate"]) < 40.0,
    }


def _print_window_table(windows):
    click.echo(f"  {'WIN':>3}  {'TEST RANGE':>22}  {'TRAIN_SH':>8}  {'TEST_SH':>7}  {'RET%':>7}  {'N_TR':>4}  BEST_PARAMS")
    click.echo(f"  {'-'*95}")
    for w in windows:
        tr = w.test_result
        test_sh = tr.sharpe if tr.sharpe is not None else float("nan")
        train_sh = w.train_sharpe if w.train_sharpe is not None else float("nan")
        date_range = f"{w.test_start.strftime('%m-%d')} - {w.test_end.strftime('%m-%d')}"
        p = w.best_params
        param_str = _param_summary(p)
        click.echo(
            f"  {w.window_id:>3}  {date_range:>22}  "
            f"{train_sh:>8.2f}  {test_sh:>7.2f}  "
            f"{float(tr.total_return_pct):>7.2f}  {tr.n_trades:>4}  {param_str}"
        )


def _param_summary(p) -> str:
    if isinstance(p, DonchianParams):
        return f"entry={p.entry_lookback} exit={p.exit_lookback} atr={p.atr_min_pct}"
    elif isinstance(p, BollingerParams):
        return f"lb={p.lookback} ez={p.entry_zscore} atr={p.atr_min_pct}"
    elif isinstance(p, MACrossParams):
        return f"fast={p.fast_lookback} slow={p.slow_lookback} short={p.allow_short}"
    return str(p)


def _print_aggregate(agg: dict, criteria: dict):
    click.echo(f"  total_return_pct : {float(agg['total_return_pct']):>9.4f}%")
    click.echo(f"  sharpe           : {float(agg['sharpe']):>9.4f}")
    click.echo(f"  sortino          : {float(agg['sortino']):>9.4f}")
    click.echo(f"  calmar           : {float(agg['calmar']):>9.4f}")
    click.echo(f"  profit_factor    : {float(agg['profit_factor']):>9.4f}")
    click.echo(f"  win_rate_pct     : {float(agg['win_rate_pct']):>9.2f}%")
    click.echo(f"  max_dd_pct       : {float(agg['max_dd_pct']):>9.4f}%")
    click.echo(f"  n_trades         : {agg['n_trades']:>9}")
    click.echo(f"  window_neg_rate  : {float(agg['window_neg_rate']):>9.2f}%")
    click.echo(f"  bootstrap_ci_95  : [{float(agg['ci_lo']):.4f}, {float(agg['ci_hi']):.4f}]")
    click.echo(f"")
    click.echo(f"  CRITERIA:")
    for crit, passed in criteria.items():
        status = "PASS" if passed else "FAIL"
        click.echo(f"    [{status}] {crit}")


@click.command()
@click.option("--symbol",       multiple=True, default=["BTCUSDT", "ETHUSDT"], show_default=True)
@click.option("--interval",     default="1h",        show_default=True)
@click.option("--start",        default="2024-05-22", show_default=True)
@click.option("--end",          default="2026-05-22", show_default=True)
@click.option("--train-days",   default=180, show_default=True, type=int)
@click.option("--test-days",    default=30,  show_default=True, type=int)
@click.option("--strategies",   default="donchian,bollinger,macross", show_default=True)
def main(symbol, interval, start, end, train_days, test_days, strategies):
    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt   = datetime.strptime(end,   "%Y-%m-%d").replace(tzinfo=timezone.utc)
    strat_names = [s.strip() for s in strategies.split(",")]

    click.echo(f"\n{'='*70}")
    click.echo(f"STRATEGY BATTLE: {', '.join(strat_names)}")
    click.echo(f"Symbols: {', '.join(symbol)}  Interval: {interval}")
    click.echo(f"Period:  {start} -> {end}")
    click.echo(f"Walk-forward: {train_days}d train / {test_days}d test")
    click.echo(f"{'='*70}")

    engine = BacktestEngine(
        initial_cash=Decimal("10000"),
        fee_schedule=FeeSchedule(),
        slippage_model=SlippageModel(),
    )

    all_results = {}
    summary_rows = []

    for sym in symbol:
        click.echo(f"\nLoading {sym} {interval} bars...")
        bars = _load_bars(sym, interval, start_dt, end_dt)
        fundings = _load_fundings(sym, start_dt, end_dt)
        click.echo(f"  {len(bars)} bars  {sum(len(v) for v in fundings.values())} funding events")

        if not bars:
            click.echo(f"  ERROR: no bars for {sym}", err=True)
            continue

        all_results[sym] = {}

        for strat_name in strat_names:
            if strat_name not in STRATEGIES:
                click.echo(f"  Unknown strategy: {strat_name}", err=True)
                continue

            grid, factory = STRATEGIES[strat_name]
            click.echo(f"\n  [{sym}] {strat_name.upper()} — {len(grid)} param combos, running...")

            windows = walk_forward(
                bars=bars,
                fundings_by_time=fundings,
                param_combinations=grid,
                strategy_factory=factory,
                engine=engine,
                train_days=train_days,
                test_days=test_days,
                interval_minutes=60,
            )
            click.echo(f"  {len(windows)} windows completed")

            click.echo(f"\n  PER-WINDOW TABLE")
            _print_window_table(windows)

            agg = _aggregate(windows)
            criteria = _check_criteria(agg)
            n_pass = sum(1 for v in criteria.values() if v)

            click.echo(f"\n  OOS AGGREGATE")
            _print_aggregate(agg, criteria)

            all_results[sym][strat_name] = {
                "agg": {k: float(v) if isinstance(v, Decimal) else v for k, v in agg.items()},
                "criteria": criteria,
                "n_criteria_passed": n_pass,
                "windows": [
                    {
                        "window_id":       w.window_id,
                        "test_start":      w.test_start.isoformat(),
                        "test_end":        w.test_end.isoformat(),
                        "train_sharpe":    w.train_sharpe,
                        "test_sharpe":     w.test_result.sharpe,
                        "test_return_pct": float(w.test_result.total_return_pct),
                        "test_n_trades":   w.test_result.n_trades,
                        "test_max_dd_pct": float(w.test_result.max_drawdown_pct),
                        "best_params":     _param_summary(w.best_params),
                    }
                    for w in windows
                ],
            }
            summary_rows.append((strat_name, sym, agg, criteria, n_pass))

    # ---- Summary table ----
    click.echo(f"\n{'='*70}")
    click.echo("SUMMARY TABLE")
    click.echo(f"{'='*70}")
    click.echo(f"{'STRATEGY':<12}  {'SYMBOL':<8}  {'SHARPE':>7}  {'CI_LOW':>7}  {'N_TR':>5}  {'PF':>5}  {'MAX_DD':>7}  PASS/5")
    click.echo(f"{'-'*70}")
    for strat_name, sym, agg, criteria, n_pass in summary_rows:
        click.echo(
            f"{strat_name:<12}  {sym:<8}  "
            f"{float(agg['sharpe']):>7.3f}  "
            f"{float(agg['ci_lo']):>7.3f}  "
            f"{agg['n_trades']:>5}  "
            f"{float(agg['profit_factor']):>5.2f}  "
            f"{float(agg['max_dd_pct']):>7.2f}%  "
            f"{n_pass}/5"
        )

    # ---- Save JSON ----
    out_dir = pathlib.Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "strategy_battle_results.json"
    out_path.write_text(json.dumps(all_results, indent=2, default=str))
    click.echo(f"\nResults saved -> {out_path}")
    click.echo(f"{'='*70}")


if __name__ == "__main__":
    main()
