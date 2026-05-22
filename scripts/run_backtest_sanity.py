"""Sanity baseline runs: buy-and-hold + 30 random seeds."""
import json
import pathlib
import sys
from datetime import datetime, timezone
from decimal import Decimal

import click
from sqlalchemy import text

from tradingai.backtest.baselines import buy_and_hold_strategy, make_random_strategy
from tradingai.backtest.costs import FeeSchedule, SlippageModel
from tradingai.backtest.engine import BacktestEngine, Bar, FundingEvent
from tradingai.db.session import session_scope
from tradingai.utils.logging import get_logger

log = get_logger(__name__)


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
    return [
        Bar(
            open_time=r[0],
            close_time=r[1],
            open=Decimal(str(r[2])),
            high=Decimal(str(r[3])),
            low=Decimal(str(r[4])),
            close=Decimal(str(r[5])),
            volume=Decimal(str(r[6])),
            quote_volume=Decimal(str(r[7])),
        )
        for r in rows
    ]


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
        # Use tz-aware key
        if ft.tzinfo is None:
            ft = ft.replace(tzinfo=timezone.utc)
        result.setdefault(ft, []).append(FundingEvent(
            funding_time=ft,
            funding_rate=Decimal(str(fr)),
        ))
    return result


@click.command()
@click.option("--symbol", default="BTCUSDT", show_default=True)
@click.option("--interval", default="1m", show_default=True)
@click.option("--start", default="2026-03-01", show_default=True)
@click.option("--end", default="2026-05-01", show_default=True)
@click.option("--random-seeds", default=30, show_default=True, type=int)
def main(symbol, interval, start, end, random_seeds):
    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    click.echo(f"\nLoading bars: {symbol} {interval} {start} -> {end}")
    bars = _load_bars(symbol, interval, start_dt, end_dt)
    fundings = _load_fundings(symbol, start_dt, end_dt)
    click.echo(f"  {len(bars)} bars, {sum(len(v) for v in fundings.values())} funding events")

    if not bars:
        click.echo("ERROR: no bars found for range", err=True)
        sys.exit(1)

    fee_schedule = FeeSchedule()
    slippage = SlippageModel()
    engine = BacktestEngine(initial_cash=Decimal("10000"),
                            fee_schedule=fee_schedule,
                            slippage_model=slippage)

    # ── Buy-and-hold ──
    click.echo("\n-- BUY AND HOLD --")
    bah_result = engine.run(bars, buy_and_hold_strategy, fundings)

    first_close = bars[0].close
    last_close = bars[-1].close
    expected_raw_pct = (last_close / first_close - Decimal("1")) * Decimal("100")
    taker_cost = fee_schedule.taker_bps * Decimal("2") / Decimal("100")
    expected_pct = expected_raw_pct - taker_cost

    diff = abs(bah_result.total_return_pct - expected_pct)

    click.echo(f"  first_close      = {first_close}")
    click.echo(f"  last_close       = {last_close}")
    click.echo(f"  expected_pct     = {expected_pct:.6f}%")
    click.echo(f"  actual_pct       = {bah_result.total_return_pct:.6f}%")
    click.echo(f"  diff             = {diff:.6f}%")
    click.echo(f"  initial_equity   = {bah_result.initial_equity}")
    click.echo(f"  final_equity     = {bah_result.final_equity:.4f}")
    click.echo(f"  total_fees       = {bah_result.total_fees:.4f}")
    click.echo(f"  total_funding    = {bah_result.total_funding:.6f}")
    click.echo(f"  n_trades         = {bah_result.n_trades}")
    click.echo(f"  max_drawdown_pct = {bah_result.max_drawdown_pct:.4f}%")
    click.echo(f"  sharpe           = {bah_result.sharpe}")

    # ── Random strategies ──
    click.echo(f"\n-- RANDOM {random_seeds} SEEDS --")
    random_returns = []
    random_trades = []
    for seed in range(1, random_seeds + 1):
        strat = make_random_strategy(seed)
        r = engine.run(bars, strat, fundings)
        random_returns.append(float(r.total_return_pct))
        random_trades.append(r.n_trades)

    mean_ret = sum(random_returns) / len(random_returns)
    variance = sum((x - mean_ret) ** 2 for x in random_returns) / len(random_returns)
    import math
    std_ret = math.sqrt(variance)
    min_ret = min(random_returns)
    max_ret = max(random_returns)
    mean_ntrades = sum(random_trades) / len(random_trades)

    click.echo(f"  mean_return      = {mean_ret:.6f}%")
    click.echo(f"  stdev_return     = {std_ret:.6f}%")
    click.echo(f"  min_return       = {min_ret:.6f}%")
    click.echo(f"  max_return       = {max_ret:.6f}%")
    click.echo(f"  mean_n_trades    = {mean_ntrades:.1f}")

    if mean_ret > 0:
        click.echo("\n  SUSPICIOUS: mean random return > 0 -- check engine for look-ahead or accounting bug")
    else:
        click.echo("\n  OK: mean random return is negative (costs dominate, as expected)")

    # ── Save results ──
    out_dir = pathlib.Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "backtest_sanity_results.json"

    results = {
        "symbol": symbol,
        "interval": interval,
        "start": start,
        "end": end,
        "n_bars": len(bars),
        "buy_and_hold": {
            "expected_pct": float(expected_pct),
            "actual_pct": float(bah_result.total_return_pct),
            "diff_pct": float(diff),
            "initial_equity": float(bah_result.initial_equity),
            "final_equity": float(bah_result.final_equity),
            "total_fees": float(bah_result.total_fees),
            "total_funding": float(bah_result.total_funding),
            "n_trades": bah_result.n_trades,
        },
        "random": {
            "n_seeds": random_seeds,
            "mean_return_pct": mean_ret,
            "stdev_return_pct": std_ret,
            "min_return_pct": min_ret,
            "max_return_pct": max_ret,
            "mean_n_trades": mean_ntrades,
            "suspicious": mean_ret > 0,
        },
    }
    out_path.write_text(json.dumps(results, indent=2))
    click.echo(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
