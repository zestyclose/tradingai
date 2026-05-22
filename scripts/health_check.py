"""Health check: validate DB contents and compare spot price with last close."""
import sys
from datetime import timezone

import click
import httpx
from sqlalchemy import text

from tradingai.config import get_settings
from tradingai.data.oanda_ingestor import is_weekend_gap
from tradingai.data.oanda_client import GRANULARITY_SECONDS
from tradingai.data.validators import find_gaps
from tradingai.db.session import session_scope
from tradingai.utils.logging import get_logger

log = get_logger(__name__)


def _fetch_mark_price(symbol: str) -> float | None:
    settings = get_settings()
    try:
        resp = httpx.get(
            f"{settings.binance_base_url}/fapi/v1/premiumIndex",
            params={"symbol": symbol},
            timeout=10.0,
        )
        resp.raise_for_status()
        return float(resp.json()["markPrice"])
    except Exception as exc:
        log.warning("failed to fetch mark price", symbol=symbol, error=str(exc))
        return None


@click.command()
@click.option(
    "--spot-check-tolerance-pct",
    default=5.0,
    show_default=True,
    type=float,
    help="Max allowed % diff between DB last close and live mark price",
)
def main(spot_check_tolerance_pct: float) -> None:
    issues: list[str] = []

    with session_scope() as sess:
        series = sess.execute(
            text("SELECT DISTINCT symbol, interval FROM ohlcv ORDER BY symbol, interval")
        ).fetchall()

    if not series:
        click.echo("No data in ohlcv table.")
        sys.exit(1)

    click.echo(f"\n{'Symbol':<12} {'Interval':<8} {'Rows':>10} {'First open_time':>28} {'Last open_time':>28} {'OHLC violations':>16} {'Gaps':>6}")
    click.echo("-" * 110)

    symbols_seen: dict[str, float] = {}

    for symbol, interval in series:
        with session_scope() as sess:
            stats = sess.execute(
                text(
                    "SELECT COUNT(*), MIN(open_time), MAX(open_time) "
                    "FROM ohlcv WHERE symbol = :s AND interval = :i"
                ),
                {"s": symbol, "i": interval},
            ).fetchone()

            row_count, first_time, last_time = stats

            violation_count = sess.execute(
                text(
                    "SELECT COUNT(*) FROM ohlcv "
                    "WHERE symbol = :s AND interval = :i "
                    "AND (high < low OR low > open OR low > close OR high < open OR high < close)"
                ),
                {"s": symbol, "i": interval},
            ).scalar()

            open_times_raw = sess.execute(
                text(
                    "SELECT EXTRACT(EPOCH FROM open_time)::BIGINT * 1000 "
                    "FROM ohlcv WHERE symbol = :s AND interval = :i "
                    "ORDER BY open_time ASC"
                ),
                {"s": symbol, "i": interval},
            ).fetchall()

            last_close = sess.execute(
                text(
                    "SELECT close FROM ohlcv WHERE symbol = :s AND interval = :i "
                    "ORDER BY open_time DESC LIMIT 1"
                ),
                {"s": symbol, "i": interval},
            ).scalar()

        open_times_ms = [int(r[0]) for r in open_times_raw]

        from tradingai.data.binance_ingestor import INTERVAL_MS
        interval_ms = INTERVAL_MS.get(interval)
        gap_list = find_gaps(open_times_ms, interval_ms) if interval_ms else []
        gap_count = len(gap_list)

        if violation_count > 0:
            issues.append(f"{symbol}/{interval}: {violation_count} OHLC violations")
        if gap_count > 0:
            issues.append(f"{symbol}/{interval}: {gap_count} gaps found")

        click.echo(
            f"{symbol:<12} {interval:<8} {row_count:>10} {str(first_time):>28} {str(last_time):>28} "
            f"{'OK' if violation_count == 0 else str(violation_count) + ' VIOLATION':>16} {gap_count:>6}"
        )

        if symbol not in symbols_seen and last_close is not None:
            symbols_seen[symbol] = float(last_close)

    click.echo()
    click.echo(f"{'Symbol':<12} {'DB Last Close':>16} {'Mark Price':>16} {'Diff %':>10} {'Status':>10}")
    click.echo("-" * 70)

    for symbol, last_close_val in symbols_seen.items():
        mark = _fetch_mark_price(symbol)
        if mark is None:
            click.echo(f"{symbol:<12} {last_close_val:>16.4f} {'N/A':>16} {'N/A':>10} {'WARN':>10}")
            issues.append(f"{symbol}: could not fetch live mark price")
            continue
        diff_pct = abs(mark - last_close_val) / last_close_val * 100
        status = "OK" if diff_pct <= spot_check_tolerance_pct else "FAIL"
        click.echo(
            f"{symbol:<12} {last_close_val:>16.4f} {mark:>16.4f} {diff_pct:>9.2f}% {status:>10}"
        )
        if status == "FAIL":
            issues.append(
                f"{symbol}: spot diff {diff_pct:.2f}% > tolerance {spot_check_tolerance_pct}%"
            )

    # --- Funding rates section ---
    click.echo()
    click.echo(f"\n{'Symbol':<12} {'Count':>8} {'First funding_time':>30} {'Last funding_time':>30} {'Spacing anomalies':>18}")
    click.echo("-" * 102)

    with session_scope() as sess:
        funding_symbols = sess.execute(
            text("SELECT DISTINCT symbol FROM funding_rates ORDER BY symbol")
        ).fetchall()

    for (fsymbol,) in funding_symbols:
        with session_scope() as sess:
            fstats = sess.execute(
                text("SELECT COUNT(*), MIN(funding_time), MAX(funding_time) "
                     "FROM funding_rates WHERE symbol = :s"),
                {"s": fsymbol},
            ).fetchone()

            ftimes_raw = sess.execute(
                text("SELECT EXTRACT(EPOCH FROM funding_time)::BIGINT * 1000 "
                     "FROM funding_rates WHERE symbol = :s ORDER BY funding_time ASC"),
                {"s": fsymbol},
            ).fetchall()

        fcount, ffirst, flast = fstats
        ftimes_ms = [int(r[0]) for r in ftimes_raw]

        spacing_anomalies = 0
        expected_ms = 8 * 3600 * 1000  # 28800000
        tolerance_ms = 60 * 1000       # 60s
        for i in range(1, len(ftimes_ms)):
            diff = ftimes_ms[i] - ftimes_ms[i - 1]
            if abs(diff - expected_ms) > tolerance_ms:
                spacing_anomalies += 1

        spacing_str = "OK" if spacing_anomalies == 0 else f"{spacing_anomalies} ANOMALY"
        click.echo(
            f"{fsymbol:<12} {fcount:>8} {str(ffirst):>30} {str(flast):>30} {spacing_str:>18}"
        )
        if spacing_anomalies > 0:
            issues.append(f"funding {fsymbol}: {spacing_anomalies} spacing anomalies")

    # --- Forex candles section ---
    click.echo()
    click.echo(f"\n{'Instrument':<14} {'Gran':<6} {'Rows':>8} {'First open_time':>28} {'Last open_time':>28} {'OHLC viol':>10} {'Unexpected gaps':>16}")
    click.echo("-" * 116)

    with session_scope() as sess:
        forex_series = sess.execute(
            text("SELECT DISTINCT instrument, granularity FROM forex_candles ORDER BY instrument, granularity")
        ).fetchall()

    for instrument, granularity in forex_series:
        with session_scope() as sess:
            fstats = sess.execute(
                text(
                    "SELECT COUNT(*), MIN(open_time), MAX(open_time) "
                    "FROM forex_candles WHERE instrument = :i AND granularity = :g"
                ),
                {"i": instrument, "g": granularity},
            ).fetchone()

            viol_count = sess.execute(
                text(
                    "SELECT COUNT(*) FROM forex_candles "
                    "WHERE instrument = :i AND granularity = :g "
                    "AND (mid_high < mid_low "
                    "OR mid_high < mid_open OR mid_high < mid_close "
                    "OR mid_low > mid_open OR mid_low > mid_close "
                    "OR bid_open > mid_open OR mid_open > ask_open)"
                ),
                {"i": instrument, "g": granularity},
            ).scalar()

            open_times_raw = sess.execute(
                text(
                    "SELECT open_time FROM forex_candles "
                    "WHERE instrument = :i AND granularity = :g "
                    "ORDER BY open_time ASC"
                ),
                {"i": instrument, "g": granularity},
            ).fetchall()

        fcount, ffirst, flast = fstats
        open_times = [r[0] for r in open_times_raw]

        interval_s = GRANULARITY_SECONDS.get(granularity)
        unexpected_gaps = 0
        if interval_s and len(open_times) > 1:
            for i in range(1, len(open_times)):
                t1 = open_times[i - 1]
                t2 = open_times[i]
                if t1.tzinfo is None:
                    t1 = t1.replace(tzinfo=timezone.utc)
                if t2.tzinfo is None:
                    t2 = t2.replace(tzinfo=timezone.utc)
                from datetime import timedelta
                gap_s = int((t2 - t1).total_seconds())
                if gap_s != interval_s and not is_weekend_gap(t1, t2, interval_s):
                    unexpected_gaps += 1

        click.echo(
            f"{instrument:<14} {granularity:<6} {fcount:>8} {str(ffirst):>28} {str(flast):>28} "
            f"{'OK' if viol_count == 0 else str(viol_count) + ' VIOL':>10} "
            f"{'OK' if unexpected_gaps == 0 else str(unexpected_gaps) + ' GAPS':>16}"
        )

        if viol_count > 0:
            issues.append(f"forex {instrument}/{granularity}: {viol_count} OHLC violations")
        if unexpected_gaps > 0:
            issues.append(f"forex {instrument}/{granularity}: {unexpected_gaps} unexpected gaps")

    click.echo()
    if issues:
        click.echo("ISSUES FOUND:")
        for issue in issues:
            click.echo(f"  - {issue}")
        sys.exit(1)
    else:
        click.echo("ALL GREEN")
        sys.exit(0)


if __name__ == "__main__":
    main()
