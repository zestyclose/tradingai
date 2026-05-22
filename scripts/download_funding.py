"""Download historical funding rates from Binance Futures."""
import sys
from datetime import datetime, timedelta, timezone

import click

from tradingai.data.funding_ingestor import ingest_funding
from tradingai.utils.logging import get_logger

log = get_logger(__name__)


@click.command()
@click.option("--symbols", multiple=True, required=True, help="Symbols, repeat flag per symbol")
@click.option("--days", default=None, type=int, help="Number of days back from now")
@click.option("--start", default=None, type=str, help="Start date YYYY-MM-DD (UTC)")
@click.option("--end", default=None, type=str, help="End date YYYY-MM-DD (UTC)")
@click.option("--no-resume", is_flag=True, default=False)
def main(symbols, days, start, end, no_resume):
    now = datetime.now(tz=timezone.utc)

    if days is not None:
        start_dt = now - timedelta(days=days)
        end_dt = now
    elif start and end:
        start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    else:
        raise click.UsageError("Provide --days or both --start and --end")

    failures = []
    for symbol in symbols:
        try:
            log.info("downloading funding", symbol=symbol,
                     start=start_dt.isoformat(), end=end_dt.isoformat())
            ingest_funding(symbol=symbol, start=start_dt, end=end_dt, resume=not no_resume)
        except Exception as exc:
            log.error("funding download failed", symbol=symbol, error=str(exc))
            failures.append((symbol, str(exc)))

    if failures:
        click.echo("\nFAILURES:")
        for sym, err in failures:
            click.echo(f"  {sym}: {err}")
        sys.exit(1)

    click.echo(f"\nAll {len(symbols)} symbol(s) downloaded successfully.")


if __name__ == "__main__":
    main()
