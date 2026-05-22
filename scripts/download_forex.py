"""Download historical forex candles from OANDA."""
import sys
from datetime import datetime, timedelta, timezone

import click

from tradingai.data.oanda_client import GRANULARITY_SECONDS
from tradingai.data.oanda_ingestor import ingest_historical_forex
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_INSTRUMENTS = ["EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF"]


@click.command()
@click.option(
    "--instruments", multiple=True,
    help="Instruments to download (e.g. EUR_USD). Repeat flag for multiple.",
)
@click.option(
    "--granularity", default="H1", show_default=True,
    type=click.Choice(list(GRANULARITY_SECONDS.keys())),
    help="OANDA granularity.",
)
@click.option("--days", default=None, type=int, help="Number of days back from now.")
@click.option("--start", default=None, type=str, help="Start date YYYY-MM-DD (UTC).")
@click.option("--end", default=None, type=str, help="End date YYYY-MM-DD (UTC).")
@click.option("--no-resume", is_flag=True, default=False, help="Disable resume logic.")
def main(instruments, granularity, days, start, end, no_resume):
    now = datetime.now(tz=timezone.utc)

    if days is not None:
        start_dt = now - timedelta(days=days)
        end_dt = now
    elif start and end:
        start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    else:
        raise click.UsageError("Provide either --days or both --start and --end.")

    targets = list(instruments) if instruments else DEFAULT_INSTRUMENTS

    failures = []
    for instrument in targets:
        try:
            log.info("starting forex download",
                     instrument=instrument, granularity=granularity,
                     start=start_dt.isoformat(), end=end_dt.isoformat())
            ingest_historical_forex(
                instrument=instrument,
                granularity=granularity,
                start=start_dt,
                end=end_dt,
                resume=not no_resume,
            )
        except Exception as exc:
            log.error("download failed", instrument=instrument, error=str(exc))
            failures.append((instrument, str(exc)))

    if failures:
        click.echo("\nFAILURES:")
        for inst, err in failures:
            click.echo(f"  {inst}: {err}")
        sys.exit(1)

    click.echo(f"\nAll {len(targets)} instrument(s) downloaded successfully.")


if __name__ == "__main__":
    main()
