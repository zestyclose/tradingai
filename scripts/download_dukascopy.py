"""Download historical H1 forex candles from Dukascopy (free, no API key)."""
import sys
from datetime import datetime, timedelta, timezone

import click

from tradingai.data.dukascopy_client import DB_TO_DUKA
from tradingai.data.dukascopy_ingestor import ingest_historical_dukascopy
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_INSTRUMENTS = list(DB_TO_DUKA.keys())  # EUR_USD, GBP_USD, USD_JPY, USD_CHF, ...


@click.command()
@click.option(
    "--instruments", "-i", multiple=True,
    help="DB-format instruments (e.g. EUR_USD) or Dukascopy names (EURUSD). "
         "Repeat flag for each instrument: -i EUR_USD -i GBP_USD. "
         "Defaults to EUR_USD GBP_USD USD_JPY USD_CHF if omitted.",
)
@click.option("--days", default=None, type=int, help="Number of days back from now.")
@click.option("--start", default=None, type=str, help="Start date YYYY-MM-DD (UTC).")
@click.option("--end", default=None, type=str, help="End date YYYY-MM-DD (UTC).")
@click.option("--no-resume", is_flag=True, default=False, help="Disable resume logic.")
@click.option(
    "--sleep", default=0.3, show_default=True, type=float,
    help="Sleep between day requests (seconds).",
)
def main(instruments, days, start, end, no_resume, sleep):
    now = datetime.now(tz=timezone.utc)

    if days is not None:
        start_dt = now - timedelta(days=days)
        end_dt = now
    elif start and end:
        start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    else:
        raise click.UsageError("Provide either --days or both --start and --end.")

    # Accept either EUR_USD (DB) or EURUSD (Dukascopy) format
    from tradingai.data.dukascopy_client import DUKA_TO_DB
    normalized: list[str] = []
    for inst in instruments:
        if "_" not in inst and inst in DUKA_TO_DB:
            normalized.append(DUKA_TO_DB[inst])
        elif inst in DB_TO_DUKA:
            normalized.append(inst)
        else:
            raise click.UsageError(
                f"Unknown instrument '{inst}'. Supported: {list(DB_TO_DUKA.keys())}"
            )

    targets = normalized if normalized else ["EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF"]

    click.echo(f"Instruments: {targets}")
    click.echo(f"Range: {start_dt.date()} .. {end_dt.date()}")
    click.echo()

    failures = []
    for instrument in targets:
        try:
            log.info("starting dukascopy download",
                     instrument=instrument,
                     start=start_dt.isoformat(), end=end_dt.isoformat())
            ingest_historical_dukascopy(
                instrument=instrument,
                start=start_dt,
                end=end_dt,
                resume=not no_resume,
                sleep_between_days_s=sleep,
            )
            click.echo(f"  {instrument}: done")
        except Exception as exc:
            log.error("download failed", instrument=instrument, error=str(exc))
            failures.append((instrument, str(exc)))
            click.echo(f"  {instrument}: FAILED - {exc}")

    click.echo()
    if failures:
        click.echo("FAILURES:")
        for inst, err in failures:
            click.echo(f"  {inst}: {err}")
        sys.exit(1)

    click.echo(f"All {len(targets)} instrument(s) downloaded successfully.")


if __name__ == "__main__":
    main()
