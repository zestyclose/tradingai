from typing import List, Tuple


class KlineBatchError(Exception):
    pass


def validate_kline_batch(batch: List[dict], interval_ms: int) -> None:
    """Validate a batch of kline dicts before DB commit. Raises KlineBatchError on any violation."""
    if not batch:
        raise KlineBatchError("batch is empty")

    open_times = [row["open_time_ms"] for row in batch]

    # monotonic open_times
    for i in range(1, len(open_times)):
        if open_times[i] <= open_times[i - 1]:
            raise KlineBatchError(
                f"open_times not strictly monotonic at index {i}: "
                f"{open_times[i-1]} >= {open_times[i]}"
            )

    # spacing == interval_ms (gap check)
    for i in range(1, len(open_times)):
        spacing = open_times[i] - open_times[i - 1]
        if spacing != interval_ms:
            raise KlineBatchError(
                f"gap at index {i}: expected spacing {interval_ms}ms, got {spacing}ms "
                f"(open_times {open_times[i-1]} -> {open_times[i]})"
            )

    for i, row in enumerate(batch):
        o = row["open"]
        h = row["high"]
        lo = row["low"]
        c = row["close"]
        ot_ms = row["open_time_ms"]
        ct_ms = row["close_time_ms"]

        if h < lo:
            raise KlineBatchError(f"row {i} (open_time={ot_ms}): high {h} < low {lo}")
        if lo > o:
            raise KlineBatchError(f"row {i} (open_time={ot_ms}): low {lo} > open {o}")
        if lo > c:
            raise KlineBatchError(f"row {i} (open_time={ot_ms}): low {lo} > close {c}")
        if h < o:
            raise KlineBatchError(f"row {i} (open_time={ot_ms}): high {h} < open {o}")
        if h < c:
            raise KlineBatchError(f"row {i} (open_time={ot_ms}): high {h} < close {c}")
        if ct_ms <= ot_ms:
            raise KlineBatchError(
                f"row {i} (open_time={ot_ms}): close_time {ct_ms} <= open_time {ot_ms}"
            )

        volume = row.get("volume")
        quote_volume = row.get("quote_volume")
        trades = row.get("trades")
        if volume is not None and volume < 0:
            raise KlineBatchError(f"row {i} (open_time={ot_ms}): volume {volume} < 0")
        if quote_volume is not None and quote_volume < 0:
            raise KlineBatchError(
                f"row {i} (open_time={ot_ms}): quote_volume {quote_volume} < 0"
            )
        if trades is not None and trades < 0:
            raise KlineBatchError(f"row {i} (open_time={ot_ms}): trades {trades} < 0")


def find_gaps(open_times_ms_sorted: List[int], interval_ms: int) -> List[Tuple[int, int]]:
    """Return list of (gap_start_ms, gap_end_ms) where a gap exists in the sequence."""
    if len(open_times_ms_sorted) < 2:
        return []
    gaps: List[Tuple[int, int]] = []
    for i in range(1, len(open_times_ms_sorted)):
        spacing = open_times_ms_sorted[i] - open_times_ms_sorted[i - 1]
        if spacing > interval_ms:
            gaps.append((open_times_ms_sorted[i - 1], open_times_ms_sorted[i]))
    return gaps
