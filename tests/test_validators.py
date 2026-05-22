"""Tests for data validators. Must all pass before any data ingestion."""
from decimal import Decimal

import pytest

from tradingai.data.validators import KlineBatchError, find_gaps, validate_kline_batch

INTERVAL_MS = 60_000  # 1 minute


def _make_row(
    open_time_ms: int,
    close_time_ms: int = None,
    o: str = "100",
    h: str = "110",
    lo: str = "90",
    c: str = "105",
    volume: str = "10",
    quote_volume: str = "1000",
    trades: int = 50,
) -> dict:
    if close_time_ms is None:
        close_time_ms = open_time_ms + INTERVAL_MS - 1
    return {
        "open_time_ms": open_time_ms,
        "close_time_ms": close_time_ms,
        "open": Decimal(o),
        "high": Decimal(h),
        "low": Decimal(lo),
        "close": Decimal(c),
        "volume": Decimal(volume),
        "quote_volume": Decimal(quote_volume),
        "trades": trades,
    }


def _make_batch(n: int, start_ms: int = 0) -> list[dict]:
    return [_make_row(start_ms + i * INTERVAL_MS) for i in range(n)]


# --- 1. Valid batch passes ---
def test_valid_batch_passes():
    batch = _make_batch(3)
    validate_kline_batch(batch, INTERVAL_MS)  # should not raise


# --- 2. Empty batch fails ---
def test_empty_batch_fails():
    with pytest.raises(KlineBatchError, match="empty"):
        validate_kline_batch([], INTERVAL_MS)


# --- 3. Gap in sequence fails ---
def test_gap_fails():
    batch = [
        _make_row(0),
        _make_row(60_000),
        _make_row(180_000),  # gap: skipped 120_000
    ]
    with pytest.raises(KlineBatchError, match="gap"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 4. Non-monotonic open_times fails ---
def test_non_monotonic_fails():
    batch = [
        _make_row(60_000),
        _make_row(0),  # goes backwards
    ]
    with pytest.raises(KlineBatchError, match="monot"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 5. high < low fails ---
def test_high_less_than_low_fails():
    batch = [_make_row(0, h="80", lo="90")]  # high < low
    with pytest.raises(KlineBatchError, match="high.*low"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 6. low > open fails ---
def test_low_greater_than_open_fails():
    batch = [_make_row(0, o="85", h="110", lo="90")]  # low(90) > open(85)
    with pytest.raises(KlineBatchError, match="low.*open"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 7. high < close fails ---
def test_high_less_than_close_fails():
    batch = [_make_row(0, h="100", lo="90", c="110")]  # high(100) < close(110)
    with pytest.raises(KlineBatchError, match="high.*close"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 8. volume negative fails ---
def test_volume_negative_fails():
    batch = [_make_row(0, volume="-1")]
    with pytest.raises(KlineBatchError, match="volume"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 9. find_gaps: empty list returns no gaps ---
def test_find_gaps_empty():
    assert find_gaps([], INTERVAL_MS) == []


# --- 10. find_gaps: no gap ---
def test_find_gaps_no_gap():
    times = [0, 60_000, 120_000, 180_000]
    assert find_gaps(times, INTERVAL_MS) == []


# --- 11. find_gaps: one gap ---
def test_find_gaps_one_gap():
    times = [0, 60_000, 180_000, 240_000]  # gap at 60k -> 180k
    gaps = find_gaps(times, INTERVAL_MS)
    assert len(gaps) == 1
    assert gaps[0] == (60_000, 180_000)


# --- 12. low > close fails ---
def test_low_greater_than_close_fails():
    # open=106 so low<=open passes; low(106) > close(105) is the first violation
    batch = [_make_row(0, o="106", lo="106", c="105", h="110")]
    with pytest.raises(KlineBatchError, match="low.*close"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 13. close_time <= open_time fails ---
def test_close_time_lte_open_time_fails():
    batch = [_make_row(open_time_ms=1000, close_time_ms=500)]
    with pytest.raises(KlineBatchError, match="close_time"):
        validate_kline_batch(batch, INTERVAL_MS)


# --- 14. trades negative fails ---
def test_trades_negative_fails():
    batch = [_make_row(0, trades=-1)]
    with pytest.raises(KlineBatchError, match="trades"):
        validate_kline_batch(batch, INTERVAL_MS)
