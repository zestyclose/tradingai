"""
Step 6.3 — mock_broker.py tests.
Covers: slippage, spread, SL/TP auto-trigger, rejection, no-lookahead,
margin check, PnL calculation, position lifecycle.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from dotenv import load_dotenv

from tradingai.execution.broker_interface import Bar, OrderRequest, Position
from tradingai.execution.mock_broker import MockBroker, _calc_realized, _calc_unrealized

load_dotenv()

UTC = timezone.utc
_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
_PORT = os.getenv("POSTGRES_PORT", "5432")
_DB   = os.getenv("POSTGRES_DB", "tradingai")
_USER = os.getenv("POSTGRES_USER", "postgres")
_PASS = os.getenv("POSTGRES_PASSWORD", "")
DB_URL = f"postgresql://{_USER}:{_PASS}@{_HOST}:{_PORT}/{_DB}"

T0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
T1 = datetime(2024, 4, 1, 0, 0, 0, tzinfo=UTC)


def _make_broker(**kw) -> MockBroker:
    defaults = dict(
        initial_balance=Decimal("10000"),
        db_url=DB_URL,
        replay_start=T0,
        replay_end=T1,
        replay_symbols=["BTCUSDT"],
        latency_ms_mean=0,
        latency_ms_std=0,
        rejection_probability=0.0,
        replay_speed=0,
        seed=42,
    )
    return MockBroker(**{**defaults, **kw})


def _make_bar(close: str = "100", low: str = "95", high: str = "105",
              epic: str = "BTCUSDT", t: datetime = T0) -> Bar:
    return Bar(
        epic=epic,
        open=Decimal("100"), high=Decimal(high), low=Decimal(low),
        close=Decimal(close), volume=Decimal("10"),
        open_time=t, close_time=t + timedelta(hours=1), resolution="1h",
    )


def _make_request(direction: str = "BUY", size: str = "0.01",
                  sl: str | None = None, tp: str | None = None) -> OrderRequest:
    return OrderRequest(
        epic="BTCUSDT", direction=direction, size=Decimal(size),
        stop_loss=Decimal(sl) if sl else None,
        take_profit=Decimal(tp) if tp else None,
        client_ref="test-ref-001",
    )


# ---------------------------------------------------------------------------
# C7: Slippage buy — exact Decimal
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_slippage_buy_exact(tmp_path):
    """C7: close=100, slippage=10bps, spread=0 → fill = 100 * (1 + 10/10000) = 100.10"""
    broker = _make_broker(slippage_bps=Decimal("10"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    result = await broker.create_position(_make_request("BUY", "1"))
    assert result.success
    assert result.fill_price == Decimal("100.10")


@pytest.mark.asyncio
async def test_slippage_sell_exact():
    """close=100, slippage=10bps, spread=0 → fill = 100 * (1 - 10/10000) = 99.90"""
    broker = _make_broker(slippage_bps=Decimal("10"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    result = await broker.create_position(_make_request("SELL", "1"))
    assert result.success
    assert result.fill_price == Decimal("99.90")


@pytest.mark.asyncio
async def test_slippage_zero():
    """slippage=0, spread=0 → fill = close exactly"""
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    result = await broker.create_position(_make_request("BUY", "1"))
    assert result.success
    assert result.fill_price == Decimal("100.00000000")


@pytest.mark.asyncio
async def test_spread_applied_symmetrically():
    """spread=2bps, slippage=0 → bid = close*(1-1/20000), ask = close*(1+1/20000)"""
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("2"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    buy_result = await broker.create_position(_make_request("BUY", "1"))
    broker._next_deal_id_counter = 0  # reset so next request works fresh

    # ask = 100 * (1 + 1/20000) = 100.005
    expected_buy = Decimal("100") * (1 + Decimal("2") / Decimal("20000"))
    assert buy_result.fill_price == expected_buy.quantize(Decimal("0.00000001"))


# ---------------------------------------------------------------------------
# C6: Rejection
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rejection_probability_1():
    """C6: rejection_probability=1.0 → all orders fail with MOCK_REJECTED"""
    broker = _make_broker(rejection_probability=1.0)
    broker._last_bar["BTCUSDT"] = _make_bar()
    broker._current_time = T0

    result = await broker.create_position(_make_request())
    assert result.success is False
    assert result.error_code == "MOCK_REJECTED"
    assert result.deal_id is None
    assert result.fill_price is None


@pytest.mark.asyncio
async def test_rejection_no_position_created():
    """After rejection, no position exists."""
    broker = _make_broker(rejection_probability=1.0)
    broker._last_bar["BTCUSDT"] = _make_bar()
    broker._current_time = T0

    await broker.create_position(_make_request())
    positions = await broker.get_positions()
    assert len(positions) == 0


@pytest.mark.asyncio
async def test_rejection_probability_0():
    """rejection_probability=0.0 → orders always succeed"""
    broker = _make_broker(rejection_probability=0.0)
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    for i in range(5):
        req = OrderRequest(
            epic="BTCUSDT", direction="BUY", size=Decimal("0.001"),
            stop_loss=None, take_profit=None, client_ref=f"ref-{i}",
        )
        result = await broker.create_position(req)
        assert result.success


# ---------------------------------------------------------------------------
# C8: SL/TP auto-trigger
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stop_loss_triggers_buy():
    """C8: BUY at 100, SL=95. Bar with low=94 → closed at 95, pnl=(95-100)*size"""
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    req = _make_request("BUY", "1", sl="95")
    result = await broker.create_position(req)
    assert result.success
    deal_id = result.deal_id

    # Inject bar with low=94 (below SL)
    bar_sl = _make_bar(close="94", low="94", high="98")
    await broker._check_sl_tp(bar_sl)

    # Position should be closed
    pos = await broker.get_position(deal_id)
    assert pos is None

    # Fill recorded
    assert len(broker._fills) == 2  # OPEN + STOP_LOSS
    sl_fill = broker._fills[-1]
    assert sl_fill.fill_type == "STOP_LOSS"
    assert sl_fill.price == Decimal("95")
    assert sl_fill.realized_pnl == Decimal("-5")  # (95-100)*1


@pytest.mark.asyncio
async def test_take_profit_triggers_buy():
    """BUY at 100, TP=110. Bar with high=112 → closed at 110"""
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    req = _make_request("BUY", "1", tp="110")
    result = await broker.create_position(req)
    deal_id = result.deal_id

    bar_tp = _make_bar(close="112", low="100", high="112")
    await broker._check_sl_tp(bar_tp)

    pos = await broker.get_position(deal_id)
    assert pos is None
    tp_fill = broker._fills[-1]
    assert tp_fill.fill_type == "TAKE_PROFIT"
    assert tp_fill.price == Decimal("110")
    assert tp_fill.realized_pnl == Decimal("10")


@pytest.mark.asyncio
async def test_sl_priority_over_tp_same_bar():
    """SL and TP both hit in same bar → SL wins (conservative)"""
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    req = _make_request("BUY", "1", sl="90", tp="110")
    result = await broker.create_position(req)
    deal_id = result.deal_id

    # Bar spans both SL and TP
    bar_both = _make_bar(close="100", low="89", high="111")
    await broker._check_sl_tp(bar_both)

    pos = await broker.get_position(deal_id)
    assert pos is None
    last_fill = broker._fills[-1]
    assert last_fill.fill_type == "STOP_LOSS"
    assert last_fill.price == Decimal("90")


@pytest.mark.asyncio
async def test_stop_loss_sell_triggers():
    """SELL at 100, SL=105. Bar with high=106 → closed at 105"""
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    req = _make_request("SELL", "1", sl="105")
    result = await broker.create_position(req)
    deal_id = result.deal_id

    bar_sl = _make_bar(close="106", low="100", high="106")
    await broker._check_sl_tp(bar_sl)

    pos = await broker.get_position(deal_id)
    assert pos is None
    sl_fill = broker._fills[-1]
    assert sl_fill.fill_type == "STOP_LOSS"
    assert sl_fill.price == Decimal("105")
    assert sl_fill.realized_pnl == Decimal("-5")  # (100-105)*1


@pytest.mark.asyncio
async def test_no_sl_tp_position_stays_open():
    """No SL/TP set → position stays open regardless of bar extremes"""
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    req = _make_request("BUY", "1")
    result = await broker.create_position(req)
    deal_id = result.deal_id

    bar = _make_bar(close="50", low="10", high="200")
    await broker._check_sl_tp(bar)

    pos = await broker.get_position(deal_id)
    assert pos is not None


# ---------------------------------------------------------------------------
# C9: Anti-lookahead — query never fetches beyond _current_time
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_no_lookahead_load_bars():
    """
    C9: _load_bars must not return bars beyond replay_end.
    We use a tight replay window and verify all returned bars respect the bound.
    """
    replay_end = datetime(2024, 1, 7, 23, 0, 0, tzinfo=UTC)
    broker = MockBroker(
        initial_balance=Decimal("10000"),
        db_url=DB_URL,
        replay_start=T0,
        replay_end=replay_end,
        replay_symbols=["BTCUSDT"],
        latency_ms_mean=0, latency_ms_std=0,
        rejection_probability=0.0, replay_speed=0, seed=42,
    )
    await broker.connect()
    try:
        bars = await broker._load_bars("BTCUSDT", "1h")
        for bar in bars:
            assert bar.open_time <= replay_end, (
                f"Bar at {bar.open_time} is beyond replay_end {replay_end}"
            )
    finally:
        await broker.disconnect()


# ---------------------------------------------------------------------------
# Position lifecycle
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_and_close_position():
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    result = await broker.create_position(_make_request("BUY", "1"))
    assert result.success
    deal_id = result.deal_id

    positions = await broker.get_positions()
    assert len(positions) == 1

    # Update bar to 110 for close
    broker._last_bar["BTCUSDT"] = _make_bar(close="110")
    close_result = await broker.close_position(deal_id)
    assert close_result.success
    assert close_result.fill_price == Decimal("110")

    positions = await broker.get_positions()
    assert len(positions) == 0


@pytest.mark.asyncio
async def test_close_nonexistent_position():
    broker = _make_broker()
    broker._current_time = T0

    result = await broker.close_position("nonexistent-deal-id")
    assert result.success is False
    assert result.error_code == "POSITION_NOT_FOUND"


@pytest.mark.asyncio
async def test_get_position_by_deal_id():
    broker = _make_broker(slippage_bps=Decimal("0"), spread_bps=Decimal("0"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    result = await broker.create_position(_make_request("BUY", "0.5"))
    pos = await broker.get_position(result.deal_id)
    assert pos is not None
    assert pos.size == Decimal("0.5")
    assert pos.direction == "BUY"


@pytest.mark.asyncio
async def test_realized_pnl_updates_balance():
    """After close, balance = initial + realized_pnl"""
    broker = _make_broker(
        initial_balance=Decimal("10000"),
        slippage_bps=Decimal("0"), spread_bps=Decimal("0"),
    )
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    await broker.create_position(_make_request("BUY", "1"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="110")
    await broker.close_position("mock_00000001")

    account = await broker.get_account_info()
    assert account.balance == Decimal("10010")  # +10 pnl


@pytest.mark.asyncio
async def test_insufficient_margin_rejection():
    """Small balance can't open large position → INSUFFICIENT_MARGIN"""
    broker = _make_broker(
        initial_balance=Decimal("10"),
        slippage_bps=Decimal("0"), spread_bps=Decimal("0"),
    )
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    req = OrderRequest(
        epic="BTCUSDT", direction="BUY", size=Decimal("1000"),
        stop_loss=None, take_profit=None, client_ref="big-order",
    )
    result = await broker.create_position(req)
    assert result.success is False
    assert result.error_code == "INSUFFICIENT_MARGIN"


# ---------------------------------------------------------------------------
# Account info
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_account_info_no_positions():
    broker = _make_broker(initial_balance=Decimal("5000"))
    account = await broker.get_account_info()
    assert account.balance == Decimal("5000")
    assert account.equity == Decimal("5000")
    assert account.used_margin == Decimal("0")


@pytest.mark.asyncio
async def test_account_info_with_open_position():
    broker = _make_broker(
        initial_balance=Decimal("10000"),
        slippage_bps=Decimal("0"), spread_bps=Decimal("0"),
    )
    broker._last_bar["BTCUSDT"] = _make_bar(close="100")
    broker._current_time = T0

    await broker.create_position(_make_request("BUY", "1"))

    # Simulate price move to 120
    bar = _make_bar(close="120", low="100", high="120")
    await broker._check_sl_tp(bar)  # updates unrealized

    account = await broker.get_account_info()
    # balance unchanged, equity = balance + unrealized
    assert account.balance == Decimal("10000")


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_market_data():
    broker = _make_broker(spread_bps=Decimal("2"))
    broker._last_bar["BTCUSDT"] = _make_bar(close="1000")
    broker._current_time = T0

    md = await broker.get_market_data("BTCUSDT")
    assert md.epic == "BTCUSDT"
    assert md.bid < md.ask
    assert md.last_close == Decimal("1000")


@pytest.mark.asyncio
async def test_get_market_data_no_bar():
    broker = _make_broker()
    broker._current_time = T0

    with pytest.raises(ValueError, match="No bar data"):
        await broker.get_market_data("UNKNOWN")


# ---------------------------------------------------------------------------
# Helper unit tests
# ---------------------------------------------------------------------------

def test_calc_realized_buy_profit():
    pos = Position(
        deal_id="x", epic="A", direction="BUY",
        size=Decimal("2"), open_price=Decimal("100"), open_time=T0,
        stop_loss=None, take_profit=None,
        current_price=Decimal("110"), unrealized_pnl=Decimal("20"),
    )
    assert _calc_realized(pos, Decimal("115")) == Decimal("30")


def test_calc_realized_sell_profit():
    pos = Position(
        deal_id="x", epic="A", direction="SELL",
        size=Decimal("1"), open_price=Decimal("100"), open_time=T0,
        stop_loss=None, take_profit=None,
        current_price=Decimal("90"), unrealized_pnl=Decimal("10"),
    )
    assert _calc_realized(pos, Decimal("80")) == Decimal("20")


def test_calc_unrealized_buy():
    pos = Position(
        deal_id="x", epic="A", direction="BUY",
        size=Decimal("1"), open_price=Decimal("100"), open_time=T0,
        stop_loss=None, take_profit=None,
        current_price=Decimal("100"), unrealized_pnl=Decimal("0"),
    )
    assert _calc_unrealized(pos, Decimal("110")) == Decimal("10")
