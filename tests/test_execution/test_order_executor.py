"""Step 6.6 — order_executor.py tests."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from dotenv import load_dotenv

from tradingai.execution.broker_interface import (
    AccountInfo, MarketData, OrderResult, Position,
)
from tradingai.execution.order_executor import OrderExecutor
from tradingai.execution.persistence import PaperTradingPersistence
from tradingai.execution.risk_manager import RiskManager
from tradingai.execution.strategy_interface import Signal

load_dotenv()

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
_PORT = os.getenv("POSTGRES_PORT", "5432")
_DB   = os.getenv("POSTGRES_DB", "tradingai")
_USER = os.getenv("POSTGRES_USER", "postgres")
_PASS = os.getenv("POSTGRES_PASSWORD", "")
DB_URL = f"postgresql://{_USER}:{_PASS}@{_HOST}:{_PORT}/{_DB}"


@pytest_asyncio.fixture
async def persist():
    p = PaperTradingPersistence(DB_URL)
    await p.connect()
    for t in ["paper_equity_snapshots", "paper_fills",
               "paper_positions", "paper_orders", "paper_signals"]:
        await p.pool.execute(f"TRUNCATE {t} CASCADE")
    yield p
    for t in ["paper_equity_snapshots", "paper_fills",
               "paper_positions", "paper_orders", "paper_signals"]:
        await p.pool.execute(f"TRUNCATE {t} CASCADE")
    await p.disconnect()


def _account(equity: str = "10000", balance: str = "10000") -> AccountInfo:
    return AccountInfo(
        balance=Decimal(balance), equity=Decimal(equity),
        available=Decimal(equity), used_margin=Decimal("0"), currency="USD",
    )


def _md(bid: str = "100", ask: str = "100") -> MarketData:
    return MarketData(
        epic="BTCUSDT", bid=Decimal(bid), ask=Decimal(ask),
        timestamp=T0, last_close=Decimal("100"),
    )


def _sig(direction: str = "BUY", hint: str = "0.01", epic: str = "BTCUSDT") -> Signal:
    return Signal(
        epic=epic, direction=direction,
        size_hint=Decimal(hint), stop_loss=None, take_profit=None, reason="test",
    )


def _pos(deal_id: str = "d-001", epic: str = "BTCUSDT") -> Position:
    return Position(
        deal_id=deal_id, epic=epic, direction="BUY",
        size=Decimal("0.01"), open_price=Decimal("100"), open_time=T0,
        stop_loss=None, take_profit=None,
        current_price=Decimal("100"), unrealized_pnl=Decimal("0"),
    )


def _ok_result(deal_id: str = "deal-001") -> OrderResult:
    return OrderResult(
        success=True, deal_id=deal_id, deal_ref="ref",
        fill_price=Decimal("100"), fill_time=T0,
        error_code=None, error_message=None,
    )


def _fail_result(error_code: str = "MOCK_REJECTED") -> OrderResult:
    return OrderResult(
        success=False, deal_id=None, deal_ref="ref",
        fill_price=None, fill_time=None,
        error_code=error_code, error_message="failed",
    )


def _make_broker(result: OrderResult | None = None, close_result: OrderResult | None = None) -> MagicMock:
    broker = MagicMock()
    broker.get_market_data = AsyncMock(return_value=_md())
    broker.create_position = AsyncMock(return_value=result or _ok_result())
    broker.close_position = AsyncMock(return_value=close_result or _ok_result())
    broker.get_positions = AsyncMock(return_value=[])
    return broker


# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_execute_buy_signal_success(persist):
    broker = _make_broker()
    rm = RiskManager()
    ex = OrderExecutor(broker, rm, persist, strategy_name="test")

    result = await ex.execute_signal(_sig("BUY"), [], _account())
    assert result is not None
    assert result.success is True

    # DB: signal + order FILLED
    rows = await persist.pool.fetch("SELECT * FROM paper_signals")
    assert len(rows) == 1
    orders = await persist.pool.fetch("SELECT status FROM paper_orders")
    assert orders[0]["status"] == "FILLED"


@pytest.mark.asyncio
async def test_execute_rejected_order(persist):
    broker = _make_broker(result=_fail_result("MOCK_REJECTED"))
    ex = OrderExecutor(broker, RiskManager(), persist)

    result = await ex.execute_signal(_sig(), [], _account())
    assert result.success is False
    orders = await persist.pool.fetch("SELECT status FROM paper_orders")
    assert orders[0]["status"] == "REJECTED"


@pytest.mark.asyncio
async def test_execute_blocked_by_risk(persist):
    rm = RiskManager(max_positions_per_epic=1)
    ex = OrderExecutor(_make_broker(), rm, persist)

    result = await ex.execute_signal(_sig(epic="BTCUSDT"), [_pos()], _account())
    assert result is None
    orders = await persist.pool.fetch("SELECT * FROM paper_orders")
    assert len(orders) == 0  # no order saved when risk blocks


@pytest.mark.asyncio
async def test_execute_close_signal(persist):
    broker = _make_broker()
    ex = OrderExecutor(broker, RiskManager(), persist)

    close_sig = Signal(
        epic="BTCUSDT", direction="CLOSE",
        size_hint=None, stop_loss=None, take_profit=None, reason="manual",
    )
    result = await ex.execute_signal(close_sig, [_pos()], _account())
    assert result is not None
    broker.close_position.assert_called_once_with("d-001")


@pytest.mark.asyncio
async def test_execute_close_no_position(persist):
    ex = OrderExecutor(_make_broker(), RiskManager(), persist)
    close_sig = Signal("BTCUSDT", "CLOSE", None, None, None, "x")
    result = await ex.execute_signal(close_sig, [], _account())
    assert result is None


@pytest.mark.asyncio
async def test_no_retry_on_logical_rejection(persist):
    broker = _make_broker(result=_fail_result("INSUFFICIENT_MARGIN"))
    ex = OrderExecutor(broker, RiskManager(), persist)

    await ex.execute_signal(_sig(), [], _account())
    # Only 1 attempt, not 3
    assert broker.create_position.call_count == 1


@pytest.mark.asyncio
async def test_retry_on_transient_error(persist):
    from tradingai.execution.order_executor import _TRANSIENT_ERRORS
    transient_code = next(iter(_TRANSIENT_ERRORS))
    fail = _fail_result(transient_code)
    broker = _make_broker(result=fail)

    with patch("tradingai.execution.order_executor.asyncio.sleep", new_callable=AsyncMock):
        ex = OrderExecutor(broker, RiskManager(), persist)
        result = await ex.execute_signal(_sig(), [], _account())

    assert broker.create_position.call_count == 3
    assert result.success is False


@pytest.mark.asyncio
async def test_zero_size_skips_order(persist):
    rm = RiskManager(position_size_pct=Decimal("0"))
    sig = Signal("BTCUSDT", "BUY", None, None, None, "x")  # no hint, pct=0
    ex = OrderExecutor(_make_broker(), rm, persist)

    result = await ex.execute_signal(sig, [], _account())
    assert result is None


@pytest.mark.asyncio
async def test_signal_saved_to_db(persist):
    broker = _make_broker()
    ex = OrderExecutor(broker, RiskManager(), persist, strategy_name="donchian")

    await ex.execute_signal(_sig(), [], _account())
    rows = await persist.pool.fetch("SELECT strategy_name FROM paper_signals")
    assert rows[0]["strategy_name"] == "donchian"
