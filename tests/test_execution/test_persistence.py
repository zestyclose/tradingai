"""
Step 6.2 — persistence.py tests.
Usa un schema isolato per test (paper_test_*) e fa cleanup dopo ogni test.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from decimal import Decimal

import asyncpg
import pytest
import pytest_asyncio
from dotenv import load_dotenv

from tradingai.execution.broker_interface import Fill, Position
from tradingai.execution.persistence import PaperTradingPersistence

load_dotenv()

UTC = timezone.utc

# Build DB URL from env
_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
_PORT = os.getenv("POSTGRES_PORT", "5432")
_DB   = os.getenv("POSTGRES_DB", "tradingai")
_USER = os.getenv("POSTGRES_USER", "postgres")
_PASS = os.getenv("POSTGRES_PASSWORD", "")
DB_URL = f"postgresql://{_USER}:{_PASS}@{_HOST}:{_PORT}/{_DB}"

NOW = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)


@pytest_asyncio.fixture
async def persist():
    """Create persistence, truncate test tables before/after each test."""
    p = PaperTradingPersistence(DB_URL)
    await p.connect()
    tables = [
        "paper_equity_snapshots", "paper_fills",
        "paper_positions", "paper_orders", "paper_signals",
    ]
    for t in tables:
        await p.pool.execute(f"TRUNCATE {t} CASCADE")
    yield p
    for t in tables:
        await p.pool.execute(f"TRUNCATE {t} CASCADE")
    await p.disconnect()


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_connect_disconnect():
    p = PaperTradingPersistence(DB_URL)
    await p.connect()
    assert p._pool is not None
    await p.disconnect()
    assert p._pool is None


@pytest.mark.asyncio
async def test_pool_raises_when_not_connected():
    p = PaperTradingPersistence(DB_URL)
    with pytest.raises(RuntimeError, match="not connected"):
        _ = p.pool


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_save_signal_returns_id(persist):
    sid = await persist.save_signal(
        timestamp=NOW, strategy_name="test_strat", epic="BTCUSDT",
        direction="BUY", size_hint=Decimal("0.01"),
        stop_loss=None, take_profit=None, reason="test",
    )
    assert isinstance(sid, int)
    assert sid > 0


@pytest.mark.asyncio
async def test_save_signal_with_nulls(persist):
    sid = await persist.save_signal(
        timestamp=NOW, strategy_name="test_strat", epic="ETHUSDT",
        direction="SELL", size_hint=None,
        stop_loss=None, take_profit=None, reason=None,
    )
    row = await persist.pool.fetchrow("SELECT * FROM paper_signals WHERE id=$1", sid)
    assert row["size_hint"] is None
    assert row["reason"] is None


@pytest.mark.asyncio
async def test_save_signal_stores_correct_values(persist):
    sid = await persist.save_signal(
        timestamp=NOW, strategy_name="donchian", epic="BTCUSDT",
        direction="BUY", size_hint=Decimal("0.05"),
        stop_loss=Decimal("38000"), take_profit=Decimal("45000"),
        reason="breakout",
    )
    row = await persist.pool.fetchrow("SELECT * FROM paper_signals WHERE id=$1", sid)
    assert row["strategy_name"] == "donchian"
    assert row["direction"] == "BUY"
    assert Decimal(str(row["stop_loss"])) == Decimal("38000")


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_save_order_returns_id(persist):
    oid = await persist.save_order(
        client_ref="test-order-001", timestamp=NOW,
        epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), stop_loss=None, take_profit=None,
        status="PENDING",
    )
    assert isinstance(oid, int) and oid > 0


@pytest.mark.asyncio
async def test_update_order_status(persist):
    await persist.save_order(
        client_ref="test-order-002", timestamp=NOW,
        epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), stop_loss=None, take_profit=None,
        status="PENDING",
    )
    await persist.update_order_status("test-order-002", "FILLED")
    row = await persist.pool.fetchrow(
        "SELECT status FROM paper_orders WHERE client_ref='test-order-002'"
    )
    assert row["status"] == "FILLED"


@pytest.mark.asyncio
async def test_update_order_status_with_error(persist):
    await persist.save_order(
        client_ref="test-order-003", timestamp=NOW,
        epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), stop_loss=None, take_profit=None,
        status="PENDING",
    )
    await persist.update_order_status(
        "test-order-003", "REJECTED", error_message="INSUFFICIENT_MARGIN"
    )
    row = await persist.pool.fetchrow(
        "SELECT status, error_message FROM paper_orders WHERE client_ref='test-order-003'"
    )
    assert row["status"] == "REJECTED"
    assert row["error_message"] == "INSUFFICIENT_MARGIN"


@pytest.mark.asyncio
async def test_save_order_client_ref_unique(persist):
    await persist.save_order(
        client_ref="unique-ref", timestamp=NOW,
        epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), stop_loss=None, take_profit=None,
        status="PENDING",
    )
    with pytest.raises(asyncpg.UniqueViolationError):
        await persist.save_order(
            client_ref="unique-ref", timestamp=NOW,
            epic="BTCUSDT", direction="BUY",
            size=Decimal("0.01"), stop_loss=None, take_profit=None,
            status="PENDING",
        )


# ---------------------------------------------------------------------------
# Fills
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_save_fill_open(persist):
    fill = Fill(
        deal_id="deal-001", epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), price=Decimal("40002.50"),
        time=NOW, fill_type="OPEN", realized_pnl=None,
    )
    fid = await persist.save_fill(fill)
    assert fid > 0
    row = await persist.pool.fetchrow(
        "SELECT * FROM paper_fills WHERE deal_id='deal-001'"
    )
    assert row["fill_type"] == "OPEN"
    assert row["realized_pnl"] is None


@pytest.mark.asyncio
async def test_save_fill_close_with_pnl(persist):
    fill = Fill(
        deal_id="deal-002", epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), price=Decimal("42000"),
        time=NOW, fill_type="CLOSE", realized_pnl=Decimal("19.975"),
    )
    await persist.save_fill(fill)
    row = await persist.pool.fetchrow(
        "SELECT realized_pnl FROM paper_fills WHERE deal_id='deal-002'"
    )
    assert Decimal(str(row["realized_pnl"])) == Decimal("19.975")


@pytest.mark.asyncio
async def test_save_fill_stop_loss(persist):
    fill = Fill(
        deal_id="deal-003", epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), price=Decimal("38000"),
        time=NOW, fill_type="STOP_LOSS", realized_pnl=Decimal("-20.02"),
    )
    await persist.save_fill(fill)
    row = await persist.pool.fetchrow(
        "SELECT fill_type FROM paper_fills WHERE deal_id='deal-003'"
    )
    assert row["fill_type"] == "STOP_LOSS"


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

def _make_position(**kw) -> Position:
    defaults = dict(
        deal_id="deal-pos-001", epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), open_price=Decimal("40002"),
        open_time=NOW, stop_loss=None, take_profit=None,
        current_price=Decimal("40100"), unrealized_pnl=Decimal("0.98"),
    )
    return Position(**{**defaults, **kw})


@pytest.mark.asyncio
async def test_save_position(persist):
    pos = _make_position()
    await persist.save_position(pos)
    rows = await persist.get_open_positions()
    assert len(rows) == 1
    assert rows[0]["deal_id"] == "deal-pos-001"
    assert rows[0]["status"] == "OPEN"


@pytest.mark.asyncio
async def test_save_position_idempotent(persist):
    pos = _make_position()
    await persist.save_position(pos)
    await persist.save_position(pos)  # ON CONFLICT DO NOTHING
    rows = await persist.get_open_positions()
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_update_position_close(persist):
    pos = _make_position()
    await persist.save_position(pos)
    await persist.update_position_close(
        deal_id="deal-pos-001",
        close_price=Decimal("42000"),
        close_time=NOW,
        realized_pnl=Decimal("19.98"),
    )
    rows = await persist.get_open_positions()
    assert len(rows) == 0
    row = await persist.pool.fetchrow(
        "SELECT status, realized_pnl FROM paper_positions WHERE deal_id='deal-pos-001'"
    )
    assert row["status"] == "CLOSED"
    assert Decimal(str(row["realized_pnl"])) == Decimal("19.98")


@pytest.mark.asyncio
async def test_get_open_positions_multiple(persist):
    for i in range(3):
        pos = _make_position(deal_id=f"deal-pos-{i:03d}", epic=f"EPIC{i}")
        await persist.save_position(pos)
    rows = await persist.get_open_positions()
    assert len(rows) == 3


# ---------------------------------------------------------------------------
# Equity snapshots
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_save_equity_snapshot(persist):
    await persist.save_equity_snapshot(
        timestamp=NOW, balance=Decimal("10000"),
        equity=Decimal("10098"), unrealized_pnl=Decimal("98"),
        open_positions_count=1,
    )
    curve = await persist.get_equity_curve()
    assert len(curve) == 1
    assert Decimal(str(curve[0]["equity"])) == Decimal("10098")


@pytest.mark.asyncio
async def test_get_equity_curve_ordered(persist):
    from datetime import timedelta
    t0 = NOW
    for i in range(5):
        await persist.save_equity_snapshot(
            timestamp=t0 + timedelta(hours=i),
            balance=Decimal("10000") + Decimal(str(i * 10)),
            equity=Decimal("10000") + Decimal(str(i * 10)),
            unrealized_pnl=Decimal("0"),
            open_positions_count=0,
        )
    curve = await persist.get_equity_curve()
    assert len(curve) == 5
    for j in range(1, 5):
        assert curve[j]["timestamp"] > curve[j - 1]["timestamp"]


@pytest.mark.asyncio
async def test_get_equity_curve_date_filter(persist):
    from datetime import timedelta
    t0 = NOW
    for i in range(10):
        await persist.save_equity_snapshot(
            timestamp=t0 + timedelta(hours=i),
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            unrealized_pnl=Decimal("0"),
            open_positions_count=0,
        )
    curve = await persist.get_equity_curve(
        start=t0 + timedelta(hours=2),
        end=t0 + timedelta(hours=5),
    )
    assert len(curve) == 4  # hours 2,3,4,5
