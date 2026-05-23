"""Step 6.8 — event_loop.py tests."""
from __future__ import annotations

import os
from datetime import datetime, date, timezone, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
import pytest_asyncio
from dotenv import load_dotenv

from tradingai.execution.broker_interface import (
    AccountInfo, Bar, Fill, OrderResult, Position,
)
from tradingai.execution.event_loop import TradingEventLoop
from tradingai.execution.kill_switch import KillSwitch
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


def _account(equity: str = "10000") -> AccountInfo:
    eq = Decimal(equity)
    return AccountInfo(balance=eq, equity=eq, available=eq, used_margin=Decimal("0"), currency="USD")


def _bar(t: datetime = T0) -> Bar:
    return Bar(
        epic="BTCUSDT", open=Decimal("100"), high=Decimal("105"),
        low=Decimal("95"), close=Decimal("100"), volume=Decimal("10"),
        open_time=t, close_time=t + timedelta(hours=1), resolution="1h",
    )


def _make_broker(bars: list[Bar], account: AccountInfo | None = None) -> MagicMock:
    acc = account or _account()
    broker = MagicMock()
    broker.connect = AsyncMock()
    broker.disconnect = AsyncMock()
    broker.get_account_info = AsyncMock(return_value=acc)
    broker.get_positions = AsyncMock(return_value=[])
    broker.close_position = AsyncMock(return_value=OrderResult(
        success=True, deal_id="x", deal_ref="",
        fill_price=Decimal("100"), fill_time=T0,
        error_code=None, error_message=None,
    ))
    broker._fills = []

    async def fake_subscribe(epic, resolution, callback):
        for bar in bars:
            await callback(bar)

    broker.subscribe_bars = fake_subscribe
    return broker


def _make_strategy(signals_per_bar: list[Signal] | None = None) -> MagicMock:
    strat = MagicMock()
    strat.name = "test_strategy"
    strat.on_bar = AsyncMock(return_value=signals_per_bar or [])
    strat.on_fill = AsyncMock()
    return strat


def _make_executor(result: OrderResult | None = None) -> MagicMock:
    ex = MagicMock()
    ex.execute_signal = AsyncMock(return_value=result or OrderResult(
        success=True, deal_id="d-001", deal_ref="r",
        fill_price=Decimal("100"), fill_time=T0,
        error_code=None, error_message=None,
    ))
    return ex


def _make_ks(triggered: bool = False, reason: str | None = None, tmp_path: Path | None = None) -> KillSwitch:
    flag = (tmp_path or Path("data")) / "kill_trading.flag"
    ks = KillSwitch(
        max_drawdown_pct=Decimal("0.10"),
        daily_loss_limit_pct=Decimal("0.05"),
        max_consecutive_errors=5,
        manual_flag_path=flag,
    )
    return ks


# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_event_loop_processes_all_bars(persist):
    bars = [_bar(T0 + timedelta(hours=i)) for i in range(5)]
    broker = _make_broker(bars)
    strat = _make_strategy()
    ex = _make_executor()
    ks = _make_ks()

    loop = TradingEventLoop(broker, strat, ex, ks, persist, "BTCUSDT")
    await loop.run()

    assert loop._bar_count == 5
    assert strat.on_bar.call_count == 5


@pytest.mark.asyncio
async def test_event_loop_saves_equity_snapshots(persist):
    bars = [_bar(T0 + timedelta(hours=i)) for i in range(3)]
    broker = _make_broker(bars)
    loop = TradingEventLoop(broker, _make_strategy(), _make_executor(), _make_ks(), persist, "BTCUSDT")
    await loop.run()

    curve = await persist.get_equity_curve()
    assert len(curve) == 3  # snapshot_every_n_bars=1


@pytest.mark.asyncio
async def test_event_loop_calls_broker_connect_disconnect(persist):
    broker = _make_broker([])
    loop = TradingEventLoop(broker, _make_strategy(), _make_executor(), _make_ks(), persist, "BTCUSDT")
    await loop.run()

    broker.connect.assert_called_once()
    broker.disconnect.assert_called_once()


@pytest.mark.asyncio
async def test_kill_switch_halts_processing(persist, tmp_path):
    # Manual flag kills after bar 2
    flag = tmp_path / "kill.flag"
    ks = KillSwitch(
        max_drawdown_pct=Decimal("0.50"),
        daily_loss_limit_pct=Decimal("0.50"),
        max_consecutive_errors=100,
        manual_flag_path=flag,
    )
    bars = [_bar(T0 + timedelta(hours=i)) for i in range(10)]
    broker = _make_broker(bars)

    call_count = 0
    original_subscribe = broker.subscribe_bars.__wrapped__ if hasattr(broker.subscribe_bars, "__wrapped__") else None

    async def controlled_subscribe(epic, resolution, callback):
        nonlocal call_count
        for i, bar in enumerate(bars):
            if i == 2:
                flag.touch()
            await callback(bar)
            call_count += 1

    broker.subscribe_bars = controlled_subscribe
    loop = TradingEventLoop(broker, _make_strategy(), _make_executor(), ks, persist, "BTCUSDT")
    await loop.run()

    assert loop._halted is True
    assert loop._halt_reason == "manual_flag"


@pytest.mark.asyncio
async def test_strategy_signals_forwarded_to_executor(persist):
    sig = Signal("BTCUSDT", "BUY", Decimal("0.01"), None, None, "test")
    bars = [_bar()]
    broker = _make_broker(bars)
    strat = _make_strategy([sig])
    ex = _make_executor()

    loop = TradingEventLoop(broker, strat, ex, _make_ks(), persist, "BTCUSDT")
    await loop.run()

    ex.execute_signal.assert_called_once()
    call_args = ex.execute_signal.call_args
    assert call_args[0][0] == sig  # first positional = signal


@pytest.mark.asyncio
async def test_empty_bars_no_snapshots(persist):
    broker = _make_broker([])
    loop = TradingEventLoop(broker, _make_strategy(), _make_executor(), _make_ks(), persist, "BTCUSDT")
    await loop.run()

    curve = await persist.get_equity_curve()
    assert len(curve) == 0
    assert loop._bar_count == 0


@pytest.mark.asyncio
async def test_snapshot_every_n_bars(persist):
    bars = [_bar(T0 + timedelta(hours=i)) for i in range(10)]
    broker = _make_broker(bars)
    loop = TradingEventLoop(
        broker, _make_strategy(), _make_executor(), _make_ks(), persist,
        "BTCUSDT", snapshot_every_n_bars=5,
    )
    await loop.run()

    curve = await persist.get_equity_curve()
    assert len(curve) == 2  # bars 5 and 10


@pytest.mark.asyncio
async def test_strategy_error_increments_error_count(persist):
    bars = [_bar()]
    broker = _make_broker(bars)
    strat = _make_strategy()
    strat.on_bar = AsyncMock(side_effect=RuntimeError("strategy broke"))

    loop = TradingEventLoop(broker, strat, _make_executor(), _make_ks(), persist, "BTCUSDT")
    await loop.run()

    assert loop._error_count >= 1
