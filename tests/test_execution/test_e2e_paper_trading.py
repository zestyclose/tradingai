"""Step 6.9 — E2E paper trading tests (C2, C3, C11)."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from decimal import Decimal

import pytest
import pytest_asyncio
from dotenv import load_dotenv

from tradingai.execution.event_loop import TradingEventLoop
from tradingai.execution.kill_switch import KillSwitch
from tradingai.execution.mock_broker import MockBroker
from tradingai.execution.order_executor import OrderExecutor
from tradingai.execution.persistence import PaperTradingPersistence
from tradingai.execution.risk_manager import RiskManager
from tradingai.strategies.buy_and_hold import BuyAndHold
from tradingai.strategies.donchian import Donchian
from tradingai.strategies.random_entry import RandomEntry

load_dotenv()

UTC = timezone.utc

_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
_PORT = os.getenv("POSTGRES_PORT", "5432")
_DB   = os.getenv("POSTGRES_DB", "tradingai")
_USER = os.getenv("POSTGRES_USER", "postgres")
_PASS = os.getenv("POSTGRES_PASSWORD", "")
DB_URL = f"postgresql://{_USER}:{_PASS}@{_HOST}:{_PORT}/{_DB}"

_PAPER_TABLES = [
    "paper_equity_snapshots", "paper_fills",
    "paper_positions", "paper_orders", "paper_signals",
]


@pytest_asyncio.fixture
async def persist():
    p = PaperTradingPersistence(DB_URL)
    await p.connect()
    for t in _PAPER_TABLES:
        await p.pool.execute(f"TRUNCATE {t} CASCADE")
    yield p
    for t in _PAPER_TABLES:
        await p.pool.execute(f"TRUNCATE {t} CASCADE")
    await p.disconnect()


def _make_broker(
    epic: str,
    start: datetime,
    end: datetime,
    persist: PaperTradingPersistence,
    *,
    slippage_bps: str = "0",
    spread_bps: str = "0",
    seed: int = 42,
) -> MockBroker:
    return MockBroker(
        initial_balance=Decimal("10000"),
        db_url=DB_URL,
        replay_start=start,
        replay_end=end,
        replay_symbols=[epic],
        resolution="1h",
        slippage_bps=Decimal(slippage_bps),
        spread_bps=Decimal(spread_bps),
        latency_ms_mean=0,
        latency_ms_std=0,
        rejection_probability=0.0,
        replay_speed=1000000,
        seed=seed,
        persistence=persist,
    )


# ---------------------------------------------------------------------------
# C2: buy_and_hold BTC 3 months — deterministic PnL check
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_e2e_buy_and_hold_btc_3_months(persist):
    start = datetime(2024, 6, 1, tzinfo=UTC)
    end   = datetime(2024, 9, 1, tzinfo=UTC)

    # Same query used by MockBroker to load bars
    expected_bars = await persist.pool.fetch(
        """
        SELECT close FROM ohlcv
        WHERE symbol = 'BTCUSDT' AND interval = '1h'
          AND open_time >= $1 AND open_time <= $2
        ORDER BY open_time ASC
        """,
        start, end,
    )
    assert len(expected_bars) > 100, "Not enough BTCUSDT data in test range"

    first_close = Decimal(str(expected_bars[0]["close"]))
    last_close  = Decimal(str(expected_bars[-1]["close"]))
    # With 0 slippage/spread: buy fill = first_close, close fill = last_close
    expected_pnl = Decimal("0.01") * (last_close - first_close)

    broker   = _make_broker("BTCUSDT", start, end, persist)
    strategy = BuyAndHold(size=Decimal("0.01"))
    executor = OrderExecutor(broker, RiskManager(), persist, strategy_name="buy_and_hold")

    loop = TradingEventLoop(
        broker, strategy, executor, KillSwitch(), persist, "BTCUSDT", "1h"
    )
    await loop.run()

    open_fills  = [f for f in broker._fills if f.fill_type == "OPEN"]
    close_fills = [f for f in broker._fills if f.fill_type in ("CLOSE", "STOP_LOSS", "TAKE_PROFIT")]

    # Exactly 1 entry, exactly 1 exit — no intermediate trades
    assert len(open_fills) == 1, f"Expected 1 OPEN fill, got {len(open_fills)}"
    assert len(close_fills) == 1, f"Expected 1 CLOSE fill, got {len(close_fills)}"

    # PnL within 0.01% (Decimal quantization tolerance only)
    actual_pnl = sum(
        f.realized_pnl for f in broker._fills if f.realized_pnl is not None
    )
    if expected_pnl != Decimal("0"):
        pnl_diff_pct = abs(actual_pnl - expected_pnl) / abs(expected_pnl)
        assert pnl_diff_pct < Decimal("0.0001"), (
            f"PnL mismatch: actual={actual_pnl:.6f}, expected={expected_pnl:.6f}"
        )

    # Bars processed == DB row count
    assert loop._bar_count == len(expected_bars)

    # Equity snapshots: 1 per bar (snapshot_every_n_bars=1 by default)
    curve = await persist.get_equity_curve()
    assert len(curve) == len(expected_bars)


# ---------------------------------------------------------------------------
# C3: random_entry ETH 1 month — trade count bounds + reproducibility
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_e2e_random_entry_eth_1_month(persist):
    start = datetime(2024, 6, 1, tzinfo=UTC)
    end   = datetime(2024, 7, 1, tzinfo=UTC)

    async def _run_once():
        for t in _PAPER_TABLES:
            await persist.pool.execute(f"TRUNCATE {t} CASCADE")
        broker   = _make_broker("ETHUSDT", start, end, persist, slippage_bps="1")
        strategy = RandomEntry(entry_prob=0.05, hold_bars=10, seed=42)
        executor = OrderExecutor(broker, RiskManager(), persist, strategy_name="random_entry")
        loop = TradingEventLoop(
            broker, strategy, executor, KillSwitch(), persist, "ETHUSDT", "1h"
        )
        await loop.run()
        curve = await persist.get_equity_curve()
        return broker._fills, curve

    fills1, curve1 = await _run_once()
    fills2, curve2 = await _run_once()

    open_fills_1 = [f for f in fills1 if f.fill_type == "OPEN"]
    trade_count  = len(open_fills_1)

    assert 5 <= trade_count <= 50, f"Unexpected trade count: {trade_count}"

    # Reproducibility: both runs produce the same equity curve
    assert len(curve1) == len(curve2), (
        f"Equity curve length differs: {len(curve1)} vs {len(curve2)}"
    )
    for i, (s1, s2) in enumerate(zip(curve1, curve2)):
        assert Decimal(str(s1["equity"])) == Decimal(str(s2["equity"])), (
            f"Equity differs at snapshot {i}"
        )
        assert Decimal(str(s1["balance"])) == Decimal(str(s2["balance"])), (
            f"Balance differs at snapshot {i}"
        )


# ---------------------------------------------------------------------------
# C11: donchian smoke — no exception, equity curve in DB, at least 1 trade
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_end_to_end_smoke(persist):
    start = datetime(2024, 6, 1, tzinfo=UTC)
    end   = datetime(2024, 7, 1, tzinfo=UTC)

    broker   = _make_broker("BTCUSDT", start, end, persist)
    strategy = Donchian(period=20)
    executor = OrderExecutor(broker, RiskManager(), persist, strategy_name="donchian")

    loop = TradingEventLoop(
        broker, strategy, executor, KillSwitch(), persist, "BTCUSDT", "1h"
    )

    # Must complete without raising
    await loop.run()

    # Equity curve must be persisted
    curve = await persist.get_equity_curve()
    assert len(curve) > 0, "No equity snapshots saved"

    # At least 1 trade executed
    open_fills = [f for f in broker._fills if f.fill_type == "OPEN"]
    assert len(open_fills) >= 1, "Donchian executed no trades in 30 days of BTC data"
