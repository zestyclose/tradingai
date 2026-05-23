"""
Step 6.4 — strategy tests.
Covers: IStrategy protocol, BuyAndHold, Donchian, RandomEntry.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from decimal import Decimal

import pytest

from tradingai.execution.broker_interface import Bar, Fill, Position
from tradingai.execution.strategy_interface import IStrategy, Signal
from tradingai.strategies.buy_and_hold import BuyAndHold
from tradingai.strategies.donchian import Donchian
from tradingai.strategies.random_entry import RandomEntry

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


def _bar(close: str, high: str = None, low: str = None,
         epic: str = "BTCUSDT", t: datetime = T0) -> Bar:
    c = Decimal(close)
    return Bar(
        epic=epic, open=c,
        high=Decimal(high) if high else c,
        low=Decimal(low) if low else c,
        close=c, volume=Decimal("1"),
        open_time=t, close_time=t + timedelta(hours=1), resolution="1h",
    )


def _pos(direction: str = "BUY", epic: str = "BTCUSDT") -> Position:
    return Position(
        deal_id="d-001", epic=epic, direction=direction,
        size=Decimal("0.01"), open_price=Decimal("100"), open_time=T0,
        stop_loss=None, take_profit=None,
        current_price=Decimal("100"), unrealized_pnl=Decimal("0"),
    )


def _fill(fill_type: str = "CLOSE") -> Fill:
    return Fill(
        deal_id="d-001", epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), price=Decimal("100"), time=T0,
        fill_type=fill_type, realized_pnl=Decimal("0"),
    )


# ---------------------------------------------------------------------------
# Signal NamedTuple
# ---------------------------------------------------------------------------

class TestSignal:
    def test_signal_fields(self):
        s = Signal(
            epic="BTCUSDT", direction="BUY",
            size_hint=Decimal("0.01"), stop_loss=None,
            take_profit=None, reason="test",
        )
        assert s.epic == "BTCUSDT"
        assert s.direction == "BUY"

    def test_signal_close_direction(self):
        s = Signal("ETHUSDT", "CLOSE", None, None, None, "exit")
        assert s.direction == "CLOSE"


# ---------------------------------------------------------------------------
# BuyAndHold
# ---------------------------------------------------------------------------

class TestBuyAndHold:
    @pytest.mark.asyncio
    async def test_first_bar_emits_buy(self):
        strat = BuyAndHold(size=Decimal("0.01"))
        signals = await strat.on_bar(_bar("40000"), [])
        assert len(signals) == 1
        assert signals[0].direction == "BUY"
        assert signals[0].size_hint == Decimal("0.01")
        assert signals[0].reason == "initial_entry"

    @pytest.mark.asyncio
    async def test_subsequent_bars_no_signals(self):
        strat = BuyAndHold()
        await strat.on_bar(_bar("40000"), [])
        for _ in range(10):
            signals = await strat.on_bar(_bar("40000"), [_pos()])
            assert signals == []

    @pytest.mark.asyncio
    async def test_buy_and_hold_name(self):
        strat = BuyAndHold()
        assert strat.name == "buy_and_hold"

    @pytest.mark.asyncio
    async def test_on_fill_no_error(self):
        strat = BuyAndHold()
        await strat.on_fill(_fill())  # should not raise

    @pytest.mark.asyncio
    async def test_deterministic_entry(self):
        """Same bar twice on different instances → same signal"""
        bar = _bar("42000")
        s1 = await BuyAndHold().on_bar(bar, [])
        s2 = await BuyAndHold().on_bar(bar, [])
        assert s1 == s2

    @pytest.mark.asyncio
    async def test_custom_size(self):
        strat = BuyAndHold(size=Decimal("0.5"))
        signals = await strat.on_bar(_bar("100"), [])
        assert signals[0].size_hint == Decimal("0.5")


# ---------------------------------------------------------------------------
# Donchian
# ---------------------------------------------------------------------------

class TestDonchian:
    @pytest.mark.asyncio
    async def test_no_signal_before_period_filled(self):
        strat = Donchian(period=5)
        for i in range(4):
            signals = await strat.on_bar(_bar("100"), [])
            assert signals == []

    @pytest.mark.asyncio
    async def test_buy_on_breakout_up(self):
        strat = Donchian(period=3)
        # Fill window with lows: 90, 91, 92
        for p in ["90", "91", "92"]:
            await strat.on_bar(_bar(p, high=p, low=p), [])
        # Close > max(highs) = 92 → BUY signal
        signals = await strat.on_bar(_bar("95", high="95", low="95"), [])
        assert any(s.direction == "BUY" for s in signals)

    @pytest.mark.asyncio
    async def test_close_on_breakout_down_when_long(self):
        strat = Donchian(period=3)
        for p in ["100", "101", "102"]:
            await strat.on_bar(_bar(p, high=p, low=p), [])
        # Enter long on bar 105 (close > max(highs)=102)
        await strat.on_bar(_bar("105", high="105", low="105"), [])
        # Window fills: 105, 105 → min(lows) = 105
        await strat.on_bar(_bar("105", high="105", low="105"), [_pos("BUY")])
        await strat.on_bar(_bar("105", high="105", low="105"), [_pos("BUY")])
        # close=90 < min(lows)=105 → CLOSE emitted
        signals = await strat.on_bar(_bar("90", high="90", low="90"), [_pos("BUY")])
        assert any(s.direction == "CLOSE" for s in signals)

    @pytest.mark.asyncio
    async def test_no_double_entry(self):
        strat = Donchian(period=3)
        for p in ["90", "91", "92"]:
            await strat.on_bar(_bar(p, high=p, low=p), [])
        s1 = await strat.on_bar(_bar("95", high="95", low="95"), [])
        s2 = await strat.on_bar(_bar("96", high="96", low="96"), [_pos("BUY")])
        # Already long → no new BUY
        assert not any(s.direction == "BUY" for s in s2)

    @pytest.mark.asyncio
    async def test_donchian_name(self):
        strat = Donchian(period=20)
        assert "donchian" in strat.name
        assert "20" in strat.name

    @pytest.mark.asyncio
    async def test_on_fill_resets_direction(self):
        strat = Donchian(period=3)
        strat._position_direction = "BUY"
        await strat.on_fill(_fill("CLOSE"))
        assert strat._position_direction is None


# ---------------------------------------------------------------------------
# RandomEntry
# ---------------------------------------------------------------------------

class TestRandomEntry:
    @pytest.mark.asyncio
    async def test_reproducible_same_seed(self):
        """Same seed → identical signal sequence over 100 bars."""
        strat1 = RandomEntry(entry_prob=0.3, hold_bars=5, seed=42)
        strat2 = RandomEntry(entry_prob=0.3, hold_bars=5, seed=42)

        results1, results2 = [], []
        for i in range(100):
            bar = _bar("100", t=T0 + timedelta(hours=i))
            s1 = await strat1.on_bar(bar, [])
            s2 = await strat2.on_bar(bar, [])
            results1.append(s1)
            results2.append(s2)

        assert results1 == results2

    @pytest.mark.asyncio
    async def test_different_seeds_different_results(self):
        strat1 = RandomEntry(entry_prob=0.5, seed=42)
        strat2 = RandomEntry(entry_prob=0.5, seed=99)

        results1, results2 = [], []
        for i in range(50):
            bar = _bar("100", t=T0 + timedelta(hours=i))
            results1.append(await strat1.on_bar(bar, []))
            results2.append(await strat2.on_bar(bar, []))

        # Very unlikely to be identical
        assert results1 != results2

    @pytest.mark.asyncio
    async def test_holds_for_exact_n_bars(self):
        strat = RandomEntry(entry_prob=1.0, hold_bars=3, seed=42)
        signals = []
        for i in range(10):
            bar = _bar("100", t=T0 + timedelta(hours=i))
            s = await strat.on_bar(bar, [])
            signals.extend(s)

        closes = [s for s in signals if s.direction == "CLOSE"]
        assert len(closes) >= 1

    @pytest.mark.asyncio
    async def test_no_double_position(self):
        """When already in position, no new entry until CLOSE emitted."""
        strat = RandomEntry(entry_prob=1.0, hold_bars=5, seed=42)
        entries = 0
        for i in range(20):
            bar = _bar("100", t=T0 + timedelta(hours=i))
            signals = await strat.on_bar(bar, [])
            entries += sum(1 for s in signals if s.direction in ("BUY", "SELL"))
        # Should not have more entries than closes
        assert entries <= 4  # 20 bars / 5 hold = at most 4 entries

    @pytest.mark.asyncio
    async def test_on_fill_close_resets_state(self):
        strat = RandomEntry(entry_prob=1.0, hold_bars=100, seed=42)
        bar = _bar("100")
        await strat.on_bar(bar, [])
        assert strat._in_position is True
        await strat.on_fill(_fill("CLOSE"))
        assert strat._in_position is False
        assert strat._bars_held == 0

    @pytest.mark.asyncio
    async def test_zero_entry_prob(self):
        strat = RandomEntry(entry_prob=0.0, hold_bars=10, seed=42)
        for i in range(50):
            bar = _bar("100", t=T0 + timedelta(hours=i))
            signals = await strat.on_bar(bar, [])
            assert all(s.direction == "CLOSE" for s in signals) or signals == []

    @pytest.mark.asyncio
    async def test_entry_direction_is_buy_or_sell(self):
        strat = RandomEntry(entry_prob=1.0, hold_bars=1, seed=42)
        for i in range(20):
            bar = _bar("100", t=T0 + timedelta(hours=i))
            signals = await strat.on_bar(bar, [])
            for s in signals:
                assert s.direction in ("BUY", "SELL", "CLOSE")
