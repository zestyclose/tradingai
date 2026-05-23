"""Step 6.5 — risk_manager.py tests."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from tradingai.execution.broker_interface import MarketData, Position
from tradingai.execution.risk_manager import RiskManager
from tradingai.execution.strategy_interface import Signal

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _md(bid: str = "100", ask: str = "100.1") -> MarketData:
    return MarketData(
        epic="BTCUSDT", bid=Decimal(bid), ask=Decimal(ask),
        timestamp=T0, last_close=Decimal("100"),
    )


def _sig(direction: str = "BUY", hint: str | None = None, epic: str = "BTCUSDT") -> Signal:
    return Signal(
        epic=epic, direction=direction,
        size_hint=Decimal(hint) if hint else None,
        stop_loss=None, take_profit=None, reason="test",
    )


def _pos(epic: str = "BTCUSDT", direction: str = "BUY") -> Position:
    return Position(
        deal_id="x", epic=epic, direction=direction,
        size=Decimal("0.01"), open_price=Decimal("100"), open_time=T0,
        stop_loss=None, take_profit=None,
        current_price=Decimal("100"), unrealized_pnl=Decimal("0"),
    )


class TestComputeSize:
    def test_uses_size_hint_when_present(self):
        rm = RiskManager()
        size = rm.compute_size(Decimal("10000"), _sig(hint="0.5"), _md())
        assert size == Decimal("0.5")

    def test_pct_based_size_buy_uses_ask(self):
        rm = RiskManager(position_size_pct=Decimal("0.01"))
        size = rm.compute_size(Decimal("10000"), _sig("BUY"), _md(ask="200"))
        assert size == Decimal("10000") * Decimal("0.01") / Decimal("200")

    def test_pct_based_size_sell_uses_bid(self):
        rm = RiskManager(position_size_pct=Decimal("0.01"))
        size = rm.compute_size(Decimal("10000"), _sig("SELL"), _md(bid="150"))
        assert size == Decimal("10000") * Decimal("0.01") / Decimal("150")

    def test_zero_equity_returns_zero(self):
        rm = RiskManager()
        size = rm.compute_size(Decimal("0"), _sig(), _md())
        assert size == Decimal("0")

    def test_zero_price_returns_zero(self):
        rm = RiskManager()
        size = rm.compute_size(Decimal("10000"), _sig(), _md(ask="0"))
        assert size == Decimal("0")

    def test_hint_overrides_pct(self):
        rm = RiskManager(position_size_pct=Decimal("0.5"))  # large pct
        size = rm.compute_size(Decimal("10000"), _sig(hint="0.001"), _md())
        assert size == Decimal("0.001")


class TestCanOpenPosition:
    def test_allow_when_no_positions(self):
        rm = RiskManager()
        ok, reason = rm.can_open_position([], _sig())
        assert ok is True
        assert reason == ""

    def test_deny_max_total_positions(self):
        rm = RiskManager(max_total_positions=2)
        positions = [_pos("A"), _pos("B")]
        ok, reason = rm.can_open_position(positions, _sig("BUY", epic="C"))
        assert ok is False
        assert "max_total_positions" in reason

    def test_deny_max_positions_per_epic(self):
        rm = RiskManager(max_positions_per_epic=1)
        ok, reason = rm.can_open_position([_pos("BTCUSDT")], _sig(epic="BTCUSDT"))
        assert ok is False
        assert "max_positions_per_epic" in reason

    def test_allow_different_epic(self):
        rm = RiskManager(max_positions_per_epic=1)
        ok, _ = rm.can_open_position([_pos("BTCUSDT")], _sig(epic="ETHUSDT"))
        assert ok is True

    def test_close_always_allowed(self):
        rm = RiskManager(max_total_positions=0)
        ok, _ = rm.can_open_position([_pos()] * 10, _sig("CLOSE"))
        assert ok is True

    def test_allow_up_to_limit(self):
        rm = RiskManager(max_positions_per_epic=2)
        ok, _ = rm.can_open_position([_pos("BTCUSDT")], _sig(epic="BTCUSDT"))
        assert ok is True

    def test_deny_at_limit(self):
        rm = RiskManager(max_positions_per_epic=2)
        positions = [_pos("BTCUSDT"), _pos("BTCUSDT")]
        ok, _ = rm.can_open_position(positions, _sig(epic="BTCUSDT"))
        assert ok is False
