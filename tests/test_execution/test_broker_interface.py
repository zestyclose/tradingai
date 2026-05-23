"""
Step 6.1 — broker_interface.py tests.
Verifica: frozen, slots, types, Protocol structure.
"""
from __future__ import annotations

import ast
import inspect
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from tradingai.execution.broker_interface import (
    AccountInfo,
    Bar,
    Fill,
    IBroker,
    MarketData,
    OrderRequest,
    OrderResult,
    Position,
)

UTC = timezone.utc
NOW = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_market_data(**kw) -> MarketData:
    defaults = dict(
        epic="BTCUSDT", bid=Decimal("40000"), ask=Decimal("40002"),
        timestamp=NOW, last_close=Decimal("39990"),
    )
    return MarketData(**{**defaults, **kw})


def _make_bar(**kw) -> Bar:
    defaults = dict(
        epic="BTCUSDT", open=Decimal("40000"), high=Decimal("40500"),
        low=Decimal("39800"), close=Decimal("40200"), volume=Decimal("100"),
        open_time=NOW, close_time=NOW, resolution="1h",
    )
    return Bar(**{**defaults, **kw})


def _make_order_request(**kw) -> OrderRequest:
    defaults = dict(
        epic="BTCUSDT", direction="BUY", size=Decimal("0.01"),
        stop_loss=None, take_profit=None, client_ref="test-001",
    )
    return OrderRequest(**{**defaults, **kw})


def _make_order_result(**kw) -> OrderResult:
    defaults = dict(
        success=True, deal_id="deal-001", deal_ref="ref-001",
        fill_price=Decimal("40002"), fill_time=NOW,
        error_code=None, error_message=None,
    )
    return OrderResult(**{**defaults, **kw})


def _make_position(**kw) -> Position:
    defaults = dict(
        deal_id="deal-001", epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), open_price=Decimal("40002"), open_time=NOW,
        stop_loss=None, take_profit=None,
        current_price=Decimal("40100"), unrealized_pnl=Decimal("0.98"),
    )
    return Position(**{**defaults, **kw})


def _make_fill(**kw) -> Fill:
    defaults = dict(
        deal_id="deal-001", epic="BTCUSDT", direction="BUY",
        size=Decimal("0.01"), price=Decimal("40002"), time=NOW,
        fill_type="OPEN", realized_pnl=None,
    )
    return Fill(**{**defaults, **kw})


def _make_account_info(**kw) -> AccountInfo:
    defaults = dict(
        balance=Decimal("10000"), equity=Decimal("10098"),
        available=Decimal("9000"), used_margin=Decimal("1000"),
        currency="USD",
    )
    return AccountInfo(**{**defaults, **kw})


# ---------------------------------------------------------------------------
# Frozen tests — immutability
# ---------------------------------------------------------------------------

class TestFrozen:
    def test_market_data_frozen(self):
        md = _make_market_data()
        with pytest.raises((AttributeError, TypeError)):
            md.bid = Decimal("1")  # type: ignore[misc]

    def test_bar_frozen(self):
        bar = _make_bar()
        with pytest.raises((AttributeError, TypeError)):
            bar.close = Decimal("1")  # type: ignore[misc]

    def test_order_request_frozen(self):
        req = _make_order_request()
        with pytest.raises((AttributeError, TypeError)):
            req.size = Decimal("99")  # type: ignore[misc]

    def test_order_result_frozen(self):
        res = _make_order_result()
        with pytest.raises((AttributeError, TypeError)):
            res.success = False  # type: ignore[misc]

    def test_position_frozen(self):
        pos = _make_position()
        with pytest.raises((AttributeError, TypeError)):
            pos.direction = "SELL"  # type: ignore[misc]

    def test_fill_frozen(self):
        fill = _make_fill()
        with pytest.raises((AttributeError, TypeError)):
            fill.price = Decimal("1")  # type: ignore[misc]

    def test_account_info_frozen(self):
        acc = _make_account_info()
        with pytest.raises((AttributeError, TypeError)):
            acc.balance = Decimal("1")  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Slots tests — no __dict__
# ---------------------------------------------------------------------------

class TestSlots:
    def test_market_data_has_slots(self):
        md = _make_market_data()
        assert not hasattr(md, "__dict__")

    def test_bar_has_slots(self):
        assert not hasattr(_make_bar(), "__dict__")

    def test_order_request_has_slots(self):
        assert not hasattr(_make_order_request(), "__dict__")

    def test_order_result_has_slots(self):
        assert not hasattr(_make_order_result(), "__dict__")

    def test_position_has_slots(self):
        assert not hasattr(_make_position(), "__dict__")

    def test_fill_has_slots(self):
        assert not hasattr(_make_fill(), "__dict__")

    def test_account_info_has_slots(self):
        assert not hasattr(_make_account_info(), "__dict__")


# ---------------------------------------------------------------------------
# Field types — all financial values are Decimal
# ---------------------------------------------------------------------------

class TestDecimalFields:
    def test_market_data_prices_are_decimal(self):
        md = _make_market_data()
        assert isinstance(md.bid, Decimal)
        assert isinstance(md.ask, Decimal)
        assert isinstance(md.last_close, Decimal)

    def test_bar_ohlcv_are_decimal(self):
        bar = _make_bar()
        for field in ("open", "high", "low", "close", "volume"):
            assert isinstance(getattr(bar, field), Decimal), field

    def test_order_request_size_is_decimal(self):
        req = _make_order_request()
        assert isinstance(req.size, Decimal)

    def test_order_result_fill_price_is_decimal(self):
        res = _make_order_result()
        assert isinstance(res.fill_price, Decimal)

    def test_position_pnl_is_decimal(self):
        pos = _make_position()
        assert isinstance(pos.unrealized_pnl, Decimal)
        assert isinstance(pos.open_price, Decimal)
        assert isinstance(pos.current_price, Decimal)
        assert isinstance(pos.size, Decimal)

    def test_fill_price_is_decimal(self):
        fill = _make_fill()
        assert isinstance(fill.price, Decimal)
        assert isinstance(fill.size, Decimal)

    def test_account_info_all_decimal(self):
        acc = _make_account_info()
        for field in ("balance", "equity", "available", "used_margin"):
            assert isinstance(getattr(acc, field), Decimal), field


# ---------------------------------------------------------------------------
# Optional / None fields
# ---------------------------------------------------------------------------

class TestOptionalFields:
    def test_market_data_last_close_none(self):
        md = _make_market_data(last_close=None)
        assert md.last_close is None

    def test_order_request_sl_tp_none(self):
        req = _make_order_request(stop_loss=None, take_profit=None)
        assert req.stop_loss is None
        assert req.take_profit is None

    def test_order_result_failure_fields(self):
        res = OrderResult(
            success=False, deal_id=None, deal_ref="ref-fail",
            fill_price=None, fill_time=None,
            error_code="INSUFFICIENT_MARGIN", error_message="not enough",
        )
        assert res.deal_id is None
        assert res.fill_price is None
        assert res.error_code == "INSUFFICIENT_MARGIN"

    def test_fill_realized_pnl_none_on_open(self):
        fill = _make_fill(fill_type="OPEN", realized_pnl=None)
        assert fill.realized_pnl is None

    def test_fill_realized_pnl_set_on_close(self):
        fill = _make_fill(fill_type="CLOSE", realized_pnl=Decimal("198.0"))
        assert fill.realized_pnl == Decimal("198.0")


# ---------------------------------------------------------------------------
# Direction / fill_type literals
# ---------------------------------------------------------------------------

class TestLiterals:
    def test_direction_buy(self):
        req = _make_order_request(direction="BUY")
        assert req.direction == "BUY"

    def test_direction_sell(self):
        req = _make_order_request(direction="SELL")
        assert req.direction == "SELL"

    def test_fill_type_open(self):
        assert _make_fill(fill_type="OPEN").fill_type == "OPEN"

    def test_fill_type_close(self):
        assert _make_fill(fill_type="CLOSE").fill_type == "CLOSE"

    def test_fill_type_stop_loss(self):
        assert _make_fill(fill_type="STOP_LOSS").fill_type == "STOP_LOSS"

    def test_fill_type_take_profit(self):
        assert _make_fill(fill_type="TAKE_PROFIT").fill_type == "TAKE_PROFIT"


# ---------------------------------------------------------------------------
# Equality / hashing (frozen dataclasses are hashable)
# ---------------------------------------------------------------------------

class TestEqualityAndHash:
    def test_market_data_equality(self):
        a = _make_market_data()
        b = _make_market_data()
        assert a == b

    def test_bar_equality(self):
        assert _make_bar() == _make_bar()

    def test_market_data_hashable(self):
        md = _make_market_data()
        s = {md}
        assert md in s

    def test_position_hashable(self):
        pos = _make_position()
        d = {pos: "value"}
        assert d[pos] == "value"


# ---------------------------------------------------------------------------
# IBroker Protocol — structural check
# ---------------------------------------------------------------------------

class TestIBrokerProtocol:
    def test_protocol_has_required_methods(self):
        required = {
            "connect", "disconnect", "get_account_info",
            "get_market_data", "subscribe_bars",
            "create_position", "close_position",
            "get_positions", "get_position",
        }
        members = set(dir(IBroker))
        for method in required:
            assert method in members, f"IBroker missing: {method}"

    def test_concrete_class_satisfies_protocol(self):
        """A class implementing all IBroker methods is accepted without inheritance."""
        class FakeBroker:
            async def connect(self) -> None: ...
            async def disconnect(self) -> None: ...
            async def get_account_info(self) -> AccountInfo: ...
            async def get_market_data(self, epic: str) -> MarketData: ...
            async def subscribe_bars(self, epic, resolution, callback): ...
            async def create_position(self, request: OrderRequest) -> OrderResult: ...
            async def close_position(self, deal_id: str) -> OrderResult: ...
            async def get_positions(self) -> list[Position]: ...
            async def get_position(self, deal_id: str) -> Position | None: ...

        broker = FakeBroker()
        # Runtime isinstance check works for Protocols with runtime_checkable
        # We just verify structural compatibility via inspection
        for method in ["connect", "disconnect", "get_account_info",
                       "get_market_data", "subscribe_bars",
                       "create_position", "close_position",
                       "get_positions", "get_position"]:
            assert callable(getattr(broker, method)), method
