from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Awaitable, Callable, Literal, Protocol


@dataclass(frozen=True, slots=True)
class MarketData:
    epic: str
    bid: Decimal
    ask: Decimal
    timestamp: datetime
    last_close: Decimal | None


@dataclass(frozen=True, slots=True)
class Bar:
    epic: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    open_time: datetime
    close_time: datetime
    resolution: str


@dataclass(frozen=True, slots=True)
class OrderRequest:
    epic: str
    direction: Literal["BUY", "SELL"]
    size: Decimal
    stop_loss: Decimal | None
    take_profit: Decimal | None
    client_ref: str


@dataclass(frozen=True, slots=True)
class OrderResult:
    success: bool
    deal_id: str | None
    deal_ref: str
    fill_price: Decimal | None
    fill_time: datetime | None
    error_code: str | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class Position:
    deal_id: str
    epic: str
    direction: str
    size: Decimal
    open_price: Decimal
    open_time: datetime
    stop_loss: Decimal | None
    take_profit: Decimal | None
    current_price: Decimal
    unrealized_pnl: Decimal


@dataclass(frozen=True, slots=True)
class Fill:
    deal_id: str
    epic: str
    direction: str
    size: Decimal
    price: Decimal
    time: datetime
    fill_type: Literal["OPEN", "CLOSE", "STOP_LOSS", "TAKE_PROFIT"]
    realized_pnl: Decimal | None


@dataclass(frozen=True, slots=True)
class AccountInfo:
    balance: Decimal
    equity: Decimal
    available: Decimal
    used_margin: Decimal
    currency: str


class IBroker(Protocol):
    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def get_account_info(self) -> AccountInfo: ...
    async def get_market_data(self, epic: str) -> MarketData: ...
    async def subscribe_bars(
        self,
        epic: str,
        resolution: str,
        callback: Callable[[Bar], Awaitable[None]],
    ) -> None: ...
    async def create_position(self, request: OrderRequest) -> OrderResult: ...
    async def close_position(self, deal_id: str) -> OrderResult: ...
    async def get_positions(self) -> list[Position]: ...
    async def get_position(self, deal_id: str) -> Position | None: ...
