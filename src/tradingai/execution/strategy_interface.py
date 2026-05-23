from __future__ import annotations

from decimal import Decimal
from typing import Awaitable, Callable, Literal, NamedTuple, Protocol

from tradingai.execution.broker_interface import Bar, Fill, Position


class Signal(NamedTuple):
    epic: str
    direction: Literal["BUY", "SELL", "CLOSE"]
    size_hint: Decimal | None
    stop_loss: Decimal | None
    take_profit: Decimal | None
    reason: str


class IStrategy(Protocol):
    async def on_bar(self, bar: Bar, current_positions: list[Position]) -> list[Signal]: ...
    async def on_fill(self, fill: Fill) -> None: ...

    @property
    def name(self) -> str: ...
