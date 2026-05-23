from __future__ import annotations

from decimal import Decimal

from tradingai.execution.broker_interface import Bar, Fill, Position
from tradingai.execution.strategy_interface import Signal


class BuyAndHold:
    """Buys once at the first bar, never emits another signal."""

    def __init__(self, size: Decimal = Decimal("0.01")) -> None:
        self._size = size
        self._entered = False

    @property
    def name(self) -> str:
        return "buy_and_hold"

    async def on_bar(self, bar: Bar, current_positions: list[Position]) -> list[Signal]:
        if self._entered:
            return []
        self._entered = True
        return [Signal(
            epic=bar.epic,
            direction="BUY",
            size_hint=self._size,
            stop_loss=None,
            take_profit=None,
            reason="initial_entry",
        )]

    async def on_fill(self, fill: Fill) -> None:
        pass
