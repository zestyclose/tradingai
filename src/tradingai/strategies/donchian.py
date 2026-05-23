from __future__ import annotations

from collections import deque
from decimal import Decimal

from tradingai.execution.broker_interface import Bar, Fill, Position
from tradingai.execution.strategy_interface import Signal


class Donchian:
    """
    Donchian channel breakout strategy.
    Long when close > max(high[-period:]), short when close < min(low[-period:]).
    """

    def __init__(self, period: int = 20) -> None:
        self._period = period
        self._highs: deque[Decimal] = deque(maxlen=period)
        self._lows: deque[Decimal] = deque(maxlen=period)
        self._position_direction: str | None = None

    @property
    def name(self) -> str:
        return f"donchian_{self._period}"

    async def on_bar(self, bar: Bar, current_positions: list[Position]) -> list[Signal]:
        signals: list[Signal] = []

        if len(self._highs) == self._period:
            upper = max(self._highs)
            lower = min(self._lows)

            if bar.close > upper and self._position_direction != "BUY":
                if self._position_direction == "SELL":
                    # Close short first
                    for pos in current_positions:
                        if pos.epic == bar.epic and pos.direction == "SELL":
                            signals.append(Signal(
                                epic=bar.epic, direction="CLOSE",
                                size_hint=None, stop_loss=None, take_profit=None,
                                reason="donchian_close_short",
                            ))
                signals.append(Signal(
                    epic=bar.epic, direction="BUY",
                    size_hint=None, stop_loss=None, take_profit=None,
                    reason="donchian_breakout_up",
                ))
                self._position_direction = "BUY"

            elif bar.close < lower and self._position_direction == "BUY":
                signals.append(Signal(
                    epic=bar.epic, direction="CLOSE",
                    size_hint=None, stop_loss=None, take_profit=None,
                    reason="donchian_close_long",
                ))
                self._position_direction = None

        self._highs.append(bar.high)
        self._lows.append(bar.low)
        return signals

    async def on_fill(self, fill: Fill) -> None:
        if fill.fill_type in ("CLOSE", "STOP_LOSS", "TAKE_PROFIT"):
            self._position_direction = None
