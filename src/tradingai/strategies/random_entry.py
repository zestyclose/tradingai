from __future__ import annotations

import random
from decimal import Decimal

from tradingai.execution.broker_interface import Bar, Fill, Position
from tradingai.execution.strategy_interface import Signal


class RandomEntry:
    """
    Randomly enters BUY or SELL positions, holds for `hold_bars` bars.
    Reproducible: same seed → same trade sequence.
    """

    def __init__(
        self,
        entry_prob: float = 0.05,
        hold_bars: int = 10,
        seed: int = 42,
    ) -> None:
        self._entry_prob = entry_prob
        self._hold_bars = hold_bars
        self._rng = random.Random(seed)
        self._bars_held: int = 0
        self._in_position: bool = False

    @property
    def name(self) -> str:
        return f"random_entry_p{self._entry_prob}_h{self._hold_bars}_s{self._rng.getstate()[1][0]}"

    async def on_bar(self, bar: Bar, current_positions: list[Position]) -> list[Signal]:
        signals: list[Signal] = []

        if self._in_position:
            self._bars_held += 1
            if self._bars_held >= self._hold_bars:
                signals.append(Signal(
                    epic=bar.epic, direction="CLOSE",
                    size_hint=None, stop_loss=None, take_profit=None,
                    reason=f"hold_bars_expired_{self._hold_bars}",
                ))
                self._in_position = False
                self._bars_held = 0
        else:
            if self._rng.random() < self._entry_prob:
                direction = "BUY" if self._rng.random() < 0.5 else "SELL"
                signals.append(Signal(
                    epic=bar.epic, direction=direction,
                    size_hint=None, stop_loss=None, take_profit=None,
                    reason="random_entry",
                ))
                self._in_position = True
                self._bars_held = 0

        return signals

    async def on_fill(self, fill: Fill) -> None:
        if fill.fill_type in ("CLOSE", "STOP_LOSS", "TAKE_PROFIT"):
            self._in_position = False
            self._bars_held = 0
