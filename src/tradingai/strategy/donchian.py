from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from tradingai.backtest.engine import Bar, Order
from tradingai.strategy.base import StrategyParams


@dataclass(frozen=True)
class DonchianParams(StrategyParams):
    entry_lookback: int
    exit_lookback: int
    atr_lookback: int
    atr_min_pct: Decimal
    position_size_pct: Decimal


class DonchianBreakoutStrategy:
    """
    Long entry : close > max(high) of last entry_lookback bars (excl. current).
    Short entry: close < min(low)  of last entry_lookback bars (excl. current).
    Exit long  : close < min(low)  of last exit_lookback  bars (excl. current).
    Exit short : close > max(high) of last exit_lookback  bars (excl. current).
    ATR filter : enter only if ATR/close >= atr_min_pct.
    Decision is taken using history BEFORE current bar; deque updated AFTER.
    """

    def __init__(self, params: DonchianParams) -> None:
        self.params = params
        self._highs: deque[Decimal] = deque(maxlen=params.entry_lookback)
        self._lows: deque[Decimal] = deque(maxlen=params.entry_lookback)
        self._trs: deque[Decimal] = deque(maxlen=params.atr_lookback)
        self._prev_close: Optional[Decimal] = None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._trs.clear()
        self._prev_close = None

    def __call__(self, state: dict, bar: Bar) -> Optional[Order]:
        # True range for current bar (uses prev_close from bar N-1)
        if self._prev_close is not None:
            tr = max(
                bar.high - bar.low,
                abs(bar.high - self._prev_close),
                abs(bar.low - self._prev_close),
            )
        else:
            tr = bar.high - bar.low

        decision: Optional[Order] = None

        # Need full entry_lookback history to make any decision
        if len(self._highs) >= self.params.entry_lookback:
            pos = state["position_side"]

            if pos == 0:
                # Entry: ATR filter required
                if len(self._trs) >= self.params.atr_lookback:
                    atr = sum(self._trs) / Decimal(self.params.atr_lookback)
                    if atr / bar.close >= self.params.atr_min_pct:
                        entry_high = max(self._highs)
                        entry_low = min(self._lows)
                        if bar.close > entry_high:
                            size = state["cash"] * self.params.position_size_pct
                            if size > Decimal("0"):
                                decision = Order(side=+1, size_quote=size)
                        elif bar.close < entry_low:
                            size = state["cash"] * self.params.position_size_pct
                            if size > Decimal("0"):
                                decision = Order(side=-1, size_quote=size)

            elif pos == +1:
                # Exit long: close below exit channel low (no ATR filter on exits)
                exit_lows = list(self._lows)[-self.params.exit_lookback:]
                if len(exit_lows) >= self.params.exit_lookback:
                    if bar.close < min(exit_lows):
                        decision = Order(side=-1, size_quote=state["position_size_quote"])

            elif pos == -1:
                # Exit short: close above exit channel high
                exit_highs = list(self._highs)[-self.params.exit_lookback:]
                if len(exit_highs) >= self.params.exit_lookback:
                    if bar.close > max(exit_highs):
                        decision = Order(side=+1, size_quote=state["position_size_quote"])

        # Update history AFTER decision — current bar becomes history for bar N+1
        self._highs.append(bar.high)
        self._lows.append(bar.low)
        self._trs.append(tr)
        self._prev_close = bar.close

        return decision
