from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from tradingai.backtest.engine import Bar, Order
from tradingai.strategy.base import StrategyParams


@dataclass(frozen=True)
class BollingerParams(StrategyParams):
    lookback: int
    entry_zscore: Decimal
    exit_zscore: Decimal
    atr_lookback: int
    atr_min_pct: Decimal
    position_size_pct: Decimal


class BollingerMeanReversionStrategy:
    """
    Long entry : close < mean - entry_zscore * stdev  (oversold)
    Long exit  : close > mean - exit_zscore  * stdev  (back toward mean)
    Short entry: close > mean + entry_zscore * stdev  (overbought)
    Short exit : close < mean + exit_zscore  * stdev
    ATR filter : no entry if ATR/close < atr_min_pct.
    All decisions use history from bars 0..N-1 only (deques updated after).
    """

    def __init__(self, params: BollingerParams) -> None:
        self.params = params
        self._closes: deque[Decimal] = deque(maxlen=params.lookback)
        self._trs: deque[Decimal] = deque(maxlen=params.atr_lookback)
        self._prev_close: Optional[Decimal] = None

    def reset(self) -> None:
        self._closes.clear()
        self._trs.clear()
        self._prev_close = None

    def __call__(self, state: dict, bar: Bar) -> Optional[Order]:
        if self._prev_close is not None:
            tr = max(
                bar.high - bar.low,
                abs(bar.high - self._prev_close),
                abs(bar.low - self._prev_close),
            )
        else:
            tr = bar.high - bar.low

        decision: Optional[Order] = None

        if len(self._closes) >= self.params.lookback:
            n = Decimal(self.params.lookback)
            mean = sum(self._closes, Decimal("0")) / n
            variance = sum((c - mean) ** 2 for c in self._closes) / n
            stdev = variance.sqrt() if variance > Decimal("0") else Decimal("0")

            pos = state["position_side"]

            if pos == 0 and stdev > Decimal("0"):
                if len(self._trs) >= self.params.atr_lookback:
                    atr = sum(self._trs, Decimal("0")) / Decimal(self.params.atr_lookback)
                    if atr / bar.close >= self.params.atr_min_pct:
                        upper = mean + self.params.entry_zscore * stdev
                        lower = mean - self.params.entry_zscore * stdev
                        size = state["cash"] * self.params.position_size_pct
                        if size > Decimal("0"):
                            if bar.close < lower:
                                decision = Order(side=+1, size_quote=size)
                            elif bar.close > upper:
                                decision = Order(side=-1, size_quote=size)

            elif pos == +1:
                exit_level = mean - self.params.exit_zscore * stdev
                if bar.close > exit_level:
                    decision = Order(side=-1, size_quote=state["position_size_quote"])

            elif pos == -1:
                exit_level = mean + self.params.exit_zscore * stdev
                if bar.close < exit_level:
                    decision = Order(side=+1, size_quote=state["position_size_quote"])

        self._closes.append(bar.close)
        self._trs.append(tr)
        self._prev_close = bar.close

        return decision
