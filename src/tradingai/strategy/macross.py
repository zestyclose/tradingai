from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from tradingai.backtest.engine import Bar, Order
from tradingai.strategy.base import StrategyParams


@dataclass(frozen=True)
class MACrossParams(StrategyParams):
    fast_lookback: int
    slow_lookback: int       # must be > fast_lookback
    atr_lookback: int
    atr_min_pct: Decimal
    position_size_pct: Decimal
    allow_short: bool = True


class MACrossStrategy:
    """
    State-based: want_long if fast_SMA > slow_SMA, want_short otherwise.

    Each bar:
      want_long  + pos=0  + atr_ok  -> open long
      want_long  + pos=-1           -> close short (no ATR filter on exits)
      want_short + pos=0  + atr_ok + allow_short -> open short
      want_short + pos=+1           -> close long
      want_short + pos=0  + not allow_short      -> flat (no action)

    No look-ahead: deques updated AFTER decision, so fast/slow MA computed
    from bars 0..N-1 when deciding on bar N.
    """

    def __init__(self, params: MACrossParams) -> None:
        self.params = params
        self._fast: deque[Decimal] = deque(maxlen=params.fast_lookback)
        self._slow: deque[Decimal] = deque(maxlen=params.slow_lookback)
        self._trs: deque[Decimal] = deque(maxlen=params.atr_lookback)
        self._prev_close: Optional[Decimal] = None

    def reset(self) -> None:
        self._fast.clear()
        self._slow.clear()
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

        full_fast = len(self._fast) >= self.params.fast_lookback
        full_slow = len(self._slow) >= self.params.slow_lookback

        if full_fast and full_slow:
            fast_ma = sum(self._fast, Decimal("0")) / Decimal(self.params.fast_lookback)
            slow_ma = sum(self._slow, Decimal("0")) / Decimal(self.params.slow_lookback)
            want_long = fast_ma > slow_ma

            pos = state["position_side"]

            atr_ok = False
            if len(self._trs) >= self.params.atr_lookback:
                atr = sum(self._trs, Decimal("0")) / Decimal(self.params.atr_lookback)
                atr_ok = (atr / bar.close) >= self.params.atr_min_pct

            if want_long:
                if pos == -1:
                    decision = Order(side=+1, size_quote=state["position_size_quote"])
                elif pos == 0 and atr_ok:
                    size = state["cash"] * self.params.position_size_pct
                    if size > Decimal("0"):
                        decision = Order(side=+1, size_quote=size)
            else:
                if pos == +1:
                    decision = Order(side=-1, size_quote=state["position_size_quote"])
                elif pos == 0 and atr_ok and self.params.allow_short:
                    size = state["cash"] * self.params.position_size_pct
                    if size > Decimal("0"):
                        decision = Order(side=-1, size_quote=size)

        self._fast.append(bar.close)
        self._slow.append(bar.close)
        self._trs.append(tr)
        self._prev_close = bar.close

        return decision
