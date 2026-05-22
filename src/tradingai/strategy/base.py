from dataclasses import dataclass
from typing import Optional, Protocol

from tradingai.backtest.engine import Bar, Order


@dataclass(frozen=True)
class StrategyParams:
    """Base class. Concrete strategies extend this."""
    pass


class Strategy(Protocol):
    params: StrategyParams

    def __call__(self, state: dict, bar: Bar) -> Optional[Order]: ...

    def reset(self) -> None: ...
