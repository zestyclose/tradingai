from __future__ import annotations

from decimal import Decimal

from tradingai.execution.broker_interface import MarketData, Position
from tradingai.execution.strategy_interface import Signal


class RiskManager:
    def __init__(
        self,
        position_size_pct: Decimal = Decimal("0.01"),
        max_positions_per_epic: int = 1,
        max_total_positions: int = 5,
        max_drawdown_pct: Decimal = Decimal("0.10"),
        daily_loss_limit_pct: Decimal = Decimal("0.05"),
    ) -> None:
        self.position_size_pct = position_size_pct
        self.max_positions_per_epic = max_positions_per_epic
        self.max_total_positions = max_total_positions
        self.max_drawdown_pct = max_drawdown_pct
        self.daily_loss_limit_pct = daily_loss_limit_pct

    def compute_size(
        self,
        equity: Decimal,
        signal: Signal,
        market_data: MarketData,
    ) -> Decimal:
        if signal.size_hint is not None:
            return signal.size_hint
        if signal.direction == "BUY":
            price = market_data.ask
        else:
            price = market_data.bid
        if price <= Decimal("0"):
            return Decimal("0")
        return (equity * self.position_size_pct) / price

    def can_open_position(
        self,
        positions: list[Position],
        signal: Signal,
    ) -> tuple[bool, str]:
        if signal.direction == "CLOSE":
            return True, ""

        total = len(positions)
        if total >= self.max_total_positions:
            return False, f"max_total_positions ({self.max_total_positions}) reached"

        epic_count = sum(1 for p in positions if p.epic == signal.epic)
        if epic_count >= self.max_positions_per_epic:
            return False, (
                f"max_positions_per_epic ({self.max_positions_per_epic}) "
                f"reached for {signal.epic}"
            )

        return True, ""
