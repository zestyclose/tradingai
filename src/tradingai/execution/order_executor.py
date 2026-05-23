from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal

import structlog

from tradingai.execution.broker_interface import (
    AccountInfo,
    IBroker,
    OrderRequest,
    OrderResult,
    Position,
)
from tradingai.execution.persistence import PaperTradingPersistence
from tradingai.execution.risk_manager import RiskManager
from tradingai.execution.strategy_interface import Signal

log = structlog.get_logger(__name__)

_TRANSIENT_ERRORS = {"NETWORK_ERROR", "TIMEOUT", "INTERNAL_ERROR"}
_MAX_RETRIES = 3
_RETRY_BASE_S = 0.1


class OrderExecutor:
    def __init__(
        self,
        broker: IBroker,
        risk_manager: RiskManager,
        persistence: PaperTradingPersistence,
        strategy_name: str = "unknown",
    ) -> None:
        self._broker = broker
        self._risk = risk_manager
        self._persistence = persistence
        self._strategy_name = strategy_name

    async def execute_signal(
        self,
        signal: Signal,
        current_positions: list[Position],
        account: AccountInfo,
    ) -> OrderResult | None:
        if signal.direction == "CLOSE":
            return await self._close_matching(signal, current_positions)

        # Risk check
        allowed, reason = self._risk.can_open_position(current_positions, signal)
        if not allowed:
            log.info("signal_blocked_by_risk", reason=reason, signal=signal)
            return None

        # Size
        try:
            market_data = await self._broker.get_market_data(signal.epic)
        except Exception as exc:
            log.warning("get_market_data_failed", epic=signal.epic, error=str(exc))
            return None

        size = self._risk.compute_size(account.equity, signal, market_data)
        if size <= Decimal("0"):
            log.warning("computed_size_zero", signal=signal)
            return None

        client_ref = str(uuid.uuid4())
        request = OrderRequest(
            epic=signal.epic,
            direction=signal.direction,
            size=size,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            client_ref=client_ref,
        )

        await self._persistence.save_signal(
            timestamp=market_data.timestamp,
            strategy_name=self._strategy_name,
            epic=signal.epic,
            direction=signal.direction,
            size_hint=signal.size_hint,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            reason=signal.reason,
        )
        await self._persistence.save_order(
            client_ref=client_ref,
            timestamp=market_data.timestamp,
            epic=signal.epic,
            direction=signal.direction,
            size=size,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            status="PENDING",
        )

        result = await self._execute_with_retry(request, client_ref)

        if result.success:
            await self._persistence.update_order_status(client_ref, "FILLED")
            log.info("order_filled", deal_id=result.deal_id, fill_price=str(result.fill_price))
        else:
            status = "REJECTED" if result.error_code not in _TRANSIENT_ERRORS else "FAILED"
            await self._persistence.update_order_status(
                client_ref, status, result.error_message
            )
            log.warning(
                "order_failed",
                error_code=result.error_code,
                error_message=result.error_message,
            )

        return result

    async def _close_matching(
        self, signal: Signal, current_positions: list[Position]
    ) -> OrderResult | None:
        matching = [p for p in current_positions if p.epic == signal.epic]
        if not matching:
            log.info("close_signal_no_open_position", epic=signal.epic)
            return None

        pos = matching[0]
        result = await self._broker.close_position(pos.deal_id)
        if result.success:
            log.info("position_closed", deal_id=pos.deal_id, fill_price=str(result.fill_price))
        else:
            log.warning("close_failed", deal_id=pos.deal_id, error=result.error_message)
        return result

    async def _execute_with_retry(
        self, request: OrderRequest, client_ref: str
    ) -> OrderResult:
        last_result: OrderResult | None = None
        for attempt in range(_MAX_RETRIES):
            result = await self._broker.create_position(request)
            last_result = result

            if result.success:
                return result

            # Don't retry on logical rejections
            if result.error_code not in _TRANSIENT_ERRORS:
                return result

            wait = _RETRY_BASE_S * (2 ** attempt)
            log.warning(
                "transient_error_retry",
                attempt=attempt + 1,
                error_code=result.error_code,
                wait_s=wait,
            )
            await asyncio.sleep(wait)

        return last_result  # type: ignore[return-value]
