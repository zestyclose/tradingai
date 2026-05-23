from __future__ import annotations

import asyncio
import signal as _signal
from decimal import Decimal
from typing import Any

import structlog

from tradingai.execution.broker_interface import Bar, IBroker
from tradingai.execution.kill_switch import KillSwitch
from tradingai.execution.order_executor import OrderExecutor
from tradingai.execution.persistence import PaperTradingPersistence
from tradingai.execution.strategy_interface import IStrategy

log = structlog.get_logger(__name__)


class TradingEventLoop:
    def __init__(
        self,
        broker: IBroker,
        strategy: IStrategy,
        executor: OrderExecutor,
        kill_switch: KillSwitch,
        persistence: PaperTradingPersistence,
        epic: str,
        resolution: str = "1h",
        snapshot_every_n_bars: int = 1,
    ) -> None:
        self._broker = broker
        self._strategy = strategy
        self._executor = executor
        self._kill_switch = kill_switch
        self._persistence = persistence
        self._epic = epic
        self._resolution = resolution
        self._snapshot_every_n_bars = snapshot_every_n_bars

        self._bar_count = 0
        self._error_count = 0
        self._halted = False
        self._halt_reason: str | None = None

    async def run(self) -> None:
        await self._broker.connect()
        self._setup_signal_handlers()

        try:
            await self._broker.subscribe_bars(
                self._epic, self._resolution, self._on_bar
            )
        except asyncio.CancelledError:
            log.info("event_loop_cancelled")
        except Exception as exc:
            log.error("event_loop_fatal_error", error=str(exc))
            raise
        finally:
            await self._shutdown()

    async def _on_bar(self, bar: Bar) -> None:
        if self._halted:
            return

        self._bar_count += 1

        # Kill switch check
        try:
            account = await self._broker.get_account_info()
            triggered, reason = self._kill_switch.check(
                account, self._error_count, bar.open_time.date()
            )
            if triggered:
                log.warning("kill_switch_triggered", reason=reason)
                await self._close_all_positions()
                self._halted = True
                self._halt_reason = reason
                return
        except Exception as exc:
            log.error("kill_switch_check_failed", error=str(exc))
            self._error_count += 1
            return

        # Strategy signals
        try:
            positions = await self._broker.get_positions()
            signals = await self._strategy.on_bar(bar, positions)
        except Exception as exc:
            log.error("strategy_on_bar_failed", error=str(exc))
            self._error_count += 1
            return

        # Execute each signal
        for signal in signals:
            try:
                result = await self._executor.execute_signal(signal, positions, account)
                if result and result.success:
                    fills = [
                        f for f in getattr(self._broker, "_fills", [])
                        if f.deal_id == result.deal_id
                    ]
                    for fill in fills[-1:]:
                        await self._strategy.on_fill(fill)
            except Exception as exc:
                log.error("execute_signal_failed", signal=signal, error=str(exc))
                self._error_count += 1

        # Equity snapshot
        if self._bar_count % self._snapshot_every_n_bars == 0:
            try:
                account = await self._broker.get_account_info()
                positions = await self._broker.get_positions()
                unrealized = sum(p.unrealized_pnl for p in positions)
                await self._persistence.save_equity_snapshot(
                    timestamp=bar.open_time,
                    balance=account.balance,
                    equity=account.equity,
                    unrealized_pnl=unrealized,
                    open_positions_count=len(positions),
                )
            except Exception as exc:
                log.warning("snapshot_failed", error=str(exc))

    async def _close_all_positions(self) -> None:
        try:
            positions = await self._broker.get_positions()
            for pos in positions:
                await self._broker.close_position(pos.deal_id)
                log.info("emergency_close", deal_id=pos.deal_id)
        except Exception as exc:
            log.error("emergency_close_failed", error=str(exc))

    async def _shutdown(self) -> None:
        log.info("event_loop_shutdown", bars_processed=self._bar_count,
                 halt_reason=self._halt_reason)
        await self._close_all_positions()
        await self._broker.disconnect()

    def _setup_signal_handlers(self) -> None:
        try:
            loop = asyncio.get_event_loop()
            for sig in (_signal.SIGTERM, _signal.SIGINT):
                loop.add_signal_handler(
                    sig,
                    lambda: asyncio.create_task(self._graceful_stop()),
                )
        except (NotImplementedError, AttributeError):
            pass  # Windows doesn't support add_signal_handler

    async def _graceful_stop(self) -> None:
        log.info("graceful_stop_requested")
        self._halted = True
        self._halt_reason = "graceful_stop"
