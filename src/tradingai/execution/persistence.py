from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

import asyncpg

from tradingai.execution.broker_interface import AccountInfo, Fill, Position


def _d(v: Any) -> Decimal | None:
    return Decimal(str(v)) if v is not None else None


class PaperTradingPersistence:
    def __init__(self, db_url: str) -> None:
        self._db_url = db_url
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        self._pool = await asyncpg.create_pool(self._db_url, min_size=1, max_size=5)

    async def disconnect(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("PaperTradingPersistence not connected")
        return self._pool

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    async def save_signal(
        self,
        *,
        timestamp: datetime,
        strategy_name: str,
        epic: str,
        direction: str,
        size_hint: Decimal | None,
        stop_loss: Decimal | None,
        take_profit: Decimal | None,
        reason: str | None,
    ) -> int:
        row = await self.pool.fetchrow(
            """
            INSERT INTO paper_signals
                (timestamp, strategy_name, epic, direction,
                 size_hint, stop_loss, take_profit, reason)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
            RETURNING id
            """,
            timestamp, strategy_name, epic, direction,
            str(size_hint) if size_hint is not None else None,
            str(stop_loss) if stop_loss is not None else None,
            str(take_profit) if take_profit is not None else None,
            reason,
        )
        return row["id"]

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    async def save_order(
        self,
        *,
        client_ref: str,
        timestamp: datetime,
        epic: str,
        direction: str,
        size: Decimal,
        stop_loss: Decimal | None,
        take_profit: Decimal | None,
        status: str,
        error_message: str | None = None,
    ) -> int:
        row = await self.pool.fetchrow(
            """
            INSERT INTO paper_orders
                (client_ref, timestamp, epic, direction,
                 size, stop_loss, take_profit, status, error_message)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            RETURNING id
            """,
            client_ref, timestamp, epic, direction,
            str(size),
            str(stop_loss) if stop_loss is not None else None,
            str(take_profit) if take_profit is not None else None,
            status,
            error_message,
        )
        return row["id"]

    async def update_order_status(
        self, client_ref: str, status: str, error_message: str | None = None
    ) -> None:
        await self.pool.execute(
            "UPDATE paper_orders SET status=$1, error_message=$2 WHERE client_ref=$3",
            status, error_message, client_ref,
        )

    # ------------------------------------------------------------------
    # Fills
    # ------------------------------------------------------------------

    async def save_fill(self, fill: Fill) -> int:
        row = await self.pool.fetchrow(
            """
            INSERT INTO paper_fills
                (deal_id, timestamp, epic, direction,
                 size, price, fill_type, realized_pnl)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
            RETURNING id
            """,
            fill.deal_id, fill.time, fill.epic, fill.direction,
            str(fill.size), str(fill.price), fill.fill_type,
            str(fill.realized_pnl) if fill.realized_pnl is not None else None,
        )
        return row["id"]

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    async def save_position(self, position: Position) -> None:
        await self.pool.execute(
            """
            INSERT INTO paper_positions
                (deal_id, epic, direction, size, open_price, open_time,
                 stop_loss, take_profit, status)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            ON CONFLICT (deal_id) DO NOTHING
            """,
            position.deal_id, position.epic, position.direction,
            str(position.size), str(position.open_price), position.open_time,
            str(position.stop_loss) if position.stop_loss is not None else None,
            str(position.take_profit) if position.take_profit is not None else None,
            "OPEN",
        )

    async def update_position_close(
        self,
        deal_id: str,
        close_price: Decimal,
        close_time: datetime,
        realized_pnl: Decimal,
    ) -> None:
        await self.pool.execute(
            """
            UPDATE paper_positions
            SET close_price=$1, close_time=$2, realized_pnl=$3, status='CLOSED'
            WHERE deal_id=$4
            """,
            str(close_price), close_time, str(realized_pnl), deal_id,
        )

    async def get_open_positions(self) -> list[dict]:
        rows = await self.pool.fetch(
            "SELECT * FROM paper_positions WHERE status='OPEN' ORDER BY open_time"
        )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Equity snapshots
    # ------------------------------------------------------------------

    async def save_equity_snapshot(
        self,
        *,
        timestamp: datetime,
        balance: Decimal,
        equity: Decimal,
        unrealized_pnl: Decimal,
        open_positions_count: int,
    ) -> None:
        await self.pool.execute(
            """
            INSERT INTO paper_equity_snapshots
                (timestamp, balance, equity, unrealized_pnl, open_positions_count)
            VALUES ($1,$2,$3,$4,$5)
            """,
            timestamp,
            str(balance), str(equity), str(unrealized_pnl),
            open_positions_count,
        )

    async def get_equity_curve(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> list[dict]:
        if start and end:
            rows = await self.pool.fetch(
                "SELECT * FROM paper_equity_snapshots "
                "WHERE timestamp >= $1 AND timestamp <= $2 ORDER BY timestamp",
                start, end,
            )
        else:
            rows = await self.pool.fetch(
                "SELECT * FROM paper_equity_snapshots ORDER BY timestamp"
            )
        return [dict(r) for r in rows]
