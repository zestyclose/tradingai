from __future__ import annotations

import asyncio
import random
import uuid
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Awaitable, Callable

import asyncpg

from tradingai.execution.broker_interface import (
    AccountInfo,
    Bar,
    Fill,
    IBroker,
    MarketData,
    OrderRequest,
    OrderResult,
    Position,
)
from tradingai.execution.persistence import PaperTradingPersistence

_FOREX_SUFFIXES = ("USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD")

def _is_forex(symbol: str) -> bool:
    return "_" in symbol and any(symbol.endswith(s) for s in _FOREX_SUFFIXES)


class MockBroker:
    """
    Replay-based paper broker that reads OHLCV bars from PostgreSQL.
    Implements IBroker protocol structurally (no explicit inheritance needed).
    """

    def __init__(
        self,
        initial_balance: Decimal,
        db_url: str,
        replay_start: datetime,
        replay_end: datetime,
        replay_symbols: list[str],
        resolution: str = "1h",
        slippage_bps: Decimal = Decimal("0.5"),
        spread_bps: Decimal = Decimal("1.0"),
        latency_ms_mean: int = 50,
        latency_ms_std: int = 20,
        rejection_probability: float = 0.0,
        replay_speed: int = 1000,
        seed: int = 42,
        persistence: PaperTradingPersistence | None = None,
    ) -> None:
        self._balance = initial_balance
        self._initial_balance = initial_balance
        self._db_url = db_url
        self._replay_start = replay_start
        self._replay_end = replay_end
        self._replay_symbols = replay_symbols
        self._resolution = resolution
        self._slippage_bps = slippage_bps
        self._spread_bps = spread_bps
        self._latency_ms_mean = latency_ms_mean
        self._latency_ms_std = latency_ms_std
        self._rejection_probability = rejection_probability
        self._replay_speed = replay_speed
        self._persistence = persistence

        self._rng = random.Random(seed)
        self._next_deal_id_counter = 0
        self._positions: dict[str, Position] = {}
        self._current_time: datetime = replay_start
        self._last_bar: dict[str, Bar] = {}
        self._pool: asyncpg.Pool | None = None
        self._fills: list[Fill] = []

    # ------------------------------------------------------------------
    # IBroker: connect / disconnect
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        self._pool = await asyncpg.create_pool(self._db_url, min_size=1, max_size=3)

    async def disconnect(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("MockBroker not connected")
        return self._pool

    # ------------------------------------------------------------------
    # IBroker: account
    # ------------------------------------------------------------------

    async def get_account_info(self) -> AccountInfo:
        used_margin = sum(
            p.size * p.open_price for p in self._positions.values()
        )
        unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        equity = self._balance + unrealized
        return AccountInfo(
            balance=self._balance,
            equity=equity,
            available=self._balance - used_margin,
            used_margin=used_margin,
            currency="USD",
        )

    # ------------------------------------------------------------------
    # IBroker: market data
    # ------------------------------------------------------------------

    async def get_market_data(self, epic: str) -> MarketData:
        bar = self._last_bar.get(epic)
        if bar is None:
            raise ValueError(f"No bar data available for {epic}")
        half_spread = bar.close * self._spread_bps / Decimal("20000")
        bid = bar.close - half_spread
        ask = bar.close + half_spread
        return MarketData(
            epic=epic, bid=bid, ask=ask,
            timestamp=self._current_time, last_close=bar.close,
        )

    # ------------------------------------------------------------------
    # IBroker: subscribe_bars — main replay loop
    # ------------------------------------------------------------------

    async def subscribe_bars(
        self,
        epic: str,
        resolution: str,
        callback: Callable[[Bar], Awaitable[None]],
    ) -> None:
        bars = await self._load_bars(epic, resolution)
        delay = 1 / self._replay_speed

        for bar in bars:
            self._current_time = bar.open_time
            self._last_bar[epic] = bar

            # SL/TP auto-check for all open positions
            await self._check_sl_tp(bar)

            await callback(bar)

            if delay > 0:
                await asyncio.sleep(delay)

    async def _load_bars(self, epic: str, resolution: str) -> list[Bar]:
        """Load bars from DB, strictly filtering <= replay_end (anti-lookahead)."""
        if _is_forex(epic):
            gran_map = {"1h": "H1", "1d": "D1"}
            gran = gran_map.get(resolution, resolution)
            rows = await self.pool.fetch(
                """
                SELECT open_time, mid_open, mid_high, mid_low, mid_close,
                       volume
                FROM forex_candles
                WHERE instrument=$1 AND granularity=$2
                  AND open_time >= $3 AND open_time <= $4
                ORDER BY open_time ASC
                """,
                epic, gran, self._replay_start, self._replay_end,
            )
            bars = []
            for r in rows:
                ot = r["open_time"]
                if ot.tzinfo is None:
                    ot = ot.replace(tzinfo=timezone.utc)
                close_time = ot + _resolution_delta(resolution)
                bars.append(Bar(
                    epic=epic,
                    open=Decimal(str(r["mid_open"])),
                    high=Decimal(str(r["mid_high"])),
                    low=Decimal(str(r["mid_low"])),
                    close=Decimal(str(r["mid_close"])),
                    volume=Decimal(str(r["volume"])),
                    open_time=ot,
                    close_time=close_time,
                    resolution=resolution,
                ))
        else:
            rows = await self.pool.fetch(
                """
                SELECT open_time, open, high, low, close, volume
                FROM ohlcv
                WHERE symbol=$1 AND interval=$2
                  AND open_time >= $3 AND open_time <= $4
                ORDER BY open_time ASC
                """,
                epic, resolution, self._replay_start, self._replay_end,
            )
            bars = []
            for r in rows:
                ot = r["open_time"]
                if ot.tzinfo is None:
                    ot = ot.replace(tzinfo=timezone.utc)
                close_time = ot + _resolution_delta(resolution)
                bars.append(Bar(
                    epic=epic,
                    open=Decimal(str(r["open"])),
                    high=Decimal(str(r["high"])),
                    low=Decimal(str(r["low"])),
                    close=Decimal(str(r["close"])),
                    volume=Decimal(str(r["volume"])),
                    open_time=ot,
                    close_time=close_time,
                    resolution=resolution,
                ))
        return bars

    # ------------------------------------------------------------------
    # SL/TP auto-trigger
    # ------------------------------------------------------------------

    async def _check_sl_tp(self, bar: Bar) -> None:
        closed_ids = []
        for deal_id, pos in self._positions.items():
            if pos.epic != bar.epic:
                continue

            sl_hit = False
            tp_hit = False

            if pos.direction == "BUY":
                if pos.stop_loss is not None and bar.low <= pos.stop_loss:
                    sl_hit = True
                if pos.take_profit is not None and bar.high >= pos.take_profit:
                    tp_hit = True
            else:  # SELL
                if pos.stop_loss is not None and bar.high >= pos.stop_loss:
                    sl_hit = True
                if pos.take_profit is not None and bar.low <= pos.take_profit:
                    tp_hit = True

            if sl_hit:
                fill_price = pos.stop_loss  # type: ignore[assignment]
                fill_type = "STOP_LOSS"
            elif tp_hit:
                fill_price = pos.take_profit  # type: ignore[assignment]
                fill_type = "TAKE_PROFIT"
            else:
                # Update unrealized PnL in place
                new_unrealized = _calc_unrealized(pos, bar.close)
                self._positions[deal_id] = _update_position(pos, bar.close, new_unrealized)
                continue

            realized_pnl = _calc_realized(pos, fill_price)
            self._balance += realized_pnl
            fill = Fill(
                deal_id=deal_id, epic=pos.epic, direction=pos.direction,
                size=pos.size, price=fill_price, time=self._current_time,
                fill_type=fill_type, realized_pnl=realized_pnl,
            )
            self._fills.append(fill)
            if self._persistence:
                await self._persistence.save_fill(fill)
                await self._persistence.update_position_close(
                    deal_id=deal_id, close_price=fill_price,
                    close_time=self._current_time, realized_pnl=realized_pnl,
                )
            closed_ids.append(deal_id)

        for did in closed_ids:
            del self._positions[did]

    # ------------------------------------------------------------------
    # IBroker: create_position
    # ------------------------------------------------------------------

    async def create_position(self, request: OrderRequest) -> OrderResult:
        deal_ref = request.client_ref

        # Simulate latency
        if self._latency_ms_mean > 0:
            latency_s = max(
                0,
                self._rng.gauss(self._latency_ms_mean, self._latency_ms_std) / 1000,
            )
            await asyncio.sleep(latency_s)

        # Rejection
        if self._rng.random() < self._rejection_probability:
            return OrderResult(
                success=False, deal_id=None, deal_ref=deal_ref,
                fill_price=None, fill_time=None,
                error_code="MOCK_REJECTED",
                error_message="Order rejected by mock broker",
            )

        # Fill price with spread + slippage
        bar = self._last_bar.get(request.epic)
        close = bar.close if bar else Decimal("100")

        half_spread = close * self._spread_bps / Decimal("20000")
        bid = close - half_spread
        ask = close + half_spread

        if request.direction == "BUY":
            fill_price = ask * (1 + self._slippage_bps / Decimal("10000"))
        else:
            fill_price = bid * (1 - self._slippage_bps / Decimal("10000"))

        fill_price = fill_price.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)

        # Margin check (simplified: require fill_price * size available)
        required_margin = fill_price * request.size
        account = await self.get_account_info()
        if required_margin > account.available:
            return OrderResult(
                success=False, deal_id=None, deal_ref=deal_ref,
                fill_price=None, fill_time=None,
                error_code="INSUFFICIENT_MARGIN",
                error_message=f"Required {required_margin}, available {account.available}",
            )

        # Create position
        self._next_deal_id_counter += 1
        deal_id = f"mock_{self._next_deal_id_counter:08d}"

        pos = Position(
            deal_id=deal_id, epic=request.epic,
            direction=request.direction, size=request.size,
            open_price=fill_price, open_time=self._current_time,
            stop_loss=request.stop_loss, take_profit=request.take_profit,
            current_price=fill_price, unrealized_pnl=Decimal("0"),
        )
        self._positions[deal_id] = pos

        fill = Fill(
            deal_id=deal_id, epic=request.epic, direction=request.direction,
            size=request.size, price=fill_price, time=self._current_time,
            fill_type="OPEN", realized_pnl=None,
        )
        self._fills.append(fill)

        if self._persistence:
            await self._persistence.save_fill(fill)
            await self._persistence.save_position(pos)

        return OrderResult(
            success=True, deal_id=deal_id, deal_ref=deal_ref,
            fill_price=fill_price, fill_time=self._current_time,
            error_code=None, error_message=None,
        )

    # ------------------------------------------------------------------
    # IBroker: close_position
    # ------------------------------------------------------------------

    async def close_position(self, deal_id: str) -> OrderResult:
        pos = self._positions.get(deal_id)
        if pos is None:
            return OrderResult(
                success=False, deal_id=deal_id, deal_ref="",
                fill_price=None, fill_time=None,
                error_code="POSITION_NOT_FOUND",
                error_message=f"No open position with deal_id={deal_id}",
            )

        bar = self._last_bar.get(pos.epic)
        close = bar.close if bar else pos.open_price

        half_spread = close * self._spread_bps / Decimal("20000")
        bid = close - half_spread
        ask = close + half_spread

        # Close direction is opposite to open direction
        if pos.direction == "BUY":
            fill_price = bid * (1 - self._slippage_bps / Decimal("10000"))
        else:
            fill_price = ask * (1 + self._slippage_bps / Decimal("10000"))

        fill_price = fill_price.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)
        realized_pnl = _calc_realized(pos, fill_price)
        self._balance += realized_pnl

        fill = Fill(
            deal_id=deal_id, epic=pos.epic, direction=pos.direction,
            size=pos.size, price=fill_price, time=self._current_time,
            fill_type="CLOSE", realized_pnl=realized_pnl,
        )
        self._fills.append(fill)

        if self._persistence:
            await self._persistence.save_fill(fill)
            await self._persistence.update_position_close(
                deal_id=deal_id, close_price=fill_price,
                close_time=self._current_time, realized_pnl=realized_pnl,
            )

        del self._positions[deal_id]

        return OrderResult(
            success=True, deal_id=deal_id, deal_ref="",
            fill_price=fill_price, fill_time=self._current_time,
            error_code=None, error_message=None,
        )

    # ------------------------------------------------------------------
    # IBroker: positions
    # ------------------------------------------------------------------

    async def get_positions(self) -> list[Position]:
        return list(self._positions.values())

    async def get_position(self, deal_id: str) -> Position | None:
        return self._positions.get(deal_id)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _resolution_delta(resolution: str):
    import datetime as _dt
    mapping = {"1h": _dt.timedelta(hours=1), "1d": _dt.timedelta(days=1),
               "1m": _dt.timedelta(minutes=1)}
    return mapping.get(resolution, _dt.timedelta(hours=1))


def _calc_unrealized(pos: Position, current_price: Decimal) -> Decimal:
    if pos.direction == "BUY":
        return (current_price - pos.open_price) * pos.size
    return (pos.open_price - current_price) * pos.size


def _calc_realized(pos: Position, close_price: Decimal) -> Decimal:
    if pos.direction == "BUY":
        return (close_price - pos.open_price) * pos.size
    return (pos.open_price - close_price) * pos.size


def _update_position(pos: Position, current_price: Decimal, unrealized_pnl: Decimal) -> Position:
    return Position(
        deal_id=pos.deal_id, epic=pos.epic, direction=pos.direction,
        size=pos.size, open_price=pos.open_price, open_time=pos.open_time,
        stop_loss=pos.stop_loss, take_profit=pos.take_profit,
        current_price=current_price, unrealized_pnl=unrealized_pnl,
    )
