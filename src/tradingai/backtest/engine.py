import math
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Callable, Optional

from tradingai.backtest.costs import (
    FeeSchedule,
    SlippageModel,
    compute_fee,
    compute_fill_price,
    compute_funding_payment,
)


@dataclass(frozen=True)
class Bar:
    open_time: datetime
    close_time: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    quote_volume: Decimal


@dataclass(frozen=True)
class Order:
    side: int        # +1 long, -1 short
    size_quote: Decimal  # notional in quote currency


@dataclass(frozen=True)
class FundingEvent:
    funding_time: datetime
    funding_rate: Decimal


@dataclass
class Trade:
    entry_time: datetime
    exit_time: Optional[datetime]
    side: int
    entry_price: Decimal
    exit_price: Optional[Decimal]
    size_quote: Decimal
    fees_paid: Decimal
    funding_paid: Decimal
    pnl: Decimal


@dataclass(frozen=True)
class EquityPoint:
    timestamp: datetime
    equity: Decimal
    cash: Decimal
    position_size_quote_signed: Decimal
    drawdown_pct: Decimal


@dataclass
class BacktestResult:
    initial_equity: Decimal
    final_equity: Decimal
    total_return_pct: Decimal
    n_trades: int
    total_fees: Decimal
    total_funding: Decimal
    max_drawdown_pct: Decimal
    sharpe: Optional[float]
    trades: list
    equity_curve: list


class BacktestEngine:
    def __init__(
        self,
        initial_cash: Decimal = Decimal("10000"),
        fee_schedule: Optional[FeeSchedule] = None,
        slippage_model: Optional[SlippageModel] = None,
    ) -> None:
        self.initial_cash = initial_cash
        self.fee_schedule = fee_schedule or FeeSchedule()
        self.slippage_model = slippage_model or SlippageModel()

    def run(
        self,
        bars: list[Bar],
        strategy: Callable,
        fundings_by_time: Optional[dict] = None,
    ) -> BacktestResult:
        if not bars:
            return BacktestResult(
                initial_equity=self.initial_cash,
                final_equity=self.initial_cash,
                total_return_pct=Decimal("0"),
                n_trades=0,
                total_fees=Decimal("0"),
                total_funding=Decimal("0"),
                max_drawdown_pct=Decimal("0"),
                sharpe=None,
                trades=[],
                equity_curve=[],
            )

        fundings_by_time = fundings_by_time or {}

        cash: Decimal = self.initial_cash
        position_side: int = 0
        position_size_quote: Decimal = Decimal("0")
        position_entry_price: Decimal = Decimal("0")
        peak_equity: Decimal = self.initial_cash
        max_drawdown_pct: Decimal = Decimal("0")

        total_fees: Decimal = Decimal("0")
        total_funding: Decimal = Decimal("0")
        trades: list[Trade] = []
        equity_curve: list[EquityPoint] = []
        pending_order: Optional[Order] = None
        current_trade: Optional[Trade] = None

        def _unrealized_pnl(mark: Decimal) -> Decimal:
            if position_side == 0:
                return Decimal("0")
            # PnL in quote = side * size_quote * (mark - entry) / entry
            return Decimal(position_side) * position_size_quote * (mark - position_entry_price) / position_entry_price

        def _execute_order(order: Order, exec_price: Decimal, exec_time: datetime, bar: Bar) -> None:
            nonlocal cash, position_side, position_size_quote, position_entry_price
            nonlocal total_fees, current_trade, trades

            fee = compute_fee(order.size_quote, self.fee_schedule.taker_bps)
            total_fees += fee
            cash -= fee

            if position_side == 0:
                # Opening a new position
                position_side = order.side
                position_size_quote = order.size_quote
                position_entry_price = exec_price
                current_trade = Trade(
                    entry_time=exec_time,
                    exit_time=None,
                    side=order.side,
                    entry_price=exec_price,
                    exit_price=None,
                    size_quote=order.size_quote,
                    fees_paid=fee,
                    funding_paid=Decimal("0"),
                    pnl=Decimal("0"),
                )
            elif order.side == -position_side:
                # Closing existing position (full close assumed)
                pnl = (
                    Decimal(position_side)
                    * position_size_quote
                    * (exec_price - position_entry_price)
                    / position_entry_price
                )
                cash += pnl
                if current_trade is not None:
                    closed = Trade(
                        entry_time=current_trade.entry_time,
                        exit_time=exec_time,
                        side=current_trade.side,
                        entry_price=current_trade.entry_price,
                        exit_price=exec_price,
                        size_quote=current_trade.size_quote,
                        fees_paid=current_trade.fees_paid + fee,
                        funding_paid=current_trade.funding_paid,
                        pnl=pnl - fee,
                    )
                    trades.append(closed)
                position_side = 0
                position_size_quote = Decimal("0")
                position_entry_price = Decimal("0")
                current_trade = None
            else:
                # Same-side order while already in a position: ignore
                cash += fee  # refund the fee we already deducted

        prev_bar: Optional[Bar] = None

        for bar_index, bar in enumerate(bars):
            # [I1] Execute order from previous bar at THIS bar's open
            if pending_order is not None:
                fill_price = compute_fill_price(
                    mid=bar.open,
                    side=pending_order.side,
                    size_quote=pending_order.size_quote,
                    bar_quote_volume=bar.quote_volume,
                    model=self.slippage_model,
                )
                _execute_order(pending_order, fill_price, bar.open_time, bar)
                pending_order = None

            # Apply funding events with funding_time in (prev_bar.close_time, bar.open_time]
            prev_close = prev_bar.close_time if prev_bar is not None else bar.open_time
            for ft, fevents in fundings_by_time.items():
                if prev_close < ft <= bar.open_time and position_side != 0:
                    for fe in fevents:
                        payment = compute_funding_payment(
                            position_size_quote, fe.funding_rate, position_side
                        )
                        cash += payment
                        total_funding += payment
                        if current_trade is not None:
                            current_trade = Trade(
                                entry_time=current_trade.entry_time,
                                exit_time=current_trade.exit_time,
                                side=current_trade.side,
                                entry_price=current_trade.entry_price,
                                exit_price=current_trade.exit_price,
                                size_quote=current_trade.size_quote,
                                fees_paid=current_trade.fees_paid,
                                funding_paid=current_trade.funding_paid + payment,
                                pnl=current_trade.pnl,
                            )

            # Mark-to-market equity on bar close
            unrealized = _unrealized_pnl(bar.close)
            equity = cash + unrealized

            if equity > peak_equity:
                peak_equity = equity

            if peak_equity > Decimal("0"):
                dd = (equity - peak_equity) / peak_equity * Decimal("100")
                if dd < max_drawdown_pct:
                    max_drawdown_pct = dd

            pos_signed = Decimal(position_side) * position_size_quote
            equity_curve.append(EquityPoint(
                timestamp=bar.close_time,
                equity=equity,
                cash=cash,
                position_size_quote_signed=pos_signed,
                drawdown_pct=dd if peak_equity > Decimal("0") else Decimal("0"),
            ))

            # Call strategy — it sees data up to this bar's close
            state = {
                "cash": cash,
                "position_side": position_side,
                "position_size_quote": position_size_quote,
                "position_entry_price": position_entry_price,
                "equity": equity,
                "bar_index": bar_index,
            }
            order = strategy(state, bar)
            if order is not None:
                pending_order = order

            prev_bar = bar

        # Auto-close open position at last bar close
        if position_side != 0 and bars:
            last_bar = bars[-1]
            close_price = compute_fill_price(
                mid=last_bar.close,
                side=-position_side,
                size_quote=position_size_quote,
                bar_quote_volume=Decimal("0"),  # only base_bps, no impact
                model=self.slippage_model,
            )
            close_order = Order(side=-position_side, size_quote=position_size_quote)
            _execute_order(close_order, close_price, last_bar.close_time, last_bar)

        final_equity = equity_curve[-1].equity if equity_curve else self.initial_cash

        # Sharpe: bar returns, annualized for 1m bars
        sharpe = None
        if len(equity_curve) >= 2:
            returns = []
            for i in range(1, len(equity_curve)):
                prev_eq = equity_curve[i - 1].equity
                curr_eq = equity_curve[i].equity
                if prev_eq > Decimal("0"):
                    r = float((curr_eq - prev_eq) / prev_eq)
                    returns.append(r)
            if len(returns) >= 2:
                n = len(returns)
                mean_r = sum(returns) / n
                variance = sum((r - mean_r) ** 2 for r in returns) / (n - 1)
                std_r = math.sqrt(variance)
                if std_r > 0:
                    bars_per_year = 525600
                    sharpe = mean_r / std_r * math.sqrt(bars_per_year)

        total_return_pct = (final_equity - self.initial_cash) / self.initial_cash * Decimal("100")

        return BacktestResult(
            initial_equity=self.initial_cash,
            final_equity=final_equity,
            total_return_pct=total_return_pct,
            n_trades=len(trades),
            total_fees=total_fees,
            total_funding=total_funding,
            max_drawdown_pct=max_drawdown_pct,
            sharpe=sharpe,
            trades=trades,
            equity_curve=equity_curve,
        )
