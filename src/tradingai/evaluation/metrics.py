"""Portfolio evaluation metrics — Decimal throughout, no float."""
from decimal import Decimal
from typing import Sequence


_MINUTES_PER_YEAR = Decimal("525600")
_ZERO = Decimal("0")


def compute_metrics(
    equity_curve: Sequence[Decimal],
    bar_returns: Sequence[Decimal],
    position_sides: Sequence[int],
    trade_pnls: Sequence[Decimal],
    initial_equity: Decimal,
) -> dict:
    """
    Args:
        equity_curve: equity value at each bar close (length N).
        bar_returns: per-bar arithmetic return = (eq[i]-eq[i-1])/eq[i-1] (length N-1).
        position_sides: position_side at each bar (length N); 0=flat, ±1=open.
        trade_pnls: realised PnL for each completed round-trip (percent of entry equity).
        initial_equity: starting cash.

    Returns dict with keys:
        total_return_pct, annualized_return_pct, sharpe, sortino,
        max_drawdown_pct, calmar, profit_factor, win_rate,
        avg_trade_pnl_pct, exposure_pct, n_trades.
    """
    n = len(bar_returns)
    if n == 0:
        return _empty_metrics()

    # --- total return ---
    final_equity = equity_curve[-1]
    total_return_pct = (final_equity - initial_equity) / initial_equity * Decimal("100")

    # --- annualized return (CAGR approximation via arithmetic scaling) ---
    mean_return = sum(bar_returns, _ZERO) / Decimal(n)
    annualized_return_pct = mean_return * _MINUTES_PER_YEAR * Decimal("100")

    # --- Sharpe (annualized, 0 risk-free rate) ---
    variance = sum((r - mean_return) ** 2 for r in bar_returns) / Decimal(n)
    if variance <= _ZERO:
        sharpe = _ZERO
    else:
        std = variance.sqrt()
        sharpe = (mean_return / std) * _MINUTES_PER_YEAR.sqrt()

    # --- Sortino (downside deviation only) ---
    neg_returns = [r for r in bar_returns if r < _ZERO]
    if not neg_returns:
        sortino = _ZERO if mean_return <= _ZERO else Decimal("999")
    else:
        downside_var = sum(r ** 2 for r in neg_returns) / Decimal(len(neg_returns))
        downside_std = downside_var.sqrt()
        if downside_std <= _ZERO:
            sortino = _ZERO
        else:
            sortino = (mean_return / downside_std) * _MINUTES_PER_YEAR.sqrt()

    # --- max drawdown ---
    peak = equity_curve[0]
    max_dd = _ZERO
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * Decimal("100")
        if dd > max_dd:
            max_dd = dd
    max_drawdown_pct = -max_dd  # negative convention

    # --- calmar ---
    if max_dd <= _ZERO:
        calmar = _ZERO
    else:
        calmar = annualized_return_pct / max_dd

    # --- trade stats ---
    n_trades = len(trade_pnls)
    if n_trades == 0:
        profit_factor = _ZERO
        win_rate = _ZERO
        avg_trade_pnl_pct = _ZERO
    else:
        wins = [p for p in trade_pnls if p > _ZERO]
        losses = [p for p in trade_pnls if p <= _ZERO]
        gross_profit = sum(wins, _ZERO)
        gross_loss = abs(sum(losses, _ZERO))
        profit_factor = (gross_profit / gross_loss) if gross_loss > _ZERO else _ZERO
        win_rate = Decimal(len(wins)) / Decimal(n_trades) * Decimal("100")
        avg_trade_pnl_pct = sum(trade_pnls, _ZERO) / Decimal(n_trades) * Decimal("100")

    # --- exposure ---
    n_bars = len(position_sides)
    exposed = sum(1 for s in position_sides if s != 0)
    exposure_pct = (Decimal(exposed) / Decimal(n_bars) * Decimal("100")) if n_bars > 0 else _ZERO

    return {
        "total_return_pct": total_return_pct,
        "annualized_return_pct": annualized_return_pct,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": max_drawdown_pct,
        "calmar": calmar,
        "profit_factor": profit_factor,
        "win_rate": win_rate,
        "avg_trade_pnl_pct": avg_trade_pnl_pct,
        "exposure_pct": exposure_pct,
        "n_trades": n_trades,
    }


def _empty_metrics() -> dict:
    z = _ZERO
    return {
        "total_return_pct": z, "annualized_return_pct": z, "sharpe": z,
        "sortino": z, "max_drawdown_pct": z, "calmar": z,
        "profit_factor": z, "win_rate": z, "avg_trade_pnl_pct": z,
        "exposure_pct": z, "n_trades": 0,
    }
