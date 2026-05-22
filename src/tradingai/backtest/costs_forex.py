"""Forex cost model: spread, slippage, and overnight swap."""
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ForexCostModel:
    # Slippage on top of half-spread
    base_slippage_bps: Decimal = Decimal("0.5")
    # Market-impact coefficient: bps per 1% of typical bar volume
    impact_coefficient: Decimal = Decimal("30")


def compute_forex_fill_price(
    bid: Decimal,
    ask: Decimal,
    mid: Decimal,
    side: int,          # +1 long (pay ask), -1 short (receive bid)
    size_quote: Decimal,
    typical_volume: Decimal,
    model: ForexCostModel,
) -> Decimal:
    """Return fill price inclusive of spread + market impact.

    Long  (+1): fills at ask + slippage (we pay).
    Short (-1): fills at bid - slippage (we receive less).
    """
    if typical_volume > 0:
        impact_bps = model.impact_coefficient * (size_quote / typical_volume) * Decimal("100")
    else:
        impact_bps = Decimal("0")

    total_slippage_bps = model.base_slippage_bps + impact_bps

    if side == 1:
        base = ask
        return base * (Decimal("1") + total_slippage_bps / Decimal("10000"))
    else:
        base = bid
        return base * (Decimal("1") - total_slippage_bps / Decimal("10000"))


def compute_swap_payment(
    position_size_quote: Decimal,
    interest_rate_diff_pct_year: Decimal,
    side: int,
    hours_held: Decimal,
) -> Decimal:
    """Return swap cash flow for holding a position overnight.

    Positive rate_diff → long earns, short pays.
    Cash flow is from the perspective of the position holder.
    """
    annual_rate = interest_rate_diff_pct_year / Decimal("100")
    hourly_rate = annual_rate / Decimal("8760")
    # Long receives positive diff, short pays it
    return Decimal(side) * position_size_quote * hourly_rate * hours_held
