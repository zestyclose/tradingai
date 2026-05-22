from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class FeeSchedule:
    maker_bps: Decimal = Decimal("2.0")
    taker_bps: Decimal = Decimal("4.0")


@dataclass(frozen=True)
class SlippageModel:
    base_bps: Decimal = Decimal("1.0")
    impact_coefficient: Decimal = Decimal("50")


def compute_fee(notional: Decimal, fee_bps: Decimal) -> Decimal:
    return notional * fee_bps / Decimal("10000")


def compute_fill_price(
    mid: Decimal,
    side: int,
    size_quote: Decimal,
    bar_quote_volume: Decimal,
    model: SlippageModel,
) -> Decimal:
    if bar_quote_volume <= 0:
        slippage_bps = model.base_bps
    else:
        # impact_coefficient unit: bps per 1% of bar volume (e.g. 50 → 50 bps when size=1% of bar)
        impact = model.impact_coefficient * (size_quote / bar_quote_volume) * Decimal("100")
        slippage_bps = model.base_bps + impact
    return mid * (Decimal("1") + Decimal(side) * slippage_bps / Decimal("10000"))


def compute_funding_payment(
    position_size_quote: Decimal,
    funding_rate: Decimal,
    side: int,
) -> Decimal:
    # Long pays positive rate (negative cash flow). Short receives.
    return -Decimal(side) * position_size_quote * funding_rate
