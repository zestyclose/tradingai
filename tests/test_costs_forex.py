from decimal import Decimal

import pytest

from tradingai.backtest.costs_forex import (
    ForexCostModel,
    compute_forex_fill_price,
    compute_swap_payment,
)

BID = Decimal("1.08500")
ASK = Decimal("1.08520")
MID = Decimal("1.08510")
MODEL = ForexCostModel()


def test_long_fills_at_or_above_ask():
    price = compute_forex_fill_price(BID, ASK, MID, +1, Decimal("1000"), Decimal("100000"), MODEL)
    assert price >= ASK


def test_short_fills_at_or_below_bid():
    price = compute_forex_fill_price(BID, ASK, MID, -1, Decimal("1000"), Decimal("100000"), MODEL)
    assert price <= BID


def test_long_more_expensive_than_short():
    long_price  = compute_forex_fill_price(BID, ASK, MID, +1, Decimal("500"), Decimal("50000"), MODEL)
    short_price = compute_forex_fill_price(BID, ASK, MID, -1, Decimal("500"), Decimal("50000"), MODEL)
    assert long_price > short_price


def test_tiny_size_long_approximates_ask_plus_base_slippage():
    price = compute_forex_fill_price(BID, ASK, MID, +1, Decimal("0.001"), Decimal("1000000"), MODEL)
    expected = ASK * (Decimal("1") + MODEL.base_slippage_bps / Decimal("10000"))
    # Tiny but nonzero impact term, so use a wider tolerance
    assert abs(price - expected) < Decimal("1e-6")


def test_zero_volume_falls_back_to_base_slippage_long():
    price = compute_forex_fill_price(BID, ASK, MID, +1, Decimal("1000"), Decimal("0"), MODEL)
    expected = ASK * (Decimal("1") + MODEL.base_slippage_bps / Decimal("10000"))
    assert price == expected


def test_zero_volume_falls_back_to_base_slippage_short():
    price = compute_forex_fill_price(BID, ASK, MID, -1, Decimal("1000"), Decimal("0"), MODEL)
    expected = BID * (Decimal("1") - MODEL.base_slippage_bps / Decimal("10000"))
    assert price == expected


def test_swap_long_positive_rate_earns():
    payment = compute_swap_payment(
        Decimal("100000"), Decimal("2.0"), side=+1, hours_held=Decimal("24")
    )
    assert payment > Decimal("0")


def test_swap_short_positive_rate_pays():
    payment = compute_swap_payment(
        Decimal("100000"), Decimal("2.0"), side=-1, hours_held=Decimal("24")
    )
    assert payment < Decimal("0")


def test_swap_zero_rate_is_zero():
    payment = compute_swap_payment(
        Decimal("999999"), Decimal("0"), side=+1, hours_held=Decimal("48")
    )
    assert payment == Decimal("0")


def test_swap_24h_amount():
    # 100k position, 3.65% annual, 1 day = 365 * 24 / 8760 = 1/365 of year
    # daily ≈ 3.65 / 100 / 365 * 100000 = 10
    payment = compute_swap_payment(
        Decimal("100000"), Decimal("3.65"), side=+1, hours_held=Decimal("24")
    )
    # 3.65 / 100 / 8760 * 24 * 100000 = 10.0
    assert abs(payment - Decimal("10")) < Decimal("0.01")


def test_no_float_in_fill_price():
    price = compute_forex_fill_price(BID, ASK, MID, +1, Decimal("500"), Decimal("50000"), MODEL)
    assert isinstance(price, Decimal)


def test_no_float_in_swap():
    payment = compute_swap_payment(Decimal("1000"), Decimal("1.0"), +1, Decimal("8"))
    assert isinstance(payment, Decimal)
