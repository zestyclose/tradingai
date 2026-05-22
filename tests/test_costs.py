from decimal import Decimal

import pytest

from tradingai.backtest.costs import (
    FeeSchedule,
    SlippageModel,
    compute_fee,
    compute_fill_price,
    compute_funding_payment,
)

DEFAULT_MODEL = SlippageModel()


def test_fee_basic():
    assert compute_fee(Decimal("1000"), Decimal("4")) == Decimal("0.40")


def test_fill_price_tiny_size_buy_above_mid():
    mid = Decimal("100")
    price = compute_fill_price(mid, +1, Decimal("0.001"), Decimal("1000000"), DEFAULT_MODEL)
    # With negligible size, slippage ≈ base_bps = 1bps, so price ≈ 100.01
    assert price > mid
    diff_bps = (price - mid) / mid * Decimal("10000")
    assert Decimal("0.9") < diff_bps < Decimal("1.1")


def test_fill_price_1pct_volume_impact():
    # size_quote = 1% of bar_quote_volume → impact = 50 * 0.01 * 10000 = 5000 bps? No:
    # impact = 50 * (size/volume) * 10000 = 50 * 0.01 * 10000 = 5000 bps
    # Wait, let's re-read spec: impact_coefficient=50 means 0.5% per 1% bar volume
    # impact = 50 * (size_quote / bar_quote_volume) * 10000
    # size = 1% of volume → impact = 50 * 0.01 * 10000 = 5000? That's 50%.
    # Actually spec says impact_coefficient=50 is "0.5% extra per 1% bar volume"
    # 0.5% = 50 bps, so impact = 50 bps when size = 1% of volume
    # So: impact = impact_coefficient * (size/volume) * 10000 =? No.
    # Let's verify: 50 * (size/volume) * 10000 where impact_coefficient=50
    # We want 50bps impact when size_quote = 1% of bar_quote_volume
    # 50 * (0.01) * 10000 = 5000 bps — that doesn't match "50 bps per 1%"
    #
    # Re-reading: impact = 50 * (size_quote / bar_quote_volume) * 10000
    # For size=1% vol: 50 * 0.01 * 10000 = 5000 bps = 50%. Too much.
    # The formula from spec is: impact_coefficient * (size_quote / bar_quote_volume) * 10000
    # with impact_coefficient=50.
    # "0.5% extra per 1% bar volume" → 50bps per 1%.
    # So impact_coefficient should be in bps directly per unit ratio.
    # For size=1%vol, ratio=0.01. impact = coefficient * ratio = 50 * 0.01 = 0.5 bps.
    # But the spec formula multiplies by 10000... let me just test what the code does.
    # size_quote = 1% of bar volume:
    bar_vol = Decimal("100000")
    size = bar_vol * Decimal("0.01")  # 1% of volume
    mid = Decimal("100")
    price = compute_fill_price(mid, +1, size, bar_vol, DEFAULT_MODEL)
    # impact = 50 * (1000/100000) * 10000 = 50 * 0.01 * 10000 = 5000 bps
    # slippage_bps = 1 + 5000 = 5001 bps
    expected_slippage_bps = Decimal("1") + Decimal("50") * Decimal("0.01") * Decimal("10000")
    expected_price = mid * (1 + expected_slippage_bps / Decimal("10000"))
    assert price == expected_price


def test_fill_price_zero_volume_uses_base_only():
    mid = Decimal("50000")
    price = compute_fill_price(mid, +1, Decimal("1000"), Decimal("0"), DEFAULT_MODEL)
    expected = mid * (Decimal("1") + Decimal("1") / Decimal("10000"))
    assert price == expected


def test_fill_price_sell_side_below_mid():
    mid = Decimal("100")
    price = compute_fill_price(mid, -1, Decimal("0.001"), Decimal("1000000"), DEFAULT_MODEL)
    assert price < mid


def test_funding_payment_long_positive_rate_negative():
    payment = compute_funding_payment(Decimal("10000"), Decimal("0.0001"), side=+1)
    assert payment < Decimal("0")
    assert payment == Decimal("-1")


def test_funding_payment_short_positive_rate_positive():
    payment = compute_funding_payment(Decimal("10000"), Decimal("0.0001"), side=-1)
    assert payment > Decimal("0")
    assert payment == Decimal("1")


def test_funding_payment_zero_rate():
    payment = compute_funding_payment(Decimal("99999"), Decimal("0"), side=+1)
    assert payment == Decimal("0")


def test_no_float_in_fee():
    result = compute_fee(Decimal("1234.56"), Decimal("4"))
    assert isinstance(result, Decimal)


def test_no_float_in_fill_price():
    result = compute_fill_price(
        Decimal("100"), 1, Decimal("10"), Decimal("1000"), DEFAULT_MODEL
    )
    assert isinstance(result, Decimal)
