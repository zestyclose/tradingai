"""Tests for evaluation metrics and bootstrap CI."""
from decimal import Decimal

import pytest

from tradingai.evaluation.metrics import compute_metrics
from tradingai.evaluation.bootstrap import bootstrap_sharpe_ci

D = Decimal


# ── helpers ──────────────────────────────────────────────────────────────────

def _bar_returns(equity: list[D]) -> list[D]:
    return [(equity[i] - equity[i - 1]) / equity[i - 1] for i in range(1, len(equity))]


# ── [M1] empty returns → all zeros ───────────────────────────────────────────

def test_empty_returns_all_zeros():
    m = compute_metrics(
        equity_curve=[D("10000")],
        bar_returns=[],
        position_sides=[0],
        trade_pnls=[],
        initial_equity=D("10000"),
    )
    assert m["n_trades"] == 0
    assert m["total_return_pct"] == D("0")
    assert m["sharpe"] == D("0")


# ── [M2] flat equity → zero return, zero Sharpe ───────────────────────────────

def test_flat_equity_zero_sharpe():
    eq = [D("10000")] * 11
    br = _bar_returns(eq)
    m = compute_metrics(eq, br, [0] * 11, [], D("10000"))
    assert m["total_return_pct"] == D("0")
    assert m["sharpe"] == D("0")
    assert m["max_drawdown_pct"] == D("0")


# ── [M3] monotone rising equity → positive Sharpe, zero drawdown ─────────────

def test_rising_equity_positive_sharpe():
    eq = [D("10000") + D(i * 10) for i in range(101)]  # 10000..11000
    br = _bar_returns(eq)
    m = compute_metrics(eq, br, [1] * 101, [], D("10000"))
    assert m["sharpe"] > D("0")
    assert m["max_drawdown_pct"] == D("0")
    assert m["total_return_pct"] == D("10")


# ── [M4] total return computed correctly ──────────────────────────────────────

def test_total_return_pct_correct():
    initial = D("10000")
    final = D("12000")
    eq = [initial, final]
    br = _bar_returns(eq)
    m = compute_metrics(eq, br, [1, 0], [D("0.20")], initial)
    assert m["total_return_pct"] == D("20")


# ── [M5] max drawdown correct ─────────────────────────────────────────────────

def test_max_drawdown_correct():
    # peak 12000, trough 9000 → drawdown = 3000/12000 = 25%
    eq = [D("10000"), D("12000"), D("9000"), D("11000")]
    br = _bar_returns(eq)
    m = compute_metrics(eq, br, [1] * 4, [], D("10000"))
    expected_dd = D("3000") / D("12000") * D("100")  # 25%
    assert abs(m["max_drawdown_pct"] - (-expected_dd)) < D("0.0001")


# ── [M6] win_rate, profit_factor ─────────────────────────────────────────────

def test_win_rate_and_profit_factor():
    # 2 wins of +5%, 1 loss of -4%  → win_rate=66.6%, PF=10/4=2.5
    pnls = [D("0.05"), D("0.05"), D("-0.04")]
    eq = [D("10000"), D("10000")]  # dummy
    br = _bar_returns(eq)
    m = compute_metrics(eq, br, [0, 0], pnls, D("10000"))
    assert m["n_trades"] == 3
    expected_wr = D("200") / D("3")
    assert abs(m["win_rate"] - expected_wr) < D("0.001")
    assert abs(m["profit_factor"] - D("2.5")) < D("0.0001")


# ── [M7] exposure_pct ────────────────────────────────────────────────────────

def test_exposure_pct():
    sides = [0, 1, 1, -1, 0]  # 3 out of 5 exposed → 60%
    eq = [D("10000")] * 5
    br = _bar_returns(eq)
    m = compute_metrics(eq, br, sides, [], D("10000"))
    assert m["exposure_pct"] == D("60")


# ── [M8] Decimal types — no float leakage ────────────────────────────────────

def test_all_metrics_are_decimal():
    eq = [D("10000"), D("10100"), D("10050")]
    br = _bar_returns(eq)
    m = compute_metrics(eq, br, [1, 1, 0], [D("0.01"), D("-0.005")], D("10000"))
    for k, v in m.items():
        if k == "n_trades":
            assert isinstance(v, int), f"{k} should be int"
        else:
            assert isinstance(v, Decimal), f"{k} should be Decimal, got {type(v)}"


# ── [M9] bootstrap CI covers true Sharpe for constant-positive returns ────────

def test_bootstrap_ci_positive_sharpe():
    # Alternating positive returns — still positive mean, nonzero variance
    returns = [D("0.002") if i % 2 == 0 else D("0.001") for i in range(1000)]
    lo, hi = bootstrap_sharpe_ci(returns, n_resamples=500, seed=0)
    assert lo > D("0"), "lower CI bound should be positive for uniformly positive returns"
    assert hi > lo


# ── [M10] bootstrap CI: too few bars → (0, 0) ────────────────────────────────

def test_bootstrap_ci_too_few_bars():
    lo, hi = bootstrap_sharpe_ci([D("0.01")])
    assert lo == D("0")
    assert hi == D("0")


# ── [M11] bootstrap is deterministic given seed ───────────────────────────────

def test_bootstrap_deterministic():
    returns = [D("0.001"), D("-0.0005"), D("0.002")] * 100
    r1 = bootstrap_sharpe_ci(returns, n_resamples=200, seed=99)
    r2 = bootstrap_sharpe_ci(returns, n_resamples=200, seed=99)
    assert r1 == r2
