"""Step 6.7 — kill_switch.py tests. Includes C4 and C5."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from tradingai.execution.broker_interface import AccountInfo
from tradingai.execution.kill_switch import KillSwitch

UTC = timezone.utc
TODAY = date(2024, 1, 15)


def _account(equity: str = "10000") -> AccountInfo:
    eq = Decimal(equity)
    return AccountInfo(
        balance=eq, equity=eq, available=eq,
        used_margin=Decimal("0"), currency="USD",
    )


def _ks(**kw) -> KillSwitch:
    defaults = dict(
        max_drawdown_pct=Decimal("0.10"),
        daily_loss_limit_pct=Decimal("0.05"),
        max_consecutive_errors=5,
        manual_flag_path=Path("data/kill_trading.flag"),
    )
    return KillSwitch(**{**defaults, **kw})


# ---------------------------------------------------------------------------
# No trigger — baseline
# ---------------------------------------------------------------------------

class TestNoTrigger:
    def test_no_trigger_healthy_account(self):
        ks = _ks()
        triggered, reason = ks.check(_account("10000"), 0, TODAY)
        assert triggered is False
        assert reason is None

    def test_no_trigger_growing_equity(self):
        ks = _ks()
        ks.check(_account("10000"), 0, TODAY)
        triggered, _ = ks.check(_account("11000"), 0, TODAY)
        assert triggered is False

    def test_no_trigger_below_error_limit(self):
        ks = _ks(max_consecutive_errors=5)
        triggered, _ = ks.check(_account(), 5, TODAY)  # exactly 5, not >5
        assert triggered is False


# ---------------------------------------------------------------------------
# C4: max drawdown trigger
# ---------------------------------------------------------------------------

class TestMaxDrawdown:
    def test_drawdown_trigger_at_threshold(self):
        ks = _ks(max_drawdown_pct=Decimal("0.10"))
        ks.check(_account("10000"), 0, TODAY)  # sets peak=10000
        triggered, reason = ks.check(_account("8999"), 0, TODAY)
        assert triggered is True
        assert reason == "max_drawdown"

    def test_drawdown_no_trigger_just_below(self):
        # Use high daily_loss_limit so only drawdown check matters
        ks = _ks(max_drawdown_pct=Decimal("0.10"), daily_loss_limit_pct=Decimal("0.20"))
        ks.check(_account("10000"), 0, TODAY)
        # 4% drawdown — below both 10% drawdown and 20% daily limit
        triggered, _ = ks.check(_account("9600"), 0, TODAY)
        assert triggered is False

    def test_peak_updates_on_new_high(self):
        ks = _ks(max_drawdown_pct=Decimal("0.10"), daily_loss_limit_pct=Decimal("0.20"))
        ks.check(_account("10000"), 0, TODAY)
        ks.check(_account("12000"), 0, TODAY)  # new peak = 12000
        # 12000 * 0.9 = 10800 → 10900 is above threshold (9.17% drawdown < 10%)
        triggered, _ = ks.check(_account("10900"), 0, TODAY)
        assert triggered is False

    def test_drawdown_trigger_after_peak_update(self):
        ks = _ks(max_drawdown_pct=Decimal("0.10"))
        ks.check(_account("10000"), 0, TODAY)
        ks.check(_account("15000"), 0, TODAY)  # peak = 15000
        triggered, reason = ks.check(_account("13499"), 0, TODAY)
        assert triggered is True
        assert reason == "max_drawdown"


# ---------------------------------------------------------------------------
# C5: manual flag
# ---------------------------------------------------------------------------

class TestManualFlag:
    def test_manual_flag_triggers(self, tmp_path):
        flag = tmp_path / "kill_trading.flag"
        flag.touch()
        ks = _ks(manual_flag_path=flag)
        triggered, reason = ks.check(_account("10000"), 0, TODAY)
        assert triggered is True
        assert reason == "manual_flag"

    def test_no_flag_no_trigger(self, tmp_path):
        flag = tmp_path / "kill_trading.flag"
        ks = _ks(manual_flag_path=flag)
        triggered, _ = ks.check(_account("10000"), 0, TODAY)
        assert triggered is False

    def test_flag_checked_every_call(self, tmp_path):
        flag = tmp_path / "kill_trading.flag"
        ks = _ks(manual_flag_path=flag)
        triggered, _ = ks.check(_account("10000"), 0, TODAY)
        assert triggered is False
        flag.touch()
        triggered, reason = ks.check(_account("10000"), 0, TODAY)
        assert triggered is True
        assert reason == "manual_flag"


# ---------------------------------------------------------------------------
# Daily loss limit
# ---------------------------------------------------------------------------

class TestDailyLoss:
    def test_daily_loss_triggers(self):
        ks = _ks(daily_loss_limit_pct=Decimal("0.05"))
        ks.check(_account("10000"), 0, TODAY)  # sets today_start=10000
        triggered, reason = ks.check(_account("9499"), 0, TODAY)
        assert triggered is True
        assert reason == "daily_loss_limit"

    def test_daily_loss_resets_on_new_day(self):
        ks = _ks(daily_loss_limit_pct=Decimal("0.05"))
        ks.check(_account("10000"), 0, TODAY)
        ks.check(_account("9499"), 0, TODAY)  # would trigger on same day
        tomorrow = date(2024, 1, 16)
        triggered, _ = ks.check(_account("9499"), 0, tomorrow)
        assert triggered is False  # new day resets start equity

    def test_daily_loss_no_trigger_just_below(self):
        ks = _ks(daily_loss_limit_pct=Decimal("0.05"))
        ks.check(_account("10000"), 0, TODAY)
        triggered, _ = ks.check(_account("9501"), 0, TODAY)
        assert triggered is False


# ---------------------------------------------------------------------------
# Consecutive errors
# ---------------------------------------------------------------------------

class TestConsecutiveErrors:
    def test_errors_trigger(self):
        ks = _ks(max_consecutive_errors=3)
        triggered, reason = ks.check(_account(), 4, TODAY)
        assert triggered is True
        assert reason == "consecutive_errors"

    def test_errors_at_limit_no_trigger(self):
        ks = _ks(max_consecutive_errors=3)
        triggered, _ = ks.check(_account(), 3, TODAY)
        assert triggered is False

    def test_errors_zero_no_trigger(self):
        ks = _ks()
        triggered, _ = ks.check(_account(), 0, TODAY)
        assert triggered is False


# ---------------------------------------------------------------------------
# Priority: manual flag checked first
# ---------------------------------------------------------------------------

class TestPriority:
    def test_manual_flag_beats_drawdown(self, tmp_path):
        flag = tmp_path / "kill.flag"
        flag.touch()
        ks = _ks(max_drawdown_pct=Decimal("0.01"), manual_flag_path=flag)
        ks.check(_account("10000"), 0, TODAY)
        triggered, reason = ks.check(_account("9000"), 0, TODAY)
        assert reason == "manual_flag"
