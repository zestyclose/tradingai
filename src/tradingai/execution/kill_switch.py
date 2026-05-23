from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from tradingai.execution.broker_interface import AccountInfo


class KillSwitch:
    def __init__(
        self,
        max_drawdown_pct: Decimal = Decimal("0.10"),
        daily_loss_limit_pct: Decimal = Decimal("0.05"),
        max_consecutive_errors: int = 5,
        manual_flag_path: Path = Path("data/kill_trading.flag"),
    ) -> None:
        self.max_drawdown_pct = max_drawdown_pct
        self.daily_loss_limit_pct = daily_loss_limit_pct
        self.max_consecutive_errors = max_consecutive_errors
        self.manual_flag_path = manual_flag_path

        self._peak_equity: Decimal | None = None
        self._today_start_equity: Decimal | None = None
        self._today_date: date | None = None
        self._consecutive_errors: int = 0

    def check(
        self,
        account: AccountInfo,
        error_count: int,
        current_date: date,
    ) -> tuple[bool, str | None]:
        # 1. Manual flag file
        if self.manual_flag_path.exists():
            return True, "manual_flag"

        equity = account.equity

        # 2. Update / reset daily tracking
        if self._today_date != current_date:
            self._today_date = current_date
            self._today_start_equity = equity

        # 3. Peak equity tracking
        if self._peak_equity is None or equity > self._peak_equity:
            self._peak_equity = equity

        # 4. Drawdown check
        if self._peak_equity > Decimal("0"):
            drawdown = Decimal("1") - equity / self._peak_equity
            if drawdown >= self.max_drawdown_pct:
                return True, "max_drawdown"

        # 5. Daily loss check
        if self._today_start_equity and self._today_start_equity > Decimal("0"):
            daily_loss_pct = (
                Decimal("1") - equity / self._today_start_equity
            )
            if daily_loss_pct >= self.daily_loss_limit_pct:
                return True, "daily_loss_limit"

        # 6. Consecutive errors
        self._consecutive_errors = error_count
        if error_count > self.max_consecutive_errors:
            return True, "consecutive_errors"

        return False, None

    def reset_daily(self, equity: Decimal, current_date: date) -> None:
        self._today_date = current_date
        self._today_start_equity = equity
