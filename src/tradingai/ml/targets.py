"""Target generation for ML pipeline. Targets use FUTURE data — never use as features."""
import math
from decimal import Decimal

import numpy as np
import pandas as pd


def make_regression_target(
    bars_df: pd.DataFrame,
    horizon_bars: int,
    cost_bps: Decimal = Decimal("12"),
) -> pd.Series:
    """
    target[t] = log(close[t+horizon] / close[t]) - cost_bps/10000

    cost_bps: round-trip taker (8 bps) + estimated slippage (4 bps) = 12 bps default.

    IMPORTANT: target[t] uses close[t+horizon], which is FUTURE data.
    Do NOT pass as feature. Align with features by index before training.
    """
    close = bars_df["close"].astype(float)
    log_ret = np.log(close.shift(-horizon_bars) / close)
    cost = float(cost_bps) / 10000.0
    return (log_ret - cost).rename(f"target_ret_{horizon_bars}h")


def make_directional_target(
    bars_df: pd.DataFrame,
    horizon_bars: int,
    threshold_bps: Decimal = Decimal("10"),
) -> pd.Series:
    """
    +1 if forward log return >  +threshold_bps/10000
    -1 if forward log return <  -threshold_bps/10000
     0 otherwise (uncertain zone)
    """
    close = bars_df["close"].astype(float)
    log_ret = np.log(close.shift(-horizon_bars) / close)
    th = float(threshold_bps) / 10000.0
    direction = np.where(log_ret > th, 1.0, np.where(log_ret < -th, -1.0, 0.0))
    return pd.Series(direction, index=bars_df.index, name=f"target_dir_{horizon_bars}h")
