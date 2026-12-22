import os

import numpy as np
import pandas as pd

from backtest.engine import BacktestConfig
from trade_params import (
    DEFAULT_RR,
    compute_trade_levels,
    max_bars_for_hold_hours,
    simulate_outcome_details,
)


def test_default_reward_risk_is_shared_by_live_levels_and_backtests():
    closes = np.linspace(1.0, 1.02, 20)
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes + 0.002,
            "Low": closes - 0.002,
            "Close": closes,
        }
    )

    levels = compute_trade_levels(df, 19, 1, use_swing=False, price_decimals=8)

    assert DEFAULT_RR == float(os.environ.get("TARGET_RR", "1.2"))
    assert levels["rr"] == BacktestConfig().rr == DEFAULT_RR
    assert abs((levels["tp"] - levels["entry"]) / levels["risk"] - DEFAULT_RR) < 1e-6


def test_six_hour_horizon_uses_realized_profit_not_take_profit():
    closes = np.linspace(100.0, 100.4, 25)
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": closes + 0.05,
            "Low": closes - 0.05,
            "Close": closes,
        }
    )

    result = simulate_outcome_details(
        df,
        0,
        1,
        sl=99.0,
        tp=101.2,
        max_bars=max_bars_for_hold_hours("15m"),
        entry=100.0,
    )

    assert result["outcome"] == "win"
    assert result["exit_reason"] == "max_age"
    assert result["pnl_r"] > 0


def test_take_profit_hit_does_not_override_a_losing_horizon():
    closes = np.array([100.0] + [99.9] * 24)
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": np.where(np.arange(len(closes)) == 0, 100.3, closes + 0.05),
            "Low": closes - 0.05,
            "Close": closes,
        }
    )

    result = simulate_outcome_details(
        df,
        0,
        1,
        sl=99.0,
        tp=100.2,
        max_bars=24,
        entry=100.0,
    )

    assert result["outcome"] == "loss"
    assert result["exit_reason"] == "max_age"
