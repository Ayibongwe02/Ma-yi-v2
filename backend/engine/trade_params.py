"""
Trade parameter calculation for signals.

Given a bar index, direction, and OHLC context, compute:
  - entry  (close of the signal bar)
  - stop loss (ATR-based or recent swing)
  - take profit (fixed R:R multiple of risk)

Used by delivery (live alerts) and the simple outcome simulator.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from context import compute_atr, compute_swing_levels

DEFAULT_RR = float(os.environ.get("TARGET_RR", "1.2"))
if not np.isfinite(DEFAULT_RR) or DEFAULT_RR <= 0:
    raise ValueError("TARGET_RR must be a finite number greater than zero")

_TIMEFRAME_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def max_bars_for_hold_hours(timeframe: str, hours: float = 6.0) -> int:
    minutes = _TIMEFRAME_MINUTES.get(str(timeframe).lower())
    if minutes is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    if hours <= 0:
        raise ValueError("hours must be greater than zero")
    return max(1, int(np.ceil(hours * 60 / minutes)))


def timeframe_minutes(timeframe: str) -> int:
    minutes = _TIMEFRAME_MINUTES.get(str(timeframe).lower())
    if minutes is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return minutes


def compute_trade_levels(
    df: pd.DataFrame,
    i: int,
    direction: int,
    atr_period: int = 14,
    atr_sl_mult: float = 1.5,
    rr: float = DEFAULT_RR,
    use_swing: bool = True,
    swing_window: int = 3,
    swing_lookback: int = 20,
    price_decimals: int = 5,
) -> dict:
    """
    direction: +1 long, -1 short.
    Returns dict with entry, sl, tp, risk (price distance), rr.
    """
    if i < 0 or i >= len(df):
        raise IndexError(f"bar index {i} out of range")

    row = df.iloc[i]
    entry = float(row.Close)
    atr = compute_atr(df, atr_period)
    atr_val = float(atr.iloc[i]) if not np.isnan(atr.iloc[i]) else float(row.High - row.Low) or 0.001

    sl_distance = atr_val * atr_sl_mult

    if use_swing and i >= swing_window:
        swing_highs, swing_lows = compute_swing_levels(df, swing_window)
        start = max(0, i - swing_lookback)
        if direction > 0:
            # long: SL below nearest recent swing low (or ATR fallback)
            candidates = [price for idx, price in swing_lows if start <= idx < i]
            if candidates:
                below = [c for c in candidates if c < entry]
                nearest_low = max(below) if below else min(candidates)
                swing_sl = nearest_low - atr_val * 0.1  # tiny buffer
                if entry - swing_sl < atr_val * 2.5 and entry - swing_sl > atr_val * 0.4:
                    sl_distance = entry - swing_sl
        else:
            candidates = [price for idx, price in swing_highs if start <= idx < i]
            if candidates:
                above = [c for c in candidates if c > entry]
                nearest_high = min(above) if above else max(candidates)
                swing_sl = nearest_high + atr_val * 0.1
                if swing_sl - entry < atr_val * 2.5 and swing_sl - entry > atr_val * 0.4:
                    sl_distance = swing_sl - entry

    if direction > 0:
        sl = entry - sl_distance
        tp = entry + sl_distance * rr
    else:
        sl = entry + sl_distance
        tp = entry - sl_distance * rr

    d = max(0, int(price_decimals))
    return {
        "entry": round(entry, d),
        "sl": round(sl, d),
        "tp": round(tp, d),
        "risk": round(sl_distance, d),
        "rr": rr,
        "direction": direction,
    }


def simulate_outcome(
    df: pd.DataFrame,
    i: int,
    direction: int,
    sl: float,
    tp: float,
    max_bars: int = 48,
    entry: float | None = None,
) -> str:
    """Resolve a trade with SL protection and a realized-P&L horizon."""
    return simulate_outcome_details(
        df,
        i,
        direction,
        sl,
        tp,
        max_bars=max_bars,
        entry=entry,
    )["outcome"]


def simulate_outcome_details(
    df: pd.DataFrame,
    i: int,
    direction: int,
    sl: float,
    tp: float,
    max_bars: int = 48,
    entry: float | None = None,
) -> dict:
    """Return outcome and exit metadata using the six-hour policy semantics."""
    del tp  # Take-profit remains advisory; it does not determine labels.
    n = len(df)
    end = min(n, i + 1 + max_bars)
    entry_price = float(entry if entry is not None else df.iloc[i].Close)
    risk = abs(entry_price - sl)
    peak_r = 0.0

    for j in range(i + 1, end):
        bar = df.iloc[j]
        hit_sl = bar.Low <= sl if direction > 0 else bar.High >= sl
        favorable_high = bar.High - entry_price if direction > 0 else entry_price - bar.Low
        favorable_low = bar.Low - entry_price if direction > 0 else entry_price - bar.High
        if risk > 0:
            peak_r = max(peak_r, favorable_high / risk, favorable_low / risk)
        if hit_sl:
            return {
                "outcome": "loss",
                "exit_index": j,
                "exit_price": float(sl),
                "exit_reason": "stop_loss",
                "pnl_r": -1.0,
                "bars_held": j - i,
                "peak_r": round(peak_r, 6),
            }

    available_bars = n - i - 1
    if available_bars < max_bars:
        return {
            "outcome": "pending",
            "exit_index": None,
            "exit_price": None,
            "exit_reason": None,
            "pnl_r": 0.0,
            "bars_held": 0,
            "peak_r": round(peak_r, 6),
        }

    exit_index = end - 1
    exit_price = float(df.iloc[exit_index].Close)
    pnl_r = (exit_price - entry_price) / risk if direction > 0 and risk > 0 else (
        (entry_price - exit_price) / risk if risk > 0 else 0.0
    )
    return {
        "outcome": "win" if pnl_r > 0 else "loss",
        "exit_index": exit_index,
        "exit_price": exit_price,
        "exit_reason": "max_age",
        "pnl_r": round(pnl_r, 6),
        "bars_held": exit_index - i,
        "peak_r": round(peak_r, 6),
    }
