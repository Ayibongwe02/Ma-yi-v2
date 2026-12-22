"""Deterministic trade-exit policy shared by live monitoring and validation."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Optional


def _positive_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _bounded_probability(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return min(1.0, max(0.0, value))


MAX_HOLD_HOURS = _positive_float("TRADE_MAX_HOLD_HOURS", 6.0)
PROFIT_EXIT_PROBABILITY = _bounded_probability("PROFIT_EXIT_PROBABILITY", 0.55)
PROFIT_EXIT_CONFIRMATIONS = int(_positive_float("PROFIT_EXIT_CONFIRMATIONS", 2.0))


def _timestamp(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def trade_age_hours(bar_time: Any, *, now: Optional[datetime] = None) -> Optional[float]:
    opened_at = _timestamp(bar_time)
    if opened_at is None:
        return None
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return max(0.0, (current.astimezone(timezone.utc) - opened_at).total_seconds() / 3600.0)


def pnl_r(direction: int, entry: float, current: float, risk: float) -> float:
    if risk <= 0:
        return 0.0
    move = current - entry if direction > 0 else entry - current
    return move / risk


def evaluate_exit(
    *,
    direction: int,
    entry: float,
    risk: float,
    current: float,
    prob_win: Optional[float],
    conviction: str,
    bar_time: Any,
    previous_confirmations: int = 0,
    stop_loss_hit: bool = False,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Return a reproducible exit decision with all values used by the policy."""
    age_hours = trade_age_hours(bar_time, now=now)
    r_multiple = pnl_r(direction, entry, current, risk)
    below_threshold = prob_win is not None and prob_win < PROFIT_EXIT_PROBABILITY
    rising = conviction == "rising"
    profitable = r_multiple > 0

    confirmations = previous_confirmations
    if profitable and below_threshold and not rising:
        confirmations = min(PROFIT_EXIT_CONFIRMATIONS, confirmations + 1)
    else:
        confirmations = 0

    if stop_loss_hit:
        reason = "stop_loss"
    elif age_hours is not None and age_hours >= MAX_HOLD_HOURS:
        reason = "max_age"
    elif profitable and confirmations >= PROFIT_EXIT_CONFIRMATIONS:
        reason = "model_profit_exit"
    else:
        reason = None

    return {
        "eligible": reason is not None,
        "reason": reason,
        "outcome": "loss" if reason == "stop_loss" or (reason == "max_age" and r_multiple <= 0) else "win" if reason else None,
        "r_multiple": round(r_multiple, 6),
        "age_hours": round(age_hours, 3) if age_hours is not None else None,
        "remaining_hours": (
            round(max(0.0, MAX_HOLD_HOURS - age_hours), 3) if age_hours is not None else None
        ),
        "profitable": profitable,
        "confidence_below_threshold": below_threshold,
        "confidence_threshold": PROFIT_EXIT_PROBABILITY,
        "confidence_rising": rising,
        "confirmations": confirmations,
        "required_confirmations": PROFIT_EXIT_CONFIRMATIONS,
        "max_hold_hours": MAX_HOLD_HOURS,
    }
