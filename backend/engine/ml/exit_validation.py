"""Reproducible validation cases for the calibrated trade-exit policy."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import sqrt
from typing import Any

from engine.ml.exit_policy import (
    MAX_HOLD_HOURS,
    PROFIT_EXIT_CONFIRMATIONS,
    PROFIT_EXIT_PROBABILITY,
    evaluate_exit,
)


def _case(
    name: str,
    description: str,
    *,
    age_hours: float,
    current: float,
    prob_win: float,
    conviction: str,
    previous_confirmations: int,
    stop_loss_hit: bool = False,
    expected_reason: str | None,
    expected_outcome: str | None,
) -> dict[str, Any]:
    now = datetime(2026, 12, 11, tzinfo=timezone.utc)
    decision = evaluate_exit(
        direction=1,
        entry=100.0,
        risk=1.0,
        current=current,
        prob_win=prob_win,
        conviction=conviction,
        bar_time=(now - timedelta(hours=age_hours)).isoformat(),
        previous_confirmations=previous_confirmations,
        stop_loss_hit=stop_loss_hit,
        now=now,
    )
    passed = (
        decision["reason"] == expected_reason
        and decision["outcome"] == expected_outcome
    )
    return {
        "name": name,
        "description": description,
        "passed": passed,
        "expected": {"reason": expected_reason, "outcome": expected_outcome},
        "actual": {"reason": decision["reason"], "outcome": decision["outcome"]},
        "decision": decision,
    }


def run_exit_validation() -> dict[str, Any]:
    """Run deterministic policy checks without network or broker access."""
    cases = [
        _case(
            "profitable_exit_below_55",
            "A profitable trade closes after two low-confidence readings.",
            age_hours=1,
            current=100.5,
            prob_win=0.54,
            conviction="flat",
            previous_confirmations=1,
            expected_reason="model_profit_exit",
            expected_outcome="win",
        ),
        _case(
            "rising_confidence_stays_open",
            "A profitable trade remains open while confidence is rising.",
            age_hours=1,
            current=100.5,
            prob_win=0.54,
            conviction="rising",
            previous_confirmations=1,
            expected_reason=None,
            expected_outcome=None,
        ),
        _case(
            "exact_six_hour_deadline",
            "A trade closes exactly at the configured maximum age.",
            age_hours=6,
            current=100.2,
            prob_win=0.70,
            conviction="flat",
            previous_confirmations=0,
            expected_reason="max_age",
            expected_outcome="win",
        ),
        _case(
            "take_profit_is_advisory",
            "A trade does not close merely because the advisory TP is not reached.",
            age_hours=1,
            current=100.4,
            prob_win=0.70,
            conviction="flat",
            previous_confirmations=0,
            expected_reason=None,
            expected_outcome=None,
        ),
        _case(
            "stop_loss_remains_hard_guard",
            "A stop-loss hit closes the trade as a loss.",
            age_hours=1,
            current=99.0,
            prob_win=0.70,
            conviction="flat",
            previous_confirmations=0,
            stop_loss_hit=True,
            expected_reason="stop_loss",
            expected_outcome="loss",
        ),
    ]
    passed = sum(1 for case in cases if case["passed"])
    return {
        "ok": passed == len(cases),
        "status": "ready" if passed == len(cases) else "needs_review",
        "passed": passed,
        "total": len(cases),
        "pass_rate": round(passed / len(cases), 3),
        "policy": {
            "max_hold_hours": MAX_HOLD_HOURS,
            "profit_exit_probability": PROFIT_EXIT_PROBABILITY,
            "required_confirmations": PROFIT_EXIT_CONFIRMATIONS,
            "take_profit_role": "advisory",
        },
        "cases": cases,
    }


def wilson_interval(successes: int, total: int, confidence_z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial win rate."""
    if total <= 0:
        return (0.0, 0.0)
    proportion = successes / total
    denominator = 1 + confidence_z**2 / total
    center = (proportion + confidence_z**2 / (2 * total)) / denominator
    margin = (
        confidence_z
        * sqrt(proportion * (1 - proportion) / total + confidence_z**2 / (4 * total**2))
        / denominator
    )
    return (max(0.0, center - margin), min(1.0, center + margin))
