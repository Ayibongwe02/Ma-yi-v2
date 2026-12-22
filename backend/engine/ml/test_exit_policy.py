from datetime import datetime, timedelta, timezone

from engine.ml.exit_policy import evaluate_exit


NOW = datetime(2026, 12, 11, tzinfo=timezone.utc)


def _decision(**overrides):
    values = {
        "direction": 1,
        "entry": 100.0,
        "risk": 1.0,
        "current": 100.5,
        "prob_win": 0.54,
        "conviction": "flat",
        "bar_time": (NOW - timedelta(hours=1)).isoformat(),
        "previous_confirmations": 1,
        "stop_loss_hit": False,
        "now": NOW,
    }
    values.update(overrides)
    return evaluate_exit(**values)


def test_profitable_exit_below_55_requires_second_confirmation():
    first = _decision(previous_confirmations=0)
    second = _decision(previous_confirmations=1)

    assert first["reason"] is None
    assert first["confirmations"] == 1
    assert second["reason"] == "model_profit_exit"
    assert second["outcome"] == "win"


def test_rising_confidence_keeps_profitable_trade_open():
    decision = _decision(conviction="rising", previous_confirmations=1)

    assert decision["reason"] is None
    assert decision["confirmations"] == 0


def test_exact_six_hour_deadline_closes_profitable_trade():
    decision = _decision(
        bar_time=(NOW - timedelta(hours=6)).isoformat(),
        current=100.2,
        prob_win=0.70,
        previous_confirmations=0,
    )

    assert decision["reason"] == "max_age"
    assert decision["outcome"] == "win"
    assert decision["remaining_hours"] == 0


def test_stop_loss_precedes_all_other_exit_rules():
    decision = _decision(
        current=100.5,
        prob_win=0.54,
        stop_loss_hit=True,
        bar_time=(NOW - timedelta(hours=6)).isoformat(),
    )

    assert decision["reason"] == "stop_loss"
    assert decision["outcome"] == "loss"


def test_unprofitable_deadline_is_loss():
    decision = _decision(
        current=99.8,
        prob_win=0.70,
        bar_time=(NOW - timedelta(hours=6)).isoformat(),
        previous_confirmations=0,
    )

    assert decision["reason"] == "max_age"
    assert decision["outcome"] == "loss"
