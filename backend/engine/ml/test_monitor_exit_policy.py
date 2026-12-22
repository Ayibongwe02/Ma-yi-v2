from datetime import datetime, timedelta, timezone
import sys
from types import ModuleType

import pandas as pd

from engine.ml import learner, monitor


def _configure(monkeypatch, *, now, prob_win):
    candles = pd.DataFrame(
        {"Open": [100.5], "High": [100.6], "Low": [100.4], "Close": [100.5]},
        index=pd.DatetimeIndex([now - pd.Timedelta(minutes=5)]),
    )
    monkeypatch.setattr(monitor, "_load_candles", lambda *_args: candles)
    monkeypatch.setattr(
        monitor,
        "_refresh_context_features",
        lambda *_args: {
            "trend": 1,
            "sr_score": 0.5,
            "volatility": "normal",
            "atr": 0.2,
            "last_close": 100.5,
            "last_bar_time": candles.index[-1].isoformat(),
        },
    )
    monkeypatch.setattr(
        learner,
        "get_learner",
        lambda: type("Learner", (), {"predict": lambda *_args: {"prob_win": prob_win}})(),
    )
    monkeypatch.setattr(monitor, "notify_verdict_change", lambda *_args: None)


def test_monitor_closes_profitable_trade_on_second_low_confidence_sample(monkeypatch):
    now = datetime.now(timezone.utc)
    _configure(monkeypatch, now=now, prob_win=0.54)
    closed = {}
    fake_logger = ModuleType("logger")
    fake_logger.update_outcome = lambda *args, **kwargs: closed.update(kwargs)
    monkeypatch.setitem(sys.modules, "logger", fake_logger)

    result = monitor.evaluate_open_trade(
        {
            "id": 91,
            "pair": "EURUSD=X",
            "timeframe": "1h",
            "bar_time": (now - timedelta(hours=1)).isoformat(),
            "direction": 1,
            "entry": 100.0,
            "sl": 99.0,
            "tp": 102.0,
            "risk": 1.0,
            "outcome": "pending",
            "live_status": {
                "prob_win": 0.54,
                "profit_exit": {"confirmations": 1},
            },
        },
        persist=False,
    )

    assert result["closed"] is True
    assert result["exit_reason"] == "model_profit_exit"
    assert result["outcome"] == "win"
    assert closed["exit_details"]["reason"] == "model_profit_exit"


def test_monitor_keeps_profitable_trade_open_when_confidence_rises(monkeypatch):
    now = datetime.now(timezone.utc)
    _configure(monkeypatch, now=now, prob_win=0.54)

    result = monitor.evaluate_open_trade(
        {
            "id": 92,
            "pair": "EURUSD=X",
            "timeframe": "1h",
            "bar_time": (now - timedelta(hours=1)).isoformat(),
            "direction": 1,
            "entry": 100.0,
            "sl": 99.0,
            "tp": 102.0,
            "risk": 1.0,
            "outcome": "pending",
            "live_status": {
                "prob_win": 0.50,
                "profit_exit": {"confirmations": 1},
            },
        },
        persist=False,
    )

    assert result.get("closed") is not True
    assert result["profit_exit"]["reason"] is None
