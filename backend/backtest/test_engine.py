import pytest

import candles
from backtest.engine import _load_candles


def test_backtest_does_not_replace_provider_failure_with_synthetic_data(monkeypatch):
    def fail_fetch(*args, **kwargs):
        raise RuntimeError("market provider unavailable")

    monkeypatch.setattr(candles, "fetch_history", fail_fetch)

    with pytest.raises(RuntimeError, match="market provider unavailable"):
        _load_candles("EURUSD=X", "15m", "60d")
