import json

import pandas as pd
import pytest

from engine.ml import bootstrap


def test_market_loader_propagates_provider_failure(monkeypatch):
    import candles

    def fail_fetch(*args, **kwargs):
        raise RuntimeError("market provider unavailable")

    monkeypatch.setattr(candles, "fetch_history", fail_fetch)

    with pytest.raises(RuntimeError, match="market provider unavailable"):
        bootstrap._load_market_data("EURUSD=X", "15m", n_bars=100)


def test_market_loader_returns_only_provider_candles(monkeypatch):
    import candles

    index = pd.date_range("2026-10-01", periods=100, freq="15min", tz="UTC")
    frame = pd.DataFrame({"Close": range(100)}, index=index)
    monkeypatch.setattr(candles, "fetch_history", lambda *args, **kwargs: frame)

    loaded, source = bootstrap._load_market_data("EURUSD=X", "15m", n_bars=80)

    assert source == "fetch_history"
    assert len(loaded) == 80
    assert loaded.index.equals(index[-80:])


def test_market_loader_excludes_future_and_forming_bars(monkeypatch):
    import candles

    now = pd.Timestamp.now(tz="UTC")
    index = pd.date_range(end=now.floor("15min") + pd.Timedelta(hours=1), periods=100, freq="15min")
    frame = pd.DataFrame({"Close": range(100)}, index=index)
    monkeypatch.setattr(candles, "fetch_history", lambda *args, **kwargs: frame)

    loaded, _ = bootstrap._load_market_data("EURUSD=X", "15m", n_bars=100)

    assert (loaded.index + pd.Timedelta(minutes=15) <= now - pd.Timedelta(seconds=5)).all()


def test_pool_count_ignores_bootstrap_rows_without_market_provenance(tmp_path, monkeypatch):
    pool = tmp_path / "bootstrap.jsonl"
    rows = [
        {"outcome": "win", "meta": {"market_data_source": "fetch_history"}},
        {"outcome": "loss", "meta": {"seed": "bootstrap"}},
    ]
    pool.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(bootstrap, "BOOTSTRAP_PATH", pool)

    assert bootstrap._count_pool() == 1
