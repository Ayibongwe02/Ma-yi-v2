from datetime import datetime, timezone


def test_next_scan_lands_just_after_bar_close(monkeypatch):
    import importlib, sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for sub in ("", "delivery", "data", "execution", "engine"):
        sys.path.insert(0, str(root / sub) if sub else str(root))
    main = importlib.import_module("api.main")
    monkeypatch.delenv("AUTO_SCAN_INTERVAL_SEC", raising=False)
    assert main.ScanBody().timeframe == "15m"
    assert main._auto_scan_interval_sec() == 900.0
    now = datetime(2026, 12, 4, 10, 20, 0, tzinfo=timezone.utc)
    assert main._seconds_until_next_bar("1h", now, 75) == 40 * 60 + 75
    assert main._seconds_until_next_bar("15m", now, 75) == 10 * 60 + 75
    now = datetime(2026, 12, 4, 10, 0, 30, tzinfo=timezone.utc)  # inside offset window
    assert main._seconds_until_next_bar("1h", now, 75) == 45


def test_default_scan_uses_live_market_mode_without_broker_execution(monkeypatch, tmp_path):
    import importlib, sys
    from pathlib import Path
    from types import SimpleNamespace

    root = Path(__file__).resolve().parent.parent
    for sub in ("", "delivery", "data", "execution", "engine"):
        sys.path.insert(0, str(root / sub) if sub else str(root))
    main = importlib.import_module("api.main")
    main.ENGINE_LOG = tmp_path / "engine.log"
    monkeypatch.setenv("EXECUTE_ENABLED", "true")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(main.subprocess, "run", fake_run)
    body = main.ScanBody()
    result = main._run_scan(refresh_bias=False)

    assert body.mode == "live"
    assert body.timeframe == "15m"
    assert captured["command"][captured["command"].index("--mode") + 1] == "live"
    assert captured["env"]["EXECUTE_ENABLED"] == "false"
    assert result["ok"] is True
