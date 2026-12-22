import pandas as pd
import pytest

from data.download_oanda_history import (
    OandaDownloadError,
    _manifest_path,
    _resample_complete_bars,
    _validate_existing_archive,
    fetch_m1_history,
)


class _Response:
    status_code = 200
    headers = {}

    def __init__(self, candles):
        self._candles = candles

    def json(self):
        return {"candles": self._candles}


class _Session:
    def __init__(self, pages):
        self.pages = list(pages)
        self.headers = {}
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append((url, dict(params), timeout))
        return _Response(self.pages.pop(0))


def _candle(timestamp, *, complete=True, price="1.10000"):
    return {
        "time": timestamp,
        "complete": complete,
        "volume": 2,
        "mid": {"o": price, "h": "1.10100", "l": "1.09900", "c": price},
    }


def test_fetch_m1_history_pages_forward_without_gaps_or_auth_in_url():
    start = pd.Timestamp("2026-10-01T00:00:00Z")
    end = pd.Timestamp("2026-10-01T00:04:00Z")
    session = _Session(
        [
            [
                _candle("2026-10-01T00:00:00Z"),
                _candle("2026-10-01T00:01:00Z"),
            ],
            [_candle("2026-10-01T00:02:00Z")],
        ]
    )

    result = fetch_m1_history(
        "EURUSD=X",
        start,
        end,
        token="test-token",
        page_size=2,
        request_delay=0,
        session=session,
    )

    assert len(result) == 3
    assert result.index[0] == start
    assert result.index[-1] == pd.Timestamp("2026-10-01T00:02:00Z")
    assert session.calls[0][1]["count"] == 2
    assert "to" not in session.calls[0][1]
    assert session.calls[1][1]["from"] == "2026-10-01T00:02:00Z"
    assert session.calls[1][1]["includeFirst"] == "true"
    assert "test-token" not in session.calls[0][0]
    assert session.headers["Authorization"] == "Bearer test-token"


def test_resampler_excludes_incomplete_timeframe_bars():
    index = pd.date_range("2025-01-01T00:00:00Z", periods=30, freq="min").delete(20)
    m1 = pd.DataFrame(
        {
            "Open": 1.1,
            "High": 1.101,
            "Low": 1.099,
            "Close": 1.1,
            "Volume": 1,
        },
        index=index,
    )

    bars = _resample_complete_bars(m1, "15m")

    assert len(bars) == 1
    assert bars.index[0] == pd.Timestamp("2025-01-01T00:00:00Z")


def test_archive_refuses_to_mix_practice_and_live_history(tmp_path):
    manifest_path = _manifest_path("EURUSD=X", tmp_path)
    manifest_path.write_text(
        '{"source":"OANDA v20 midpoint candles","environment":"practice","instrument":"EUR_USD"}',
        encoding="utf-8",
    )

    with pytest.raises(OandaDownloadError, match="provenance does not match"):
        _validate_existing_archive("EURUSD=X", "live", tmp_path)
