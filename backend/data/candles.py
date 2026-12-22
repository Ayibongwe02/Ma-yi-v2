"""
Stage 1 — Data ingestion.

Fetches OHLC candle data for configured pairs/timeframes and stores it
locally as CSV so the backtester (Stage 4) never has to re-fetch. Also
exposes a function to grab the latest closed candle for live use (Stage 5).

Data source priority:
1. OANDA v20 — primary live and history source.
2. Twelve Data — optional fallback.
3. Cached CSV — last resort for fetch_history() if live providers fail.

Yahoo/yfinance is intentionally not a live provider for Ma-Yi. Provider
changes must preserve OHLC shape and the instrument contract identity.
"""

from __future__ import annotations

import os
import time
import json
from pathlib import Path

import pandas as pd

from alt_provider import fetch_alt_history
from oanda_provider import OANDA_GRANULARITIES, fetch_oanda_history

DATA_DIR = Path(__file__).parent / "store"
DATA_DIR.mkdir(exist_ok=True)

# Timedelta for each supported timeframe — used to detect still-forming bars.
_TF_DELTA = {
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}


def _resample_to_4h(df: pd.DataFrame) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = df.resample("4h").agg(agg).dropna(how="any")
    return out


def _drop_forming_candle(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    Drop the last row when it is still forming (not yet closed).

    Live OHLC feeds can include the currently open bar. Alerting or training
    on that partial bar is unsafe — patterns and scores can
    change before the close. Mirror the conservative policy used by
    fetch_latest_candle(): only return fully closed candles.

    Logic:
- If the last bar's open time + timeframe duration is still in the
        future (UTC), treat it as forming and drop it.
- If we cannot parse times or have only one bar, fall back to dropping
        the last row when len > 1 (same as the previous fetch_latest_candle
        heuristic).
    """
    if df is None or df.empty or len(df) < 2:
        return df

    delta = _TF_DELTA.get(timeframe)
    if delta is None:
        # Unknown TF — conservative: drop last row
        return df.iloc[:-1].copy()

    try:
        last_open = df.index[-1]
        if not isinstance(last_open, pd.Timestamp):
            last_open = pd.Timestamp(last_open)
        # Normalize to UTC for comparison
        if last_open.tzinfo is None:
            last_open = last_open.tz_localize("UTC")
        else:
            last_open = last_open.tz_convert("UTC")

        now = pd.Timestamp.now(tz="UTC")
        # Bar is still forming if its close time is still in the future
        # (with a small 5s grace so we don't race the exact second of close)
        close_time = last_open + delta
        if now < close_time - pd.Timedelta(seconds=5):
            return df.iloc[:-1].copy()
        return df
    except Exception:
        # Fallback: always drop the most recent row when we have history
        return df.iloc[:-1].copy()


def _twelve_data_key_set() -> bool:
    return bool(os.environ.get("TWELVE_DATA_API_KEY", "").strip())


def _period_to_bars(period: str, timeframe: str) -> int:
    """Convert a period such as 60d into an approximate provider bar count."""
    delta = _TF_DELTA.get(timeframe)
    try:
        days = int(period.strip().lower().rstrip("d"))
    except (ValueError, AttributeError):
        days = 60  # sane default if period isn't a plain "Nd" string

    if not delta or delta.total_seconds() <= 0:
        return 300

    candles_per_day = pd.Timedelta(days=1) / delta
    bars = int(days * candles_per_day * 1.15) + 10
    return max(10, min(bars, 5000))


def _cache_age_sec(pair: str, timeframe: str) -> float | None:
    path = _cache_path(pair, timeframe)
    if not path.exists():
        return None
    return time.time() - path.stat().st_mtime


# If a fresh fetch is rate-limited after all retries, a cached copy of the
# same pair/timeframe younger than this is considered good enough to use
# instead of producing zero signals for the cycle. Set generously relative
# to MONITOR_INTERVAL_SEC / AUTO_SCAN_INTERVAL_SEC so a couple of missed
# cycles in a row don't force a hard failure.
_STALE_CACHE_MAX_AGE_SEC = float(os.environ.get("CANDLE_CACHE_MAX_AGE_SEC", "10800"))  # 3h


def fetch_history(pair: str, timeframe: str, period: str = "60d") -> pd.DataFrame:
    """
    Fetch historical OHLC candles for a pair/timeframe and cache to CSV.

    Always returns only *closed* candles (the still-forming bar is trimmed),
    matching the contract of fetch_latest_candle(). Downstream engines,
    live alerts, and ML training must never see a partial bar.

    pair: canonical ticker or OANDA instrument, e.g. "EURUSD=X" or "XAU_USD"
    timeframe: one of "15m", "1h", "4h", "1d"
    period: approximate requested history window.

    Falls back to the last cached CSV for this pair/timeframe if it is not
    older than CANDLE_CACHE_MAX_AGE_SEC (default 3h).
    """
    if timeframe not in OANDA_GRANULARITIES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    bars = _period_to_bars(period, timeframe)

    oanda_df = fetch_oanda_history(pair, timeframe, bars=bars)
    if oanda_df is not None and not oanda_df.empty:
        oanda_df = _drop_forming_candle(oanda_df, timeframe)
        if not oanda_df.empty:
            _save(oanda_df, pair, timeframe, source="oanda_v20")
            return oanda_df

    if _twelve_data_key_set():
        alt_df = fetch_alt_history(pair, timeframe, bars=bars)
        if alt_df is not None and not alt_df.empty:
            alt_df = _drop_forming_candle(alt_df, timeframe)
            if not alt_df.empty:
                _save(alt_df, pair, timeframe, source="twelve_data")
                return alt_df

    age = _cache_age_sec(pair, timeframe)
    if age is not None and age <= _STALE_CACHE_MAX_AGE_SEC:
        print(
            f"  [candles] {pair} @ {timeframe} live providers unavailable "
            f"— using cached data ({age / 60:.0f}m old)."
        )
        return load_cached(pair, timeframe)

    raise RuntimeError(
        f"No OANDA/Twelve Data candles returned for {pair} @ {timeframe} "
        f"(period={period}); no fresh-enough cache is available"
    )


def _cache_path(pair: str, timeframe: str) -> Path:
    safe_pair = pair.replace("=", "_").replace("/", "_")
    return DATA_DIR / f"{safe_pair}_{timeframe}.csv"


def _cache_source_path(pair: str, timeframe: str) -> Path:
    return _cache_path(pair, timeframe).with_suffix(".source.json")


def cache_source(pair: str, timeframe: str) -> dict | None:
    path = _cache_source_path(pair, timeframe)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _save(
    df: pd.DataFrame,
    pair: str,
    timeframe: str,
    *,
    source: str = "unknown",
) -> None:
    df.to_csv(_cache_path(pair, timeframe))
    metadata = {
        "source": source,
        "pair": pair,
        "timeframe": timeframe,
        "saved_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    _cache_source_path(pair, timeframe).write_text(
        json.dumps(metadata, sort_keys=True),
        encoding="utf-8",
    )


def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Force a clean, sorted, de-duplicated, tz-aware (UTC) DatetimeIndex.

    CSVs written across a DST change contain mixed UTC offsets
    (e.g. -05:00 / -04:00). pandas cannot parse those into a DatetimeIndex
    with parse_dates=True and silently leaves a plain string Index, which
    later crashes df.resample() with "Only valid with DatetimeIndex".
    utc=True converts every offset to UTC so the index is always valid.
    """
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        idx = df.index.tz_convert("UTC")
    else:
        idx = pd.to_datetime(df.index, utc=True, errors="coerce")
    df = df.copy()
    df.index = idx
    df = df[~df.index.isna()]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "Datetime"
    return df


def load_cached(pair: str, timeframe: str) -> pd.DataFrame:
    """Load previously cached candles without hitting the network.

    Still applies the forming-bar trim so a stale cache written before this
    fix (or mid-bar) never feeds an incomplete candle into charts/engine.
    """
    path = _cache_path(pair, timeframe)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached data for {pair} @ {timeframe}. Run fetch_history() first."
        )
    df = pd.read_csv(path, index_col="Datetime")
    df = normalize_index(df)
    return _drop_forming_candle(df, timeframe)


def fetch_latest_candle(pair: str, timeframe: str) -> pd.Series:
    """
    Return the most recent *closed* candle for a pair/timeframe.
    Used by the live delivery module (Stage 5) — pulls a short recent
    window rather than the full history for speed.

    Shares the same forming-bar trim as fetch_history() so live and
    historical paths never disagree on which bar is "current".

    Uses the same OANDA-first / Twelve Data fallback priority as
    fetch_history().
    """
    bars = _period_to_bars("5d", timeframe)
    oanda_df = fetch_oanda_history(pair, timeframe, bars=bars)
    if oanda_df is not None and not oanda_df.empty:
        oanda_df = _drop_forming_candle(oanda_df, timeframe)
        if not oanda_df.empty:
            return oanda_df.iloc[-1]

    if _twelve_data_key_set():
        alt_df = fetch_alt_history(pair, timeframe, bars=bars)
        if alt_df is not None and not alt_df.empty:
            alt_df = _drop_forming_candle(alt_df, timeframe)
            if not alt_df.empty:
                return alt_df.iloc[-1]

    raise RuntimeError(
        f"No recent OANDA/Twelve Data candles for {pair} @ {timeframe}"
    )


def load_pairs_from_env() -> tuple[list[str], list[str]]:
    """Read PAIRS and TIMEFRAMES from environment (.env), with fallback defaults."""
    pairs = os.environ.get("PAIRS", "EURUSD=X").split(",")
    timeframes = os.environ.get("TIMEFRAMES", "15m").split(",")
    return [p.strip() for p in pairs], [t.strip() for t in timeframes]
