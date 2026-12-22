"""OANDA v20 candle provider for Ma-Yi."""

from __future__ import annotations

import os

import pandas as pd
import requests

from data.instruments import get_instrument


OANDA_BASE_URLS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}
OANDA_GRANULARITIES = {
    "15m": "M15",
    "1h": "H1",
    "4h": "H4",
    "1d": "D",
}


def fetch_oanda_history(
    pair: str,
    timeframe: str,
    bars: int = 5000,
    session: requests.Session | None = None,
) -> pd.DataFrame | None:
    token = os.environ.get("OANDA_API_KEY", "").strip()
    granularity = OANDA_GRANULARITIES.get(timeframe)
    if not token or granularity is None:
        return None

    environment = os.environ.get("OANDA_ENV", "practice").strip().lower()
    if environment not in OANDA_BASE_URLS:
        return None

    try:
        instrument = get_instrument(pair).oanda
    except KeyError:
        return None

    client = session or requests.Session()
    client.headers.update({
        "Authorization": f"Bearer {token}",
        "Accept-Datetime-Format": "RFC3339",
    })
    url = f"{OANDA_BASE_URLS[environment]}/v3/instruments/{instrument}/candles"
    try:
        response = client.get(
            url,
            params={
                "price": "M",
                "granularity": granularity,
                "count": max(1, min(int(bars), 5000)),
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        print(f"  [oanda_provider] request failed for {instrument}: {exc}")
        return None
    finally:
        if session is None:
            client.close()

    rows = []
    for candle in payload.get("candles", []):
        if not candle.get("complete", False):
            continue
        mid = candle.get("mid")
        if not isinstance(mid, dict):
            continue
        try:
            row = (
                pd.Timestamp(candle["time"]),
                float(mid["o"]),
                float(mid["h"]),
                float(mid["l"]),
                float(mid["c"]),
                int(candle.get("volume") or 0),
            )
        except (KeyError, TypeError, ValueError):
            continue
        rows.append(row)

    if not rows:
        return None

    frame = pd.DataFrame(
        rows,
        columns=("Datetime", "Open", "High", "Low", "Close", "Volume"),
    ).set_index("Datetime")
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame.index.name = "Datetime"
    return frame
