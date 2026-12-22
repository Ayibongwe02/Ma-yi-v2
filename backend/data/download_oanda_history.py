from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import candles
from data.instruments import DEFAULT_TICKERS, get_instrument

DEFAULT_ARCHIVE_DIR = candles.DATA_DIR / "oanda_history"
DEFAULT_FACTORY_PREVIEW = ROOT / "data" / "store" / "ml" / "factory_labels_oanda_preview.jsonl"
MAX_CANDLES_PER_REQUEST = 5000
OANDA_BASE_URLS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}
TIMEFRAME_RULES = {
    "15m": ("15min", pd.Timedelta(minutes=15)),
    "1h": ("1h", pd.Timedelta(hours=1)),
    "4h": ("4h", pd.Timedelta(hours=4)),
}
_M1 = pd.Timedelta(minutes=1)


class OandaDownloadError(RuntimeError):
    pass


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "instrument"


def _archive_path(pair: str, timeframe: str, archive_dir: Path) -> Path:
    instrument = get_instrument(pair)
    suffix = "M1" if timeframe == "M1" else timeframe
    return archive_dir / f"{_safe_name(instrument.ticker)}_{suffix}.csv"


def _manifest_path(pair: str, archive_dir: Path) -> Path:
    instrument = get_instrument(pair)
    return archive_dir / f"{_safe_name(instrument.ticker)}_manifest.json"


def _validate_existing_archive(pair: str, environment: str, archive_dir: Path) -> None:
    instrument = get_instrument(pair)
    manifest_path = _manifest_path(pair, archive_dir)
    raw_path = _archive_path(pair, "M1", archive_dir)
    if not manifest_path.exists():
        if raw_path.exists():
            raise OandaDownloadError(
                f"existing archive has no provenance manifest: {raw_path}; "
                "use a new --archive-dir or move the unverified archive aside"
            )
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise OandaDownloadError(f"existing archive manifest is unreadable: {manifest_path}") from None
    if (
        manifest.get("source") != "OANDA v20 midpoint candles"
        or manifest.get("instrument") != instrument.oanda
        or manifest.get("environment") != environment
    ):
        raise OandaDownloadError(
            f"existing archive provenance does not match {environment}/{instrument.oanda}; "
            "use a separate --archive-dir"
        )


def _parse_utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _format_oanda_time(timestamp: pd.Timestamp) -> str:
    return timestamp.tz_convert("UTC").isoformat(timespec="seconds").replace("+00:00", "Z")


def _retry_delay(response: Any, attempt: int) -> float:
    try:
        retry_after = float(response.headers.get("Retry-After", ""))
        if math.isfinite(retry_after):
            return min(max(retry_after, 0.0), 60.0)
    except (AttributeError, TypeError, ValueError):
        pass
    return min(2.0**attempt, 30.0)


def _response_error_message(response: Any) -> str:
    try:
        payload = response.json()
    except (ValueError, requests.RequestException):
        return "request rejected"
    if isinstance(payload, dict):
        message = payload.get("errorMessage") or payload.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()[:240]
    return "request rejected"


def _get_page(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    for attempt in range(5):
        try:
            response = session.get(url, params=params, timeout=timeout)
        except requests.RequestException:
            if attempt == 4:
                raise OandaDownloadError("OANDA request failed after retries") from None
            time.sleep(min(2.0**attempt, 30.0))
            continue

        status = int(response.status_code)
        if status == 429 or 500 <= status < 600:
            if attempt == 4:
                raise OandaDownloadError(f"OANDA returned HTTP {status} after retries")
            time.sleep(_retry_delay(response, attempt))
            continue
        if not 200 <= status < 300:
            detail = _response_error_message(response)
            raise OandaDownloadError(f"OANDA returned HTTP {status}: {detail}")
        try:
            payload = response.json()
        except (ValueError, requests.RequestException):
            raise OandaDownloadError("OANDA returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise OandaDownloadError("OANDA returned an unexpected response shape")
        if payload.get("errorMessage"):
            message = str(payload["errorMessage"])[:240]
            raise OandaDownloadError(f"OANDA rejected the request: {message}")
        return payload
    raise OandaDownloadError("OANDA request failed after retries")


def fetch_m1_history(
    pair: str,
    start: str | datetime | pd.Timestamp,
    end: str | datetime | pd.Timestamp,
    *,
    token: str,
    environment: str = "practice",
    page_size: int = MAX_CANDLES_PER_REQUEST,
    request_delay: float = 0.15,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch complete OANDA midpoint M1 candles, paging forward without gaps."""
    if not token.strip():
        raise ValueError("OANDA token is required")
    if environment not in OANDA_BASE_URLS:
        raise ValueError("environment must be 'practice' or 'live'")
    if not 1 <= page_size <= MAX_CANDLES_PER_REQUEST:
        raise ValueError(f"page_size must be between 1 and {MAX_CANDLES_PER_REQUEST}")
    if not math.isfinite(request_delay) or request_delay < 0:
        raise ValueError("request_delay must be finite and non-negative")

    instrument = get_instrument(pair).oanda
    cursor = _parse_utc(start)
    end_time = _parse_utc(end)
    if cursor >= end_time:
        raise ValueError("start must be earlier than end")

    client = session or requests.Session()
    client.headers.update({"Authorization": f"Bearer {token}", "Accept-Datetime-Format": "RFC3339"})
    url = f"{OANDA_BASE_URLS[environment]}/v3/instruments/{instrument}/candles"
    pages: list[pd.DataFrame] = []
    try:
        while cursor < end_time:
            params = {
                "price": "M",
                "granularity": "M1",
                "from": _format_oanda_time(cursor),
                "count": page_size,
                "includeFirst": "true",
            }
            payload = _get_page(client, url, params)
            items = payload.get("candles")
            if not isinstance(items, list):
                raise OandaDownloadError("OANDA response did not contain a candles list")
            if not items:
                break

            latest_time: pd.Timestamp | None = None
            page_rows: list[tuple[Any, ...]] = []
            for candle in items:
                try:
                    candle_time = _parse_utc(candle["time"])
                except (KeyError, TypeError, ValueError):
                    raise OandaDownloadError("OANDA returned a candle with an invalid timestamp") from None
                if latest_time is None or candle_time > latest_time:
                    latest_time = candle_time
                if not candle.get("complete", False):
                    continue
                mid = candle.get("mid")
                if not isinstance(mid, dict):
                    raise OandaDownloadError("OANDA midpoint candle is missing OHLC values")
                open_price = _finite_price(mid.get("o"))
                high_price = _finite_price(mid.get("h"))
                low_price = _finite_price(mid.get("l"))
                close_price = _finite_price(mid.get("c"))
                if (
                    open_price is None
                    or high_price is None
                    or low_price is None
                    or close_price is None
                    or min(open_price, high_price, low_price, close_price) <= 0
                ):
                    raise OandaDownloadError("OANDA returned invalid candle prices")
                if low_price > min(open_price, close_price) or high_price < max(open_price, close_price) or low_price > high_price:
                    raise OandaDownloadError("OANDA returned inconsistent OHLC values")
                if cursor <= candle_time < end_time:
                    page_rows.append(
                        (candle_time, open_price, high_price, low_price, close_price, int(candle.get("volume") or 0))
                    )

            if page_rows:
                page = pd.DataFrame(
                    page_rows,
                    columns=("Datetime", "Open", "High", "Low", "Close", "Volume"),
                ).set_index("Datetime")
                pages.append(page)

            if latest_time is None or len(items) < page_size or latest_time >= end_time:
                break
            next_cursor = latest_time + _M1
            if next_cursor <= cursor:
                raise OandaDownloadError("OANDA pagination did not advance")
            cursor = next_cursor
            if request_delay:
                time.sleep(request_delay)
    finally:
        if session is None:
            client.close()

    if not pages:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([], tz="UTC", name="Datetime"))
    result = pd.concat(pages)
    result = candles.normalize_index(result)
    result = result.loc[(result.index >= _parse_utc(start)) & (result.index < end_time)]
    return result


def _finite_price(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _resample_complete_bars(m1: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if timeframe not in TIMEFRAME_RULES:
        raise ValueError(f"unsupported output timeframe: {timeframe}")
    rule, duration = TIMEFRAME_RULES[timeframe]
    normalized = candles.normalize_index(m1)
    aggregation = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    bars = normalized.resample(rule, origin="start_day", label="left", closed="left").agg(aggregation)
    counts = normalized["Close"].resample(
        rule, origin="start_day", label="left", closed="left"
    ).count()
    bars = bars.loc[counts >= int(duration / _M1)].dropna(how="any")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=5)
    bars = bars.loc[bars.index + duration <= cutoff]
    bars.index.name = "Datetime"
    return bars


def _write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as output:
            frame.to_csv(output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _read_archive(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    existing = pd.read_csv(path, index_col="Datetime")
    return candles.normalize_index(existing)


def _merge_archive(path: Path, downloaded: pd.DataFrame) -> pd.DataFrame:
    existing = _read_archive(path)
    merged = pd.concat((existing, downloaded))
    merged = candles.normalize_index(merged)
    return merged


def load_archive(
    pair: str,
    timeframe: str,
    *,
    archive_dir: Path | None = None,
) -> pd.DataFrame:
    """Load downloaded, closed OANDA candles for label_factory without network access."""
    if timeframe not in TIMEFRAME_RULES:
        raise ValueError(f"unsupported archive timeframe: {timeframe}")
    root = Path(archive_dir or DEFAULT_ARCHIVE_DIR)
    path = _archive_path(pair, timeframe, root)
    if not path.is_file():
        raise FileNotFoundError(f"OANDA archive not found for {pair} @ {timeframe}: {path}")
    frame = candles.normalize_index(pd.read_csv(path, index_col="Datetime"))
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(f"OANDA archive is empty or missing OHLCV columns: {path}")
    return candles._drop_forming_candle(frame, timeframe)


def download_pair(
    pair: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    token: str,
    environment: str,
    timeframes: list[str],
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    request_delay: float = 0.15,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    instrument = get_instrument(pair)
    archive_dir = Path(archive_dir)
    _validate_existing_archive(instrument.ticker, environment, archive_dir)
    m1 = fetch_m1_history(
        instrument.ticker,
        start,
        end,
        token=token,
        environment=environment,
        request_delay=request_delay,
        session=session,
    )
    if m1.empty:
        raise OandaDownloadError(f"OANDA returned no complete M1 candles for {instrument.ticker}")

    raw_path = _archive_path(instrument.ticker, "M1", archive_dir)
    raw_archive = _merge_archive(raw_path, m1)
    _write_csv_atomic(raw_path, raw_archive)

    timeframe_reports: dict[str, dict[str, Any]] = {}
    for timeframe in timeframes:
        bars = _resample_complete_bars(raw_archive, timeframe)
        if bars.empty:
            timeframe_reports[timeframe] = {"candles": 0, "error": "no complete bars after resampling"}
            continue
        archive_path = _archive_path(instrument.ticker, timeframe, archive_dir)
        _write_csv_atomic(archive_path, bars)
        candles._save(bars, instrument.ticker, timeframe)
        timeframe_reports[timeframe] = {
            "candles": len(bars),
            "first": bars.index[0].isoformat(),
            "last": bars.index[-1].isoformat(),
            "archive": str(archive_path),
        }

    failed_timeframes = [
        timeframe
        for timeframe, result in timeframe_reports.items()
        if result.get("error")
    ]
    downloaded_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "source": "OANDA v20 midpoint candles",
        "environment": environment,
        "instrument": instrument.oanda,
        "ticker": instrument.ticker,
        "source_granularity": "M1",
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "downloaded_at": downloaded_at,
        "m1_candles": len(raw_archive),
        "archive_first": raw_archive.index[0].isoformat(),
        "archive_last": raw_archive.index[-1].isoformat(),
        "timeframes": timeframe_reports,
    }
    _write_json_atomic(_manifest_path(instrument.ticker, archive_dir), manifest)
    if failed_timeframes:
        raise OandaDownloadError(
            "no complete resampled bars for " + ", ".join(failed_timeframes)
        )
    return manifest


def _load_env_file() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def _resolve_token() -> str:
    return os.environ.get("OANDA_API_KEY", "").strip()


def _parse_cli_time(value: str) -> pd.Timestamp:
    try:
        return _parse_utc(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"invalid ISO-8601 datetime: {value}") from None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download OANDA midpoint history for backtests; this tool does not place orders."
    )
    parser.add_argument("--years", type=int, default=3, help="History depth when --start/--end are omitted.")
    parser.add_argument("--start", type=_parse_cli_time)
    parser.add_argument("--end", type=_parse_cli_time)
    parser.add_argument("--pairs", default=",".join(DEFAULT_TICKERS))
    parser.add_argument("--timeframes", default="15m,1h,4h")
    parser.add_argument("--environment", choices=tuple(OANDA_BASE_URLS))
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--request-delay", type=float, default=0.15)
    parser.add_argument(
        "--generate-factory-preview",
        action="store_true",
        help="After download, replay the backtest engine from OANDA archives into a separate preview file.",
    )
    parser.add_argument("--factory-output", type=Path, default=DEFAULT_FACTORY_PREVIEW)
    args = parser.parse_args()

    _load_env_file()
    environment = (args.environment or os.environ.get("OANDA_ENV", "practice")).strip().lower()
    if environment not in OANDA_BASE_URLS:
        parser.error("OANDA_ENV must be 'practice' or 'live'")
    if (args.start is None) != (args.end is None):
        parser.error("--start and --end must be supplied together")
    if args.start is not None:
        start, end = args.start, args.end
    else:
        if not 1 <= args.years <= 10:
            parser.error("--years must be between 1 and 10")
        end = pd.Timestamp.now(tz="UTC").floor("min")
        start = end - pd.Timedelta(days=365 * args.years)
    if start >= end:
        parser.error("--start must be earlier than --end")
    if not math.isfinite(args.request_delay) or args.request_delay < 0:
        parser.error("--request-delay must be finite and non-negative")

    pairs = list(dict.fromkeys(item.strip() for item in args.pairs.split(",") if item.strip()))
    timeframes = list(dict.fromkeys(item.strip() for item in args.timeframes.split(",") if item.strip()))
    if not pairs:
        parser.error("--pairs must contain at least one instrument")
    if not timeframes:
        parser.error("--timeframes must contain at least one timeframe")
    invalid_timeframes = sorted(set(timeframes) - set(TIMEFRAME_RULES))
    if invalid_timeframes:
        parser.error(f"unsupported timeframes: {', '.join(invalid_timeframes)}")

    token = _resolve_token()
    if not token:
        parser.error(
            "OANDA_API_KEY is missing; export it, or add it to backend .env "
            "and install python-dotenv."
        )

    report: dict[str, Any] = {
        "source": "OANDA v20 midpoint candles",
        "environment": environment,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "timeframes": timeframes,
        "instruments": [],
    }
    failures = 0
    for pair in pairs:
        try:
            result = download_pair(
                pair,
                start,
                end,
                token=token,
                environment=environment,
                timeframes=timeframes,
                archive_dir=args.archive_dir,
                request_delay=args.request_delay,
            )
            report["instruments"].append({"ok": True, **result})
            print(
                f"{result['ticker']}: {result['m1_candles']} archived M1 candles; "
                f"{len(result['timeframes'])} output timeframes"
            )
        except (KeyError, OandaDownloadError, OSError, ValueError) as exc:
            failures += 1
            report["instruments"].append(
                {"ok": False, "pair": pair, "error": f"{type(exc).__name__}: {exc}"}
            )
            print(f"{pair}: {type(exc).__name__}: {exc}", file=sys.stderr)

    if args.generate_factory_preview and failures == 0:
        from engine.ml.label_factory import run_factory

        factory_report = run_factory(
            pairs=pairs,
            timeframes=timeframes,
            parallel=True,
            history_source="oanda_archive",
            archive_dir=args.archive_dir,
            out_path=args.factory_output,
        )
        report["factory_preview"] = factory_report

    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
