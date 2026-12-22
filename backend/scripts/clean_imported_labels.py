from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.instruments import get_instrument

DEFAULT_INPUT = ROOT / "data" / "store" / "ml" / "imported_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "store" / "ml" / "imported_labels.cleaned.jsonl"


def _find_value(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return None


def _contains_synthetic_marker(value: Any) -> bool:
    if isinstance(value, dict):
        source_keys = {
            "source",
            "data_source",
            "market_data_source",
            "provider",
            "seed",
            "dataset",
            "synthetic",
            "is_synthetic",
        }
        for key, item in value.items():
            normalized_key = str(key).strip().lower().replace("-", "_")
            if normalized_key in source_keys or "synthetic" in normalized_key:
                if item is True:
                    return True
                if isinstance(item, str) and "synth" in item.lower():
                    return True
            if isinstance(item, (dict, list, tuple)) and _contains_synthetic_marker(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_synthetic_marker(item) for item in value)
    return False


def _is_synthetic(row: dict[str, Any]) -> bool:
    symbol = str(_find_value(row, "pair", "symbol", "ticker", "instrument") or "")
    return "synth" in symbol.lower() or _contains_synthetic_marker(row)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _load_price_ranges(path: Path | None) -> dict[str, tuple[float, float]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("price range file must contain a JSON object")
    ranges: dict[str, tuple[float, float]] = {}
    for pair, bounds in raw.items():
        if isinstance(bounds, dict):
            low, high = bounds.get("min"), bounds.get("max")
        elif isinstance(bounds, list) and len(bounds) == 2:
            low, high = bounds
        else:
            raise ValueError(f"range for {pair!r} must be [min, max] or {{min, max}}")
        low_value, high_value = _number(low), _number(high)
        if low_value is None or high_value is None or low_value <= 0 or low_value >= high_value:
            raise ValueError(f"invalid positive price range for {pair!r}")
        ranges[str(pair).strip().upper()] = (low_value, high_value)
    return ranges


def _instrument_and_range(
    pair: str,
    custom_ranges: dict[str, tuple[float, float]],
    min_price_factor: float,
    max_price_factor: float,
) -> tuple[str, tuple[float, float]] | None:
    try:
        instrument = get_instrument(pair)
    except KeyError:
        pair_key = pair.strip().upper()
        bounds = custom_ranges.get(pair_key)
        return (pair_key, bounds) if bounds else None

    canonical = instrument.ticker
    bounds = (
        custom_ranges.get(pair.strip().upper())
        or custom_ranges.get(canonical.upper())
        or custom_ranges.get(instrument.oanda.upper())
    )
    if bounds is None:
        typical = float(instrument.typical_price)
        bounds = (typical * min_price_factor, typical * max_price_factor)
    return canonical, bounds


def _row_timestamp(row: dict[str, Any]) -> str:
    for key in ("updated_at", "created_at", "imported_at", "ts"):
        value = row.get(key)
        if value:
            return str(value)
    return ""


def _duplicate_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    rr = row.get("rr")
    return (
        row["outcome"],
        round(row["entry"], 10),
        round(row["sl"], 10) if row.get("sl") is not None else None,
        round(row["tp"], 10) if row.get("tp") is not None else None,
        round(rr, 6) if rr is not None else None,
    )


def clean_rows(
    rows: list[dict[str, Any]],
    *,
    custom_ranges: dict[str, tuple[float, float]] | None = None,
    min_price_factor: float = 0.1,
    max_price_factor: float = 10.0,
    target_rr: float | None = None,
    rr_tolerance: float = 0.05,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if (
        not math.isfinite(min_price_factor)
        or not math.isfinite(max_price_factor)
        or not 0 < min_price_factor < max_price_factor
    ):
        raise ValueError("price factors must satisfy 0 < min < max")
    if target_rr is not None and (
        not math.isfinite(target_rr)
        or not math.isfinite(rr_tolerance)
        or target_rr <= 0
        or rr_tolerance < 0
    ):
        raise ValueError("target RR must be positive and RR tolerance non-negative")

    custom_ranges = custom_ranges or {}
    rejected: Counter[str] = Counter()
    grouped: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    ranges_used: dict[str, tuple[float, float]] = {}
    rr_counts: Counter[str] = Counter()
    parsed_count = 0

    for sequence, original in enumerate(rows):
        if not isinstance(original, dict):
            rejected["invalid_row"] += 1
            continue
        row = dict(original)
        if _is_synthetic(row):
            rejected["synthetic"] += 1
            continue

        outcome = str(row.get("outcome") or "").strip().lower()
        if outcome not in ("win", "loss"):
            rejected["non_closed_outcome"] += 1
            continue
        row["outcome"] = outcome

        raw_pair = str(_find_value(row, "pair", "symbol", "ticker", "instrument") or "").strip()
        if not raw_pair:
            rejected["missing_pair"] += 1
            continue
        pair_data = _instrument_and_range(
            raw_pair, custom_ranges, min_price_factor, max_price_factor
        )
        if pair_data is None:
            rejected["unsupported_instrument"] += 1
            continue
        canonical_pair, price_range = pair_data
        row["pair"] = canonical_pair
        ranges_used[canonical_pair] = price_range

        entry = _number(_find_value(row, "entry", "entry_price", "open_price", "price"))
        if entry is None or entry <= 0:
            rejected["invalid_entry"] += 1
            continue
        row["entry"] = entry
        direction_value = _number(row.get("direction", 1))
        if direction_value not in (-1, 1):
            rejected["missing_trade_identity"] += 1
            continue

        price_invalid = False
        for field, aliases in (
            ("sl", ("sl", "stop", "stop_loss")),
            ("tp", ("tp", "take_profit", "target")),
        ):
            raw_price = _find_value(row, *aliases)
            if raw_price is None:
                row[field] = None
                continue
            price = _number(raw_price)
            if price is None or price <= 0:
                price_invalid = True
                break
            row[field] = price
        if price_invalid:
            rejected["invalid_trade_level"] += 1
            continue
        if (
            row.get("sl") is not None
            and ((direction_value == 1 and row["sl"] >= entry) or (direction_value == -1 and row["sl"] <= entry))
        ) or (
            row.get("tp") is not None
            and ((direction_value == 1 and row["tp"] <= entry) or (direction_value == -1 and row["tp"] >= entry))
        ):
            rejected["invalid_trade_geometry"] += 1
            continue

        low, high = price_range
        if any(
            value is not None and not low <= value <= high
            for value in (entry, row.get("sl"), row.get("tp"))
        ):
            rejected["price_out_of_range"] += 1
            continue

        rr = _number(_find_value(row, "rr", "risk_reward"))
        if rr is not None:
            row["rr"] = rr
            rr_counts[f"{rr:.2f}"] += 1
        elif target_rr is not None:
            rejected["missing_rr"] += 1
            continue
        if target_rr is not None and (rr is None or abs(rr - target_rr) > rr_tolerance):
            rejected["rr_mismatch"] += 1
            continue

        timeframe = str(_find_value(row, "timeframe", "tf", "interval") or "").strip()
        bar_time = str(
            _find_value(row, "bar_time", "ts", "time", "datetime", "date", "entry_time") or ""
        ).strip()
        pattern = str(_find_value(row, "pattern", "setup", "strategy") or "unknown").strip().lower()
        if not timeframe or not bar_time:
            rejected["missing_trade_identity"] += 1
            continue

        row["timeframe"] = timeframe
        row["bar_time"] = bar_time
        row["pattern"] = pattern
        row["direction"] = int(direction_value)
        parsed_count += 1
        identity = (canonical_pair, timeframe, bar_time, pattern, int(direction_value))
        grouped[identity].append((sequence, row))

    cleaned: list[dict[str, Any]] = []
    duplicate_rows_removed = 0
    conflicting_groups = 0
    for candidates in grouped.values():
        signatures = {_duplicate_signature(row) for _, row in candidates}
        if len(signatures) > 1:
            rejected["conflicting_duplicate"] += len(candidates)
            conflicting_groups += 1
            continue
        if len(candidates) > 1:
            duplicate_rows_removed += len(candidates) - 1
        _, selected = max(
            candidates,
            key=lambda item: (_row_timestamp(item[1]), item[0]),
        )
        cleaned.append(selected)

    cleaned.sort(
        key=lambda row: (
            row["pair"],
            row["timeframe"],
            row["bar_time"],
            row["pattern"],
            row["direction"],
        )
    )
    report = {
        "input_rows": len(rows),
        "validated_rows_before_deduplication": parsed_count,
        "output_rows": len(cleaned),
        "duplicate_rows_removed": duplicate_rows_removed,
        "conflicting_duplicate_groups": conflicting_groups,
        "rejected_by_reason": dict(sorted(rejected.items())),
        "rr_distribution": dict(sorted(rr_counts.items())),
        "price_ranges": {
            pair: {"min": low, "max": high}
            for pair, (low, high) in sorted(ranges_used.items())
        },
        "price_range_policy": {
            "registered_instrument": "typical_price multiplied by configured factors",
            "min_price_factor": min_price_factor,
            "max_price_factor": max_price_factor,
            "custom_ranges_override_registry": True,
        },
    }
    return cleaned, report


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    invalid_json = 0
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                invalid_json += 1
    return rows, invalid_json


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=True, default=str) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean imported trade labels without overwriting the source by default.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--price-ranges", type=Path, help="JSON object of exact per-instrument min/max prices.")
    parser.add_argument("--min-price-factor", type=float, default=0.1)
    parser.add_argument("--max-price-factor", type=float, default=10.0)
    parser.add_argument("--target-rr", type=float, help="Optional RR filter; disabled unless supplied.")
    parser.add_argument("--rr-tolerance", type=float, default=0.05)
    parser.add_argument("--apply", action="store_true", help="Replace input only after creating a timestamped backup.")
    args = parser.parse_args()

    source = args.input.resolve()
    destination = source if args.apply else args.output.resolve()
    if destination == source and not args.apply:
        parser.error("output must differ from input unless --apply is specified")
    if not source.is_file():
        parser.error(f"input file does not exist: {source}")

    custom_ranges = _load_price_ranges(args.price_ranges)
    rows, invalid_json = _read_jsonl(source)
    cleaned, report = clean_rows(
        rows,
        custom_ranges=custom_ranges,
        min_price_factor=args.min_price_factor,
        max_price_factor=args.max_price_factor,
        target_rr=args.target_rr,
        rr_tolerance=args.rr_tolerance,
    )
    report["invalid_json_lines"] = invalid_json
    report["input_path"] = str(source)
    report["output_path"] = str(destination)

    if args.apply:
        if not cleaned:
            parser.error("refusing to replace input because cleanup produced zero valid rows")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = source.with_name(f"{source.name}.backup-{timestamp}")
        shutil.copy2(source, backup)
        report["backup_path"] = str(backup)

    _write_jsonl_atomic(destination, cleaned)
    report_path = args.report or destination.with_name(destination.name + ".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
