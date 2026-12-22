"""Validate human-approved image labels before they enter training."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


REQUIRED = {"image", "pair", "timeframe", "decision_time", "label", "reviewer", "review_status"}
ALLOWED_LABELS = {"bullish", "bearish", "neutral", "ambiguous", "no_setup"}


def validate(manifest: Path, dataset_dir: Path) -> dict:
    rows = []
    errors = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {number}: invalid JSON: {exc}")
            continue
        missing = sorted(REQUIRED - set(row))
        if missing:
            errors.append(f"line {number}: missing {missing}")
            continue
        if row["label"] not in ALLOWED_LABELS:
            errors.append(f"line {number}: unsupported label {row['label']}")
            continue
        if row["review_status"] != "approved":
            continue
        image = dataset_dir / row["image"]
        if not image.is_file():
            errors.append(f"line {number}: missing image {row['image']}")
            continue
        rows.append(row)
    counts = Counter(row["label"] for row in rows)
    return {
        "ok": not errors,
        "approved_samples": len(rows),
        "counts": dict(sorted(counts.items())),
        "errors": errors[:50],
        "error_count": len(errors),
        "minimum_recommended": 3000,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    args = parser.parse_args()
    dataset_dir = args.dataset_dir or args.manifest.parent
    print(json.dumps(validate(args.manifest, dataset_dir), indent=2))


if __name__ == "__main__":
    main()
