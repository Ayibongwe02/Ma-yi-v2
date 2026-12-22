from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.download_oanda_history import DEFAULT_ARCHIVE_DIR, _archive_path, load_archive
from data.instruments import DEFAULT_TICKERS
from engine.ml.label_factory import run_factory


if __name__ == "__main__":
    output = ROOT / "data" / "store" / "ml" / "factory_labels_oanda_15m_90d_preview.jsonl"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing preview: {output}")

    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(days=90)
    with tempfile.TemporaryDirectory(prefix="mayi_oanda_15m_") as temp_dir:
        archive_dir = Path(temp_dir)
        input_counts = {}
        for pair in DEFAULT_TICKERS:
            frame = load_archive(pair, "15m", archive_dir=DEFAULT_ARCHIVE_DIR)
            frame = frame.loc[frame.index >= start]
            if frame.empty:
                raise SystemExit(f"No 15m OANDA candles in the requested window for {pair}")
            frame.to_csv(_archive_path(pair, "15m", archive_dir))
            input_counts[pair] = {
                "candles": len(frame),
                "first": frame.index[0].isoformat(),
                "last": frame.index[-1].isoformat(),
            }

        report = run_factory(
            pairs=DEFAULT_TICKERS,
            timeframes=["15m"],
            out_path=output,
            parallel=True,
            min_abs_score=55.0,
            history_source="oanda_archive",
            archive_dir=archive_dir,
            progress=lambda done, total: print(
                f"Preview progress: {done}/{total} ({done * 100 // total}%)",
                flush=True,
            ),
        )

    print(json.dumps({"window_start": start.isoformat(), "input": input_counts, "factory": report}, indent=2))
    if not report.get("ok"):
        raise SystemExit(1)
