"""Generate no-look-ahead chart screenshots for the image-classifier MVP."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent


def forward_label(df: pd.DataFrame, index: int, horizon: int = 3, neutral_atr_fraction: float = 0.25) -> str:
    end = index + horizon
    if end >= len(df):
        return "unknown"
    start_close = float(df.iloc[index]["Close"])
    future_close = float(df.iloc[end]["Close"])
    window = df.iloc[max(0, index - 14): index + 1]
    true_range = (
        window["High"].astype(float)
        - window["Low"].astype(float)
    ).mean()
    threshold = float(true_range) * neutral_atr_fraction if math.isfinite(float(true_range)) else 0.0
    move = future_close - start_close
    if threshold and abs(move) < threshold:
        return "neutral"
    return "bullish" if move > 0 else "bearish"


LAYOUTS = ("dark", "light", "navy", "compact")


def render_chart(df: pd.DataFrame, path: Path, width: int = 960, height: int = 540, layout: str = "dark") -> None:
    palette = {
        "dark": ("#0b1220", "#1d2a40", "#25a66a", "#d65b67", "#aab8cf"),
        "light": ("#f5f7fb", "#d8deea", "#16865b", "#c94d57", "#40526d"),
        "navy": ("#071827", "#17324d", "#37b679", "#dc6673", "#bac9da"),
        "compact": ("#111827", "#374151", "#34d399", "#fb7185", "#d1d5db"),
    }
    background, grid, bullish, bearish, wick = palette.get(layout, palette["dark"])
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = (35, 20, 20, 35) if layout == "compact" else (55, 30, 30, 50)
    plot_w = width - left - right
    plot_h = height - top - bottom
    highs = df["High"].astype(float)
    lows = df["Low"].astype(float)
    lo, hi = float(lows.min()), float(highs.max())
    if hi <= lo:
        hi = lo + 1.0

    def y(price: float) -> int:
        return int(top + (hi - price) / (hi - lo) * plot_h)

    for i in range(5):
        yy = top + round(plot_h * i / 4)
        draw.line((left, yy, width - right, yy), fill=grid, width=1)

    n = len(df)
    slot = plot_w / max(n, 1)
    candle_w = max(2, int(slot * 0.62))
    for i, (_, row) in enumerate(df.iterrows()):
        x = int(left + (i + 0.5) * slot)
        op, hi_, lo_, cl = (
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
        )
        draw.line((x, y(hi_), x, y(lo_)), fill=wick, width=1)
        y1, y2 = y(op), y(cl)
        y1, y2 = min(y1, y2), max(y1, y2)
        color = bullish if cl >= op else bearish
        draw.rectangle((x - candle_w // 2, y1, x + candle_w // 2, y2), fill=color)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def generate(pair: str = "EURUSD=X", timeframe: str = "15m", period: str = "60d",
             window: int = 80, horizon: int = 3, output: Path | None = None,
             layouts: tuple[str, ...] = LAYOUTS) -> dict:
    from data.candles import fetch_history

    data = fetch_history(pair, timeframe, period=period)
    if data is None or data.empty:
        raise RuntimeError(f"No OHLC data available for {pair} @ {timeframe}")
    data = data.dropna(subset=["Open", "High", "Low", "Close"]).copy()

    output = output or (ROOT / "data" / "image_classifier" / "EURUSD_15m")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.jsonl"
    count = 0
    with manifest.open("w", encoding="utf-8") as handle:
        for index in range(window - 1, len(data) - horizon):
            label = forward_label(data, index, horizon=horizon)
            if label == "unknown":
                continue
            timestamp = str(data.index[index])
            safe_timestamp = timestamp.replace(":", "-").replace(" ", "_").replace("/", "-")
            for layout in layouts:
                image_name = f"{count:06d}_{layout}_{safe_timestamp}.png"
                render_chart(data.iloc[index - window + 1:index + 1], output / "images" / image_name, layout=layout)
                row = {
                    "image": f"images/{image_name}",
                    "pair": pair,
                    "timeframe": timeframe,
                    "decision_time": timestamp,
                    "window_bars": window,
                    "forward_horizon_bars": horizon,
                    "label": label,
                    "layout": layout,
                    "source": "oanda/twelve-data/cache",
                }
                handle.write(json.dumps(row) + "\n")
                count += 1
    return {"ok": True, "count": count, "output": str(output), "manifest": str(manifest)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", default="EURUSD=X")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--period", default="60d")
    parser.add_argument("--window", type=int, default=80)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(generate(args.pair, args.timeframe, args.period, args.window, args.horizon, args.output), indent=2))


if __name__ == "__main__":
    main()
