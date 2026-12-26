"""Fuse visual CNN bias with pattern/context signals into Nova-style cards."""

from __future__ import annotations

from typing import Any


def _direction_from_label(label: str) -> int:
    if label == "bullish":
        return 1
    if label == "bearish":
        return -1
    return 0


def analyze_signal_with_chart(
    signal: dict[str, Any],
    ohlc_window,
    *,
    min_confidence: float = 0.45,
) -> dict[str, Any]:
    """Attach chart_analysis to a fired signal dict.

    Returns the same dict with optional chart_analysis key:
      direction, confidence, entry, sl, tp, reasons, visual_label
    """
    out = dict(signal)
    try:
        from engine.image_inference import get_classifier

        clf = get_classifier()
        pred = clf.predict_ohlc_window(ohlc_window)
    except Exception as exc:
        out["chart_analysis"] = {
            "available": False,
            "reason": f"classifier unavailable: {exc}",
        }
        return out

    label = str(pred.get("label") or "neutral")
    conf = float(pred.get("confidence") or 0.0)
    visual_dir = _direction_from_label(label)
    signal_dir = int(signal.get("direction") or 0)

    reasons: list[str] = [
        f"Visual CNN: {label} ({conf:.0%} confidence)",
    ]
    if signal_dir and visual_dir and signal_dir == visual_dir:
        reasons.append("Visual bias agrees with pattern direction")
        bias = "confirm"
    elif signal_dir and visual_dir and signal_dir != visual_dir:
        reasons.append("Visual bias opposes pattern direction — caution")
        bias = "conflict"
    else:
        reasons.append("Visual bias neutral or weak")
        bias = "neutral"

    action = "WAIT"
    if conf >= min_confidence and bias == "confirm":
        action = "BUY" if signal_dir > 0 else "SELL"
    elif conf >= min_confidence and bias == "conflict":
        action = "WAIT"
    elif conf >= min_confidence and visual_dir != 0 and not signal_dir:
        action = "BUY" if visual_dir > 0 else "SELL"

    out["chart_analysis"] = {
        "available": True,
        "action": action,
        "visual_label": label,
        "confidence": conf,
        "probabilities": pred.get("probabilities"),
        "bias": bias,
        "entry": signal.get("entry"),
        "sl": signal.get("sl"),
        "tp": signal.get("tp"),
        "reasons": reasons,
        "model": pred.get("model"),
        "balanced_accuracy": pred.get("balanced_accuracy"),
    }
    return out
