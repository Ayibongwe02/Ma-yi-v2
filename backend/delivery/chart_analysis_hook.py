"""Helper used by the scan runner to attach chart analysis without blocking."""

from __future__ import annotations

from typing import Any


def attach_analysis(rec: dict[str, Any], ohlc_window) -> dict[str, Any]:
    """Best-effort chart analysis attach. Never raises."""
    try:
        from engine.chart_analyzer import analyze_signal_with_chart

        return analyze_signal_with_chart(rec, ohlc_window)
    except Exception as exc:
        out = dict(rec)
        out["_chart_analysis_error"] = str(exc)
        return out
