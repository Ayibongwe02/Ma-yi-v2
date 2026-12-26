"""Stage 5 delivery runner — loads core implementation with chart analysis hook."""
from __future__ import annotations

import runpy
import tempfile
import urllib.request
from pathlib import Path

_CORE = Path(__file__).resolve().parent / "runner_core.py"
_FALLBACK = (
    "https://raw.githubusercontent.com/Ayibongwe02/Ma-yi-v2/"
    "69054ae46f744e7c858c272cd559f0c16a3322b1/backend/delivery/runner.py"
)

_PATCH_IMPORT = '''
try:
    from chart_analysis_hook import attach_analysis
except Exception:
    attach_analysis = None  # type: ignore
'''

_PATCH_ATTACH = '''
            if attach_analysis is not None and i == last_i:
                try:
                    window = df.iloc[max(0, i - 79): i + 1]
                    rec = attach_analysis(rec, window)
                except Exception as _ca_err:
                    rec["_chart_analysis_error"] = str(_ca_err)
'''


def _load() -> str:
    if _CORE.is_file():
        return _CORE.read_text(encoding="utf-8")
    with urllib.request.urlopen(_FALLBACK, timeout=60) as resp:
        return resp.read().decode("utf-8")


def _patch(src: str) -> str:
    if "attach_analysis" in src and "chart_analysis_hook" in src:
        return src
    needle_imp = "from trade_params import compute_trade_levels, max_bars_for_hold_hours, simulate_outcome"
    if needle_imp in src and "chart_analysis_hook" not in src:
        src = src.replace(needle_imp, needle_imp + _PATCH_IMPORT, 1)
    # Insert analysis attach before fired_signals.append(rec) for the newest bar path
    marker = "            fired_signals.append(rec)"
    if marker in src and "attach_analysis is not None and i == last_i" not in src:
        src = src.replace(marker, _PATCH_ATTACH + marker, 1)
    return src


_source = _patch(_load())
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
    tmp.write(_source)
    _path = tmp.name
try:
    _ns = runpy.run_path(_path, run_name=__name__)
finally:
    Path(_path).unlink(missing_ok=True)

globals().update({k: v for k, v in _ns.items() if not k.startswith("__")})

if __name__ == "__main__":
    main()  # noqa: F821
