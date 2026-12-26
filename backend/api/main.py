"""Ma-yi FastAPI bridge for React desk (Stage 2/3).

Loads the full application from the committed main_impl snapshot (or GitHub
fallback), then registers the image-classifier router.
"""
from __future__ import annotations

import runpy
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_IMPL = ROOT / "main_impl.py"
_FALLBACK = (
    "https://raw.githubusercontent.com/Ayibongwe02/Ma-yi-v2/"
    "69054ae46f744e7c858c272cd559f0c16a3322b1/backend/api/main.py"
)

_ROUTER = '''
try:
    from api.image_classifier_routes import router as image_classifier_router
    app.include_router(image_classifier_router)
except Exception as _ic_err:
    print(f"[api] image-classifier routes not loaded: {_ic_err}")
'''


def _load() -> str:
    if _IMPL.is_file():
        return _IMPL.read_text(encoding="utf-8")
    print("[api] main_impl.py missing — fetching known-good main from GitHub")
    with urllib.request.urlopen(_FALLBACK, timeout=60) as resp:
        return resp.read().decode("utf-8")


def _ensure_router(src: str) -> str:
    if "image_classifier_router" in src:
        return src
    needle = "app.add_middleware(GZipMiddleware, minimum_size=500)\n"
    if needle in src:
        return src.replace(needle, needle + _ROUTER, 1)
    return src + "\n" + _ROUTER


_source = _ensure_router(_load())
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
    tmp.write(_source)
    _path = tmp.name
try:
    _ns = runpy.run_path(_path, run_name=__name__)
finally:
    Path(_path).unlink(missing_ok=True)

globals().update({k: v for k, v in _ns.items() if not k.startswith("__")})
app = _ns["app"]
