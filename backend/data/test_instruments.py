"""Smoke tests for the instrument registry and scale-aware helpers."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from instruments import (
    get_instrument,
    to_oanda_instrument,
    scale_params,
    DEFAULT_TICKERS,
)


def main():
    assert DEFAULT_TICKERS == ["EURUSD=X"]
    eurusd = get_instrument("EURUSD=X")
    assert eurusd.oanda == "EUR_USD"
    assert eurusd.pip_size == 0.0001
    eur_scale = scale_params("EURUSD=X")
    assert eur_scale["pip_size"] == 0.0001

    print("instrument registry OK")


if __name__ == "__main__":
    main()
