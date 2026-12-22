from __future__ import annotations

from scripts.clean_imported_labels import clean_rows


def _label(**overrides):
    row = {
        "pair": "EURUSD=X",
        "timeframe": "15m",
        "bar_time": "2026-10-01T10:00:00+00:00",
        "pattern": "engulfing",
        "direction": 1,
        "entry": 1.1,
        "sl": 1.09,
        "tp": 1.12,
        "rr": 1.5,
        "outcome": "win",
        "meta": {"source": "imported"},
    }
    row.update(overrides)
    return row


def test_clean_rows_drops_synthetic_and_bad_scale_then_deduplicates():
    duplicate = _label(id=2)
    rows = [
        _label(id=1),
        duplicate,
        _label(pair="SYNTH_EURUSD", id=3),
        _label(pair="^STOXX50E", entry=30.0, sl=29.0, tp=33.0, id=4),
    ]

    cleaned, report = clean_rows(rows)

    assert len(cleaned) == 1
    assert cleaned[0]["id"] == 2
    assert cleaned[0]["pair"] == "EURUSD=X"
    assert report["duplicate_rows_removed"] == 1
    assert report["rejected_by_reason"] == {
        "price_out_of_range": 1,
        "synthetic": 1,
    }


def test_clean_rows_rejects_conflicting_duplicate_outcomes():
    rows = [
        _label(outcome="win", id=1),
        _label(outcome="loss", id=2),
    ]

    cleaned, report = clean_rows(rows)

    assert cleaned == []
    assert report["conflicting_duplicate_groups"] == 1
    assert report["rejected_by_reason"]["conflicting_duplicate"] == 2


def test_explicit_range_allows_unregistered_instrument_and_optional_rr_filter():
    row = _label(
        pair="^GSPC",
        entry=6000.0,
        sl=5990.0,
        tp=6015.0,
        rr=1.5,
    )

    cleaned, report = clean_rows(
        [row],
        custom_ranges={"^GSPC": (1000.0, 10000.0)},
        target_rr=1.5,
    )

    assert len(cleaned) == 1
    assert cleaned[0]["pair"] == "^GSPC"
    assert report["price_ranges"]["^GSPC"] == {"min": 1000.0, "max": 10000.0}


def test_unknown_instrument_without_explicit_range_is_rejected():
    cleaned, report = clean_rows([_label(pair="^GSPC", entry=6000.0, sl=5990.0, tp=6015.0)])

    assert cleaned == []
    assert report["rejected_by_reason"]["unsupported_instrument"] == 1


def test_clean_rows_rejects_stop_and_target_on_wrong_side():
    cleaned, report = clean_rows([_label(sl=1.11, tp=1.08)])

    assert cleaned == []
    assert report["rejected_by_reason"]["invalid_trade_geometry"] == 1
