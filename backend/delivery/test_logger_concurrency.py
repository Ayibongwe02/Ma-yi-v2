import json
import threading
from pathlib import Path

import logger


def test_concurrent_rewrites_use_unique_temp_files(tmp_path: Path, monkeypatch):
    target = tmp_path / "signals.jsonl"
    monkeypatch.setattr(logger, "_log_path", target)
    barrier = threading.Barrier(8)
    failures = []

    def rewrite(index: int) -> None:
        try:
            barrier.wait(timeout=5)
            logger._rewrite([{"id": index}])
        except Exception as exc:
            failures.append(exc)

    threads = [threading.Thread(target=rewrite, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert failures == []
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert 0 <= rows[0]["id"] < 8
    assert list(tmp_path.glob("signals.jsonl.*.tmp")) == []


def test_update_outcome_persists_broker_provenance(tmp_path: Path, monkeypatch):
    target = tmp_path / "signals.jsonl"
    target.write_text(json.dumps({"id": 7, "outcome": "pending", "meta": {"source": "live"}}) + "\n")
    monkeypatch.setattr(logger, "_log_path", target)

    logger.update_outcome(7, "loss", auto_retrain=False, outcome_source="broker")

    row = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
    assert row["outcome"] == "loss"
    assert row["meta"]["outcome_source"] == "broker"


def test_update_outcome_persists_exit_policy_details(tmp_path: Path, monkeypatch):
    target = tmp_path / "signals.jsonl"
    target.write_text(json.dumps({"id": 8, "outcome": "pending", "meta": {}}) + "\n")
    monkeypatch.setattr(logger, "_log_path", target)

    logger.update_outcome(
        8,
        "win",
        auto_retrain=False,
        exit_details={"reason": "model_profit_exit", "r_multiple": 0.5},
    )

    row = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
    assert row["meta"]["exit"]["reason"] == "model_profit_exit"
    assert row["meta"]["exit"]["r_multiple"] == 0.5
