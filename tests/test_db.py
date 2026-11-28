"""Unit tests for the SQLite alert store (Week 12: unit testing)."""
from __future__ import annotations

import pytest

from services.db.store import AlertStore


def _results(alerts_truth):
    """alerts_truth: list of (alert: bool, is_attack: int)."""
    results, rows = [], []
    for i, (alert, truth) in enumerate(alerts_truth):
        rows.append({"pkt_count": 100 + i, "is_attack": truth, "attack_class": "T0814" if truth else "normal"})
        results.append({
            "agent": "agent1", "probability": 0.9 if alert else 0.1, "threshold": 0.5, "alert": alert,
            "attack_mappings": ([{"technique_id": "T0814", "name": "Denial of Service", "frameworks": {}}] if alert else []),
            "ground_truth": rows[-1]["attack_class"],
            "is_true_positive": (truth == 1) if alert else None,
        })
    return results, rows


@pytest.fixture
def store(tmp_path):
    return AlertStore(tmp_path / "t.db")


def test_schema_creates_tables(store):
    import sqlite3
    with sqlite3.connect(store.path) as c:
        names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "alerts", "feedback"} <= names


def test_record_run_counts_confusion_matrix(store):
    results, rows = _results([(True, 1), (True, 0), (False, 1), (False, 0)])
    run_id = store.record_run(agent="agent1", source="score", results=results, rows=rows, threshold=0.5)
    run = store.list_runs()[0]
    assert run["id"] == run_id
    assert (run["true_pos"], run["false_pos"], run["false_neg"], run["true_neg"]) == (1, 1, 1, 1)
    assert run["n_alerts"] == 2
    assert len(store.list_alerts()) == 2


def test_feedback_and_status(store):
    results, rows = _results([(True, 1)])
    store.record_run(agent="agent1", source="score", results=results, rows=rows, threshold=0.5)
    alert = store.list_alerts()[0]
    assert alert["status"] == "open"
    fid = store.add_feedback(alert["id"], "true_positive", operator="brandon", note="confirmed")
    detail = store.get_alert(alert["id"])
    assert detail["status"] == "acknowledged"
    assert detail["feedback"][0]["id"] == fid
    store.set_status(alert["id"], "closed")
    assert store.get_alert(alert["id"])["status"] == "closed"
    with pytest.raises(ValueError):
        store.add_feedback(alert["id"], "bogus")
    with pytest.raises(KeyError):
        store.add_feedback(99999, "unsure")


def test_summary_metrics(store):
    results, rows = _results([(True, 1), (True, 1), (True, 0), (False, 1), (False, 0), (False, 0)])
    store.record_run(agent="agent1", source="score", results=results, rows=rows, threshold=0.5)
    s = store.summary()["agents"]["agent1"]
    assert s["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["miss_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_unlabelled_rows_do_not_crash(store):
    results, rows = _results([(True, 1)])
    for r in rows:
        r.pop("is_attack"); r.pop("attack_class")
    for r in results:
        r["is_true_positive"] = None; r["ground_truth"] = None
    store.record_run(agent="agent3", source="score", results=results, rows=rows, threshold=0.5)
    assert store.list_runs()[0]["true_pos"] is None
