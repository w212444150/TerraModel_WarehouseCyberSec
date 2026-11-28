"""System test (Week 12): synthetic telemetry in, framework-mapped alert out, row in the database.

Exercises the full chain the way a deployment would: engine -> API -> SQLite -> API read-back,
and checks the trained artifacts the dashboard depends on are present and consistent.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
REQUIRED = [
    "models/agent1_dl.keras", "models/agent1_dl_scaler.joblib",
    "models/agent3_dl.keras", "models/agent3_dl_scaler.joblib",
    "data/processed/agent1_test.parquet", "data/processed/agent3_test.parquet",
    "reports/phase03/agent1_dl_metrics.json", "reports/phase03/agent3_dl_metrics.json",
    "reports/phase03/agent2_kev_metrics.json", "reports/phase03/consolidated_alerts.json",
]


def _skip_unless_trained():
    missing = [p for p in REQUIRED if not (REPO / p).exists()]
    if missing:
        pytest.skip(f"run `make dl` first; missing {missing}")


def test_training_artifacts_consistent():
    _skip_unless_trained()
    a1 = json.loads((REPO / "reports/phase03/agent1_dl_metrics.json").read_text())
    a3 = json.loads((REPO / "reports/phase03/agent3_dl_metrics.json").read_text())
    assert a1["n_features"] == 15 and a3["n_features"] == 7
    for m in (a1, a3):
        tm = m["test_metrics"]
        assert 0.0 <= tm["f1"] <= 1.0 and 0.0 <= tm["pr_auc"] <= 1.0
        cm = tm["confusion_matrix"]; assert len(cm) == 2 and len(cm[0]) == 2
    # The neural nets must beat random on PR-AUC on their own test split.
    assert a1["test_metrics"]["pr_auc"] > 0.5
    assert a3["test_metrics"]["pr_auc"] > 0.6
    orch = json.loads((REPO / "reports/phase03/consolidated_alerts.json").read_text())
    assert orch["agent1"]["model"] == "keras_mlp" and orch["agent3"]["model"] == "keras_mlp"
    assert orch["agent1"]["alerts_fired"] == orch["agent1"]["true_positives"] + orch["agent1"]["false_positives"]


def test_end_to_end_window_to_database(tmp_path):
    _skip_unless_trained()
    os.environ["TERRAMODEL_DB"] = str(tmp_path / "e2e.db")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from fastapi.testclient import TestClient
    from services.api.main import app
    from services.db.store import get_store

    with TestClient(app) as c:
        # 1. fresh attack windows for every technique the test split contains, both agents
        total_alerts = 0
        for agent in ("agent1", "agent3"):
            techs = [t for t in c.get(f"/techniques/{agent}").json()["techniques"] if t.startswith("T0")]
            assert techs, f"{agent} has no attack techniques in its test split"
            for tech in techs:
                j = c.post(f"/simulate/{agent}", json={"n": 30, "technique": tech}).json()
                assert j["n_windows"] == 30 and j["false_positives"] == 0
                total_alerts += j["n_alerts"]
        assert total_alerts > 0

        # 2. every persisted alert carries a technique and all four framework mappings
        alerts = c.get("/alerts?limit=1000").json()["alerts"]
        assert len(alerts) == total_alerts
        for a in alerts:
            assert a["technique_id"]
            fw = a["attack_mappings"][0]["frameworks"]
            assert fw["nist_csf_2_0"] and fw["iec_62443_3_3"] and fw["nist_sp_800_82r3"] and fw["mitre_d3fend"]

        # 3. the database agrees with the API
        db = get_store()
        assert db.summary()["total_alerts"] == total_alerts
        assert sum(r["n_alerts"] for r in db.list_runs(limit=1000)) == total_alerts

        # 4. operator closes the loop
        aid = alerts[0]["id"]
        c.post(f"/alerts/{aid}/feedback", json={"verdict": "true_positive", "operator": "e2e"})
        assert db.get_alert(aid)["feedback"][0]["verdict"] == "true_positive"
        assert c.get("/metrics").json()["live"]["feedback"] == {"true_positive": 1}
