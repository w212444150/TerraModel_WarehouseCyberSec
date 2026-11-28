"""Integration tests for the FastAPI service (Week 12: integration testing).

Skips cleanly when the trained models are absent (run `make dl` first).
Uses a temporary SQLite file so the real alert store is untouched.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODELS = [REPO / "models/agent1_dl.keras", REPO / "models/agent3_dl.keras",
          REPO / "data/processed/agent1_test.parquet", REPO / "data/processed/agent3_test.parquet"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    for p in MODELS:
        if not p.exists():
            pytest.skip(f"missing {p.name}; run `make dl` first")
    os.environ["TERRAMODEL_DB"] = str(tmp_path_factory.mktemp("db") / "api.db")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from fastapi.testclient import TestClient
    from services.api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health"); assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert set(r.json()["models_loaded"]) == {"agent1", "agent3"}


def test_models_lists_features(client):
    j = client.get("/models").json()
    assert j["agents"]["agent1"]["n_features"] == 15
    assert j["agents"]["agent3"]["n_features"] == 7
    assert "agent2" in j["agents"]


def test_simulate_returns_fresh_data_each_call(client):
    a = client.post("/simulate/agent3", json={"n": 15, "technique": "mixed"}).json()
    b = client.post("/simulate/agent3", json={"n": 15, "technique": "mixed"}).json()
    assert a["n_windows"] == b["n_windows"] == 15
    assert a["seed"] != b["seed"]
    assert [r["probability"] for r in a["results"]] != [r["probability"] for r in b["results"]]
    assert a["run_id"] is not None and b["run_id"] == a["run_id"] + 1


def test_simulate_same_seed_is_reproducible(client):
    a = client.post("/simulate/agent1", json={"n": 5, "seed": 123, "persist": False}).json()
    b = client.post("/simulate/agent1", json={"n": 5, "seed": 123, "persist": False}).json()
    assert [r["probability"] for r in a["results"]] == [r["probability"] for r in b["results"]]


def test_simulate_normal_traffic_mostly_quiet(client):
    j = client.post("/simulate/agent3", json={"n": 100, "technique": "normal", "jitter": 0.02}).json()
    assert j["true_positives"] == 0
    assert j["false_positives"] <= 40, "false-positive rate on clean traffic above 40%"


def test_simulate_attack_traffic_raises_alerts(client):
    techs = client.get("/techniques/agent3").json()["techniques"]
    tech = [t for t in techs if t.startswith("T0")][0]
    j = client.post("/simulate/agent3", json={"n": 100, "technique": tech}).json()
    assert j["false_positives"] == 0
    assert j["true_positives"] >= 30, f"recall on {tech} below 30%"
    first = next(r for r in j["results"] if r["alert"])
    fw = first["attack_mappings"][0]["frameworks"]
    assert {"nist_csf_2_0", "iec_62443_3_3", "nist_sp_800_82r3", "mitre_d3fend"} <= set(fw)


def test_score_with_explicit_rows(client):
    rows = client.post("/simulate/agent1", json={"n": 3, "persist": False}).json()["windows"]
    j = client.post("/score/agent1", json={"rows": rows, "threshold": 0.3}).json()
    assert j["n_windows"] == 3 and all(r["threshold"] == 0.3 for r in j["results"])


def test_score_rejects_missing_features(client):
    r = client.post("/score/agent1", json={"rows": [{"pkt_count": 1}]})
    assert r.status_code == 422


def test_alert_feed_feedback_and_status(client):
    alerts = client.get("/alerts?limit=5").json()["alerts"]
    assert alerts, "earlier simulations should have produced alerts"
    aid = alerts[0]["id"]
    assert client.get(f"/alerts/{aid}").json()["status"] == "open"
    r = client.post(f"/alerts/{aid}/feedback", json={"verdict": "false_positive", "operator": "test"})
    assert r.status_code == 201
    assert client.get(f"/alerts/{aid}").json()["status"] == "acknowledged"
    r = client.patch(f"/alerts/{aid}/status", json={"status": "closed"})
    assert r.json()["status"] == "closed"
    assert client.get("/alerts/99999999").status_code == 404
    assert client.get("/alerts?status=closed").json()["alerts"][0]["id"] == aid


def test_metrics_and_vulnerabilities(client):
    m = client.get("/metrics").json()
    assert "agent1" in m["live"]["agents"] and "agent3" in m["live"]["agents"]
    assert m["live"]["agents"]["agent3"]["precision"] is not None
    v = client.get("/vulnerabilities/top?k=5").json()["top"]
    assert len(v) == 5 and "advisory_id" in v[0]
