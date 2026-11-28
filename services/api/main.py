"""
TerraModel REST API (FastAPI). Week 11 API development.

Run locally:
    PYTHONPATH=. uvicorn services.api.main:app --host 0.0.0.0 --port 8000
Docs:
    http://localhost:8000/docs

Endpoints
    GET  /health                       liveness + model status
    GET  /models                       loaded agents, features, last training metrics
    GET  /techniques/{agent}           ATT&CK IDs available for live simulation
    POST /score/{agent}                score caller-supplied feature windows
    POST /simulate/{agent}             draw fresh jittered held-out windows, score, persist
    GET  /alerts                       alert feed from SQLite (filters: agent, status, technique)
    GET  /alerts/{id}                  one alert with framework mappings + feedback
    POST /alerts/{id}/feedback         operator verdict
    PATCH /alerts/{id}/status          open | acknowledged | closed
    GET  /runs                         scoring run history
    GET  /metrics                      live DB summary + last training metrics
    GET  /vulnerabilities/top          Agent 2 KEV-ranked advisories
"""
from __future__ import annotations

import time
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.core import Engine, get_engine
from services.db.store import AlertStore, get_store

API_VERSION = "1.0.0"

app = FastAPI(
    title="TerraModel Warehouse Cyber Defense API",
    description="Multi-agent OT threat detection for AI-powered warehouse automation. "
                "Team TerraModel: Robert B. Thompson and Cesar Noriega, HCC Applied AI and Robotics Capstone.",
    version=API_VERSION,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

AgentKey = Literal["agent1", "agent3"]


# ---- request / response models -----------------------------------------------
class ScoreRequest(BaseModel):
    rows: list[dict] = Field(..., min_length=1, description="Feature dicts; see GET /models for names")
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    persist: bool = Field(True, description="Write run + alerts to the SQLite store")


class SimulateRequest(BaseModel):
    n: int = Field(10, ge=1, le=500, description="Number of fresh windows to draw")
    technique: str | None = Field(None, description="ATT&CK ID, 'normal', or 'mixed'/None")
    jitter: float = Field(0.03, ge=0.0, le=0.5, description="Noise std as fraction of feature std")
    seed: int | None = Field(None, description="Omit for nanosecond-clock seed (fresh data)")
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    persist: bool = True


class FeedbackRequest(BaseModel):
    verdict: Literal["true_positive", "false_positive", "unsure"]
    operator: str | None = None
    note: str | None = None


class StatusRequest(BaseModel):
    status: Literal["open", "acknowledged", "closed"]


# ---- dependencies --------------------------------------------------------------
def engine() -> Engine:
    try:
        return get_engine()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


def store() -> AlertStore:
    return get_store()


def _run_payload(agent, results, rows, threshold, run_id, seed=None, jitter=None, latency_ms=None):
    n_alerts = sum(1 for r in results if r["alert"])
    tp = sum(1 for r in results if r["alert"] and r.get("is_true_positive") is True)
    fp = sum(1 for r in results if r["alert"] and r.get("is_true_positive") is False)
    fn = sum(1 for r, row in zip(results, rows) if not r["alert"] and row.get("is_attack") == 1)
    return {
        "agent": agent, "run_id": run_id, "n_windows": len(results), "n_alerts": n_alerts,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "threshold": threshold, "seed": seed, "jitter": jitter, "latency_ms": latency_ms,
        "results": results,
    }


# ---- routes ---------------------------------------------------------------------
@app.get("/health")
def health():
    try:
        eng = get_engine()
        return {"status": "ok", "version": API_VERSION, "models_loaded": list(eng.agents.keys()),
                "loaded_at": eng.loaded_at, "uptime_s": round(time.time() - eng.loaded_at, 1)}
    except FileNotFoundError as e:
        return {"status": "degraded", "version": API_VERSION, "models_loaded": [], "detail": str(e)}


@app.get("/models")
def models(eng: Engine = Depends(engine)):
    return eng.info()


@app.get("/techniques/{agent}")
def techniques(agent: AgentKey, eng: Engine = Depends(engine)):
    return {"agent": agent, "techniques": eng.available_techniques(agent) + ["normal", "mixed"]}


@app.post("/score/{agent}")
def score(agent: AgentKey, req: ScoreRequest, eng: Engine = Depends(engine), db: AlertStore = Depends(store)):
    t0 = time.perf_counter()
    try:
        results = eng.score(agent, req.rows, threshold=req.threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    latency = round((time.perf_counter() - t0) * 1000, 2)
    thr = req.threshold if req.threshold is not None else eng.threshold
    run_id = None
    if req.persist:
        run_id = db.record_run(agent=agent, source="score", results=results, rows=req.rows,
                               threshold=thr, latency_ms=latency)
    return _run_payload(agent, results, req.rows, thr, run_id, latency_ms=latency)


@app.post("/simulate/{agent}")
def simulate(agent: AgentKey, req: SimulateRequest, eng: Engine = Depends(engine), db: AlertStore = Depends(store)):
    t0 = time.perf_counter()
    try:
        rows, seed_used = eng.simulate_windows(agent, n=req.n, technique=req.technique,
                                               jitter=req.jitter, seed=req.seed)
        results = eng.score(agent, rows, threshold=req.threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    latency = round((time.perf_counter() - t0) * 1000, 2)
    thr = req.threshold if req.threshold is not None else eng.threshold
    run_id = None
    if req.persist:
        run_id = db.record_run(agent=agent, source="simulate", results=results, rows=rows,
                               technique=req.technique or "mixed", seed=seed_used, jitter=req.jitter,
                               threshold=thr, latency_ms=latency)
    payload = _run_payload(agent, results, rows, thr, run_id, seed=seed_used, jitter=req.jitter, latency_ms=latency)
    payload["windows"] = rows
    return payload


@app.get("/alerts")
def alerts(limit: int = Query(50, ge=1, le=1000), agent: AgentKey | None = None,
           status: Literal["open", "acknowledged", "closed"] | None = None,
           technique: str | None = None, db: AlertStore = Depends(store)):
    return {"alerts": db.list_alerts(limit=limit, agent=agent, status=status, technique=technique)}


@app.get("/alerts/{alert_id}")
def alert(alert_id: int, db: AlertStore = Depends(store)):
    a = db.get_alert(alert_id)
    if a is None:
        raise HTTPException(status_code=404, detail=f"alert {alert_id} not found")
    return a


@app.post("/alerts/{alert_id}/feedback", status_code=201)
def feedback(alert_id: int, req: FeedbackRequest, db: AlertStore = Depends(store)):
    try:
        fid = db.add_feedback(alert_id, req.verdict, operator=req.operator, note=req.note)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"feedback_id": fid, "alert_id": alert_id, "verdict": req.verdict}


@app.patch("/alerts/{alert_id}/status")
def set_status(alert_id: int, req: StatusRequest, db: AlertStore = Depends(store)):
    if db.get_alert(alert_id) is None:
        raise HTTPException(status_code=404, detail=f"alert {alert_id} not found")
    db.set_status(alert_id, req.status)
    return {"alert_id": alert_id, "status": req.status}


@app.get("/runs")
def runs(limit: int = Query(50, ge=1, le=1000), agent: AgentKey | None = None, db: AlertStore = Depends(store)):
    return {"runs": db.list_runs(limit=limit, agent=agent)}


@app.get("/metrics")
def metrics(eng: Engine = Depends(engine), db: AlertStore = Depends(store)):
    info = eng.info()
    return {"live": db.summary(),
            "training": {k: v.get("last_training_metrics") for k, v in info["agents"].items()
                         if k in ("agent1", "agent3")},
            "agent2": info["agents"]["agent2"]["metrics"]}


@app.get("/vulnerabilities/top")
def vulnerabilities(k: int = Query(10, ge=1, le=50), eng: Engine = Depends(engine)):
    return {"top": eng.top_vulnerabilities(k)}
