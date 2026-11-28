"""
TerraModel orchestrator pipeline (deep-learning operational path).

Runs the trained neural-net Agent 1 and Agent 3 on the test set, loads the
KEV-labeled Agent 2 ranker, correlates alerts, maps each to MITRE ATT&CK for
ICS, and enriches with NIST CSF 2.0 / IEC 62443 / NIST SP 800-82 Rev. 3 /
MITRE D3FEND controls.

Honest alerting: an alert fires on the model score alone (score >= threshold),
not on the ground-truth label. False positives are counted and reported, so the
consolidated output shows real precision instead of a pre-filtered success story.

Produces: reports/phase03/consolidated_alerts.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from agents.agent1_anomaly.dl_detector import FEATURE_COLS as A1_FEATURES
from agents.agent3_integrity.dl_detector import FEATURE_COLS as A3_FEATURES
from agents.dl_common import predict_proba
from agents.orchestrator.attack_mapper import (
    load_techniques, map_agent1_event, map_agent3_event,
)
from agents.orchestrator.framework_mapper import enrich_event

THRESHOLD = 0.5


def load_keras(path: Path):
    from tensorflow import keras
    return keras.models.load_model(path)


def score_agent(detector_name, model_path, scaler_path, test_path, feature_cols):
    model = load_keras(model_path)
    bundle = joblib.load(scaler_path)
    df = pd.read_parquet(test_path)
    proba = predict_proba(model, bundle["scaler"], df[feature_cols].values)
    df = df.copy()
    df["alert_score"] = proba
    return df


def build_alerts(df, detector_name, mapper, techniques, cap=50):
    """Fire on score alone. Return (alerts, fired_count, true_pos, false_pos)."""
    fired = df[df["alert_score"] >= THRESHOLD]
    true_pos = int((fired["is_attack"] == 1).sum())
    false_pos = int((fired["is_attack"] == 0).sum())

    alerts = []
    for row in fired.head(cap).to_dict(orient="records"):
        attack_hits = mapper(row, techniques)
        if not attack_hits:
            continue
        enriched = enrich_event(attack_hits)
        alerts.append({
            "detector": detector_name,
            "alert_score": round(float(row["alert_score"]), 4),
            "is_true_positive": bool(row["is_attack"] == 1),
            "ground_truth_attack_class": row.get("attack_class", "unknown"),
            "scenario_id": int(row["scenario_id"]) if "scenario_id" in row else -1,
            "attack_mappings": enriched,
        })
    return alerts, len(fired), true_pos, false_pos


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    proc = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    reports_dir = Path("reports/phase03")

    techniques = load_techniques()

    # Agent 1: neural net on augmented (network + honest PLC) test set
    a1 = score_agent("agent1_neural_net",
                     models_dir / "agent1_dl.keras",
                     models_dir / "agent1_dl_scaler.joblib",
                     proc / "agent1_test.parquet",
                     A1_FEATURES)
    a1_alerts, a1_fired, a1_tp, a1_fp = build_alerts(
        a1, "agent1_neural_net", map_agent1_event, techniques)

    # Agent 3: neural net on robot-integrity test set
    a3 = score_agent("agent3_neural_net",
                     models_dir / "agent3_dl.keras",
                     models_dir / "agent3_dl_scaler.joblib",
                     proc / "agent3_test.parquet",
                     A3_FEATURES)
    a3_alerts, a3_fired, a3_tp, a3_fp = build_alerts(
        a3, "agent3_neural_net", map_agent3_event, techniques)

    # Agent 2: KEV-labeled ranker (external label, no tautology)
    a2_metrics_path = reports_dir / "agent2_kev_metrics.json"
    a2 = json.loads(a2_metrics_path.read_text()) if a2_metrics_path.exists() else {}
    a2_model_path = models_dir / "agent2_logistic_kev.joblib"
    a2_loaded = a2_model_path.exists()

    def honest_precision(tp, fp):
        total = tp + fp
        return round(tp / total, 4) if total else 0.0

    alerts = a1_alerts + a3_alerts
    out = {
        "pipeline": "TerraModel deep-learning orchestrator",
        "alert_threshold": THRESHOLD,
        "agent1": {
            "model": "keras_mlp",
            "alerts_fired": a1_fired,
            "true_positives": a1_tp,
            "false_positives": a1_fp,
            "precision": honest_precision(a1_tp, a1_fp),
        },
        "agent3": {
            "model": "keras_mlp",
            "alerts_fired": a3_fired,
            "true_positives": a3_tp,
            "false_positives": a3_fp,
            "precision": honest_precision(a3_tp, a3_fp),
        },
        "agent2": {
            "model": "logistic_kev" if a2_loaded else "not_run",
            "label_source": a2.get("label_source", "n/a"),
            "precision_at_top_k": a2.get("precision_at_top_k"),
            "top_k": a2.get("top_k", cfg["agent2"]["top_k"]),
            "n_kev_matches_positive": a2.get("n_kev_matches_positive"),
        },
        "sample_alerts": alerts[:10],
        "total_sample_alerts_recorded": len(alerts),
    }

    (reports_dir / "consolidated_alerts.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"[orch] Agent 1 NN: fired={a1_fired}  TP={a1_tp}  FP={a1_fp}  precision={out['agent1']['precision']}")
    print(f"[orch] Agent 3 NN: fired={a3_fired}  TP={a3_tp}  FP={a3_fp}  precision={out['agent3']['precision']}")
    print(f"[orch] Agent 2 KEV ranker loaded: {a2_loaded}  precision@k={a2.get('precision_at_top_k')}")
    print(f"[orch] Sample alerts enriched with framework controls: {len(alerts)}")
    print(f"[orch] Wrote -> reports/phase03/consolidated_alerts.json")


if __name__ == "__main__":
    main()
