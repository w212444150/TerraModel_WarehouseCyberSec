"""
TerraModel live demonstration script (deep-learning path).

Shows the end-to-end TerraModel pipeline reacting to a cyber attack in real time.
Designed to run live in front of an audience (instructor, class, reviewer).

Walkthrough:
  1. Load the trained Agent 1 and Agent 3 neural nets
  2. Pick a random attack window from the test set (unseen during training)
  3. Score it with both networks, show the raw probabilities
  4. Run the orchestrator attack mapper to assign a MITRE ATT&CK for ICS ID
  5. Enrich with NIST CSF 2.0, IEC 62443, NIST SP 800-82 Rev. 3, D3FEND
  6. Print a formatted operator-ready alert

Usage:
    PYTHONPATH=. python experiments/demo.py
    PYTHONPATH=. python experiments/demo.py --technique T0855
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import joblib
import pandas as pd
import yaml

from agents.agent1_anomaly.dl_detector import FEATURE_COLS as A1_FEATURES
from agents.agent3_integrity.dl_detector import FEATURE_COLS as A3_FEATURES
from agents.dl_common import predict_proba
from agents.orchestrator.attack_mapper import (
    load_techniques, map_agent1_event, map_agent3_event,
)
from agents.orchestrator.framework_mapper import enrich_event


def section(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    time.sleep(0.3)


def load_keras(path):
    from tensorflow import keras
    return keras.models.load_model(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--technique", default=None,
                        help="ATT&CK technique ID to demo (e.g., T0814, T0855, T0836)")
    args = parser.parse_args()

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    proc = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])

    section("TerraModel Live Demo")
    print("  Team TerraModel - Robert B. Thompson, Cesar Noriega")
    print("  Multi-agent AI cybersecurity for AI-powered warehouse automation")

    section("Step 1: Load trained neural nets")
    a1_model = load_keras(models_dir / "agent1_dl.keras")
    a1_scaler = joblib.load(models_dir / "agent1_dl_scaler.joblib")["scaler"]
    a3_model = load_keras(models_dir / "agent3_dl.keras")
    a3_scaler = joblib.load(models_dir / "agent3_dl_scaler.joblib")["scaler"]
    print("  Loaded Agent 1 neural network")
    print("  Loaded Agent 3 neural network")
    techniques = load_techniques()
    print(f"  Loaded MITRE ATT&CK for ICS ({len(techniques)} techniques)")

    section("Step 2: Simulate an incoming attack")
    a1_test = pd.read_parquet(proc / "agent1_test.parquet")
    a3_test = pd.read_parquet(proc / "agent3_test.parquet")

    if args.technique:
        a1_attacks = a1_test[a1_test["attack_class"] == args.technique]
        a3_attacks = a3_test[a3_test["attack_class"] == args.technique]
        if len(a1_attacks) == 0 and len(a3_attacks) == 0:
            print(f"  No {args.technique} windows in test set. Using any attack.")
            a1_attacks = a1_test[a1_test["is_attack"] == 1]
            a3_attacks = a3_test[a3_test["is_attack"] == 1]
    else:
        a1_attacks = a1_test[a1_test["is_attack"] == 1]
        a3_attacks = a3_test[a3_test["is_attack"] == 1]

    scenario_pool = sorted(set(a1_attacks["scenario_id"]) & set(a3_attacks["scenario_id"]))
    if not scenario_pool:
        scenario_pool = sorted(set(a1_attacks["scenario_id"]) | set(a3_attacks["scenario_id"]))
    scenario = random.choice(scenario_pool)

    a1_slice = a1_attacks[a1_attacks["scenario_id"] == scenario].head(1)
    a3_slice = a3_attacks[a3_attacks["scenario_id"] == scenario].head(1)

    ground_truth = (a1_slice["attack_class"].iloc[0] if len(a1_slice)
                    else a3_slice["attack_class"].iloc[0])
    print(f"  Attack scenario #{scenario}")
    print(f"  Ground truth technique: {ground_truth}")
    print(f"  (This is what the attacker actually did; the model does not see this label.)")

    a1_proba = None; a3_proba = None
    section("Step 3: Agent 1 scores the network traffic window")
    if len(a1_slice):
        a1_proba = float(predict_proba(a1_model, a1_scaler, a1_slice[A1_FEATURES].values)[0])
        print(f"  Agent 1 neural net alert probability: {a1_proba:.4f}")
        row = a1_slice.iloc[0].to_dict()
        a1_hits = map_agent1_event(row, techniques) if a1_proba >= 0.5 else []
    else:
        print("  (No Agent 1 window for this scenario.)")
        a1_hits = []

    section("Step 4: Agent 3 scores the robot integrity window")
    if len(a3_slice):
        a3_proba = float(predict_proba(a3_model, a3_scaler, a3_slice[A3_FEATURES].values)[0])
        print(f"  Agent 3 neural net alert probability: {a3_proba:.4f}")
        row = a3_slice.iloc[0].to_dict()
        a3_hits = map_agent3_event(row, techniques) if a3_proba >= 0.5 else []
    else:
        print("  (No Agent 3 window for this scenario.)")
        a3_hits = []

    section("Step 5: Orchestrator correlates and tags ATT&CK technique")
    all_hits = a1_hits + a3_hits
    if not all_hits:
        print("  No alerts fired. (The attack slipped past this run.)")
        return
    seen = {}
    for h in all_hits:
        seen.setdefault(h["technique_id"], h)
    tagged = list(seen.values())
    for h in tagged:
        print(f"  Tagged: {h['technique_id']} - {h.get('name', '')}")

    section("Step 6: Enrich with defensive cybersecurity frameworks")
    enriched = enrich_event(tagged)
    for h in enriched:
        fw = h.get("frameworks", {})
        print(f"\n  [{h['technique_id']}] {h.get('name', '')}")
        print(f"    NIST CSF 2.0: {fw.get('nist_csf_2_0', [])}")
        print(f"    IEC 62443-3-3: {fw.get('iec_62443_3_3', [])}")
        print(f"    MITRE D3FEND: {fw.get('mitre_d3fend', [])}")

    section("Step 7: Operator alert")
    alert = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ground_truth_attack_class": ground_truth,
        "detected_techniques": [h["technique_id"] for h in tagged],
        "detection_correct": (ground_truth in [h["technique_id"] for h in tagged]
                              if ground_truth != "normal" else False),
        "detectors": {
            "agent1_neural_net": {"fired": bool(a1_hits), "probability": a1_proba},
            "agent3_neural_net": {"fired": bool(a3_hits), "probability": a3_proba},
        },
        "framework_mapping": enriched,
    }
    print(json.dumps({k: v for k, v in alert.items() if k != "framework_mapping"},
                     indent=2, default=str))
    out = Path("reports/phase03/demo_alert.json")
    out.write_text(json.dumps(alert, indent=2, default=str))

    section("Demo complete")
    print(f"  Ground truth attack:  {ground_truth}")
    print(f"  Detected and tagged:  {[h['technique_id'] for h in tagged]}")
    correct = ground_truth in [h["technique_id"] for h in tagged]
    print(f"  Correct detection:    {'YES' if correct else 'NO (model limitation this run)'}")
    print()


if __name__ == "__main__":
    main()
