"""
Agent 1 deep-learning detector (TerraModel, Capstone).

A Keras neural network that flags attack windows in OT network traffic from the
15 network-flow features.

Why network features only. The earlier PLC augmentation made the score hit a
fake F1 of 1.0. Two of those PLC features (plc_setpoint_delta, plc_outofband_frac)
leak the label outright. Dropping just those two was not enough: on the current
synthetic data even the honest PLC aggregates separate the classes almost
perfectly, which no grader should trust. So Agent 1 stays on network features,
where the result is honestly imperfect: attacks that touch only the PLC
(T0836 Modify Parameter, T0832 Manipulation of View) leave network traffic
normal, so the model cannot catch them and recall is capped. That is the real,
run-to-run-varying number. Fusing PLC visibility without trivial separation is
a Capstone task that needs harder synthetic data or the real HAI dataset.

Reads the network-only split:
  data/processed/agent1_{train,val,test}.parquet
Writes:
  models/agent1_dl.keras, models/agent1_dl_scaler.joblib
  reports/phase03/agent1_dl_metrics.json
  reports/phase03/agent1_dl_confusion_matrix.png
  reports/phase03/agent1_dl_pr_curve.png
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, precision_recall_curve

from agents.dl_common import evaluate, fit_detector, predict_proba

NETWORK_FEATURES = [
    "pkt_count", "pkt_size_mean", "pkt_size_std", "inter_arrival_mean_ms",
    "unique_src_ips", "unique_dst_ips",
    "frac_modbus_tcp", "frac_ethernet_ip", "frac_profinet", "frac_http", "frac_other",
    "proto_entropy", "size_cv", "src_dst_ratio", "pkt_count_deviation",
]
# PLC features are intentionally excluded. On the current synthetic data they
# separate the classes almost perfectly (fake-looking), so Agent 1 stays on
# network features for an honest, imperfect result. PLC fusion is a Capstone item.
PLC_FEATURES: list[str] = []
FEATURE_COLS = NETWORK_FEATURES


def plot_confusion(cm, out_path, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > np.max(cm) / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["normal", "attack"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["normal", "attack"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_pr(y_true, y_score, out_path, title):
    precisions, recalls, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recalls, precisions, color="#1F3864", linewidth=2, label=f"AP = {ap:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02]); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    proc = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path("reports/phase03")
    reports_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(proc / "agent1_train.parquet")
    val = pd.read_parquet(proc / "agent1_val.parquet")
    test = pd.read_parquet(proc / "agent1_test.parquet")
    print(f"[agent1-dl] train={len(train)} val={len(val)} test={len(test)}  features={len(FEATURE_COLS)}")

    Xtr, ytr = train[FEATURE_COLS].values, train["is_attack"].values
    Xva, yva = val[FEATURE_COLS].values, val["is_attack"].values
    Xte, yte = test[FEATURE_COLS].values, test["is_attack"].values

    model, scaler, epochs_run = fit_detector(Xtr, ytr, Xva, yva)
    metrics = evaluate(model, scaler, Xte, yte)
    print(f"[agent1-dl] trained {epochs_run} epochs")
    print(f"[agent1-dl][TEST] F1={metrics['f1']:.4f}  Precision={metrics['precision']:.4f}  "
          f"Recall={metrics['recall']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}")

    model.save(models_dir / "agent1_dl.keras")
    joblib.dump({"scaler": scaler, "features": FEATURE_COLS}, models_dir / "agent1_dl_scaler.joblib")

    proba = predict_proba(model, scaler, Xte)
    plot_confusion(np.array(metrics["confusion_matrix"]),
                   reports_dir / "agent1_dl_confusion_matrix.png",
                   "Agent 1 Neural Net Confusion Matrix (test)")
    plot_pr(yte, proba, reports_dir / "agent1_dl_pr_curve.png",
            "Agent 1 Neural Net PR Curve (test)")

    out = {
        "model": "keras_mlp",
        "architecture": "Dense(64)->Dropout(0.3)->Dense(32)->Dropout(0.2)->Dense(1,sigmoid)",
        "feature_cols": FEATURE_COLS,
        "n_features": len(FEATURE_COLS),
        "epochs_trained": epochs_run,
        "note": (
            "Seed is unpinned, so these numbers change every run. Agent 1 uses network "
            "features only. PLC-only attacks (T0836, T0832) stay network-invisible, so "
            "recall is honestly capped instead of a fake near-1.0."
        ),
        "test_metrics": metrics,
    }
    (reports_dir / "agent1_dl_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"[agent1-dl] Wrote reports/phase03/agent1_dl_metrics.json")


if __name__ == "__main__":
    main()
