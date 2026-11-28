"""
Agent 3 deep-learning detector (TerraModel, Capstone).

A Keras neural network that flags spoofed commands and robot-joint deviations
from the seven robot-integrity features. Replaces the Phase 02 Mahalanobis
threshold and sits beside the tree models for the Capstone comparison.

Reads:
  data/processed/agent3_{train,val,test}.parquet
Writes:
  models/agent3_dl.keras, models/agent3_dl_scaler.joblib
  reports/phase03/agent3_dl_metrics.json
  reports/phase03/agent3_dl_confusion_matrix.png
  reports/phase03/agent3_dl_pr_curve.png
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

FEATURE_COLS = [
    "mean_dev", "max_dev", "std_dev", "torque_var",
    "timing_jitter", "nonprimary_src_frac", "cmd_entropy",
]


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
    ax.plot(recalls, precisions, color="#0B5F56", linewidth=2, label=f"AP = {ap:.3f}")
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

    train = pd.read_parquet(proc / "agent3_train.parquet")
    val = pd.read_parquet(proc / "agent3_val.parquet")
    test = pd.read_parquet(proc / "agent3_test.parquet")
    print(f"[agent3-dl] train={len(train)} val={len(val)} test={len(test)}  features={len(FEATURE_COLS)}")

    Xtr, ytr = train[FEATURE_COLS].values, train["is_attack"].values
    Xva, yva = val[FEATURE_COLS].values, val["is_attack"].values
    Xte, yte = test[FEATURE_COLS].values, test["is_attack"].values

    model, scaler, epochs_run = fit_detector(Xtr, ytr, Xva, yva)
    metrics = evaluate(model, scaler, Xte, yte)
    print(f"[agent3-dl] trained {epochs_run} epochs")
    print(f"[agent3-dl][TEST] F1={metrics['f1']:.4f}  Precision={metrics['precision']:.4f}  "
          f"Recall={metrics['recall']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}")

    model.save(models_dir / "agent3_dl.keras")
    joblib.dump({"scaler": scaler, "features": FEATURE_COLS}, models_dir / "agent3_dl_scaler.joblib")

    proba = predict_proba(model, scaler, Xte)
    plot_confusion(np.array(metrics["confusion_matrix"]),
                   reports_dir / "agent3_dl_confusion_matrix.png",
                   "Agent 3 Neural Net Confusion Matrix (test)")
    plot_pr(yte, proba, reports_dir / "agent3_dl_pr_curve.png",
            "Agent 3 Neural Net PR Curve (test)")

    out = {
        "model": "keras_mlp",
        "architecture": "Dense(64)->Dropout(0.3)->Dense(32)->Dropout(0.2)->Dense(1,sigmoid)",
        "feature_cols": FEATURE_COLS,
        "n_features": len(FEATURE_COLS),
        "epochs_trained": epochs_run,
        "note": "Seed is unpinned, so these numbers change every run.",
        "test_metrics": metrics,
    }
    (reports_dir / "agent3_dl_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"[agent3-dl] Wrote reports/phase03/agent3_dl_metrics.json")


if __name__ == "__main__":
    main()
