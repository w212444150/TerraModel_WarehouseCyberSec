"""
Red team dry run (Week 12 system test, Week 13 demonstration evidence).

Replays every MITRE ATT&CK for ICS technique present in the held-out data against the
live detection engine, plus a clean-traffic control, with fresh jitter on every window.
Reports detection rate, false-positive rate, mean time-to-detect (windows until the
first alert), and a threshold sweep so the operator can see the sensitivity trade-off.

Usage:
    PYTHONPATH=. python scripts/red_team_dryrun.py --windows 100
Writes:
    reports/phase04/red_team_dryrun.json
    reports/phase04/red_team_threshold_sweep.png
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from services.core import get_engine
from services.db.store import AlertStore


def run_scenario(eng, db, agent, technique, n, jitter, threshold):
    rows, seed = eng.simulate_windows(agent, n=n, technique=technique, jitter=jitter)
    t0 = time.perf_counter()
    results = eng.score(agent, rows, threshold=threshold)
    latency = (time.perf_counter() - t0) * 1000
    db.record_run(agent=agent, source="red_team", results=results, rows=rows, technique=technique,
                  seed=seed, jitter=jitter, threshold=threshold, latency_ms=latency)
    probs = np.array([r["probability"] for r in results])
    truth = np.array([int(r.get("is_attack", 0)) for r in rows])
    fired = probs >= threshold
    is_attack = technique != "normal"
    first = int(np.argmax(fired)) if fired.any() else None
    mapped = {}
    for r in results:
        if r["alert"]:
            tid = r["attack_mappings"][0]["technique_id"]
            mapped[tid] = mapped.get(tid, 0) + 1
    return {
        "agent": agent, "technique": technique, "windows": n, "seed": seed, "jitter": jitter,
        "threshold": threshold, "alerts": int(fired.sum()),
        "detection_rate": round(float(fired.mean()), 4) if is_attack else None,
        "false_positive_rate": round(float(fired.mean()), 4) if not is_attack else None,
        "windows_to_first_alert": first if is_attack else None,
        "mean_probability": round(float(probs.mean()), 4),
        "mapped_technique_counts": mapped,
        "correct_technique_share": (round(mapped.get(technique, 0) / max(1, fired.sum()), 4) if is_attack else None),
        "latency_ms": round(latency, 2),
    }, probs, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=100)
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path("reports/phase04"); out_dir.mkdir(parents=True, exist_ok=True)
    db = AlertStore(out_dir / "red_team.db")
    eng = get_engine()

    report = {"timestamp": time.time(), "windows_per_scenario": args.windows, "jitter": args.jitter,
              "threshold": args.threshold, "scenarios": [], "threshold_sweep": {}}
    sweep = np.round(np.arange(0.1, 0.95, 0.05), 2)
    for agent in ("agent1", "agent3"):
        techniques = eng.available_techniques(agent) + ["normal"]
        all_probs, all_truth = [], []
        print(f"\n[red-team] {eng.agents[agent].name}")
        for tech in techniques:
            s, p, t = run_scenario(eng, db, agent, tech, args.windows, args.jitter, args.threshold)
            report["scenarios"].append(s)
            all_probs.append(p); all_truth.append(t)
            if tech == "normal":
                print(f"   {tech:8s} clean traffic      false-positive rate={s['false_positive_rate']:.2f}")
            else:
                print(f"   {tech:8s} detection rate={s['detection_rate']:.2f}  first alert at window={s['windows_to_first_alert']}  "
                      f"correct ATT&CK tag={s['correct_technique_share']}")
        P = np.concatenate(all_probs); T = np.concatenate(all_truth)
        rows = []
        for thr in sweep:
            f = P >= thr
            tp = int((f & (T == 1)).sum()); fp = int((f & (T == 0)).sum()); fn = int((~f & (T == 1)).sum()); tn = int((~f & (T == 0)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
            rows.append({"threshold": float(thr), "precision": round(prec, 4), "recall": round(rec, 4),
                         "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                         "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0})
        best = max(rows, key=lambda r: r["f1"])
        report["threshold_sweep"][agent] = {
            "rows": rows, "best_f1_threshold": best["threshold"], "best_f1": best["f1"],
            "positive_share": round(float(T.mean()), 3),
            "caveat": ("Sweep pools every attack scenario plus one clean scenario, so attacks are the majority "
                       "class and F1 reads higher than on a balanced split. Read FPR and per-scenario "
                       "detection rate alongside it."),
        }
        print(f"   best pooled F1 {best['f1']:.3f} at threshold {best['threshold']:.2f} "
              f"(attack share {T.mean():.0%} of pooled windows; see caveat in JSON)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, agent in zip(axes, ("agent1", "agent3")):
        rows = report["threshold_sweep"][agent]["rows"]
        x = [r["threshold"] for r in rows]
        ax.plot(x, [r["precision"] for r in rows], label="precision")
        ax.plot(x, [r["recall"] for r in rows], label="recall")
        ax.plot(x, [r["f1"] for r in rows], label="F1", linewidth=2)
        ax.plot(x, [r["false_positive_rate"] for r in rows], label="FPR", linestyle="--")
        ax.set_title(f"{eng.agents[agent].name}\nthreshold sweep on fresh red-team data")
        ax.set_xlabel("alert threshold"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "red_team_threshold_sweep.png", dpi=120)

    (out_dir / "red_team_dryrun.json").write_text(json.dumps(report, indent=2))
    print(f"\n[red-team] Wrote reports/phase04/red_team_dryrun.json and red_team_threshold_sweep.png")


if __name__ == "__main__":
    main()
