"""
TerraModel detection engine.

One place that loads the trained Agent 1 and Agent 3 neural nets plus the Agent 2
KEV ranker, scores incoming windows, and turns a score into an operator alert with
MITRE ATT&CK for ICS and framework mappings. The FastAPI service and the Streamlit
dashboard both import this module, so there is exactly one scoring path.

Fresh data on every call. `simulate_windows()` draws rows from the held-out test
split (never seen in training) and applies gaussian jitter seeded from the current
nanosecond clock, so two requests one second apart score different numbers. This is
the live-data guarantee for the Capstone: nothing is replayed from a cached result.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from agents.agent1_anomaly.dl_detector import FEATURE_COLS as A1_FEATURES  # noqa: E402
from agents.agent3_integrity.dl_detector import FEATURE_COLS as A3_FEATURES  # noqa: E402
from agents.dl_common import predict_proba  # noqa: E402
from agents.orchestrator.attack_mapper import (  # noqa: E402
    load_techniques, map_agent1_event, map_agent3_event,
)
from agents.orchestrator.framework_mapper import enrich_event  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DEFAULT_THRESHOLD = 0.5

AGENTS = {
    "agent1": {
        "name": "Agent 1 - OT Network Anomaly",
        "features": A1_FEATURES,
        "model": "agent1_dl.keras",
        "scaler": "agent1_dl_scaler.joblib",
        "test": "agent1_test.parquet",
        "mapper": map_agent1_event,
        "metrics": "agent1_dl_metrics.json",
    },
    "agent3": {
        "name": "Agent 3 - Robot Command Integrity",
        "features": A3_FEATURES,
        "model": "agent3_dl.keras",
        "scaler": "agent3_dl_scaler.joblib",
        "test": "agent3_test.parquet",
        "mapper": map_agent3_event,
        "metrics": "agent3_dl_metrics.json",
    },
}


def _cfg() -> dict:
    with open(REPO / "config.yaml") as f:
        return yaml.safe_load(f)


@dataclass
class LoadedAgent:
    key: str
    name: str
    features: list[str]
    model: Any
    scaler: Any
    test_df: pd.DataFrame
    mapper: Any
    feature_std: np.ndarray = field(default=None)

    def __post_init__(self):
        self.feature_std = self.test_df[self.features].std(ddof=0).values + 1e-9


class Engine:
    """Loads everything once; safe to share across requests."""

    def __init__(self, threshold: float = DEFAULT_THRESHOLD):
        cfg = _cfg()
        self.threshold = threshold
        self.models_dir = REPO / cfg["paths"]["models_dir"]
        self.proc_dir = REPO / cfg["paths"]["processed_dir"]
        self.reports_dir = REPO / "reports" / "phase03"
        self.techniques = load_techniques()
        self.agents: dict[str, LoadedAgent] = {}
        self.loaded_at = time.time()
        self._load()

    # ---- loading ------------------------------------------------------
    def _load(self):
        from tensorflow import keras
        for key, spec in AGENTS.items():
            model_path = self.models_dir / spec["model"]
            scaler_path = self.models_dir / spec["scaler"]
            test_path = self.proc_dir / spec["test"]
            if not (model_path.exists() and scaler_path.exists() and test_path.exists()):
                raise FileNotFoundError(
                    f"{key}: missing trained model or test split. Run `make dl` first. "
                    f"Looked for {model_path.name}, {scaler_path.name}, {test_path.name}."
                )
            bundle = joblib.load(scaler_path)
            self.agents[key] = LoadedAgent(
                key=key, name=spec["name"], features=spec["features"],
                model=keras.models.load_model(model_path), scaler=bundle["scaler"],
                test_df=pd.read_parquet(test_path), mapper=spec["mapper"],
            )

    # ---- info ---------------------------------------------------------
    def info(self) -> dict:
        out = {"threshold": self.threshold, "loaded_at": self.loaded_at, "agents": {}}
        for key, ag in self.agents.items():
            metrics_path = self.reports_dir / AGENTS[key]["metrics"]
            metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            out["agents"][key] = {
                "name": ag.name,
                "model": metrics.get("model", "keras_mlp"),
                "architecture": metrics.get("architecture"),
                "n_features": len(ag.features),
                "features": ag.features,
                "test_rows": int(len(ag.test_df)),
                "last_training_metrics": metrics.get("test_metrics"),
            }
        kev_path = self.reports_dir / "agent2_kev_metrics.json"
        out["agents"]["agent2"] = {
            "name": "Agent 2 - Vulnerability Prioritization (CISA KEV)",
            "model": "logistic_kev",
            "metrics": json.loads(kev_path.read_text()) if kev_path.exists() else None,
        }
        return out

    def available_techniques(self, agent: str) -> list[str]:
        ag = self.agents[agent]
        return sorted(c for c in ag.test_df["attack_class"].unique() if c != "normal")

    # ---- scoring ------------------------------------------------------
    def score(self, agent: str, rows: list[dict], threshold: float | None = None) -> list[dict]:
        """Score a list of feature dicts. Returns one result per row with probability,
        alert flag, and (if alert) ATT&CK + framework mappings."""
        ag = self.agents[agent]
        thr = self.threshold if threshold is None else threshold
        df = pd.DataFrame(rows)
        missing = [c for c in ag.features if c not in df.columns]
        if missing:
            raise ValueError(f"{agent}: missing features {missing}")
        proba = predict_proba(ag.model, ag.scaler, df[ag.features].values.astype(float))
        results = []
        for i, row in enumerate(df.to_dict(orient="records")):
            p = float(proba[i])
            fired = p >= thr
            mappings = []
            if fired:
                hits = ag.mapper(row, self.techniques)
                if not hits:
                    # Model fired but no rule matched: keep the alert, mark technique unknown.
                    hits = [{"technique_id": "UNMAPPED", "name": "Anomaly (no rule match)",
                             "url": "https://attack.mitre.org/matrices/ics/"}]
                mappings = enrich_event(hits)
            results.append({
                "agent": agent,
                "probability": round(p, 6),
                "threshold": thr,
                "alert": bool(fired),
                "attack_mappings": mappings,
                "ground_truth": row.get("attack_class"),
                "is_true_positive": (bool(row.get("is_attack") == 1) if fired and "is_attack" in row else None),
            })
        return results

    # ---- live data ----------------------------------------------------
    def simulate_windows(self, agent: str, n: int = 10, technique: str | None = None,
                         jitter: float = 0.03, seed: int | None = None) -> tuple[list[dict], int]:
        """Draw n held-out windows and add fresh gaussian jitter.

        technique: an ATT&CK ID present in the test split, "normal", or None for a mix.
        jitter: std of noise as a fraction of each feature's std (0.03 = 3%).
        seed: None means nanosecond clock, so every call is new data.
        Returns (rows, seed_used).
        """
        ag = self.agents[agent]
        seed_used = int(time.time_ns() % (2**32 - 1)) if seed is None else int(seed)
        rng = np.random.default_rng(seed_used)
        pool = ag.test_df
        if technique and technique != "mixed":
            pool = pool[pool["attack_class"] == technique]
            if pool.empty:
                raise ValueError(f"{agent}: technique {technique} not in test split; "
                                 f"available: {self.available_techniques(agent)} or 'normal'")
        idx = rng.choice(len(pool), size=min(n, len(pool)), replace=n > len(pool))
        sample = pool.iloc[idx].copy()
        X = sample[ag.features].values.astype(float)
        noise = rng.normal(0.0, 1.0, size=X.shape) * (ag.feature_std * jitter)
        Xj = X + noise
        # keep physically meaningful bounds: fractions in [0,1], counts >= 0
        for j, col in enumerate(ag.features):
            if col.startswith("frac_") or col.endswith("_frac"):
                Xj[:, j] = np.clip(Xj[:, j], 0.0, 1.0)
            elif col in ("pkt_count", "unique_src_ips", "unique_dst_ips", "pkt_size_mean",
                         "pkt_size_std", "inter_arrival_mean_ms", "torque_var", "std_dev"):
                Xj[:, j] = np.maximum(Xj[:, j], 0.0)
        sample = sample.astype({c: "float64" for c in ag.features})
        sample.loc[:, ag.features] = Xj
        keep = ag.features + [c for c in ("attack_class", "is_attack", "scenario_id") if c in sample.columns]
        rows = sample[keep].to_dict(orient="records")
        for r in rows:
            for k, v in list(r.items()):
                if isinstance(v, (np.integer,)):
                    r[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    r[k] = float(v)
        return rows, seed_used

    # ---- vulnerabilities (Agent 2) -----------------------------------
    def top_vulnerabilities(self, k: int = 10) -> list[dict]:
        path = self.reports_dir / "agent2_top10_kev.csv"
        if not path.exists():
            return []
        df = pd.read_csv(path).head(k)
        cols = [c for c in ("advisory_id", "title", "vendor", "product", "asset_type",
                            "cvss_v3", "released", "is_kev_match", "score", "url") if c in df.columns]
        return df[cols].to_dict(orient="records")


_ENGINE: Engine | None = None


def get_engine() -> Engine:
    """Process-wide singleton so models load once."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE
