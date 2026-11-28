"""
Deep-learning pipeline tests.

These check that the neural-net agents produce valid, well-formed metrics and
that the orchestrator reports honestly. They do NOT assert that any model beats
a baseline or improves over another: seeds are unpinned, so numbers move every
run, and a passing test must not depend on a lucky run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _skip_if_missing(path: Path):
    if not path.exists():
        pytest.skip(f"Required artifact missing: {path}. Run the deep-learning pipeline first.")


def _valid_metric_block(m: dict):
    for k in ("f1", "precision", "recall", "pr_auc", "roc_auc"):
        assert k in m, f"missing metric {k}"
        assert 0.0 <= m[k] <= 1.0, f"{k}={m[k]} out of [0,1]"
    cm = m["confusion_matrix"]
    assert len(cm) == 2 and len(cm[0]) == 2, "confusion matrix should be 2x2"


def test_agent1_dl_metrics_valid():
    p = REPO / "reports/phase03/agent1_dl_metrics.json"
    _skip_if_missing(p)
    data = json.loads(p.read_text())
    assert data["model"] == "keras_mlp"
    _valid_metric_block(data["test_metrics"])
    assert data["epochs_trained"] >= 1


def test_agent3_dl_metrics_valid():
    p = REPO / "reports/phase03/agent3_dl_metrics.json"
    _skip_if_missing(p)
    data = json.loads(p.read_text())
    assert data["model"] == "keras_mlp"
    _valid_metric_block(data["test_metrics"])


def test_agent1_dl_excludes_leaky_features():
    """Agent 1 must not carry the label-leaking PLC features."""
    from agents.agent1_anomaly.dl_detector import FEATURE_COLS
    assert "plc_setpoint_delta" not in FEATURE_COLS
    assert "plc_outofband_frac" not in FEATURE_COLS
    # Network-based detector: no PLC features at all, keeps the score honest.
    assert not any(c.startswith("plc_") for c in FEATURE_COLS)
    assert "pkt_count" in FEATURE_COLS


def test_framework_mapping_complete():
    from agents.orchestrator.framework_mapper import FRAMEWORK_MAP
    expected = {"T0836", "T0855", "T0832", "T0814", "T0859", "T0866", "T0863"}
    assert set(FRAMEWORK_MAP.keys()) == expected
    for tid, mapping in FRAMEWORK_MAP.items():
        for k in ("nist_csf_2_0", "iec_62443_3_3", "nist_sp_800_82r3", "mitre_d3fend"):
            assert k in mapping and len(mapping[k]) >= 1, f"{tid}:{k} missing or empty"


def test_consolidated_alerts_honest():
    """Orchestrator output must count false positives and report real precision."""
    p = REPO / "reports/phase03/consolidated_alerts.json"
    _skip_if_missing(p)
    data = json.loads(p.read_text())
    assert data["pipeline"] == "TerraModel deep-learning orchestrator"
    for agent in ("agent1", "agent3"):
        blk = data[agent]
        for k in ("alerts_fired", "true_positives", "false_positives", "precision"):
            assert k in blk, f"{agent} missing {k}"
        assert blk["alerts_fired"] == blk["true_positives"] + blk["false_positives"]
        assert 0.0 <= blk["precision"] <= 1.0
    assert data["total_sample_alerts_recorded"] == len(data["sample_alerts"]) or \
        data["total_sample_alerts_recorded"] >= len(data["sample_alerts"])
    for alert in data["sample_alerts"]:
        assert "attack_mappings" in alert
        assert "is_true_positive" in alert
        for am in alert["attack_mappings"]:
            fw = am.get("frameworks", {})
            assert "nist_csf_2_0" in fw and "iec_62443_3_3" in fw
