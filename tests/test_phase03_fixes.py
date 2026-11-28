"""
Agent 2 KEV-label tests and loader presence checks.

The old version of this file asserted that the PLC augmentation raised Agent 1
F1. That assertion is gone: the augmentation only looked perfect because two PLC
features leaked the label, and the deep-learning Agent 1 now drops them. These
tests check honesty and validity, not a forced improvement.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _skip_if_missing(path: Path):
    if not path.exists():
        pytest.skip(f"Required artifact missing: {path}. Run the KEV fix pipeline first.")


def test_agent2_kev_label_is_external():
    """Agent 2 KEV model uses an external label, not derived from asset_type input."""
    p = REPO / "reports/phase03/agent2_kev_metrics.json"
    _skip_if_missing(p)
    data = json.loads(p.read_text())
    assert data["label_source"] == "CISA Known Exploited Vulnerabilities (KEV) catalog"
    assert "precision_at_top_k" in data
    assert 0.0 <= data["precision_at_top_k"] <= 1.0


def test_agent2_kev_cv_not_tautological():
    """When CV runs, ROC-AUC should NOT be a perfect 1.0 like the old asset_type label."""
    p = REPO / "reports/phase03/agent2_kev_metrics.json"
    _skip_if_missing(p)
    data = json.loads(p.read_text())
    if data.get("cv_roc_auc_mean") is not None:
        assert data["cv_roc_auc_mean"] < 0.99, \
            f"CV ROC-AUC of {data['cv_roc_auc_mean']} looks tautological"


def test_agent3_realistic_data_metrics_valid():
    """Agent 3 neural net still produces valid metrics on the realistic data."""
    p = REPO / "reports/phase03/agent3_dl_metrics.json"
    _skip_if_missing(p)
    data = json.loads(p.read_text())
    m = data["test_metrics"]
    for k in ("f1", "precision", "recall", "pr_auc"):
        assert 0.0 <= m[k] <= 1.0


def test_hai_loader_module_present():
    """HAI loader for the real-data Colab path should import cleanly."""
    import importlib
    mod = importlib.import_module("collectors.load_hai")
    assert hasattr(mod, "map_hai_to_terramodel")
