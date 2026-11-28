"""
TerraModel operator dashboard (Streamlit). Week 11 user interface.

Run:
    PYTHONPATH=. streamlit run services/ui/app.py
With the API running on another host:
    TERRAMODEL_API=http://localhost:8000 PYTHONPATH=. streamlit run services/ui/app.py

If TERRAMODEL_API is unset the dashboard calls the detection engine in-process,
so it works as a single-process demo on a laptop with no API server.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd
import streamlit as st

API = os.environ.get("TERRAMODEL_API", "").rstrip("/")

st.set_page_config(page_title="TerraModel Warehouse Cyber Defense", page_icon="🛡️", layout="wide")


# ---- backend adapter: HTTP if API set, otherwise in-process -------------------
class Backend:
    def __init__(self):
        self.mode = "api" if API else "local"
        if self.mode == "local":
            from services.core import get_engine
            from services.db.store import get_store
            self.eng = get_engine()
            self.db = get_store()
        else:
            import requests
            self.http = requests.Session()

    def _get(self, path, **params):
        r = self.http.get(f"{API}{path}", params=params, timeout=60); r.raise_for_status(); return r.json()

    def _post(self, path, body):
        r = self.http.post(f"{API}{path}", json=body, timeout=120); r.raise_for_status(); return r.json()

    def health(self):
        if self.mode == "api":
            return self._get("/health")
        return {"status": "ok", "models_loaded": list(self.eng.agents), "mode": "in-process"}

    def models(self):
        return self._get("/models") if self.mode == "api" else self.eng.info()

    def techniques(self, agent):
        if self.mode == "api":
            return self._get(f"/techniques/{agent}")["techniques"]
        return self.eng.available_techniques(agent) + ["normal", "mixed"]

    def simulate(self, agent, n, technique, jitter, threshold):
        body = {"n": n, "technique": technique, "jitter": jitter, "threshold": threshold}
        if self.mode == "api":
            return self._post(f"/simulate/{agent}", body)
        from services.api.main import _run_payload
        t0 = time.perf_counter()
        rows, seed = self.eng.simulate_windows(agent, n=n, technique=technique, jitter=jitter)
        results = self.eng.score(agent, rows, threshold=threshold)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        run_id = self.db.record_run(agent=agent, source="simulate", results=results, rows=rows,
                                    technique=technique, seed=seed, jitter=jitter,
                                    threshold=threshold, latency_ms=latency)
        p = _run_payload(agent, results, rows, threshold, run_id, seed=seed, jitter=jitter, latency_ms=latency)
        p["windows"] = rows
        return p

    def alerts(self, limit=100, agent=None, status=None):
        if self.mode == "api":
            return self._get("/alerts", limit=limit, agent=agent, status=status)["alerts"]
        return self.db.list_alerts(limit=limit, agent=agent, status=status)

    def alert(self, alert_id):
        return self._get(f"/alerts/{alert_id}") if self.mode == "api" else self.db.get_alert(alert_id)

    def feedback(self, alert_id, verdict, operator, note):
        body = {"verdict": verdict, "operator": operator, "note": note}
        if self.mode == "api":
            return self._post(f"/alerts/{alert_id}/feedback", body)
        return {"feedback_id": self.db.add_feedback(alert_id, verdict, operator, note)}

    def metrics(self):
        if self.mode == "api":
            return self._get("/metrics")
        info = self.eng.info()
        return {"live": self.db.summary(),
                "training": {k: info["agents"][k]["last_training_metrics"] for k in ("agent1", "agent3")},
                "agent2": info["agents"]["agent2"]["metrics"]}

    def vulns(self, k=10):
        return self._get("/vulnerabilities/top", k=k)["top"] if self.mode == "api" else self.eng.top_vulnerabilities(k)


@st.cache_resource(show_spinner="Loading TerraModel detection engine...")
def backend() -> Backend:
    return Backend()


try:
    be = backend()
    health = be.health()
except Exception as e:  # pragma: no cover
    st.error(f"Backend unavailable: {e}\n\nRun `make dl` to train the models, or start the API.")
    st.stop()

# ---- sidebar ---------------------------------------------------------------------
with st.sidebar:
    st.title("TerraModel")
    st.caption("Multi-agent cyber defense for AI-powered warehouse automation")
    st.caption("Team TerraModel: Robert B. Thompson and Cesar Noriega")
    st.markdown(f"**Backend:** `{be.mode}`  \n**Status:** `{health.get('status')}`  \n"
                f"**Models:** `{', '.join(health.get('models_loaded', []))}`")
    st.divider()
    threshold = st.slider("Alert threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Probability above which an agent raises an alert")
    jitter = st.slider("Sensor noise (jitter)", 0.0, 0.20, 0.03, 0.01,
                       help="Fresh gaussian noise added to every drawn window, as a fraction of feature std")
    operator = st.text_input("Operator name", value="operator")

tab_over, tab_live, tab_alerts, tab_vuln, tab_about = st.tabs(
    ["Overview", "Live Detection", "Alert Feed", "Vulnerabilities (Agent 2)", "How it works"])

# ---- Overview ---------------------------------------------------------------------
with tab_over:
    m = be.metrics()
    st.subheader("Detector health")
    c1, c2 = st.columns(2)
    for col, key, label in ((c1, "agent1", "Agent 1 - OT network anomaly"), (c2, "agent3", "Agent 3 - robot command integrity")):
        tm = (m.get("training") or {}).get(key) or {}
        live = (m.get("live") or {}).get("agents", {}).get(key) or {}
        with col:
            st.markdown(f"**{label}**")
            a, b, c, d = st.columns(4)
            a.metric("Train F1", f"{tm.get('f1', 0):.3f}" if tm else "n/a")
            b.metric("Train PR-AUC", f"{tm.get('pr_auc', 0):.3f}" if tm else "n/a")
            c.metric("Live precision", f"{live['precision']:.3f}" if live.get("precision") is not None else "n/a",
                     help="Over every live run stored in SQLite")
            d.metric("Live recall", f"{live['recall']:.3f}" if live.get("recall") is not None else "n/a")
            if live:
                st.caption(f"{live.get('runs', 0)} runs, {live.get('windows', 0)} windows scored, "
                           f"{live.get('alerts', 0)} alerts, FPR {live.get('false_positive_rate')}, "
                           f"miss rate {live.get('miss_rate')}, avg latency {round(live.get('avg_latency_ms') or 0, 1)} ms")
    live = m.get("live") or {}
    st.subheader("Alert store")
    a, b, c = st.columns(3)
    a.metric("Total alerts", live.get("total_alerts", 0))
    b.metric("Open alerts", live.get("open_alerts", 0))
    fb = live.get("feedback") or {}
    c.metric("Operator verdicts", sum(fb.values()), help=json.dumps(fb))
    by_t = live.get("alerts_by_technique") or []
    if by_t:
        df = pd.DataFrame(by_t).rename(columns={"technique_id": "ATT&CK technique", "n": "alerts", "true_positives": "true positives"})
        st.bar_chart(df.set_index("ATT&CK technique")[["alerts", "true positives"]])
    st.caption("Every number above comes from real runs. Training metrics change each `make dl` because the seed is unpinned; "
               "live metrics change each detection because every window is freshly drawn and jittered.")

# ---- Live Detection ------------------------------------------------------------------
with tab_live:
    st.subheader("Run a live detection on fresh data")
    st.caption("Each click draws new held-out windows (never used in training), adds fresh sensor noise seeded "
               "from the nanosecond clock, scores them with the neural net, and stores the result. Two clicks never score the same data.")
    agent = st.radio("Agent", ["agent1", "agent3"], horizontal=True,
                     format_func=lambda k: {"agent1": "Agent 1 - network", "agent3": "Agent 3 - robot integrity"}[k])
    techs = be.techniques(agent)
    c1, c2 = st.columns([2, 1])
    technique = c1.selectbox("Scenario", techs, index=len(techs) - 1,
                             help="ATT&CK for ICS technique to inject, 'normal' for clean traffic, 'mixed' for a blend")
    n = c2.number_input("Windows", 5, 300, 40, 5)
    if st.button("Run detection", type="primary"):
        with st.spinner("Scoring fresh windows..."):
            res = be.simulate(agent, int(n), technique, jitter, threshold)
        st.session_state["last_run"] = res
    res = st.session_state.get("last_run")
    if res and res["agent"] == agent:
        a, b, c, d, e = st.columns(5)
        a.metric("Windows", res["n_windows"]); b.metric("Alerts", res["n_alerts"])
        c.metric("True positives", res["true_positives"]); d.metric("False positives", res["false_positives"])
        e.metric("Latency", f"{res['latency_ms']} ms")
        st.caption(f"Run #{res['run_id']}  |  seed {res['seed']}  |  precision {res['precision']}  |  recall {res['recall']}")
        probs = pd.DataFrame({
            "window": range(len(res["results"])),
            "attack probability": [r["probability"] for r in res["results"]],
            "truth": [("attack" if w.get("is_attack") == 1 else "normal") for w in res["windows"]],
        })
        st.line_chart(probs.set_index("window")[["attack probability"]])
        fired = [(i, r) for i, r in enumerate(res["results"]) if r["alert"]]
        if fired:
            i, r = fired[0]
            prim = r["attack_mappings"][0]
            st.markdown(f"**First alert (window {i})**: `{prim['technique_id']}` {prim['name']}  "
                        f"probability {r['probability']:.3f}  "
                        f"{'TRUE POSITIVE' if r['is_true_positive'] else 'false positive' if r['is_true_positive'] is False else ''}")
            fw = prim.get("frameworks", {})
            cols = st.columns(4)
            for col, (k, label) in zip(cols, (("nist_csf_2_0", "NIST CSF 2.0"), ("iec_62443_3_3", "IEC 62443-3-3"),
                                               ("nist_sp_800_82r3", "NIST SP 800-82r3"), ("mitre_d3fend", "MITRE D3FEND"))):
                with col:
                    st.markdown(f"**{label}**")
                    for item in fw.get(k, []):
                        st.markdown(f"- {item}")
        st.dataframe(pd.DataFrame(res["windows"]).assign(probability=[r["probability"] for r in res["results"]],
                                                           alert=[r["alert"] for r in res["results"]]),
                     use_container_width=True, height=260)

# ---- Alert Feed ----------------------------------------------------------------------
with tab_alerts:
    st.subheader("Alert feed")
    c1, c2, c3 = st.columns(3)
    f_agent = c1.selectbox("Agent filter", [None, "agent1", "agent3"], format_func=lambda x: x or "all")
    f_status = c2.selectbox("Status filter", [None, "open", "acknowledged", "closed"], format_func=lambda x: x or "all")
    limit = c3.number_input("Limit", 10, 1000, 100, 10)
    rows = be.alerts(limit=int(limit), agent=f_agent, status=f_status)
    if not rows:
        st.info("No alerts yet. Run a live detection first.")
    else:
        df = pd.DataFrame([{
            "id": r["id"], "time": pd.to_datetime(r["created_at"], unit="s").strftime("%H:%M:%S"),
            "agent": r["agent"], "technique": r["technique_id"], "name": r["technique_name"],
            "probability": round(r["probability"], 3), "truth": r.get("ground_truth"),
            "true positive": r.get("is_true_positive"), "status": r["status"],
        } for r in rows])
        st.dataframe(df, use_container_width=True, height=320)
        st.markdown("**Operator feedback**")
        c1, c2, c3 = st.columns([1, 1, 2])
        aid = c1.selectbox("Alert id", df["id"].tolist())
        verdict = c2.selectbox("Verdict", ["true_positive", "false_positive", "unsure"])
        note = c3.text_input("Note", "")
        if st.button("Submit verdict"):
            be.feedback(int(aid), verdict, operator, note)
            st.success(f"Recorded {verdict} on alert {aid}. Status moved to acknowledged.")
            st.rerun()
        with st.expander("Alert detail (framework controls)"):
            d = be.alert(int(aid))
            if d:
                st.json({k: d[k] for k in ("id", "agent", "probability", "technique_id", "technique_name",
                                           "ground_truth", "is_true_positive", "status", "attack_mappings", "feedback") if k in d})

# ---- Vulnerabilities ------------------------------------------------------------------
with tab_vuln:
    st.subheader("Agent 2 - vulnerability prioritization")
    st.caption("Logistic ranker trained on CISA ICS advisories with the CISA Known Exploited Vulnerabilities catalog as the "
               "external label. Top entries are the advisories most likely to be actively exploited against warehouse OT assets.")
    v = be.vulns(10)
    if v:
        st.dataframe(pd.DataFrame(v), use_container_width=True)
    a2 = (be.metrics() or {}).get("agent2") or {}
    if a2:
        a, b, c = st.columns(3)
        a.metric("Precision@10 (KEV labels)", a2.get("precision_at_top_k"))
        b.metric("CV ROC-AUC", f"{a2.get('cv_roc_auc_mean', 0):.3f} +/- {a2.get('cv_roc_auc_std', 0):.3f}")
        c.metric("KEV matches", f"{a2.get('n_kev_matches_positive')} of {a2.get('n_advisories')}")

# ---- About -----------------------------------------------------------------------------
with tab_about:
    st.subheader("How TerraModel runs")
    st.markdown("""
1. **Input.** One-second OT network windows (15 features: packet counts, protocol mix, source and destination spread) and robot
   command windows (7 features: commanded vs actual joint deviation, torque variance, timing jitter, command source, command entropy).
2. **Process.** Agent 1 and Agent 3 are Keras neural networks (Dense 64 -> 32 -> 1 with dropout) trained with class weighting and
   early stopping. Each window gets an attack probability. Agent 2 ranks CISA advisories with a logistic model labelled by CISA KEV.
3. **Decide.** A window above the alert threshold becomes an alert. The orchestrator maps the window to a MITRE ATT&CK for ICS technique
   and attaches controls from NIST CSF 2.0, IEC 62443-3-3, NIST SP 800-82 Rev. 3, and MITRE D3FEND.
4. **Deliver.** Alerts persist in SQLite, surface on this dashboard and the REST API, and accept operator feedback that is stored for
   the next retraining cycle.

**Honest scope.** Data is synthetic warehouse OT telemetry shaped on public ICS datasets. Agent 1 cannot see PLC-only techniques
(T0836, T0832) from network traffic alone, so its recall is capped and reported as such. Numbers change every run on purpose.
""")
    info = be.models()
    st.json({k: {kk: vv for kk, vv in v.items() if kk != "features"} for k, v in info["agents"].items()})
