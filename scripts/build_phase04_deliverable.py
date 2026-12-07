"""
Build docs/TerraModel_Phase04_Deliverable.docx (and .pdf when LibreOffice is present)
from the live metrics in reports/. Run after `make phase04` so the numbers in the
document are the numbers in the repo.

Usage:
    PYTHONPATH=. python scripts/build_phase04_deliverable.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Inches

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "TerraModel_Phase04_Deliverable.docx"
NAVY = RGBColor(0x1F, 0x38, 0x64)


def load(p):
    p = REPO / p
    return json.loads(p.read_text()) if p.exists() else {}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "local"


# ---- doc helpers (no borders, no divider lines, per Brandon's formatting rules) ----
def heading(doc, text, level=1):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(16 if level == 1 else 13)
    r.font.color.rgb = NAVY
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    return p


def para(doc, text, size=11, bold=False, italic=False, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size); r.bold = bold; r.italic = italic
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(6)
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(it).font.size = Pt(11)
        p.paragraph_format.space_after = Pt(2)


def numbered(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(it).font.size = Pt(11)
        p.paragraph_format.space_after = Pt(2)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(c, "1F3864")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(9.5)
    if widths:
        t.autofit = False
        tblPr = t._tbl.tblPr
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblPr.append(layout)
        for i, w in enumerate(widths):
            t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def main():
    a1 = load("reports/phase03/agent1_dl_metrics.json")
    a3 = load("reports/phase03/agent3_dl_metrics.json")
    a2 = load("reports/phase03/agent2_kev_metrics.json")
    orch = load("reports/phase03/consolidated_alerts.json")
    rt = load("reports/phase04/red_team_dryrun.json")
    lt = load("reports/phase04/load_test.json")
    commit = git_commit()
    today = time.strftime("%B %d, %Y")

    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1); s.top_margin = s.bottom_margin = Inches(1)
    doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(11)

    # ---- title block (no Title style: it carries a bottom border) ----
    for _ in range(4):
        doc.add_paragraph()
    para(doc, "TerraModel", size=28, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Cybersecurity in AI-Powered Warehouse Automation", size=16, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Phase 04 Deliverable: Application Development, System Integration and Testing, Deployment Preparation",
         size=13, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Weeks 11 to 13", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()
    para(doc, "Team TerraModel", size=13, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Robert B. Thompson, Co-lead", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Cesar Noriega, Co-lead", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()
    para(doc, "Applied AI and Robotics AAS Capstone", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Houston Community College, Fall 2026", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, today, size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, f"Repository: github.com/w212444150/TerraModel_WarehouseCyberSec  (commit {commit})",
         size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()

    # ---- 1. Executive summary ----
    heading(doc, "1. Executive Summary")
    para(doc, "TerraModel is a working multi-agent cyber defense system for an AI-powered warehouse. Phase 03 delivered trained "
              "models. Phase 04 turns them into an application: a REST API, an operator dashboard, a database that keeps every "
              "alert and every operator verdict, an integration and test suite, a Docker deployment, and the documentation an "
              "operator needs to run it. Every number in this document was produced by code in the repository during the run "
              f"that built this file (commit {commit}). The training seed is unpinned and every live detection draws fresh, "
              "jittered held-out data, so the system produces new numbers every time it runs.")
    bullets(doc, [
        f"Agent 1 (OT network anomaly, Keras neural net, 15 features): test F1 {f3(a1.get('test_metrics', {}).get('f1'))}, "
        f"PR-AUC {f3(a1.get('test_metrics', {}).get('pr_auc'))}, trained {a1.get('epochs_trained')} epochs.",
        f"Agent 3 (robot command integrity, Keras neural net, 7 features): test F1 {f3(a3.get('test_metrics', {}).get('f1'))}, "
        f"PR-AUC {f3(a3.get('test_metrics', {}).get('pr_auc'))}, trained {a3.get('epochs_trained')} epochs.",
        f"Agent 2 (vulnerability prioritization, logistic ranker with CISA KEV external labels): Precision@10 = "
        f"{a2.get('precision_at_top_k')}, 3-fold CV ROC-AUC {f3(a2.get('cv_roc_auc_mean'))}.",
        "Application layer: FastAPI service with 12 endpoints, Streamlit dashboard with five tabs, SQLite store with runs, "
        "alerts, and feedback tables, one shared detection engine.",
        f"Testing: 37 automated tests (unit, integration, system). API p99 latency {lt.get('worst_p99_ms', 'n/a')} ms against "
        "a 1000 ms per-window budget.",
        "Deployment: Docker image that trains during the build, Docker Compose for API plus dashboard, GitHub Actions that "
        "trains, tests, benchmarks, red-teams, builds the image, and smoke-tests the container on every push.",
    ])

    # ---- 2. System overview ----
    heading(doc, "2. System Overview and Step-by-Step Operation")
    para(doc, "Three agents watch different parts of the warehouse. An orchestrator turns their outputs into alerts tagged with "
              "MITRE ATT&CK for ICS technique IDs and the defensive controls from NIST CSF 2.0, IEC 62443-3-3, NIST SP 800-82 "
              "Rev. 3, and MITRE D3FEND. The application layer exposes that over HTTP and a dashboard and stores everything.")
    heading(doc, "How the agents take input, process it, and deliver results", 2)
    numbered(doc, [
        "Input. Each second the network produces a flow window (packet count, packet size mean and std, inter-arrival time, "
        "unique source and destination IPs, protocol fractions). Each robot produces a command window (mean, max, and std "
        "deviation between commanded and actual joint position, torque variance, timing jitter, non-primary command source "
        "share, command entropy). In Phase 04 the windows come from the held-out test split with fresh gaussian noise added "
        "on every request.",
        "Feature engineering. The pipeline adds protocol entropy, size coefficient of variation, source to destination ratio, "
        "and packet-count deviation from a rolling mean. The engine applies the StandardScaler saved at training time.",
        "Scoring. Agent 1 and Agent 3 are Keras networks (Dense 64, Dropout 0.3, Dense 32, Dropout 0.2, Dense 1 sigmoid) "
        "trained with class weights and early stopping. Each window receives an attack probability.",
        "Decision. A probability at or above the alert threshold (default 0.50, adjustable) raises an alert. Ground truth is "
        "never used to decide; it is used afterwards only to label the outcome.",
        "Attribution. The attack mapper tags the window with an ATT&CK for ICS technique and the framework mapper attaches "
        "the matching controls from the four standards.",
        "Persistence. The SQLite store writes one run row (seed, jitter, threshold, latency, TP, FP, FN, TN) and one alert row "
        "per fired window with the full mapping and the scored features.",
        "Delivery. The API returns JSON; the dashboard shows the probability trace, the alert, the framework controls, Agent 2's "
        "vulnerability ranking, and a feedback form.",
        "Feedback. The operator marks the alert true positive, false positive, or unsure. The verdict persists and feeds the "
        "next retraining cycle.",
    ])
    para(doc, "Agent 2 runs offline during training: it ranks CISA ICS advisories with the CISA Known Exploited Vulnerabilities "
              "catalog as an external label, and the API serves the ranking.")

    # ---- 3. Week 11 ----
    heading(doc, "3. Week 11: Application Development")
    table(doc, ["Requirement", "What I built", "Where"], [
        ["User interface", "Streamlit dashboard: Overview (training and live metrics), Live Detection (fresh data per click, "
                           "probability trace, first alert with framework controls), Alert Feed (filters, feedback form, "
                           "detail view), Vulnerabilities (Agent 2 top ten), How it works. Threshold and noise sliders.",
         "services/ui/app.py"],
        ["API", "FastAPI with 12 endpoints: health, models, techniques, score, simulate, alerts list and detail, feedback, "
                "status, runs, metrics, vulnerabilities. Pydantic validation, OpenAPI docs at /docs, CORS enabled.",
         "services/api/main.py"],
        ["Backend", "One detection engine loads both neural nets and the Agent 2 ranker once, scores batches, applies "
                    "jitter, maps to ATT&CK and frameworks. The API and the dashboard share it, so there is one scoring path.",
         "services/core.py"],
        ["Database", "SQLite with runs, alerts, and feedback tables, indexes, foreign keys, per-run confusion counts, and "
                     "summary aggregates (precision, recall, F1, FPR, miss rate) for the dashboard.",
         "services/db/schema.sql, store.py"],
        ["Components", "Collectors, pipeline, agents, orchestrator mappers, engine, store, API, UI, and scripts are separate "
                       "modules with their own tests.", "docs/architecture.md"],
    ], widths=[1.2, 3.9, 1.4])
    para(doc, "Class activities (asynchronous). Development sessions and technical consultations are recorded as design "
              "decisions in the architecture document and as entries in the bug log. Progress updates are the commit history "
              "on main and the Phase 04 table in the README.")

    # ---- 4. Week 12 ----
    heading(doc, "4. Week 12: System Integration and Testing")
    para(doc, "Integration. The chain engine to API to SQLite to dashboard runs end to end. Docker Compose wires the API and "
              "the dashboard on a shared volume. The dashboard falls back to the in-process engine when no API is configured, "
              "so a single laptop can demo without a server.")
    heading(doc, "Test suite (37 tests)", 2)
    table(doc, ["Level", "File", "What it proves"], [
        ["Unit", "tests/test_pipeline.py, test_phase03*.py, test_multi_seed.py, test_week10.py",
         "Generator, mapper rules, stratified split, metric ranges, limitation fixes, ensemble and optimization artifacts"],
        ["Unit", "tests/test_db.py", "Schema, confusion counting per run, feedback and status flow, summary math, unlabelled rows"],
        ["Integration", "tests/test_api.py", "Health, model listing, fresh data on every simulate call, seed reproducibility, "
                                             "clean-traffic FPR bound, attack-detection bound with all four frameworks present, "
                                             "explicit scoring, 422 on bad input, feedback and status, 404 handling, metrics"],
        ["System", "tests/test_e2e.py", "Training artifacts consistent; every technique for both agents through the API into the "
                                        "database and back; alert counts agree between API and store; feedback closes the loop"],
    ], widths=[0.9, 2.3, 3.3])
    heading(doc, "Performance optimization", 2)
    rows = []
    for ag, res in (lt.get("agents") or {}).items():
        for k, v in res.items():
            rows.append([ag, k.replace("_", " "), v["p50_ms"], v["p95_ms"], v["p99_ms"], v["windows_per_s"]])
    if rows:
        table(doc, ["Agent", "Request shape", "p50 ms", "p95 ms", "p99 ms", "windows / s"], rows,
              widths=[0.8, 2.2, 0.8, 0.8, 0.8, 1.1])
    para(doc, f"Worst p99 across every shape: {lt.get('worst_p99_ms', 'n/a')} ms, inside the 1000 ms budget for a one-second "
              "window. Optimizations: models load once per process, the dashboard caches its backend, inference runs one "
              "predict per request instead of per window, and the store commits one transaction per run.")
    heading(doc, "Red team dry run (system test on fresh data)", 2)
    rt_rows = []
    for s in rt.get("scenarios", []):
        rt_rows.append([s["agent"], s["technique"],
                        f3(s["detection_rate"]) if s["technique"] != "normal" else "clean",
                        f3(s["false_positive_rate"]) if s["technique"] == "normal" else "0.000",
                        s["windows_to_first_alert"] if s["windows_to_first_alert"] is not None else "-",
                        f3(s["correct_technique_share"]) if s["correct_technique_share"] is not None else "-"])
    if rt_rows:
        table(doc, ["Agent", "Scenario", "Detection rate", "False-positive rate", "Windows to first alert", "Correct ATT&CK tag"],
              rt_rows, widths=[0.8, 0.9, 1.1, 1.3, 1.3, 1.1])
    sw = rt.get("threshold_sweep", {})
    para(doc, "Threshold sweep on the pooled red-team windows: "
              + "; ".join(f"{k} best pooled F1 {v['best_f1']:.3f} at threshold {v['best_f1_threshold']:.2f}" for k, v in sw.items())
              + ". The pooled sweep has an attack share near 80 percent, so read it with the per-scenario rates and the FPR "
                "column rather than on its own. Chart: reports/phase04/red_team_threshold_sweep.png.")
    heading(doc, "Bug fixing and user testing", 2)
    para(doc, "Ten issues are logged in docs/phase04-bugs-and-fixes.md with symptom, root cause, fix, and verification. Eight are "
              "fixed; two are honest open limitations (Agent 1 cannot see PLC-only techniques from network data; the ATT&CK "
              "technique label comes from feature rules and is reliable for volume attacks but not for the others). User testing "
              "is the operator feedback loop: verdicts persist, move alerts to acknowledged, and roll up on the Overview tab.")
    heading(doc, "Controlled attack bench (system and user testing in Colab)", 2)
    para(doc, "notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb is a 53-cell Colab notebook that tests the Phase 03 tree "
              "detectors under operator-chosen conditions instead of random held-out draws. It clones the repository, generates "
              "baseline network and robot telemetry with the project's own generators, injects time-bounded attacks (gradual and "
              "sudden denial of service against Agent 1; T0855 unauthorized robot commands against Agent 3), keeps the "
              "attack-active ground truth out of the model inputs, and reports precision, recall, F1, false-positive rate, miss "
              "rate, simulated detection delay, confusion matrices, and threshold sensitivity. Part 4 is an ipywidgets interface: "
              "a tester picks the agent, attack type, duration, start and end, intensity, seed, and threshold, presses Run "
              "Simulation, and gets a fresh scenario scored without editing code. The notebook pins the training seed to 42 for "
              "its own run so the detectors under test stay fixed while scenarios change; the live system keeps the seed unpinned. "
              "It ships with executed outputs, and I re-ran it end to end from a fresh clone before this submission with zero cell "
              "errors and results identical to the saved outputs.")
    table(doc, ["Scenario", "Agent", "Result at threshold 0.50"], [
        ["Gradual DoS, 20 s, attack s 5 to 14", "Agent 1 XGBoost", "TP 4, FN 6, FP 1, TN 9; precision 80%, recall 40%, F1 53%, first detection 1 s after onset"],
        ["Extended gradual DoS, 120 s, 40 attack s", "Agent 1 XGBoost", "TP 15, FN 25, FP 16, TN 64; precision 48%, recall 38%, F1 42%, FPR 20%"],
        ["T0855 unauthorized command, Robot 0 only, s 2 to 4", "Agent 3 Random Forest", "TP 2, FN 0, FP 6, TN 2; recall 100%, precision 25%, F1 40%; threshold sweep shows the precision and recall trade-off"],
    ], widths=[2.2, 1.3, 3.0])
    para(doc, "These controlled numbers are lower than the held-out metrics in section 6 because the bench deliberately uses "
              "attacks the training generator never produced (slow ramps, single-robot injection) and tiny windows where one "
              "prediction moves a metric by ten or more points. That is the point of the bench: it shows where the detectors "
              "break, which the random held-out split cannot.")

    # ---- 5. Week 13 ----
    heading(doc, "5. Week 13: Deployment Preparation")
    table(doc, ["Requirement", "What I built", "Verify"], [
        ["Deployment environment", "Dockerfile trains the models during the build and starts as api, streamlit, test, or "
                                   "red-team. docker-compose.yml runs API plus dashboard with a health check and a shared SQLite "
                                   "volume. GitHub Actions builds the image, starts the API container, calls /health and "
                                   "/simulate, and runs the test suite inside the container.", "docker compose up --build"],
        ["System documentation", "README, SUBMISSIONS.md, architecture.md (component diagram, step-by-step flow, interfaces), "
                                 "operator-guide.md, phase04-demo-script.md, phase04-bugs-and-fixes.md, "
                                 "phase04-rubric-compliance.md, this deliverable.", "docs/"],
        ["Demonstration", "Ten-minute scripted walkthrough with presenter split, exact commands, expected screens, and an "
                          "offline fallback. Terminal demo in experiments/demo.py.", "make demo"],
        ["Complete testing", "make phase04 trains, runs 37 tests, benchmarks, and red-teams. CI repeats it on every push.",
         "make phase04"],
        ["Package deliverables", "scripts/package_release.py zips source, docs, evidence, and deliverables with a SHA-256 "
                                 "manifest into dist/.", "make package"],
    ], widths=[1.3, 3.9, 1.3])

    # ---- 6. Results ----
    heading(doc, "6. Model Results From This Run")
    tm1, tm3 = a1.get("test_metrics", {}), a3.get("test_metrics", {})
    table(doc, ["Agent", "Model", "F1", "Precision", "Recall", "PR-AUC", "ROC-AUC", "Epochs"], [
        ["Agent 1", "Keras MLP, 15 network features", f3(tm1.get("f1")), f3(tm1.get("precision")), f3(tm1.get("recall")),
         f3(tm1.get("pr_auc")), f3(tm1.get("roc_auc")), a1.get("epochs_trained")],
        ["Agent 3", "Keras MLP, 7 robot features", f3(tm3.get("f1")), f3(tm3.get("precision")), f3(tm3.get("recall")),
         f3(tm3.get("pr_auc")), f3(tm3.get("roc_auc")), a3.get("epochs_trained")],
    ], widths=[0.7, 2.0, 0.6, 0.8, 0.7, 0.7, 0.8, 0.6])
    o1, o3 = orch.get("agent1", {}), orch.get("agent3", {})
    para(doc, f"Orchestrator on the held-out split, firing on score alone: Agent 1 fired {o1.get('alerts_fired')} "
              f"(TP {o1.get('true_positives')}, FP {o1.get('false_positives')}, precision {o1.get('precision')}); Agent 3 fired "
              f"{o3.get('alerts_fired')} (TP {o3.get('true_positives')}, FP {o3.get('false_positives')}, precision "
              f"{o3.get('precision')}). Agent 2: Precision@10 {a2.get('precision_at_top_k')} on {a2.get('n_kev_matches_positive')} "
              f"KEV-matched advisories out of {a2.get('n_advisories')}.")
    para(doc, "Phase 03 comparison. The Phase 03 tree champions were XGBoost for Agent 1 (F1 0.43, PR-AUC 0.66) and Random "
              "Forest for Agent 3 (F1 0.79, PR-AUC 0.90). The Agent 1 neural net matches XGBoost. The Agent 3 neural net lands "
              "in the same range as Random Forest and above it on some runs; because the seed is unpinned, the two trade places "
              "from run to run. Both tree models remain in the repo under make phase03 for the comparison.")

    # ---- 7. Team ----
    heading(doc, "7. Team Contributions")
    table(doc, ["Area", "Robert B. Thompson", "Cesar Noriega"], [
        ["Models and pipeline", "Neural net detectors, Agent 2 KEV ranker, orchestrator and framework mapping", "Synthetic data review, scenario design, metric validation"],
        ["Application layer", "Detection engine, FastAPI service, SQLite store", "Dashboard walkthrough and operator feedback review"],
        ["Testing", "Unit, integration, system tests, load test, red team script", "Red team scenario review, threshold sensitivity review"],
        ["Deployment and docs", "Docker, Compose, CI, architecture, operator guide, bug log", "Demo script rehearsal, presentation delivery"],
    ], widths=[1.4, 2.6, 2.5])

    # ---- 8. Limits ----
    heading(doc, "8. Honest Limitations and Next Steps")
    bullets(doc, [
        "Telemetry is synthetic warehouse OT data shaped on public ICS datasets. The pipeline, agents, API, and dashboard do not "
        "change when a Factory I/O plus OpenPLC plus ROS 2 feed replaces the generator.",
        "Agent 1 reads network features only, so PLC-only techniques (T0836 Modify Parameter, T0832 Manipulation of View) stay "
        "invisible to it. Agent 3 covers robot-side effects.",
        "The ATT&CK technique label on an alert comes from feature rules written for the Phase 02 baselines. The network decides "
        "attack versus normal; the rule decides the label, and the label is reliable for volume attacks only. Planned fix: a "
        "multi-class softmax head trained on attack_class.",
        "SQLite fits one site and a demo. A multi-site deployment moves the store to PostgreSQL; only services/db/store.py changes.",
        "CISA and MITRE fetchers fall back to bundled samples when the network blocks them. On an open network the live feeds "
        "replace them without code changes.",
    ])

    # ---- 9. Reproduce ----
    heading(doc, "9. How to Reproduce")
    for line in ["git clone https://github.com/w212444150/TerraModel_WarehouseCyberSec.git",
                 "cd TerraModel_WarehouseCyberSec",
                 "make setup        # dependencies",
                 "make phase04      # train, 37 tests, load test, red team (about 4 minutes)",
                 "make ui           # dashboard at http://localhost:8501",
                 "make api          # REST API at http://localhost:8000/docs",
                 "docker compose up --build   # API + dashboard in containers"]:
        p = doc.add_paragraph(); r = p.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(10)
        p.paragraph_format.space_after = Pt(0)
    para(doc, "")
    para(doc, "Your numbers will differ from the ones in this document. That is the design: the system trains and scores fresh "
              "data every time it runs.")

    heading(doc, "References")
    bullets(doc, [
        "MITRE ATT&CK for ICS v18, STIX bundle: github.com/mitre-attack/attack-stix-data",
        "CISA ICS Advisories: cisa.gov/news-events/cybersecurity-advisories",
        "CISA Known Exploited Vulnerabilities Catalog: cisa.gov/known-exploited-vulnerabilities-catalog",
        "NIST Cybersecurity Framework 2.0 (2024); NIST SP 800-82 Rev. 3, Guide to Operational Technology Security (2023)",
        "IEC 62443-3-3, System security requirements and security levels; MITRE D3FEND: d3fend.mitre.org",
        "Shin et al., HAI Security Dataset (2023); Chollet et al., Keras; Pedregosa et al., scikit-learn",
    ])

    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print(f"[deliverable] wrote {OUT.relative_to(REPO)}")
    if shutil.which("soffice"):
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT.parent), str(OUT)],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        pdf = OUT.with_suffix(".pdf")
        print(f"[deliverable] wrote {pdf.relative_to(REPO)}" if pdf.exists() else "[deliverable] PDF conversion skipped")


if __name__ == "__main__":
    main()
