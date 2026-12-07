# TerraModel - Cybersecurity in AI-Powered Warehouse Automation

Team TerraModel: **Robert B. Thompson** (Co-lead), **Cesar Noriega** (Co-lead). Applied AI and Robotics AAS, Houston Community College, Fall 2026. Applied AI and Robotics Capstone.

Multi-agent AI system for detecting cyber threats against robots, PLCs, and industrial sensors in an automated warehouse environment. Three detection agents feed an orchestrator that tags findings with real MITRE ATT&CK for ICS technique IDs and defensive controls from NIST CSF 2.0, IEC 62443, NIST SP 800-82 Rev. 3, and MITRE D3FEND.

## For graders and reviewers

Start here. Each row below links to the full submission for one phase.

| Phase | Weeks | Primary Deliverable | Supporting Documents |
|---|---|---|---|
| Phase 01 | 1-3 | [Initial Advance (slide deck)](docs/phase01-initial-advance.pptx) | [Phase 01 markdown](docs/phase01-initial-advance.md) |
| Phase 02 | 4-6 | [Phase 02 Data Report](docs/phase02-data-report.md) | - |
| Phase 03 | 7-10 | **[Phase 03 Deliverable (Word)](docs/TerraModel_Phase03_Deliverable.docx)** or [PDF](docs/TerraModel_Phase03_Deliverable.pdf) | [Model Report](docs/phase03-model-report.md), [Limitation Fixes](docs/phase03-limitation-fixes.md) |
| Phase 04 | 11-13 | **[Phase 04 Deliverable (Word)](docs/TerraModel_Phase04_Deliverable.docx)** or [PDF](docs/TerraModel_Phase04_Deliverable.pdf) | [Architecture](docs/architecture.md), [Operator Guide](docs/operator-guide.md), [Demo Script](docs/phase04-demo-script.md), [Bug Log](docs/phase04-bugs-and-fixes.md), [Rubric Map](docs/phase04-rubric-compliance.md), [Final presentation (PowerPoint)](docs/presentation/TerraModel_Final_Presentation.pptx), [Final presentation (PDF)](docs/presentation/TerraModel_Final_Presentation.pdf) |

### Run everything (Phase 04, about 4 minutes on a laptop)

```bash
git clone https://github.com/w212444150/TerraModel_WarehouseCyberSec.git
cd TerraModel_WarehouseCyberSec
make setup      # install dependencies (TensorFlow, FastAPI, Streamlit)
make phase04    # train both neural nets + KEV ranker, 37 tests, load test, red team dry run
make ui         # operator dashboard at http://localhost:8501
make api        # REST API at http://localhost:8000/docs (optional, dashboard works without it)
```

Docker: `docker compose up --build` starts the API and the dashboard with a shared SQLite volume.

The seed in `config.yaml` is `null`, so every run draws fresh randomness. Data, splits, and network weights change each cycle, and the reported numbers move with them. Nothing is cached or pinned to a lucky run. Rerun `make dl` twice and the metrics differ, which is the honest signal that the pipeline actually trains instead of printing stored numbers.

Google Colab (recommended for graders): open [`notebooks/Capstone_TerraModel.ipynb`](notebooks/Capstone_TerraModel.ipynb) and run all. For operator-configured attack scenarios with an interactive interface, open [`notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb`](notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb). The live CISA KEV catalog returns 1,700+ real entries on Colab.

## Phase 04 application layer (Weeks 11-13)

| Week | Requirement | Where it lives | Proof |
|---|---|---|---|
| 11 | User interface | `services/ui/app.py` (Streamlit: Overview, Live Detection, Alert Feed, Vulnerabilities, How it works) | `make ui` |
| 11 | API | `services/api/main.py` (FastAPI, 12 endpoints, OpenAPI docs at `/docs`) | `make api` |
| 11 | Backend | `services/core.py` (one engine loads the models once; API and UI share it) | `tests/test_api.py` |
| 11 | Database | `services/db/schema.sql` + `store.py` (SQLite: runs, alerts, feedback) | `tests/test_db.py` |
| 11 | Components | agents, orchestrator mappers, engine, store, API, UI as separate modules | `docs/architecture.md` |
| 12 | Integration | engine -> API -> SQLite -> dashboard, Docker Compose wiring | `tests/test_e2e.py` |
| 12 | System testing (controlled scenarios) | Dynamic Attack Simulation and Evaluation Module: gradual and sudden DoS against Agent 1, T0855 unauthorized commands against Agent 3, with precision, recall, F1, FPR, miss rate, detection delay, threshold sweeps | `notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb` |
| 12 | Unit / integration / system tests | 37 pytest cases across `tests/` | `make test` |
| 12 | Performance | singleton model load, batch inference, one transaction per run; worst p99 121 ms vs 1000 ms budget (Dec 7 run) | `make load-test` |
| 12 | Bug fixing | 10 logged items with root cause, fix, verification | `docs/phase04-bugs-and-fixes.md` |
| 12 | User testing | operator feedback loop on the dashboard, verdicts persisted; interactive attack bench in `notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb` (operator sets agent, attack type, timing, intensity, seed, threshold) | Alert Feed tab, Colab |
| 13 | Deployment environment | `Dockerfile`, `docker-compose.yml`, GitHub Actions builds and smoke-tests the image | `.github/workflows/ci.yml` |
| 13 | Documentation | architecture, operator guide, demo script, bug log, rubric map, this README | `docs/` |
| 13 | Demonstration | scripted 10-minute walkthrough plus `make red-team` evidence | `docs/phase04-demo-script.md` |
| 13 | Complete testing | CI runs train, test, benchmark, red team, Docker build on every push | GitHub Actions |
| 13 | Package deliverables | `make package` -> `dist/TerraModel_Phase04_<date>_<commit>.zip` with SHA-256 manifest | `scripts/package_release.py` |

**Live data guarantee.** `POST /simulate/{agent}` and the dashboard's Run detection button draw held-out windows the networks never trained on, add gaussian sensor noise seeded from the nanosecond clock, score them, and store the run with its seed. Two requests never score the same data; pass a `seed` to reproduce one. Training itself is unpinned (`seed: null`), so `make dl` gives new models and new metrics every run.

## Honest scope statement

This repository is an **academic research baseline**, not a production security product. It uses **synthetic warehouse OT telemetry** generated in pure Python because the Factory I/O + OpenPLC + ROS 2 stack from the proposal is not yet set up. The synthetic data is shaped to mirror real OT telemetry so the preprocessing, feature engineering, and model code transfers directly when a real simulation feeds the pipeline.

All metrics below come from actually running the code in this repo. No hand-waved numbers.

## What the system does

| Agent | Job | Operational model (now) | Phase 02 baseline (kept for reference) |
|---|---|---|---|
| Agent 1 | Detect anomalies in OT network traffic | Keras neural net on 15 network-window features | Isolation Forest |
| Agent 2 | Rank unpatched ICS vulnerabilities to fix | Logistic ranker with CISA KEV external label | Rule-based CVSS + exposure + age |
| Agent 3 | Detect spoofed commands and robot deviations | Keras neural net on 7 robot features | Mahalanobis distance threshold |
| Orchestrator | Correlate agent outputs; tag with ATT&CK for ICS | Loads both neural nets + the KEV ranker, fires on score, counts false positives | Rule-based mapping to T0836, T0855, T0832, T0814, T0859, T0866, T0863 |

The operational path is deep learning (`make dl`). The tree and statistical models (XGBoost, Random Forest, Isolation Forest, Mahalanobis) stay in the repo under `make phase03` for the Capstone comparison in two weeks.

## Deep-learning results (one representative cycle; your run will differ)

The seed is unpinned, so these numbers move every run. The point is not a headline score, it is an honest detector. The figures below are one cycle, not a fixed claim.

| Agent | Model | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| Agent 1 | Keras MLP on network features | ~0.40 | ~0.70 | ~0.30 | ~0.67 |
| Agent 3 | Keras MLP on robot-integrity features | ~0.75 | ~0.79 | ~0.73 | ~0.85 |
| Agent 2 | Logistic ranker, CISA KEV external label | Precision@10 reported on real KEV labels; CV ROC-AUC well below 1.0 (not tautological) |

Agent 1 recall is capped on purpose. Attacks that only touch the PLC (T0836 Modify Parameter, T0832 Manipulation of View) leave network traffic normal, so a network detector cannot see them. That is a real limitation, reported rather than hidden. The orchestrator fires on the model score alone and counts false positives, so [`reports/phase03/consolidated_alerts.json`](reports/phase03/consolidated_alerts.json) shows true precision instead of a pre-filtered success story.

Metrics JSON: [`reports/phase03/agent1_dl_metrics.json`](reports/phase03/agent1_dl_metrics.json), [`reports/phase03/agent3_dl_metrics.json`](reports/phase03/agent3_dl_metrics.json), [`reports/phase03/agent2_kev_metrics.json`](reports/phase03/agent2_kev_metrics.json)

## Make targets

```bash
make setup       # install dependencies
make dl          # train: data + both neural nets + KEV ranker + orchestrator (about 90 s)
make test        # 37 pytest cases: unit, integration, system
make api         # FastAPI on :8000
make ui          # Streamlit dashboard on :8501
make load-test   # latency / throughput benchmark -> reports/phase04/load_test.json
make red-team    # replay every ATT&CK technique on fresh data -> reports/phase04/
make phase04     # dl + test + load-test + red-team
make demo        # terminal demo of one live alert
make docker-up   # docker compose up --build (API + dashboard)
make package     # zip the deliverable set into dist/
make phase03     # tree/statistical models kept for comparison
make multi-seed  # variance report across seeds (tree models)
```

`make dl` runs in about 90 seconds on a laptop. Because the seed is unpinned, two runs give different numbers on purpose.

## Dataset generated by the pipeline

| Stream | Rows | Rate | File |
|---|---|---|---|
| PLC telemetry (conveyor speed registers) | 192,000 | 10 Hz | `data/raw/plc_telemetry.parquet` |
| Robot joint states (commanded vs actual, torque) | 1,728,000 | 20 Hz | `data/raw/robot_states.parquet` |
| Network flow summaries (1-second windows) | 4,800 | 1 Hz | `data/raw/network_flows.parquet` |
| **Total labeled rows** | **1,924,800** | | |

- 8 scenarios (4 normal, 4 attack) at 10 minutes per scenario.
- Attack scenarios inject one of 7 MITRE ATT&CK for ICS techniques each.
- Train / val / test split: 70 / 15 / 15, stratified by `attack_class`, unpinned seed (fresh split each run).

## Real threat data integrated

- **MITRE ATT&CK for ICS v18** - downloaded live from `github.com/mitre-attack/attack-stix-data`. All 7 target techniques resolve. (`data/threat/attack/techniques_lookup.json`)
- **CISA ICS Advisories** - live fetch from `cisa.gov` with a bundled 25-advisory fallback. 2024-2025 advisories across Siemens, Rockwell, Schneider, ABB, Mitsubishi, FANUC, Omron, and others. (`data/threat/cisa/advisories_flat.csv`)

## Project layout

```
TerraModel_WarehouseCyberSec/
  README.md, SUBMISSIONS.md                 # start here
  Makefile                                  # every target listed above
  config.yaml                               # paths and the (unpinned) seed
  requirements.txt                          # TensorFlow, scikit-learn, FastAPI, Streamlit, pytest
  Dockerfile, docker-compose.yml, docker/   # deployment
  .github/workflows/ci.yml                  # train, test, benchmark, red team, Docker build
  collectors/                               # synthetic generator, ATT&CK / CISA / KEV fetchers, HAI loader
  pipeline/                                 # clean, features, split
  agents/
    dl_common.py                            # shared Keras MLP, class weights, evaluation
    agent1_anomaly/dl_detector.py           # Agent 1 neural net (network features)
    agent3_integrity/dl_detector.py         # Agent 3 neural net (robot features)
    agent2_assessment/phase03_kev.py        # Agent 2 ranker with CISA KEV labels
    orchestrator/                           # attack_mapper, framework_mapper, phase03_pipeline, ensemble
    */baseline.py, */phase03_*.py           # Phase 02 / 03 models kept for comparison
  services/
    core.py                                 # detection engine (load once, score, jitter, map)
    db/schema.sql, db/store.py              # SQLite alert store
    api/main.py                             # FastAPI service
    ui/app.py                               # Streamlit dashboard
  scripts/                                  # load_test, red_team_dryrun, package_release
  experiments/                              # demo, live_eval, multi_seed_eval, tracker
  tests/                                    # test_pipeline, test_phase03*, test_db, test_api, test_e2e
  notebooks/Capstone_TerraModel.ipynb       # Colab runner: train, test, API, dashboard
  notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb  # Colab: controlled attack bench with interactive UI
  docs/                                     # phase reports, architecture, operator guide, demo script, bug log
  data/, models/, reports/                  # generated by make dl / make phase04
```

## Cybersecurity framework mapping (Phase 03)

Every detected ATT&CK for ICS technique is enriched with controls from four defensive frameworks. Code: [`agents/orchestrator/framework_mapper.py`](agents/orchestrator/framework_mapper.py).

- **NIST Cybersecurity Framework 2.0** - functions and subcategories (DE.CM-01, PR.AA-01, etc.)
- **IEC 62443-3-3** - System Security Requirements for industrial automation and control systems
- **NIST SP 800-82 Rev. 3** - Guide to Operational Technology Security control sections
- **MITRE D3FEND** - Defensive countermeasure IDs (D3-NTA, D3-MFA, D3-PCSV, etc.)

Every entry in [`reports/phase03/consolidated_alerts.json`](reports/phase03/consolidated_alerts.json) carries the full framework mapping so a warehouse security team can trace alerts to the standards their audits recognize.

## MITRE ATT&CK for ICS techniques covered

| ID | Name | Primary Detector |
|---|---|---|
| T0836 | Modify Parameter | Agent 1 + Agent 3 |
| T0855 | Unauthorized Command Message | Agent 1 + Agent 3 |
| T0832 | Manipulation of View | Agent 3 |
| T0814 | Denial of Service | Agent 1 |
| T0859 | Valid Accounts | Agent 2 (static) |
| T0866 | Exploitation of Remote Services | Agent 1 + Agent 2 |
| T0863 | User Execution | Agent 2 + Agent 3 |

## What is NOT yet in this repo (honest gaps)

- No Factory I/O, OpenPLC, or ROS 2 feed. The synthetic generator stands in; the agents, API, and dashboard do not change when a real feed arrives.
- Agent 1 reads network features only, so PLC-only techniques (T0836, T0832) stay invisible to it. Agent 3 covers them.
- The ATT&CK technique tag on an alert comes from feature rules, not from the network. A multi-class head is the planned fix (bug log item 3).
- Agent 2 uses the bundled 25-advisory and 20-entry KEV samples when cisa.gov is unreachable; on an open network the live feeds replace them.
- SQLite is the right store for a single-site deployment and a demo; a multi-site deployment would move to PostgreSQL. The store module is the only file that would change.

## Privacy and ethics

- No PII at any stage. All data is synthetic or public.
- No live attack code outside this repository. Attack traffic stays bounded to the generator.
- Every ATT&CK mapping cites MITRE directly via its real STIX bundle. No invented techniques.
- Academic research only, not production security.

## Roadmap

Done (Phase 01-04):
- Synthetic warehouse OT generator, live MITRE ATT&CK for ICS and CISA threat data, 70/15/15 pipeline.
- Keras neural nets for Agent 1 and Agent 3, KEV-labelled Agent 2 ranker, orchestrator with four-framework mapping.
- Unpinned training seed and fresh jittered data on every live detection.
- FastAPI service, SQLite alert store with operator feedback, Streamlit dashboard.
- 37 tests, load test, red team dry run, Docker image and Compose, CI with container smoke test.

Next (after the Capstone):
- Multi-class softmax head so the network predicts the ATT&CK technique directly.
- PLC feature fusion for Agent 1 without label leakage; sequence models (LSTM / autoencoder) on raw telemetry.
- Replace the generator with a Factory I/O + OpenPLC + ROS 2 feed; move the store to PostgreSQL for multi-site use.

## Contact

- Robert B. Thompson - Co-lead
- Cesar Noriega - Co-lead

License: Academic use. See `LICENSE` for details.
