# Capstone Submissions - Team TerraModel

Robert B. Thompson and Cesar Noriega.

Single index of every graded capstone deliverable. For a grader this is the fastest path from zero to full picture.

## Phase 01 - Initial Advance (Weeks 1 to 3)

Grade weight: 10% (Project Proposal)

- **Primary**: [docs/phase01-initial-advance.pptx](docs/phase01-initial-advance.pptx) - original 5-slide PowerPoint submission
- Supporting write-up: [docs/phase01-initial-advance.md](docs/phase01-initial-advance.md)

Covers: problem statement (OT blind spots, unknown vulnerabilities, physical safety), the three-agent solution, project scope and technical approach, Weeks 1 to 3 deliverables.

## Phase 02 - Data Pipeline and Exploratory Analysis (Weeks 4 to 6)

Grade weight: 15% (Data Report and Preprocessed Dataset)

- **Primary**: [docs/phase02-data-report.md](docs/phase02-data-report.md)
- Reproducibility: `make data && make baseline && make eda` writes every artifact referenced in the report.

Covers: data acquisition (synthetic OT generator plus live MITRE ATT&CK for ICS plus CISA advisories), preprocessing and feature engineering per agent, 70/15/15 stratified split, exploratory analysis, baseline models (Isolation Forest, rule-based ranker, Mahalanobis distance), privacy and ethics, reproducibility checklist.

## Phase 03 - Trained Model with Evaluation (Weeks 7 to 10)

Grade weight: 15% (Trained Model with Evaluation Report)

- **Primary (upload to Canvas)**: [docs/TerraModel_Phase03_Deliverable.docx](docs/TerraModel_Phase03_Deliverable.docx) - Word format
- **Primary (grading preview)**: [docs/TerraModel_Phase03_Deliverable.pdf](docs/TerraModel_Phase03_Deliverable.pdf) - PDF rendering of the same content
- Supporting: [docs/phase03-model-report.md](docs/phase03-model-report.md) - full model report
- Supporting: [docs/phase03-limitation-fixes.md](docs/phase03-limitation-fixes.md) - how we fixed the four honest limitations
- Reproducibility: `make dl && make test` builds the data, trains both neural nets and the KEV ranker, runs the orchestrator, and runs the suite.

Covers: supervised Agent 1 (XGBoost), Agent 2 (Logistic Regression with real CISA KEV labels), Agent 3 (Random Forest), orchestrator with ATT&CK plus NIST CSF 2.0 plus IEC 62443-3-3 plus NIST SP 800-82 Rev. 3 plus MITRE D3FEND framework mapping, SHAP interpretability, PR curves, confusion matrices, experiment tracking, 16 pytest cases.

Live run evidence: on October 29, 2026, the Google Colab run of this pipeline pulled 1,764 real actively-exploited CVEs from the live CISA KEV feed.

## Phase 04 - Application, Integration, Deployment (Weeks 11 to 13)

Grade weight: final project delivery

- **Primary (upload to Canvas)**: [docs/TerraModel_Phase04_Deliverable.docx](docs/TerraModel_Phase04_Deliverable.docx) - Word format
- **Primary (grading preview)**: [docs/TerraModel_Phase04_Deliverable.pdf](docs/TerraModel_Phase04_Deliverable.pdf)
- Architecture: [docs/architecture.md](docs/architecture.md) - component diagram and the step-by-step input / process / deliver flow
- Operator guide: [docs/operator-guide.md](docs/operator-guide.md)
- Demonstration script: [docs/phase04-demo-script.md](docs/phase04-demo-script.md) - ten-minute walkthrough with exact commands
- Bug log and performance work: [docs/phase04-bugs-and-fixes.md](docs/phase04-bugs-and-fixes.md)
- Rubric map: [docs/phase04-rubric-compliance.md](docs/phase04-rubric-compliance.md)
- Colab notebooks: [notebooks/Capstone_TerraModel.ipynb](notebooks/Capstone_TerraModel.ipynb) (full Phase 04 chain) and [notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb](notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb) (controlled attack scenarios with an interactive testing interface; executed outputs included)
- Reproducibility: `make phase04` trains, runs 37 tests, benchmarks the API, and replays every ATT&CK technique on fresh data. `make ui` opens the dashboard. `docker compose up --build` deploys API plus dashboard.
- Evidence: `reports/phase04/load_test.json`, `reports/phase04/red_team_dryrun.json`, `reports/phase04/red_team_threshold_sweep.png`
- Packaged release: `make package` -> `dist/TerraModel_Phase04_<date>_<commit>.zip` with SHA-256 manifest

Covers: Week 11 (Streamlit UI, FastAPI with 12 endpoints, shared detection engine, SQLite store with operator feedback, modular components), Week 12 (end-to-end integration, unit + integration + system tests, latency optimization with worst p99 121 ms, ten logged bugs with fixes, operator feedback loop), Week 13 (Docker image and Compose, CI that builds and smoke-tests the container, full documentation set, scripted demo, packaged deliverables).

## Repository and verification

- Repository: https://github.com/w212444150/TerraModel_WarehouseCyberSec
- Deep-learning operational path (Capstone): `make dl` trains the Agent 1 and Agent 3 neural nets and the KEV ranker, then runs the orchestrator.
- Random seed: `null` in `config.yaml`, so every run reports fresh numbers. Set an integer to reproduce one run.
- CI: GitHub Actions runs full pipeline + tests on every push to main

## Team

- Robert Thompson (Brandon) - Team Lead
- Cesar Noriega - Co-lead
