# TerraModel System Architecture

Team TerraModel: Robert B. Thompson and Cesar Noriega. Applied AI and Robotics Capstone, Houston Community College, Fall 2026.

This document describes how the Phase 04 system is put together: every component, what it reads, what it writes, and how the pieces talk to each other.

## Component diagram

```mermaid
flowchart LR
    subgraph Data["Data layer"]
        GEN["collectors/generate_synthetic_realistic.py<br/>synthetic warehouse OT telemetry<br/>PLC 10 Hz, robots 20 Hz, network 1 Hz"]
        ATTCK["collectors/fetch_attack.py<br/>MITRE ATT&CK for ICS v18 (STIX)"]
        CISA["collectors/fetch_cisa.py + fetch_kev.py<br/>CISA ICS advisories + KEV catalog"]
        PIPE["pipeline/clean.py -> features.py -> split.py<br/>70 / 15 / 15 stratified split"]
    end

    subgraph Models["Model layer (make dl)"]
        A1["Agent 1<br/>Keras MLP, 15 network features<br/>models/agent1_dl.keras"]
        A3["Agent 3<br/>Keras MLP, 7 robot features<br/>models/agent3_dl.keras"]
        A2["Agent 2<br/>Logistic ranker, CISA KEV label<br/>models/agent2_logistic_kev.joblib"]
    end

    subgraph App["Application layer (Phase 04)"]
        CORE["services/core.py<br/>Engine: load once, score, jitter, map"]
        MAP["agents/orchestrator<br/>attack_mapper + framework_mapper"]
        DB[("services/db<br/>SQLite: runs, alerts, feedback")]
        API["services/api/main.py<br/>FastAPI :8000"]
        UI["services/ui/app.py<br/>Streamlit :8501"]
    end

    GEN --> PIPE
    ATTCK --> MAP
    CISA --> A2
    PIPE --> A1 & A3
    A1 & A3 & A2 --> CORE
    CORE --> MAP
    CORE <--> DB
    CORE --> API
    API --> UI
    CORE -. in-process fallback .-> UI
    OP(["Operator"]) <--> UI
    EXT(["SIEM / scripts"]) <--> API
```

## Step by step: how the agents run

1. **Input.** Each second, the warehouse network produces one flow summary window (packet counts, mean and std packet size, inter-arrival time, unique source and destination IPs, protocol fractions for Modbus TCP, EtherNet/IP, PROFINET, HTTP, other). Each robot produces command windows (mean, max, and std deviation between commanded and actual joint position, torque variance, timing jitter, share of commands from a non-primary source, command entropy). In Phase 04 these windows come from the synthetic generator through the held-out test split, with fresh gaussian jitter added on every request so no two scores see identical data.
2. **Feature engineering.** `pipeline/features.py` adds derived features (protocol entropy, size coefficient of variation, source to destination ratio, packet-count deviation from a rolling mean). `services/core.py` applies the saved `StandardScaler` so inference matches training exactly.
3. **Scoring.** Agent 1 and Agent 3 are Keras networks (Dense 64, Dropout 0.3, Dense 32, Dropout 0.2, Dense 1 sigmoid) trained with class weighting and early stopping on validation loss. Each window gets an attack probability in [0, 1].
4. **Decision.** A probability at or above the alert threshold (default 0.50, adjustable per request and on the dashboard) raises an alert.
5. **Attribution.** `attack_mapper.py` applies feature rules to tag the window with a MITRE ATT&CK for ICS technique (T0814 Denial of Service, T0855 Unauthorized Command Message, T0836 Modify Parameter, T0866 Exploitation of Remote Services, and others). `framework_mapper.py` attaches the matching controls from NIST CSF 2.0, IEC 62443-3-3, NIST SP 800-82 Rev. 3, and MITRE D3FEND.
6. **Persistence.** `services/db/store.py` writes one `runs` row (with TP, FP, FN, TN when ground truth is known, plus seed, jitter, threshold, latency) and one `alerts` row per fired window with the full framework mapping and the scored feature vector.
7. **Delivery.** The FastAPI service returns the scored windows and alert details as JSON. The Streamlit dashboard shows live probability traces, the alert feed, framework controls, Agent 2's vulnerability ranking, and a feedback form.
8. **Feedback loop.** Operators mark alerts true positive, false positive, or unsure. Verdicts persist in `feedback` and move the alert to `acknowledged`. Aggregates surface on `/metrics` and the Overview tab.

Agent 2 runs on a different cadence. It ranks CISA ICS advisories offline during `make dl`, using the CISA Known Exploited Vulnerabilities catalog as an external label, and the API serves the top-k ranking from `/vulnerabilities/top`.

## Interfaces

| Interface | Path | Purpose |
|---|---|---|
| REST | `GET /health` | liveness, loaded models |
| REST | `GET /models` | feature lists, architecture, last training metrics |
| REST | `POST /score/{agent}` | score caller-supplied windows |
| REST | `POST /simulate/{agent}` | draw fresh jittered held-out windows, score, persist |
| REST | `GET /alerts`, `GET /alerts/{id}` | alert feed and detail with framework controls |
| REST | `POST /alerts/{id}/feedback`, `PATCH /alerts/{id}/status` | operator loop |
| REST | `GET /runs`, `GET /metrics` | run history, live TP/FP/FN/TN aggregates |
| REST | `GET /vulnerabilities/top` | Agent 2 ranking |
| UI | Streamlit tabs | Overview, Live Detection, Alert Feed, Vulnerabilities, How it works |
| DB | `data/terramodel.db` | SQLite, schema in `services/db/schema.sql` |

## Data flow guarantees

- **Fresh data every request.** `Engine.simulate_windows()` seeds from `time.time_ns()` unless a seed is passed, and adds gaussian noise scaled to each feature's std. The seed is stored with the run so any result is reproducible on demand.
- **Held-out only.** Live scoring draws from the test split, which the networks never saw in training.
- **Honest alerting.** Alerts fire on model score alone. Ground truth is used only to label the outcome afterwards.
- **Unpinned training seed.** `config.yaml` sets `seed: null`, so each `make dl` retrains with new randomness and reports new numbers.

## Deployment

- `Dockerfile` builds one image that trains the models during the build and can start as `api`, `streamlit`, `test`, or `red-team`.
- `docker-compose.yml` runs the API and dashboard with a shared SQLite volume; the dashboard waits for the API health check.
- GitHub Actions (`.github/workflows/ci.yml`) trains, tests, benchmarks, red-teams, builds the image, and smoke-tests the container on every push.

## Repository layout (Phase 04 additions in bold)

```
TerraModel_WarehouseCyberSec/
  agents/                 Agent 1 / 2 / 3 training code, orchestrator mappers, dl_common.py
  collectors/             synthetic generator, ATT&CK / CISA / KEV fetchers, HAI loader
  pipeline/               clean, features, split
  **services/core.py**        detection engine (shared by API and UI)
  **services/db/**            SQLite schema + store
  **services/api/**           FastAPI service
  **services/ui/**            Streamlit dashboard
  **scripts/**                load_test.py, red_team_dryrun.py, package_release.py
  experiments/            demo.py, live_eval.py, multi_seed_eval.py, ensemble.py, tracker.py
  tests/                  unit (pipeline, db), integration (api), system (e2e)
  **Dockerfile, docker-compose.yml, docker/entrypoint.sh**
  docs/                   phase reports, this file, operator guide, demo script, bug log
```
