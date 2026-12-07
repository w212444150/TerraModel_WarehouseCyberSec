# Phase 04 Rubric Compliance Map (Weeks 11 to 13)

Team TerraModel: Robert B. Thompson and Cesar Noriega.

Each row names the requirement from the course outline, where it is satisfied in the repository, and the command or file a grader runs to confirm it. "Class activities" are covered by the written artifacts listed, since the team worked asynchronously.

## Week 11: Application Development

| Requirement | Implementation | Verify |
|---|---|---|
| User interface implementation | `services/ui/app.py`: Streamlit dashboard with Overview, Live Detection, Alert Feed, Vulnerabilities, How it works tabs; threshold and noise controls; operator feedback form | `make ui` |
| API development | `services/api/main.py`: FastAPI, 12 endpoints (health, models, techniques, score, simulate, alerts list/detail/feedback/status, runs, metrics, vulnerabilities), Pydantic validation, OpenAPI docs | `make api`, open `/docs` |
| Backend system setup | `services/core.py`: single detection engine that loads both Keras nets and the Agent 2 ranker once, scores, jitters, maps to ATT&CK and frameworks; shared by API and UI | `tests/test_api.py::test_health` |
| Database implementation | `services/db/schema.sql`, `services/db/store.py`: SQLite with `runs`, `alerts`, `feedback` tables, indexes, foreign keys, per-run confusion counts, summary aggregates | `tests/test_db.py` (5 tests) |
| Component development | Separate modules for collectors, pipeline, agents, orchestrator mappers, engine, store, API, UI, scripts; each independently testable | `docs/architecture.md` |
| Team development sessions | Division of work recorded in the Phase 04 deliverable, section 7 | `docs/TerraModel_Phase04_Deliverable.docx` |
| Technical consultations | Design decisions and trade-offs recorded in `docs/architecture.md` and the bug log | `docs/phase04-bugs-and-fixes.md` |
| Progress updates | Git history on `main`; README Phase 04 table | `git log --oneline` |

## Week 12: System Integration and Testing

| Requirement | Implementation | Verify |
|---|---|---|
| Integrate all components | Engine -> API -> SQLite -> dashboard; Docker Compose wires API and dashboard on a shared volume; dashboard falls back to in-process engine when no API is configured | `tests/test_e2e.py` |
| Unit testing | `tests/test_pipeline.py`, `tests/test_phase03*.py`, `tests/test_multi_seed.py`, `tests/test_week10.py`, `tests/test_db.py` | `make test` |
| Integration testing | `tests/test_api.py`: 10 tests over the live app with a temporary database (fresh data per call, seed reproducibility, clean-traffic FPR bound, attack detection bound, feedback and status flow, 404 and 422 handling) | `make test` |
| System testing | `tests/test_e2e.py`: every technique for both agents through the API into the database and back; `scripts/red_team_dryrun.py`: replay with threshold sweep; `notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb`: 53-cell controlled-scenario bench (gradual vs sudden DoS, T0855 unauthorized commands, detection delay, threshold sensitivity, reproducibility audit) | `make test`, `make red-team`, Colab |
| Performance optimization | Singleton model load, cached dashboard backend, batch inference, one transaction per run; benchmark p50 65 to 77 ms, worst p99 121 ms against a 1000 ms per-window budget | `make load-test`, `reports/phase04/load_test.json` |
| Bug fixing | Ten items with symptom, root cause, fix, verification, status | `docs/phase04-bugs-and-fixes.md` |
| User testing | Operator feedback loop (true positive / false positive / unsure) persisted and aggregated; demo script includes the operator walkthrough; interactive ipywidgets interface in the Dynamic Attack Simulation notebook lets a tester configure agent, attack type, duration, start and end, intensity, seed, and threshold, then run a new scenario without touching code | Alert Feed tab, `GET /metrics`, notebook Part 4 |
| Troubleshooting sessions / team problem-solving / integration support | Captured as bug log entries 1 to 10 | `docs/phase04-bugs-and-fixes.md` |

## Week 13: Deployment Preparation

| Requirement | Implementation | Verify |
|---|---|---|
| Set up deployment environment | `Dockerfile` (trains during build; roles api / streamlit / test / red-team), `docker-compose.yml` (API + dashboard, health check, shared volume), `.dockerignore`; CI job builds the image, starts the container, hits `/health` and `/simulate`, runs tests inside | `make docker-up`, GitHub Actions |
| Finalize system documentation | README (Phase 04 table, targets, layout, gaps, roadmap), SUBMISSIONS.md, architecture.md with Mermaid diagram and step-by-step agent flow, operator-guide.md, demo script, bug log, this map, Phase 04 deliverable | `docs/` |
| Prepare demonstration | `docs/phase04-demo-script.md`: ten-minute script with exact commands, presenter split, and offline fallback; `experiments/demo.py` for a terminal alert | `make demo` |
| Complete testing | 37 tests, load test, red team dry run, CI on every push including container smoke test | `make phase04` |
| Package deliverables | `scripts/package_release.py` -> `dist/TerraModel_Phase04_<date>_<commit>.zip` with SHA-256 manifest; Word and PDF deliverable in `docs/` | `make package` |
| Prototype demonstrations / final integration checks | Demo script sections 3 to 8; CI green run | `docs/phase04-demo-script.md` |

## Working model and changing data (Brandon's two requirements)

| Requirement | How it is met | Verify |
|---|---|---|
| A working model | `make dl` trains three agents from scratch in about 90 seconds; the API and dashboard score live; 37 tests pass; CI reproduces the whole chain on GitHub's machines | `make phase04` |
| Data changes every test | Training seed unpinned (`config.yaml: seed: null`); every live detection draws new held-out windows and adds nanosecond-seeded gaussian noise; seed stored per run for reproducibility | `tests/test_api.py::test_simulate_returns_fresh_data_each_call` |
