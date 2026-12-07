# Phase 04 Bug Log and Fixes

Team TerraModel: Robert B. Thompson and Cesar Noriega. Weeks 11 to 13.

Every item below surfaced while integrating and testing the application layer. Each one lists how I found it, what I changed, and how I confirmed the fix. Open items are marked.

| # | Found during | Symptom | Root cause | Fix | Verified by | Status |
|---|---|---|---|---|---|---|
| 1 | Week 11 API smoke test | `POST /simulate/agent1` crashed with `TypeError: Invalid value ... for dtype 'int64'` | Jittered windows are floats; the held-out frame stores `pkt_count`, `unique_src_ips`, `unique_dst_ips` as int64, and pandas refuses the lossy assignment | `services/core.py` casts the feature columns to float64 before writing the jittered values back | `tests/test_api.py::test_simulate_returns_fresh_data_each_call` | Fixed |
| 2 | Week 11 API smoke test | Jitter pushed protocol fractions above 1 and counts below 0 | Gaussian noise has no bounds | Clip `frac_*` and `*_frac` to [0, 1]; floor counts and sizes at 0 | Inspection of `windows` in simulate response | Fixed |
| 3 | Week 12 red team dry run | Agent 3 detects T0859 / T0863 / T0866 windows at 72 to 82 percent, but the alert is tagged with a different technique id | `attack_mapper.py` chooses the technique from feature rules written for the Phase 02 baselines. The neural net decides attack versus normal; the rule decides the label. The rules fire correctly for volume attacks (T0814 on Agent 1 tagged correctly 100 percent of the time) and poorly for the rest | Documented in the operator guide and the dashboard. Planned fix: replace the binary head with a multi-class softmax head trained on `attack_class`, so the network predicts the technique directly | `reports/phase04/red_team_dryrun.json`, field `correct_technique_share` | Open, honest limitation |
| 4 | Week 12 red team dry run | Pooled threshold sweep reports F1 near 0.9 while per-scenario detection rates sit at 0.3 to 0.8 | The sweep pools four attack scenarios against one clean scenario, so 80 percent of pooled windows are attacks and F1 inflates | Added `positive_share` and a `caveat` field to the sweep output and printed the share on the console | Re-ran `make red-team`; JSON carries the caveat | Fixed (reporting) |
| 5 | Week 12 system test | Model fires on a window but no attack rule matches, so the alert had an empty mapping list and the dashboard's "first alert" panel threw an index error | Rule set does not cover every pattern the net learns | `Engine.score()` emits an `UNMAPPED` technique with a link to the ICS matrix when no rule matches, so every alert carries a mapping | `tests/test_e2e.py` asserts every alert has a technique id | Fixed |
| 6 | Week 11 dashboard | Dashboard loaded the engine on every Streamlit rerun (2 to 3 seconds per click) | Keras model reload per script execution | `@st.cache_resource` on the backend, plus the process-wide `get_engine()` singleton | Click latency now 200 to 300 ms per detection on 40 windows | Fixed |
| 7 | Week 12 load test | p99 for 50-window batches reached 164 ms | Expected: first Keras `predict` per batch shape compiles a new graph; subsequent calls are fast | No change needed; recorded against a 1000 ms budget for a 1-second window | `reports/phase04/load_test.json`, `within_budget: true` | Closed, within budget |
| 8 | Week 11 database | Two processes (API and dashboard) writing the same SQLite file risked `database is locked` | Default SQLite timeout is 5 s and foreign keys were off | 10 s connect timeout, `PRAGMA foreign_keys = ON`, short per-call connections | `tests/test_db.py`, docker-compose shared volume | Fixed |
| 9 | Week 13 CI | Sandbox has no Docker daemon, so the image build could not be verified locally | Environment limit | Added a `docker` job to GitHub Actions that builds the image, starts the API container, hits `/health` and `/simulate`, and runs the test suite inside the container | GitHub Actions run on push | Fixed |
| 10 | Week 11 engine | Agent 1 recall on fresh data is 8 to 52 percent depending on technique | Known Phase 03 limitation: T0863 and T0859 barely move network statistics; Agent 1 reads only network features | Documented. Agent 3 covers those techniques at 72 to 82 percent. Next step is PLC feature fusion without label leakage | `reports/phase04/red_team_dryrun.json` | Open, honest limitation |

## Performance optimization summary (Week 12)

| Optimization | Before | After |
|---|---|---|
| Model loading | per request / per rerun | once per process (`get_engine()` singleton, `st.cache_resource`) |
| Scaler | re-fit risk | saved `StandardScaler` bundle loaded with the model |
| Batch inference | one `predict` per window | one `predict` per request (50 windows in 77 ms p50) |
| SQLite writes | one commit per alert | one transaction per run, `executemany` for alerts |
| Dashboard | model reload on every click | cached backend, 200 to 300 ms per 40-window detection |

Benchmark: `make load-test`. Worst p99 across both agents and all request shapes: 121 ms on the Dec 7 run (164 ms on an earlier run), inside the 1000 ms per-window budget.
