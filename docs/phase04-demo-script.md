# TerraModel Final Demonstration Script

Ten minutes. Two presenters. Every command below runs from the repo root with `PYTHONPATH=.` set (the Makefile does this for you).

## Before the demo (5 minutes, off camera)

```bash
make setup
make dl                  # fresh models, about 90 s
make test                # 37 tests pass
rm -f data/terramodel.db # empty alert store so the audience sees it fill
```

Open two terminals and a browser.

## Minute 0 to 1: the problem (Brandon)

"An automated warehouse runs on PLCs, robot controllers, and industrial protocols that were never designed to be attacked. TerraModel is a three-agent detection system that watches the network, watches the robots, and ranks which vulnerabilities to patch first. Every alert is tagged with a MITRE ATT&CK for ICS technique and the controls from NIST CSF 2.0, IEC 62443, NIST SP 800-82, and MITRE D3FEND."

## Minute 1 to 2: show the models trained live (Cesar)

Terminal 1:

```bash
cat reports/phase03/agent1_dl_metrics.json | head -30
cat reports/phase03/agent3_dl_metrics.json | head -20
```

Say: "These numbers came from the training run five minutes ago. The seed is unpinned, so if we retrain now we get different numbers. That is the proof this trains instead of printing stored results."

## Minute 2 to 3: start the API (Cesar)

Terminal 1:

```bash
make api
```

Browser: `http://localhost:8000/docs`. Show the endpoint list. Call `GET /health`, then `GET /models`.

## Minute 3 to 5: fresh data, live detection over the API (Brandon)

Terminal 2:

```bash
curl -s -X POST localhost:8000/simulate/agent3 -H 'content-type: application/json' \
  -d '{"n": 40, "technique": "T0855"}' | python -m json.tool | head -40
```

Point at `seed`, `n_alerts`, `true_positives`, `false_positives`, `latency_ms`. Run the same command again. The seed changed, the probabilities changed. Say: "Every call draws new held-out windows and adds fresh sensor noise. No two detections ever score the same data."

Then clean traffic:

```bash
curl -s -X POST localhost:8000/simulate/agent3 -H 'content-type: application/json' \
  -d '{"n": 40, "technique": "normal"}' | python -c "import sys,json;d=json.load(sys.stdin);print('alerts on clean traffic:',d['n_alerts'],'of',d['n_windows'])"
```

## Minute 5 to 7: the operator dashboard (Cesar)

Terminal 2:

```bash
TERRAMODEL_API=http://localhost:8000 make ui
```

Browser: `http://localhost:8501`.

1. Overview tab: live precision and recall are filling from the API calls we made a minute ago.
2. Live Detection tab: Agent 1, scenario T0814 (Denial of Service), 40 windows, Run detection. Show the probability trace spiking, the first alert, and the four framework columns. Say: "This is the alert a warehouse SOC would receive: technique, confidence, and the exact IEC 62443 and D3FEND controls to apply."
3. Alert Feed tab: pick the top alert, verdict true positive, Submit. Status moves to acknowledged. Say: "Operator feedback persists in SQLite and is the label source for the next retraining."
4. Vulnerabilities tab: Agent 2's top ten, Precision@10 = 1.0 against the CISA KEV catalog.

## Minute 7 to 8: red team dry run (Brandon)

Terminal 1 (stop the API with Ctrl-C first, or use a third terminal):

```bash
make red-team
```

Read the console: per-technique detection rate, windows to first alert, false-positive rate on clean traffic, best threshold. Open `reports/phase04/red_team_threshold_sweep.png`. Say: "Agent 3 catches 70 to 80 percent of robot-side attacks within the first window. Agent 1 is honest about what network data cannot see."

## Optional, if time allows: controlled attack bench (Cesar)

Open `notebooks/TerraModel_Dynamic_Attack_Simulation.ipynb` in Colab (outputs are saved, so no run is needed on stage). Scroll to Part 4, set Agent 1, sudden DoS, intensity high, press RUN SIMULATION. Say: "The API and dashboard test the detectors on random held-out windows. This bench lets a tester choose exactly when an attack starts, how hard it hits, and what threshold the detector uses, and reports precision, recall, false-positive rate, miss rate, and detection delay."

## Minute 8 to 9: testing and deployment (Cesar)

```bash
make test                # 37 unit, integration, and system tests
make load-test           # worst p99 about 120 ms against a 1000 ms budget
```

Show `.github/workflows/ci.yml` and the green run on GitHub: train, test, benchmark, red team, Docker build, container smoke test. Show `docker-compose.yml`: `docker compose up --build` gives API plus dashboard with a shared database.

## Minute 9 to 10: honest limits and next steps (Brandon)

- Agent 1 reads network traffic only; PLC-only techniques stay invisible to it. Agent 3 covers them.
- The ATT&CK technique tag comes from feature rules; a multi-class head is the next model change.
- Telemetry is synthetic warehouse OT data. The pipeline is built so a Factory I/O plus OpenPLC plus ROS 2 feed drops in without code changes to the agents.

"Everything you saw is in the repo, runs with `make phase04`, and produces different numbers every time because the system trains and scores real data on every run."

## Fallback if the network is down

Everything above runs offline. CISA and MITRE fetchers fall back to bundled samples automatically and print that they did so.
