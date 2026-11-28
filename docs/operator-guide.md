# TerraModel Operator Guide

For the warehouse security operator or instructor running the system. No machine learning background needed.

## 1. Start the system

Option A, one laptop, no Docker:

```bash
git clone https://github.com/w212444150/TerraModel_WarehouseCyberSec.git
cd TerraModel_WarehouseCyberSec
make setup        # installs Python dependencies (TensorFlow included)
make dl           # trains the three agents, about 90 seconds on a laptop
make ui           # opens the dashboard at http://localhost:8501
```

Option B, API plus dashboard in Docker:

```bash
docker compose up --build
# API docs:  http://localhost:8000/docs
# Dashboard: http://localhost:8501
```

Option C, API only (for scripts or a SIEM):

```bash
make api          # http://localhost:8000/docs
```

## 2. Read the dashboard

**Overview tab.** Two cards, one per detector. "Train F1" and "Train PR-AUC" come from the last `make dl`. "Live precision" and "Live recall" come from every detection run stored in the database since the system started. Below the cards: total and open alerts, operator verdict counts, and a bar chart of alerts by MITRE ATT&CK technique.

**Live Detection tab.** Pick an agent, a scenario (a specific ATT&CK technique, clean traffic, or a mix), and a number of windows. Press Run detection. The system draws new held-out windows, adds fresh sensor noise, scores them, and shows: windows scored, alerts raised, true and false positives, latency, the probability trace, the first alert with its ATT&CK technique and the four framework control lists, and the full scored table. Every press is new data; the seed is shown so a run is repeatable on request.

**Alert Feed tab.** Every alert in the database, newest first, with filters for agent and status. Pick an alert id, choose a verdict (true positive, false positive, unsure), add a note, Submit. The alert moves to acknowledged. Expand "Alert detail" to see the NIST CSF 2.0, IEC 62443-3-3, NIST SP 800-82 Rev. 3, and MITRE D3FEND controls attached to that alert.

**Vulnerabilities tab.** Agent 2's ranking of CISA ICS advisories most likely to be actively exploited against warehouse assets, with the Precision@10 score against the CISA Known Exploited Vulnerabilities catalog.

**Sidebar.** Alert threshold (lower catches more attacks and raises more false alarms; the red-team sweep in `reports/phase04/red_team_threshold_sweep.png` shows the trade-off), sensor noise level, and your operator name for the feedback log.

## 3. What an alert means

| Field | Meaning |
|---|---|
| probability | the network's confidence the window is an attack, 0 to 1 |
| technique_id | MITRE ATT&CK for ICS technique the rule mapper assigned |
| ground_truth | the injected scenario label (known because this is a test bed) |
| true positive | whether the alert matched the ground truth |
| NIST CSF 2.0 | which detect, protect, or respond subcategory this alert supports |
| IEC 62443-3-3 | the system requirement (SR) the control satisfies |
| NIST SP 800-82r3 | the OT security guide section to read |
| MITRE D3FEND | the defensive countermeasure id |

## 4. Triage routine

1. Open the Alert Feed, filter status = open.
2. Sort by probability. Anything above 0.9 first.
3. Read the technique. T0814 (Denial of Service) on Agent 1 means the network is being flooded; check switch port counters. T0855 (Unauthorized Command Message) on Agent 3 means commands reached a robot from a source other than the primary controller; isolate the robot's network segment.
4. Apply the listed IEC 62443 and D3FEND controls.
5. Record the verdict. Verdicts feed the next retraining cycle.

## 5. Known limits

- Agent 1 reads network traffic only. Attacks that touch only the PLC (T0836 Modify Parameter, T0832 Manipulation of View) do not change network statistics, so Agent 1 cannot see them. Agent 3 and PLC-side monitoring cover that gap.
- The ATT&CK rule mapper tags the technique from feature patterns. The neural net decides whether a window is an attack; the rule decides which technique label to attach. The label is right for traffic-volume attacks and less reliable for the others. See `docs/phase04-bugs-and-fixes.md`, item 3.
- All telemetry is synthetic warehouse OT data shaped on public ICS datasets. Numbers are evidence of detector behavior, not a production guarantee.

## 6. Reset or inspect the database

```bash
sqlite3 data/terramodel.db "SELECT agent, COUNT(*) FROM alerts GROUP BY agent;"
rm data/terramodel.db      # the API recreates an empty store on next start
```

Set `TERRAMODEL_DB=/path/to/file.db` to point the API and dashboard at another file.
