# TerraModel Warehouse Cybersecurity - Make targets
# Team TerraModel: Robert B. Thompson, Cesar Noriega
.PHONY: setup fetch data baseline eda clean-all test all phase03 \
        dl-data dl-agents dl demo \
        api ui load-test red-team phase04 docker-build docker-up package

PYTHON ?= python3
PYRUN ?= PYTHONPATH=. $(PYTHON)

setup:
	$(PYTHON) -m pip install -r requirements.txt

fetch:
	$(PYTHON) collectors/fetch_attack.py
	$(PYTHON) collectors/fetch_cisa.py

generate:
	$(PYTHON) collectors/generate_synthetic.py

data: fetch generate
	$(PYTHON) pipeline/clean.py
	$(PYTHON) pipeline/features.py
	$(PYTHON) pipeline/split.py

baseline:
	$(PYTHON) agents/agent1_anomaly/baseline.py
	$(PYTHON) agents/agent2_assessment/baseline.py
	$(PYTHON) agents/agent3_integrity/baseline.py

eda:
	$(PYTHON) notebooks/06_baseline_eda.py

# ---- Deep-learning operational path (Capstone) ----
# Builds realistic data, trains the Agent 1 and Agent 3 neural nets, the KEV
# Agent 2 ranker, and runs the orchestrator that actually loads all three.
dl-data: fetch
	$(PYRUN) collectors/generate_synthetic_realistic.py
	$(PYTHON) pipeline/clean.py
	$(PYTHON) pipeline/features.py
	$(PYRUN) pipeline/features_augmented.py
	$(PYTHON) pipeline/split.py
	$(PYRUN) pipeline/split_augmented.py
	$(PYTHON) collectors/fetch_kev.py

dl-agents:
	$(PYRUN) agents/agent1_anomaly/dl_detector.py
	$(PYRUN) agents/agent3_integrity/dl_detector.py
	$(PYRUN) agents/agent2_assessment/phase03_kev.py

dl: dl-data dl-agents
	$(PYRUN) agents/orchestrator/phase03_pipeline.py

demo:
	$(PYRUN) experiments/demo.py

# ---- Tree/statistical models (kept for the Capstone comparison) ----
phase03:
	$(PYRUN) agents/agent1_anomaly/phase03_supervised.py
	$(PYRUN) agents/agent3_integrity/phase03_supervised.py
	$(PYRUN) agents/agent2_assessment/phase03_learned.py
	$(PYRUN) -c "from experiments.tracker import consolidate; consolidate()"

multi-seed:
	$(PYRUN) experiments/multi_seed_eval.py --n-seeds 10

test:
	$(PYRUN) -m pytest tests/ -v

# ---- Phase 04 application layer (Weeks 11-13) ----
api:                      # Week 11: REST API on :8000 (docs at /docs)
	$(PYRUN) -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000

ui:                       # Week 11: operator dashboard on :8501 (in-process engine)
	$(PYRUN) -m streamlit run services/ui/app.py --server.headless true

load-test:                # Week 12: latency / throughput benchmark -> reports/phase04/load_test.json
	$(PYRUN) scripts/load_test.py --requests 200 --batch 50

red-team:                 # Week 12-13: replay every ATT&CK technique on fresh data -> reports/phase04/
	$(PYRUN) scripts/red_team_dryrun.py --windows 100

phase04: dl test load-test red-team   # everything a grader needs, in order

docker-build:             # Week 13: deployable image (trains models during build)
	docker build -t terramodel:latest .

docker-up:                # Week 13: API + dashboard with shared SQLite volume
	docker compose up --build

package:                  # Week 13: zip the deliverable set -> dist/
	$(PYRUN) scripts/package_release.py

all: data baseline eda dl

clean-all:
	rm -rf data/raw/*.parquet data/processed/*.parquet data/processed/*.csv
	rm -rf data/processed/*.json data/threat/attack/*.json data/threat/cisa/*.json
	rm -rf data/threat/cisa/*.csv models/*.joblib models/*.keras reports/*.json reports/*.csv reports/*.png
	rm -rf reports/phase03/*.json reports/phase03/*.png reports/phase03/*.csv
	rm -rf reports/phase03/experiments/*.json
