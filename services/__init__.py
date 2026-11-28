"""TerraModel application layer (Phase 04, Weeks 11-13).

services/core.py   - detection engine: loads the trained models once, scores windows,
                     maps alerts to MITRE ATT&CK for ICS and defensive frameworks,
                     and generates fresh jittered test windows so every request is new data.
services/db/       - SQLite alert store (runs, alerts, operator feedback).
services/api/      - FastAPI service exposing the engine over HTTP.
services/ui/       - Streamlit operator dashboard.
"""
