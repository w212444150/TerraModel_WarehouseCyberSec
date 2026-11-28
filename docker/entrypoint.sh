#!/bin/sh
# TerraModel container entrypoint. First argument selects the role.
set -e
case "${1:-api}" in
  api)
    exec uvicorn services.api.main:app --host 0.0.0.0 --port 8000 ;;
  streamlit|ui|dashboard)
    exec streamlit run services/ui/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true ;;
  test)
    exec python -m pytest tests/ -q ;;
  red-team)
    exec python scripts/red_team_dryrun.py ;;
  *)
    exec "$@" ;;
esac
