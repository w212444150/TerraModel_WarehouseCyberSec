"""
Latency and throughput benchmark for the TerraModel API (Week 12: performance optimization).

Runs in-process against the FastAPI app (no network), so the numbers reflect model
inference plus serialization plus SQLite writes. Reports p50 / p95 / p99 latency and
requests per second for single-window scoring and for batch scoring.

Usage:
    PYTHONPATH=. python scripts/load_test.py --requests 200 --batch 50
Writes:
    reports/phase04/load_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def pct(xs, p):
    xs = sorted(xs); k = max(0, min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1)))))
    return xs[k]


def bench(client, agent, rows, n_requests, persist):
    lat = []
    t_start = time.perf_counter()
    for _ in range(n_requests):
        t0 = time.perf_counter()
        r = client.post(f"/score/{agent}", json={"rows": rows, "persist": persist})
        assert r.status_code == 200, r.text
        lat.append((time.perf_counter() - t0) * 1000)
    wall = time.perf_counter() - t_start
    return {
        "requests": n_requests, "windows_per_request": len(rows), "persist": persist,
        "p50_ms": round(pct(lat, 50), 2), "p95_ms": round(pct(lat, 95), 2), "p99_ms": round(pct(lat, 99), 2),
        "mean_ms": round(statistics.mean(lat), 2),
        "requests_per_s": round(n_requests / wall, 2),
        "windows_per_s": round(n_requests * len(rows) / wall, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--batch", type=int, default=50)
    args = ap.parse_args()

    os.environ["TERRAMODEL_DB"] = str(Path("reports/phase04/load_test.db"))
    Path("reports/phase04").mkdir(parents=True, exist_ok=True)
    if Path(os.environ["TERRAMODEL_DB"]).exists():
        Path(os.environ["TERRAMODEL_DB"]).unlink()

    from fastapi.testclient import TestClient
    from services.api.main import app
    from services.core import get_engine

    out = {"timestamp": time.time(), "agents": {}}
    with TestClient(app) as c:
        eng = get_engine()
        for agent in ("agent1", "agent3"):
            one, _ = eng.simulate_windows(agent, n=1, seed=1)
            many, _ = eng.simulate_windows(agent, n=args.batch, seed=2)
            # warm-up
            c.post(f"/score/{agent}", json={"rows": one, "persist": False})
            res = {
                "single_window_no_persist": bench(c, agent, one, args.requests, False),
                "single_window_persist": bench(c, agent, one, args.requests, True),
                f"batch_{args.batch}_persist": bench(c, agent, many, max(20, args.requests // 5), True),
            }
            out["agents"][agent] = res
            print(f"[load] {agent}")
            for k, v in res.items():
                print(f"       {k:28s} p50={v['p50_ms']:7.2f}ms  p95={v['p95_ms']:7.2f}ms  "
                      f"p99={v['p99_ms']:7.2f}ms  rps={v['requests_per_s']:6.2f}  windows/s={v['windows_per_s']}")
    # Budget: a 1-second network window must be scored well inside 1 second.
    worst = max(v["p99_ms"] for a in out["agents"].values() for v in a.values())
    out["budget_ms"] = 1000
    out["within_budget"] = worst < 1000
    out["worst_p99_ms"] = worst
    Path("reports/phase04/load_test.json").write_text(json.dumps(out, indent=2))
    print(f"[load] worst p99 = {worst:.1f} ms; within 1 s budget: {out['within_budget']}")
    print("[load] Wrote reports/phase04/load_test.json")


if __name__ == "__main__":
    main()
