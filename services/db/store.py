"""
SQLite alert store for TerraModel.

Thread-safe enough for FastAPI's default worker model: every call opens a short
connection, commits, and closes. The database file lives at data/terramodel.db by
default; set TERRAMODEL_DB to point somewhere else (tests use a temp file).
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
SCHEMA = Path(__file__).with_name("schema.sql")


def _db_path() -> Path:
    return Path(os.environ.get("TERRAMODEL_DB", REPO / "data" / "terramodel.db"))


class AlertStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else _db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    # ---- connection helpers ------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        with self._conn() as c:
            c.executescript(SCHEMA.read_text())

    # ---- writes -------------------------------------------------------
    def record_run(self, *, agent: str, source: str, results: list[dict], rows: list[dict],
                   technique: str | None = None, seed: int | None = None,
                   jitter: float | None = None, threshold: float, latency_ms: float | None = None) -> int:
        """Persist one scoring run and every alert it produced. Returns run_id."""
        tp = fp = fn = tn = 0
        labelled = all("is_attack" in r for r in rows)
        if labelled:
            for res, row in zip(results, rows):
                truth = int(row["is_attack"]) == 1
                if res["alert"] and truth:
                    tp += 1
                elif res["alert"] and not truth:
                    fp += 1
                elif not res["alert"] and truth:
                    fn += 1
                else:
                    tn += 1
        now = time.time()
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO runs (created_at, agent, source, technique, seed, jitter, threshold,
                                     n_windows, n_alerts, true_pos, false_pos, false_neg, true_neg, latency_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (now, agent, source, technique, seed, jitter, threshold, len(results),
                 sum(1 for r in results if r["alert"]),
                 tp if labelled else None, fp if labelled else None,
                 fn if labelled else None, tn if labelled else None, latency_ms),
            )
            run_id = cur.lastrowid
            alert_rows = []
            for res, row in zip(results, rows):
                if not res["alert"]:
                    continue
                primary = res["attack_mappings"][0] if res["attack_mappings"] else {}
                alert_rows.append((
                    run_id, now, agent, res["probability"], res["threshold"],
                    primary.get("technique_id"), primary.get("name"),
                    res.get("ground_truth"),
                    (None if res.get("is_true_positive") is None else int(res["is_true_positive"])),
                    json.dumps(res["attack_mappings"]), json.dumps(row, default=float),
                ))
            if alert_rows:
                c.executemany(
                    """INSERT INTO alerts (run_id, created_at, agent, probability, threshold,
                                           technique_id, technique_name, ground_truth, is_true_positive,
                                           mappings_json, features_json)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""", alert_rows)
        return int(run_id)

    def add_feedback(self, alert_id: int, verdict: str, operator: str | None = None,
                     note: str | None = None) -> int:
        if verdict not in ("true_positive", "false_positive", "unsure"):
            raise ValueError("verdict must be true_positive, false_positive, or unsure")
        with self._conn() as c:
            if c.execute("SELECT 1 FROM alerts WHERE id=?", (alert_id,)).fetchone() is None:
                raise KeyError(f"alert {alert_id} not found")
            cur = c.execute(
                "INSERT INTO feedback (alert_id, created_at, operator, verdict, note) VALUES (?,?,?,?,?)",
                (alert_id, time.time(), operator, verdict, note))
            c.execute("UPDATE alerts SET status='acknowledged' WHERE id=? AND status='open'", (alert_id,))
            return int(cur.lastrowid)

    def set_status(self, alert_id: int, status: str) -> None:
        if status not in ("open", "acknowledged", "closed"):
            raise ValueError("status must be open, acknowledged, or closed")
        with self._conn() as c:
            c.execute("UPDATE alerts SET status=? WHERE id=?", (status, alert_id))

    # ---- reads --------------------------------------------------------
    @staticmethod
    def _alert_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["attack_mappings"] = json.loads(d.pop("mappings_json"))
        d["features"] = json.loads(d.pop("features_json"))
        if d.get("is_true_positive") is not None:
            d["is_true_positive"] = bool(d["is_true_positive"])
        return d

    def list_alerts(self, limit: int = 50, agent: str | None = None,
                    status: str | None = None, technique: str | None = None) -> list[dict]:
        q = "SELECT * FROM alerts WHERE 1=1"
        args: list = []
        if agent:
            q += " AND agent=?"; args.append(agent)
        if status:
            q += " AND status=?"; args.append(status)
        if technique:
            q += " AND technique_id=?"; args.append(technique)
        q += " ORDER BY id DESC LIMIT ?"; args.append(int(limit))
        with self._conn() as c:
            return [self._alert_row(r) for r in c.execute(q, args).fetchall()]

    def get_alert(self, alert_id: int) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
            if r is None:
                return None
            d = self._alert_row(r)
            d["feedback"] = [dict(f) for f in c.execute(
                "SELECT * FROM feedback WHERE alert_id=? ORDER BY id", (alert_id,)).fetchall()]
            return d

    def list_runs(self, limit: int = 50, agent: str | None = None) -> list[dict]:
        q = "SELECT * FROM runs" + (" WHERE agent=?" if agent else "") + " ORDER BY id DESC LIMIT ?"
        args = ([agent] if agent else []) + [int(limit)]
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def summary(self) -> dict:
        """Aggregate counts for the dashboard: per agent TP/FP/FN/TN over all labelled runs."""
        with self._conn() as c:
            agents = {}
            for r in c.execute(
                """SELECT agent, COUNT(*) AS runs, SUM(n_windows) AS windows, SUM(n_alerts) AS alerts,
                          SUM(true_pos) AS tp, SUM(false_pos) AS fp, SUM(false_neg) AS fn, SUM(true_neg) AS tn,
                          AVG(latency_ms) AS avg_latency_ms
                   FROM runs GROUP BY agent""").fetchall():
                d = dict(r)
                tp, fp, fn = (d.get("tp") or 0), (d.get("fp") or 0), (d.get("fn") or 0)
                tn = d.get("tn") or 0
                prec = tp / (tp + fp) if (tp + fp) else None
                rec = tp / (tp + fn) if (tp + fn) else None
                d["precision"] = round(prec, 4) if prec is not None else None
                d["recall"] = round(rec, 4) if rec is not None else None
                d["f1"] = (round(2 * prec * rec / (prec + rec), 4)
                           if prec and rec and (prec + rec) else None)
                d["false_positive_rate"] = round(fp / (fp + tn), 4) if (fp + tn) else None
                d["miss_rate"] = round(fn / (fn + tp), 4) if (fn + tp) else None
                agents[d.pop("agent")] = d
            fb = dict(c.execute(
                "SELECT verdict, COUNT(*) FROM feedback GROUP BY verdict").fetchall())
            open_alerts = c.execute("SELECT COUNT(*) FROM alerts WHERE status='open'").fetchone()[0]
            total_alerts = c.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            by_tech = [dict(r) for r in c.execute(
                """SELECT technique_id, COUNT(*) AS n,
                          SUM(COALESCE(is_true_positive,0)) AS true_positives
                   FROM alerts GROUP BY technique_id ORDER BY n DESC""").fetchall()]
        return {"agents": agents, "feedback": fb, "open_alerts": open_alerts,
                "total_alerts": total_alerts, "alerts_by_technique": by_tech,
                "db_path": str(self.path)}


_STORE: AlertStore | None = None


def get_store() -> AlertStore:
    global _STORE
    if _STORE is None or _STORE.path != _db_path():
        _STORE = AlertStore()
    return _STORE
