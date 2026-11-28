-- TerraModel alert store (SQLite). Week 11 database implementation.
-- One row per scoring run, one row per alert, one row per operator feedback entry.

CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    REAL    NOT NULL,          -- unix seconds
    agent         TEXT    NOT NULL,          -- agent1 | agent3
    source        TEXT    NOT NULL,          -- simulate | score | red_team | demo
    technique     TEXT,                      -- requested ATT&CK ID, normal, or mixed
    seed          INTEGER,                   -- seed used for the fresh data draw
    jitter        REAL,
    threshold     REAL    NOT NULL,
    n_windows     INTEGER NOT NULL,
    n_alerts      INTEGER NOT NULL,
    true_pos      INTEGER,
    false_pos     INTEGER,
    false_neg     INTEGER,
    true_neg      INTEGER,
    latency_ms    REAL
);

CREATE TABLE IF NOT EXISTS alerts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    created_at    REAL    NOT NULL,
    agent         TEXT    NOT NULL,
    probability   REAL    NOT NULL,
    threshold     REAL    NOT NULL,
    technique_id  TEXT,                      -- primary mapped ATT&CK ID
    technique_name TEXT,
    ground_truth  TEXT,                      -- attack_class from the data, if known
    is_true_positive INTEGER,                -- 1 / 0 / NULL (unknown)
    mappings_json TEXT    NOT NULL,          -- full framework enrichment
    features_json TEXT    NOT NULL,          -- the scored feature vector
    status        TEXT    NOT NULL DEFAULT 'open'   -- open | acknowledged | closed
);

CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id      INTEGER NOT NULL REFERENCES alerts(id) ON DELETE CASCADE,
    created_at    REAL    NOT NULL,
    operator      TEXT,
    verdict       TEXT    NOT NULL,          -- true_positive | false_positive | unsure
    note          TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_run     ON alerts(run_id);
CREATE INDEX IF NOT EXISTS idx_alerts_agent   ON alerts(agent, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_status  ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_feedback_alert ON feedback(alert_id);
