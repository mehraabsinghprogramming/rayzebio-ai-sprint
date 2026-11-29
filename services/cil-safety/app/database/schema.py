"""SQLite schema (proposed local persistence; confirm with platform developers).

`audit_log` is append-only: triggers abort any UPDATE or DELETE, so history cannot
be rewritten even by service code.
"""

SCHEMA_VERSION = 1

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_info (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subjects (
    usubjid  TEXT PRIMARY KEY,
    studyid  TEXT NOT NULL,
    siteid   TEXT NOT NULL,
    country  TEXT,
    age      INTEGER,
    sex      TEXT,
    arm      TEXT NOT NULL,
    rfstdtc  TEXT
);

CREATE TABLE IF NOT EXISTS exposures (
    exseq     TEXT PRIMARY KEY,
    usubjid   TEXT NOT NULL,
    extrt     TEXT,
    exdose    REAL,
    exdosu    TEXT,
    exstdtc   TEXT NOT NULL,
    excycl    INTEGER
);
CREATE INDEX IF NOT EXISTS ix_exposures_subject ON exposures(usubjid);

CREATE TABLE IF NOT EXISTS adverse_events (
    aeseq     TEXT PRIMARY KEY,
    usubjid   TEXT NOT NULL,
    verbatim  TEXT NOT NULL,
    aestdtc   TEXT,
    aeendtc   TEXT,
    aetoxgr   INTEGER,
    aeser     TEXT,
    aeout     TEXT
);
CREATE INDEX IF NOT EXISTS ix_ae_subject ON adverse_events(usubjid);

-- One row per (subject, AE sequence). final_* columns hold the effective code
-- after automatic coding or a physician decision.
CREATE TABLE IF NOT EXISTS ae_coding (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    usubjid           TEXT NOT NULL,
    ae_seq            TEXT NOT NULL,
    request_id        TEXT,
    model_version     TEXT NOT NULL,
    top_1_term_id     TEXT,
    top_1_confidence  REAL NOT NULL,
    review_status     TEXT NOT NULL,
    review_reason     TEXT,
    is_ambiguous      INTEGER NOT NULL DEFAULT 0,
    candidates_json   TEXT NOT NULL,
    final_term_id     TEXT,
    final_status      TEXT NOT NULL,   -- AUTO_CODED | PENDING_REVIEW | CONFIRMED | OVERRIDDEN
    coded_at          TEXT NOT NULL,
    decided_at        TEXT,
    decided_by        TEXT,
    UNIQUE (usubjid, ae_seq)
);

CREATE TABLE IF NOT EXISTS lab_results (
    lbseq              TEXT PRIMARY KEY,
    usubjid            TEXT NOT NULL,
    lbtest             TEXT NOT NULL,
    lbresn             REAL,
    lbunit             TEXT,
    lbstnrlo           REAL,
    lbstnrhi           REAL,
    lbdtc              TEXT,
    is_partial_date    INTEGER NOT NULL,
    value_norm         REAL,
    unit_norm          TEXT,
    lln_norm           REAL,
    grade              INTEGER NOT NULL,
    grade_label        TEXT NOT NULL,
    grading_status     TEXT NOT NULL,
    matching_term_id   TEXT,
    eligible           INTEGER NOT NULL,
    is_unresolved      INTEGER NOT NULL,
    unresolved_reason  TEXT,
    rule_version       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_lab_subject ON lab_results(usubjid);

CREATE TABLE IF NOT EXISTS reconciliation_results (
    lbseq                  TEXT PRIMARY KEY,
    usubjid                TEXT NOT NULL,
    status                 TEXT NOT NULL,
    is_gap                 INTEGER,        -- NULL when indeterminate / excluded
    target_term_id         TEXT,
    matched_ae_seqs        TEXT NOT NULL,  -- JSON list
    requires_human_review  INTEGER NOT NULL,
    rationale              TEXT NOT NULL,
    computed_at            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_recon_subject ON reconciliation_results(usubjid);

CREATE TABLE IF NOT EXISTS data_quality_flags (
    flag_id      TEXT PRIMARY KEY,   -- deterministic: TYPE:ENTITY:ID
    flag_type    TEXT NOT NULL,
    severity     TEXT NOT NULL,      -- HIGH | MEDIUM | LOW
    usubjid      TEXT,
    siteid       TEXT,
    entity_type  TEXT NOT NULL,
    entity_id    TEXT NOT NULL,
    message      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_queue (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ae_coding_id  INTEGER NOT NULL UNIQUE REFERENCES ae_coding(id),
    usubjid       TEXT NOT NULL,
    ae_seq        TEXT NOT NULL,
    reason        TEXT NOT NULL,
    status        TEXT NOT NULL,     -- OPEN | CONFIRMED | OVERRIDDEN
    created_at    TEXT NOT NULL,
    resolved_at   TEXT,
    resolved_by   TEXT
);
CREATE INDEX IF NOT EXISTS ix_review_status ON review_queue(status);

CREATE TABLE IF NOT EXISTS audit_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc       TEXT NOT NULL,
    request_id   TEXT NOT NULL,
    actor        TEXT NOT NULL,
    actor_role   TEXT NOT NULL,
    action       TEXT NOT NULL,
    entity_type  TEXT NOT NULL,
    entity_id    TEXT NOT NULL,
    old_value    TEXT,               -- JSON
    new_value    TEXT,               -- JSON
    reason       TEXT
);

CREATE TRIGGER IF NOT EXISTS audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;

CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;
"""
