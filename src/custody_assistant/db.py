"""SQLite schema, connection helper and synthetic demo data.

All data here is synthetic (assignment rule: no real credentials or PII).
"""

import sqlite3
from pathlib import Path

SCHEMA = """
-- Each CHECK constraint repeats a rule the code also enforces, so the database refuses bad data even if a bug slips past.
CREATE TABLE IF NOT EXISTS custodians (
    custodian_id TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    role         TEXT NOT NULL CHECK (role IN ('COLLECTOR','COURIER','LAB_TECH','ARCHIVIST','SUPERVISOR')),
    active       INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS samples (
    sample_id            TEXT PRIMARY KEY,
    site_code            TEXT NOT NULL,
    seal_id              TEXT NOT NULL UNIQUE,   -- unique: one seal belongs to exactly one sample
    current_custodian_id TEXT NOT NULL REFERENCES custodians(custodian_id),
    stage                TEXT NOT NULL CHECK (stage IN ('FIELD','TRANSIT','LAB','STORAGE')),
    status               TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','COMPROMISED')),
    created_at           TEXT NOT NULL
);

-- Append-only custody chain. (sample_id, seq) is unique so two concurrent
-- transfers of the same sample cannot both claim the same position.
CREATE TABLE IF NOT EXISTS custody_events (
    event_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id        TEXT NOT NULL REFERENCES samples(sample_id),
    seq              INTEGER NOT NULL,
    from_custodian_id TEXT REFERENCES custodians(custodian_id),
    to_custodian_id  TEXT NOT NULL REFERENCES custodians(custodian_id),
    from_stage       TEXT,
    to_stage         TEXT NOT NULL,
    new_seal_id      TEXT,
    recorded_at      TEXT NOT NULL,
    UNIQUE (sample_id, seq)
);

-- A transfer into a controlled stage waits here for a supervisor; custody changes only when the request is approved.
CREATE TABLE IF NOT EXISTS transfer_requests (
    request_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id      TEXT NOT NULL REFERENCES samples(sample_id),
    from_custodian_id TEXT NOT NULL REFERENCES custodians(custodian_id),
    to_custodian_id TEXT NOT NULL REFERENCES custodians(custodian_id),
    presented_seal_id TEXT NOT NULL,
    new_seal_id    TEXT,
    status         TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING','APPROVED','REJECTED')),
    requested_at   TEXT NOT NULL,
    decided_by     TEXT REFERENCES custodians(custodian_id),
    decided_at     TEXT,
    decision_note  TEXT
);

-- Rejected / suspicious attempts. Never updated or deleted by the application.
CREATE TABLE IF NOT EXISTS incidents (
    incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id   TEXT,
    kind        TEXT NOT NULL,
    detail      TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
"""

# (custodian_id, name, role)
DEMO_CUSTODIANS = [
    ("C-001", "Anna Rossi", "COLLECTOR"),
    ("C-002", "Ravi Menon", "COLLECTOR"),
    ("C-003", "Ben Okafor", "COURIER"),
    ("C-004", "Priya Nair", "LAB_TECH"),
    ("C-005", "Priya Shah", "ARCHIVIST"),   # shares a first name with C-004 on purpose
    ("C-006", "Meera Rao", "SUPERVISOR"),
    ("C-007", "Carla Gomez", "COURIER"),
]

# (sample_id, site, seal, chain of custodian ids from collection to current holder)
DEMO_SAMPLES = [
    ("AS-2026-0001", "KD-07", "SL-10001", ["C-001"]),
    ("AS-2026-0002", "KD-09", "SL-10002", ["C-002"]),
    ("AS-2026-0003", "KD-07", "SL-10003", ["C-001", "C-003"]),
    ("AS-2026-0004", "KD-12", "SL-10004", ["C-002", "C-003", "C-004"]),
]

# Seed data derives each holder's stage from their role (the same mapping as models.ROLE_STAGE).
_STAGE_BY_ROLE = {"COLLECTOR": "FIELD", "COURIER": "TRANSIT", "LAB_TECH": "LAB", "ARCHIVIST": "STORAGE"}
_SEED_TIMESTAMP = "2026-01-15T09:00:00+00:00"


def connect(path: Path | str) -> sqlite3.Connection:
    """Open a connection with FK enforcement; transactions are managed explicitly.

    isolation_level=None turns off Python's automatic transactions, so tools.py can start a BEGIN IMMEDIATE itself and
    the whole check-then-write sequence of a transfer happens under one write lock.
    """
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")   # SQLite ignores foreign keys unless this is switched on for each connection
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the tables if they are missing; safe to run again."""
    conn.executescript(SCHEMA)


def is_initialised(conn: sqlite3.Connection) -> bool:
    """Used at start-up to give a clear "run with --seed" message when the database has no tables yet."""
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'custodians'").fetchone()
    return row is not None


def seed_demo_data(conn: sqlite3.Connection) -> None:
    """Insert the synthetic demo dataset. Safe to call on an already-seeded database."""
    # INSERT OR IGNORE throughout makes seeding idempotent: running --seed twice never duplicates or overwrites data.
    role_of = {cid: role for cid, _name, role in DEMO_CUSTODIANS}
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.executemany(
            "INSERT OR IGNORE INTO custodians (custodian_id, name, role) VALUES (?, ?, ?)",
            DEMO_CUSTODIANS,
        )
        for sample_id, site, seal, chain in DEMO_SAMPLES:
            holder = chain[-1]
            conn.execute(
                "INSERT OR IGNORE INTO samples (sample_id, site_code, seal_id, current_custodian_id,"
                " stage, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sample_id, site, seal, holder, _STAGE_BY_ROLE[role_of[holder]], _SEED_TIMESTAMP),
            )
            previous = None
            for seq, custodian in enumerate(chain, start=1):
                conn.execute(
                    "INSERT OR IGNORE INTO custody_events (sample_id, seq, from_custodian_id,"
                    " to_custodian_id, from_stage, to_stage, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        sample_id, seq, previous, custodian,
                        _STAGE_BY_ROLE[role_of[previous]] if previous else None,
                        _STAGE_BY_ROLE[role_of[custodian]], _SEED_TIMESTAMP,
                    ),
                )
                previous = custodian
        conn.execute("COMMIT")
    except sqlite3.Error:   # all-or-nothing: a half-seeded database would be worse than none
        conn.execute("ROLLBACK")
        raise
