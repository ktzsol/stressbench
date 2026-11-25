//! SQLite schema and migrations.
use crate::StoreError;
use rusqlite::Connection;

/// Highest schema version this build understands.
pub const SCHEMA_VERSION: i64 = 2;

const V1: &str = "
CREATE TABLE runs(
    id INTEGER PRIMARY KEY,
    uuid TEXT UNIQUE NOT NULL,
    workload_id TEXT NOT NULL,
    workload_version TEXT NOT NULL,
    contract_version INTEGER NOT NULL,
    mode TEXT NOT NULL,
    label TEXT,
    threads INTEGER NOT NULL,
    spec_json TEXT NOT NULL,
    resolved_params_json TEXT NOT NULL,
    channels_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT,
    summary_json TEXT
);
CREATE TABLE iterations(
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    repeat INTEGER NOT NULL,
    worker INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    t_start_ns INTEGER NOT NULL,
    duration_ns INTEGER NOT NULL,
    ops INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    extra_json TEXT
);
CREATE INDEX iterations_by_run ON iterations(run_id, repeat, worker, idx);
CREATE TABLE telemetry(
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    t_ns INTEGER NOT NULL,
    channel TEXT NOT NULL,
    value REAL NOT NULL
);
CREATE INDEX telemetry_by_run ON telemetry(run_id, channel, t_ns);
CREATE TABLE events(
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    t_ns INTEGER NOT NULL,
    kind TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
";

/// Bring the database to the current schema version, or fail if it is newer than known.
pub fn migrate(conn: &mut Connection) -> Result<(), StoreError> {
    let v: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if v > SCHEMA_VERSION {
        return Err(StoreError::Schema(format!("database schema version {v} is newer than supported {SCHEMA_VERSION}")));
    }
    if v < 1 {
        let tx = conn.transaction()?;
        tx.execute_batch(V1)?;
        tx.pragma_update(None, "user_version", 1)?;
        tx.commit()?;
    }
    if v < 2 {
        let tx = conn.transaction()?;
        tx.execute_batch(
            "ALTER TABLE runs ADD COLUMN system_json TEXT; ALTER TABLE runs ADD COLUMN affinity_json TEXT;",
        )?;
        tx.pragma_update(None, "user_version", 2)?;
        tx.commit()?;
    }
    Ok(())
}
