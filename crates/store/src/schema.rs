//! SQLite schema and migrations.
use crate::StoreError;
use rusqlite::Connection;

/// Highest schema version this build understands.
pub const SCHEMA_VERSION: i64 = 10;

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

/// Whether table `table` already has column `col`.
fn has_column(tx: &Connection, table: &str, col: &str) -> rusqlite::Result<bool> {
    let n: i64 =
        tx.query_row("SELECT COUNT(*) FROM pragma_table_info(?1) WHERE name = ?2", rusqlite::params![table, col], |r| r.get(0))?;
    Ok(n > 0)
}

/// Bring the database to the current schema version, or fail if it is newer than known.
pub fn migrate(conn: &mut Connection) -> Result<(), StoreError> {
    let newer = |v: i64| {
        StoreError::Schema(format!("database schema version {v} is newer than supported {SCHEMA_VERSION}"))
    };
    let v: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if v > SCHEMA_VERSION {
        return Err(newer(v));
    }
    if v == SCHEMA_VERSION {
        return Ok(());
    }
    // One write transaction for every step so two connections cannot interleave a half-migrated database.
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let v: i64 = tx.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if v > SCHEMA_VERSION {
        return Err(newer(v));
    }
    if v == SCHEMA_VERSION {
        return Ok(());
    }
    if v < 1 {
        tx.execute_batch(V1)?;
    }
    if v < 2 {
        tx.execute_batch("ALTER TABLE runs ADD COLUMN system_json TEXT; ALTER TABLE runs ADD COLUMN affinity_json TEXT;")?;
    }
    if v < 3 {
        tx.execute_batch(
            "ALTER TABLE iterations ADD COLUMN lp_group INTEGER; ALTER TABLE iterations ADD COLUMN lp_number INTEGER;",
        )?;
    }
    if v < 4 {
        tx.execute_batch("ALTER TABLE runs ADD COLUMN devices_json TEXT;")?;
    }
    if v < 5 {
        tx.execute_batch(
            "ALTER TABLE runs ADD COLUMN owner_pid INTEGER; ALTER TABLE runs ADD COLUMN owner_created INTEGER; \
             ALTER TABLE runs ADD COLUMN heartbeat_at TEXT; ALTER TABLE runs ADD COLUMN crash_json TEXT;",
        )?;
    }
    if v < 6 {
        tx.execute_batch("ALTER TABLE runs ADD COLUMN derived_json TEXT;")?;
    }
    if v < 7 {
        // v7: time-major telemetry index; for_each_telemetry otherwise sorts every telemetry row of the run
        // (M10a3a: 8.7 s → 0.85 s on 4.78M rows). Built once on upgrade, ~0.3 s per 1M telemetry rows,
        // under the migration write lock.
        tx.execute_batch("CREATE INDEX IF NOT EXISTS telemetry_by_time ON telemetry(run_id, t_ns);")?;
    }
    if v < 8 {
        // v8: covering iterations index; ITERATION_SCAN_SQL (Finished/derived scan) reads only the index
        // (M10a3d/e: 1.9 s → 0.11 s per 1M rows, +17.5 MB). Rebuilt once on upgrade under the migration write lock.
        tx.execute_batch(
            "DROP INDEX IF EXISTS iterations_by_run; \
             CREATE INDEX iterations_by_run ON iterations(run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, lp_group, lp_number);",
        )?;
    }
    if v < 9 {
        // v9: suites (M10b1b2); runs.suite_id/suite_step link a run to its suite step (1-based).
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS suites(
                 id INTEGER PRIMARY KEY,
                 uuid TEXT NOT NULL UNIQUE,
                 name TEXT NOT NULL,
                 label TEXT,
                 definition_json TEXT NOT NULL,
                 planned_steps INTEGER NOT NULL,
                 started_at TEXT NOT NULL,
                 finished_at TEXT,
                 status TEXT,
                 summary_json TEXT,
                 crash_json TEXT,
                 owner_pid INTEGER,
                 owner_created INTEGER
             );",
        )?;
        if !has_column(&tx, "runs", "suite_id")? {
            tx.execute_batch("ALTER TABLE runs ADD COLUMN suite_id INTEGER REFERENCES suites(id);")?;
        }
        if !has_column(&tx, "runs", "suite_step")? {
            tx.execute_batch("ALTER TABLE runs ADD COLUMN suite_step INTEGER;")?;
        }
        tx.execute_batch("CREATE INDEX IF NOT EXISTS runs_by_suite ON runs(suite_id, suite_step);")?;
    }
    if v < 10 {
        // v10: the workload's ops unit ("MiB", "FLOP", ...) so stored runs format their throughput; scores stay
        // computed on read.
        if !has_column(&tx, "runs", "ops_unit")? {
            tx.execute_batch("ALTER TABLE runs ADD COLUMN ops_unit TEXT;")?;
        }
    }
    tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iter_columns(conn: &Connection) -> Vec<String> {
        let mut st = conn.prepare("PRAGMA table_info(iterations)").unwrap();
        st.query_map([], |r| r.get::<_, String>(1))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    }

    fn assert_v5_columns(conn: &Connection) {
        let mut st = conn.prepare("PRAGMA table_info(runs)").unwrap();
        let cols: Vec<String> = st.query_map([], |r| r.get::<_, String>(1)).unwrap().map(Result::unwrap).collect();
        for c in ["owner_pid", "owner_created", "heartbeat_at", "crash_json"] {
            assert!(cols.contains(&c.to_string()), "missing column {c}");
        }
    }

    fn assert_v6_columns(conn: &Connection) {
        let mut st = conn.prepare("PRAGMA table_info(runs)").unwrap();
        let cols: Vec<String> = st.query_map([], |r| r.get::<_, String>(1)).unwrap().map(Result::unwrap).collect();
        assert!(cols.contains(&"derived_json".to_string()), "missing column derived_json");
    }

    fn assert_v7_index(conn: &Connection) {
        let n: i64 = conn
            .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='telemetry_by_time'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1);
        let mut st = conn.prepare("PRAGMA index_info(telemetry_by_time)").unwrap();
        let cols: Vec<String> = st.query_map([], |r| r.get::<_, String>(2)).unwrap().map(Result::unwrap).collect();
        assert_eq!(cols, vec!["run_id".to_string(), "t_ns".to_string()]);
    }

    fn assert_v8_index(conn: &Connection) {
        let n: i64 = conn
            .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='iterations_by_run'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1);
        let mut st = conn.prepare("PRAGMA index_info(iterations_by_run)").unwrap();
        let cols: Vec<String> = st.query_map([], |r| r.get::<_, String>(2)).unwrap().map(Result::unwrap).collect();
        let want = ["run_id", "repeat", "worker", "idx", "t_start_ns", "duration_ns", "ops", "lp_group", "lp_number"];
        assert_eq!(cols, want.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    }

    fn assert_v9_objects(conn: &Connection) {
        let mut st = conn.prepare("PRAGMA table_info(suites)").unwrap();
        let cols: Vec<String> = st.query_map([], |r| r.get::<_, String>(1)).unwrap().map(Result::unwrap).collect();
        let want = [
            "id",
            "uuid",
            "name",
            "label",
            "definition_json",
            "planned_steps",
            "started_at",
            "finished_at",
            "status",
            "summary_json",
            "crash_json",
            "owner_pid",
            "owner_created",
        ];
        assert_eq!(cols, want.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let mut st = conn.prepare("PRAGMA table_info(runs)").unwrap();
        let run_cols: Vec<String> = st.query_map([], |r| r.get::<_, String>(1)).unwrap().map(Result::unwrap).collect();
        for c in ["suite_id", "suite_step"] {
            assert!(run_cols.contains(&c.to_string()), "missing column {c}");
        }
        let mut st = conn.prepare("PRAGMA index_info(runs_by_suite)").unwrap();
        let idx: Vec<String> = st.query_map([], |r| r.get::<_, String>(2)).unwrap().map(Result::unwrap).collect();
        assert_eq!(idx, vec!["suite_id".to_string(), "suite_step".to_string()]);
    }

    fn assert_v10_column(conn: &Connection) {
        let mut st = conn.prepare("PRAGMA table_info(runs)").unwrap();
        let cols: Vec<String> = st.query_map([], |r| r.get::<_, String>(1)).unwrap().map(Result::unwrap).collect();
        assert!(cols.contains(&"ops_unit".to_string()), "missing column ops_unit");
    }

    #[test]
    fn migrates_v7_to_current() {
        let mut conn = Connection::open_in_memory().unwrap();
        migrate(&mut conn).unwrap();
        conn.execute_batch(
            "DROP INDEX iterations_by_run; CREATE INDEX iterations_by_run ON iterations(run_id, repeat, worker, idx); \
             PRAGMA user_version = 7;",
        )
        .unwrap();
        let mut st = conn.prepare("PRAGMA index_info(iterations_by_run)").unwrap();
        let old: Vec<String> = st.query_map([], |r| r.get::<_, String>(2)).unwrap().map(Result::unwrap).collect();
        drop(st);
        assert_eq!(old, vec!["run_id", "repeat", "worker", "idx"]);
        conn.execute_batch(
            "INSERT INTO runs(id, uuid, workload_id, workload_version, contract_version, mode, threads, spec_json,
                resolved_params_json, channels_json, started_at)
                VALUES (1, 'u1', 'test.mock', '1.0.0', 1, 'stress', 1, '{}', '{}', '[]', '2026-01-01T00:00:00+00:00');
             INSERT INTO iterations(run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, lp_group, lp_number)
                VALUES (1, 0, 0, 0, 10, 5, 1, 8, NULL, 0, 1), (1, 0, 0, 1, 20, 5, 1, 8, NULL, NULL, NULL),
                       (1, 0, 1, 0, 15, 6, 1, 8, '{}', 1, 2);",
        )
        .unwrap();
        migrate(&mut conn).unwrap();
        let v: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        assert_v8_index(&conn);
        assert_v7_index(&conn);
        assert_v9_objects(&conn);
        assert_v10_column(&conn);
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM iterations", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 3);
    }

    #[test]
    fn migrates_v6_to_current() {
        let mut conn = Connection::open_in_memory().unwrap();
        migrate(&mut conn).unwrap();
        conn.execute_batch("DROP INDEX telemetry_by_time; PRAGMA user_version = 6;").unwrap();
        conn.execute_batch(
            "INSERT INTO runs(id, uuid, workload_id, workload_version, contract_version, mode, threads, spec_json,
                resolved_params_json, channels_json, started_at)
                VALUES (1, 'u1', 'test.mock', '1.0.0', 1, 'stress', 1, '{}', '{}', '[]', '2026-01-01T00:00:00+00:00');
             INSERT INTO telemetry(run_id, t_ns, channel, value) VALUES (1, 1, 'a', 1.0), (1, 2, 'a', 2.0), (1, 2, 'b', 3.0);",
        )
        .unwrap();
        migrate(&mut conn).unwrap();
        assert_v7_index(&conn);
        assert_v8_index(&conn);
        assert_v9_objects(&conn);
        assert_v10_column(&conn);
        let v: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM telemetry", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 3);
    }

    #[test]
    fn migrates_v1_to_current() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(V1).unwrap();
        conn.pragma_update(None, "user_version", 1).unwrap();
        migrate(&mut conn).unwrap();
        let v: i64 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        assert_v5_columns(&conn);
        assert_v6_columns(&conn);
        assert_v7_index(&conn);
        assert_v8_index(&conn);
        assert_v9_objects(&conn);
        assert_v10_column(&conn);
        let cols = iter_columns(&conn);
        assert!(cols.contains(&"lp_group".to_string()));
        assert!(cols.contains(&"lp_number".to_string()));
    }

    #[test]
    fn concurrent_opens_both_migrate() {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        for _ in 0..20 {
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let path = std::env::temp_dir()
                .join(format!("stressbench-mig-{}-{}-{nanos}.db", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
            let barrier = std::sync::Barrier::new(2);
            let results: Vec<Result<(), String>> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..2)
                    .map(|_| {
                        s.spawn(|| {
                            barrier.wait();
                            crate::Store::open(&path).map(drop).map_err(|e| e.to_string())
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let v: Option<i64> = Connection::open(&path)
                .and_then(|c| c.query_row("PRAGMA user_version", [], |r| r.get(0)))
                .ok();
            for suffix in ["", "-wal", "-shm"] {
                let mut p = path.clone().into_os_string();
                p.push(suffix);
                let _ = std::fs::remove_file(p);
            }
            assert_eq!(results, vec![Ok(()), Ok(())]);
            assert_eq!(v, Some(SCHEMA_VERSION));
        }
    }

    #[test]
    fn concurrent_opens_upgrade_v4_wal_db() {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        for _ in 0..20 {
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let path = std::env::temp_dir()
                .join(format!("stressbench-mig4-{}-{}-{nanos}.db", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
            {
                let conn = Connection::open(&path).unwrap();
                conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get::<_, String>(0)).unwrap();
                conn.execute_batch(V1).unwrap();
                conn.execute_batch("ALTER TABLE runs ADD COLUMN system_json TEXT; ALTER TABLE runs ADD COLUMN affinity_json TEXT;")
                    .unwrap();
                conn.execute_batch(
                    "ALTER TABLE iterations ADD COLUMN lp_group INTEGER; ALTER TABLE iterations ADD COLUMN lp_number INTEGER;",
                )
                .unwrap();
                conn.execute_batch("ALTER TABLE runs ADD COLUMN devices_json TEXT;").unwrap();
                conn.pragma_update(None, "user_version", 4).unwrap();
            }
            let barrier = std::sync::Barrier::new(2);
            let results: Vec<Result<(), String>> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..2)
                    .map(|_| {
                        s.spawn(|| {
                            barrier.wait();
                            crate::Store::open(&path).map(drop).map_err(|e| e.to_string())
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let conn = Connection::open(&path).unwrap();
            let v: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
            let mode: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
            let cols_ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| assert_v5_columns(&conn)));
            drop(conn);
            for suffix in ["", "-wal", "-shm"] {
                let mut p = path.clone().into_os_string();
                p.push(suffix);
                let _ = std::fs::remove_file(p);
            }
            assert_eq!(results, vec![Ok(()), Ok(())]);
            assert_eq!(v, SCHEMA_VERSION);
            assert!(mode.eq_ignore_ascii_case("wal"), "journal_mode {mode}");
            assert!(cols_ok.is_ok());
        }
    }

    #[test]
    fn fresh_db_migrates_to_current() {
        let mut conn = Connection::open_in_memory().unwrap();
        migrate(&mut conn).unwrap();
        let v: i64 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION);
        assert_v5_columns(&conn);
        assert_v6_columns(&conn);
        assert_v7_index(&conn);
        assert_v8_index(&conn);
        assert_v9_objects(&conn);
        assert_v10_column(&conn);
        assert!(iter_columns(&conn).contains(&"lp_number".to_string()));
    }
}
