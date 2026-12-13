//! Portable run bundles: export, import, validation, redaction.
use chrono::{DateTime, Utc};
use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use store::compare::CompareRequest;
use store::{
    BUNDLE_FORMAT, BUNDLE_VERSION, BundleOptions, CrashProbe, PostMortem, REDACTED, Store, StoreError, read_bundle_info,
    unique_bundle_path,
};
use workload_api::{CONTRACT_VERSION, Descriptor, Metric, Mode, Requirements, WorkloadClass};

const MARKER: &str = "zqbobmarker";

/// Temp files removed on drop (declare before the stores that use them).
#[derive(Default)]
struct Files(Vec<PathBuf>);

impl Files {
    fn path(&mut self, ext: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("stressbench-bundle-test-{}.{ext}", uuid::Uuid::new_v4()));
        self.0.push(p.clone());
        p
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        for p in &self.0 {
            for suffix in ["", "-wal", "-shm", "-journal", ".partial"] {
                let mut s = p.clone().into_os_string();
                s.push(suffix);
                let _ = std::fs::remove_file(PathBuf::from(s));
            }
        }
    }
}

fn descriptor() -> Descriptor {
    Descriptor {
        id: "test.mem".into(),
        version: "1".into(),
        class: WorkloadClass::Memory,
        name: "mock".into(),
        description: "mock".into(),
        stresses: Vec::new(),
        params_schema: json!({"type": "object"}),
        default_params: json!({}),
        ops_unit: "MiB".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

fn started(label: &str) -> RunEvent {
    let mut spec = RunSpec::new("test.mem", Mode::Bench);
    spec.label = Some(label.into());
    RunEvent::Started {
        run_id: uuid::Uuid::new_v4(),
        started_at: Utc::now(),
        spec,
        descriptor: descriptor(),
        resolved_params: json!({}),
        threads: 2,
        channels: Vec::new(),
        system: SystemInfo::default(),
        affinity: Vec::new(),
        cycle: Vec::new(),
    }
}

fn iteration(index: u64) -> RunEvent {
    RunEvent::Iteration(IterationRecord {
        repeat: 0,
        worker: 0,
        index,
        t_start_ns: index * 10,
        duration_ns: 5,
        ops: 3,
        bytes: 24,
        extra: vec![Metric { name: "m".into(), unit: "u".into(), value: 1.5 }],
        lp: Some(engine::LogicalProcessor { group: 0, number: 2 }),
    })
}

fn summary() -> RunSummary {
    RunSummary {
        status: RunStatus::Completed,
        wall_ns: 100,
        iterations: 3,
        errors: 0,
        repeats: vec![RepeatSummary {
            repeat: 0,
            wall_ns: 100,
            busy_ns: 90,
            ops: 9,
            bytes: 72,
            ops_per_sec: 100.0,
            iterations: 3,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        }],
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    }
}

/// A completed run with iterations, telemetry and events; returns (id, uuid).
fn record_mock(store: &mut Store, label: &str) -> (i64, String) {
    let mut rec = store.recorder();
    let id = rec.record(&started(label)).unwrap().unwrap();
    rec.record(&RunEvent::RepeatStarted { repeat: 0, t_ns: 1 }).unwrap();
    for i in 0..3 {
        rec.record(&iteration(i)).unwrap();
    }
    for t in [10u64, 20] {
        let readings = vec![
            telemetry::Reading { channel: "c1".into(), value: 1.5 },
            telemetry::Reading { channel: "c2".into(), value: 2.0 },
        ];
        rec.record(&RunEvent::Telemetry { t_ns: t, readings }).unwrap();
    }
    rec.record(&RunEvent::Finished(summary())).unwrap();
    rec.finish().unwrap();
    let uuid = store.get_run(id).unwrap().row.uuid;
    (id, uuid)
}

/// A run that never gets a status (the recorder is leaked so its Drop cannot mark it interrupted).
fn record_unfinished(store: &mut Store, label: &str) -> (i64, String) {
    let mut rec = store.recorder();
    let id = rec.record(&started(label)).unwrap().unwrap();
    rec.record(&iteration(0)).unwrap();
    std::mem::forget(rec);
    let uuid = store.get_run(id).unwrap().row.uuid;
    (id, uuid)
}

/// A run ended by `finish()` without Finished: status 'interrupted' with a crash report.
fn record_interrupted(store: &mut Store, label: &str) -> (i64, String) {
    let mut rec = store.recorder();
    let id = rec.record(&started(label)).unwrap().unwrap();
    rec.record(&iteration(0)).unwrap();
    rec.finish().unwrap();
    let uuid = store.get_run(id).unwrap().row.uuid;
    (id, uuid)
}

fn raw(path: &Path) -> Connection {
    Connection::open(path).unwrap()
}

fn count(path: &Path, table: &str) -> i64 {
    raw(path).query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0)).unwrap()
}

fn counts(path: &Path) -> [i64; 4] {
    ["runs", "iterations", "telemetry", "events"].map(|t| count(path, t))
}

fn open_file(path: &Path) -> Store {
    Store::open(path).unwrap()
}

fn to_json(name: &str, v: rusqlite::types::Value) -> Value {
    use rusqlite::types::Value as V;
    match v {
        V::Null | V::Blob(_) => Value::Null,
        V::Integer(i) => json!(i),
        V::Real(f) => json!(f),
        V::Text(s) if name.ends_with("_json") => serde_json::from_str(&s).unwrap(),
        V::Text(s) => json!(s),
    }
}

/// The comparable columns of one run, JSON columns parsed.
fn run_columns(path: &Path, uuid: &str, cols: &[&str]) -> Vec<Value> {
    let sql = format!("SELECT {} FROM runs WHERE uuid = ?1", cols.join(", "));
    raw(path)
        .query_row(&sql, [uuid], |r| {
            (0..cols.len()).map(|i| Ok(to_json(cols[i], r.get::<_, rusqlite::types::Value>(i)?))).collect()
        })
        .unwrap()
}

const SAME_COLS: &[&str] = &[
    "uuid",
    "workload_id",
    "workload_version",
    "contract_version",
    "mode",
    "label",
    "threads",
    "spec_json",
    "resolved_params_json",
    "channels_json",
    "started_at",
    "finished_at",
    "status",
    "summary_json",
    "system_json",
    "affinity_json",
    "devices_json",
    "heartbeat_at",
    "ops_unit",
];

fn children(store: &Store, id: i64) -> (Value, Value, Value) {
    let mut iters = Vec::new();
    store
        .for_each_iteration(id, |r| -> Result<(), StoreError> {
            iters.push(serde_json::to_value(&r).unwrap());
            Ok(())
        })
        .unwrap();
    let mut tele = Vec::new();
    store
        .for_each_telemetry(id, |r| -> Result<(), StoreError> {
            tele.push(serde_json::to_value(&r).unwrap());
            Ok(())
        })
        .unwrap();
    (json!(iters), json!(tele), serde_json::to_value(store.events(id).unwrap()).unwrap())
}

fn no_partial(path: &Path) {
    let mut p = path.as_os_str().to_owned();
    p.push(".partial");
    assert!(!PathBuf::from(p).exists(), "left a .partial file next to {}", path.display());
}

fn bundle_msg(e: StoreError) -> String {
    match e {
        StoreError::Bundle(m) => m,
        other => panic!("expected Bundle error, got {other:?}"),
    }
}

struct FakeProbe {
    post_mortem_calls: Cell<u32>,
}

impl FakeProbe {
    fn new() -> Self {
        Self { post_mortem_calls: Cell::new(0) }
    }
}

impl CrashProbe for FakeProbe {
    fn liveness(&self, _owner: &platform::ProcessIdentity) -> platform::Liveness {
        platform::Liveness::Unknown
    }
    fn boot_time(&self) -> Option<DateTime<Utc>> {
        None
    }
    fn post_mortem(&self, _since: DateTime<Utc>, _until: DateTime<Utc>) -> Option<PostMortem> {
        self.post_mortem_calls.set(self.post_mortem_calls.get() + 1);
        Some(PostMortem::default())
    }
}

#[test]
fn bundle_round_trip_keeps_runs_and_children() {
    let mut files = Files::default();
    let (a_path, b_path, bundle) = (files.path("db"), files.path("db"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let (id1, u1) = record_mock(&mut a, "a");
    let (id2, u2) = record_mock(&mut a, "b");
    let (id3, u3) = record_interrupted(&mut a, "c");
    let info = a.export_bundle(&[id1, id2, id1, id3], &bundle, BundleOptions { redact: false }).unwrap();
    assert_eq!(info.runs.len(), 3);
    let mut b = open_file(&b_path);
    let out = b.import_bundle(&bundle).unwrap();
    assert_eq!(out.imported.len(), 3);
    assert!(out.skipped_existing.is_empty() && out.skipped_unfinished.is_empty());
    for (uuid, old) in [(&u1, id1), (&u2, id2), (&u3, id3)] {
        let new = out.imported.iter().find(|(u, _)| u == uuid).unwrap().1;
        assert_eq!(run_columns(&a_path, uuid, SAME_COLS), run_columns(&b_path, uuid, SAME_COLS));
        assert_eq!(children(&a, old), children(&b, new));
        let (pid, created): (Option<i64>, Option<i64>) = raw(&b_path)
            .query_row("SELECT owner_pid, owner_created FROM runs WHERE uuid = ?1", [uuid], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap();
        assert_eq!((pid, created), (None, None));
        assert_eq!(b.get_run(new).unwrap().row.ops_unit.as_deref(), Some("MiB"));
    }
    // Crash report: equal after the post-mortem step is marked done.
    let crash = |p: &Path| -> Value {
        let s: String = raw(p).query_row("SELECT crash_json FROM runs WHERE uuid = ?1", [&u3], |r| r.get(0)).unwrap();
        serde_json::from_str(&s).unwrap()
    };
    let mut want = crash(&a_path);
    want["post_mortem_checked"] = json!(true);
    assert_eq!(crash(&b_path), want);
    let req = CompareRequest { labels: vec!["a".into(), "b".into()], ..CompareRequest::default() };
    assert!(b.compare(&req).is_ok());
}

#[test]
fn bundle_reimport_skips_existing_and_unfinished() {
    let mut files = Files::default();
    let (b_path, bundle) = (files.path("db"), files.path("sbrun"));
    let mut a = Store::open_in_memory().unwrap();
    let (id1, u1) = record_mock(&mut a, "a");
    let (id2, u2) = record_mock(&mut a, "b");
    a.export_bundle(&[id1, id2], &bundle, BundleOptions::default()).unwrap();
    let mut b = open_file(&b_path);
    assert_eq!(b.import_bundle(&bundle).unwrap().imported.len(), 2);
    let before = counts(&b_path);
    let again = b.import_bundle(&bundle).unwrap();
    assert!(again.imported.is_empty());
    assert_eq!(again.skipped_existing, vec![u1.clone(), u2.clone()]);
    assert_eq!(counts(&b_path), before);
    // A bundle row without a status is skipped, not imported.
    raw(&bundle).execute("UPDATE runs SET status = NULL WHERE uuid = ?1", [&u2]).unwrap();
    let mut c = Store::open_in_memory().unwrap();
    let out = c.import_bundle(&bundle).unwrap();
    assert_eq!(out.imported.len(), 1);
    assert_eq!(out.skipped_unfinished, vec![u2]);
}

#[test]
fn bundle_export_failures_leave_nothing_behind() {
    let mut files = Files::default();
    let (out, existing) = (files.path("sbrun"), files.path("sbrun"));
    let mut a = Store::open_in_memory().unwrap();
    let (done, _) = record_mock(&mut a, "a");
    let (open, _) = record_unfinished(&mut a, "u");
    let m = bundle_msg(a.export_bundle(&[done, open], &out, BundleOptions::default()).unwrap_err());
    assert!(m.contains(&format!("run {open} has not finished")), "{m}");
    assert!(!out.exists());
    no_partial(&out);
    assert!(matches!(a.export_bundle(&[done, 999], &out, BundleOptions::default()), Err(StoreError::NotFound(999))));
    assert!(!out.exists());
    no_partial(&out);
    let m = bundle_msg(a.export_bundle(&[], &out, BundleOptions::default()).unwrap_err());
    assert!(m.contains("no runs"), "{m}");
    std::fs::write(&existing, b"keep me").unwrap();
    let m = bundle_msg(a.export_bundle(&[done], &existing, BundleOptions::default()).unwrap_err());
    assert!(m.contains("already exists"), "{m}");
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep me");
    no_partial(&existing);
}

#[test]
fn bundle_export_is_a_single_file_and_info_matches() {
    let mut files = Files::default();
    let bundle = files.path("sbrun");
    let mut a = Store::open_in_memory().unwrap();
    let (id1, u1) = record_mock(&mut a, "a");
    let (id2, u2) = record_interrupted(&mut a, "b");
    let info = a.export_bundle(&[id1, id2], &bundle, BundleOptions::default()).unwrap();
    for suffix in ["-wal", "-shm", "-journal", ".partial"] {
        let mut s = bundle.clone().into_os_string();
        s.push(suffix);
        assert!(!PathBuf::from(s).exists(), "sibling {suffix}");
    }
    let mode: String = raw(&bundle).query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
    assert_eq!(mode, "delete");
    let read = read_bundle_info(&bundle).unwrap();
    assert_eq!(read, info);
    assert_eq!((read.bundle_version, read.schema_version, read.redacted), (BUNDLE_VERSION, 10, true));
    let idx: i64 = raw(&bundle)
        .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='telemetry_by_time'", [], |r| r.get(0))
        .unwrap();
    assert_eq!(idx, 1);
    assert_eq!(read.app_version, env!("CARGO_PKG_VERSION"));
    let listed: Vec<(i64, &str, Option<&str>)> =
        read.runs.iter().map(|r| (r.id, r.uuid.as_str(), r.status.as_deref())).collect();
    assert_eq!(listed, vec![(id1, u1.as_str(), Some("completed")), (id2, u2.as_str(), Some("interrupted"))]);
    let fmt: String =
        raw(&bundle).query_row("SELECT value FROM bundle_meta WHERE key = 'format'", [], |r| r.get(0)).unwrap();
    assert_eq!(fmt, BUNDLE_FORMAT);
}

/// Rewrite the given run's text fields so they carry a user-profile path with the marker user name.
fn plant_marker(path: &Path, id: i64) {
    let c = raw(path);
    let dir = format!(r#"{{"dir":"C:\\Users\\{MARKER}\\stress","size":1}}"#);
    c.execute("UPDATE runs SET spec_json = ?1, resolved_params_json = ?1 WHERE id = ?2", params![dir, id]).unwrap();
    let sys = format!(r#"{{"schema":1,"pawnio":{{"lib_path":"C:\\Users\\{MARKER}\\PawnIO.dll"}}}}"#);
    c.execute("UPDATE runs SET system_json = ?1 WHERE id = ?2", params![sys, id]).unwrap();
    let crash = format!(r#"{{"cause":"process_exit","detected_at":"2026-01-01T00:00:00+00:00","detail":"C:\\Users\\{MARKER}\\x"}}"#);
    c.execute("UPDATE runs SET crash_json = ?1 WHERE id = ?2", params![crash, id]).unwrap();
    let ev = format!(r#"{{"p":"C:\\Users\\{MARKER}\\e"}}"#);
    c.execute(
        "UPDATE events SET detail_json = ?1 WHERE rowid = (SELECT MIN(rowid) FROM events WHERE run_id = ?2)",
        params![ev, id],
    )
    .unwrap();
    let extra = format!(r#"[{{"name":"p","unit":"C:\\Users\\{MARKER}\\i","value":1.0}}]"#);
    c.execute(
        "UPDATE iterations SET extra_json = ?1 WHERE rowid = (SELECT MIN(rowid) FROM iterations WHERE run_id = ?2)",
        params![extra, id],
    )
    .unwrap();
}

fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

fn text_of(path: &Path, sql: &str, id: i64) -> String {
    raw(path).query_row(sql, [id], |r| r.get(0)).unwrap()
}

#[test]
fn bundle_redaction_keeps_secrets_out_of_the_file_bytes() {
    let mut files = Files::default();
    let (a_path, red, plain) = (files.path("db"), files.path("sbrun"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let (id, _) = record_mock(&mut a, "a");
    plant_marker(&a_path, id);

    let info = a.export_bundle(&[id], &red, BundleOptions::default()).unwrap();
    assert!(info.redacted);
    let meta: String = raw(&red).query_row("SELECT value FROM bundle_meta WHERE key = 'redacted'", [], |r| r.get(0)).unwrap();
    assert_eq!(meta, "true");
    for col in ["spec_json", "resolved_params_json"] {
        let v: Value = serde_json::from_str(&text_of(&red, &format!("SELECT {col} FROM runs WHERE id = ?1"), id)).unwrap();
        assert_eq!(v, json!({"dir": REDACTED, "size": 1}), "{col}");
    }
    let sys: Value = serde_json::from_str(&text_of(&red, "SELECT system_json FROM runs WHERE id = ?1", id)).unwrap();
    assert_eq!(sys["pawnio"]["lib_path"], REDACTED);
    let crash: Value = serde_json::from_str(&text_of(&red, "SELECT crash_json FROM runs WHERE id = ?1", id)).unwrap();
    assert_eq!(crash["detail"], r"%USERPROFILE%\x");
    assert_eq!(crash["post_mortem_checked"], true);
    let events = raw(&red)
        .prepare("SELECT detail_json FROM events WHERE run_id = ?1")
        .unwrap()
        .query_map([id], |r| r.get::<_, String>(0))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(events.iter().any(|d| d.contains("%USERPROFILE%")), "{events:?}");
    let extra = text_of(&red, "SELECT extra_json FROM iterations WHERE run_id = ?1 AND extra_json LIKE '%USERPROFILE%'", id);
    assert!(extra.contains(r"%USERPROFILE%\\i"), "{extra}");
    let bytes = std::fs::read(&red).unwrap();
    assert!(!contains_bytes(&bytes, MARKER.as_bytes()), "marker leaked into the redacted bundle");

    let info = a.export_bundle(&[id], &plain, BundleOptions { redact: false }).unwrap();
    assert!(!info.redacted);
    let v: Value = serde_json::from_str(&text_of(&plain, "SELECT spec_json FROM runs WHERE id = ?1", id)).unwrap();
    assert_eq!(v["dir"], format!(r"C:\Users\{MARKER}\stress"));
    let sys: Value = serde_json::from_str(&text_of(&plain, "SELECT system_json FROM runs WHERE id = ?1", id)).unwrap();
    assert_eq!(sys["pawnio"]["lib_path"], format!(r"C:\Users\{MARKER}\PawnIO.dll"));
    let bytes = std::fs::read(&plain).unwrap();
    assert!(contains_bytes(&bytes, MARKER.as_bytes()), "the byte check must be able to see the marker");
}

#[test]
fn bundle_redaction_strips_a_benchmark_storage_dir_from_devices_json() {
    const OUTSIDE: &str = "SbOutsideDirMarker";
    let mut files = Files::default();
    let (a_path, red, plain) = (files.path("db"), files.path("sbrun"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let outside = format!(r"D:\{OUTSIDE}");
    let inside = format!(r"C:\Users\{MARKER}\bench");
    let part = |key: &str, dir: &str| {
        json!({"key": key, "workload": "storage.seq", "version": "1", "params": {"dir": dir, "size": 7}})
    };
    let info = json!({"parts": [part("a", &outside), part("b", &inside)], "info": null});
    let id = {
        let mut rec = a.recorder();
        let id = rec.record(&started("bench")).unwrap().unwrap();
        rec.record(&RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 2, info }).unwrap();
        rec.record(&RunEvent::Finished(summary())).unwrap();
        rec.finish().unwrap();
        id
    };

    a.export_bundle(&[id], &red, BundleOptions::default()).unwrap();
    let d: Value = serde_json::from_str(&text_of(&red, "SELECT devices_json FROM runs WHERE id = ?1", id)).unwrap();
    for (i, key) in ["a", "b"].into_iter().enumerate() {
        let p = &d["workload"]["parts"][i];
        assert_eq!(p["params"]["dir"], REDACTED, "part {key}");
        assert_eq!(p["params"]["size"], 7, "part {key}");
        assert_eq!((p["key"].as_str(), p["workload"].as_str()), (Some(key), Some("storage.seq")));
    }
    let bytes = std::fs::read(&red).unwrap();
    assert!(!contains_bytes(&bytes, OUTSIDE.as_bytes()), "outside storage dir leaked into the redacted bundle");
    assert!(!contains_bytes(&bytes, MARKER.as_bytes()), "profile dir leaked into the redacted bundle");

    a.export_bundle(&[id], &plain, BundleOptions { redact: false }).unwrap();
    let d: Value = serde_json::from_str(&text_of(&plain, "SELECT devices_json FROM runs WHERE id = ?1", id)).unwrap();
    assert_eq!(d["workload"]["parts"][0]["params"]["dir"], outside);
    assert_eq!(d["workload"]["parts"][1]["params"]["dir"], inside);
}

#[test]
fn bundle_info_rejects_foreign_and_hostile_files() {
    let mut files = Files::default();
    let (db, bundle, missing) = (files.path("db"), files.path("sbrun"), files.path("sbrun"));
    drop(open_file(&db));
    assert!(bundle_msg(read_bundle_info(&db).unwrap_err()).contains("not a Stressbench bundle"));

    let mut a = Store::open_in_memory().unwrap();
    let (id, _) = record_mock(&mut a, "a");
    a.export_bundle(&[id], &bundle, BundleOptions::default()).unwrap();

    assert!(bundle_msg(read_bundle_info(&missing).unwrap_err()).contains("not found"));
    assert!(!missing.exists());

    let newer = files.path("sbrun");
    a.export_bundle(&[id], &newer, BundleOptions::default()).unwrap();
    raw(&newer).execute("UPDATE bundle_meta SET value = '99' WHERE key = 'bundle_version'", []).unwrap();
    let m = bundle_msg(read_bundle_info(&newer).unwrap_err());
    assert!(m.contains("newer"), "{m}");

    let junk = files.path("sbrun");
    std::fs::write(&junk, vec![b'x'; 4096]).unwrap();
    assert!(bundle_msg(read_bundle_info(&junk).unwrap_err()).contains("not a Stressbench bundle"));

    raw(&bundle).execute_batch("CREATE TRIGGER t AFTER INSERT ON events BEGIN SELECT 1; END").unwrap();
    let m = bundle_msg(read_bundle_info(&bundle).unwrap_err());
    assert!(m.contains("corrupt bundle"), "{m}");
    let mut b = Store::open_in_memory().unwrap();
    assert!(bundle_msg(b.import_bundle(&bundle).unwrap_err()).contains("corrupt bundle"));
}

const V1_DDL: &str = "
CREATE TABLE runs(id INTEGER PRIMARY KEY, uuid TEXT UNIQUE NOT NULL, workload_id TEXT NOT NULL,
    workload_version TEXT NOT NULL, contract_version INTEGER NOT NULL, mode TEXT NOT NULL, label TEXT,
    threads INTEGER NOT NULL, spec_json TEXT NOT NULL, resolved_params_json TEXT NOT NULL,
    channels_json TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, status TEXT, summary_json TEXT);
CREATE TABLE iterations(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, repeat INTEGER NOT NULL,
    worker INTEGER NOT NULL, idx INTEGER NOT NULL, t_start_ns INTEGER NOT NULL, duration_ns INTEGER NOT NULL,
    ops INTEGER NOT NULL, bytes INTEGER NOT NULL, extra_json TEXT);
CREATE INDEX iterations_by_run ON iterations(run_id, repeat, worker, idx);
CREATE TABLE telemetry(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, t_ns INTEGER NOT NULL,
    channel TEXT NOT NULL, value REAL NOT NULL);
CREATE INDEX telemetry_by_run ON telemetry(run_id, channel, t_ns);
CREATE TABLE events(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, t_ns INTEGER NOT NULL,
    kind TEXT NOT NULL, detail_json TEXT NOT NULL);
ALTER TABLE runs ADD COLUMN system_json TEXT; ALTER TABLE runs ADD COLUMN affinity_json TEXT;
ALTER TABLE iterations ADD COLUMN lp_group INTEGER; ALTER TABLE iterations ADD COLUMN lp_number INTEGER;
ALTER TABLE runs ADD COLUMN devices_json TEXT;
";

/// A hand-built bundle at schema v4 (before the ops_unit column) with one finished run, at `old`.
fn old_schema_bundle(old: &Path) {
    {
        let c = raw(old);
        c.execute_batch(V1_DDL).unwrap();
        c.execute_batch(
            "CREATE TABLE bundle_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO bundle_meta VALUES ('format', 'stressbench-bundle'), ('bundle_version', '1'),
                ('created_at', '2026-01-01T00:00:00+00:00'), ('app_version', '0.0.1'), ('redacted', 'false');
             INSERT INTO runs(id, uuid, workload_id, workload_version, contract_version, mode, label, threads, spec_json,
                resolved_params_json, channels_json, started_at, finished_at, status)
                VALUES (7, 'old-uuid', 'test.mem', '1', 1, 'bench', 'old', 2, '{}', '{}', '[]',
                        '2026-01-01T00:00:00+00:00', '2026-01-01T00:01:00+00:00', 'completed');
             INSERT INTO iterations VALUES (7, 0, 0, 0, 0, 5, 3, 24, NULL, NULL, NULL), (7, 0, 0, 1, 5, 5, 3, 24, '[]', 0, 1);
             INSERT INTO telemetry VALUES (7, 10, 'c1', 1.5), (7, 20, 'c1', 2);
             INSERT INTO events VALUES (7, 1, 'repeat_started', '{}');
             PRAGMA user_version = 4;",
        )
        .unwrap();
    }
}

#[test]
fn bundle_older_schema_imports_through_a_temp_copy() {
    let mut files = Files::default();
    let old = files.path("sbrun");
    old_schema_bundle(&old);
    let info = read_bundle_info(&old).unwrap();
    assert_eq!((info.schema_version, info.runs.len()), (4, 1));
    let mut b = Store::open_in_memory().unwrap();
    let out = b.import_bundle(&old).unwrap();
    assert_eq!(out.imported.len(), 1);
    let new = out.imported[0].1;
    let c = b.run_counts(new).unwrap();
    assert_eq!((c.iterations, c.telemetry, c.events), (2, 2, 1));
    // Runs bundled before schema v10 have no unit; the migrated copy adds the column.
    let row = b.get_run(new).unwrap().row;
    assert_eq!((row.ops_unit.as_deref(), row.unit()), (None, "ops"));
    let v: i64 = raw(&old).query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
    assert_eq!(v, 4);
    assert_no_temp_copy();
}

/// Assert no `stressbench-import-<this pid>-*` temp copy remains. Every import makes one, and tests run in parallel
/// threads of this process, so allow a concurrent import a moment to finish and clean up.
fn assert_no_temp_copy() {
    let prefix = format!("stressbench-import-{}-", std::process::id());
    let mut left = Vec::new();
    for _ in 0..100 {
        left = std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
            .collect::<Vec<_>>();
        if left.is_empty() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("temp copy left behind: {left:?}");
}

#[test]
fn bundle_read_only_file_imports_and_is_left_untouched() {
    let mut files = Files::default();
    let (a_path, b_path, bundle) = (files.path("db"), files.path("db"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let (id1, _) = record_mock(&mut a, "a");
    let (id2, _) = record_mock(&mut a, "b");
    a.export_bundle(&[id1, id2], &bundle, BundleOptions { redact: false }).unwrap();
    let before = std::fs::read(&bundle).unwrap();
    let mut perm = std::fs::metadata(&bundle).unwrap().permissions();
    perm.set_readonly(true);
    std::fs::set_permissions(&bundle, perm).unwrap();
    let mut b = open_file(&b_path);
    let res = b.import_bundle(&bundle);
    // Clear read-only before asserting so cleanup works even on failure.
    #[allow(clippy::permissions_set_readonly_false)] // test cleanup only: the file is a temp bundle we created
    {
        let mut perm = std::fs::metadata(&bundle).unwrap().permissions();
        perm.set_readonly(false);
        std::fs::set_permissions(&bundle, perm).unwrap();
    }
    assert_eq!(res.unwrap().imported.len(), 2);
    assert_eq!(std::fs::read(&bundle).unwrap(), before);
    assert_no_temp_copy();
}

#[test]
fn bundle_untrusted_content_is_rejected_without_a_partial_import() {
    type Tamper = (&'static str, &'static str);
    let cases: [Tamper; 5] = [
        ("threads as text", "UPDATE runs SET threads = 'abc'"),
        ("iteration type", "UPDATE iterations SET t_start_ns = 'x' WHERE rowid = (SELECT MIN(rowid) FROM iterations)"),
        ("spec shape", "UPDATE runs SET spec_json = '[]'"),
        ("telemetry type", "UPDATE telemetry SET value = 'x' WHERE rowid = (SELECT MIN(rowid) FROM telemetry)"),
        ("event json", "UPDATE events SET detail_json = 'not json'"),
    ];
    for (name, sql) in cases {
        let mut files = Files::default();
        let (b_path, bundle) = (files.path("db"), files.path("sbrun"));
        let mut a = Store::open_in_memory().unwrap();
        let (id1, _) = record_mock(&mut a, "a");
        a.export_bundle(&[id1], &bundle, BundleOptions::default()).unwrap();
        raw(&bundle).execute(sql, []).unwrap();
        let mut b = open_file(&b_path);
        let (keep, _) = record_mock(&mut b, "keep");
        let before = counts(&b_path);
        let m = bundle_msg(b.import_bundle(&bundle).unwrap_err());
        assert!(m.contains("corrupt bundle"), "{name}: {m}");
        assert_eq!(counts(&b_path), before, "{name}: store changed");
        assert!(b.get_run(keep).is_ok());
        // Nothing stays attached or locked: a good import still works.
        let good = files.path("sbrun");
        a.export_bundle(&[id1], &good, BundleOptions::default()).unwrap();
        assert_eq!(b.import_bundle(&good).unwrap().imported.len(), 1, "{name}");
    }
}

const RESTART_CRASH: &str = r#"{"cause":"system_restart","detected_at":"2026-01-01T00:10:00+00:00","last_activity_at":"2026-01-01T00:05:00+00:00","boot_time":"2026-01-01T00:08:00+00:00","post_mortem_checked":false}"#;

#[test]
fn bundle_import_never_searches_the_local_event_log_for_a_foreign_crash() {
    let mut files = Files::default();
    let (a_path, b_path, bundle) = (files.path("db"), files.path("db"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let (id, uuid) = record_mock(&mut a, "a");
    raw(&a_path)
        .execute("UPDATE runs SET status = 'interrupted', crash_json = ?1 WHERE id = ?2", params![RESTART_CRASH, id])
        .unwrap();
    a.export_bundle(&[id], &bundle, BundleOptions::default()).unwrap();
    let mut b = open_file(&b_path);
    let new = b.import_bundle(&bundle).unwrap().imported[0].1;
    let crash_of = |p: &Path| -> String {
        raw(p).query_row("SELECT crash_json FROM runs WHERE id = ?1", [new], |r| r.get(0)).unwrap()
    };
    let before = crash_of(&b_path);
    assert_eq!(serde_json::from_str::<Value>(&before).unwrap()["post_mortem_checked"], true);
    let probe = FakeProbe::new();
    assert!(b.fill_post_mortem(&probe, 10).unwrap().is_empty());
    assert_eq!(probe.post_mortem_calls.get(), 0);
    assert_eq!(crash_of(&b_path), before);
    // Control: without the neutralisation the same row would have been searched.
    raw(&b_path).execute("UPDATE runs SET crash_json = ?1 WHERE id = ?2", params![RESTART_CRASH, new]).unwrap();
    assert_eq!(b.fill_post_mortem(&probe, 10).unwrap().len(), 1);
    assert_eq!(probe.post_mortem_calls.get(), 1);
    assert_eq!(b.get_run(new).unwrap().row.uuid, uuid);
}

#[test]
fn bundle_can_be_opened_as_a_database_and_stays_importable() {
    let mut files = Files::default();
    let (a_path, bundle, b_path) = (files.path("db"), files.path("sbrun"), files.path("db"));
    let mut a = open_file(&a_path);
    let (id1, u1) = record_mock(&mut a, "a");
    let (id2, u2) = record_interrupted(&mut a, "b");
    raw(&a_path)
        .execute("UPDATE runs SET crash_json = ?1 WHERE id = ?2", params![RESTART_CRASH, id2])
        .unwrap();
    a.export_bundle(&[id1, id2], &bundle, BundleOptions::default()).unwrap();
    let before = {
        let mut s = open_file(&bundle);
        let probe = FakeProbe::new();
        assert!(s.reconcile_interrupted(&probe).unwrap().is_empty());
        assert!(s.fill_post_mortem(&probe, 10).unwrap().is_empty());
        assert_eq!(probe.post_mortem_calls.get(), 0);
        s.list_runs(10).unwrap().len()
    };
    assert_eq!(before, 2);
    let info = read_bundle_info(&bundle).unwrap();
    assert_eq!(info.runs.len(), 2);
    let mut b = open_file(&b_path);
    let out = b.import_bundle(&bundle).unwrap();
    let got: Vec<&str> = out.imported.iter().map(|(u, _)| u.as_str()).collect();
    assert_eq!(got, vec![u1.as_str(), u2.as_str()]);
}

#[test]
fn bundle_unique_path_picks_the_next_free_name() {
    let dir = std::env::temp_dir().join(format!("stressbench-bundle-dir-{}", uuid::Uuid::new_v4()));
    let first = unique_bundle_path(&dir, "stressbench-run-1").unwrap();
    assert_eq!(first, dir.join("stressbench-run-1.sbrun"));
    std::fs::write(&first, b"x").unwrap();
    assert_eq!(unique_bundle_path(&dir, "stressbench-run-1").unwrap(), dir.join("stressbench-run-1-2.sbrun"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bundle_keeps_the_persisted_page_kind_with_redaction() {
    let mut files = Files::default();
    let (a_path, b_path, bundle) = (files.path("db"), files.path("db"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let id = {
        let mut rec = a.recorder();
        let id = rec.record(&started("pk")).unwrap().unwrap();
        for (w, v) in [(0u32, 1.0), (1, 0.0)] {
            rec.record(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: w,
                index: u64::from(w),
                t_start_ns: 10,
                duration_ns: 5,
                ops: 1,
                bytes: 0,
                extra: vec![Metric { name: "large_pages".into(), unit: "bool".into(), value: v }],
                lp: None,
            }))
            .unwrap();
        }
        rec.record(&RunEvent::Finished(summary())).unwrap();
        rec.finish().unwrap();
        id
    };
    a.export_bundle(&[id], &bundle, BundleOptions { redact: true }).unwrap();
    let mut b = open_file(&b_path);
    let out = b.import_bundle(&bundle).unwrap();
    let new = out.imported[0].1;
    let d: Value = serde_json::from_str(&b.get_run(new).unwrap().devices_json.expect("devices_json")).unwrap();
    assert_eq!(d["page_kind"], json!("mixed 1/2"));
}

#[test]
fn bundle_export_of_a_suite_step_drops_the_suite_link() {
    let mut files = Files::default();
    let (a_path, b_path, bundle) = (files.path("db"), files.path("db"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let suite = a
        .begin_suite(&store::NewSuite {
            uuid: uuid::Uuid::new_v4().to_string(),
            name: "s".into(),
            label: None,
            definition_json: "{}".into(),
            planned_steps: 1,
        })
        .unwrap();
    let (id, uuid) = {
        let mut rec = a.recorder_for_suite(suite, 1);
        let id = rec.record(&started("step")).unwrap().unwrap();
        rec.record(&RunEvent::Finished(summary())).unwrap();
        rec.finish().unwrap();
        (id, a.get_run(id).unwrap().row.uuid)
    };
    let linked: Option<i64> =
        raw(&a_path).query_row("SELECT suite_id FROM runs WHERE id = ?1", [id], |r| r.get(0)).unwrap();
    assert_eq!(linked, Some(suite));
    a.export_bundle(&[id], &bundle, BundleOptions { redact: false }).unwrap();
    let mut b = open_file(&b_path);
    let out = b.import_bundle(&bundle).unwrap();
    assert_eq!(out.imported.len(), 1);
    let (suite_id, suite_step): (Option<i64>, Option<i64>) = raw(&b_path)
        .query_row("SELECT suite_id, suite_step FROM runs WHERE uuid = ?1", [&uuid], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap();
    assert_eq!((suite_id, suite_step), (None, None));
    assert_eq!(count(&b_path, "suites"), 0);
}

/// Exports two finished runs into a fresh bundle file; returns its path.
fn two_run_bundle(files: &mut Files) -> PathBuf {
    let (a_path, bundle) = (files.path("db"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let (id1, _) = record_mock(&mut a, "a");
    let (id2, _) = record_mock(&mut a, "b");
    a.export_bundle(&[id1, id2], &bundle, BundleOptions { redact: false }).unwrap();
    bundle
}

fn assert_no_siblings(bundle: &Path) {
    for suffix in ["-wal", "-shm", "-journal"] {
        let mut s = bundle.as_os_str().to_owned();
        s.push(suffix);
        assert!(!PathBuf::from(&s).exists(), "{suffix} sibling created next to the bundle");
    }
}

#[test]
fn open_bundle_reads_without_touching_the_file() {
    let mut files = Files::default();
    let bundle = two_run_bundle(&mut files);
    let before = std::fs::read(&bundle).unwrap();
    let mtime = std::fs::metadata(&bundle).unwrap().modified().unwrap();
    {
        let s = Store::open_bundle(&bundle).unwrap();
        let runs = s.list_runs(10).unwrap();
        assert_eq!(runs.len(), 2);
        let ids: Vec<i64> = runs.iter().map(|r| r.id).collect();
        let req = CompareRequest { run_ids: ids, ..CompareRequest::default() };
        assert!(s.compare(&req).is_ok());
    }
    assert_eq!(std::fs::read(&bundle).unwrap(), before);
    assert_eq!(std::fs::metadata(&bundle).unwrap().modified().unwrap(), mtime);
    assert_no_siblings(&bundle);
}

#[test]
fn open_bundle_opens_a_read_only_file() {
    let mut files = Files::default();
    let bundle = two_run_bundle(&mut files);
    let before = std::fs::read(&bundle).unwrap();
    let mut perm = std::fs::metadata(&bundle).unwrap().permissions();
    perm.set_readonly(true);
    std::fs::set_permissions(&bundle, perm).unwrap();
    let res = Store::open_bundle(&bundle).and_then(|s| s.list_runs(10));
    // Clear read-only before asserting so cleanup works even on failure.
    #[allow(clippy::permissions_set_readonly_false)] // test cleanup only: the file is a temp bundle we created
    {
        let mut perm = std::fs::metadata(&bundle).unwrap().permissions();
        perm.set_readonly(false);
        std::fs::set_permissions(&bundle, perm).unwrap();
    }
    assert_eq!(res.unwrap().len(), 2);
    assert_eq!(std::fs::read(&bundle).unwrap(), before);
    assert_no_siblings(&bundle);
}

#[test]
fn open_bundle_migrates_an_older_schema_on_its_copy_only() {
    let mut files = Files::default();
    let old = files.path("sbrun");
    old_schema_bundle(&old);
    let before = std::fs::read(&old).unwrap();
    {
        let s = Store::open_bundle(&old).unwrap();
        let runs = s.list_runs(10).unwrap();
        assert_eq!(runs.len(), 1);
        // The migrated copy has the ops_unit column (unit unset for a v4 run).
        assert_eq!((runs[0].ops_unit.as_deref(), runs[0].unit()), (None, "ops"));
        assert_eq!(s.run_counts(runs[0].id).unwrap().iterations, 2);
    }
    assert_eq!(std::fs::read(&old).unwrap(), before);
    let v: i64 = raw(&old).query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
    assert_eq!(v, 4);
}

#[test]
fn open_bundle_refuses_a_plain_database_and_a_missing_path() {
    let mut files = Files::default();
    let (db, renamed, missing) = (files.path("db"), files.path("sbrun"), files.path("sbrun"));
    let mut a = open_file(&db);
    record_mock(&mut a, "a");
    drop(a);
    // A store database has no bundle_meta; copy its bytes after a checkpoint so the main file holds the data.
    raw(&db).execute_batch("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    std::fs::copy(&db, &renamed).unwrap();
    let e = Store::open_bundle(&renamed).err().expect("a store database is not a bundle");
    assert!(bundle_msg(e).contains("not a Stressbench bundle"));
    assert_no_siblings(&renamed);
    assert!(Store::open_bundle(&missing).is_err());
    assert!(!missing.exists(), "a missing path must not be created");
    // Random bytes with the bundle extension.
    let junk = files.path("sbrun");
    std::fs::write(&junk, b"this is not a database at all, just some text padding ".repeat(100)).unwrap();
    assert!(Store::open_bundle(&junk).is_err());
}

#[test]
fn open_bundle_leaves_an_unfinished_run_unfinished() {
    let mut files = Files::default();
    let (a_path, bundle) = (files.path("db"), files.path("sbrun"));
    let mut a = open_file(&a_path);
    let (done, _) = record_mock(&mut a, "a");
    // `record_unfinished` shows the shape of such a run in a live store; a bundle only exports finished runs, so the
    // run's status is cleared in the exported file by hand.
    record_unfinished(&mut a, "b");
    a.export_bundle(&[done], &bundle, BundleOptions { redact: false }).unwrap();
    raw(&bundle).execute("UPDATE runs SET status = NULL, finished_at = NULL", []).unwrap();
    let before = std::fs::read(&bundle).unwrap();
    let s = Store::open_bundle(&bundle).unwrap();
    let runs = s.list_runs(10).unwrap();
    assert_eq!(runs.len(), 1);
    assert!(runs[0].status.is_none(), "{:?}", runs[0].status);
    drop(s);
    assert_eq!(std::fs::read(&bundle).unwrap(), before);
}

#[test]
fn open_bundle_picks_up_a_wal_sibling() {
    let mut files = Files::default();
    let (bundle, wal_src) = (files.path("sbrun"), files.path("db"));
    // Build a WAL-mode bundle whose newest run lives only in the -wal file: keep the connection open (so no
    // checkpoint happens on close), snapshot the main file and the -wal, then read the snapshot.
    let mut a = open_file(&wal_src);
    let (id, _) = record_mock(&mut a, "a");
    a.export_bundle(&[id], &bundle, BundleOptions { redact: false }).unwrap();
    let c = raw(&bundle);
    let mode: String = c.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0)).unwrap();
    assert_eq!(mode.to_lowercase(), "wal");
    c.execute("UPDATE runs SET label = 'from-the-wal'", []).unwrap();
    let wal = {
        let mut w = bundle.as_os_str().to_owned();
        w.push("-wal");
        PathBuf::from(w)
    };
    assert!(wal.exists() && std::fs::metadata(&wal).unwrap().len() > 0, "the update must sit in the -wal");
    let snap = files.path("sbrun");
    std::fs::copy(&bundle, &snap).unwrap();
    let mut snap_wal = snap.as_os_str().to_owned();
    snap_wal.push("-wal");
    std::fs::copy(&wal, PathBuf::from(snap_wal)).unwrap();
    drop(c);
    let s = Store::open_bundle(&snap).unwrap();
    let runs = s.list_runs(10).unwrap();
    assert_eq!(runs[0].label.as_deref(), Some("from-the-wal"));
}
