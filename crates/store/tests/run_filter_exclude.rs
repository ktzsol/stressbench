//! `RunFilter::exclude_statuses` / `exclude_workloads`, `Store::count_runs` and `Store::workload_ids`.

use engine::{RunEvent, RunSpec};
use serde_json::json;
use std::path::PathBuf;
use store::{RunFilter, RunId, Store};
use workload_api::*;

struct TempDb(PathBuf);

impl TempDb {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("stressbench-exclude-{}.db", uuid::Uuid::new_v4())))
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        for suffix in ["", "-wal", "-shm"] {
            let mut p = self.0.clone().into_os_string();
            p.push(suffix);
            let _ = std::fs::remove_file(PathBuf::from(p));
        }
    }
}

fn descriptor(id: &str) -> Descriptor {
    Descriptor {
        id: id.into(),
        version: "1.0.0".into(),
        class: WorkloadClass::Cpu,
        name: id.into(),
        description: id.into(),
        stresses: Vec::new(),
        params_schema: json!({"type":"object","additionalProperties":false,"properties":{}}),
        default_params: json!({}),
        ops_unit: "ops".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

/// Records one started-but-unfinished run of workload `wl` (status NULL).
fn add_run(store: &mut Store, wl: &str) -> RunId {
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new(wl, Mode::Bench),
            descriptor: descriptor(wl),
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("run id");
    rec.finish().expect("finish");
    id
}

/// Writes `status` (None = NULL) straight into the file, so a status this build does not know can be stored.
fn set_status(db: &TempDb, id: RunId, status: Option<&str>) {
    let c = rusqlite::Connection::open(&db.0).expect("raw open");
    c.execute("UPDATE runs SET status = ?1 WHERE id = ?2", rusqlite::params![status, id]).expect("update");
}

fn ids(store: &Store, f: &RunFilter) -> Vec<RunId> {
    store.list_runs_filtered(f).expect("list").iter().map(|r| r.id).collect()
}

fn excl(statuses: &[Option<&str>]) -> RunFilter {
    RunFilter { exclude_statuses: statuses.iter().map(|s| s.map(str::to_string)).collect(), ..RunFilter::default() }
}

/// One run per status, oldest first: completed, failed, cancelled, unfinished, weird.
fn status_db() -> (TempDb, Store, [RunId; 5]) {
    let db = TempDb::new();
    let mut store = Store::open(&db.0).expect("open");
    let r: [RunId; 5] = std::array::from_fn(|_| add_run(&mut store, "test.mock"));
    set_status(&db, r[0], Some("completed"));
    set_status(&db, r[1], Some("failed"));
    set_status(&db, r[2], Some("cancelled"));
    set_status(&db, r[3], None);
    set_status(&db, r[4], Some("weird"));
    (db, store, r)
}

#[test]
fn excluding_statuses() {
    let (_db, store, [completed, failed, cancelled, unfinished, weird]) = status_db();
    assert_eq!(ids(&store, &RunFilter::default()), vec![weird, unfinished, cancelled, failed, completed]);

    assert_eq!(ids(&store, &excl(&[Some("cancelled")])), vec![weird, unfinished, failed, completed]);
    assert_eq!(ids(&store, &excl(&[Some("cancelled"), Some("failed")])), vec![weird, unfinished, completed]);
    // None alone: the unfinished run (no status) goes, everything else stays
    assert_eq!(ids(&store, &excl(&[None])), vec![weird, cancelled, failed, completed]);
    // None with statuses
    assert_eq!(ids(&store, &excl(&[None, Some("completed"), Some("failed")])), vec![weird, cancelled]);
    // a status this build does not know is kept even when every known status and None are excluded
    let all_known = excl(&[
        Some("completed"),
        Some("completed_with_errors"),
        Some("failed"),
        Some("cancelled"),
        Some("aborted"),
        Some("interrupted"),
        None,
    ]);
    assert_eq!(ids(&store, &all_known), vec![weird]);
    // excluding a status nobody has changes nothing
    assert_eq!(ids(&store, &excl(&[Some("aborted")])).len(), 5);
}

#[test]
fn status_values_are_bound_not_formatted() {
    let (_db, store, r) = status_db();
    let nasty = excl(&[Some("x') OR 1=1 --"), Some("it's")]);
    assert_eq!(ids(&store, &nasty).len(), r.len());
}

#[test]
fn excluding_workloads_and_limit() {
    let db = TempDb::new();
    let mut store = Store::open(&db.0).expect("open");
    let a = add_run(&mut store, "cpu.heat");
    let b = add_run(&mut store, "gpu.ray");
    let c = add_run(&mut store, "gpu.ray");
    let d = add_run(&mut store, "storage.throughput");
    set_status(&db, a, Some("completed"));
    set_status(&db, b, Some("cancelled"));
    set_status(&db, c, Some("completed"));
    set_status(&db, d, Some("completed"));

    let no_gpu = RunFilter { exclude_workloads: vec!["gpu.ray".into()], ..RunFilter::default() };
    assert_eq!(ids(&store, &no_gpu), vec![d, a]);
    let every = ["cpu.heat", "gpu.ray", "storage.throughput"].map(String::from).to_vec();
    let none_left = RunFilter { exclude_workloads: every, ..RunFilter::default() };
    assert!(ids(&store, &none_left).is_empty());
    let unknown = RunFilter { exclude_workloads: vec!["nope".into()], ..RunFilter::default() };
    assert_eq!(ids(&store, &unknown).len(), 4);

    // AND with the status exclusion
    let both = RunFilter {
        exclude_workloads: vec!["storage.throughput".into()],
        exclude_statuses: vec![Some("cancelled".into())],
        ..RunFilter::default()
    };
    assert_eq!(ids(&store, &both), vec![c, a]);

    // the limit counts after the exclusion: 4 runs, exclude 1, limit 2 -> the two newest of the rest
    let limited = RunFilter { exclude_workloads: vec!["storage.throughput".into()], limit: 2, ..RunFilter::default() };
    assert_eq!(ids(&store, &limited), vec![c, b]);
    let limited_status = RunFilter { exclude_statuses: vec![Some("completed".into())], limit: 2, ..RunFilter::default() };
    assert_eq!(ids(&store, &limited_status), vec![b]);
}

#[test]
fn counts_and_distinct_workload_ids() {
    let db = TempDb::new();
    let mut store = Store::open(&db.0).expect("open");
    assert_eq!(store.count_runs().expect("count"), 0);
    assert!(store.workload_ids().expect("ids").is_empty());
    for wl in ["gpu.ray", "cpu.heat", "gpu.ray", "sys.power"] {
        add_run(&mut store, wl);
    }
    assert_eq!(store.count_runs().expect("count"), 4);
    assert_eq!(store.workload_ids().expect("ids"), vec!["cpu.heat", "gpu.ray", "sys.power"]);
    // empty exclusion lists change nothing
    let plain = ids(&store, &RunFilter::default());
    let empty = RunFilter { exclude_statuses: Vec::new(), exclude_workloads: Vec::new(), ..RunFilter::default() };
    assert_eq!(ids(&store, &empty), plain);
    assert_eq!(plain.len(), 4);
}
