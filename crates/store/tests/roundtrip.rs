use engine::{Engine, Registry, RunEvent, RunSpec};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use store::Store;
use telemetry::synthetic::SyntheticProvider;
use workload_api::*;

struct Mock;

impl WorkloadFactory for Mock {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "test.mock".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "mock".into(),
            description: "mock".into(),
            params_schema: json!({"type":"object","additionalProperties":false,"properties":{}}),
            default_params: json!({}),
            ops_unit: "ops".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(MockWl)
    }
}

struct MockWl;

impl Workload for MockWl {
    fn prepare(&mut self, _c: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, _c: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(2));
        Ok(IterationResult { ops: 10, bytes: 80, extra: vec![Metric { name: "m".into(), unit: "u".into(), value: 1.0 }] })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Pass
    }
}

#[test]
fn engine_run_roundtrips_through_store() {
    let mut reg = Registry::new();
    reg.register(Arc::new(Mock)).expect("register");
    let engine = Engine::new(reg);
    let mut spec = RunSpec::new("test.mock", Mode::Bench);
    spec.threads = 2;
    spec.repeats = 2;
    spec.duration = Duration::from_millis(250);
    spec.telemetry_interval = Duration::from_millis(50);
    spec.label = Some("lbl".into());
    let handle = engine.start(spec, vec![Box::new(SyntheticProvider::new(1, 2))]).expect("start");

    let mut store = Store::open_in_memory().expect("open");
    let mut rec = store.recorder();
    let mut id = None;
    let mut summary = None;
    let mut started = None;
    for ev in handle.events().iter() {
        if let RunEvent::Started { system, affinity, .. } = &ev {
            started = Some((system.clone(), affinity.clone()));
        }
        if let Some(i) = rec.record(&ev).expect("record") {
            id = Some(i);
        }
        if let RunEvent::Finished(s) = ev {
            summary = Some(s);
            break;
        }
    }
    rec.finish().expect("finish");
    handle.join();
    let summary = summary.expect("finished");
    let id = id.expect("id");

    let runs = store.list_runs(10).expect("list");
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].status.as_deref(), Some("completed"));
    assert_eq!(runs[0].label.as_deref(), Some("lbl"));
    assert_eq!(runs[0].mode, "bench");
    assert!(runs[0].ops_per_sec_mean.expect("mean") > 0.0);
    let d = store.get_run(id).expect("detail");
    assert_eq!(d.iteration_count as u64, summary.iterations);
    assert!(d.telemetry_count > 0);
    assert!(d.event_count >= 4); // 2 x (repeat_started + repeat_finished)
    assert!(d.summary_json.is_some());
    let (sys, aff) = started.expect("started");
    let stored: engine::SystemInfo = serde_json::from_str(d.system_json.as_deref().expect("system_json")).expect("parse system");
    assert_eq!(stored, sys);
    let stored_aff: Vec<engine::LogicalProcessor> =
        serde_json::from_str(d.affinity_json.as_deref().expect("affinity_json")).expect("parse affinity");
    assert_eq!(stored_aff, aff);
    assert!(stored_aff.is_empty());
    assert!(matches!(store.get_run(999), Err(store::StoreError::NotFound(999))));
}

#[test]
fn event_before_started_is_protocol_error() {
    let mut store = Store::open_in_memory().expect("open");
    let mut rec = store.recorder();
    let ev = RunEvent::RepeatStarted { repeat: 0, t_ns: 0 };
    assert!(matches!(rec.record(&ev), Err(store::StoreError::Protocol(_))));
}

#[test]
fn reopening_file_db_keeps_schema_v3() {
    let path = std::env::temp_dir().join(format!("stressbench-test-{}.db", uuid::Uuid::new_v4()));
    for _ in 0..2 {
        drop(Store::open(&path).expect("open"));
        let c = rusqlite::Connection::open(&path).expect("raw open");
        let v: i64 = c.query_row("PRAGMA user_version", [], |r| r.get(0)).expect("version");
        assert_eq!(v, 3);
    }
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.clone().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn v1_database_migrates_to_v3() {
    let path = std::env::temp_dir().join(format!("stressbench-test-{}.db", uuid::Uuid::new_v4()));
    {
        let c = rusqlite::Connection::open(&path).expect("raw open");
        c.execute_batch(
            "CREATE TABLE runs(id INTEGER PRIMARY KEY, uuid TEXT UNIQUE NOT NULL, workload_id TEXT NOT NULL,
                workload_version TEXT NOT NULL, contract_version INTEGER NOT NULL, mode TEXT NOT NULL, label TEXT,
                threads INTEGER NOT NULL, spec_json TEXT NOT NULL, resolved_params_json TEXT NOT NULL,
                channels_json TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, status TEXT, summary_json TEXT);
             CREATE TABLE iterations(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, repeat INTEGER NOT NULL,
                worker INTEGER NOT NULL, idx INTEGER NOT NULL, t_start_ns INTEGER NOT NULL, duration_ns INTEGER NOT NULL,
                ops INTEGER NOT NULL, bytes INTEGER NOT NULL, extra_json TEXT);
             CREATE TABLE telemetry(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, t_ns INTEGER NOT NULL,
                channel TEXT NOT NULL, value REAL NOT NULL);
             CREATE TABLE events(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, t_ns INTEGER NOT NULL,
                kind TEXT NOT NULL, detail_json TEXT NOT NULL);
             INSERT INTO runs(uuid, workload_id, workload_version, contract_version, mode, threads, spec_json,
                resolved_params_json, channels_json, started_at)
                VALUES ('u1', 'test.mock', '1.0.0', 1, 'stress', 1, '{}', '{}', '[]', '2026-01-01T00:00:00+00:00');
             PRAGMA user_version = 1;",
        )
        .expect("build v1");
    }
    let store = Store::open(&path).expect("open + migrate");
    let d = store.get_run(1).expect("old row readable");
    assert!(d.system_json.is_none());
    assert!(d.affinity_json.is_none());
    drop(store);
    let c = rusqlite::Connection::open(&path).expect("raw open");
    let v: i64 = c.query_row("PRAGMA user_version", [], |r| r.get(0)).expect("version");
    assert_eq!(v, 3);
    drop(c);
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.clone().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}

struct OneHw(Option<telemetry::hwerr::HwError>);

impl telemetry::hwerr::HwErrorSource for OneHw {
    fn name(&self) -> &str {
        "fake"
    }
    fn poll(&mut self) -> Vec<telemetry::hwerr::HwError> {
        self.0.take().into_iter().collect()
    }
}

#[test]
fn hardware_error_event_is_stored() {
    use telemetry::hwerr::{HwComponent, HwError, HwErrorOrigin, HwSeverity};
    let mut reg = Registry::new();
    reg.register(Arc::new(Mock)).expect("register");
    let engine = Engine::new(reg);
    let mut spec = RunSpec::new("test.mock", Mode::Bench);
    spec.threads = 1;
    spec.repeats = 1;
    spec.duration = Duration::from_millis(300);
    spec.telemetry_interval = Duration::from_millis(50);
    let hw = HwError {
        origin: HwErrorOrigin::Mca,
        severity: HwSeverity::Corrected,
        component: HwComponent::ProcessorCore,
        event_id: None,
        record_id: None,
        time_created: None,
        apic_id: Some(4),
        lp: None,
        bank: Some(3),
        mci_status: Some(0x8000_0000_0000_0001),
        mci_addr: None,
        mci_misc: None,
        error_type: None,
        preexisting: false,
        detail: "x".into(),
    };
    let handle = engine.start_with(spec, vec![], vec![Box::new(OneHw(Some(hw.clone())))]).expect("start");
    let mut store = Store::open_in_memory().expect("open");
    let mut rec = store.recorder();
    let mut id = None;
    let mut saw = None;
    for ev in handle.events().iter() {
        if let RunEvent::HardwareError { error, .. } = &ev {
            saw = Some(error.clone());
        }
        if let Some(i) = rec.record(&ev).expect("record") {
            id = Some(i);
        }
        if matches!(ev, RunEvent::Finished(_)) {
            break;
        }
    }
    rec.finish().expect("finish");
    handle.join();
    assert_eq!(saw, Some(hw));
    let d = store.get_run(id.expect("id")).expect("detail");
    assert_eq!(d.event_count, 3); // repeat_started + hardware_error + repeat_finished
    assert_eq!(store.list_runs(1).expect("list")[0].status.as_deref(), Some("completed_with_errors"));
}
