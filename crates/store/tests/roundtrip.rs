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
    for ev in handle.events().iter() {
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
fn reopening_file_db_keeps_schema_v1() {
    let path = std::env::temp_dir().join(format!("stressbench-test-{}.db", uuid::Uuid::new_v4()));
    for _ in 0..2 {
        drop(Store::open(&path).expect("open"));
        let c = rusqlite::Connection::open(&path).expect("raw open");
        let v: i64 = c.query_row("PRAGMA user_version", [], |r| r.get(0)).expect("version");
        assert_eq!(v, 1);
    }
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.clone().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}
