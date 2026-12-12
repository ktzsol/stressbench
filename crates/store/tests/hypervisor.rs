use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use serde_json::json;
use store::compare::CompareRequest;
use store::{Store, StoreError};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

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
        ops_unit: "ops".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

/// A collected-looking SystemInfo (schema 1) with the given hypervisor flag.
fn sys(hypervisor: bool) -> SystemInfo {
    let mut s = SystemInfo { schema: 1, ..SystemInfo::default() };
    s.cpu.hypervisor = hypervisor;
    s
}

/// A never-collected SystemInfo (schema 0): hypervisor state unknown.
fn unknown() -> SystemInfo {
    SystemInfo::default()
}

/// Records a completed run with the given label and system info; returns its id.
fn record(store: &mut Store, label: &str, system: SystemInfo) -> i64 {
    let mut spec = RunSpec::new("test.mem", Mode::Bench);
    spec.label = Some(label.into());
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor(),
            resolved_params: json!({}),
            threads: 2,
            channels: Vec::new(),
            system,
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    let repeats = vec![RepeatSummary {
        repeat: 0,
        wall_ns: 1,
        busy_ns: 1,
        ops: 1,
        bytes: 0,
        ops_per_sec: 100.0,
        iterations: 1,
        errors: 0,
        parts: Vec::new(),
        skipped_parts: Vec::new(),
    }];
    rec.record(&RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 1,
        iterations: 1,
        errors: 0,
        repeats,
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    }))
    .expect("finished");
    rec.finish().expect("finish");
    id
}

fn req(labels: &[&str], allow_mixed: bool) -> CompareRequest {
    CompareRequest { labels: labels.iter().map(|l| l.to_string()).collect(), allow_mixed, ..CompareRequest::default() }
}

/// The MixedConfigs text of a failed compare.
fn mixed_err(store: &Store, labels: &[&str]) -> String {
    match store.compare(&req(labels, false)) {
        Err(e) => match e.error {
            StoreError::MixedConfigs(s) => s,
            other => panic!("expected MixedConfigs, got {other:?}"),
        },
        Ok(_) => panic!("expected MixedConfigs, got Ok"),
    }
}

#[test]
fn with_vs_without_hypervisor_is_mixed_and_regression_agrees() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", sys(true));
    record(&mut store, "b", sys(false));
    let text = mixed_err(&store, &["a", "b"]);
    assert!(text.contains("hypervisor"), "{text}");
    assert!(store.compare(&req(&["a", "b"], true)).expect("allowed").mixed.is_some());
    match store.regression_input(&req(&["a", "b"], false)) {
        Err(e) => assert!(matches!(e.error, StoreError::MixedConfigs(_)), "{e}"),
        Ok(_) => panic!("regression must refuse mixed hypervisor state"),
    }
    let input = store.regression_input(&req(&["a", "b"], true)).expect("allowed");
    assert!(input.mixed.is_some());
}

#[test]
fn same_hypervisor_state_is_comparable() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", sys(true));
    record(&mut store, "b", sys(true));
    assert!(store.compare(&req(&["a", "b"], false)).expect("compare").mixed.is_none());
}

#[test]
fn run_with_unknown_hypervisor_is_a_wildcard() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", sys(true));
    record(&mut store, "b", unknown());
    assert!(store.compare(&req(&["a", "b"], false)).expect("wildcard").mixed.is_none());
}

#[test]
fn unknown_run_does_not_hide_a_real_difference() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", sys(true));
    record(&mut store, "b", sys(false));
    record(&mut store, "c", unknown());
    let text = mixed_err(&store, &["a", "b", "c"]);
    assert!(text.contains("hypervisor"), "{text}");
}
