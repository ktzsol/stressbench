//! `Store::idle_failures`: the "Failures by preceding idle" section read back from a recorded run.
use engine::{IterationRecord, LoadSchedule, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::json;
use std::path::PathBuf;
use store::{BundleOptions, FailureKind, FailureMark, IdleFailures, IdleMark, Store, idle_failures};
use workload_api::{CONTRACT_VERSION, Descriptor, ErrorKind, Metric, Mode, Requirements, WlError, WorkloadClass};

const MS: u64 = 1_000_000;

fn descriptor() -> Descriptor {
    Descriptor {
        id: "cpu.mock".into(),
        version: "1".into(),
        class: WorkloadClass::Cpu,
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

/// One iteration of repeat 0 starting at `t_ms`, with an `idle_before` extra when `idle` is Some.
fn iteration(worker: u32, index: u64, t_ms: u64, idle: Option<f64>) -> RunEvent {
    let extra = idle.map(|v| Metric { name: "idle_before".into(), unit: "ms".into(), value: v }).into_iter().collect();
    RunEvent::Iteration(IterationRecord {
        repeat: 0,
        worker,
        index,
        t_start_ns: t_ms * MS,
        duration_ns: 10 * MS,
        ops: 1,
        bytes: 0,
        extra,
        lp: None,
    })
}

fn verify_failed(worker: u32, t_ms: u64, detail: &str) -> RunEvent {
    RunEvent::VerifyFailed { repeat: 0, worker, index: 0, t_ns: t_ms * MS, errors: 3, detail: detail.into(), lp: None }
}

fn workload_error(worker: u32, t_ms: u64, message: &str) -> RunEvent {
    RunEvent::WorkloadError {
        repeat: 0,
        worker,
        t_ns: t_ms * MS,
        error: WlError::new(ErrorKind::Internal, message),
        lp: None,
    }
}

fn record(store: &mut Store, schedule: Option<Vec<u64>>, events: &[RunEvent]) -> i64 {
    let mut spec = RunSpec::new("cpu.mock", Mode::Bench);
    spec.load_schedule = schedule.map(|idle_ms| LoadSchedule { load_ms: 250, idle_ms });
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
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for ev in events {
        rec.record(ev).expect("event");
    }
    rec.record(&RunEvent::Finished(RunSummary {
        status: RunStatus::CompletedWithErrors,
        wall_ns: 1,
        iterations: 1,
        errors: 0,
        repeats: Vec::new(),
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

/// Schedule [2, 20]: worker 0 runs three windows, its verify failure sits in the 3rd (k = 2 -> 2 ms); worker 1 fails
/// with a workload error before its 2nd mark (k = 1 -> 20 ms); one more failure carries no suffix.
fn scheduled_events() -> Vec<RunEvent> {
    vec![
        iteration(0, 0, 10, None),
        iteration(1, 0, 10, None),
        iteration(0, 1, 100, Some(45.0)),
        iteration(1, 1, 100, Some(52.0)),
        iteration(0, 2, 200, Some(61.0)),
        workload_error(1, 215, "worker panicked: boom (load window after 70 ms idle)"),
        iteration(0, 3, 300, Some(88.0)),
        verify_failed(0, 310, "3 mismatches (load window after 88 ms idle)"),
        workload_error(1, 400, "setup failed"),
    ]
}

fn expected() -> IdleFailures {
    let marks = [(0, 100, 45.0), (1, 100, 52.0), (0, 200, 61.0), (0, 300, 88.0)]
        .map(|(worker, t_ms, ms)| IdleMark { repeat: 0, worker, t_ns: t_ms * MS, ms });
    let failures = [
        FailureMark { repeat: 0, worker: 1, t_ns: 215 * MS, kind: FailureKind::Workload, idle_ms: Some(70.0) },
        FailureMark { repeat: 0, worker: 0, t_ns: 310 * MS, kind: FailureKind::Verify, idle_ms: Some(88.0) },
        FailureMark { repeat: 0, worker: 1, t_ns: 400 * MS, kind: FailureKind::Workload, idle_ms: None },
    ];
    idle_failures(&[2, 20], &marks, &failures, false).expect("section")
}

#[test]
fn store_matches_the_pure_computation() {
    let mut store = Store::open_in_memory().expect("store");
    let id = record(&mut store, Some(vec![2, 20]), &scheduled_events());
    let got = store.idle_failures(id).expect("read").expect("section");
    assert_eq!(got, expected());
    // Worker 0 has 3 marks and its verify failure matches the 3rd (k = 2 -> 2 ms); worker 1 has 1 mark and its error
    // (70 ms matches no mark of worker 1) is in the next window (k = 1 -> 20 ms). The repeat reached 3 windows.
    assert_eq!(
        got.lines(),
        vec![
            "after 2 ms idle: 1 failure in 2 load windows (1 verify)",
            "after 20 ms idle: 1 failure in 1 load window (1 workload error)",
            "no idle before (first load window or setup): 1 failure",
        ]
    );
}

#[test]
fn run_without_a_schedule_gives_none() {
    let mut store = Store::open_in_memory().expect("store");
    let id = record(&mut store, None, &scheduled_events());
    assert_eq!(store.idle_failures(id).expect("read"), None);
}

#[test]
fn scheduled_run_without_failures_gives_none() {
    let mut store = Store::open_in_memory().expect("store");
    let events = [iteration(0, 0, 10, None), iteration(0, 1, 100, Some(45.0)), iteration(0, 2, 200, Some(61.0))];
    let id = record(&mut store, Some(vec![2, 20]), &events);
    assert_eq!(store.idle_failures(id).expect("read"), None);
}

#[test]
fn scheduled_run_with_only_unsuffixed_failures_gives_none() {
    let mut store = Store::open_in_memory().expect("store");
    let events = [iteration(0, 1, 100, Some(45.0)), workload_error(0, 150, "setup failed"), verify_failed(0, 160, "x")];
    let id = record(&mut store, Some(vec![2, 20]), &events);
    assert_eq!(store.idle_failures(id).expect("read"), None);
}

#[test]
fn unknown_run_is_an_error() {
    let store = Store::open_in_memory().expect("store");
    assert!(store.idle_failures(42).is_err());
}

fn hardware_error(preexisting: bool) -> RunEvent {
    RunEvent::HardwareError {
        t_ns: 350 * MS,
        error: serde_json::from_value(json!({
            "origin": "mca",
            "severity": "corrected",
            "component": "processor_core",
            "preexisting": preexisting,
            "detail": "d"
        }))
        .expect("hw error"),
    }
}

#[test]
fn hardware_error_flag_is_set_for_a_new_error_only() {
    let mut store = Store::open_in_memory().expect("store");
    let mut events = scheduled_events();
    events.push(hardware_error(true));
    let id = record(&mut store, Some(vec![2, 20]), &events);
    assert!(!store.idle_failures(id).expect("read").expect("section").hardware_errors);
    events.push(hardware_error(false));
    let id = record(&mut store, Some(vec![2, 20]), &events);
    assert!(store.idle_failures(id).expect("read").expect("section").hardware_errors);
}

#[test]
fn bundle_round_trip_gives_the_same_section() {
    let stem = std::env::temp_dir().join(format!("stressbench-idle-failures-{}", uuid::Uuid::new_v4()));
    let (db, bundle): (PathBuf, PathBuf) = (stem.with_extension("db"), stem.with_extension("sbrun"));
    let want = {
        let mut store = Store::open(&db).expect("open");
        let id = record(&mut store, Some(vec![2, 20]), &scheduled_events());
        store.export_bundle(&[id], &bundle, BundleOptions { redact: false }).expect("export");
        store.idle_failures(id).expect("read")
    };
    let opened = Store::open_bundle(&bundle).expect("open bundle");
    let id = opened.list_runs(10).expect("runs")[0].id;
    assert_eq!(opened.idle_failures(id).expect("read"), want);
    assert_eq!(want.as_ref(), Some(&expected()));
    drop(opened);
    for suffix in ["db", "db-wal", "db-shm", "sbrun"] {
        let _ = std::fs::remove_file(stem.with_extension(suffix));
    }
}
