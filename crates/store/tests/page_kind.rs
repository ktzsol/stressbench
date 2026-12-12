use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use store::compare::CompareRequest;
use store::{Store, StoreError};
use workload_api::{CONTRACT_VERSION, Descriptor, Metric, Mode, Requirements, WorkloadClass};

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

/// One iteration of `worker`; `large` = value of the `large_pages` metric, if any (preceded by another metric).
fn iteration(worker: u32, index: u64, large: Option<f64>) -> RunEvent {
    let mut extra = Vec::new();
    if let Some(v) = large {
        extra.push(Metric { name: "latency".into(), unit: "ns".into(), value: 80.0 });
        extra.push(Metric { name: "large_pages".into(), unit: "bool".into(), value: v });
    }
    RunEvent::Iteration(IterationRecord {
        repeat: 0,
        worker,
        index,
        t_start_ns: index * 1000,
        duration_ns: 1000,
        ops: 1,
        bytes: 0,
        extra,
        lp: None,
    })
}

/// One iteration per worker, worker `w` reporting `large[w]`.
fn per_worker(large: &[f64]) -> Vec<RunEvent> {
    large.iter().enumerate().map(|(w, v)| iteration(w as u32, 0, Some(*v))).collect()
}

/// Records a completed run with the given label, resolved params and iterations; returns its id.
fn record(store: &mut Store, label: &str, resolved_params: Value, events: Vec<RunEvent>) -> i64 {
    let mut spec = RunSpec::new("test.mem", Mode::Bench);
    spec.label = Some(label.into());
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor(),
            resolved_params,
            threads: 2,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for ev in &events {
        rec.record(ev).expect("event");
    }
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

fn auto() -> Value {
    json!({"pages": "auto"})
}

fn req(allow_mixed: bool) -> CompareRequest {
    CompareRequest { labels: vec!["a".into(), "b".into()], allow_mixed, ..CompareRequest::default() }
}

/// The MixedConfigs text of a failed compare.
fn mixed_err(store: &Store) -> String {
    match store.compare(&req(false)) {
        Err(e) => match e.error {
            StoreError::MixedConfigs(s) => s,
            other => panic!("expected MixedConfigs, got {other:?}"),
        },
        Ok(_) => panic!("expected MixedConfigs, got Ok"),
    }
}

#[test]
fn same_page_kind_is_comparable() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", auto(), per_worker(&[1.0, 1.0]));
    record(&mut store, "b", auto(), per_worker(&[1.0, 1.0]));
    assert!(store.compare(&req(false)).expect("compare").mixed.is_none());
}

#[test]
fn large_vs_normal_is_mixed_and_regression_agrees() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", auto(), per_worker(&[1.0, 1.0]));
    record(&mut store, "b", auto(), per_worker(&[0.0, 0.0]));
    let text = mixed_err(&store);
    assert!(text.contains("effective page kind"), "{text}");
    assert!(text.contains("(pages: normal)"), "{text}");
    assert!(store.compare(&req(true)).expect("allowed").mixed.is_some());
    match store.regression_input(&req(false)) {
        Err(e) => assert!(matches!(e.error, StoreError::MixedConfigs(_)), "{e}"),
        Ok(_) => panic!("regression must refuse mixed page kinds"),
    }
}

#[test]
fn mixed_page_kinds_carry_the_worker_split() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", auto(), per_worker(&[1.0, 0.0]));
    record(&mut store, "b", auto(), per_worker(&[1.0, 1.0]));
    let text = mixed_err(&store);
    assert!(text.contains("(pages: mixed 1/2)"), "{text}");

    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", auto(), per_worker(&[1.0, 0.0, 0.0, 0.0]));
    record(&mut store, "b", auto(), per_worker(&[1.0, 1.0, 1.0, 0.0]));
    let text = mixed_err(&store);
    assert!(text.contains("mixed 3/4") && text.contains("mixed 1/4"), "{text}");

    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", auto(), per_worker(&[1.0, 0.0, 0.0, 0.0]));
    record(&mut store, "b", auto(), per_worker(&[0.0, 0.0, 1.0, 0.0]));
    assert!(store.compare(&req(false)).expect("same split").mixed.is_none());
}

#[test]
fn runs_without_pages_param_are_untouched() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", json!({}), per_worker(&[]));
    record(&mut store, "b", json!({}), per_worker(&[]));
    assert!(store.compare(&req(false)).expect("compare").mixed.is_none());
}

#[test]
fn run_without_samples_is_a_wildcard() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", auto(), per_worker(&[1.0, 1.0]));
    record(&mut store, "b", auto(), Vec::new());
    assert!(store.compare(&req(false)).expect("wildcard").mixed.is_none());
}

#[test]
fn explicit_pages_param_differs_from_auto() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", json!({"pages": "large"}), per_worker(&[1.0, 1.0]));
    record(&mut store, "b", auto(), per_worker(&[1.0, 1.0]));
    // Intended: the requested params differ ("large" vs "auto"), even though both got large pages.
    let text = mixed_err(&store);
    assert!(text.contains("differs in params"), "{text}");
}

#[test]
#[ignore = "timing: ~200k iteration rows"]
fn compare_time_with_many_iterations() {
    let mut store = Store::open_in_memory().unwrap();
    let big: Vec<RunEvent> = (0..200_000u64).map(|i| iteration((i % 16) as u32, i / 16, Some(1.0))).collect();
    record(&mut store, "a", auto(), big);
    record(&mut store, "b", auto(), per_worker(&[1.0, 1.0]));
    let t = std::time::Instant::now();
    let report = store.compare(&req(false)).expect("compare");
    eprintln!("compare over ~200k iteration rows took {:?}", t.elapsed());
    assert!(report.mixed.is_none());
}

/// Parsed `devices_json` of a run (None when NULL).
fn devices(store: &Store, id: i64) -> Option<Value> {
    store.get_run(id).unwrap().devices_json.map(|j| serde_json::from_str(&j).expect("devices_json is JSON"))
}

#[test]
fn page_kind_is_persisted_in_devices_json() {
    let mut store = Store::open_in_memory().unwrap();
    let large = record(&mut store, "a", auto(), per_worker(&[1.0, 1.0]));
    let normal = record(&mut store, "a", auto(), per_worker(&[0.0, 0.0]));
    let mixed = record(&mut store, "a", auto(), per_worker(&[1.0, 0.0]));
    let none = record(&mut store, "a", auto(), Vec::new());
    for (id, want) in [(large, "large"), (normal, "normal"), (mixed, "mixed 1/2")] {
        let d = devices(&store, id).expect("devices_json");
        // A JSON string, not nested JSON text.
        assert_eq!(d.get("page_kind"), Some(&Value::String(want.into())), "{d}");
    }
    assert!(devices(&store, none).is_none(), "no samples: devices_json stays NULL");
}

/// Runs the page-kind fixtures through compare and returns the MixedConfigs text.
fn legacy_fixture_text(store: &mut Store) -> String {
    record(store, "a", auto(), per_worker(&[1.0, 0.0, 0.0, 0.0]));
    record(store, "b", auto(), per_worker(&[1.0, 1.0, 1.0, 0.0]));
    mixed_err(store)
}

#[test]
fn legacy_runs_without_the_key_fall_back_to_the_scan() {
    let path = std::env::temp_dir().join(format!("stressbench-pagekind-{}.db", uuid::Uuid::new_v4()));
    let mut store = Store::open(&path).unwrap();
    let persisted = legacy_fixture_text(&mut store);
    assert!(persisted.contains("mixed 3/4") && persisted.contains("mixed 1/4"), "{persisted}");
    drop(store);
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute("UPDATE runs SET devices_json = json_remove(devices_json, '$.page_kind')", []).unwrap();
    drop(raw);
    let store = Store::open(&path).unwrap();
    assert!(devices(&store, 1).is_some_and(|d| d.get("page_kind").is_none()));
    assert_eq!(mixed_err(&store), persisted);
    // And the regression path agrees.
    match store.regression_input(&req(false)) {
        Err(e) => assert!(matches!(e.error, StoreError::MixedConfigs(_)), "{e}"),
        Ok(_) => panic!("regression must refuse mixed page kinds"),
    }
    drop(store);
    for ext in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{ext}", path.display()));
    }
}
