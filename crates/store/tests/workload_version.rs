//! The workload version is part of the compare / regress / track configuration: runs of different versions are not one
//! configuration, and `track` starts a new series at a version change.
use analysis::longitudinal::LongParams;
use chrono::{Duration, TimeZone, Utc};
use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use serde_json::json;
use store::compare::CompareRequest;
use store::{Store, StoreError, TrackRequest};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

fn descriptor(version: &str) -> Descriptor {
    Descriptor {
        id: "test.mem".into(),
        version: version.into(),
        class: WorkloadClass::Memory,
        name: "mem".into(),
        description: "mem".into(),
        stresses: Vec::new(),
        params_schema: json!({"type": "object"}),
        default_params: json!({}),
        ops_unit: "MiB".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

/// A finished run of `test.mem` at descriptor `version`, `day` days after 2026-01-01.
fn record(store: &mut Store, version: &str, day: i64) -> i64 {
    let mut spec = RunSpec::new("test.mem", Mode::Bench);
    spec.label = Some("lbl".into());
    let at = Utc.with_ymd_and_hms(2026, 1, 1, 12, 0, 0).unwrap() + Duration::days(day);
    let mut w = store.recorder();
    let id = w
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: at,
            spec,
            descriptor: descriptor(version),
            resolved_params: json!({}),
            threads: 2,
            channels: Vec::new(),
            system: SystemInfo { schema: 1, ..SystemInfo::default() },
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    let repeats = (0..3)
        .map(|i| RepeatSummary {
            repeat: i,
            wall_ns: 100,
            busy_ns: 90,
            ops: 9,
            bytes: 72,
            ops_per_sec: 100.0 + f64::from(i),
            iterations: 3,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        })
        .collect();
    w.record(&RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 300,
        iterations: 9,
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
    w.finish().expect("finish");
    id
}

fn track(store: &Store) -> store::TrackReport {
    let req = TrackRequest {
        label: "lbl".into(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last: 0,
        max_age_days: None,
        now: Utc.with_ymd_and_hms(2026, 2, 1, 12, 0, 0).unwrap(),
    };
    store.track(&req, &LongParams::default()).expect("track")
}

#[test]
fn compare_refuses_runs_of_different_workload_versions_unless_mixed_is_allowed() {
    let mut store = Store::open_in_memory().unwrap();
    let (a, b) = (record(&mut store, "1.0.0", 0), record(&mut store, "1.1.0", 1));
    let req = CompareRequest { run_ids: vec![a, b], ..CompareRequest::default() };
    let err = store.compare(&req).expect_err("different versions are mixed");
    let StoreError::MixedConfigs(text) = err.error else { panic!("expected MixedConfigs, got {:?}", err.error) };
    assert!(text.contains("differs in workload version"), "{text}");
    assert!(text.contains("(version: 1.1.0)"), "{text}");
    assert!(text.contains("first configuration (version: 1.0.0)"), "{text}");
    let report = store.compare(&CompareRequest { allow_mixed: true, ..req }).expect("allowed");
    assert!(report.mixed.is_some_and(|m| m.contains("differs in workload version")));
}

#[test]
fn compare_of_one_version_is_not_mixed_and_names_no_version() {
    let mut store = Store::open_in_memory().unwrap();
    let (a, b) = (record(&mut store, "1.0.0", 0), record(&mut store, "1.0.0", 1));
    let report = store.compare(&CompareRequest { run_ids: vec![a, b], ..CompareRequest::default() }).expect("same");
    assert!(report.mixed.is_none());
}

#[test]
fn track_starts_a_new_series_at_a_version_change() {
    let mut store = Store::open_in_memory().unwrap();
    for (version, day) in [("1.0.0", 0), ("1.0.0", 1), ("1.1.0", 2), ("1.1.0", 3)] {
        record(&mut store, version, day);
    }
    let report = track(&store);
    assert_eq!(report.series.len(), 2, "{:?}", report.series.iter().map(|s| &s.config).collect::<Vec<_>>());
    let mut configs: Vec<&str> = report.series.iter().map(|s| s.config.as_str()).collect();
    configs.sort_unstable();
    assert!(configs[0].ends_with(" \u{b7} version 1.0.0"), "{configs:?}");
    assert!(configs[1].ends_with(" \u{b7} version 1.1.0"), "{configs:?}");
    assert!(report.series.iter().all(|s| s.runs.len() == 2));
}

#[test]
fn track_of_one_version_is_one_series_without_a_version_suffix() {
    let mut store = Store::open_in_memory().unwrap();
    for day in 0..3 {
        record(&mut store, "1.0.0", day);
    }
    let report = track(&store);
    assert_eq!(report.series.len(), 1);
    assert!(!report.series[0].config.contains("version"), "{}", report.series[0].config);
}
