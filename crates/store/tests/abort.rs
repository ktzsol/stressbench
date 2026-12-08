use engine::{AbortInfo, AbortKind, AbortLimits, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use serde_json::json;
use store::compare::CompareRequest;
use store::Store;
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

fn info() -> AbortInfo {
    AbortInfo {
        kind: AbortKind::Temperature,
        channel: Some("x.temp".into()),
        worker: None,
        limit: 90.0,
        observed: 91.5,
        detail: "x.temp reached 91.5 °C (limit 90.0 °C)".into(),
    }
}

/// Records a run with the given label and abort limits; `aborted` adds an AbortLimit event and an Aborted summary.
fn record(store: &mut Store, label: &str, limits: AbortLimits, aborted: bool) -> i64 {
    let mut spec = RunSpec::new("test.mem", Mode::Bench);
    spec.label = Some(label.into());
    spec.abort = limits;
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
            system: SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    if aborted {
        rec.record(&RunEvent::AbortLimit { t_ns: 5, abort: info() }).expect("abort event");
    }
    rec.record(&RunEvent::Finished(RunSummary {
        status: if aborted { RunStatus::Aborted } else { RunStatus::Completed },
        wall_ns: 10,
        iterations: 0,
        errors: 0,
        repeats: Vec::new(),
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: aborted.then(info),
        abandoned_workers: 0,
    }))
    .expect("finished");
    rec.finish().expect("finish");
    id
}

#[test]
fn abort_event_and_status_are_stored() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record(&mut store, "a", AbortLimits::default(), true);
    let events = store.events(id).unwrap();
    let ev: Vec<_> = events.iter().filter(|e| e.kind == "abort_limit").collect();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].t_ns, 5);
    let back: RunEvent = serde_json::from_str(&ev[0].detail_json).unwrap();
    assert!(matches!(back, RunEvent::AbortLimit { abort, .. } if abort == info()));
    assert_eq!(store.get_run(id).unwrap().row.status.as_deref(), Some("aborted"));
    let s = store.summary(id).unwrap().expect("summary");
    assert_eq!(s.abort, Some(info()));
}

#[test]
fn abort_limits_do_not_split_configs() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", AbortLimits::default(), false);
    let limits = AbortLimits { temp_c: Some(90.0), ..AbortLimits::default() };
    record(&mut store, "b", limits, false);
    let req = CompareRequest { labels: vec!["a".into(), "b".into()], ..CompareRequest::default() };
    assert!(store.compare(&req).expect("compare").mixed.is_none());
}
