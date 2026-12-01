use chrono::{DateTime, Duration, TimeZone, Utc};
use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use serde_json::{Value, json};
use store::compare::CompareNote;
use store::{DEFAULT_TRACK_LABEL, Store, TrackReport, TrackRequest};
use workload_api::{CONTRACT_VERSION, Descriptor, Metric, Mode, Requirements, WorkloadClass};

fn descriptor() -> Descriptor {
    Descriptor {
        id: "test.mem".into(),
        version: "1".into(),
        class: WorkloadClass::Memory,
        name: "mock".into(),
        description: "mock".into(),
        params_schema: json!({"type": "object"}),
        default_params: json!({}),
        ops_unit: "ops".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

fn base() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 1, 1, 12, 0, 0).unwrap()
}

/// What a recorded run looks like.
struct Rec {
    label: &'static str,
    day: i64,
    brand: &'static str,
    threads: u32,
    status: Option<RunStatus>,
    params: Value,
    large_pages: Option<f64>,
    ops: f64,
}

fn rec(day: i64) -> Rec {
    Rec {
        label: DEFAULT_TRACK_LABEL,
        day,
        brand: "CPU A",
        threads: 4,
        status: Some(RunStatus::Completed),
        params: json!({}),
        large_pages: None,
        ops: 100.0,
    }
}

fn record(store: &mut Store, r: Rec) -> i64 {
    let mut spec = RunSpec::new("test.mem", Mode::Bench);
    spec.label = Some(r.label.into());
    spec.threads = r.threads;
    let mut system = SystemInfo { schema: 1, ..SystemInfo::default() };
    system.cpu.brand = r.brand.into();
    system.cpu.family = 25;
    let mut w = store.recorder();
    let id = w
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: base() + Duration::days(r.day),
            spec,
            descriptor: descriptor(),
            resolved_params: r.params,
            threads: r.threads,
            channels: Vec::new(),
            system,
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    if let Some(v) = r.large_pages {
        w.record(&RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker: 0,
            index: 0,
            t_start_ns: 0,
            duration_ns: 1000,
            ops: 1,
            bytes: 0,
            extra: vec![Metric { name: "large_pages".into(), unit: "bool".into(), value: v }],
            lp: None,
        }))
        .expect("iteration");
    }
    if let Some(status) = r.status {
        let repeats = vec![RepeatSummary {
            repeat: 0,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: r.ops,
            iterations: 1,
            errors: 0,
        }];
        w.record(&RunEvent::Finished(RunSummary {
            status,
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
    }
    w.finish().expect("finish");
    id
}

fn req(now_day: i64) -> TrackRequest {
    TrackRequest {
        label: DEFAULT_TRACK_LABEL.into(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last: 0,
        max_age_days: None,
        now: base() + Duration::days(now_day),
    }
}

fn track(store: &Store, r: &TrackRequest) -> TrackReport {
    store.track(r, &analysis::longitudinal::LongParams::default()).expect("track")
}

fn ids(s: &store::Series) -> Vec<i64> {
    s.runs.iter().map(|r| r.run_id).collect()
}

#[test]
fn different_hardware_gives_two_series() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, rec(0));
    record(&mut store, rec(1));
    record(&mut store, Rec { brand: "CPU B", ..rec(2) });
    let r = track(&store, &req(5));
    assert_eq!(r.series.len(), 2);
    assert_ne!(r.series[0].hardware, r.series[1].hardware);
    // Newest series first.
    assert!(r.series[0].hardware.cpu.starts_with("CPU B"));
    assert_eq!(r.series[1].runs.len(), 2);
}

#[test]
fn different_threads_gives_two_series() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, rec(0));
    record(&mut store, Rec { threads: 8, ..rec(1) });
    let r = track(&store, &req(5));
    assert_eq!(r.series.len(), 2);
    assert!(r.series.iter().any(|s| s.config.contains("threads 8")));
    assert!(r.series.iter().any(|s| s.config.contains("threads 4")));
}

#[test]
fn other_label_is_excluded() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, rec(0));
    record(&mut store, Rec { label: "other", ..rec(1) });
    let r = track(&store, &req(5));
    assert_eq!(r.series.len(), 1);
    assert_eq!(ids(&r.series[0]), vec![a]);
}

#[test]
fn interrupted_run_is_excluded() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, rec(0));
    record(&mut store, Rec { status: None, ..rec(1) });
    let r = track(&store, &req(5));
    assert_eq!(r.series.len(), 1);
    assert_eq!(ids(&r.series[0]), vec![a]);
}

#[test]
fn failed_run_noted_and_includable() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, rec(0));
    let f = record(&mut store, Rec { status: Some(RunStatus::Failed), ..rec(1) });
    let r = track(&store, &req(5));
    assert_eq!(ids(&r.series[0]), vec![a]);
    assert!(r.notes.contains(&CompareNote::DroppedStatus { run_id: f, status: "failed".into() }), "{:?}", r.notes);
    let r = track(&store, &TrackRequest { include_failed: true, ..req(5) });
    assert_eq!(ids(&r.series[0]), vec![a, f]);
}

#[test]
fn last_keeps_the_newest_runs() {
    let mut store = Store::open_in_memory().unwrap();
    let all: Vec<i64> = (0..4).map(|d| record(&mut store, rec(d))).collect();
    let r = track(&store, &TrackRequest { last: 2, ..req(10) });
    assert_eq!(ids(&r.series[0]), all[2..].to_vec());
    assert_eq!(r.series[0].runs[0].point.days, 0.0);
}

#[test]
fn ordered_by_started_at_not_id() {
    let mut store = Store::open_in_memory().unwrap();
    let late = record(&mut store, rec(10));
    let early = record(&mut store, rec(0));
    let mid = record(&mut store, rec(5));
    let r = track(&store, &req(12));
    assert_eq!(ids(&r.series[0]), vec![early, mid, late]);
    let days: Vec<f64> = r.series[0].runs.iter().map(|x| x.point.days).collect();
    assert_eq!(days, vec![0.0, 5.0, 10.0]);
    assert!((r.series[0].last_run_age_days - 2.0).abs() < 1e-9);
}

#[test]
fn overdue_follows_max_age() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, rec(0));
    record(&mut store, rec(2));
    let r = track(&store, &TrackRequest { max_age_days: Some(7.0), ..req(5) });
    assert!(!r.series[0].overdue);
    let r = track(&store, &TrackRequest { max_age_days: Some(7.0), ..req(10) });
    assert!(r.series[0].overdue);
    let r = track(&store, &req(10));
    assert!(!r.series[0].overdue, "no max age, no reminder");
    // A clock in the past never gives a negative age.
    let r = track(&store, &req(-3));
    assert_eq!(r.series[0].last_run_age_days, 0.0);
}

#[test]
fn only_the_newest_series_per_workload_is_overdue() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, rec(0));
    record(&mut store, Rec { brand: "CPU B", ..rec(3) });
    let r = track(&store, &TrackRequest { max_age_days: Some(7.0), ..req(30) });
    assert_eq!(r.series.len(), 2);
    assert!(r.series[0].hardware.cpu.starts_with("CPU B") && r.series[0].overdue);
    assert!(r.series[1].hardware.cpu.starts_with("CPU A") && !r.series[1].overdue);
}

#[test]
fn wildcard_fill_does_not_leak_across_hardware() {
    let mut store = Store::open_in_memory().unwrap();
    let auto = json!({"pages": "auto"});
    // Same hardware: the run without samples is filled from its sibling and joins its series.
    let a = record(&mut store, Rec { params: auto.clone(), large_pages: Some(1.0), ..rec(0) });
    let a2 = record(&mut store, Rec { params: auto.clone(), ..rec(1) });
    // Other hardware, no samples: stays without a page kind.
    let b = record(&mut store, Rec { params: auto, brand: "CPU B", ..rec(2) });
    let r = track(&store, &req(5));
    assert_eq!(r.series.len(), 2);
    let sa = r.series.iter().find(|s| ids(s).contains(&a)).expect("series of a");
    let sb = r.series.iter().find(|s| ids(s).contains(&b)).expect("series of b");
    assert_eq!(ids(sa), vec![a, a2]);
    assert!(sa.config.contains("· pages large"), "{}", sa.config);
    assert!(!sb.config.contains("· pages "), "{}", sb.config);
}

const MS: u64 = 1_000_000;

/// One finished core-cycle run of `workload` on day `day` with core 0 pinned for 700 ms, constant telemetry
/// `chans` and the given ops/s.
fn record_tel(store: &mut Store, workload: &str, day: i64, ops: f64, chans: &[(&str, f64)]) -> i64 {
    let mut spec = RunSpec::new(workload, Mode::Bench);
    spec.label = Some(DEFAULT_TRACK_LABEL.into());
    spec.pinning = engine::Pinning::CoreCycle;
    let core = json!({"id": 0, "lps": [{"group": 0, "number": 0}, {"group": 0, "number": 1}]});
    let system: SystemInfo =
        serde_json::from_value(json!({"cpu": {"brand": "CPU A"}, "topology": {"cores": [core]}})).expect("system");
    let mut w = store.recorder();
    let id = w
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: base() + Duration::days(day),
            spec,
            descriptor: Descriptor { id: workload.into(), ..descriptor() },
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system,
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for k in 0..=10u64 {
        let readings = chans.iter().map(|(c, v)| telemetry::Reading { channel: (*c).into(), value: *v }).collect();
        w.record(&RunEvent::Telemetry { t_ns: k * 100 * MS, readings }).expect("telemetry");
    }
    for t in (100..800u64).step_by(10) {
        w.record(&RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker: 0,
            index: t / 10,
            t_start_ns: t * MS,
            duration_ns: 10 * MS,
            ops: 1,
            bytes: 0,
            extra: Vec::new(),
            lp: Some(engine::LogicalProcessor { group: 0, number: 0 }),
        }))
        .expect("iteration");
    }
    let repeats = vec![RepeatSummary {
        repeat: 0,
        wall_ns: 1,
        busy_ns: 1,
        ops: 1,
        bytes: 0,
        ops_per_sec: ops,
        iterations: 1,
        errors: 0,
    }];
    w.record(&RunEvent::Finished(RunSummary {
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
    w.finish().expect("finish");
    id
}

const CLOCK: [(&str, f64); 1] = [("amd.core0_active_clock", 4000.0)];

#[test]
fn flat_clock_and_falling_ops_is_same_clock_drop() {
    let mut store = Store::open_in_memory().unwrap();
    for d in 0..5 {
        record_tel(&mut store, "test.mem", d * 3, 100.0 - d as f64, &CLOCK);
    }
    let r = track(&store, &req(20));
    assert_eq!(r.series.len(), 1);
    let s = &r.series[0];
    assert_eq!(s.runs.len(), 5);
    for run in &s.runs {
        assert_eq!(run.point.clock_mhz, Some(4000.0));
        assert!(run.point.ops_per_mhz.is_some());
    }
    assert!(s.analysis.verdicts.contains(&analysis::longitudinal::LongVerdict::SameClockDrop), "{:?}", s.analysis.verdicts);
    assert_eq!(s.clock_note, None);
}

#[test]
fn partial_clock_is_clock_unknown_drop() {
    let mut store = Store::open_in_memory().unwrap();
    for d in 0..5 {
        let chans: &[(&str, f64)] = if d % 2 == 0 { &CLOCK } else { &[("other", 1.0)] };
        record_tel(&mut store, "test.mem", d * 3, 100.0 - d as f64, chans);
    }
    let r = track(&store, &req(20));
    let s = &r.series[0];
    assert_eq!(s.runs.iter().filter(|x| x.point.clock_mhz.is_some()).count(), 3);
    assert!(s.analysis.verdicts.contains(&analysis::longitudinal::LongVerdict::ClockUnknownDrop), "{:?}", s.analysis.verdicts);
    assert!(!s.analysis.verdicts.contains(&analysis::longitudinal::LongVerdict::SameClockDrop));
    assert_eq!(s.clock_note.as_deref(), Some("clock present in 3 of 5 runs"));
}

#[test]
fn cpu_run_with_requested_clock_has_stretch() {
    let mut store = Store::open_in_memory().unwrap();
    let chans = [("amd.core0_active_clock", 4800.0), ("amd.core0_req_clock", 5000.0)];
    record_tel(&mut store, "cpu.mock", 0, 100.0, &chans);
    // Same data under a non-cpu workload never gets a stretch.
    record_tel(&mut store, "test.mem", 0, 100.0, &chans);
    let r = track(&store, &req(5));
    let cpu = r.series.iter().find(|s| s.workload_id == "cpu.mock").expect("cpu series");
    let stretch = cpu.runs[0].point.stretch_pct.expect("stretch");
    assert!((stretch - 4.0).abs() < 1e-9, "{stretch}");
    let mem = r.series.iter().find(|s| s.workload_id == "test.mem").expect("mem series");
    assert_eq!(mem.runs[0].point.stretch_pct, None);
}
