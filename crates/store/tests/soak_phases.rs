//! Soak phases: the recorder persists `SoakPhase` events, and idle-phase telemetry changes no stored analysis.
use engine::{
    IterationRecord, LogicalProcessor, Pinning, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, Soak, SoakPhase,
};
use serde_json::{Value, json};
use store::Store;
use telemetry::Reading;
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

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

/// Core 0 = LPs 0,1; core 1 = LPs 2,3; core 2 = LPs 4,5.
fn system() -> engine::SystemInfo {
    let core = |id: u32, a: u8| json!({"id": id, "lps": [{"group": 0, "number": a}, {"group": 0, "number": a + 1}]});
    serde_json::from_value(json!({"topology": {"cores": [core(0, 0), core(1, 2), core(2, 4)]}})).expect("system")
}

fn lp(n: u8) -> Option<LogicalProcessor> {
    Some(LogicalProcessor { group: 0, number: n })
}

/// 10 ms iterations of one worker from `from_ms` to `to_ms`.
fn its(repeat: u32, worker: u32, from_ms: u64, to_ms: u64, lp: Option<LogicalProcessor>) -> Vec<RunEvent> {
    (from_ms..to_ms)
        .step_by(10)
        .map(|t| {
            RunEvent::Iteration(IterationRecord {
                repeat,
                worker,
                index: t / 10,
                t_start_ns: t * MS,
                duration_ns: 10 * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp,
            })
        })
        .collect()
}

fn tick(t_ms: u64, chans: &[(&str, f64)]) -> RunEvent {
    RunEvent::Telemetry {
        t_ns: t_ms * MS,
        readings: chans.iter().map(|(c, v)| Reading { channel: (*c).into(), value: *v }).collect(),
    }
}

const CLOCKS: [(&str, f64); 5] = [
    ("amd.core0_active_clock", 4000.0),
    ("amd.core1_active_clock", 4200.0),
    ("amd.core2_active_clock", 1000.0),
    ("amd.core0_req_clock", 4100.0),
    ("amd.core1_req_clock", 4200.0),
];

/// Idle-looking readings: low clocks, cool, little power.
const IDLE: [(&str, f64); 7] = [
    ("amd.core0_active_clock", 400.0),
    ("amd.core1_active_clock", 400.0),
    ("amd.core2_active_clock", 400.0),
    ("amd.core0_req_clock", 400.0),
    ("amd.core1_req_clock", 400.0),
    ("amd.temp", 31.0),
    ("amd.power", 8.0),
];

/// Two pinned repeats (100..800 ms, 1100..1800 ms) with per-core clock telemetry every 100 ms. With `soak`, the same
/// load sits between an idle baseline (idle-looking telemetry from 20 ms) and a cooldown after 1850 ms, with the phase
/// markers in between.
fn events(soak: bool) -> Vec<RunEvent> {
    let mut ev = Vec::new();
    if soak {
        ev.push(RunEvent::SoakPhase { t_ns: 0, phase: SoakPhase::IdleBaseline, planned_ms: 90 });
        ev.extend([20, 40, 60, 80].map(|t| tick(t, &IDLE)));
        ev.push(RunEvent::SoakPhase { t_ns: 90 * MS, phase: SoakPhase::Load, planned_ms: 0 });
    }
    ev.push(tick(0, &CLOCKS));
    ev.extend(its(0, 0, 100, 800, lp(0)));
    ev.extend((1..=18).map(|k| tick(k * 100, &CLOCKS)));
    ev.extend(its(1, 0, 1100, 1800, lp(2)));
    ev.push(tick(1900, &CLOCKS));
    if soak {
        ev.push(RunEvent::SoakPhase { t_ns: 1850 * MS, phase: SoakPhase::Cooldown, planned_ms: 600 });
        ev.extend([1900, 2100, 2300, 2500].map(|t| tick(t, &IDLE)));
    }
    ev
}

fn record(store: &mut Store, soak: bool) -> i64 {
    let mut spec = RunSpec::new("cpu.mock", Mode::Bench);
    spec.label = Some("soak".into());
    spec.pinning = Pinning::CoreCycle;
    if soak {
        spec.soak = Some(Soak { idle_before_ms: 90, cooldown_ms: 600 });
    }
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
            system: system(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for ev in &events(soak) {
        rec.record(ev).expect("event");
    }
    let repeats = [100.0, 101.0]
        .iter()
        .enumerate()
        .map(|(i, o)| RepeatSummary {
            repeat: i as u32,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: *o,
            iterations: 1,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        })
        .collect();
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

#[test]
fn soak_phase_events_are_persisted_with_their_t_ns() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record(&mut store, true);
    let rows: Vec<_> = store.events(id).unwrap().into_iter().filter(|e| e.kind == "soak_phase").collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows.iter().map(|r| r.t_ns).collect::<Vec<_>>(), [0, 90 * MS as i64, 1850 * MS as i64]);
    let phases: Vec<_> = rows
        .iter()
        .map(|r| match serde_json::from_str::<RunEvent>(&r.detail_json).unwrap() {
            RunEvent::SoakPhase { phase, planned_ms, .. } => (phase, planned_ms),
            other => panic!("not a soak phase: {other:?}"),
        })
        .collect();
    assert_eq!(phases, [(SoakPhase::IdleBaseline, 90), (SoakPhase::Load, 0), (SoakPhase::Cooldown, 600)]);
    // Nothing else is an error-like event.
    assert!(store.events(id).unwrap().iter().all(|e| e.kind == "soak_phase"));
    // The spec round-trips with the soak setting.
    let spec: Value = serde_json::from_str(&store.get_run(id).unwrap().spec_json).unwrap();
    assert_eq!(spec["soak"], json!({"idle_before_ms": 90, "cooldown_ms": 600}));
}

#[test]
fn a_plain_run_has_no_soak_rows() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record(&mut store, false);
    assert!(store.events(id).unwrap().is_empty());
    let spec: Value = serde_json::from_str(&store.get_run(id).unwrap().spec_json).unwrap();
    assert!(spec.get("soak").is_none());
}

/// Idle-phase telemetry and phase markers change no stored analysis (clocks, core map, link health, derived row).
#[test]
fn idle_phase_telemetry_changes_no_analysis() {
    let mut store = Store::open_in_memory().unwrap();
    let plain = record(&mut store, false);
    let soak = record(&mut store, true);
    let plain_points = store.repeat_points(plain).unwrap().repeats;
    assert!(plain_points.iter().any(|p| p.clock.is_ok()), "the synthetic run has a reference clock");
    assert_eq!(plain_points, store.repeat_points(soak).unwrap().repeats);
    // link_health may be empty on both sides; the equality below still holds.
    let core_map = |id: i64| {
        let mut v = serde_json::to_value(store.core_map(id).unwrap()).unwrap();
        assert!(v.is_object(), "the synthetic run has a core map");
        v["run_id"] = Value::Null;
        v
    };
    assert_eq!(core_map(plain), core_map(soak));
    assert_eq!(
        serde_json::to_value(store.link_health(plain).unwrap()).unwrap(),
        serde_json::to_value(store.link_health(soak).unwrap()).unwrap()
    );
    let derived = |id: i64| -> Value {
        let mut v: Value = serde_json::from_str(&store.get_run(id).unwrap().derived_json.expect("derived_json")).unwrap();
        v["core_map"]["run_id"] = Value::Null;
        v
    };
    assert_eq!(derived(plain), derived(soak));
}
