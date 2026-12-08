use engine::{IterationRecord, LogicalProcessor, Pinning, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::json;
use store::{CoreMap, CoreVerdict, Store};
use telemetry::Reading;
use workload_api::{CONTRACT_VERSION, Descriptor, ErrorKind, Mode, Requirements, WlError, WorkloadClass};

const MS: u64 = 1_000_000;

fn descriptor(id: &str) -> Descriptor {
    Descriptor {
        id: id.into(),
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

/// 10 ms iterations of one worker from `from_ms` to `to_ms` (repeat 0).
fn its(from_ms: u64, to_ms: u64, lp: Option<LogicalProcessor>) -> Vec<RunEvent> {
    its_r(0, from_ms, to_ms, lp)
}

/// 10 ms iterations of one worker in `repeat` from `from_ms` to `to_ms`.
fn its_r(repeat: u32, from_ms: u64, to_ms: u64, lp: Option<LogicalProcessor>) -> Vec<RunEvent> {
    (from_ms..to_ms)
        .step_by(10)
        .map(|t| {
            RunEvent::Iteration(IterationRecord {
                repeat,
                worker: 0,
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

fn repeat_started(repeat: u32, t_ms: u64) -> RunEvent {
    RunEvent::RepeatStarted { repeat, t_ns: t_ms * MS }
}

/// Telemetry every 100 ms from 0 to `to_ms` inclusive with the given constant channel values.
fn ticks(to_ms: u64, chans: &[(&str, f64)]) -> Vec<RunEvent> {
    (0..=to_ms / 100)
        .map(|k| RunEvent::Telemetry {
            t_ns: k * 100 * MS,
            readings: chans.iter().map(|(c, v)| Reading { channel: (*c).into(), value: *v }).collect(),
        })
        .collect()
}

struct Rec<'a> {
    workload: &'a str,
    pinning: Pinning,
    system: engine::SystemInfo,
    events: Vec<RunEvent>,
    hw_errors: u64,
    finish: bool,
    cores: Vec<u32>,
    dwell_ms: Option<u64>,
    affinity: Vec<LogicalProcessor>,
    load_schedule: Option<engine::LoadSchedule>,
}

impl<'a> Rec<'a> {
    fn new(events: Vec<RunEvent>) -> Self {
        Rec {
            workload: "cpu.mock",
            pinning: Pinning::CoreCycle,
            system: system(),
            events,
            hw_errors: 0,
            finish: true,
            cores: Vec::new(),
            dwell_ms: None,
            affinity: Vec::new(),
            load_schedule: None,
        }
    }
}

fn record(store: &mut Store, r: Rec) -> i64 {
    let mut spec = RunSpec::new(r.workload, Mode::Bench);
    spec.pinning = r.pinning;
    spec.cores = r.cores.clone();
    spec.load_schedule = r.load_schedule.clone();
    if let Some(d) = r.dwell_ms {
        spec.cycle_dwell = std::time::Duration::from_millis(d);
    }
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor(r.workload),
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system: r.system,
            affinity: r.affinity,
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for ev in &r.events {
        rec.record(ev).expect("event");
    }
    if r.finish {
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 1,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: r.hw_errors,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .expect("finished");
    }
    rec.finish().expect("finish");
    id
}

fn map(store: &Store, id: i64) -> CoreMap {
    store.core_map(id).expect("core_map").expect("some map")
}

fn rec_map(store: &mut Store, r: Rec) -> CoreMap {
    let id = record(store, r);
    map(store, id)
}

const CH: [(&str, f64); 4] = [
    ("amd.core0_active_clock", 5000.0),
    ("amd.core0_req_clock", 5000.0),
    ("amd.core0_vid", 1.3),
    ("amd.core0_power", 10.0),
];

fn chans_both() -> Vec<(&'static str, f64)> {
    let mut v = CH.to_vec();
    v.extend([
        ("amd.core1_active_clock", 4800.0),
        ("amd.core1_req_clock", 5000.0),
        ("amd.core1_vid", 1.35),
        ("amd.core1_power", 11.0),
    ]);
    v
}

#[test]
fn core_cycle_stretch_and_coverage() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(2000, &chans_both());
    ev.extend(its(0, 1000, lp(0)));
    ev.extend(its(1050, 2000, lp(2)));
    let id = record(&mut store, Rec::new(ev));
    let m = map(&store, id);
    assert_eq!(m.pinning.as_deref(), Some("core_cycle"));
    assert_eq!(m.cores.len(), 3);
    assert!(m.has_req_clock);
    assert!(!m.interrupted);
    let (c0, c1, c2) = (&m.cores[0], &m.cores[1], &m.cores[2]);
    // core0 covers ticks 100..=1000 (10); core1 covers 1200..=2000 (9): (1000,1100] is half covered by core1 only.
    assert_eq!(c0.active_clock.as_ref().unwrap().samples, 10);
    assert_eq!(c1.active_clock.as_ref().unwrap().samples, 9);
    assert!(c0.stretch_pct.unwrap().abs() < 1e-9);
    assert_eq!(c0.verdict(), CoreVerdict::Clean);
    assert!((c1.stretch_pct.unwrap() - 4.0).abs() < 1e-9);
    assert_eq!(c1.verdict(), CoreVerdict::Stretched);
    assert!((c1.vid.as_ref().unwrap().mean - 1.35).abs() < 1e-9);
    assert!((c1.power.as_ref().unwrap().mean - 11.0).abs() < 1e-9);
    assert!((c0.req_clock.as_ref().unwrap().mean - 5000.0).abs() < 1e-9);
    assert_eq!(c0.iterations, 100);
    assert_eq!(c0.busy_ns, 1000 * MS);
    assert!((c0.ops_per_sec.unwrap() - 100.0).abs() < 1e-6);
    assert_eq!(c2.verdict(), CoreVerdict::NotTested);
    assert!(c2.active_clock.is_none() && c2.req_clock.is_none() && c2.vid.is_none() && c2.power.is_none());
    assert!(c2.stretch_pct.is_none() && c2.ops_per_sec.is_none());
    assert!(m.suspect_cores.is_empty());
}

fn hw(component: &str, severity: &str, lp: Option<u8>, preexisting: bool) -> RunEvent {
    let error = serde_json::from_value(json!({
        "origin": "whea",
        "severity": severity,
        "component": component,
        "lp": lp.map(|n| json!({"group": 0, "number": n})),
        "preexisting": preexisting,
        "detail": "x",
    }))
    .expect("hw error");
    RunEvent::HardwareError { t_ns: 500 * MS, error }
}

#[test]
fn error_attribution_and_reconciliation() {
    let mut store = Store::open_in_memory().unwrap();
    let vf = |errors: u64, lp: Option<LogicalProcessor>| RunEvent::VerifyFailed {
        repeat: 0,
        worker: 0,
        index: 1,
        t_ns: 400 * MS,
        errors,
        detail: "bad".into(),
        lp,
    };
    let mut ev = its(0, 200, lp(0));
    ev.extend(its(200, 400, lp(2)));
    ev.push(vf(3, lp(2)));
    ev.push(vf(1, lp(3)));
    ev.push(vf(2, None));
    let wl = |lp| RunEvent::WorkloadError {
        repeat: 0,
        worker: 0,
        t_ns: 410 * MS,
        error: WlError::new(ErrorKind::Internal, "boom"),
        lp,
    };
    ev.push(wl(lp(0)));
    ev.push(wl(None));
    ev.push(hw("processor_core", "corrected", Some(4), false)); // core2, untested
    ev.push(hw("memory", "corrected", Some(0), false)); // counted, not a core error
    ev.push(hw("processor_core", "corrected", Some(0), true)); // preexisting
    ev.push(hw("processor_core", "info", Some(0), false)); // info
    let mut r = Rec::new(ev);
    r.hw_errors = 2;
    let id = record(&mut store, r);
    let m = map(&store, id);
    assert_eq!((m.cores[1].verify_errors, m.cores[1].verify_failures), (4, 2));
    assert_eq!((m.cores[0].verify_errors, m.cores[0].verify_failures), (0, 0));
    assert_eq!(m.unattributed.verify_errors, 2);
    assert_eq!(m.cores[0].workload_errors, 1);
    assert_eq!(m.unattributed.workload_errors, 1);
    assert_eq!(m.cores[2].hw_errors, 1);
    assert!(!m.cores[2].tested());
    assert_eq!(m.cores[2].verdict(), CoreVerdict::Errors);
    assert_eq!(m.unattributed.hw_errors, 1);
    assert_eq!(m.cores[0].hw_errors + m.cores[1].hw_errors, 0);
    assert_eq!(m.cores[0].verdict(), CoreVerdict::Errors);
    assert_eq!(m.skipped_events, 0);
    let verify: u64 = m.cores.iter().map(|c| c.verify_errors).sum::<u64>() + m.unattributed.verify_errors;
    assert_eq!(verify, 6);
    let hw_sum: u64 = m.cores.iter().map(|c| c.hw_errors).sum::<u64>() + m.unattributed.hw_errors;
    assert_eq!(hw_sum, store.summary(id).unwrap().unwrap().hw_errors);
}

#[test]
fn smt_sibling_has_iterations_but_no_thread0_coverage() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(1000, &CH);
    ev.extend(its(0, 1000, lp(1)));
    let id = record(&mut store, Rec::new(ev));
    let m = map(&store, id);
    assert!(m.cores[0].iterations > 0);
    assert!(m.cores[0].active_clock.is_none());
    assert!(m.cores[0].stretch_pct.is_none());
    assert_eq!(m.cores[0].verdict(), CoreVerdict::Clean);
}

#[test]
fn suspect_core_only_for_interrupted_core_cycle() {
    let events = || {
        let mut ev = ticks(700, &chans_both());
        ev.extend(its(0, 300, lp(0)));
        ev.extend(its(350, 700, lp(2)));
        ev
    };
    let mut store = Store::open_in_memory().unwrap();
    let mut r = Rec::new(events());
    r.finish = false;
    let m = rec_map(&mut store, r);
    assert!(m.interrupted);
    assert_eq!(m.suspect_cores, vec![1]);
    assert!(m.cores[1].suspect && !m.cores[0].suspect);
    assert_eq!(m.cores[1].verdict(), CoreVerdict::Suspect);

    let mut r = Rec::new(events());
    r.finish = false;
    r.pinning = Pinning::Cores;
    let m = rec_map(&mut store, r);
    assert!(m.interrupted);
    assert!(m.suspect_cores.is_empty());
    assert!(m.cores.iter().all(|c| !c.suspect));

    let m = rec_map(&mut store, Rec::new(events()));
    assert!(!m.interrupted);
    assert!(m.suspect_cores.is_empty());
}

fn interrupted_cycle(cores: Vec<u32>, ev: Vec<RunEvent>) -> CoreMap {
    let mut store = Store::open_in_memory().unwrap();
    let mut r = Rec::new(ev);
    r.finish = false;
    r.cores = cores;
    r.dwell_ms = Some(1000);
    rec_map(&mut store, r)
}

#[test]
fn suspect_includes_next_core_when_dwell_completed() {
    // Full dwell on core 0 as the last slot: the run was probably already on core 1.
    let m = interrupted_cycle(vec![0, 1, 2], its(0, 1000, lp(0)));
    assert_eq!(m.suspect_cores, vec![0, 1]);
    assert_eq!(m.cores[0].verdict(), CoreVerdict::Suspect);
    assert_eq!(m.cores[1].verdict(), CoreVerdict::Suspect);
    assert_eq!(m.cores[2].verdict(), CoreVerdict::NotTested);

    // Only 400 ms of the 1000 ms dwell: core 0 alone.
    let m = interrupted_cycle(vec![0, 1, 2], its(0, 400, lp(0)));
    assert_eq!(m.suspect_cores, vec![0]);
    assert!(!m.cores[1].suspect);

    // Given order [2, 0] wraps: after 0 comes 2.
    let m = interrupted_cycle(vec![2, 0], its(0, 1000, lp(0)));
    assert_eq!(m.suspect_cores, vec![0, 2]);

    // No explicit list: topology order; the last core wraps to the first.
    let mut ev = its(0, 1000, lp(0));
    ev.extend(its(1000, 2000, lp(2)));
    ev.extend(its(2000, 3000, lp(4)));
    let m = interrupted_cycle(Vec::new(), ev);
    assert_eq!(m.suspect_cores, vec![2, 0]);
}

fn interrupted_rec(cores: Vec<u32>, affinity: Vec<LogicalProcessor>, ev: Vec<RunEvent>) -> Option<CoreMap> {
    let mut store = Store::open_in_memory().unwrap();
    let mut r = Rec::new(ev);
    r.finish = false;
    r.cores = cores;
    r.affinity = affinity;
    r.dwell_ms = Some(1000);
    let id = record(&mut store, r);
    store.core_map(id).unwrap()
}

#[test]
fn zero_iterations_interrupted_cycle_marks_first_core() {
    let aff = || vec![lp(2).unwrap()];
    let m = interrupted_rec(Vec::new(), aff(), Vec::new()).expect("map");
    assert_eq!(m.suspect_cores, vec![1]);
    assert_eq!(m.cores[1].verdict(), CoreVerdict::Suspect);
    assert_eq!(m.cores[0].verdict(), CoreVerdict::NotTested);
    assert_eq!(m.cores[2].verdict(), CoreVerdict::NotTested);
    // Without a stored affinity: the first of the explicit list, else the first topology core.
    let m = interrupted_rec(vec![2, 0], Vec::new(), Vec::new()).expect("map");
    assert_eq!(m.suspect_cores, vec![2]);
    let m = interrupted_rec(Vec::new(), Vec::new(), Vec::new()).expect("map");
    assert_eq!(m.suspect_cores, vec![0]);
    // A RepeatStarted marker alone changes nothing.
    let m = interrupted_rec(Vec::new(), aff(), vec![repeat_started(0, 0)]).expect("map");
    assert_eq!(m.suspect_cores, vec![1]);
}

#[test]
fn zero_iterations_otherwise_none() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record(&mut store, Rec::new(Vec::new()));
    assert!(store.core_map(id).unwrap().is_none());
    let mut r = Rec::new(Vec::new());
    r.finish = false;
    r.pinning = Pinning::Cores;
    let id = record(&mut store, r);
    assert!(store.core_map(id).unwrap().is_none());
}

#[test]
fn new_repeat_without_iterations_blames_first_core() {
    let repeat0 = || {
        let mut ev = vec![repeat_started(0, 0)];
        ev.extend(its(0, 1000, lp(0)));
        ev.extend(its(1000, 2000, lp(2)));
        ev
    };
    let mut ev = repeat0();
    ev.push(repeat_started(1, 2000));
    let m = interrupted_rec(vec![0, 1, 2], Vec::new(), ev).expect("map");
    assert_eq!(m.suspect_cores, vec![0]);
    let m = interrupted_rec(vec![0, 1, 2], Vec::new(), repeat0()).expect("map");
    assert_eq!(m.suspect_cores, vec![1, 2]);
    let mut ev = repeat0();
    ev.push(repeat_started(1, 2000));
    ev.extend(its_r(1, 2000, 2400, lp(0)));
    let m = interrupted_rec(vec![0, 1, 2], Vec::new(), ev).expect("map");
    assert_eq!(m.suspect_cores, vec![0]);
}

#[test]
fn repeat_started_of_current_repeat_keeps_existing_rule() {
    let mut ev = vec![repeat_started(0, 0)];
    ev.extend(its(0, 1000, lp(0)));
    let m = interrupted_rec(vec![0, 1, 2], Vec::new(), ev).expect("map");
    assert_eq!(m.suspect_cores, vec![0, 1]);
    let mut ev = vec![repeat_started(0, 0)];
    ev.extend(its(0, 400, lp(0)));
    let m = interrupted_rec(vec![0, 1, 2], Vec::new(), ev).expect("map");
    assert_eq!(m.suspect_cores, vec![0]);
}

#[test]
fn repeat_started_is_flushed_immediately() {
    let path = std::env::temp_dir().join(format!("stressbench-rs-{}.db", uuid::Uuid::new_v4()));
    let mut a = Store::open(&path).unwrap();
    let b = Store::open(&path).unwrap();
    let mut rec = a.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("cpu.mock", Mode::Bench),
            descriptor: descriptor("cpu.mock"),
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system: system(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    rec.record(&repeat_started(0, 0)).expect("repeat started");
    // The recorder is still live and nothing else forced a flush.
    assert!(b.events(id).unwrap().iter().any(|e| e.kind == "repeat_started"));
    drop(rec);
    drop((a, b));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn no_req_clock_channel_means_no_stretch() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(1000, &[("amd.core0_active_clock", 5000.0), ("amd.core0_vid", 1.2)]);
    ev.extend(its(0, 1000, lp(0)));
    let m = rec_map(&mut store, Rec::new(ev));
    assert!(!m.has_req_clock);
    assert!(m.cores[0].stretch_pct.is_none());
    assert!(m.cores[0].req_clock.is_none());
    assert!(m.cores[0].active_clock.is_some());
}

#[test]
fn req_clock_without_vid_channel() {
    // Zen3+/Zen4: requested clock is exposed but the VID encoding is unverified, so there is no _vid channel.
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(1000, &[("amd.core0_active_clock", 4800.0), ("amd.core0_req_clock", 5000.0)]);
    ev.extend(its(0, 1000, lp(0)));
    let m = rec_map(&mut store, Rec::new(ev));
    assert!(m.has_req_clock);
    assert!((m.cores[0].stretch_pct.unwrap() - 4.0).abs() < 1e-9);
    assert!(m.cores[0].req_clock.is_some());
    assert!(m.cores[0].vid.is_none());
}

#[test]
fn unpinned_non_cpu_and_no_topology_have_no_map() {
    let mut store = Store::open_in_memory().unwrap();
    // pinning none (even with LPs present).
    let mut r = Rec::new(its(0, 300, lp(0)));
    r.pinning = Pinning::None;
    let id = record(&mut store, r);
    assert!(store.core_map(id).unwrap().is_none());
    // core_cycle but no LP on any iteration.
    let id = record(&mut store, Rec::new(its(0, 300, None)));
    assert!(store.core_map(id).unwrap().is_none());
    // non-cpu workload.
    let mut r = Rec::new(its(0, 300, lp(0)));
    r.workload = "mem.x";
    let id = record(&mut store, r);
    assert!(store.core_map(id).unwrap().is_none());
    // no topology in the stored system info.
    let mut r = Rec::new(its(0, 300, lp(0)));
    r.system = engine::SystemInfo::default();
    let id = record(&mut store, r);
    assert!(store.core_map(id).unwrap().is_none());
}

#[test]
fn gap_fill_core_switch_and_partial_start() {
    let mut store = Store::open_in_memory().unwrap();
    // A 30 ms gap (verify) between two iterations of the same worker/LP keeps the tick covered.
    let mut ev = ticks(300, &CH);
    ev.extend(its(0, 100, lp(0)));
    ev.extend(its(130, 300, lp(0)));
    let m = rec_map(&mut store, Rec::new(ev));
    assert_eq!(m.cores[0].active_clock.as_ref().unwrap().samples, 3);

    // A core switch with a 50 ms hole: the straddling tick (300,400] counts for neither core.
    let mut ev = ticks(700, &chans_both());
    ev.extend(its(0, 300, lp(0)));
    ev.extend(its(350, 700, lp(2)));
    let m = rec_map(&mut store, Rec::new(ev));
    assert_eq!(m.cores[0].active_clock.as_ref().unwrap().samples, 3);
    assert_eq!(m.cores[1].active_clock.as_ref().unwrap().samples, 3);

    // The first iteration starts 20 ms into the first interval: 80 % coverage is not enough.
    let mut ev = ticks(500, &CH);
    ev.extend(its(20, 500, lp(0)));
    let m = rec_map(&mut store, Rec::new(ev));
    assert_eq!(m.cores[0].active_clock.as_ref().unwrap().samples, 4);
}

#[test]
fn intel_channels_feed_the_core_map_without_stretch() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(
        1000,
        &[
            ("intel.core0_active_clock", 4000.0),
            ("intel.core0_vid", 1.2),
            ("intel.core0_ratio_clock", 4200.0),
            ("intel.core0_temp", 70.0),
        ],
    );
    ev.extend(its(0, 1000, lp(0)));
    let id = record(&mut store, Rec::new(ev));
    let m = map(&store, id);
    let c0 = &m.cores[0];
    assert!((c0.active_clock.as_ref().unwrap().mean - 4000.0).abs() < 1e-9);
    assert!((c0.vid.as_ref().unwrap().mean - 1.2).abs() < 1e-9);
    assert!(c0.req_clock.is_none() && c0.stretch_pct.is_none() && c0.power.is_none());
    assert!(!m.has_req_clock);
}

#[test]
fn scheduled_run_has_no_stretch() {
    let events = || {
        let mut ev = ticks(2000, &chans_both());
        ev.extend(its(0, 1000, lp(0)));
        ev.extend(its(1050, 2000, lp(2)));
        ev
    };
    let mut store = Store::open_in_memory().unwrap();
    let plain = rec_map(&mut store, Rec::new(events()));
    assert!((plain.cores[1].stretch_pct.unwrap() - 4.0).abs() < 1e-9);
    let mut r = Rec::new(events());
    r.load_schedule = Some(engine::LoadSchedule::default());
    let m = rec_map(&mut store, r);
    assert!(m.cores.iter().all(|c| c.stretch_pct.is_none()));
    // Everything else is unchanged.
    assert_eq!(m.cores[1].active_clock.as_ref().unwrap().samples, 9);
    assert!((m.cores[1].vid.as_ref().unwrap().mean - 1.35).abs() < 1e-9);
    assert_eq!(m.cores[0].verdict(), CoreVerdict::Clean);
    assert_eq!(m.cores[1].verdict(), CoreVerdict::Clean);
}

#[test]
fn scheduled_run_idles_are_not_busy() {
    // Telemetry every 100 ms; 250 ms of load then a 200 ms idle. Idles are not bridged, so only ticks that are at
    // least 90% load count: tick ends 100, 200, 600, 700, 1000, 1100, 1500, 1600.
    let starts = [0, 450, 900, 1350];
    let mut plain_ev = ticks(2000, &chans_both());
    plain_ev.extend(its(0, 1600, lp(0)));
    let mut sched_ev = ticks(2000, &chans_both());
    for start in starts {
        sched_ev.extend(its(start, start + 250, lp(0)));
    }
    let mut store = Store::open_in_memory().unwrap();
    let plain = rec_map(&mut store, Rec::new(plain_ev));
    let mut r = Rec::new(sched_ev);
    r.load_schedule = Some(engine::LoadSchedule::default());
    let m = rec_map(&mut store, r);
    let p0 = &plain.cores[0];
    assert_eq!(p0.active_clock.as_ref().unwrap().samples, 16);
    assert_eq!(p0.vid.as_ref().unwrap().samples, 16);
    assert_eq!(p0.power.as_ref().unwrap().samples, 16);
    let c0 = &m.cores[0];
    assert_eq!(c0.active_clock.as_ref().unwrap().samples, 8);
    assert_eq!(c0.vid.as_ref().unwrap().samples, 8);
    assert_eq!(c0.power.as_ref().unwrap().samples, 8);
    assert!(c0.stretch_pct.is_none());
}

#[test]
fn scheduled_run_at_500ms_ticks_has_no_mixed_samples() {
    let mut ev = ticks(2000, &chans_both());
    ev.retain(|e| matches!(e, RunEvent::Telemetry { t_ns, .. } if t_ns % (500 * MS) == 0));
    for start in [0, 450, 900, 1350] {
        ev.extend(its(start, start + 250, lp(0)));
    }
    let mut store = Store::open_in_memory().unwrap();
    let mut r = Rec::new(ev);
    r.load_schedule = Some(engine::LoadSchedule::default());
    let m = rec_map(&mut store, r);
    let c0 = &m.cores[0];
    assert!(c0.active_clock.is_none() && c0.vid.is_none() && c0.power.is_none());
}

#[test]
fn scheduled_run_bridges_gaps_shorter_than_half_the_shortest_idle() {
    // 8 ms iterations every 10 ms: 2 ms gaps, 80% raw coverage.
    let events = || {
        let mut ev = ticks(1000, &chans_both());
        ev.extend((0..1000).step_by(10).map(|t| {
            RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: 0,
                index: t / 10,
                t_start_ns: t * MS,
                duration_ns: 8 * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: lp(0),
            })
        }));
        ev
    };
    let samples = |schedule: Option<engine::LoadSchedule>| {
        let mut store = Store::open_in_memory().unwrap();
        let mut r = Rec::new(events());
        r.load_schedule = schedule;
        let m = rec_map(&mut store, r);
        m.cores[0].active_clock.as_ref().map(|s| s.samples)
    };
    let bridged = samples(Some(engine::LoadSchedule { load_ms: 250, idle_ms: vec![20, 200] }));
    assert_eq!(bridged, Some(10));
    assert_eq!(samples(Some(engine::LoadSchedule { load_ms: 250, idle_ms: vec![4] })), None);
    assert_eq!(samples(None), bridged);
}
