use engine::{Engine, EngineError, LogicalProcessor, Pinning, Registry, RunEvent, RunHandle, RunSpec, RunStatus, RunSummary};
use serde_json::json;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use telemetry::TelemetryProvider;
use telemetry::synthetic::SyntheticProvider;
use workload_api::*;

#[derive(Clone, Copy)]
enum B {
    Ok,
    FailEveryN(u64),
    ErrOnPrepare,
    PanicOnPrepare,
    PanicOnIteration(u32),
    ErrOnPrepareForWorker(u32),
    Sticky(u64),
    CancelSensitive,
    Describe,
}

struct Mock(B);

impl WorkloadFactory for Mock {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "test.mock".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "mock".into(),
            description: "mock".into(),
            stresses: Vec::new(),
            params_schema: json!({"type":"object","additionalProperties":false,"properties":{"n":{"type":"integer","minimum":1}}}),
            default_params: json!({"n": 1}),
            ops_unit: "ops".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(MockWl { b: self.0, count: 0, pending: 0, left_incomplete: false })
    }
}

struct MockWl {
    b: B,
    count: u64,
    pending: u64,
    left_incomplete: bool,
}

impl Workload for MockWl {
    fn prepare(&mut self, ctx: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        match self.b {
            B::ErrOnPrepare => Err(WlError::new(ErrorKind::Resource, "no prepare")),
            B::PanicOnPrepare => panic!("boom prepare"),
            B::ErrOnPrepareForWorker(k) if k == ctx.worker_index => Err(WlError::new(ErrorKind::Resource, "worker prepare")),
            _ => Ok(()),
        }
    }
    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        if let B::PanicOnIteration(w) = self.b
            && w == ctx.worker_index
        {
            panic!("boom iteration");
        }
        std::thread::sleep(Duration::from_millis(1));
        if let B::Sticky(at) = self.b
            && self.count == at
        {
            self.pending += 1;
        }
        if let B::CancelSensitive = self.b {
            // The engine never interrupts an iteration, so this is never set.
            self.left_incomplete = false;
        }
        self.count += 1;
        Ok(IterationResult { ops: 10, bytes: 80, extra: vec![] })
    }
    fn describe(&self) -> Option<serde_json::Value> {
        matches!(self.b, B::Describe).then(|| json!({"kind": "mock"}))
    }
    fn verify(&mut self, _ctx: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        match self.b {
            B::FailEveryN(n) if self.count > 0 && (self.count - 1).is_multiple_of(n) => {
                VerifyOutcome::Fail { errors: 1, detail: "every n".into() }
            }
            B::Sticky(_) | B::CancelSensitive => {
                let e = self.pending + u64::from(self.left_incomplete);
                self.pending = 0;
                if e > 0 {
                    VerifyOutcome::Fail { errors: e, detail: "sticky".into() }
                } else {
                    VerifyOutcome::Pass
                }
            }
            _ => VerifyOutcome::Pass,
        }
    }
}

fn engine(b: B) -> Engine {
    let mut r = Registry::new();
    r.register(Arc::new(Mock(b))).expect("register");
    Engine::new(r)
}

fn spec(mode: Mode, threads: u32) -> RunSpec {
    let mut s = RunSpec::new("test.mock", mode);
    s.threads = threads;
    s.duration = Duration::from_secs(30);
    s.telemetry_interval = Duration::from_millis(50);
    s
}

/// Collect events until Finished (panics on timeout), checking Started/Finished placement.
fn collect(h: RunHandle, mut on_event: impl FnMut(&RunEvent, &RunHandle)) -> (Vec<RunEvent>, RunSummary, Duration) {
    let t0 = Instant::now();
    let mut evs = Vec::new();
    loop {
        let ev = h.events().recv_timeout(Duration::from_secs(5)).expect("timeout / deadlock waiting for events");
        on_event(&ev, &h);
        let fin = matches!(ev, RunEvent::Finished(_));
        evs.push(ev);
        if fin {
            break;
        }
    }
    let elapsed = t0.elapsed();
    assert!(h.events().try_recv().is_err(), "event after Finished");
    assert!(matches!(evs.first(), Some(RunEvent::Started { .. })));
    assert_eq!(evs.iter().filter(|e| matches!(e, RunEvent::Finished(_))).count(), 1);
    let s = h.join();
    assert!(elapsed < Duration::from_secs(5));
    (evs, s, elapsed)
}

fn run(b: B, s: RunSpec, tele: Vec<Box<dyn TelemetryProvider>>) -> (Vec<RunEvent>, RunSummary, Duration) {
    let h = engine(b).start(s, tele).expect("start");
    collect(h, |_, _| {})
}

fn count(evs: &[RunEvent], f: impl Fn(&RunEvent) -> bool) -> usize {
    evs.iter().filter(|e| f(e)).count()
}

#[test]
fn a_stress_completes() {
    let mut s = spec(Mode::Stress, 2);
    s.max_iterations = Some(5);
    s.duration = Duration::from_secs(10);
    let (evs, sum, _) = run(B::Ok, s, vec![]);
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.iterations, 10);
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::Iteration(_))), 10);
}

#[test]
fn b_m_bench_repeats() {
    let mut s = spec(Mode::Bench, 2);
    s.max_iterations = Some(3);
    s.repeats = 3;
    let (_, sum, _) = run(B::Ok, s, vec![]);
    assert_eq!(sum.repeats.len(), 3);
    for r in &sum.repeats {
        assert!(r.ops_per_sec > 0.0);
        assert!(r.busy_ns > 0);
        assert!(r.wall_ns > 0);
        assert_eq!(r.iterations, 6);
    }
}

#[test]
fn c_fail_stop_on_error() {
    let mut s = spec(Mode::Stress, 2);
    s.max_iterations = Some(100);
    let (_, sum, _) = run(B::FailEveryN(3), s, vec![]);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert!(sum.failure.is_none());
    assert!(sum.iterations < 200);
    assert!(sum.errors >= 1);
}

/// A bench spec that stops at the first verify failure; `fails` also sets `error_stop_fails` (the Bench page's setup).
fn bench_stop_spec(stop: bool, fails: bool) -> RunSpec {
    let mut s = spec(Mode::Bench, 1);
    s.repeats = 3;
    s.max_iterations = Some(6);
    s.stop_on_error = stop;
    s.error_stop_fails = fails;
    s
}

fn repeats_finished(evs: &[RunEvent]) -> usize {
    count(evs, |e| matches!(e, RunEvent::RepeatFinished(_)))
}

#[test]
fn bench_stop_on_error_verify_failure_fails_the_run() {
    let (evs, sum, _) = run(B::FailEveryN(3), bench_stop_spec(true, true), vec![]);
    assert_eq!(sum.status, RunStatus::Failed);
    let f = sum.failure.as_ref().expect("failure");
    assert_eq!(f.kind, ErrorKind::HardwareFault);
    assert!(f.message.starts_with("Stopped on error: verify failed: "), "{}", f.message);
    assert!(f.message.contains("every n"), "{}", f.message);
    assert!(sum.errors >= 1);
    assert!(repeats_finished(&evs) < 3);
    assert!(count(&evs, |e| matches!(e, RunEvent::VerifyFailed { .. })) >= 1);
}

#[test]
fn bench_no_stop_runs_to_the_end_and_counts_errors() {
    let (evs, sum, _) = run(B::FailEveryN(3), bench_stop_spec(false, false), vec![]);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert!(sum.failure.is_none());
    assert_eq!(repeats_finished(&evs), 3);
    // Per repeat 6 iterations fail at indices 0 and 3 (as in d_fail_no_stop), over 3 repeats.
    assert_eq!(sum.errors, 6);
}

#[test]
fn bench_stop_on_error_without_errors_changes_nothing() {
    let (evs_on, on, _) = run(B::Ok, bench_stop_spec(true, true), vec![]);
    let (evs_off, off, _) = run(B::Ok, bench_stop_spec(false, false), vec![]);
    for sum in [&on, &off] {
        assert_eq!(sum.status, RunStatus::Completed);
        assert!(sum.failure.is_none());
        assert_eq!(sum.errors, 0);
        assert_eq!(sum.repeats.len(), 3);
    }
    assert_eq!(on.iterations, off.iterations);
    assert_eq!(repeats_finished(&evs_on), repeats_finished(&evs_off));
}

#[test]
fn bench_error_stop_fails_alone_changes_nothing() {
    // Without stop_on_error the new flag has no effect (it only qualifies a stop).
    let (_, sum, _) = run(B::FailEveryN(3), bench_stop_spec(false, true), vec![]);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert!(sum.failure.is_none());
}

#[test]
fn error_stop_fails_serde() {
    let v = serde_json::to_value(RunSpec::new("x", Mode::Bench)).unwrap();
    assert!(v.get("error_stop_fails").is_none());
    let s: RunSpec = serde_json::from_value(v).unwrap();
    assert!(!s.error_stop_fails);

    let mut on = RunSpec::new("x", Mode::Bench);
    on.error_stop_fails = true;
    let v = serde_json::to_value(&on).unwrap();
    assert_eq!(v.get("error_stop_fails"), Some(&json!(true)));
    let back: RunSpec = serde_json::from_value(v).unwrap();
    assert!(back.error_stop_fails);
}

#[test]
fn d_fail_no_stop() {
    let mut s = spec(Mode::Stress, 1);
    s.stop_on_error = false;
    s.max_iterations = Some(6);
    let (_, sum, _) = run(B::FailEveryN(3), s, vec![]);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert_eq!(sum.iterations, 6);
    assert_eq!(sum.errors, 2); // indices 0 and 3
}

#[test]
fn e_err_on_prepare() {
    let (evs, sum, _) = run(B::ErrOnPrepare, spec(Mode::Stress, 2), vec![]);
    assert_eq!(sum.status, RunStatus::Failed);
    assert!(sum.failure.is_some());
    assert!(count(&evs, |e| matches!(e, RunEvent::WorkloadError { .. })) >= 1);
}

#[test]
fn f_panic_on_iteration() {
    let (evs, sum, _) = run(B::PanicOnIteration(1), spec(Mode::Stress, 2), vec![]);
    assert_eq!(sum.status, RunStatus::Failed);
    assert!(count(&evs, |e| matches!(e, RunEvent::WorkloadError { .. })) >= 1);
}

#[test]
fn f2_tail_verify() {
    let mut s = spec(Mode::Stress, 1);
    s.verify_every = 4;
    s.max_iterations = Some(6);
    s.stop_on_error = false;
    let (evs, sum, _) = run(B::Sticky(5), s, vec![]);
    assert_eq!(sum.errors, 1);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::VerifyFailed { .. })), 1);
}

#[test]
fn g_user_cancel() {
    let h = engine(B::Ok).start(spec(Mode::Stress, 2), vec![]).expect("start");
    let mut cancelled_at = None;
    let (_, sum, _) = collect(h, |ev, h| {
        if matches!(ev, RunEvent::Iteration(_)) && cancelled_at.is_none() {
            cancelled_at = Some(Instant::now());
            h.cancel();
        }
    });
    assert_eq!(sum.status, RunStatus::Cancelled);
    assert!(cancelled_at.expect("cancelled").elapsed() < Duration::from_secs(2));
}

#[test]
fn h_invalid_inputs() {
    let e = engine(B::Ok);
    let mut s = spec(Mode::Stress, 1);
    s.params = json!({"n": "x"});
    assert!(matches!(e.start(s, vec![]), Err(EngineError::InvalidParams(_))));
    let mut s = spec(Mode::Stress, 1);
    s.params = json!([1]);
    assert!(matches!(e.start(s, vec![]), Err(EngineError::InvalidParams(_))));
    let mut s = spec(Mode::Stress, 1);
    s.verify_every = 0;
    assert!(matches!(e.start(s, vec![]), Err(EngineError::InvalidSpec(_))));
    let s = RunSpec::new("nope", Mode::Stress);
    assert!(matches!(e.start(s, vec![]), Err(EngineError::UnknownWorkload(_))));
    let mut s = spec(Mode::Stress, 1);
    s.telemetry_interval = Duration::from_millis(10);
    assert!(matches!(e.start(s, vec![]), Err(EngineError::InvalidSpec(_))));
}

#[test]
fn i_telemetry_events() {
    let mut s = spec(Mode::Stress, 1);
    s.duration = Duration::from_millis(300);
    let (evs, sum, _) = run(B::Ok, s, vec![Box::new(SyntheticProvider::new(1, 2))]);
    assert_eq!(sum.status, RunStatus::Completed);
    assert!(count(&evs, |e| matches!(e, RunEvent::Telemetry { .. })) >= 2);
    if let RunEvent::Started { channels, .. } = &evs[0] {
        assert_eq!(channels.len(), 6);
    }
}

/// Panics on its 2nd sample(); a second provider keeps reporting.
struct PanicOnSecond(u32);

impl TelemetryProvider for PanicOnSecond {
    fn name(&self) -> &str {
        "panicky"
    }
    fn channels(&self) -> Vec<telemetry::ChannelDesc> {
        vec![]
    }
    fn sample(&mut self) -> Vec<telemetry::Reading> {
        self.0 += 1;
        if self.0 == 2 {
            panic!("boom sample");
        }
        vec![]
    }
}

struct Steady;

impl TelemetryProvider for Steady {
    fn name(&self) -> &str {
        "steady"
    }
    fn channels(&self) -> Vec<telemetry::ChannelDesc> {
        vec![telemetry::ChannelDesc {
            id: "steady.v".into(),
            name: "v".into(),
            unit: "x".into(),
            kind: telemetry::ChannelKind::Other,
        }]
    }
    fn sample(&mut self) -> Vec<telemetry::Reading> {
        vec![telemetry::Reading { channel: "steady.v".into(), value: 1.0 }]
    }
}

#[test]
fn i2_sampler_survives_provider_panic() {
    let mut s = spec(Mode::Stress, 1);
    s.duration = Duration::from_millis(400);
    let (evs, sum, _) = run(B::Ok, s, vec![Box::new(PanicOnSecond(0)), Box::new(Steady)]);
    assert_eq!(sum.status, RunStatus::Completed);
    let tele: Vec<&Vec<telemetry::Reading>> = evs
        .iter()
        .filter_map(|e| if let RunEvent::Telemetry { readings, .. } = e { Some(readings) } else { None })
        .collect();
    assert!(tele.len() > 3, "only {} telemetry events", tele.len());
    assert!(tele[2..].iter().any(|r| r.iter().any(|x| x.channel == "steady.v")));
}

#[test]
fn j_panic_on_prepare() {
    let (evs, sum, _) = run(B::PanicOnPrepare, spec(Mode::Stress, 2), vec![]);
    assert_eq!(sum.status, RunStatus::Failed);
    let msg = evs.iter().find_map(|e| match e {
        RunEvent::WorkloadError { error, .. } => Some(error.message.clone()),
        _ => None,
    });
    assert!(msg.expect("error event").contains("panicked during prepare"));
}

#[test]
fn k_one_worker_prepare_fails() {
    let (_, sum, el) = run(B::ErrOnPrepareForWorker(1), spec(Mode::Stress, 2), vec![]);
    assert_eq!(sum.status, RunStatus::Failed);
    assert!(el < Duration::from_secs(5));
}

#[test]
fn l_cancel_right_after_started() {
    let h = engine(B::CancelSensitive).start(spec(Mode::Stress, 2), vec![]).expect("start");
    let (evs, sum, _) = collect(h, |ev, h| {
        if matches!(ev, RunEvent::Started { .. }) {
            h.cancel();
        }
    });
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::VerifyFailed { .. })), 0);
    assert_eq!(sum.status, RunStatus::Cancelled);
}

// ---- M0b: pinning and stop propagation ----

type Seen = Arc<Mutex<Vec<(u32, LogicalProcessor)>>>;

struct PinProbe(Seen);

impl WorkloadFactory for PinProbe {
    fn descriptor(&self) -> Descriptor {
        Mock(B::Ok).descriptor()
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(PinProbeWl(self.0.clone()))
    }
}

struct PinProbeWl(Seen);

impl Workload for PinProbeWl {
    fn prepare(&mut self, ctx: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        self.0.lock().expect("lock").push((ctx.worker_index, platform::current_processor()));
        Ok(())
    }
    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(1));
        self.0.lock().expect("lock").push((ctx.worker_index, platform::current_processor()));
        Ok(IterationResult { ops: 1, bytes: 0, extra: vec![] })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Pass
    }
}

fn engine_of(f: Arc<dyn WorkloadFactory>) -> Engine {
    let mut r = Registry::new();
    r.register(f).expect("register");
    Engine::new(r)
}

#[test]
fn n_pinning_physical_first() {
    let logical = platform::cached().topology.logical_count();
    assert!(logical > 0, "topology detection failed: {:?}", platform::cached().warnings);
    let threads = logical.min(2) as u32;
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let mut s = spec(Mode::Stress, threads);
    s.pinning = Pinning::PhysicalFirst;
    s.duration = Duration::from_secs(30);
    s.max_iterations = Some(20);
    let h = engine_of(Arc::new(PinProbe(seen.clone()))).start(s, vec![]).expect("start");
    let (evs, sum, _) = collect(h, |_, _| {});
    assert_eq!(sum.status, RunStatus::Completed);
    let RunEvent::Started { affinity, system, .. } = &evs[0] else { panic!("no Started") };
    assert_eq!(affinity.len(), threads as usize);
    let mut uniq = affinity.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), affinity.len());
    assert!(!system.topology.cores.is_empty());
    let seen = seen.lock().expect("lock");
    assert!(seen.len() >= threads as usize * 2);
    for (w, lp) in seen.iter() {
        assert_eq!(*lp, affinity[*w as usize], "worker {w} ran off its LP");
    }
}

#[test]
fn n2_unpinned_has_empty_affinity() {
    let (evs, sum, _) = run(B::Ok, { let mut s = spec(Mode::Stress, 1); s.duration = Duration::from_millis(100); s }, vec![]);
    assert_eq!(sum.status, RunStatus::Completed);
    let RunEvent::Started { affinity, .. } = &evs[0] else { panic!("no Started") };
    assert!(affinity.is_empty());
}

#[test]
fn o_pinning_more_threads_than_lps_is_invalid() {
    let logical = platform::cached().topology.logical_count() as u32;
    let mut s = spec(Mode::Stress, logical + 1);
    s.pinning = Pinning::PhysicalFirst;
    assert!(matches!(engine(B::Ok).start(s, vec![]), Err(EngineError::InvalidSpec(_))));
}

struct StopProbe;

impl WorkloadFactory for StopProbe {
    fn descriptor(&self) -> Descriptor {
        Mock(B::Ok).descriptor()
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(StopProbeWl)
    }
}

struct StopProbeWl;

impl Workload for StopProbeWl {
    fn prepare(&mut self, _c: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        if ctx.worker_index == 0 {
            return Err(WlError::new(ErrorKind::HardwareFault, "worker 0 fault"));
        }
        let t0 = Instant::now();
        while !ctx.cancel.is_cancelled() {
            if t0.elapsed() > Duration::from_secs(5) {
                return Err(WlError::new(ErrorKind::Internal, "cancel not observed"));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(IterationResult { ops: 1, bytes: 0, extra: vec![] })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Pass
    }
}

#[test]
fn p_internal_stop_reaches_ctx_cancel() {
    let mut s = spec(Mode::Stress, 2);
    s.stop_on_error = true;
    let h = engine_of(Arc::new(StopProbe)).start(s, vec![]).expect("start");
    let (evs, sum, el) = collect(h, |_, _| {});
    assert_eq!(sum.status, RunStatus::Failed);
    assert!(el < Duration::from_secs(3), "took {el:?}");
    let msgs: Vec<String> = evs
        .iter()
        .filter_map(|e| match e {
            RunEvent::WorkloadError { error, .. } => Some(error.message.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(msgs, vec!["worker 0 fault".to_string()]);
}

// ---- M1a: explicit cores and core cycling ----

fn core_count() -> usize {
    platform::cached().topology.cores.len()
}

fn started(evs: &[RunEvent]) -> (u32, Vec<LogicalProcessor>, Vec<LogicalProcessor>) {
    let RunEvent::Started {
        threads,
        affinity,
        cycle,
        ..
    } = &evs[0]
    else {
        panic!("no Started")
    };
    (*threads, affinity.clone(), cycle.clone())
}

#[test]
fn p_cores_single_core() {
    if core_count() < 1 {
        eprintln!("skip: needs 1 cores");
        return;
    }
    let core = platform::cached()
        .topology
        .cores
        .last()
        .expect("core")
        .clone();
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::Cores;
    s.cores = vec![core.id];
    s.max_iterations = Some(20);
    let h = engine_of(Arc::new(PinProbe(seen.clone())))
        .start(s, vec![])
        .expect("start");
    let (evs, sum, _) = collect(h, |_, _| {});
    assert_eq!(sum.status, RunStatus::Completed);
    let (threads, affinity, cycle) = started(&evs);
    assert_eq!(threads, 1);
    assert_eq!(affinity, vec![core.lps[0]]);
    assert!(cycle.is_empty());
    let seen = seen.lock().expect("lock");
    assert!(!seen.is_empty());
    for (_, lp) in seen.iter() {
        assert_eq!(*lp, core.lps[0]);
    }
    let mut n = 0;
    for e in &evs {
        if let RunEvent::Iteration(it) = e {
            assert_eq!(it.lp, Some(core.lps[0]));
            n += 1;
        }
    }
    assert!(n > 0);
}

#[test]
fn p2_cores_threads_fill_smt() {
    let Some(core) = platform::cached()
        .topology
        .cores
        .iter()
        .find(|c| c.lps.len() >= 2)
        .cloned()
    else {
        eprintln!("skip: no SMT core");
        return;
    };
    let mut s = spec(Mode::Stress, 2);
    s.pinning = Pinning::Cores;
    s.cores = vec![core.id];
    s.max_iterations = Some(5);
    let h = engine(B::Ok).start(s, vec![]).expect("start");
    let (evs, sum, _) = collect(h, |_, _| {});
    assert_eq!(sum.status, RunStatus::Completed);
    let (_, affinity, _) = started(&evs);
    assert_eq!(affinity, core.lps[..2].to_vec());
}

#[test]
fn p3_cores_invalid() {
    let Some(core0) = platform::cached().topology.cores.first().cloned() else {
        eprintln!("skip: needs 1 cores");
        return;
    };
    let invalid = |s: RunSpec| {
        assert!(matches!(
            engine(B::Ok).start(s, vec![]),
            Err(EngineError::InvalidSpec(_))
        ))
    };
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::Cores;
    s.cores = vec![u32::MAX];
    invalid(s);
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::Cores;
    s.cores = vec![0, 0];
    invalid(s);
    let mut s = spec(Mode::Stress, u32::try_from(core0.lps.len()).unwrap() + 1);
    s.pinning = Pinning::Cores;
    s.cores = vec![core0.id];
    invalid(s);
    let mut s = spec(Mode::Stress, 0);
    s.cores = vec![0];
    invalid(s);
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::PhysicalFirst;
    s.cores = vec![0];
    invalid(s);
}

type Lps = Arc<Mutex<Vec<LogicalProcessor>>>;

struct CycleProbe;

impl WorkloadFactory for CycleProbe {
    fn descriptor(&self) -> Descriptor {
        Mock(B::Ok).descriptor()
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(CycleProbeWl(Lps::default()))
    }
}

struct CycleProbeWl(Lps);

impl Workload for CycleProbeWl {
    fn prepare(&mut self, _c: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, _c: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(2));
        self.0
            .lock()
            .expect("lock")
            .push(platform::current_processor());
        Ok(IterationResult {
            ops: 1,
            bytes: 0,
            extra: vec![],
        })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        let now = platform::current_processor();
        let mut g = self.0.lock().expect("lock");
        let bad = g.iter().any(|lp| *lp != now);
        g.clear();
        if bad {
            VerifyOutcome::Fail {
                errors: 1,
                detail: "iteration ran off the verify core".into(),
            }
        } else {
            VerifyOutcome::Pass
        }
    }
}

#[test]
fn q_core_cycle_visits_cores_in_order() {
    if core_count() < 2 {
        eprintln!("skip: needs 2 cores");
        return;
    }
    let (c0, c1) = {
        let cores = &platform::cached().topology.cores;
        (cores[0].clone(), cores[1].clone())
    };
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::CoreCycle;
    s.cores = vec![c0.id, c1.id];
    s.cycle_dwell = Duration::from_millis(150);
    s.duration = Duration::from_secs(1);
    s.verify_every = 1000;
    s.stop_on_error = true;
    let h = engine_of(Arc::new(CycleProbe))
        .start(s, vec![])
        .expect("start");
    let (evs, sum, _) = collect(h, |_, _| {});
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(
        count(&evs, |e| matches!(e, RunEvent::VerifyFailed { .. })),
        0
    );
    let (threads, affinity, cycle) = started(&evs);
    assert_eq!(threads, 1);
    assert_eq!(affinity, vec![c0.lps[0]]);
    assert_eq!(cycle, vec![c0.lps[0], c1.lps[0]]);
    let mut seq: Vec<LogicalProcessor> = Vec::new();
    for e in &evs {
        if let RunEvent::Iteration(it) = e {
            let lp = it.lp.expect("lp");
            if seq.last() != Some(&lp) {
                seq.push(lp);
            }
        }
    }
    assert!(seq.len() >= 3, "sequence {seq:?}");
    for (i, lp) in seq.iter().enumerate() {
        assert_eq!(
            *lp,
            if i % 2 == 0 { c0.lps[0] } else { c1.lps[0] },
            "sequence {seq:?}"
        );
    }
}

#[test]
fn q2_core_cycle_invalid() {
    let mut s = spec(Mode::Stress, 2);
    s.pinning = Pinning::CoreCycle;
    assert!(matches!(
        engine(B::Ok).start(s, vec![]),
        Err(EngineError::InvalidSpec(_))
    ));
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::CoreCycle;
    s.cycle_dwell = Duration::from_millis(50);
    assert!(matches!(
        engine(B::Ok).start(s, vec![]),
        Err(EngineError::InvalidSpec(_))
    ));
}

#[test]
fn run_spec_defaults_to_all_cores() {
    for id in ["cpu.heat", "cpu.clock", "cpu.memory"] {
        let s = RunSpec::new(id, Mode::Bench);
        assert_eq!(s.pinning, Pinning::None, "{id}");
        assert_eq!(s.threads, 0, "{id}");
        assert!(s.cores.is_empty(), "{id}");
        // A spec that went through its JSON form (store, GUI) is still unpinned.
        let back: RunSpec = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
        assert_eq!(back.pinning, Pinning::None, "{id}");
        assert_eq!(back.threads, 0, "{id}");
        assert!(back.cores.is_empty(), "{id}");
    }
}

#[test]
fn r_serde_backcompat() {
    // (a) RunSpec without cores / cycle_dwell.
    let mut v = serde_json::to_value(RunSpec::new("x", Mode::Stress)).unwrap();
    let o = v.as_object_mut().unwrap();
    assert!(o.remove("cores").is_some());
    assert!(o.remove("cycle_dwell").is_some());
    let s: RunSpec = serde_json::from_value(v).unwrap();
    assert!(s.cores.is_empty());
    assert_eq!(s.cycle_dwell, Duration::from_secs(30));

    // (b) events without lp.
    let lp = Some(LogicalProcessor {
        group: 0,
        number: 1,
    });
    let evs = vec![
        RunEvent::Iteration(engine::IterationRecord {
            repeat: 0,
            worker: 0,
            index: 0,
            t_start_ns: 0,
            duration_ns: 1,
            ops: 1,
            bytes: 0,
            extra: vec![],
            lp,
        }),
        RunEvent::VerifyFailed {
            repeat: 0,
            worker: 0,
            index: 0,
            t_ns: 0,
            errors: 1,
            detail: "d".into(),
            lp,
        },
        RunEvent::WorkloadError {
            repeat: 0,
            worker: 0,
            t_ns: 0,
            error: WlError::new(ErrorKind::Internal, "e"),
            lp,
        },
    ];
    for ev in evs {
        let mut v = serde_json::to_value(&ev).unwrap();
        assert!(v.as_object_mut().unwrap().remove("lp").is_some());
        let back: RunEvent = serde_json::from_value(v).unwrap();
        match back {
            RunEvent::Iteration(it) => assert!(it.lp.is_none()),
            RunEvent::VerifyFailed { lp, .. } | RunEvent::WorkloadError { lp, .. } => {
                assert!(lp.is_none())
            }
            _ => panic!("unexpected"),
        }
    }

    // (c) Started without cycle.
    let (evs, _, _) = run(
        B::Ok,
        {
            let mut s = spec(Mode::Stress, 1);
            s.max_iterations = Some(1);
            s
        },
        vec![],
    );
    let mut v = serde_json::to_value(&evs[0]).unwrap();
    assert!(v.as_object_mut().unwrap().remove("cycle").is_some());
    let back: RunEvent = serde_json::from_value(v).unwrap();
    let RunEvent::Started { cycle, .. } = back else {
        panic!("not Started")
    };
    assert!(cycle.is_empty());
}

// ---- hardware error sources ----

use telemetry::hwerr::{HwComponent, HwError, HwErrorOrigin, HwErrorSource, HwSeverity};

fn hw(sev: HwSeverity, comp: HwComponent, pre: bool) -> HwError {
    HwError {
        origin: HwErrorOrigin::Whea,
        severity: sev,
        component: comp,
        event_id: Some(19),
        record_id: None,
        time_created: None,
        apic_id: None,
        lp: None,
        bank: None,
        mci_status: None,
        mci_addr: None,
        mci_misc: None,
        error_type: None,
        mca_ipid: None,
        mci_synd: None,
        entry_id: None,
        preexisting: pre,
        detail: "scripted".into(),
    }
}

/// First poll() returns `on_poll`; finish() returns `on_finish`.
struct Scripted {
    name: &'static str,
    on_poll: Vec<HwError>,
    on_finish: Vec<HwError>,
}

impl HwErrorSource for Scripted {
    fn name(&self) -> &str {
        self.name
    }
    fn poll(&mut self) -> Vec<HwError> {
        std::mem::take(&mut self.on_poll)
    }
    fn finish(&mut self) -> Vec<HwError> {
        std::mem::take(&mut self.on_finish)
    }
}

struct PanicPoll;

impl HwErrorSource for PanicPoll {
    fn name(&self) -> &str {
        "panicky"
    }
    fn poll(&mut self) -> Vec<HwError> {
        panic!("boom poll");
    }
}

fn run_hw(s: RunSpec, hws: Vec<Box<dyn HwErrorSource>>) -> (Vec<RunEvent>, RunSummary) {
    let h = engine(B::Ok).start_with(s, vec![], hws).expect("start_with");
    let (evs, sum, _) = collect(h, |_, _| {});
    (evs, sum)
}

fn timed_spec() -> RunSpec {
    let mut s = spec(Mode::Stress, 1);
    s.max_iterations = Some(150);
    s.stop_on_error = false;
    s
}

fn hw_events(evs: &[RunEvent]) -> usize {
    count(evs, |e| matches!(e, RunEvent::HardwareError { .. }))
}

#[test]
fn hw_memory_errors_are_counted_separately() {
    let on_poll = vec![
        hw(HwSeverity::Corrected, HwComponent::Memory, false),
        hw(HwSeverity::Corrected, HwComponent::ProcessorCore, false),
        hw(HwSeverity::Corrected, HwComponent::Memory, true),
    ];
    let src = Scripted { name: "fake", on_poll, on_finish: vec![] };
    let (_, sum) = run_hw(timed_spec(), vec![Box::new(src)]);
    assert_eq!((sum.hw_errors, sum.hw_memory_errors), (2, 1));
}

#[test]
fn hw_a_corrected_marks_run() {
    let src = Scripted { name: "fake", on_poll: vec![hw(HwSeverity::Corrected, HwComponent::ProcessorCore, false)], on_finish: vec![] };
    let (evs, sum) = run_hw(timed_spec(), vec![Box::new(src)]);
    assert_eq!(hw_events(&evs), 1);
    assert_eq!(sum.hw_errors, 1);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert_eq!(sum.hw_sources, ["fake"]);
    assert!(matches!(evs.last(), Some(RunEvent::Finished(_))));
}

#[test]
fn hw_b_preexisting_and_info_do_not_count() {
    let src = Scripted {
        name: "fake",
        on_poll: vec![hw(HwSeverity::Corrected, HwComponent::ProcessorCore, true), hw(HwSeverity::Info, HwComponent::Generic, false)],
        on_finish: vec![],
    };
    let (evs, sum) = run_hw(timed_spec(), vec![Box::new(src)]);
    assert_eq!(hw_events(&evs), 2);
    assert_eq!(sum.hw_errors, 0);
    assert_eq!(sum.status, RunStatus::Completed);
}

#[test]
fn hw_c_stop_on_error_ends_early() {
    let src = Scripted { name: "fake", on_poll: vec![hw(HwSeverity::Corrected, HwComponent::ProcessorCore, false)], on_finish: vec![] };
    let mut s = spec(Mode::Bench, 1);
    s.repeats = 3;
    s.duration = Duration::from_secs(30);
    s.stop_on_error = true;
    let (evs, sum) = run_hw(s, vec![Box::new(src)]);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert!(sum.failure.is_none());
    assert_eq!(sum.hw_errors, 1);
    assert!(count(&evs, |e| matches!(e, RunEvent::RepeatFinished(_))) < 3);
}

fn hw_core_error_source() -> Vec<Box<dyn HwErrorSource>> {
    let on_poll = vec![hw(HwSeverity::Corrected, HwComponent::ProcessorCore, false)];
    vec![Box::new(Scripted { name: "fake", on_poll, on_finish: vec![] })]
}

#[test]
fn hw_error_stop_fails_ends_failed() {
    let mut s = spec(Mode::Bench, 1);
    s.repeats = 3;
    s.duration = Duration::from_secs(30);
    s.stop_on_error = true;
    s.error_stop_fails = true;
    let (evs, sum) = run_hw(s, hw_core_error_source());
    assert_eq!(sum.status, RunStatus::Failed);
    assert_eq!(sum.hw_errors, 1);
    let f = sum.failure.as_ref().expect("failure");
    assert_eq!(f.kind, ErrorKind::HardwareFault);
    assert!(f.message.starts_with("Stopped on error: hardware error: "), "{}", f.message);
    assert!(f.message.contains("scripted"), "{}", f.message);
    assert!(repeats_finished(&evs) < 3);
}

#[test]
fn hw_stress_stop_on_error_still_completes_with_errors() {
    let mut s = spec(Mode::Stress, 1);
    s.duration = Duration::from_secs(30);
    s.stop_on_error = true;
    let (_, sum) = run_hw(s, hw_core_error_source());
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    assert!(sum.failure.is_none());
    assert_eq!(sum.hw_errors, 1);
}

#[test]
fn bench_hw_error_limit_is_not_a_failure() {
    let mut s = spec(Mode::Bench, 1);
    s.repeats = 3;
    s.duration = Duration::from_secs(30);
    s.stop_on_error = true;
    s.error_stop_fails = true;
    s.abort.hw_errors = Some(1);
    let (_, sum) = run_hw(s, hw_core_error_source());
    assert_eq!(sum.status, RunStatus::Aborted);
    assert!(sum.failure.is_none());
}

#[test]
fn hw_c2_pcie_reported_but_does_not_stop() {
    let src = Scripted { name: "fake", on_poll: vec![hw(HwSeverity::Corrected, HwComponent::Pcie, false)], on_finish: vec![] };
    let mut s = timed_spec();
    s.stop_on_error = true;
    let (evs, sum) = run_hw(s, vec![Box::new(src)]);
    assert_eq!(hw_events(&evs), 1);
    assert_eq!(sum.hw_errors, 0);
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.iterations, 150);
}

#[test]
fn hw_d_panicking_source_is_disabled() {
    let good = Scripted { name: "fake", on_poll: vec![hw(HwSeverity::Fatal, HwComponent::Memory, false)], on_finish: vec![] };
    let (evs, sum) = run_hw(timed_spec(), vec![Box::new(PanicPoll), Box::new(good)]);
    assert_eq!(hw_events(&evs), 1);
    assert_eq!(sum.hw_errors, 1);
    assert_eq!(sum.hw_sources, ["panicky", "fake"]);
}

#[test]
fn hw_e_start_old_signature_works() {
    let mut s = timed_spec();
    s.max_iterations = Some(5);
    let (_, sum, _) = run(B::Ok, s, vec![]);
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.hw_errors, 0);
    assert!(sum.hw_sources.is_empty());
}

#[test]
fn hw_f_finish_events_arrive_before_finished() {
    let src = Scripted { name: "fake", on_poll: vec![], on_finish: vec![hw(HwSeverity::Corrected, HwComponent::ProcessorCore, false)] };
    let mut s = timed_spec();
    s.max_iterations = Some(5);
    let (evs, sum) = run_hw(s, vec![Box::new(src)]);
    assert_eq!(hw_events(&evs), 1);
    let pos = evs.iter().position(|e| matches!(e, RunEvent::HardwareError { .. })).unwrap();
    assert!(pos < evs.len() - 1);
    assert_eq!(sum.hw_errors, 1);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
}

#[test]
fn hw_g_event_and_summary_round_trip() {
    let mut e = hw(HwSeverity::Uncorrected, HwComponent::ProcessorCore, false);
    e.lp = Some(LogicalProcessor { group: 0, number: 3 });
    e.mci_status = Some(0xB000_0000_0000_0001);
    let ev = RunEvent::HardwareError { t_ns: 7, error: e.clone() };
    let back: RunEvent = serde_json::from_value(serde_json::to_value(&ev).unwrap()).unwrap();
    match back {
        RunEvent::HardwareError { t_ns, error } => assert_eq!((t_ns, error), (7, e)),
        _ => panic!("unexpected"),
    }
    // A summary stored before M1c has neither new field.
    let src = Scripted { name: "fake", on_poll: vec![], on_finish: vec![] };
    let (_, sum) = run_hw(
        {
            let mut s = timed_spec();
            s.max_iterations = Some(2);
            s
        },
        vec![Box::new(src)],
    );
    let mut v = serde_json::to_value(&sum).unwrap();
    let o = v.as_object_mut().unwrap();
    assert!(o.remove("hw_errors").is_some() && o.remove("hw_sources").is_some());
    assert!(o.remove("hw_memory_errors").is_some());
    let old: RunSummary = serde_json::from_value(v).unwrap();
    assert_eq!((old.hw_errors, old.hw_memory_errors), (0, 0));
    assert!(old.hw_sources.is_empty());
}

/// A Gpu-class wrapper around the mock workload.
struct GpuMock;

impl WorkloadFactory for GpuMock {
    fn descriptor(&self) -> Descriptor {
        Descriptor { id: "test.gpumock".into(), class: WorkloadClass::Gpu, ..Mock(B::Ok).descriptor() }
    }
    fn create(&self) -> Box<dyn Workload> {
        Mock(B::Ok).create()
    }
}

fn gpu_engine() -> Engine {
    let mut r = Registry::new();
    r.register(Arc::new(GpuMock)).expect("register");
    Engine::new(r)
}

fn gpu_spec(threads: u32) -> RunSpec {
    let mut s = spec(Mode::Stress, threads);
    s.workload_id = "test.gpumock".into();
    s.max_iterations = Some(3);
    s.duration = Duration::from_secs(10);
    s
}

#[test]
fn gpu_class_runs_one_worker_for_any_thread_count() {
    for requested in [0, 4] {
        let h = gpu_engine().start(gpu_spec(requested), vec![]).expect("start");
        let (evs, sum, _) = collect(h, |_, _| {});
        match &evs[0] {
            RunEvent::Started { spec, threads, .. } => assert_eq!((spec.threads, *threads), (1, 1)),
            _ => panic!("first event is not Started"),
        }
        assert_eq!(sum.status, RunStatus::Completed);
        assert_eq!(sum.iterations, 3);
    }
}

#[test]
fn threads_auto_marks_engine_resolved_counts() {
    let started_auto = |h: RunHandle| match collect(h, |_, _| {}).0.remove(0) {
        RunEvent::Started { spec, .. } => (spec.threads, spec.threads_auto),
        _ => panic!("first event is not Started"),
    };
    let mut s = spec(Mode::Stress, 0);
    s.max_iterations = Some(1);
    let (threads, auto) = started_auto(engine(B::Ok).start(s, vec![]).expect("start"));
    assert!(auto && threads >= 1, "{threads} {auto}");
    let mut s = spec(Mode::Stress, 2);
    s.max_iterations = Some(1);
    s.threads_auto = true; // a caller-supplied value is overwritten
    assert_eq!(started_auto(engine(B::Ok).start(s, vec![]).expect("start")), (2, false));
    // GPU under Pinning::None always runs one worker whatever was asked: automatic.
    let (threads, auto) = started_auto(gpu_engine().start(gpu_spec(4), vec![]).expect("start"));
    assert_eq!((threads, auto), (1, true));
}

#[test]
fn gpu_class_rejects_pinning() {
    let mut s = gpu_spec(0);
    s.pinning = Pinning::Cores;
    assert!(matches!(gpu_engine().start(s, vec![]), Err(EngineError::InvalidSpec(m)) if m.contains("pinning")));
}

#[test]
fn k_workload_info_per_repeat_and_worker() {
    let mut s = spec(Mode::Bench, 2);
    s.max_iterations = Some(3);
    s.repeats = 2;
    let (evs, sum, _) = run(B::Describe, s, vec![]);
    assert_eq!(sum.status, RunStatus::Completed);
    let infos: Vec<(usize, u32, u32)> = evs
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            RunEvent::WorkloadInfo { repeat, worker, info, .. } => {
                assert_eq!(info["kind"], "mock");
                Some((i, *repeat, *worker))
            }
            _ => None,
        })
        .collect();
    assert_eq!(infos.len(), 4);
    for repeat in 0..2u32 {
        let started = evs.iter().position(|e| matches!(e, RunEvent::RepeatStarted { repeat: r, .. } if *r == repeat)).unwrap();
        let first_iter = evs.iter().position(|e| matches!(e, RunEvent::Iteration(it) if it.repeat == repeat)).unwrap();
        for worker in 0..2u32 {
            let (i, _, _) = *infos.iter().find(|(_, r, w)| *r == repeat && *w == worker).expect("info per worker");
            assert!(started < i && i < first_iter, "repeat {repeat} worker {worker}: {started} {i} {first_iter}");
        }
    }
}

#[test]
fn k2_no_workload_info_without_describe() {
    let mut s = spec(Mode::Stress, 1);
    s.max_iterations = Some(2);
    let (evs, _, _) = run(B::Ok, s, vec![]);
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::WorkloadInfo { .. })), 0);
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::TelemetryDevices { .. })), 0);
}

struct WithDevice;

impl TelemetryProvider for WithDevice {
    fn name(&self) -> &str {
        "withdev"
    }
    fn channels(&self) -> Vec<telemetry::ChannelDesc> {
        vec![]
    }
    fn devices(&self) -> Vec<telemetry::TelemetryDevice> {
        vec![telemetry::TelemetryDevice {
            provider: "withdev".into(),
            channel_prefix: "withdev.gpu0_".into(),
            name: "Dev".into(),
            pci_bus_id: None,
            pcie: None,
        }]
    }
    fn sample(&mut self) -> Vec<telemetry::Reading> {
        vec![]
    }
}

#[test]
fn k3_telemetry_devices_after_started() {
    let mut s = spec(Mode::Bench, 1);
    s.max_iterations = Some(2);
    s.repeats = 2;
    let (evs, _, _) = run(B::Ok, s, vec![Box::new(WithDevice)]);
    let devs: Vec<usize> =
        evs.iter().enumerate().filter(|(_, e)| matches!(e, RunEvent::TelemetryDevices { .. })).map(|(i, _)| i).collect();
    assert_eq!(devs.len(), 1);
    let first_repeat = evs.iter().position(|e| matches!(e, RunEvent::RepeatStarted { .. })).unwrap();
    assert!(0 < devs[0] && devs[0] < first_repeat);
    if let RunEvent::TelemetryDevices { devices, .. } = &evs[devs[0]] {
        assert_eq!(devices[0].channel_prefix, "withdev.gpu0_");
    }
}

#[test]
fn validate_ok_returns_descriptor() {
    let d = engine(B::Ok).validate(&spec(Mode::Stress, 2)).expect("valid");
    assert_eq!(d.id, "test.mock");
}

#[test]
fn validate_unknown_workload() {
    let mut s = spec(Mode::Stress, 0);
    s.workload_id = "test.nope".into();
    assert!(matches!(engine(B::Ok).validate(&s), Err(EngineError::UnknownWorkload(_))));
}

#[test]
fn validate_invalid_params() {
    let mut s = spec(Mode::Stress, 0);
    s.params = json!({"n": 0});
    assert!(matches!(engine(B::Ok).validate(&s), Err(EngineError::InvalidParams(_))));
}

#[test]
fn validate_cores_without_pinning() {
    let mut s = spec(Mode::Stress, 0);
    s.cores = vec![0];
    assert!(matches!(engine(B::Ok).validate(&s), Err(EngineError::InvalidSpec(m)) if m.contains("cores requires")));
}

#[test]
fn validate_core_cycle_rules() {
    let mut s = spec(Mode::Stress, 2);
    s.pinning = Pinning::CoreCycle;
    assert!(matches!(engine(B::Ok).validate(&s), Err(EngineError::InvalidSpec(m)) if m.contains("exactly one worker")));
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::CoreCycle;
    s.cycle_dwell = Duration::from_millis(50);
    assert!(matches!(engine(B::Ok).validate(&s), Err(EngineError::InvalidSpec(m)) if m.contains("cycle_dwell")));
    s.cycle_dwell = Duration::from_secs(1);
    assert!(engine(B::Ok).validate(&s).is_ok());
}

#[test]
fn validate_abort_sustain_zero() {
    let mut s = spec(Mode::Stress, 0);
    s.abort.sustain = 0;
    assert!(matches!(engine(B::Ok).validate(&s), Err(EngineError::InvalidSpec(m)) if m.contains("sustain")));
}

#[test]
fn preflight_ok_returns_descriptor() {
    let mut s = spec(Mode::Stress, 2);
    s.pinning = Pinning::None;
    assert_eq!(engine(B::Ok).preflight(&s).expect("preflight").id, "test.mock");
}

#[test]
fn preflight_rejects_what_validate_rejects() {
    let mut s = spec(Mode::Stress, 0);
    s.workload_id = "nope".into();
    assert!(matches!(engine(B::Ok).preflight(&s), Err(EngineError::UnknownWorkload(_))));
}

#[test]
fn preflight_physical_first_too_many_threads() {
    let mut s = spec(Mode::Stress, 1_000_000);
    s.pinning = Pinning::PhysicalFirst;
    assert!(engine(B::Ok).validate(&s).is_ok());
    assert!(matches!(
        engine(B::Ok).preflight(&s),
        Err(EngineError::InvalidSpec(m)) if m.contains("physical_first needs threads") || m.contains("topology detection failed")
    ));
}

#[test]
fn preflight_unknown_core() {
    let mut s = spec(Mode::Stress, 0);
    s.pinning = Pinning::Cores;
    s.cores = vec![u32::MAX - 1];
    assert!(engine(B::Ok).validate(&s).is_ok());
    assert!(matches!(
        engine(B::Ok).preflight(&s),
        Err(EngineError::InvalidSpec(m)) if m.contains("unknown core id") || m.contains("topology detection failed")
    ));
}

fn chan(id: &str, kind: telemetry::ChannelKind) -> telemetry::ChannelDesc {
    telemetry::ChannelDesc { id: id.into(), name: id.into(), unit: String::new(), kind }
}

#[test]
fn unsatisfied_limits_order_and_without() {
    use engine::{AbortLimits, ChannelLimit, UnsatisfiedLimit as U};
    use telemetry::ChannelKind as K;
    let limits = AbortLimits {
        temp_c: Some(90.0),
        power_w: Some(100.0),
        channels: vec![ChannelLimit { channel: "a".into(), max: 1.0 }, ChannelLimit { channel: "b".into(), max: 2.0 }],
        hw_errors: Some(1),
        stall: Some(Duration::from_secs(10)),
        sustain: 1,
    };
    let chans = [chan("x.t", K::TemperatureC), chan("a", K::Percent)];
    let u = engine::unsatisfied_limits(&limits, &chans, false);
    assert_eq!(u, vec![U::Power, U::Channel("b".into()), U::HwErrors]);
    let kept = limits.without(&u);
    assert_eq!(kept.temp_c, Some(90.0));
    assert_eq!(kept.power_w, None);
    assert_eq!(kept.channels, vec![ChannelLimit { channel: "a".into(), max: 1.0 }]);
    assert_eq!(kept.hw_errors, None);
    assert_eq!(kept.stall, Some(Duration::from_secs(10)));
    // A configured power limit is not a measured power channel.
    let only_limit = [chan("x.gpu0_power_limit", K::PowerW)];
    let p = AbortLimits { power_w: Some(100.0), ..AbortLimits::default() };
    assert_eq!(engine::unsatisfied_limits(&p, &only_limit, true), vec![U::Power]);
    assert_eq!(U::Power.to_string(), "abort power limit set but no measured power channel is available (enable telemetry)");
}

// ---- idle<->load schedule ----

/// Sleeps `iter_ms` per iteration; verify fails from iteration `fail_from` on (0 = never).
struct Sleepy {
    iter_ms: u64,
    fail_from: u64,
}

impl WorkloadFactory for Sleepy {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "test.sleepy".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "sleepy".into(),
            description: "sleepy".into(),
            stresses: Vec::new(),
            params_schema: json!({"type":"object"}),
            default_params: json!({}),
            ops_unit: "ops".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(SleepyWl { iter_ms: self.iter_ms, fail_from: self.fail_from, count: 0 })
    }
}

struct SleepyWl {
    iter_ms: u64,
    fail_from: u64,
    count: u64,
}

impl Workload for SleepyWl {
    fn prepare(&mut self, _ctx: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(self.iter_ms));
        self.count += 1;
        Ok(IterationResult { ops: 10, bytes: 80, extra: vec![] })
    }
    fn verify(&mut self, _ctx: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        if self.fail_from > 0 && self.count >= self.fail_from {
            VerifyOutcome::Fail { errors: 1, detail: "sleepy".into() }
        } else {
            VerifyOutcome::Pass
        }
    }
}

fn sleepy_spec(threads: u32, duration_ms: u64, load_ms: u64, idle_ms: &[u64]) -> RunSpec {
    let mut s = RunSpec::new("test.sleepy", Mode::Stress);
    s.threads = threads;
    s.duration = Duration::from_millis(duration_ms);
    s.telemetry_interval = Duration::from_millis(50);
    s.stop_on_error = false;
    s.load_schedule = Some(engine::LoadSchedule { load_ms, idle_ms: idle_ms.to_vec() });
    s
}

fn run_sleepy(iter_ms: u64, fail_from: u64, s: RunSpec) -> (Vec<RunEvent>, RunSummary, Duration) {
    let mut r = Registry::new();
    r.register(Arc::new(Sleepy { iter_ms, fail_from })).expect("register");
    let h = Engine::new(r).start(s, vec![]).expect("start");
    collect(h, |_, _| {})
}

fn iterations(evs: &[RunEvent]) -> Vec<&engine::IterationRecord> {
    evs.iter()
        .filter_map(|e| if let RunEvent::Iteration(it) = e { Some(it) } else { None })
        .collect()
}

fn idle_before(it: &engine::IterationRecord) -> Option<f64> {
    it.extra.iter().find(|m| m.name == engine::IDLE_BEFORE_METRIC).map(|m| m.value)
}

#[test]
fn sched_a_all_workers_idle_together() {
    let (evs, sum, _) = run_sleepy(40, 0, sleepy_spec(2, 600, 20, &[5]));
    assert_eq!(sum.status, RunStatus::Completed);
    let its = iterations(&evs);
    let mut per_worker: Vec<Vec<&engine::IterationRecord>> = vec![vec![], vec![]];
    for it in &its {
        per_worker[it.worker as usize].push(it);
    }
    for w in &mut per_worker {
        w.sort_by_key(|it| it.index);
        assert!(w.iter().filter(|it| idle_before(it).is_some()).count() >= 3, "too few idles");
        assert!(w[0].extra.is_empty(), "no idle before the first window");
        for it in w.iter() {
            if let Some(ms) = idle_before(it) {
                assert!(ms >= 5.0, "idle_before {ms}");
            }
        }
    }
    // One iteration per window (iteration 40 ms > load 20 ms): window c is iteration c of every worker.
    let cycles = per_worker.iter().map(Vec::len).min().unwrap();
    assert!(cycles >= 4);
    for c in 1..cycles {
        let restart = per_worker.iter().map(|w| w[c].t_start_ns).min().unwrap();
        let prev_end = per_worker.iter().map(|w| w[c - 1].t_start_ns + w[c - 1].duration_ns).max().unwrap();
        assert!(restart >= prev_end + 5_000_000, "cycle {c}: restart {restart} prev_end {prev_end}");
    }
    assert!(sum.repeats[0].ops_per_sec > 0.0);
}

#[test]
fn sched_b_idle_is_not_busy_time() {
    let (evs, sum, _) = run_sleepy(10, 0, sleepy_spec(1, 400, 20, &[30]));
    let busy: u64 = iterations(&evs).iter().map(|it| it.duration_ns).sum();
    assert!(busy > 0);
    assert!((busy as f64) < 0.8 * sum.repeats[0].wall_ns as f64, "busy {busy} wall {}", sum.repeats[0].wall_ns);
}

#[test]
fn sched_c_validation() {
    let e = engine(B::Ok);
    let bad = |load_ms: u64, idle_ms: Vec<u64>| {
        let mut s = spec(Mode::Stress, 1);
        s.load_schedule = Some(engine::LoadSchedule { load_ms, idle_ms });
        matches!(e.validate(&s), Err(EngineError::InvalidSpec(m)) if m.contains("load_schedule"))
    };
    assert!(bad(5, vec![5]));
    assert!(bad(250, vec![]));
    assert!(bad(250, vec![0]));
    assert!(bad(250, vec![1; 17]));
    assert!(bad(250, vec![600_001]));
    assert!(bad(600_001, vec![5]));
    let mut s = spec(Mode::Stress, 1);
    s.load_schedule = Some(engine::LoadSchedule::default());
    assert!(e.validate(&s).is_ok());
    s.load_schedule = Some(engine::LoadSchedule { load_ms: 10, idle_ms: vec![1; 16] });
    assert!(e.validate(&s).is_ok());
}

#[test]
fn sched_d_cancel_during_idle() {
    let mut s = spec(Mode::Stress, 2);
    s.duration = Duration::from_secs(60);
    s.load_schedule = Some(engine::LoadSchedule { load_ms: 10, idle_ms: vec![10_000] });
    let h = engine(B::Ok).start(s, vec![]).expect("start");
    let mut cancelled_at = None;
    let (_, sum, _) = collect(h, |ev, h| {
        if matches!(ev, RunEvent::Iteration(_)) && cancelled_at.is_none() {
            std::thread::sleep(Duration::from_millis(200));
            cancelled_at = Some(Instant::now());
            h.cancel();
        }
    });
    assert_eq!(sum.status, RunStatus::Cancelled);
    assert!(cancelled_at.expect("cancelled").elapsed() < Duration::from_secs(2));
}

#[test]
fn sched_e_idle_is_not_a_stall() {
    let mut s = spec(Mode::Stress, 1);
    s.duration = Duration::from_millis(3500);
    s.abort.stall = Some(Duration::from_secs(1));
    s.load_schedule = Some(engine::LoadSchedule { load_ms: 10, idle_ms: vec![1500] });
    let (_, sum, _) = run(B::Ok, s, vec![]);
    assert!(sum.abort.is_none(), "{:?}", sum.abort);
    assert_eq!(sum.status, RunStatus::Completed);
}

#[test]
fn sched_f_verify_failure_names_the_idle() {
    let mut s = sleepy_spec(1, 5000, 10, &[5]);
    s.stop_on_error = true;
    let (evs, sum, _) = run_sleepy(4, 30, s);
    assert_eq!(sum.status, RunStatus::CompletedWithErrors);
    let detail = evs
        .iter()
        .find_map(|e| if let RunEvent::VerifyFailed { detail, .. } = e { Some(detail.clone()) } else { None })
        .expect("verify failure");
    assert!(detail.starts_with("sleepy (load window after "), "{detail}");
    assert!(detail.ends_with(" ms idle)"), "{detail}");
}

#[test]
fn sched_g_serde() {
    let s = RunSpec::new("x", Mode::Stress);
    assert!(s.load_schedule.is_none());
    let v = serde_json::to_value(&s).unwrap();
    assert!(v.get("load_schedule").is_none());
    let back: RunSpec = serde_json::from_value(v).unwrap();
    assert!(back.load_schedule.is_none());

    let mut s = s;
    s.load_schedule = Some(engine::LoadSchedule::default());
    let v = serde_json::to_value(&s).unwrap();
    assert_eq!(v["load_schedule"], json!({"load_ms": 250, "idle_ms": [2, 20, 200, 2000]}));
    let back: RunSpec = serde_json::from_value(v).unwrap();
    assert_eq!(back.load_schedule, s.load_schedule);

    let ls = engine::LoadSchedule::from_parts(None, &[]);
    assert_eq!(ls, engine::LoadSchedule::default());
    let ls = engine::LoadSchedule::from_parts(Some(Duration::from_millis(100)), &[Duration::from_micros(5500)]);
    assert_eq!(ls, engine::LoadSchedule { load_ms: 100, idle_ms: vec![5] });
}

/// Measurement, not an assertion: median idle_before for a 2 ms idle. Run with
/// `cargo test -p engine --test engine_runs sched_h -- --ignored --nocapture`.
#[test]
#[ignore]
fn sched_h_measure_short_idle() {
    let mut s = sleepy_spec(1, 1000, 10, &[2]);
    s.telemetry_interval = Duration::from_millis(500);
    let (evs, _, _) = run_sleepy(1, 0, s);
    let mut v: Vec<f64> = iterations(&evs).iter().filter_map(|it| idle_before(it)).collect();
    v.sort_by(f64::total_cmp);
    println!("idle_before samples {} median {:.3} ms min {:.3} max {:.3}", v.len(), v[v.len() / 2], v[0], v[v.len() - 1]);
}

// ---- soak phases (idle baseline / cooldown) ----

fn soak_spec(idle_before_ms: u64, cooldown_ms: u64, duration_ms: u64) -> RunSpec {
    let mut s = spec(Mode::Stress, 1);
    s.duration = Duration::from_millis(duration_ms);
    s.soak = Some(engine::Soak { idle_before_ms, cooldown_ms });
    s
}

fn tele() -> Vec<Box<dyn TelemetryProvider>> {
    vec![Box::new(SyntheticProvider::new(1, 2))]
}

/// (index, t_ns, planned_ms) of the soak marker for `phase`.
fn soak_marker(evs: &[RunEvent], phase: engine::SoakPhase) -> Option<(usize, u64, u64)> {
    evs.iter().enumerate().find_map(|(i, e)| match e {
        RunEvent::SoakPhase { t_ns, phase: p, planned_ms } if *p == phase => Some((i, *t_ns, *planned_ms)),
        _ => None,
    })
}

fn soak_markers(evs: &[RunEvent]) -> usize {
    count(evs, |e| matches!(e, RunEvent::SoakPhase { .. }))
}

fn tele_in(evs: &[RunEvent], from: usize, to: usize) -> usize {
    evs[from..to].iter().filter(|e| matches!(e, RunEvent::Telemetry { .. })).count()
}

/// The phases wrap the load: marker order, spacing, telemetry on both sides and iterations inside the load window.
fn assert_wraps(evs: &[RunEvent], sum: &RunSummary, idle_ms: u64, cool_ms: u64) {
    use engine::SoakPhase as P;
    let (ib_i, ib_t, ib_ms) = soak_marker(evs, P::IdleBaseline).expect("idle baseline marker");
    let (ld_i, ld_t, ld_ms) = soak_marker(evs, P::Load).expect("load marker");
    let (cd_i, cd_t, cd_ms) = soak_marker(evs, P::Cooldown).expect("cooldown marker");
    assert_eq!((ib_ms, ld_ms, cd_ms), (idle_ms, 0, cool_ms));
    let first_rep = evs.iter().position(|e| matches!(e, RunEvent::RepeatStarted { .. })).expect("repeat started");
    let last_rep = evs.iter().rposition(|e| matches!(e, RunEvent::RepeatFinished(_))).expect("repeat finished");
    let fin = evs.len() - 1;
    assert!(matches!(evs[fin], RunEvent::Finished(_)));
    assert!(ib_i < ld_i && ld_i < first_rep && first_rep < last_rep && last_rep < cd_i && cd_i < fin);
    assert!(ld_t >= ib_t + idle_ms * 1_000_000, "load {ld_t} idle {ib_t}");
    assert!(tele_in(evs, ib_i, ld_i) >= 2, "telemetry in the baseline");
    assert!(tele_in(evs, cd_i, fin) >= 2, "telemetry in the cooldown");
    for it in iterations(evs) {
        assert!(it.t_start_ns >= ld_t, "iteration before the load marker");
        assert!(it.t_start_ns + it.duration_ns <= cd_t, "iteration after the cooldown marker");
    }
    assert!(sum.wall_ns >= cd_t + cool_ms * 1_000_000, "wall {} cooldown {cd_t}", sum.wall_ns);
}

#[test]
fn soak_phases_wrap_the_load() {
    let (evs, sum, _) = run(B::Ok, soak_spec(300, 300, 300), tele());
    assert_eq!(sum.status, RunStatus::Completed);
    assert_wraps(&evs, &sum, 300, 300);
}

#[test]
fn soak_phases_wrap_a_load_schedule() {
    let mut s = soak_spec(300, 300, 300);
    s.load_schedule = Some(engine::LoadSchedule::default());
    let (evs, sum, _) = run(B::Ok, s, tele());
    assert_eq!(sum.status, RunStatus::Completed);
    assert_wraps(&evs, &sum, 300, 300);
}

#[test]
fn soak_phases_wrap_an_iteration_bounded_run() {
    let mut s = soak_spec(300, 300, 0);
    s.max_iterations = Some(5);
    let (evs, sum, _) = run(B::Ok, s, tele());
    assert_eq!(sum.status, RunStatus::Completed);
    assert_wraps(&evs, &sum, 300, 300);
}

#[test]
fn soak_phases_wrap_every_repeat_of_a_bench_run() {
    let mut s = soak_spec(200, 200, 150);
    s.mode = Mode::Bench;
    s.repeats = 2;
    let (evs, sum, _) = run(B::Ok, s, tele());
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.repeats.len(), 2);
    assert_eq!(soak_markers(&evs), 3, "one baseline, one load, one cooldown for the whole run");
    assert_wraps(&evs, &sum, 200, 200);
}

#[test]
fn soak_idle_only_and_cooldown_only() {
    use engine::SoakPhase as P;
    let (evs, sum, _) = run(B::Ok, soak_spec(200, 0, 100), tele());
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(soak_markers(&evs), 2);
    assert!(soak_marker(&evs, P::IdleBaseline).is_some() && soak_marker(&evs, P::Load).is_some());
    let (evs, sum, _) = run(B::Ok, soak_spec(0, 200, 100), tele());
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(soak_markers(&evs), 2);
    let (_, ld_t, _) = soak_marker(&evs, P::Load).expect("load");
    let (_, cd_t, cd_ms) = soak_marker(&evs, P::Cooldown).expect("cooldown");
    assert_eq!(cd_ms, 200);
    assert!(ld_t < 100_000_000, "load starts at once without a baseline: {ld_t}");
    assert!(sum.wall_ns >= cd_t + 200_000_000);
}

#[test]
fn cancel_during_idle_baseline() {
    let h = engine(B::Ok).start(soak_spec(10_000, 0, 300), tele()).expect("start");
    let mut cancelled_at = None;
    let (evs, sum, _) = collect(h, |ev, h| {
        if matches!(ev, RunEvent::SoakPhase { .. }) && cancelled_at.is_none() {
            std::thread::sleep(Duration::from_millis(200));
            cancelled_at = Some(Instant::now());
            h.cancel();
        }
    });
    assert!(cancelled_at.expect("cancelled").elapsed() < Duration::from_secs(1));
    assert_eq!(sum.status, RunStatus::Cancelled);
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::RepeatStarted { .. })), 0);
    assert!(soak_marker(&evs, engine::SoakPhase::Load).is_none());
    assert!(soak_marker(&evs, engine::SoakPhase::Cooldown).is_none());
}

#[test]
fn cancel_during_cooldown_keeps_load_status() {
    let h = engine(B::Ok).start(soak_spec(0, 10_000, 200), tele()).expect("start");
    let mut cancelled_at = None;
    let (evs, sum, _) = collect(h, |ev, h| {
        if matches!(ev, RunEvent::SoakPhase { phase: engine::SoakPhase::Cooldown, .. }) && cancelled_at.is_none() {
            std::thread::sleep(Duration::from_millis(100));
            cancelled_at = Some(Instant::now());
            h.cancel();
        }
    });
    assert!(cancelled_at.expect("cancelled").elapsed() < Duration::from_secs(1));
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.repeats.len(), 1);
    assert!(soak_marker(&evs, engine::SoakPhase::Cooldown).is_some());
}

#[test]
fn cancel_during_the_load_skips_the_cooldown() {
    let h = engine(B::Ok).start(soak_spec(0, 10_000, 30_000), tele()).expect("start");
    let (evs, sum, _) = collect(h, |ev, h| {
        if matches!(ev, RunEvent::Iteration(_)) {
            h.cancel();
        }
    });
    assert_eq!(sum.status, RunStatus::Cancelled);
    assert!(soak_marker(&evs, engine::SoakPhase::Cooldown).is_none());
}

#[test]
fn no_soak_emits_no_soak_events() {
    let mut s = spec(Mode::Stress, 1);
    s.duration = Duration::from_millis(200);
    let (evs, sum, _) = run(B::Ok, s, tele());
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(soak_markers(&evs), 0);
}

#[test]
fn soak_validation() {
    let e = engine(B::Ok);
    let with = |idle_before_ms: u64, cooldown_ms: u64| {
        let mut s = spec(Mode::Stress, 1);
        s.soak = Some(engine::Soak { idle_before_ms, cooldown_ms });
        e.validate(&s)
    };
    assert!(matches!(with(0, 0), Err(EngineError::InvalidSpec(m)) if m.contains("soak")));
    assert!(matches!(with(engine::Soak::MAX_MS + 1, 0), Err(EngineError::InvalidSpec(m)) if m.contains("soak")));
    assert!(matches!(with(0, engine::Soak::MAX_MS + 1), Err(EngineError::InvalidSpec(m)) if m.contains("soak")));
    assert!(with(engine::Soak::MAX_MS, engine::Soak::MAX_MS).is_ok());
    assert!(with(1, 0).is_ok() && with(0, 1).is_ok());
}

#[test]
fn soak_serde() {
    let s = RunSpec::new("x", Mode::Stress);
    let v = serde_json::to_value(&s).unwrap();
    assert!(v.get("soak").is_none());
    assert!(serde_json::from_value::<RunSpec>(v).unwrap().soak.is_none());
    let mut s = s;
    s.soak = Some(engine::Soak { idle_before_ms: 1000, cooldown_ms: 2000 });
    let v = serde_json::to_value(&s).unwrap();
    assert_eq!(v["soak"], json!({"idle_before_ms": 1000, "cooldown_ms": 2000}));
    assert_eq!(serde_json::from_value::<RunSpec>(v).unwrap().soak, s.soak);
    let c: engine::Soak = serde_json::from_value(json!({"cooldown_ms": 5})).unwrap();
    assert_eq!(c, engine::Soak { idle_before_ms: 0, cooldown_ms: 5 });
    let ev = RunEvent::SoakPhase { t_ns: 7, phase: engine::SoakPhase::IdleBaseline, planned_ms: 9 };
    let v = serde_json::to_value(&ev).unwrap();
    assert!(v.to_string().contains("idle_baseline"), "{v}");
    assert!(matches!(
        serde_json::from_value::<RunEvent>(v).unwrap(),
        RunEvent::SoakPhase { t_ns: 7, phase: engine::SoakPhase::IdleBaseline, planned_ms: 9 }
    ));
}

#[test]
fn soak_from_parts_and_total() {
    let s = engine::Soak::from_parts(Some(Duration::from_micros(2500)), None);
    assert_eq!(s, engine::Soak { idle_before_ms: 2, cooldown_ms: 0 });
    let s = engine::Soak::from_parts(Some(Duration::from_secs(120)), Some(Duration::from_secs(300)));
    assert_eq!(s, engine::Soak { idle_before_ms: 120_000, cooldown_ms: 300_000 });
    assert_eq!(s.total(), Duration::from_secs(420));
    assert_eq!(engine::Soak::from_parts(Some(Duration::MAX), None).idle_before_ms, u64::MAX);
}

#[test]
fn soak_idle_phases_are_not_a_stall() {
    let mut s = soak_spec(1200, 1200, 300);
    s.abort.stall = Some(Duration::from_secs(1));
    let (evs, sum, _) = run(B::Ok, s, tele());
    assert!(sum.abort.is_none(), "{:?}", sum.abort);
    assert_eq!(sum.status, RunStatus::Completed);
    assert_wraps(&evs, &sum, 1200, 1200);
}

/// A workload that attributes its iterations to parts: `plan` is (part label or None, ops, sleep ms) per iteration,
/// `finished()` is true after the last one.
struct PartsFactory(Vec<(Option<&'static str>, u64, u64)>);

struct PartsWl {
    plan: Vec<(Option<&'static str>, u64, u64)>,
    at: usize,
    last: Option<&'static str>,
}

impl WorkloadFactory for PartsFactory {
    fn descriptor(&self) -> Descriptor {
        let mut d = Mock(B::Ok).descriptor();
        d.id = "test.parts".into();
        d
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(PartsWl { plan: self.0.clone(), at: 0, last: None })
    }
}

impl Workload for PartsWl {
    fn prepare(&mut self, _c: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, _c: &WorkerCtx) -> Result<IterationResult, WlError> {
        let (part, ops, ms) = self.plan[self.at];
        std::thread::sleep(Duration::from_millis(ms));
        self.at += 1;
        self.last = part;
        Ok(IterationResult { ops, bytes: 0, extra: vec![] })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Pass
    }
    fn part(&self) -> Option<&str> {
        self.last
    }
    fn finished(&self) -> bool {
        self.at >= self.plan.len()
    }
}

#[test]
fn parts_are_summed_per_part_and_finished_ends_the_repeat() {
    let plan = vec![(None, 0, 1), (Some("a"), 100, 10), (Some("a"), 100, 10), (Some("b"), 50, 20), (None, 0, 1)];
    let s = {
        let mut s = RunSpec::new("test.parts", Mode::Bench);
        s.threads = 2;
        s.repeats = 2;
        s.duration = Duration::from_secs(60);
        s.telemetry_interval = Duration::from_millis(50);
        s
    };
    let (_, sum, el) = {
        let h = engine_of(Arc::new(PartsFactory(plan))).start(s, vec![]).expect("start");
        collect(h, |_, _| {})
    };
    assert!(el < Duration::from_secs(3), "the repeat must end on finished(), not the 60 s deadline: {el:?}");
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.errors, 0);
    assert_eq!(sum.repeats.len(), 2);
    for r in &sum.repeats {
        assert_eq!(r.iterations, 10, "5 iterations x 2 workers");
        let names: Vec<&str> = r.parts.iter().map(|p| p.part.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        let (a, b) = (&r.parts[0], &r.parts[1]);
        assert_eq!((a.ops, b.ops), (400, 100), "ops of both workers");
        assert!(a.busy_ns >= 40_000_000 && b.busy_ns >= 40_000_000, "{a:?} {b:?}");
        // Per worker 200 ops in >= 20 ms (a) and 50 ops in >= 20 ms (b); two workers add.
        assert!(a.ops_per_sec > 0.0 && a.ops_per_sec <= 2.0 * 200.0 / 0.020 * 1.001, "{}", a.ops_per_sec);
        assert!(b.ops_per_sec > 0.0 && b.ops_per_sec <= 2.0 * 50.0 / 0.020 * 1.001, "{}", b.ops_per_sec);
        let want = a.ops as f64 / (a.busy_ns as f64 / 1e9 / 2.0);
        assert!((a.ops_per_sec - want).abs() / want < 0.15, "{} vs {want}", a.ops_per_sec);
    }
}

#[test]
fn a_workload_without_parts_serializes_no_parts_key() {
    let mut s = spec(Mode::Bench, 1);
    s.max_iterations = Some(2);
    s.repeats = 1;
    let (_, sum, _) = run(B::Ok, s, vec![]);
    assert!(sum.repeats[0].parts.is_empty());
    let v = serde_json::to_value(&sum.repeats[0]).unwrap();
    assert!(v.get("parts").is_none(), "{v}");
    let old = json!({"repeat": 0, "wall_ns": 1, "busy_ns": 1, "ops": 1, "bytes": 0, "ops_per_sec": 1.0, "iterations": 1, "errors": 0});
    let r: engine::RepeatSummary = serde_json::from_value(old).unwrap();
    assert!(r.parts.is_empty() && r.skipped_parts.is_empty());
    assert!(v.get("skipped_parts").is_none(), "{v}");
    let mut with = r.clone();
    with.parts.push(engine::PartSummary { part: "x".into(), ops: 3, busy_ns: 4, ops_per_sec: 5.0 });
    let back: engine::RepeatSummary = serde_json::from_value(serde_json::to_value(&with).unwrap()).unwrap();
    assert_eq!(back.parts, with.parts);
}

/// A workload that skips parts: worker `w` (by its worker index, not by creation order) reports `skipped[w]` (labels)
/// from `skipped_parts()` and finishes after one iteration.
struct SkipFactory(Vec<Vec<&'static str>>);

struct SkipWl {
    table: Vec<Vec<&'static str>>,
    skipped: Vec<&'static str>,
    done: bool,
}

impl WorkloadFactory for SkipFactory {
    fn descriptor(&self) -> Descriptor {
        let mut d = Mock(B::Ok).descriptor();
        d.id = "test.skips".into();
        d
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(SkipWl { table: self.0.clone(), skipped: Vec::new(), done: false })
    }
}

impl Workload for SkipWl {
    fn prepare(&mut self, c: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        self.skipped = self.table.get(c.worker_index as usize).cloned().unwrap_or_default();
        Ok(())
    }
    fn run_iteration(&mut self, _c: &WorkerCtx) -> Result<IterationResult, WlError> {
        self.done = true;
        Ok(IterationResult { ops: 1, bytes: 0, extra: vec![] })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Pass
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn skipped_parts(&self) -> Vec<String> {
        self.skipped.iter().map(|s| s.to_string()).collect()
    }
}

#[test]
fn skipped_parts_are_the_union_over_workers_in_first_appearance_order() {
    let f = SkipFactory(vec![vec!["ray", "raster"], vec!["raster", "extra"], vec![]]);
    let mut s = RunSpec::new("test.skips", Mode::Bench);
    s.threads = 3;
    s.repeats = 2;
    s.duration = Duration::from_secs(30);
    s.telemetry_interval = Duration::from_millis(50);
    let (_, sum, _) = {
        let h = engine_of(Arc::new(f)).start(s, vec![]).expect("start");
        collect(h, |_, _| {})
    };
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.repeats.len(), 2);
    for r in &sum.repeats {
        // The engine merges the workers in worker order: worker 0 gives "ray" and "raster", worker 1 adds "extra" (its
        // "raster" is already there), worker 2 has none. Every name appears once, in first-appearance order.
        assert_eq!(r.skipped_parts, ["ray", "raster", "extra"]);
    }
    // Serialized with the key when set, round-trips, and an old summary without it reads as empty.
    let v = serde_json::to_value(&sum.repeats[0]).unwrap();
    assert_eq!(v["skipped_parts"].as_array().map(Vec::len), Some(3));
    let back: engine::RepeatSummary = serde_json::from_value(v).unwrap();
    assert_eq!(back.skipped_parts, sum.repeats[0].skipped_parts);
}

#[test]
fn a_workload_without_skipped_parts_reports_none() {
    let mut s = spec(Mode::Bench, 1);
    s.max_iterations = Some(2);
    s.repeats = 1;
    let (_, sum, _) = run(B::Ok, s, vec![]);
    assert!(sum.repeats[0].skipped_parts.is_empty());
}

/// A workload with parts that reports `unfinished_parts()`: every iteration (5 ms) belongs to the part "Alpha";
/// `finished()` turns true after `finish_after` iterations (never when None). `asked` counts the `unfinished_parts`
/// calls.
struct UnfinishedFactory {
    finish_after: Option<u64>,
    asked: Arc<std::sync::atomic::AtomicUsize>,
}

struct UnfinishedWl {
    finish_after: Option<u64>,
    asked: Arc<std::sync::atomic::AtomicUsize>,
    at: u64,
}

impl WorkloadFactory for UnfinishedFactory {
    fn descriptor(&self) -> Descriptor {
        let mut d = Mock(B::Ok).descriptor();
        d.id = "test.unfinished".into();
        d
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(UnfinishedWl { finish_after: self.finish_after, asked: Arc::clone(&self.asked), at: 0 })
    }
}

impl Workload for UnfinishedWl {
    fn prepare(&mut self, _c: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, _c: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(5));
        self.at += 1;
        Ok(IterationResult { ops: 10, bytes: 0, extra: vec![] })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Pass
    }
    fn part(&self) -> Option<&str> {
        Some("Alpha")
    }
    fn finished(&self) -> bool {
        self.finish_after.is_some_and(|n| self.at >= n)
    }
    fn unfinished_parts(&self) -> Vec<String> {
        self.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        vec!["Beta (cut short)".to_string(), "Gamma".to_string()]
    }
}

fn unfinished_spec(repeats: u32) -> RunSpec {
    let mut s = RunSpec::new("test.unfinished", Mode::Bench);
    s.threads = 2;
    s.repeats = repeats;
    s.duration = Duration::from_millis(300);
    s.telemetry_interval = Duration::from_millis(50);
    s
}

#[test]
fn a_repeat_cut_by_its_time_limit_with_parts_unfinished_fails_the_run() {
    let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let s = unfinished_spec(3);
    let secs = s.duration.as_secs();
    let f = UnfinishedFactory { finish_after: None, asked: Arc::clone(&asked) };
    let (evs, sum, _) = {
        let h = engine_of(Arc::new(f)).start(s, vec![]).expect("start");
        collect(h, |_, _| {})
    };
    assert_eq!(sum.status, RunStatus::Failed);
    let failure = sum.failure.as_ref().expect("a failure");
    assert_eq!(failure.kind, ErrorKind::Resource);
    assert!(failure.message.contains("Time limit reached"), "{}", failure.message);
    assert!(failure.message.contains(&format!("the {secs} s allowed")), "{}", failure.message);
    assert!(failure.message.contains("Beta (cut short), Gamma"), "{}", failure.message);
    // Both workers name the same parts, the run reports them once.
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::WorkloadError { .. })), 1);
    assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert_eq!(sum.repeats.len(), 1, "the run ends after the repeat that ran out of time");
    let names: Vec<&str> = sum.repeats[0].parts.iter().map(|p| p.part.as_str()).collect();
    assert_eq!(names, ["Alpha"]);
    assert!(sum.repeats[0].parts[0].ops > 0);
}

#[test]
fn a_repeat_whose_workload_finishes_in_time_completes_without_asking_for_unfinished_parts() {
    let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut s = unfinished_spec(2);
    s.duration = Duration::from_secs(30);
    let f = UnfinishedFactory { finish_after: Some(3), asked: Arc::clone(&asked) };
    let (_, sum, el) = {
        let h = engine_of(Arc::new(f)).start(s, vec![]).expect("start");
        collect(h, |_, _| {})
    };
    assert!(el < Duration::from_secs(3), "{el:?}");
    assert_eq!(sum.status, RunStatus::Completed);
    assert!(sum.failure.is_none(), "{:?}", sum.failure);
    assert_eq!(sum.repeats.len(), 2);
    assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn a_workload_without_parts_that_runs_into_its_time_limit_still_completes() {
    let mut s = spec(Mode::Bench, 2);
    s.duration = Duration::from_millis(150);
    s.repeats = 2;
    let (_, sum, _) = run(B::Ok, s, vec![]);
    assert_eq!(sum.status, RunStatus::Completed);
    assert!(sum.failure.is_none(), "{:?}", sum.failure);
    assert_eq!(sum.repeats.len(), 2);
}

#[test]
fn a_run_cancelled_with_parts_unfinished_is_cancelled_not_failed() {
    let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut s = unfinished_spec(2);
    s.duration = Duration::from_secs(60);
    let f = UnfinishedFactory { finish_after: None, asked: Arc::clone(&asked) };
    let h = engine_of(Arc::new(f)).start(s, vec![]).expect("start");
    let mut cancelled = false;
    let (evs, sum, _) = collect(h, |ev, h| {
        if matches!(ev, RunEvent::Iteration(_)) && !cancelled {
            cancelled = true;
            h.cancel();
        }
    });
    assert_eq!(sum.status, RunStatus::Cancelled);
    assert!(sum.failure.is_none(), "{:?}", sum.failure);
    assert_eq!(count(&evs, |e| matches!(e, RunEvent::WorkloadError { .. })), 0);
    assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 0);
}
