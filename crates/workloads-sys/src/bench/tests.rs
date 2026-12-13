use super::*;
use analysis::bench::BenchPart;
use std::sync::Barrier;
use workload_api::CancelToken;

// ---- fake sub-workloads ------------------------------------------------------------------------------------------

#[derive(Default)]
struct Log {
    events: Mutex<Vec<String>>,
}

impl Log {
    fn push(&self, s: String) {
        self.events.lock().unwrap().push(s);
    }
    fn count(&self, prefix: &str) -> usize {
        self.events.lock().unwrap().iter().filter(|e| e.starts_with(prefix)).count()
    }
}

#[derive(Clone, Copy, Default)]
struct Behavior {
    /// `prepare` fails on every worker (kind Resource).
    fail_prepare: bool,
    /// `prepare` fails with `ErrorKind::Unsupported` on every worker, or only on this one.
    unsupported: Option<Option<u32>>,
    /// `verify` always fails.
    fail_verify: bool,
    /// `preflight` of the factory fails (kind Resource) with this message.
    preflight_error: Option<&'static str>,
    /// `run_iteration` panics on this worker.
    panic_run: Option<u32>,
    /// `prepare` panics on this worker.
    panic_prepare: Option<u32>,
}

struct FakeFactory {
    id: &'static str,
    version: &'static str,
    behavior: Behavior,
    log: Arc<Log>,
}

struct Fake {
    id: &'static str,
    behavior: Behavior,
    log: Arc<Log>,
    /// Worker index given to `prepare`.
    worker: u32,
    prepared: bool,
}

impl WorkloadFactory for FakeFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: self.id.into(),
            version: self.version.into(),
            class: WorkloadClass::Cpu,
            name: "fake".into(),
            description: "fake".into(),
            stresses: vec![format!("{} load", self.id), "shared tag".into()],
            params_schema: json!({
                "type": "object",
                "properties": {"device": {"type": "integer", "default": -1, "description": "which"}, "k": {"type": "integer"}}
            }),
            default_params: json!({"device": -1, "k": 1}),
            ops_unit: "fakes".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Fake { id: self.id, behavior: self.behavior, log: Arc::clone(&self.log), worker: 0, prepared: false })
    }

    fn preflight(&self, _params: &Value, workers: u32) -> Result<(), WlError> {
        self.log.push(format!("preflight {} {workers}", self.id));
        match self.behavior.preflight_error {
            Some(m) => Err(WlError::new(ErrorKind::Resource, m)),
            None => Ok(()),
        }
    }
}

impl Workload for Fake {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        self.log.push(format!("prepare {} {}/{} {params}", self.id, ctx.worker_index, ctx.worker_count));
        self.worker = ctx.worker_index;
        if self.behavior.panic_prepare == Some(ctx.worker_index) {
            panic!("fake prepare panic");
        }
        if self.behavior.fail_prepare {
            return Err(WlError::new(ErrorKind::Resource, "no resources"));
        }
        if let Some(only) = self.behavior.unsupported
            && only.is_none_or(|w| w == ctx.worker_index)
        {
            return Err(WlError::new(ErrorKind::Unsupported, "no ray tracing"));
        }
        self.prepared = true;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        assert!(self.prepared);
        if self.behavior.panic_run == Some(self.worker) {
            panic!("fake run_iteration panic");
        }
        std::thread::sleep(Duration::from_millis(2));
        Ok(IterationResult { ops: 5, bytes: 0, extra: Vec::new() })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        if self.behavior.fail_verify {
            VerifyOutcome::Fail { errors: 1, detail: "bad words".into() }
        } else {
            VerifyOutcome::Pass
        }
    }

    fn teardown(&mut self) {
        self.log.push(format!("teardown {}", self.id));
    }
}

const fn part(key: &'static str, workload_id: &'static str, threads: PartThreads) -> BenchPart {
    BenchPart {
        key,
        name: key,
        workload_id,
        version: "1",
        params_json: "{}",
        threads,
        unit: "fakes",
        reference: ("test.ref", "1", key),
        reason: "test",
    }
}

static PARTS: [BenchPart; 3] =
    [part("a", "test.a", PartThreads::All), part("b", "test.b", PartThreads::Single), part("c", "test.c", PartThreads::All)];

static DEF: BenchDef = BenchDef {
    id: "bench.cpu",
    name: "Test",
    version: "1.0.0",
    description: "Test.",
    parts: &PARTS,
    groups: &[],
    forward_param: Some("device"),
};

const WINDOW: Duration = Duration::from_millis(120);

fn fakes(b: [Behavior; 3], log: &Arc<Log>) -> Candidates {
    ["test.a", "test.b", "test.c"]
        .iter()
        .zip(b)
        .map(|(id, behavior)| Arc::new(FakeFactory { id, version: "1", behavior, log: Arc::clone(log) }) as Arc<dyn WorkloadFactory>)
        .collect()
}

fn factory(b: [Behavior; 3]) -> (BenchFactory, Arc<Log>) {
    let log = Arc::new(Log::default());
    (BenchFactory::with_first_gpu(&DEF, fakes(b, &log), WINDOW, || None), log)
}

// ---- driver (what the engine does around one worker) --------------------------------------------------------------

#[derive(Default)]
struct Out {
    /// (part label of the call, start of the call) of every successful `run_iteration` that had a part.
    parts: Vec<(String, Instant)>,
    errors: Vec<WlError>,
    verify_fails: Vec<(u64, String)>,
    skipped: Vec<String>,
    iterations: u32,
    finished: bool,
    ended: Option<Duration>,
}

fn ctx(i: u32, n: u32, cancel: &CancelToken) -> WorkerCtx {
    WorkerCtx { worker_index: i, worker_count: n, seed: 1, cancel: cancel.clone() }
}

/// Runs `n` workers like the engine does: prepare, a common gate, `run_iteration` until `finished()`, an error or
/// cancel, `verify` after every iteration (`verify_every` 1) or only at the end, then `teardown`.
fn drive(f: &BenchFactory, n: u32, params: &Value, cancel: &CancelToken, verify_each: bool) -> Vec<Out> {
    let gate = Arc::new(Barrier::new(n as usize));
    let handles: Vec<_> = (0..n)
        .map(|i| {
            let mut w = f.create();
            let (gate, params, cancel) = (Arc::clone(&gate), params.clone(), cancel.clone());
            std::thread::spawn(move || {
                let c = ctx(i, n, &cancel);
                let prep = w.prepare(&c, &params);
                gate.wait();
                let mut out = Out::default();
                let t0 = Instant::now();
                if let Err(e) = prep {
                    out.errors.push(e);
                    return out;
                }
                let note = |out: &mut Out, v: VerifyOutcome| {
                    if let VerifyOutcome::Fail { errors, detail } = v {
                        out.verify_fails.push((errors, detail));
                    }
                };
                while !cancel.is_cancelled() && t0.elapsed() < Duration::from_secs(20) {
                    let t = Instant::now();
                    match w.run_iteration(&c) {
                        Ok(_) => {
                            out.iterations += 1;
                            if let Some(p) = w.part() {
                                out.parts.push((p.to_string(), t));
                            }
                        }
                        Err(e) => {
                            out.errors.push(e);
                            break;
                        }
                    }
                    if verify_each {
                        let v = w.verify(&c, VerifyLevel::Full);
                        note(&mut out, v);
                    }
                    if w.finished() {
                        break;
                    }
                }
                out.finished = w.finished();
                out.skipped = w.skipped_parts();
                let v = w.verify(&c, VerifyLevel::Full);
                note(&mut out, v);
                w.teardown();
                out.ended = Some(t0.elapsed());
                out
            })
        })
        .collect();
    handles.into_iter().map(|h| h.join().unwrap()).collect()
}

fn labels(o: &Out) -> Vec<&str> {
    let mut v: Vec<&str> = Vec::new();
    for (p, _) in &o.parts {
        if v.last() != Some(&p.as_str()) {
            v.push(p);
        }
    }
    v
}

fn start_of(f: &BenchFactory, k: usize) -> Instant {
    let cur = f.inner.current.lock().unwrap();
    *cur.as_ref().unwrap().parts[k].start.get().unwrap()
}

// ---- tests -------------------------------------------------------------------------------------------------------

#[test]
fn parts_run_in_order_in_lockstep_and_single_parts_idle_the_others() {
    let (f, log) = factory([Behavior::default(); 3]);
    let outs = drive(&f, 3, &json!({}), &CancelToken::new(), true);
    for (i, o) in outs.iter().enumerate() {
        assert!(o.errors.is_empty(), "worker {i}: {:?}", o.errors);
        assert!(o.finished, "worker {i}");
        assert!(o.verify_fails.is_empty());
    }
    // Order, and idle workers report no part during the Single part b.
    assert_eq!(labels(&outs[0]), ["a", "b", "c"]);
    for o in &outs[1..] {
        assert_eq!(labels(o), ["a", "c"]);
    }
    for (k, part) in PARTS.iter().enumerate() {
        let key = part.key;
        let t_k = start_of(&f, k);
        for (i, o) in outs.iter().enumerate() {
            let mine: Vec<&Instant> = o.parts.iter().filter(|(p, _)| p == key).map(|(_, t)| t).collect();
            if mine.is_empty() {
                assert!(k == 1 && i != 0, "worker {i} never measured {key}");
                continue;
            }
            // Lockstep: nothing is measured before the common start, nothing after the window.
            assert!(*mine[0] >= t_k, "worker {i} part {key} started before T_k");
            assert!(mine.iter().all(|t| **t < t_k + WINDOW), "worker {i} part {key} ran past the window");
            assert!(mine.len() >= 5, "worker {i} part {key}: {} iterations", mine.len());
        }
    }
    // The part windows do not overlap and follow each other.
    assert!(start_of(&f, 0) + WINDOW <= start_of(&f, 1) && start_of(&f, 1) + WINDOW <= start_of(&f, 2));
    // One sub-workload per worker and part, each prepared and torn down once: 3 + 1 + 3.
    assert_eq!(log.count("prepare"), 7);
    assert_eq!(log.count("teardown"), 7);
    // The single part runs as a one-worker run.
    assert_eq!(log.count("prepare test.b 0/1"), 1);
    assert_eq!(log.count("prepare test.a 2/3"), 1);
}

#[test]
fn one_worker_runs_through_without_waiting_and_finishes_after_one_pass() {
    let (f, _) = factory([Behavior::default(); 3]);
    let outs = drive(&f, 1, &json!({}), &CancelToken::new(), true);
    let o = &outs[0];
    assert!(o.errors.is_empty() && o.finished);
    assert_eq!(labels(o), ["a", "b", "c"]);
    let took = o.ended.unwrap();
    assert!(took >= WINDOW * 3, "{took:?}");
    assert!(took < WINDOW * 3 + Duration::from_millis(600), "{took:?}");
}

#[test]
fn a_verify_failure_at_the_end_of_a_part_is_kept_and_prefixed() {
    let bad_b = Behavior { fail_verify: true, ..Behavior::default() };
    let (f, _) = factory([Behavior::default(), bad_b, Behavior::default()]);
    // No verify during the run, only the final one: the failure comes from the end-of-part verification.
    let outs = drive(&f, 1, &json!({}), &CancelToken::new(), false);
    let o = &outs[0];
    assert!(o.errors.is_empty() && o.finished);
    assert_eq!(o.verify_fails.len(), 1, "{:?}", o.verify_fails);
    assert_eq!(o.verify_fails[0].0, 1);
    assert!(o.verify_fails[0].1.starts_with("[b test.b] "), "{}", o.verify_fails[0].1);
    assert!(o.verify_fails[0].1.contains("bad words"));
}

#[test]
fn periodic_verifies_reach_the_active_part_and_failures_add_up() {
    let bad_a = Behavior { fail_verify: true, ..Behavior::default() };
    let (f, _) = factory([bad_a, Behavior::default(), Behavior::default()]);
    let outs = drive(&f, 2, &json!({}), &CancelToken::new(), true);
    for o in &outs {
        assert!(o.verify_fails.len() >= 5, "{:?}", o.verify_fails);
        assert!(o.verify_fails.iter().all(|(n, d)| *n >= 1 && d.starts_with("[a test.a] ")), "{:?}", o.verify_fails);
    }
}

#[test]
fn a_prepare_failure_of_a_later_part_fails_every_worker_naming_the_part() {
    let bad_c = Behavior { fail_prepare: true, ..Behavior::default() };
    let (f, log) = factory([Behavior::default(), Behavior::default(), bad_c]);
    let outs = drive(&f, 3, &json!({}), &CancelToken::new(), true);
    for (i, o) in outs.iter().enumerate() {
        assert_eq!(o.errors.len(), 1, "worker {i}: {:?}", o.errors);
        assert!(o.errors[0].message.starts_with("[c test.c] "), "worker {i}: {}", o.errors[0].message);
        assert!(o.errors[0].message.contains("no resources"));
        assert_eq!(o.errors[0].kind, ErrorKind::Resource);
        assert!(!o.finished);
    }
    // Everything that was prepared was torn down, the failed prepare included.
    assert_eq!(log.count("prepare"), log.count("teardown"));
    // The failing part was never measured.
    assert!(outs.iter().all(|o| o.parts.iter().all(|(p, _)| p != "c")));
}

#[test]
fn cancel_returns_promptly_from_every_state_and_tears_the_part_down() {
    let (f, log) = factory([Behavior::default(); 3]);
    let cancel = CancelToken::new();
    let c2 = cancel.clone();
    let t = std::thread::spawn(move || {
        std::thread::sleep(WINDOW / 2);
        c2.cancel();
    });
    let t0 = Instant::now();
    let outs = drive(&f, 3, &json!({}), &cancel, true);
    t.join().unwrap();
    assert!(t0.elapsed() < Duration::from_millis(1500), "{:?}", t0.elapsed());
    assert!(outs.iter().all(|o| o.errors.is_empty()));
    assert_eq!(log.count("prepare"), log.count("teardown"));
    // Cancelled while waiting for the other workers: the wait ends at once and the worker is finished.
    let (f, _) = factory([Behavior::default(); 3]);
    let cancel = CancelToken::new();
    let mut w = f.create();
    w.prepare(&ctx(0, 2, &cancel), &json!({})).unwrap();
    // Worker 1 of 2 never shows up.
    assert!(w.run_iteration(&ctx(0, 2, &cancel)).is_ok()); // Enter
    cancel.cancel();
    let t = Instant::now();
    assert!(w.run_iteration(&ctx(0, 2, &cancel)).is_ok()); // Wait
    assert!(t.elapsed() < Duration::from_millis(50));
    assert!(w.finished());
    w.teardown();
}

#[test]
fn a_call_never_waits_longer_than_about_100_ms() {
    let (f, _) = factory([Behavior::default(); 3]);
    let cancel = CancelToken::new();
    let mut w = f.create();
    w.prepare(&ctx(0, 2, &cancel), &json!({})).unwrap();
    w.run_iteration(&ctx(0, 2, &cancel)).unwrap(); // Enter
    for _ in 0..3 {
        let t = Instant::now();
        let r = w.run_iteration(&ctx(0, 2, &cancel)).unwrap(); // Wait: the other worker never comes
        assert!(t.elapsed() < Duration::from_millis(400), "{:?}", t.elapsed());
        assert!(t.elapsed() >= Duration::from_millis(90), "{:?}", t.elapsed());
        assert_eq!(r.ops, 0);
        assert_eq!(w.part(), None);
        assert!(!w.finished());
    }
    w.teardown();
}

#[test]
fn a_failure_of_one_worker_releases_the_others_waiting_for_it() {
    let (f, _) = factory([Behavior::default(); 3]);
    let cancel = CancelToken::new();
    let mut w0 = f.create();
    let mut w1 = f.create();
    w0.prepare(&ctx(0, 2, &cancel), &json!({})).unwrap();
    w1.prepare(&ctx(1, 2, &cancel), &json!({})).unwrap();
    w0.run_iteration(&ctx(0, 2, &cancel)).unwrap(); // Enter a
    // Worker 1 meets an error of its own.
    let shared = Arc::clone(f.inner.current.lock().unwrap().as_ref().unwrap());
    shared.fail(&WlError::new(ErrorKind::Resource, "[a test.a] elsewhere"));
    let e = w0.run_iteration(&ctx(0, 2, &cancel)).unwrap_err(); // Wait
    assert_eq!(e.message, "[a test.a] elsewhere");
    w0.teardown();
    w1.teardown();
}

/// Runs two workers on their own threads like the engine does and returns what each thread ended with: the thread's
/// panic, or the first error of its `run_iteration` (None when it ran to the end of the benchmark).
fn run_two(f: &BenchFactory) -> Vec<std::thread::Result<Option<WlError>>> {
    let cancel = CancelToken::new();
    let gate = Arc::new(Barrier::new(2));
    let handles: Vec<_> = (0..2)
        .map(|i| {
            let mut w = f.create();
            let (gate, cancel) = (Arc::clone(&gate), cancel.clone());
            std::thread::spawn(move || {
                let c = ctx(i, 2, &cancel);
                w.prepare(&c, &json!({})).unwrap();
                gate.wait();
                let t0 = Instant::now();
                let mut err = None;
                while !w.finished() && t0.elapsed() < Duration::from_secs(20) {
                    if let Err(e) = w.run_iteration(&c) {
                        err = Some(e);
                        break;
                    }
                }
                w.teardown();
                err
            })
        })
        .collect();
    handles.into_iter().map(|h| h.join()).collect()
}

#[test]
fn a_panic_in_a_sub_workload_prepare_releases_the_workers_waiting_for_it() {
    let boom = Behavior { panic_prepare: Some(0), ..Behavior::default() };
    let (f, _) = factory([boom, Behavior::default(), Behavior::default()]);
    let t0 = Instant::now();
    let mut r = run_two(&f);
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
    let peer = r.pop().unwrap().expect("worker 1 does not panic").expect("worker 1 must be released with an error");
    assert!(r.pop().unwrap().is_err(), "worker 0 must end with its panic");
    assert_eq!(peer.kind, ErrorKind::Internal);
    assert!(peer.message.starts_with("[a test.a] ") && peer.message.contains("panicked"), "{}", peer.message);
}

#[test]
fn a_panic_in_a_sub_workload_iteration_releases_the_workers_waiting_for_it() {
    let boom = Behavior { panic_run: Some(0), ..Behavior::default() };
    let (f, _) = factory([boom, Behavior::default(), Behavior::default()]);
    let t0 = Instant::now();
    let mut r = run_two(&f);
    // The peer finishes its window of part a, then waits for the dead worker at part b: it must not wait out the
    // repeat's time cap.
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
    let peer = r.pop().unwrap().expect("worker 1 does not panic").expect("worker 1 must be released with an error");
    assert!(r.pop().unwrap().is_err(), "worker 0 must end with its panic");
    assert_eq!(peer.kind, ErrorKind::Internal);
    assert!(peer.message.starts_with("[a test.a] ") && peer.message.contains("panicked"), "{}", peer.message);
}

#[test]
fn a_part_that_fails_its_preflight_fails_the_benchmark_before_any_part_runs() {
    // The shortfall text of the memory workloads has no final period, the GPU ones have one: the joined message reads
    // right either way.
    for (fake, shown) in [
        ("Not enough memory: need 8 GiB", "Not enough memory: need 8 GiB. The benchmark's"),
        ("Not enough memory: need 8 GiB.", "Not enough memory: need 8 GiB. The benchmark's"),
    ] {
        let low_ram = Behavior { preflight_error: Some(fake), ..Behavior::default() };
        let (f, log) = factory([Behavior::default(), Behavior::default(), low_ram]);
        let e = f.create().prepare(&ctx(0, 3, &CancelToken::new()), &json!({})).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Resource);
        assert!(e.message.starts_with("[c test.c] "), "{e}");
        assert!(e.message.contains(shown), "{e}");
        assert!(!e.message.contains(".."), "{e}");
        assert!(e.message.ends_with(" The benchmark's settings are fixed and cannot be lowered."), "{e}");
        // Every part was checked with the worker count it runs with (b is a Single part), none was created or prepared.
        assert_eq!(log.count("preflight test.a 3"), 1);
        assert_eq!(log.count("preflight test.b 1"), 1);
        assert_eq!(log.count("preflight test.c 3"), 1);
        assert_eq!(log.count("prepare"), 0);
        assert_eq!(log.count("teardown"), 0);
    }
}

#[test]
fn unfinished_parts_follow_the_pass_of_a_single_worker() {
    let (f, _) = factory([Behavior::default(), Behavior::default(), Behavior::default()]);
    let names: Vec<String> = PARTS.iter().map(|p| p.name.to_string()).collect();
    let cancel = CancelToken::new();
    let c = ctx(0, 1, &cancel);
    let mut w = f.create();
    w.prepare(&c, &json!({})).unwrap();
    // Nothing ran yet: every part is missing, in table order.
    assert_eq!(w.unfinished_parts(), names);
    // Iterate until the first part is being measured (an iteration attributed to a part).
    let t0 = Instant::now();
    while w.part().is_none() {
        assert!(t0.elapsed() < Duration::from_secs(10), "the first part never started");
        w.run_iteration(&c).unwrap();
    }
    let mut want = vec![format!("{} (cut short)", names[0])];
    want.extend(names[1..].iter().cloned());
    assert_eq!(w.unfinished_parts(), want);
    // After the whole pass nothing is missing.
    while !w.finished() {
        assert!(t0.elapsed() < Duration::from_secs(20), "the pass never finished");
        w.run_iteration(&c).unwrap();
    }
    assert!(w.unfinished_parts().is_empty());
    w.teardown();
}

#[test]
fn bad_tables_are_reported_by_prepare() {
    static MISSING: [BenchPart; 1] = [part("x", "test.missing", PartThreads::All)];
    static DEF_MISSING: BenchDef =
        BenchDef { id: "bench.cpu", name: "T", version: "1.0.0", description: "T.", parts: &MISSING, groups: &[], forward_param: None };
    let log = Arc::new(Log::default());
    let f = BenchFactory::new(&DEF_MISSING, fakes([Behavior::default(); 3], &log), WINDOW);
    let e = f.create().prepare(&ctx(0, 1, &CancelToken::new()), &json!({})).unwrap_err();
    assert!(e.message.contains("[x test.missing]") && e.message.contains("does not exist"), "{e}");

    let log = Arc::new(Log::default());
    let mut cands = fakes([Behavior::default(); 3], &log);
    cands[0] = Arc::new(FakeFactory { id: "test.a", version: "2", behavior: Behavior::default(), log: Arc::clone(&log) });
    let f = BenchFactory::new(&DEF, cands, WINDOW);
    let e = f.create().prepare(&ctx(0, 1, &CancelToken::new()), &json!({})).unwrap_err();
    assert!(e.message.contains("[a test.a]") && e.message.contains("version 2"), "{e}");
    assert_eq!(e.kind, ErrorKind::Config);
}

#[test]
fn only_the_forwarded_param_is_accepted_and_it_reaches_every_part() {
    let (f, log) = factory([Behavior::default(); 3]);
    let c = CancelToken::new();
    let e = f.create().prepare(&ctx(0, 1, &c), &json!({"k": 3})).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Config);
    assert!(e.message.contains("device"), "{e}");
    let e = f.create().prepare(&ctx(0, 1, &c), &json!([])).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Config);
    let mut w = f.create();
    w.prepare(&ctx(0, 1, &c), &json!({"device": 3})).unwrap();
    let d = w.describe().unwrap();
    let parts = d["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 3);
    for (p, want) in parts.iter().zip(["a", "b", "c"]) {
        assert_eq!(p["key"], want);
        assert_eq!(p["params"], json!({"device": 3, "k": 1}));
        assert_eq!(p["version"], "1");
    }
    assert!(d["info"].is_null());
    // The sub-workloads got the same params when they ran.
    let outs = drive(&f, 1, &json!({"device": 3}), &c, true);
    assert!(outs[0].errors.is_empty());
    assert!(log.count("prepare test.c 0/1 {\"device\":3,\"k\":1}") == 1);
    // Only worker 0 describes.
    let mut w = f.create();
    w.prepare(&ctx(1, 2, &c), &json!({})).unwrap();
    assert!(w.describe().is_none());
}

#[test]
fn forward_device_keeps_an_explicit_device_and_pins_the_first_gpu() {
    assert_eq!(forward_device(-1, Some(0)), 0);
    assert_eq!(forward_device(-1, None), -1);
    assert_eq!(forward_device(1, Some(0)), 1);
    assert_eq!(forward_device(1, None), 1);
    assert_eq!(forward_device(0, Some(2)), 0);
}

#[test]
fn every_part_runs_on_one_gpu() {
    let c = CancelToken::new();
    let devices = |first: fn() -> Option<i64>, params: Value| -> Vec<Value> {
        let log = Arc::new(Log::default());
        let f = BenchFactory::with_first_gpu(&DEF, fakes([Behavior::default(); 3], &log), WINDOW, first);
        let mut w = f.create();
        w.prepare(&ctx(0, 1, &c), &params).unwrap();
        let d = w.describe().unwrap();
        d["parts"].as_array().unwrap().iter().map(|p| p["params"]["device"].clone()).collect()
    };
    // -1 with a first GPU at index 0: every part carries 0, not the part's own "first usable" -1.
    assert_eq!(devices(|| Some(0), json!({})), [json!(0), json!(0), json!(0)]);
    assert_eq!(devices(|| Some(0), json!({"device": -1})), [json!(0), json!(0), json!(0)]);
    // No hardware adapter: -1 stays, the parts report Unsupported themselves.
    assert_eq!(devices(|| None, json!({"device": -1})), [json!(-1), json!(-1), json!(-1)]);
    // An explicit device is forwarded unchanged.
    assert_eq!(devices(|| Some(0), json!({"device": 1})), [json!(1), json!(1), json!(1)]);
    assert_eq!(devices(|| None, json!({"device": 1})), [json!(1), json!(1), json!(1)]);
}

#[test]
fn repeats_get_fresh_shared_state() {
    let (f, _) = factory([Behavior::default(); 3]);
    for _ in 0..2 {
        let outs = drive(&f, 2, &json!({}), &CancelToken::new(), true);
        for o in &outs {
            assert!(o.errors.is_empty() && o.finished, "{:?}", o.errors);
        }
    }
}

#[test]
fn an_unsupported_part_is_skipped_by_every_worker_and_the_others_are_measured() {
    let no_c = Behavior { unsupported: Some(None), ..Behavior::default() };
    let (f, log) = factory([Behavior::default(), Behavior::default(), no_c]);
    let outs = drive(&f, 3, &json!({}), &CancelToken::new(), true);
    for (i, o) in outs.iter().enumerate() {
        assert!(o.errors.is_empty(), "worker {i}: {:?}", o.errors);
        assert!(o.finished, "worker {i}");
        assert_eq!(o.skipped, ["c"], "worker {i}");
        assert!(o.parts.iter().all(|(p, _)| p != "c"), "worker {i} measured the skipped part");
        assert!(o.verify_fails.is_empty());
    }
    assert_eq!(labels(&outs[0]), ["a", "b"]);
    assert_eq!(labels(&outs[1]), ["a"]);
    // No window opened for the skipped part, and its sub-workloads were torn down like any other.
    assert!(f.inner.current.lock().unwrap().as_ref().unwrap().parts[2].start.get().is_none());
    assert_eq!(log.count("prepare"), log.count("teardown"));
    // A repeat of a different run starts with no skipped parts.
    let (f, _) = factory([Behavior::default(); 3]);
    let outs = drive(&f, 2, &json!({}), &CancelToken::new(), true);
    assert!(outs.iter().all(|o| o.skipped.is_empty() && o.finished));
}

#[test]
fn a_part_unsupported_on_one_worker_only_is_skipped_by_all() {
    let no_a_on_1 = Behavior { unsupported: Some(Some(1)), ..Behavior::default() };
    let (f, log) = factory([no_a_on_1, Behavior::default(), Behavior::default()]);
    let outs = drive(&f, 2, &json!({}), &CancelToken::new(), true);
    for (i, o) in outs.iter().enumerate() {
        assert!(o.errors.is_empty() && o.finished, "worker {i}: {:?}", o.errors);
        assert_eq!(o.skipped, ["a"], "worker {i}");
        assert!(o.parts.iter().all(|(p, _)| p != "a"), "worker {i}");
    }
    assert_eq!(labels(&outs[0]), ["b", "c"]);
    assert_eq!(log.count("prepare"), log.count("teardown"));
}

#[test]
fn a_skipped_single_part_is_skipped_by_the_idle_workers_too() {
    let no_b = Behavior { unsupported: Some(None), ..Behavior::default() };
    let (f, _) = factory([Behavior::default(), no_b, Behavior::default()]);
    let outs = drive(&f, 3, &json!({}), &CancelToken::new(), true);
    for (i, o) in outs.iter().enumerate() {
        assert!(o.errors.is_empty() && o.finished, "worker {i}: {:?}", o.errors);
        assert_eq!(o.skipped, ["b"], "worker {i}");
        assert_eq!(labels(o), ["a", "c"], "worker {i}");
    }
}

#[test]
fn when_every_part_is_unsupported_the_pass_still_finishes() {
    let none = Behavior { unsupported: Some(None), ..Behavior::default() };
    let (f, _) = factory([none; 3]);
    let t = Instant::now();
    let outs = drive(&f, 2, &json!({}), &CancelToken::new(), true);
    assert!(t.elapsed() < WINDOW, "no window may open: {:?}", t.elapsed());
    for o in &outs {
        assert!(o.errors.is_empty() && o.finished);
        assert_eq!(o.skipped, ["a", "b", "c"]);
        assert!(o.parts.is_empty());
    }
}

#[test]
fn only_the_unsupported_kind_skips_a_part() {
    // A Resource failure (bad_c in the test above) fails the run; Config and Internal do too.
    for kind in [ErrorKind::Config, ErrorKind::Internal, ErrorKind::HardwareFault] {
        struct Fails(ErrorKind);
        impl Workload for Fails {
            fn prepare(&mut self, _: &WorkerCtx, _: &Value) -> Result<(), WlError> {
                Err(WlError::new(self.0, "boom"))
            }
            fn run_iteration(&mut self, _: &WorkerCtx) -> Result<IterationResult, WlError> {
                unreachable!()
            }
            fn verify(&mut self, _: &WorkerCtx, _: VerifyLevel) -> VerifyOutcome {
                VerifyOutcome::Pass
            }
        }
        struct FailsFactory(ErrorKind);
        impl WorkloadFactory for FailsFactory {
            fn descriptor(&self) -> Descriptor {
                FakeFactory { id: "test.a", version: "1", behavior: Behavior::default(), log: Arc::default() }.descriptor()
            }
            fn create(&self) -> Box<dyn Workload> {
                Box::new(Fails(self.0))
            }
        }
        static ONE: [BenchPart; 1] = [part("a", "test.a", PartThreads::All)];
        static DEF1: BenchDef =
            BenchDef { id: "bench.cpu", name: "T", version: "1.0.0", description: "T.", parts: &ONE, groups: &[], forward_param: None };
        let f = BenchFactory::new(&DEF1, vec![Arc::new(FailsFactory(kind))], WINDOW);
        let outs = drive(&f, 1, &json!({}), &CancelToken::new(), true);
        assert_eq!(outs[0].errors.len(), 1, "{kind:?}");
        assert_eq!(outs[0].errors[0].kind, kind);
        assert!(outs[0].skipped.is_empty() && !outs[0].finished, "{kind:?}");
    }
}

// ---- the real benchmarks -----------------------------------------------------------------------------------------

#[test]
fn bench_factories_are_the_four_benchmarks_in_order() {
    let ids: Vec<String> = bench_factories().iter().map(|f| f.descriptor().id).collect();
    if cfg!(windows) {
        assert_eq!(ids, ["bench.cpu", "bench.memory", "bench.gpu", "bench.storage"]);
    } else {
        assert_eq!(ids, ["bench.cpu", "bench.memory", "bench.gpu"]);
    }
    let sys: Vec<String> = crate::factories().iter().map(|f| f.descriptor().id).collect();
    assert_eq!(sys, ["sys.power"]);
}

#[test]
fn real_descriptors_follow_the_table() {
    let by_id = |id: &str| bench_factories().into_iter().find(|f| f.descriptor().id == id).map(|f| f.descriptor());
    for def in BENCHMARKS {
        let Some(d) = by_id(def.id) else { continue };
        assert_eq!(d.version, def.version);
        assert_eq!(d.name, def.name);
        assert_eq!(d.description, def.description);
        assert_eq!(d.ops_unit, "mixed");
        assert!(!d.stresses.is_empty());
        let mut seen = d.stresses.clone();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), d.stresses.len(), "{}: duplicate stresses", def.id);
        // The default params validate against the schema.
        let schema = jsonschema::validator_for(&d.params_schema).expect("schema");
        assert!(schema.is_valid(&d.default_params), "{}", def.id);
    }
    let gpu = by_id("bench.gpu").unwrap();
    let compute = workloads_gpu::factories().into_iter().map(|f| f.descriptor()).find(|d| d.id == "gpu.compute").unwrap();
    assert_eq!(gpu.params_schema["properties"]["device"], compute.params_schema["properties"]["device"]);
    assert_eq!(gpu.default_params, json!({"device": compute.default_params["device"]}));
    assert_eq!(gpu.class, WorkloadClass::Gpu);
    let cpu = by_id("bench.cpu").unwrap();
    assert_eq!(cpu.default_params, json!({}));
    assert_eq!(cpu.params_schema["properties"], json!({}));
    assert_eq!(cpu.class, WorkloadClass::Cpu);
    assert_eq!(by_id("bench.memory").unwrap().class, WorkloadClass::Memory);
    if cfg!(windows) {
        let storage = by_id("bench.storage").unwrap();
        let seq = workloads_storage::factories().into_iter().map(|f| f.descriptor()).find(|d| d.id == "storage.throughput").unwrap();
        assert_eq!(storage.params_schema["properties"]["dir"], seq.params_schema["properties"]["dir"]);
        assert_eq!(storage.default_params, json!({"dir": seq.default_params["dir"]}));
        assert_eq!(storage.class, WorkloadClass::Storage);
    }
}

#[test]
fn bench_gpu_describes_the_device_a_gpu_workload_reports() {
    let Some(f) = bench_factories().into_iter().find(|f| f.descriptor().id == "bench.gpu") else { return };
    let mut w = f.create();
    w.prepare(&ctx(0, 1, &CancelToken::new()), &json!({"device": -1})).unwrap();
    let d = w.describe().unwrap();
    let names = workloads_gpu::gpu_names();
    let devices: Vec<&Value> = d["parts"].as_array().unwrap().iter().map(|p| &p["params"]["device"]).collect();
    if let Some(first) = names.first() {
        // The info is the first listed GPU, and it is the one every part was told to run on.
        assert_eq!(d["info"]["kind"], "gpu");
        assert_eq!(d["info"]["name"].as_str(), Some(first.as_str()));
        assert_eq!(d["info"]["d3d12_index"], 0);
        assert!(devices.iter().all(|v| **v == json!(0)), "{devices:?}");
    } else {
        assert!(d["info"].is_null());
        assert!(devices.iter().all(|v| **v == json!(-1)), "{devices:?}");
    }
    let mut w = f.create();
    w.prepare(&ctx(0, 1, &CancelToken::new()), &json!({"device": 1000})).unwrap();
    assert!(w.describe().unwrap()["info"].is_null());
}
