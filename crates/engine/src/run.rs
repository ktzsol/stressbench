//! Engine, run handle and the coordinator/worker/sampler threads.
use crate::{
    EngineError, IterationRecord, Pinning, Registry, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary,
};
use crossbeam_channel::{Receiver, Sender, unbounded};
use serde_json::Value;
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use telemetry::TelemetryProvider;
use telemetry::hwerr::HwErrorSource;
use workload_api::{
    CancelToken, ErrorKind, Mode, VerifyLevel, VerifyOutcome, WlError, Workload, WorkloadClass, WorkloadFactory,
    WorkerCtx,
};

/// Runs workloads from a registry.
pub struct Engine {
    registry: Arc<Registry>,
}

/// Handle to a running run.
pub struct RunHandle {
    run_id: uuid::Uuid,
    rx: Receiver<RunEvent>,
    user_cancel: CancelToken,
    join: JoinHandle<RunSummary>,
}

impl RunHandle {
    /// Id of this run.
    pub fn run_id(&self) -> uuid::Uuid {
        self.run_id
    }
    /// Unbounded event receiver.
    pub fn events(&self) -> &Receiver<RunEvent> {
        &self.rx
    }
    /// Request user cancellation.
    pub fn cancel(&self) {
        self.user_cancel.cancel();
    }
    /// A token that cancels the run (counts as a user cancel).
    pub fn cancel_token(&self) -> CancelToken {
        self.user_cancel.clone()
    }
    /// Block until the coordinator finishes; returns the same summary as the `Finished` event.
    pub fn join(self) -> RunSummary {
        match self.join.join() {
            Ok(s) => s,
            Err(p) => RunSummary {
                status: RunStatus::Failed,
                wall_ns: 0,
                iterations: 0,
                errors: 0,
                repeats: Vec::new(),
                failure: Some(WlError::new(ErrorKind::Internal, format!("coordinator panicked: {}", panic_msg(&*p)))),
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: Vec::new(),
            },
        }
    }
}

fn panic_msg(p: &(dyn Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn merge_params(defaults: &Value, over: &Value) -> Value {
    let mut out = defaults.as_object().cloned().unwrap_or_default();
    if let Some(o) = over.as_object() {
        for (k, v) in o {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

fn select_cores<'a>(topo: &'a platform::Topology, ids: &[u32]) -> Result<Vec<&'a platform::Core>, EngineError> {
    let selected: Vec<&platform::Core> = if ids.is_empty() {
        topo.cores.iter().filter(|c| !c.lps.is_empty()).collect()
    } else {
        let mut out: Vec<&platform::Core> = Vec::with_capacity(ids.len());
        for &id in ids {
            let core = topo.cores.iter().find(|c| c.id == id).ok_or_else(|| EngineError::InvalidSpec(format!("unknown core id {id}")))?;
            if out.iter().any(|c| c.id == id) {
                return Err(EngineError::InvalidSpec(format!("duplicate core id {id}")));
            }
            if core.lps.is_empty() {
                return Err(EngineError::InvalidSpec(format!("core {id} has no logical processors")));
            }
            out.push(core);
        }
        out
    };
    if selected.is_empty() {
        return Err(EngineError::InvalidSpec("no cores selected".into()));
    }
    Ok(selected)
}

impl Engine {
    /// Create an engine over a registry.
    pub fn new(registry: Registry) -> Self {
        Self { registry: Arc::new(registry) }
    }

    /// The registry.
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// Validates spec + params synchronously, then starts the run on background threads.
    pub fn start(&self, spec: RunSpec, telemetry: Vec<Box<dyn TelemetryProvider>>) -> Result<RunHandle, EngineError> {
        self.start_with(spec, telemetry, Vec::new())
    }

    /// Like [`Engine::start`], with hardware error sources polled on their own thread for the duration of the run.
    pub fn start_with(
        &self,
        mut spec: RunSpec,
        telemetry: Vec<Box<dyn TelemetryProvider>>,
        hw: Vec<Box<dyn HwErrorSource>>,
    ) -> Result<RunHandle, EngineError> {
        let factory = self
            .registry
            .get(&spec.workload_id)
            .ok_or_else(|| EngineError::UnknownWorkload(spec.workload_id.clone()))?;
        let descriptor = factory.descriptor();

        if !spec.params.is_object() {
            return Err(EngineError::InvalidParams("params must be a JSON object".into()));
        }
        let resolved = merge_params(&descriptor.default_params, &spec.params);
        let validator = jsonschema::validator_for(&descriptor.params_schema)
            .map_err(|e| EngineError::InvalidParams(format!("params schema does not compile: {e}")))?;
        let errs: Vec<String> = validator.iter_errors(&resolved).map(|e| e.to_string()).collect();
        if !errs.is_empty() {
            return Err(EngineError::InvalidParams(errs.join("; ")));
        }

        if spec.verify_every == 0 {
            return Err(EngineError::InvalidSpec("verify_every must be >= 1".into()));
        }
        if spec.repeats == 0 {
            return Err(EngineError::InvalidSpec("repeats must be >= 1".into()));
        }
        if spec.duration.is_zero() && spec.max_iterations.is_none() {
            return Err(EngineError::InvalidSpec("duration is 0 and max_iterations is not set".into()));
        }
        if spec.telemetry_interval < Duration::from_millis(50) {
            return Err(EngineError::InvalidSpec("telemetry_interval must be >= 50 ms".into()));
        }
        if spec.mode == Mode::Stress {
            spec.repeats = 1;
        }
        let requested = spec.threads;
        let is_gpu = descriptor.class == WorkloadClass::Gpu;
        let is_storage = descriptor.class == WorkloadClass::Storage;
        if is_gpu && spec.pinning != Pinning::None {
            return Err(EngineError::InvalidSpec("gpu workloads do not support pinning".into()));
        }
        let default_threads = || thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1));

        let sys = platform::cached().clone();
        let topo = &sys.topology;
        if matches!(spec.pinning, Pinning::None | Pinning::PhysicalFirst) && !spec.cores.is_empty() {
            return Err(EngineError::InvalidSpec("cores requires pinning cores or core_cycle".into()));
        }
        if spec.pinning != Pinning::None && topo.cores.is_empty() {
            return Err(EngineError::InvalidSpec("pinning unavailable: topology detection failed".into()));
        }
        let threads: u32;
        let mut affinity: Vec<platform::LogicalProcessor> = Vec::new();
        let mut cycle: Vec<platform::LogicalProcessor> = Vec::new();
        match spec.pinning {
            Pinning::None => {
                // GPU workloads always run exactly one worker; a persisted non-zero thread count (the GUI saves one
                // in its settings) is overridden rather than rejected so GPU runs keep working from there.
                threads = if is_gpu {
                    1
                } else if requested == 0 {
                    // Storage workers each own a file_mib-sized file: one worker unless asked for more.
                    if is_storage { 1 } else { default_threads() }
                } else {
                    requested
                };
            }
            Pinning::PhysicalFirst => {
                threads = if requested == 0 {
                    if is_storage { 1 } else { default_threads() }
                } else {
                    requested
                };
                let order = topo.physical_first_order();
                if order.is_empty() {
                    return Err(EngineError::InvalidSpec("pinning unavailable: topology detection failed".into()));
                }
                if threads as usize > order.len() {
                    return Err(EngineError::InvalidSpec(format!(
                        "pinning physical_first needs threads <= {} logical processors",
                        order.len()
                    )));
                }
                affinity = order[..threads as usize].to_vec();
            }
            Pinning::Cores => {
                let selected = select_cores(topo, &spec.cores)?;
                let max_lps = selected.iter().map(|c| c.lps.len()).max().unwrap_or(0);
                let mut order = Vec::new();
                for k in 0..max_lps {
                    for core in &selected {
                        if let Some(lp) = core.lps.get(k) {
                            order.push(*lp);
                        }
                    }
                }
                threads = if requested != 0 {
                    requested
                } else if is_storage {
                    1
                } else {
                    u32::try_from(selected.len()).unwrap_or(u32::MAX)
                };
                if threads as usize > order.len() {
                    return Err(EngineError::InvalidSpec(format!(
                        "pinning cores needs threads <= {} logical processors of the selected cores",
                        order.len()
                    )));
                }
                affinity = order[..threads as usize].to_vec();
            }
            Pinning::CoreCycle => {
                if requested > 1 {
                    return Err(EngineError::InvalidSpec("core_cycle runs exactly one worker; threads must be 0 or 1".into()));
                }
                if spec.cycle_dwell < Duration::from_millis(100) {
                    return Err(EngineError::InvalidSpec("cycle_dwell must be >= 100 ms".into()));
                }
                let selected = select_cores(topo, &spec.cores)?;
                threads = 1;
                cycle = selected.iter().map(|c| c.lps[0]).collect();
                affinity = vec![cycle[0]];
            }
        }
        spec.threads = threads;

        let run_id = uuid::Uuid::new_v4();
        let user_cancel = CancelToken::new();
        let (tx, rx) = unbounded();
        let run_start = Instant::now();
        let channels: Vec<_> = telemetry.iter().flat_map(|p| p.channels()).collect();
        let tele_devices: Vec<_> = telemetry.iter().flat_map(|p| p.devices()).collect();

        let st = Arc::new(RunState {
            run_start,
            tx,
            user: user_cancel.clone(),
            stop: CancelToken::child_of(&user_cancel),
            affinity: Arc::new(affinity.clone()),
            cycle: Arc::new(cycle.clone()),
            failure: Mutex::new(None),
            failed: AtomicBool::new(false),
            repeats: Mutex::new(Vec::new()),
            hw_errors: AtomicU64::new(0),
            hw_memory_errors: AtomicU64::new(0),
        });
        st.send(RunEvent::Started {
            run_id,
            started_at: chrono::Utc::now(),
            spec: spec.clone(),
            descriptor,
            resolved_params: resolved.clone(),
            threads,
            channels,
            system: sys,
            affinity,
            cycle,
        });
        if !tele_devices.is_empty() {
            st.send(RunEvent::TelemetryDevices { t_ns: st.now_ns(), devices: tele_devices });
        }

        let spec = Arc::new(spec);
        let params = Arc::new(resolved);
        let join = thread::Builder::new()
            .name("sb-coordinator".into())
            .spawn(move || coordinator(st, spec, factory, params, threads, telemetry, hw))?;
        Ok(RunHandle { run_id, rx, user_cancel, join })
    }
}

/// State shared by the coordinator, workers and sampler of one run.
struct RunState {
    run_start: Instant,
    tx: Sender<RunEvent>,
    /// Cancelled by the user (via the handle or its token).
    user: CancelToken,
    /// Stop token: child of `user`, so it reflects both user cancels and internal stops
    /// (stop_on_error, prepare/spawn failure). Internal stops are not user cancels.
    stop: CancelToken,
    /// Logical processor of each worker; empty when not pinned.
    affinity: Arc<Vec<platform::LogicalProcessor>>,
    /// Core-cycle order; empty unless cycling.
    cycle: Arc<Vec<platform::LogicalProcessor>>,
    failure: Mutex<Option<WlError>>,
    failed: AtomicBool,
    repeats: Mutex<Vec<RepeatSummary>>,
    /// Counted hardware error detections.
    hw_errors: AtomicU64,
    /// Counted hardware detections on memory (subset of `hw_errors`).
    hw_memory_errors: AtomicU64,
}

impl RunState {
    fn now_ns(&self) -> u64 {
        u64::try_from(self.run_start.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
    fn send(&self, ev: RunEvent) {
        let _ = self.tx.send(ev); // receiver may be gone
    }
    fn should_stop(&self) -> bool {
        self.stop.is_cancelled()
    }
    fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }
    fn record_failure(&self, e: &WlError) {
        self.failed.store(true, Ordering::Relaxed);
        let mut g = self.failure.lock().expect("poisoned");
        if g.is_none() {
            *g = Some(e.clone());
        }
    }
    /// Report a workload error, record it, and stop the run when `stop` is set.
    fn workload_error(&self, repeat: u32, worker: u32, lp: Option<platform::LogicalProcessor>, error: WlError, stop: bool) {
        self.record_failure(&error);
        self.send(RunEvent::WorkloadError { repeat, worker, t_ns: self.now_ns(), error, lp });
        if stop {
            self.stop.cancel();
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Totals {
    iterations: u64,
    ops: u64,
    bytes: u64,
    errors: u64,
    busy_ns: u64,
}

struct WorkerArgs {
    st: Arc<RunState>,
    spec: Arc<RunSpec>,
    factory: Arc<dyn WorkloadFactory>,
    params: Arc<Value>,
    repeat: u32,
    worker: u32,
    threads: u32,
    ready_tx: Sender<()>,
    go_rx: Receiver<()>,
}

fn guarded_teardown(a: &WorkerArgs, w: &mut dyn Workload, lp: Option<platform::LogicalProcessor>) {
    if let Err(p) = catch_unwind(AssertUnwindSafe(|| w.teardown())) {
        let e = WlError::new(ErrorKind::Internal, format!("worker panicked in teardown: {}", panic_msg(&*p)));
        a.st.workload_error(a.repeat, a.worker, lp, e, false);
    }
}

/// Run verify; returns false when verify panicked (the worker must stop).
fn do_verify(a: &WorkerArgs, ctx: &WorkerCtx, w: &mut dyn Workload, last_index: u64, lp: Option<platform::LogicalProcessor>, t: &mut Totals) -> bool {
    match catch_unwind(AssertUnwindSafe(|| w.verify(ctx, VerifyLevel::Full))) {
        Ok(VerifyOutcome::Pass) => true,
        Ok(VerifyOutcome::Fail { errors, detail }) => {
            t.errors += errors;
            a.st.send(RunEvent::VerifyFailed {
                repeat: a.repeat,
                worker: a.worker,
                index: last_index,
                t_ns: a.st.now_ns(),
                errors,
                detail,
                lp,
            });
            if a.spec.stop_on_error {
                a.st.stop.cancel();
            }
            true
        }
        Err(p) => {
            let e = WlError::new(ErrorKind::Internal, format!("worker panicked: {}", panic_msg(&*p)));
            a.st.workload_error(a.repeat, a.worker, lp, e, a.spec.stop_on_error);
            false
        }
    }
}

fn worker_main(a: WorkerArgs) -> Totals {
    let ctx = WorkerCtx {
        worker_index: a.worker,
        worker_count: a.threads,
        seed: a.spec.seed,
        cancel: a.st.stop.clone(),
    };
    let mut cur_lp: Option<platform::LogicalProcessor> = a.st.affinity.get(a.worker as usize).copied();
    let pin_err = a.st.affinity.get(a.worker as usize).and_then(|&lp| {
        platform::pin_current_thread(lp).err().map(|e| format!("pin worker {} to {lp:?}: {e}", a.worker))
    });
    let prep = if let Some(msg) = pin_err {
        a.st.workload_error(a.repeat, a.worker, None, WlError::new(ErrorKind::Resource, msg), true);
        None
    } else {
        Some(catch_unwind(AssertUnwindSafe(|| {
            let mut w = a.factory.create();
            let r = w.prepare(&ctx, &a.params);
            (w, r)
        })))
    };
    let mut workload: Option<Box<dyn Workload>> = None;
    match prep {
        None => {}
        Some(Ok((w, Ok(())))) => {
            // A panicking describe() is treated as "nothing to report".
            if let Some(info) = catch_unwind(AssertUnwindSafe(|| w.describe())).ok().flatten() {
                a.st.send(RunEvent::WorkloadInfo { repeat: a.repeat, worker: a.worker, t_ns: a.st.now_ns(), info });
            }
            workload = Some(w);
        }
        Some(Ok((mut w, Err(e)))) => {
            a.st.workload_error(a.repeat, a.worker, cur_lp, e, true);
            guarded_teardown(&a, &mut *w, cur_lp);
        }
        Some(Err(p)) => {
            let e = WlError::new(
                ErrorKind::Internal,
                format!("worker panicked during prepare: {}", panic_msg(&*p)),
            );
            a.st.workload_error(a.repeat, a.worker, cur_lp, e, true);
        }
    }
    // Always reach the start gate, whatever happened above.
    let _ = a.ready_tx.send(());
    let _ = a.go_rx.recv();
    let mut slot: usize = 0;
    let mut slot_start = Instant::now();

    let Some(mut w) = workload else {
        return Totals::default();
    };
    let mut t = Totals::default();
    let deadline = if a.spec.duration.is_zero() { None } else { Instant::now().checked_add(a.spec.duration) };
    let mut index: u64 = 0;
    let mut since_verify: u64 = 0;
    let mut broke = false;
    loop {
        if a.st.should_stop() {
            break;
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        if a.spec.max_iterations.is_some_and(|m| index >= m) {
            break;
        }
        if a.st.cycle.len() > 1 && slot_start.elapsed() >= a.spec.cycle_dwell {
            if since_verify > 0 {
                since_verify = 0;
                if !do_verify(&a, &ctx, &mut *w, index - 1, cur_lp, &mut t) {
                    broke = true;
                    break;
                }
            }
            if a.st.should_stop() {
                break;
            }
            slot = (slot + 1) % a.st.cycle.len();
            let target = a.st.cycle[slot];
            if let Err(e) = platform::pin_current_thread(target) {
                let msg = format!("pin worker {} to {target:?}: {e}", a.worker);
                a.st.workload_error(a.repeat, a.worker, cur_lp, WlError::new(ErrorKind::Resource, msg), true);
                broke = true;
                break;
            }
            cur_lp = Some(target);
            slot_start = Instant::now();
        }
        let t0 = Instant::now();
        let r = catch_unwind(AssertUnwindSafe(|| w.run_iteration(&ctx)));
        let dt = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        match r {
            Err(p) => {
                let e = WlError::new(ErrorKind::Internal, format!("worker panicked: {}", panic_msg(&*p)));
                a.st.workload_error(a.repeat, a.worker, cur_lp, e, a.spec.stop_on_error);
                broke = true;
                break;
            }
            Ok(Err(e)) => {
                a.st.workload_error(a.repeat, a.worker, cur_lp, e, a.spec.stop_on_error);
                broke = true;
                break;
            }
            Ok(Ok(res)) => {
                t.iterations += 1;
                t.ops = t.ops.saturating_add(res.ops);
                t.bytes = t.bytes.saturating_add(res.bytes);
                t.busy_ns = t.busy_ns.saturating_add(dt);
                a.st.send(RunEvent::Iteration(IterationRecord {
                    repeat: a.repeat,
                    worker: a.worker,
                    index,
                    t_start_ns: u64::try_from(t0.duration_since(a.st.run_start).as_nanos()).unwrap_or(u64::MAX),
                    duration_ns: dt,
                    ops: res.ops,
                    bytes: res.bytes,
                    extra: res.extra,
                    lp: cur_lp,
                }));
                index += 1;
                since_verify += 1;
                if index.is_multiple_of(u64::from(a.spec.verify_every)) {
                    since_verify = 0;
                    if !do_verify(&a, &ctx, &mut *w, index - 1, cur_lp, &mut t) {
                        broke = true;
                        break;
                    }
                }
            }
        }
    }
    if since_verify > 0 && !broke {
        do_verify(&a, &ctx, &mut *w, index.saturating_sub(1), cur_lp, &mut t);
    }
    guarded_teardown(&a, &mut *w, cur_lp);
    t
}

fn sampler_main(st: Arc<RunState>, mut providers: Vec<Box<dyn TelemetryProvider>>, interval: Duration, stop: Arc<AtomicBool>) {
    // Best effort: lets pinned MSR reads preempt the stress workers promptly.
    let _ = platform::raise_current_thread_priority();
    let mut alive = vec![true; providers.len()];
    let mut next = Instant::now();
    loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let mut readings = Vec::new();
        for (p, ok) in providers.iter_mut().zip(alive.iter_mut()) {
            if !*ok {
                continue;
            }
            match catch_unwind(AssertUnwindSafe(|| p.sample())) {
                Ok(r) => readings.extend(r),
                Err(_) => *ok = false,
            }
        }
        st.send(RunEvent::Telemetry { t_ns: st.now_ns(), readings });
        next += interval;
        // A slow sample causes one immediate resample, not a burst of catch-up samples.
        if next < Instant::now() {
            next = Instant::now();
        }
        loop {
            let now = Instant::now();
            if now >= next {
                break;
            }
            if stop.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep((next - now).min(Duration::from_millis(50)));
        }
    }
}

/// Send one detection; a counted one marks the run and, under stop_on_error, stops it like VerifyFailed does.
fn handle_hw_errors(st: &RunState, errors: Vec<telemetry::hwerr::HwError>, stop_on_error: bool) {
    for error in errors {
        let counts = error.counts();
        let is_memory = error.component == telemetry::hwerr::HwComponent::Memory;
        st.send(RunEvent::HardwareError { t_ns: st.now_ns(), error });
        if counts {
            st.hw_errors.fetch_add(1, Ordering::Relaxed);
            if is_memory {
                st.hw_memory_errors.fetch_add(1, Ordering::Relaxed);
            }
            if stop_on_error {
                st.stop.cancel();
            }
        }
    }
}

/// Polls hardware error sources at normal priority (a raised thread pinning onto loaded cores would preempt workers).
fn hwerr_main(st: Arc<RunState>, mut sources: Vec<Box<dyn HwErrorSource>>, stop: Arc<AtomicBool>, stop_on_error: bool) {
    let mut alive = vec![true; sources.len()];
    while !stop.load(Ordering::Relaxed) {
        for (s, ok) in sources.iter_mut().zip(alive.iter_mut()) {
            if !*ok {
                continue;
            }
            match catch_unwind(AssertUnwindSafe(|| s.poll())) {
                Ok(errs) => handle_hw_errors(&st, errs, stop_on_error),
                Err(_) => *ok = false,
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
    // Grace period for asynchronous WHEA delivery.
    thread::sleep(Duration::from_millis(250));
    for (s, ok) in sources.iter_mut().zip(alive.iter()) {
        if !*ok {
            continue;
        }
        if let Ok(errs) = catch_unwind(AssertUnwindSafe(|| s.finish())) {
            handle_hw_errors(&st, errs, stop_on_error);
        }
    }
}

fn run_repeats(st: &Arc<RunState>, spec: &Arc<RunSpec>, factory: &Arc<dyn WorkloadFactory>, params: &Arc<Value>, threads: u32) {
    for repeat in 0..spec.repeats {
        if st.should_stop() {
            break;
        }
        st.send(RunEvent::RepeatStarted { repeat, t_ns: st.now_ns() });

        let (ready_tx, ready_rx) = unbounded::<()>();
        let (go_tx, go_rx) = unbounded::<()>();
        let mut handles: Vec<(u32, JoinHandle<Totals>)> = Vec::new();
        for i in 0..threads {
            let args = WorkerArgs {
                st: st.clone(),
                spec: spec.clone(),
                factory: factory.clone(),
                params: params.clone(),
                repeat,
                worker: i,
                threads,
                ready_tx: ready_tx.clone(),
                go_rx: go_rx.clone(),
            };
            match thread::Builder::new().name(format!("sb-worker-{i}")).spawn(move || worker_main(args)) {
                Ok(h) => handles.push((i, h)),
                Err(e) => {
                    let err = WlError::new(ErrorKind::Resource, format!("failed to spawn worker: {e}"));
                    st.workload_error(repeat, i, None, err, true);
                    break;
                }
            }
        }
        drop(ready_tx);
        drop(go_rx);
        for _ in 0..handles.len() {
            if ready_rx.recv().is_err() {
                break;
            }
        }
        drop(go_tx); // releases every worker waiting on the gate
        let rep_start = Instant::now();

        let mut totals = Vec::with_capacity(handles.len());
        for (i, h) in handles {
            match h.join() {
                Ok(t) => totals.push(t),
                Err(p) => {
                    let e = WlError::new(ErrorKind::Internal, format!("worker panicked: {}", panic_msg(&*p)));
                    st.workload_error(repeat, i, None, e, spec.stop_on_error);
                }
            }
        }
        let wall_ns = u64::try_from(rep_start.elapsed().as_nanos()).unwrap_or(u64::MAX);

        let mut rs = RepeatSummary {
            repeat,
            wall_ns,
            busy_ns: 0,
            ops: 0,
            bytes: 0,
            ops_per_sec: 0.0,
            iterations: 0,
            errors: 0,
        };
        for t in &totals {
            rs.busy_ns = rs.busy_ns.saturating_add(t.busy_ns);
            rs.ops = rs.ops.saturating_add(t.ops);
            rs.bytes = rs.bytes.saturating_add(t.bytes);
            rs.iterations += t.iterations;
            rs.errors += t.errors;
            if t.busy_ns > 0 {
                rs.ops_per_sec += t.ops as f64 / (t.busy_ns as f64 / 1e9);
            }
        }
        st.repeats.lock().expect("poisoned").push(rs.clone());
        st.send(RunEvent::RepeatFinished(rs));
        if st.failed() {
            break;
        }
    }
}

fn coordinator(
    st: Arc<RunState>,
    spec: Arc<RunSpec>,
    factory: Arc<dyn WorkloadFactory>,
    params: Arc<Value>,
    threads: u32,
    providers: Vec<Box<dyn TelemetryProvider>>,
    hw: Vec<Box<dyn HwErrorSource>>,
) -> RunSummary {
    let hw_sources: Vec<String> = hw.iter().map(|s| s.name().to_string()).collect();
    let hwerr_stop = Arc::new(AtomicBool::new(false));
    let mut hwerr = None;
    if !hw.is_empty() {
        let (s2, stop2, stop_on_error) = (st.clone(), hwerr_stop.clone(), spec.stop_on_error);
        match thread::Builder::new().name("sb-hwerr".into()).spawn(move || hwerr_main(s2, hw, stop2, stop_on_error)) {
            Ok(h) => hwerr = Some(h),
            Err(e) => {
                let err = WlError::new(ErrorKind::Resource, format!("failed to spawn hwerr thread: {e}"));
                st.workload_error(0, 0, None, err, true);
            }
        }
    }
    let sampler_stop = Arc::new(AtomicBool::new(false));
    let mut sampler = None;
    if !providers.is_empty() {
        let (s2, stop2, interval) = (st.clone(), sampler_stop.clone(), spec.telemetry_interval);
        match thread::Builder::new()
            .name("sb-telemetry".into())
            .spawn(move || sampler_main(s2, providers, interval, stop2))
        {
            Ok(h) => sampler = Some(h),
            Err(e) => {
                let err = WlError::new(ErrorKind::Resource, format!("failed to spawn telemetry thread: {e}"));
                st.workload_error(0, 0, None, err, true);
            }
        }
    }

    let body = catch_unwind(AssertUnwindSafe(|| run_repeats(&st, &spec, &factory, &params, threads)));

    sampler_stop.store(true, Ordering::Relaxed);
    if let Some(h) = sampler {
        let _ = h.join();
    }
    hwerr_stop.store(true, Ordering::Relaxed);
    if let Some(h) = hwerr {
        let _ = h.join();
    }
    if let Err(p) = body {
        st.record_failure(&WlError::new(ErrorKind::Internal, format!("coordinator panicked: {}", panic_msg(&*p))));
    }

    let repeats = st.repeats.lock().expect("poisoned").clone();
    let iterations: u64 = repeats.iter().map(|r| r.iterations).sum();
    let errors: u64 = repeats.iter().map(|r| r.errors).sum();
    let hw_errors = st.hw_errors.load(Ordering::Relaxed);
    let hw_memory_errors = st.hw_memory_errors.load(Ordering::Relaxed);
    let status = if st.failed() {
        RunStatus::Failed
    } else if st.user.is_cancelled() {
        RunStatus::Cancelled
    } else if errors > 0 || hw_errors > 0 {
        RunStatus::CompletedWithErrors
    } else {
        RunStatus::Completed
    };
    let summary = RunSummary {
        status,
        wall_ns: st.now_ns(),
        iterations,
        errors,
        repeats,
        failure: st.failure.lock().expect("poisoned").clone(),
        hw_errors,
        hw_memory_errors,
        hw_sources,
    };
    st.send(RunEvent::Finished(summary.clone()));
    summary
}
