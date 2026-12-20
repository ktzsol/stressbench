//! Engine, run handle and the coordinator/worker/sampler threads.
use crate::abort::{self, AbortInfo, Watch};
use crate::{
    EngineError, IDLE_BEFORE_METRIC, IterationRecord, LoadSchedule, PartSummary, Pinning, Registry, RepeatSummary,
    RunEvent, RunSpec, RunStatus, RunSummary, Soak, SoakPhase,
};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use serde_json::Value;
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use telemetry::{ChannelDesc, TelemetryProvider};
use telemetry::hwerr::HwErrorSource;
use workload_api::{
    CancelToken, ErrorKind, Metric, Mode, VerifyLevel, VerifyOutcome, WlError, Workload, WorkloadClass, WorkloadFactory,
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
                abort: None,
                abandoned_workers: 0,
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

type ThreadPlan = (u32, Vec<platform::LogicalProcessor>, Vec<platform::LogicalProcessor>);

/// Thread count, affinity order and core-cycle order for `spec` on `topo` (spec.threads 0 = automatic).
fn plan_threads(
    spec: &RunSpec,
    descriptor: &workload_api::Descriptor,
    topo: &platform::Topology,
) -> Result<ThreadPlan, EngineError> {
    let requested = spec.threads;
    let is_gpu = descriptor.class == WorkloadClass::Gpu;
    let is_storage = descriptor.class == WorkloadClass::Storage;
    let default_threads = || thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1));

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
            let selected = select_cores(topo, &spec.cores)?;
            threads = 1;
            cycle = selected.iter().map(|c| c.lps[0]).collect();
            affinity = vec![cycle[0]];
        }
    }
    Ok((threads, affinity, cycle))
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

    /// Dry-run validation of a spec without telemetry, hardware or topology: workload exists, params validate
    /// against the schema, the scalar settings are in range and pinning/cores/core_cycle settings are consistent.
    /// Does not check topology, thread counts, abort channel availability or device presence (see
    /// [`Engine::preflight`] for the topology and thread checks; the rest is checked by [`Engine::start_with`]).
    /// Returns the workload descriptor.
    pub fn validate(&self, spec: &RunSpec) -> Result<workload_api::Descriptor, EngineError> {
        self.check(spec).map(|(_, descriptor, _)| descriptor)
    }

    /// Pre-flight check: everything `validate` checks plus the topology-dependent ones `start_with` does before
    /// starting (pinning availability, core ids, thread counts against the logical processors). Does not check
    /// abort channel availability (see `unsatisfied_limits`) or device presence. Returns the descriptor.
    pub fn preflight(&self, spec: &RunSpec) -> Result<workload_api::Descriptor, EngineError> {
        let (_, descriptor, _) = self.check(spec)?;
        plan_threads(spec, &descriptor, &platform::cached().topology)?;
        Ok(descriptor)
    }

    /// The topology-independent spec checks shared by `validate` and `start_with`; returns the factory, its
    /// descriptor and the resolved (defaults-merged) params.
    #[allow(clippy::type_complexity)]
    fn check(
        &self,
        spec: &RunSpec,
    ) -> Result<(Arc<dyn WorkloadFactory>, workload_api::Descriptor, Value), EngineError> {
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
        if descriptor.class == WorkloadClass::Gpu && spec.pinning != Pinning::None {
            return Err(EngineError::InvalidSpec("gpu workloads do not support pinning".into()));
        }
        if matches!(spec.pinning, Pinning::None | Pinning::PhysicalFirst) && !spec.cores.is_empty() {
            return Err(EngineError::InvalidSpec("cores requires pinning cores or core_cycle".into()));
        }
        if spec.pinning == Pinning::CoreCycle {
            if spec.threads > 1 {
                return Err(EngineError::InvalidSpec("core_cycle runs exactly one worker; threads must be 0 or 1".into()));
            }
            if spec.cycle_dwell < Duration::from_millis(100) {
                return Err(EngineError::InvalidSpec("cycle_dwell must be >= 100 ms".into()));
            }
        }
        if let Some(ls) = &spec.load_schedule {
            if !(10..=600_000).contains(&ls.load_ms) {
                return Err(EngineError::InvalidSpec("load_schedule load must be 10 ms..10 min".into()));
            }
            if !(1..=16).contains(&ls.idle_ms.len()) {
                return Err(EngineError::InvalidSpec("load_schedule idle list must have 1..16 entries".into()));
            }
            if ls.idle_ms.iter().any(|ms| !(1..=600_000).contains(ms)) {
                return Err(EngineError::InvalidSpec("load_schedule idle must be 1 ms..10 min".into()));
            }
        }
        if let Some(s) = &spec.soak {
            if s.idle_before_ms == 0 && s.cooldown_ms == 0 {
                return Err(EngineError::InvalidSpec("soak needs an idle baseline or a cooldown".into()));
            }
            if s.idle_before_ms > Soak::MAX_MS || s.cooldown_ms > Soak::MAX_MS {
                return Err(EngineError::InvalidSpec("soak phases must be at most 1 h".into()));
            }
        }
        if let Some(a) = spec.ambient_c
            && !crate::ambient_ok(a)
        {
            return Err(EngineError::InvalidSpec("ambient temperature must be -30..60 °C".into()));
        }
        abort::validate_static(&spec.abort)?;
        Ok((factory, descriptor, resolved))
    }

    /// Validates spec + params synchronously, then starts the run on background threads.
    pub fn start(&self, spec: RunSpec, telemetry: Vec<Box<dyn TelemetryProvider>>) -> Result<RunHandle, EngineError> {
        self.start_with(spec, telemetry, Vec::new())
    }

    /// Like [`Engine::start`], with hardware error sources polled on their own thread for the duration of the run.
    pub fn start_with(
        &self,
        spec: RunSpec,
        telemetry: Vec<Box<dyn TelemetryProvider>>,
        hw: Vec<Box<dyn HwErrorSource>>,
    ) -> Result<RunHandle, EngineError> {
        self.start_inner(spec, telemetry, hw, Arc::new(platform::pin_current_thread))
    }

    /// [`Engine::start_with`] with an injectable thread-pin function (tests fail it to reach the pin-error paths).
    fn start_inner(
        &self,
        mut spec: RunSpec,
        telemetry: Vec<Box<dyn TelemetryProvider>>,
        hw: Vec<Box<dyn HwErrorSource>>,
        pin: PinFn,
    ) -> Result<RunHandle, EngineError> {
        let (factory, descriptor, resolved) = self.check(&spec)?;
        if spec.mode == Mode::Stress {
            spec.repeats = 1;
        }
        let sys = platform::cached().clone();
        let (threads, affinity, cycle) = plan_threads(&spec, &descriptor, &sys.topology)?;
        spec.threads_auto =
            spec.threads == 0 || (descriptor.class == WorkloadClass::Gpu && spec.pinning == Pinning::None);
        spec.threads = threads;

        let run_id = uuid::Uuid::new_v4();
        let user_cancel = CancelToken::new();
        let (tx, rx) = unbounded();
        let run_start = Instant::now();
        let per_provider: Vec<Vec<ChannelDesc>> = telemetry.iter().map(|p| p.channels()).collect();
        let channels: Vec<ChannelDesc> = per_provider.iter().flatten().cloned().collect();
        abort::validate(&spec.abort, &channels, !hw.is_empty())?;
        let watch = Watch::new(&spec.abort, &per_provider);
        let tele_devices: Vec<_> = telemetry.iter().flat_map(|p| p.devices()).collect();

        let st = Arc::new(RunState {
            run_start,
            tx: RwLock::new(Some(tx)),
            user: user_cancel.clone(),
            stop: CancelToken::child_of(&user_cancel),
            affinity: Arc::new(affinity.clone()),
            cycle: Arc::new(cycle.clone()),
            failure: Mutex::new(None),
            failed: AtomicBool::new(false),
            repeats: Mutex::new(Vec::new()),
            hw_errors: AtomicU64::new(0),
            hw_memory_errors: AtomicU64::new(0),
            abort: Mutex::new(None),
            busy_since: (0..threads).map(|_| AtomicU64::new(0)).collect(),
            body_done: AtomicBool::new(false),
            abandoned_workers: AtomicU32::new(0),
            pin,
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
            .spawn(move || coordinator(st, spec, factory, params, threads, TeleSet { providers: telemetry, watch }, hw))?;
        Ok(RunHandle { run_id, rx, user_cancel, join })
    }
}

/// Pins the calling thread to a logical processor.
type PinFn = Arc<dyn Fn(platform::LogicalProcessor) -> Result<(), platform::PlatformError> + Send + Sync>;

/// State shared by the coordinator, workers and sampler of one run.
struct RunState {
    run_start: Instant,
    /// Event sender; None once Finished was sent (drops the Sender so receivers disconnect even if a detached worker
    /// still holds Arc<RunState>).
    tx: RwLock<Option<Sender<RunEvent>>>,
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
    /// The abort that stopped the run, if any.
    abort: Mutex<Option<AbortInfo>>,
    /// Per worker: 0 = not inside `run_iteration`, else `t_ns + 1` at its start.
    busy_since: Vec<AtomicU64>,
    /// Set by the coordinator right after `run_repeats` returns.
    body_done: AtomicBool,
    /// Workers detached because they stayed stuck in `run_iteration` after the run stopped.
    abandoned_workers: AtomicU32,
    /// Pins the calling worker thread; platform::pin_current_thread outside tests.
    pin: PinFn,
}

impl RunState {
    fn now_ns(&self) -> u64 {
        u64::try_from(self.run_start.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
    fn send(&self, ev: RunEvent) {
        let tx = self.tx.read().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = tx.as_ref() {
            let _ = tx.send(ev); // receiver may be gone
        }
    }
    /// Send `Finished` and drop the sender; nothing can follow it and receivers disconnect.
    fn send_finished(&self, s: RunSummary) {
        let mut tx = self.tx.write().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = tx.take() {
            let _ = tx.send(RunEvent::Finished(s));
        }
    }
    /// Record an abort when it is the first reason the run stops; returns whether it was recorded.
    fn trip(&self, info: AbortInfo) -> bool {
        let mut g = self.abort.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_some() || self.stop.is_cancelled() || self.body_done.load(Ordering::SeqCst) {
            return false;
        }
        *g = Some(info.clone());
        self.send(RunEvent::AbortLimit { t_ns: self.now_ns(), abort: info });
        self.stop.cancel();
        true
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

#[derive(Default, Clone)]
struct Totals {
    iterations: u64,
    ops: u64,
    bytes: u64,
    errors: u64,
    busy_ns: u64,
    /// (part label, ops, busy ns) of the iterations the workload attributed to a part, in order of first appearance.
    parts: Vec<(String, u64, u64)>,
    /// Parts the workload skipped as unsupported on this hardware (`Workload::skipped_parts`).
    skipped: Vec<String>,
    /// Parts the time limit cut off (`Workload::unfinished_parts`), read only after a deadline exit.
    unfinished: Vec<String>,
}

impl Totals {
    /// Add one iteration to its part's totals.
    fn add_part(&mut self, part: &str, ops: u64, dt_ns: u64) {
        match self.parts.iter_mut().find(|p| p.0 == part) {
            Some(p) => {
                p.1 = p.1.saturating_add(ops);
                p.2 = p.2.saturating_add(dt_ns);
            }
            None => self.parts.push((part.to_string(), ops, dt_ns)),
        }
    }
}

/// Shared idle gate of one repeat: all workers idle together once the load window is over.
struct LoadGate {
    sched: LoadSchedule,
    m: Mutex<GateState>,
    cv: Condvar,
}

struct GateState {
    /// Workers still in this repeat (starts at the thread count).
    live: u32,
    /// Workers waiting for the current idle.
    parked: u32,
    /// Cycle index; the idle length is `idle_ms[k % len]`.
    k: u64,
    /// Bumped at each release decision (called epoch; `gen` is reserved).
    epoch: u64,
    /// End of the current load window; None until `start`.
    load_end: Option<Instant>,
    /// When the current idle ends (valid once `epoch` was bumped).
    release_at: Instant,
}

/// Longest single wait on the gate, so stop and deadline are noticed promptly.
const GATE_SLICE: Duration = Duration::from_millis(10);

/// Longest single sleep inside an idle, so a stop is noticed within this time; idles up to this length are one
/// uninterrupted sleep.
const IDLE_SLICE: Duration = Duration::from_millis(250);

impl LoadGate {
    fn new(sched: LoadSchedule, live: u32) -> Self {
        let st = GateState { live, parked: 0, k: 0, epoch: 0, load_end: None, release_at: Instant::now() };
        Self { sched, m: Mutex::new(st), cv: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, GateState> {
        self.m.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Coordinator: called right before the start gate opens; the first load window ends at `now + load`.
    fn start(&self, now: Instant) {
        self.lock().load_end = Some(now + Duration::from_millis(self.sched.load_ms));
    }

    /// Snapshot of the end of the current load window (None = not started yet).
    fn load_end(&self) -> Option<Instant> {
        self.lock().load_end
    }

    /// The release decision: every live worker is parked, so the idle starts now.
    fn release(&self, s: &mut GateState) {
        let idle = self.sched.idle_ms[(s.k % self.sched.idle_ms.len() as u64) as usize];
        s.release_at = Instant::now() + Duration::from_millis(idle);
        s.k += 1;
        s.load_end = Some(s.release_at + Duration::from_millis(self.sched.load_ms));
        s.parked = 0;
        s.epoch += 1;
        self.cv.notify_all();
    }

    /// Worker: park for the current idle. Returns the time the idle ends once every live worker has parked (the last
    /// one to park starts the idle clock), or None when `give_up()` became true while waiting.
    fn park(&self, give_up: impl Fn() -> bool) -> Option<Instant> {
        let mut s = self.lock();
        let my_epoch = s.epoch;
        s.parked += 1;
        if s.parked >= s.live {
            self.release(&mut s);
            return Some(s.release_at);
        }
        loop {
            s = self.cv.wait_timeout(s, GATE_SLICE).unwrap_or_else(PoisonError::into_inner).0;
            // Epoch first: a release already counted this worker and reset `parked`.
            if s.epoch != my_epoch {
                return Some(s.release_at);
            }
            if give_up() {
                s.parked -= 1;
                return None;
            }
        }
    }

    /// Worker leaving the repeat (any exit path): the remaining parked workers are released when they were only
    /// waiting for this one.
    fn leave(&self) {
        let mut s = self.lock();
        s.live = s.live.saturating_sub(1);
        if s.parked > 0 && s.parked >= s.live {
            self.release(&mut s);
        }
    }
}

/// Leaves the load gate when dropped, whatever path the worker takes out.
struct GateSeat(Option<Arc<LoadGate>>);

impl Drop for GateSeat {
    fn drop(&mut self) {
        if let Some(g) = &self.0 {
            g.leave();
        }
    }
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
    /// Idle gate of this repeat; None for continuous load.
    gate: Option<Arc<LoadGate>>,
}

fn guarded_teardown(a: &WorkerArgs, w: &mut dyn Workload, lp: Option<platform::LogicalProcessor>) {
    if let Err(p) = catch_unwind(AssertUnwindSafe(|| w.teardown())) {
        let e = WlError::new(ErrorKind::Internal, format!("worker panicked in teardown: {}", panic_msg(&*p)));
        a.st.workload_error(a.repeat, a.worker, lp, e, false);
    }
}

/// Suffix naming the idle that preceded the current load window; empty when there was none.
fn idle_suffix(idle_ms: Option<f64>) -> String {
    idle_ms.map_or_else(String::new, |ms| format!(" (load window after {ms:.0} ms idle)"))
}

/// Run verify; returns false when verify panicked (the worker must stop). `idle_ms` is the idle that preceded the
/// current load window, noted in the failure detail.
fn do_verify(
    a: &WorkerArgs,
    ctx: &WorkerCtx,
    w: &mut dyn Workload,
    last_index: u64,
    lp: Option<platform::LogicalProcessor>,
    t: &mut Totals,
    idle_ms: Option<f64>,
) -> bool {
    match catch_unwind(AssertUnwindSafe(|| w.verify(ctx, VerifyLevel::Full))) {
        Ok(VerifyOutcome::Pass) => true,
        Ok(VerifyOutcome::Fail { errors, mut detail }) => {
            detail.push_str(&idle_suffix(idle_ms));
            t.errors += errors;
            let fail = a.spec.stop_on_error && a.spec.error_stop_fails;
            let stopped = fail.then(|| {
                WlError::new(ErrorKind::HardwareFault, format!("Stopped on error: verify failed: {detail}"))
            });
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
                if let Some(e) = &stopped {
                    a.st.record_failure(e);
                }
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
        (a.st.pin)(lp).err().map(|e| format!("pin worker {} to {lp:?}: {e}", a.worker))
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
    // Leaves the idle gate on every exit path below (also the early return and unwinding).
    let _seat = GateSeat(a.gate.clone());
    let mut slot: usize = 0;
    let mut slot_start = Instant::now();

    let Some(mut w) = workload else {
        return Totals::default();
    };
    let mut t = Totals::default();
    let deadline = if a.spec.duration.is_zero() { None } else { Instant::now().checked_add(a.spec.duration) };
    let deadline_passed = || deadline.is_some_and(|d| Instant::now() >= d);
    let mut index: u64 = 0;
    let mut since_verify: u64 = 0;
    let mut broke = false;
    // The loop ended because the repeat's time limit passed (not by the workload, a stop or an error).
    let mut cut_by_deadline = false;
    let watch_busy = a.spec.abort.stall.is_some();
    // Idle (ms) before the first iteration of the load window, until it has been reported.
    let mut idle_before: Option<f64> = None;
    // Idle (ms) of the current load window, for failure details.
    let mut idle_note: Option<f64> = None;
    loop {
        if a.st.should_stop() {
            break;
        }
        if deadline_passed() {
            cut_by_deadline = true;
            break;
        }
        if a.spec.max_iterations.is_some_and(|m| index >= m) {
            break;
        }
        if let Some(gate) = &a.gate
            && gate.load_end().is_some_and(|e| Instant::now() >= e)
        {
            // Not busy time: outside `busy_since` and `t0`, so the stall watchdog does not see the idle.
            let parked_at = Instant::now();
            match gate.park(|| a.st.should_stop() || deadline_passed()) {
                None => continue, // the checks above end the loop
                Some(release_at) => {
                    let until = deadline.map_or(release_at, |d| release_at.min(d));
                    while !a.st.should_stop() {
                        let left = until.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            break;
                        }
                        thread::sleep(left.min(IDLE_SLICE));
                    }
                    let ms = parked_at.elapsed().as_secs_f64() * 1e3;
                    idle_before = Some(ms);
                    idle_note = Some(ms);
                    continue;
                }
            }
        }
        if a.st.cycle.len() > 1 && slot_start.elapsed() >= a.spec.cycle_dwell {
            if since_verify > 0 {
                since_verify = 0;
                if !do_verify(&a, &ctx, &mut *w, index - 1, cur_lp, &mut t, idle_note) {
                    broke = true;
                    break;
                }
            }
            if a.st.should_stop() {
                break;
            }
            slot = (slot + 1) % a.st.cycle.len();
            let target = a.st.cycle[slot];
            if let Err(e) = (a.st.pin)(target) {
                let msg = format!("pin worker {} to {target:?}: {e}", a.worker);
                a.st.workload_error(a.repeat, a.worker, cur_lp, WlError::new(ErrorKind::Resource, msg), true);
                broke = true;
                break;
            }
            cur_lp = Some(target);
            slot_start = Instant::now();
        }
        let t0 = Instant::now();
        if watch_busy {
            a.st.busy_since[a.worker as usize].store(a.st.now_ns().saturating_add(1), Ordering::SeqCst);
        }
        let r = catch_unwind(AssertUnwindSafe(|| w.run_iteration(&ctx)));
        if watch_busy {
            a.st.busy_since[a.worker as usize].store(0, Ordering::SeqCst);
        }
        let dt = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        match r {
            Err(p) => {
                let msg = format!("worker panicked: {}{}", panic_msg(&*p), idle_suffix(idle_note));
                let e = WlError::new(ErrorKind::Internal, msg);
                a.st.workload_error(a.repeat, a.worker, cur_lp, e, a.spec.stop_on_error);
                broke = true;
                break;
            }
            Ok(Err(mut e)) => {
                e.message.push_str(&idle_suffix(idle_note));
                a.st.workload_error(a.repeat, a.worker, cur_lp, e, a.spec.stop_on_error);
                broke = true;
                break;
            }
            Ok(Ok(mut res)) => {
                if let Some(ms) = idle_before.take() {
                    res.extra.push(Metric { name: IDLE_BEFORE_METRIC.into(), unit: "ms".into(), value: ms });
                }
                t.iterations += 1;
                t.ops = t.ops.saturating_add(res.ops);
                t.bytes = t.bytes.saturating_add(res.bytes);
                t.busy_ns = t.busy_ns.saturating_add(dt);
                if let Some(p) = w.part() {
                    t.add_part(p, res.ops, dt);
                }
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
                    if !do_verify(&a, &ctx, &mut *w, index - 1, cur_lp, &mut t, idle_note) {
                        broke = true;
                        break;
                    }
                }
                // The workload has no more work for this repeat: leave as on the deadline (the end-of-repeat verify and
                // the teardown below still run).
                if w.finished() {
                    break;
                }
            }
        }
    }
    if since_verify > 0 && !broke {
        do_verify(&a, &ctx, &mut *w, index.saturating_sub(1), cur_lp, &mut t, idle_note);
    }
    t.skipped = catch_unwind(AssertUnwindSafe(|| w.skipped_parts())).unwrap_or_default();
    if cut_by_deadline && !a.st.should_stop() && !catch_unwind(AssertUnwindSafe(|| w.finished())).unwrap_or(true) {
        t.unfinished = catch_unwind(AssertUnwindSafe(|| w.unfinished_parts())).unwrap_or_default();
    }
    guarded_teardown(&a, &mut *w, cur_lp);
    t
}

/// Telemetry providers plus the abort watch built from their start-time channel lists.
struct TeleSet {
    providers: Vec<Box<dyn TelemetryProvider>>,
    watch: Option<Watch>,
}

fn sampler_main(st: Arc<RunState>, tele: TeleSet, interval: Duration, stop: Arc<AtomicBool>) {
    let TeleSet { mut providers, mut watch } = tele;
    // Best effort: lets pinned MSR reads preempt the stress workers promptly.
    let _ = platform::raise_current_thread_priority();
    let mut alive = vec![true; providers.len()];
    let mut next = Instant::now();
    loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let mut readings = Vec::new();
        let mut lost: Option<String> = None;
        for (i, (p, ok)) in providers.iter_mut().zip(alive.iter_mut()).enumerate() {
            if !*ok {
                continue;
            }
            match catch_unwind(AssertUnwindSafe(|| p.sample())) {
                Ok(r) => readings.extend(r),
                Err(_) => {
                    *ok = false;
                    if lost.is_none() && watch.as_ref().is_some_and(|w| !w.is_done() && w.guards(i)) {
                        lost = Some(catch_unwind(AssertUnwindSafe(|| p.name().to_string())).unwrap_or_else(|_| "?".into()));
                    }
                }
            }
        }
        let snapshot = watch.as_ref().filter(|w| !w.is_done()).map(|_| readings.clone());
        st.send(RunEvent::Telemetry { t_ns: st.now_ns(), readings });
        if let (Some(w), Some(snap)) = (watch.as_mut(), snapshot) {
            let info = match lost {
                Some(name) => {
                    w.finish();
                    Some(abort::provider_lost(&name))
                }
                None => w.on_tick(&snap),
            };
            if let Some(info) = info {
                st.trip(info);
            }
        }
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

/// Send one detection; a counted one marks the run, trips the count limit `hw_limit` and, under stop_on_error, stops
/// it like VerifyFailed does. With `fail_on_stop` (stop_on_error plus `RunSpec::error_stop_fails`) the stopping error
/// is also recorded as the run's failure first, so the run ends Failed.
fn handle_hw_errors(
    st: &RunState,
    errors: Vec<telemetry::hwerr::HwError>,
    stop_on_error: bool,
    fail_on_stop: bool,
    hw_limit: Option<u64>,
) {
    for error in errors {
        let counts = error.counts();
        let is_memory = error.component == telemetry::hwerr::HwComponent::Memory;
        let stopped = (counts && stop_on_error && fail_on_stop).then(|| {
            let msg = format!(
                "Stopped on error: hardware error: {:?} {:?} {:?}: {}",
                error.origin, error.severity, error.component, error.detail
            );
            WlError::new(ErrorKind::HardwareFault, msg)
        });
        st.send(RunEvent::HardwareError { t_ns: st.now_ns(), error });
        if counts {
            let n = st.hw_errors.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(l) = hw_limit.filter(|&l| n >= l) {
                st.trip(abort::hw_errors_info(l, n));
            }
            if is_memory {
                st.hw_memory_errors.fetch_add(1, Ordering::Relaxed);
            }
            if stop_on_error {
                if let Some(e) = &stopped {
                    st.record_failure(e);
                }
                st.stop.cancel();
            }
        }
    }
}

/// Polls hardware error sources at normal priority (a raised thread pinning onto loaded cores would preempt workers).
fn hwerr_main(
    st: Arc<RunState>,
    mut sources: Vec<Box<dyn HwErrorSource>>,
    stop: Arc<AtomicBool>,
    stop_on_error: bool,
    fail_on_stop: bool,
    hw_limit: Option<u64>,
) {
    let mut alive = vec![true; sources.len()];
    while !stop.load(Ordering::Relaxed) {
        for (s, ok) in sources.iter_mut().zip(alive.iter_mut()) {
            if !*ok {
                continue;
            }
            match catch_unwind(AssertUnwindSafe(|| s.poll())) {
                Ok(errs) => handle_hw_errors(&st, errs, stop_on_error, fail_on_stop, hw_limit),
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
            handle_hw_errors(&st, errs, stop_on_error, fail_on_stop, hw_limit);
        }
    }
}

/// Watchdog: trips Stall when a worker has been inside one `run_iteration` for `stall`.
fn watchdog_main(st: Arc<RunState>, stall: Duration, stop: Arc<AtomicBool>) {
    let poll = (stall / 4).clamp(Duration::from_millis(10), Duration::from_millis(250));
    let stall_ns = u64::try_from(stall.as_nanos()).unwrap_or(u64::MAX);
    while !stop.load(Ordering::Relaxed) {
        let now = st.now_ns();
        for (i, b) in st.busy_since.iter().enumerate() {
            let v = b.load(Ordering::SeqCst);
            if v != 0 && now.saturating_sub(v - 1) >= stall_ns {
                let worker = u32::try_from(i).unwrap_or(u32::MAX);
                st.trip(abort::stall_info(worker, stall.as_secs_f64(), now.saturating_sub(v - 1) as f64 / 1e9));
                return;
            }
        }
        let until = Instant::now() + poll;
        while Instant::now() < until && !stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(5));
        }
    }
}

/// How long a stopping run waits for workers stuck in `run_iteration` before detaching them.
#[cfg(not(test))]
const RUN_ABANDON_GRACE: Duration = Duration::from_secs(10);
#[cfg(test)]
const RUN_ABANDON_GRACE: Duration = Duration::from_millis(500);

/// Tells the coordinator, when dropped, that a worker thread has ended (normal return or panic).
struct DoneGuard(Sender<u32>, u32);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        let _ = self.0.send(self.1);
    }
}

/// Join one worker, collecting its totals or recording its panic.
fn join_worker(st: &RunState, spec: &RunSpec, repeat: u32, i: u32, h: JoinHandle<Totals>, totals: &mut Vec<Totals>) {
    match h.join() {
        Ok(t) => totals.push(t),
        Err(p) => {
            let e = WlError::new(ErrorKind::Internal, format!("worker panicked: {}", panic_msg(&*p)));
            st.workload_error(repeat, i, None, e, spec.stop_on_error);
        }
    }
}

/// Join with a bounded wait: workers stuck in `run_iteration` for at least `stall` are detached once the run has been
/// stopping for `RUN_ABANDON_GRACE`. Other unfinished workers (verify, teardown) are waited for without limit.
fn join_bounded(
    st: &RunState,
    spec: &RunSpec,
    repeat: u32,
    stall: Duration,
    mut pending: Vec<(u32, JoinHandle<Totals>)>,
    done_rx: &Receiver<u32>,
) -> Vec<Totals> {
    let stall_ns = u64::try_from(stall.as_nanos()).unwrap_or(u64::MAX);
    let mut totals = Vec::new();
    let mut stop_seen: Option<Instant> = None;
    while !pending.is_empty() {
        match done_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(i) => {
                if let Some(pos) = pending.iter().position(|(w, _)| *w == i) {
                    let (i, h) = pending.remove(pos);
                    join_worker(st, spec, repeat, i, h, &mut totals);
                }
            }
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {
                let mut k = 0;
                while k < pending.len() {
                    if pending[k].1.is_finished() {
                        let (i, h) = pending.remove(k);
                        join_worker(st, spec, repeat, i, h, &mut totals);
                    } else {
                        k += 1;
                    }
                }
            }
        }
        if stop_seen.is_none() && st.should_stop() {
            stop_seen = Some(Instant::now());
        }
        if stop_seen.is_some_and(|t| t.elapsed() >= RUN_ABANDON_GRACE) {
            let now = st.now_ns();
            pending.retain(|(i, h)| {
                if h.is_finished() {
                    return true;
                }
                let v = st.busy_since[*i as usize].load(Ordering::SeqCst);
                if v != 0 && now.saturating_sub(v - 1) >= stall_ns {
                    st.abandoned_workers.fetch_add(1, Ordering::Relaxed);
                    false
                } else {
                    true
                }
            });
        }
    }
    totals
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
        let (done_tx, done_rx) = unbounded::<u32>();
        let gate = spec.load_schedule.clone().map(|s| Arc::new(LoadGate::new(s, threads)));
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
                gate: gate.clone(),
            };
            let guard = spec.abort.stall.map(|_| DoneGuard(done_tx.clone(), i));
            let run = move || {
                let _guard = guard;
                worker_main(args)
            };
            match thread::Builder::new().name(format!("sb-worker-{i}")).spawn(run) {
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
        if let Some(g) = &gate {
            g.start(Instant::now());
        }
        drop(go_tx); // releases every worker waiting on the gate
        let rep_start = Instant::now();

        let totals = if let Some(stall) = spec.abort.stall {
            join_bounded(st, spec, repeat, stall, handles, &done_rx)
        } else {
            let mut totals = Vec::with_capacity(handles.len());
            for (i, h) in handles {
                join_worker(st, spec, repeat, i, h, &mut totals);
            }
            totals
        };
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
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        };
        for t in &totals {
            for label in &t.skipped {
                if !rs.skipped_parts.contains(label) {
                    rs.skipped_parts.push(label.clone());
                }
            }
            rs.busy_ns = rs.busy_ns.saturating_add(t.busy_ns);
            rs.ops = rs.ops.saturating_add(t.ops);
            rs.bytes = rs.bytes.saturating_add(t.bytes);
            rs.iterations += t.iterations;
            rs.errors += t.errors;
            if t.busy_ns > 0 {
                rs.ops_per_sec += t.ops as f64 / (t.busy_ns as f64 / 1e9);
            }
            for (label, ops, busy_ns) in &t.parts {
                let i = match rs.parts.iter().position(|p| &p.part == label) {
                    Some(i) => i,
                    None => {
                        rs.parts.push(PartSummary { part: label.clone(), ops: 0, busy_ns: 0, ops_per_sec: 0.0 });
                        rs.parts.len() - 1
                    }
                };
                let p = &mut rs.parts[i];
                p.ops = p.ops.saturating_add(*ops);
                p.busy_ns = p.busy_ns.saturating_add(*busy_ns);
                if *busy_ns > 0 {
                    p.ops_per_sec += *ops as f64 / (*busy_ns as f64 / 1e9);
                }
            }
        }
        // A repeat that ran out of time before every part finished must not read as a completed run with scores
        // silently missing: it is reported once, from the first worker that names parts (workers move in lockstep, so
        // a union could name one part twice), and the run ends Failed after this repeat.
        if let Some(parts) = totals.iter().map(|t| &t.unfinished).find(|u| !u.is_empty())
            && !st.failed()
            && !st.should_stop()
        {
            let msg = format!(
                "Time limit reached: the {} s allowed for one repeat ended before these parts finished: {}. Their \
                 scores are missing or come from a shortened measurement.",
                spec.duration.as_secs(),
                parts.join(", ")
            );
            st.workload_error(repeat, 0, None, WlError::new(ErrorKind::Resource, msg), false);
        }
        st.repeats.lock().expect("poisoned").push(rs.clone());
        st.send(RunEvent::RepeatFinished(rs));
        if st.failed() {
            break;
        }
    }
}

/// Sleep `d` in <= 20 ms slices; returns early when the run stops (cancel, abort, stop_on_error).
fn wait_phase(st: &RunState, d: Duration) {
    let end = Instant::now() + d;
    while !st.should_stop() {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        thread::sleep(left.min(Duration::from_millis(20)));
    }
}

fn coordinator(
    st: Arc<RunState>,
    spec: Arc<RunSpec>,
    factory: Arc<dyn WorkloadFactory>,
    params: Arc<Value>,
    threads: u32,
    tele: TeleSet,
    hw: Vec<Box<dyn HwErrorSource>>,
) -> RunSummary {
    let hw_sources: Vec<String> = hw.iter().map(|s| s.name().to_string()).collect();
    let hwerr_stop = Arc::new(AtomicBool::new(false));
    let mut hwerr = None;
    if !hw.is_empty() {
        // A hardware error count limit replaces "stop at the first hardware error".
        let stop_on_error = spec.stop_on_error && spec.abort.hw_errors.is_none();
        let fail_on_stop = stop_on_error && spec.error_stop_fails;
        let (s2, stop2, hw_limit) = (st.clone(), hwerr_stop.clone(), spec.abort.hw_errors);
        match thread::Builder::new()
            .name("sb-hwerr".into())
            .spawn(move || hwerr_main(s2, hw, stop2, stop_on_error, fail_on_stop, hw_limit))
        {
            Ok(h) => hwerr = Some(h),
            Err(e) => {
                let err = WlError::new(ErrorKind::Resource, format!("failed to spawn hwerr thread: {e}"));
                st.workload_error(0, 0, None, err, true);
            }
        }
    }
    let sampler_stop = Arc::new(AtomicBool::new(false));
    let mut sampler = None;
    if !tele.providers.is_empty() {
        let (s2, stop2, interval) = (st.clone(), sampler_stop.clone(), spec.telemetry_interval);
        match thread::Builder::new()
            .name("sb-telemetry".into())
            .spawn(move || sampler_main(s2, tele, interval, stop2))
        {
            Ok(h) => sampler = Some(h),
            Err(e) => {
                let err = WlError::new(ErrorKind::Resource, format!("failed to spawn telemetry thread: {e}"));
                st.workload_error(0, 0, None, err, true);
            }
        }
    }

    let watchdog_stop = Arc::new(AtomicBool::new(false));
    let mut watchdog = None;
    if let Some(stall) = spec.abort.stall {
        let (s2, stop2) = (st.clone(), watchdog_stop.clone());
        match thread::Builder::new().name("sb-watchdog".into()).spawn(move || watchdog_main(s2, stall, stop2)) {
            Ok(h) => watchdog = Some(h),
            Err(e) => {
                let err = WlError::new(ErrorKind::Resource, format!("failed to spawn watchdog thread: {e}"));
                st.workload_error(0, 0, None, err, true);
            }
        }
    }

    let soak = spec.soak;
    let body = catch_unwind(AssertUnwindSafe(|| {
        if let Some(s) = soak {
            if s.idle_before_ms > 0 {
                st.send(RunEvent::SoakPhase {
                    t_ns: st.now_ns(),
                    phase: SoakPhase::IdleBaseline,
                    planned_ms: s.idle_before_ms,
                });
                wait_phase(&st, Duration::from_millis(s.idle_before_ms));
            }
            if !st.should_stop() {
                st.send(RunEvent::SoakPhase { t_ns: st.now_ns(), phase: SoakPhase::Load, planned_ms: 0 });
            }
        }
        run_repeats(&st, &spec, &factory, &params, threads)
    }));
    // Abort limits watch the baseline and the load only; from here a trip is refused.
    st.body_done.store(true, Ordering::SeqCst);
    // A user cancel during a cooldown only ends the cooldown: the status comes from the load, so the value is
    // captured just before the cooldown starts. Without a cooldown the cancel is read at status time as always.
    let mut cancelled_at_cooldown: Option<bool> = None;
    if let Some(s) = soak.filter(|s| s.cooldown_ms > 0)
        && body.is_ok()
        && !st.should_stop()
    {
        cancelled_at_cooldown = Some(st.user.is_cancelled());
        st.send(RunEvent::SoakPhase { t_ns: st.now_ns(), phase: SoakPhase::Cooldown, planned_ms: s.cooldown_ms });
        wait_phase(&st, Duration::from_millis(s.cooldown_ms));
    }

    sampler_stop.store(true, Ordering::Relaxed);
    if let Some(h) = sampler {
        let _ = h.join();
    }
    watchdog_stop.store(true, Ordering::Relaxed);
    if let Some(h) = watchdog {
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
    let abort = st.abort.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let status = if abort.is_some() {
        RunStatus::Aborted
    } else if st.failed() {
        RunStatus::Failed
    } else if cancelled_at_cooldown.unwrap_or_else(|| st.user.is_cancelled()) {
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
        abort,
        abandoned_workers: st.abandoned_workers.load(Ordering::Relaxed),
    };
    st.send_finished(summary.clone());
    summary
}

#[cfg(test)]
mod abort_tests {
    use super::*;
    use crate::{AbortKind, AbortLimits, ChannelLimit, Registry};
    use serde_json::json;
    use telemetry::hwerr::{HwComponent, HwError, HwErrorOrigin, HwSeverity};
    use telemetry::{ChannelKind, Reading};
    use workload_api::{Descriptor, IterationResult, Requirements, WorkloadClass, WorkloadFactory};

    #[derive(Clone, Copy)]
    enum K {
        /// 5 ms iterations.
        Spin,
        /// run_iteration loops until the run is cancelled.
        UntilCancel,
        /// First iteration sleeps this many ms ignoring cancel.
        Hang(u64),
        /// 5 ms iterations; verify sleeps this many ms.
        SlowVerify(u64),
    }

    struct Mock(K, Arc<AtomicU32>);

    impl WorkloadFactory for Mock {
        fn descriptor(&self) -> Descriptor {
            Descriptor {
                id: "test.mock".into(),
                version: "1.0.0".into(),
                class: WorkloadClass::Cpu,
                name: "mock".into(),
                description: "mock".into(),
                stresses: Vec::new(),
                params_schema: json!({"type": "object"}),
                default_params: json!({}),
                ops_unit: "ops".into(),
                requirements: Requirements::default(),
                contract_version: workload_api::CONTRACT_VERSION,
            }
        }
        fn create(&self) -> Box<dyn Workload> {
            Box::new(Wl { k: self.0, verified: self.1.clone(), first: true })
        }
    }

    struct Wl {
        k: K,
        verified: Arc<AtomicU32>,
        first: bool,
    }

    impl Workload for Wl {
        fn prepare(&mut self, _ctx: &WorkerCtx, _p: &Value) -> Result<(), WlError> {
            Ok(())
        }
        fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
            match self.k {
                K::UntilCancel => {
                    while !ctx.cancel.is_cancelled() {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
                K::Hang(ms) if self.first => thread::sleep(Duration::from_millis(ms)),
                _ => thread::sleep(Duration::from_millis(5)),
            }
            self.first = false;
            Ok(IterationResult { ops: 1, bytes: 0, extra: vec![] })
        }
        fn verify(&mut self, _ctx: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
            if let K::SlowVerify(ms) = self.k {
                thread::sleep(Duration::from_millis(ms));
                self.verified.fetch_add(1, Ordering::SeqCst);
            }
            VerifyOutcome::Pass
        }
    }

    type SampleFn = dyn FnMut(u32, &str) -> Option<f64> + Send;

    /// Telemetry provider whose readings come from `f(tick, channel id)`; None omits the reading.
    struct Fake {
        chans: Vec<(&'static str, ChannelKind)>,
        f: Box<SampleFn>,
        tick: u32,
    }

    impl TelemetryProvider for Fake {
        fn name(&self) -> &str {
            "fake"
        }
        fn channels(&self) -> Vec<ChannelDesc> {
            self.chans
                .iter()
                .map(|(id, kind)| ChannelDesc { id: (*id).into(), name: (*id).into(), unit: "u".into(), kind: *kind })
                .collect()
        }
        fn sample(&mut self) -> Vec<Reading> {
            let t = self.tick;
            self.tick += 1;
            let mut out = Vec::new();
            for (id, _) in &self.chans {
                if let Some(v) = (self.f)(t, id) {
                    out.push(Reading { channel: (*id).into(), value: v });
                }
            }
            out
        }
    }

    fn fake(
        chans: &[(&'static str, ChannelKind)],
        f: impl FnMut(u32, &str) -> Option<f64> + Send + 'static,
    ) -> Vec<Box<dyn TelemetryProvider>> {
        vec![Box::new(Fake { chans: chans.to_vec(), f: Box::new(f), tick: 0 })]
    }

    fn temp(f: impl FnMut(u32, &str) -> Option<f64> + Send + 'static) -> Vec<Box<dyn TelemetryProvider>> {
        fake(&[("x.temp", ChannelKind::TemperatureC)], f)
    }

    struct Scripted {
        per_poll: usize,
        poll_once: bool,
        on_finish: usize,
    }

    fn hw_err() -> HwError {
        HwError {
            origin: HwErrorOrigin::Whea,
            severity: HwSeverity::Corrected,
            component: HwComponent::Memory,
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
            preexisting: false,
            detail: "scripted".into(),
        }
    }

    impl HwErrorSource for Scripted {
        fn name(&self) -> &str {
            "scripted"
        }
        fn poll(&mut self) -> Vec<HwError> {
            let n = self.per_poll;
            if self.poll_once {
                self.per_poll = 0;
            }
            (0..n).map(|_| hw_err()).collect()
        }
        fn finish(&mut self) -> Vec<HwError> {
            (0..self.on_finish).map(|_| hw_err()).collect()
        }
    }

    fn spec(abort: AbortLimits) -> RunSpec {
        let mut s = RunSpec::new("test.mock", Mode::Stress);
        s.threads = 1;
        s.duration = Duration::from_secs(30);
        s.telemetry_interval = Duration::from_millis(50);
        s.stop_on_error = false;
        s.abort = abort;
        s
    }

    fn eng(k: K) -> (Engine, Arc<AtomicU32>) {
        let verified = Arc::new(AtomicU32::new(0));
        let mut r = Registry::new();
        r.register(Arc::new(Mock(k, verified.clone()))).expect("register");
        (Engine::new(r), verified)
    }

    struct Out {
        evs: Vec<RunEvent>,
        sum: RunSummary,
        at_finished: Duration,
    }

    /// Run to Finished; `on_event` sees every event with the handle.
    fn go_with(
        k: K,
        s: RunSpec,
        tele: Vec<Box<dyn TelemetryProvider>>,
        hw: Vec<Box<dyn HwErrorSource>>,
        mut on_event: impl FnMut(&RunEvent, &RunHandle),
    ) -> (Out, RunHandle, Arc<AtomicU32>) {
        let (e, verified) = eng(k);
        let t0 = Instant::now();
        let h = e.start_with(s, tele, hw).expect("start");
        let mut evs = Vec::new();
        loop {
            let ev = h.events().recv_timeout(Duration::from_secs(10)).expect("timeout waiting for events");
            on_event(&ev, &h);
            let fin = matches!(ev, RunEvent::Finished(_));
            evs.push(ev);
            if fin {
                break;
            }
        }
        let at_finished = t0.elapsed();
        let sum = match evs.last() {
            Some(RunEvent::Finished(s)) => s.clone(),
            _ => unreachable!(),
        };
        (Out { evs, sum, at_finished }, h, verified)
    }

    fn go(k: K, s: RunSpec, tele: Vec<Box<dyn TelemetryProvider>>, hw: Vec<Box<dyn HwErrorSource>>) -> Out {
        let (out, h, _) = go_with(k, s, tele, hw, |_, _| {});
        let sum = h.join();
        assert_eq!(sum.status, out.sum.status);
        out
    }

    fn aborts(o: &Out) -> Vec<(usize, &AbortInfo)> {
        o.evs
            .iter()
            .enumerate()
            .filter_map(|(i, e)| if let RunEvent::AbortLimit { abort, .. } = e { Some((i, abort)) } else { None })
            .collect()
    }

    /// Telemetry events sent before the AbortLimit event.
    fn ticks_before_abort(o: &Out) -> usize {
        o.evs
            .iter()
            .take_while(|e| !matches!(e, RunEvent::AbortLimit { .. }))
            .filter(|e| matches!(e, RunEvent::Telemetry { .. }))
            .count()
    }

    fn with_temp(t: f64) -> AbortLimits {
        AbortLimits { temp_c: Some(t), ..AbortLimits::default() }
    }

    #[test]
    fn a_temp_limit_trips() {
        let o = go(K::Spin, spec(with_temp(90.0)), temp(|t, _| Some(50.0 + 20.0 * f64::from(t))), vec![]);
        assert_eq!(o.sum.status, RunStatus::Aborted);
        let a = aborts(&o);
        assert_eq!(a.len(), 1);
        assert!(a[0].0 < o.evs.len() - 1);
        let info = o.sum.abort.as_ref().expect("abort in summary");
        assert_eq!(info, a[0].1);
        assert_eq!(info.kind, AbortKind::Temperature);
        assert_eq!(info.channel.as_deref(), Some("x.temp"));
        assert_eq!((info.limit, info.observed), (90.0, 90.0));
        assert_eq!(info.detail, "x.temp reached 90.0 °C (limit 90.0 °C)");
    }

    #[test]
    fn b_sustain() {
        let mut s = spec(with_temp(90.0));
        s.abort.sustain = 3;
        s.duration = Duration::from_millis(700);
        let o = go(K::Spin, s.clone(), temp(|t, _| Some(if t % 3 == 2 { 60.0 } else { 95.0 })), vec![]);
        assert_eq!(o.sum.status, RunStatus::Completed);
        assert!(o.sum.abort.is_none());
        let o = go(K::Spin, s, temp(|_, _| Some(95.0)), vec![]);
        assert_eq!(o.sum.status, RunStatus::Aborted);
        assert_eq!(o.sum.abort.as_ref().map(|a| a.observed), Some(95.0));
        assert_eq!(ticks_before_abort(&o), 3);
    }

    #[test]
    fn c_power_ignores_configured_limit() {
        let chans = [("x.gpu0_power_limit", ChannelKind::PowerW), ("x.gpu0_power", ChannelKind::PowerW)];
        let mut s = spec(AbortLimits { power_w: Some(100.0), ..AbortLimits::default() });
        s.duration = Duration::from_millis(500);
        let o = go(
            K::Spin,
            s.clone(),
            fake(&chans, |_, id| Some(if id.ends_with("_power_limit") { 500.0 } else { 50.0 })),
            vec![],
        );
        assert_eq!(o.sum.status, RunStatus::Completed);
        let o = go(
            K::Spin,
            s,
            fake(&chans, |_, id| Some(if id.ends_with("_power_limit") { 500.0 } else { 150.0 })),
            vec![],
        );
        assert_eq!(o.sum.status, RunStatus::Aborted);
        let info = o.sum.abort.as_ref().unwrap();
        assert_eq!(info.kind, AbortKind::Power);
        assert_eq!(info.channel.as_deref(), Some("x.gpu0_power"));
        assert_eq!(info.detail, "x.gpu0_power reached 150.0 W (limit 100.0 W)");
    }

    #[test]
    fn c2_explicit_channel_limit() {
        let limits = AbortLimits {
            channels: vec![ChannelLimit { channel: "x.clock".into(), max: 4500.0 }],
            ..AbortLimits::default()
        };
        let tele = fake(&[("x.clock", ChannelKind::ClockMhz)], |t, _| Some(4000.0 + 300.0 * f64::from(t)));
        let o = go(K::Spin, spec(limits), tele, vec![]);
        let info = o.sum.abort.as_ref().expect("aborted");
        assert_eq!(info.kind, AbortKind::Channel);
        assert_eq!(info.observed, 4600.0);
        assert_eq!(info.detail, "x.clock reached 4600 (limit 4500)");
    }

    fn invalid(s: RunSpec, tele: Vec<Box<dyn TelemetryProvider>>, hw: Vec<Box<dyn HwErrorSource>>) -> String {
        let (e, _) = eng(K::Spin);
        match e.start_with(s, tele, hw) {
            Err(EngineError::InvalidSpec(m)) => m,
            Err(other) => panic!("wrong error: {other}"),
            Ok(_) => panic!("expected InvalidSpec"),
        }
    }

    #[test]
    fn ambient_range_is_validated() {
        let with = |a: f64| {
            let mut s = spec(AbortLimits::default());
            s.ambient_c = Some(a);
            s
        };
        let (e, _) = eng(K::Spin);
        for ok in [22.5, -5.0, -30.0, 60.0] {
            assert!(e.check(&with(ok)).is_ok(), "{ok} should be accepted");
        }
        assert!(e.check(&spec(AbortLimits::default())).is_ok());
        for bad in [61.0, -31.0, f64::NAN, f64::INFINITY] {
            let m = invalid(with(bad), vec![], vec![]);
            assert!(m.contains("ambient"), "{bad}: {m}");
        }
    }

    #[test]
    fn d_validation() {
        let steady = || temp(|_, _| Some(1.0));
        let lim = |f: fn(&mut AbortLimits)| {
            let mut l = AbortLimits::default();
            f(&mut l);
            spec(l)
        };
        let nope = lim(|l| l.channels = vec![ChannelLimit { channel: "x.nope".into(), max: 5.0 }]);
        let m = invalid(nope, steady(), vec![]);
        assert!(m.contains("'x.nope' is not provided"), "{m}");
        let other = || fake(&[("x.v", ChannelKind::Other)], |_, _| Some(1.0));
        assert!(invalid(lim(|l| l.temp_c = Some(80.0)), other(), vec![]).contains("no temperature channel"));
        assert!(invalid(lim(|l| l.temp_c = Some(80.0)), vec![], vec![]).contains("no temperature channel"));
        assert!(invalid(lim(|l| l.power_w = Some(80.0)), steady(), vec![]).contains("power"));
        assert!(invalid(lim(|l| l.hw_errors = Some(2)), steady(), vec![]).contains("no hardware error source"));
        let src = || -> Vec<Box<dyn HwErrorSource>> {
            vec![Box::new(Scripted { per_poll: 0, poll_once: true, on_finish: 0 })]
        };
        assert!(invalid(lim(|l| l.hw_errors = Some(0)), steady(), src()).contains("hw-error"));
        assert!(invalid(lim(|l| l.stall = Some(Duration::from_millis(999))), steady(), vec![]).contains("stall"));
        assert!(invalid(lim(|l| l.sustain = 0), steady(), vec![]).contains("sustain"));
        assert!(invalid(lim(|l| l.temp_c = Some(f64::NAN)), steady(), vec![]).contains("finite"));
        assert!(invalid(lim(|l| l.temp_c = Some(-5.0)), steady(), vec![]).contains("finite"));
        assert!(invalid(lim(|l| l.power_w = Some(0.0)), steady(), vec![]).contains("finite"));
        let inf = lim(|l| l.channels = vec![ChannelLimit { channel: "x.temp".into(), max: f64::INFINITY }]);
        assert!(invalid(inf, steady(), vec![]).contains("finite"));
    }

    #[test]
    fn e_hw_error_limit() {
        let mut s = spec(AbortLimits { hw_errors: Some(3), ..AbortLimits::default() });
        s.stop_on_error = true;
        let src = Scripted { per_poll: 1, poll_once: false, on_finish: 0 };
        let o = go(K::Spin, s, vec![], vec![Box::new(src)]);
        assert_eq!(o.sum.status, RunStatus::Aborted);
        let info = o.sum.abort.as_ref().unwrap();
        assert_eq!((info.kind, info.observed, info.limit), (AbortKind::HwErrors, 3.0, 3.0));
        assert_eq!(info.detail, "3 hardware error detections (limit 3)");
        assert!(o.sum.hw_errors >= 3);
        assert_eq!(aborts(&o).len(), 1);
    }

    #[test]
    fn e2_stop_on_error_without_limit_still_stops_at_first() {
        let mut s = spec(AbortLimits::default());
        s.stop_on_error = true;
        let src = Scripted { per_poll: 1, poll_once: false, on_finish: 0 };
        let o = go(K::Spin, s, vec![], vec![Box::new(src)]);
        assert_eq!(o.sum.status, RunStatus::CompletedWithErrors);
        assert!(o.sum.abort.is_none());
        assert!(o.at_finished < Duration::from_secs(5));
    }

    fn stall_limits() -> AbortLimits {
        AbortLimits { stall: Some(Duration::from_secs(1)), ..AbortLimits::default() }
    }

    #[test]
    fn f_stall_trips_and_worker_exits_on_cancel() {
        let o = go(K::UntilCancel, spec(stall_limits()), vec![], vec![]);
        assert_eq!(o.sum.status, RunStatus::Aborted);
        let info = o.sum.abort.as_ref().unwrap();
        assert_eq!((info.kind, info.worker), (AbortKind::Stall, Some(0)));
        assert!(info.observed >= 1.0);
        assert_eq!(o.sum.abandoned_workers, 0);
        assert!(o.at_finished < Duration::from_secs(3));
    }

    #[test]
    fn g_hung_worker_is_abandoned_and_nothing_follows_finished() {
        let t0 = Instant::now();
        let (o, h, _) = go_with(K::Hang(3000), spec(stall_limits()), vec![], vec![], |_, _| {});
        assert_eq!(o.sum.status, RunStatus::Aborted);
        assert_eq!(o.sum.abort.as_ref().map(|a| a.kind), Some(AbortKind::Stall));
        assert_eq!(o.sum.abandoned_workers, 1);
        assert!(o.at_finished < Duration::from_millis(2800), "{:?}", o.at_finished);
        assert!(
            matches!(h.events().recv_timeout(Duration::from_millis(100)), Err(RecvTimeoutError::Disconnected)),
            "channel still open after Finished"
        );
        assert!(t0.elapsed() < Duration::from_millis(3000), "disconnect came after the worker woke");
        while t0.elapsed() < Duration::from_millis(3600) {
            assert!(h.events().try_recv().is_err(), "event after Finished");
            thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(h.join().abandoned_workers, 1);
    }

    #[test]
    fn g2_non_stall_abort_with_hung_worker() {
        let mut s = spec(stall_limits());
        s.abort.temp_c = Some(90.0);
        let o = go(K::Hang(3000), s, temp(|t, _| Some(50.0 + 20.0 * f64::from(t))), vec![]);
        assert_eq!(o.sum.status, RunStatus::Aborted);
        assert_eq!(o.sum.abort.as_ref().map(|a| a.kind), Some(AbortKind::Temperature));
        assert_eq!(o.sum.abandoned_workers, 1);
        assert!(o.at_finished < Duration::from_millis(2800), "{:?}", o.at_finished);
    }

    #[test]
    fn g3_long_final_verify_after_cancel_is_not_abandoned() {
        let mut s = spec(stall_limits());
        s.verify_every = 1000;
        let (o, _h, verified) = go_with(K::SlowVerify(1500), s, vec![], vec![], |ev, h| {
            if matches!(ev, RunEvent::RepeatStarted { .. }) {
                let c = h.cancel_token();
                thread::spawn(move || {
                    thread::sleep(Duration::from_millis(200));
                    c.cancel();
                });
            }
        });
        assert_eq!(o.sum.status, RunStatus::Cancelled);
        assert_eq!(o.sum.abandoned_workers, 0);
        assert!(o.sum.abort.is_none());
        assert_eq!(verified.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn h_telemetry_lost_provider_death() {
        let tele = temp(|t, _| {
            assert!(t != 1, "boom sample");
            Some(20.0)
        });
        let o = go(K::Spin, spec(with_temp(90.0)), tele, vec![]);
        assert_eq!(o.sum.status, RunStatus::Aborted);
        let info = o.sum.abort.as_ref().unwrap();
        assert_eq!((info.kind, info.channel.as_deref()), (AbortKind::TelemetryLost, None));
        assert_eq!(info.detail, "telemetry provider fake stopped while guarding an abort limit");
    }

    #[test]
    fn h2_telemetry_lost_missing_readings() {
        let o = go(K::Spin, spec(with_temp(90.0)), temp(|t, _| (t <= 2).then_some(20.0)), vec![]);
        assert_eq!(o.sum.status, RunStatus::Aborted);
        let info = o.sum.abort.as_ref().unwrap();
        assert_eq!((info.kind, info.channel.as_deref()), (AbortKind::TelemetryLost, Some("x.temp")));
        assert_eq!(ticks_before_abort(&o), 3 + crate::abort::LOST_TICKS as usize);
    }

    #[test]
    fn h3_absent_on_first_tick_only_is_fine() {
        let mut s = spec(with_temp(90.0));
        s.duration = Duration::from_millis(600);
        let o = go(K::Spin, s, temp(|t, _| (t > 0).then_some(20.0)), vec![]);
        assert_eq!(o.sum.status, RunStatus::Completed);
        assert!(o.sum.abort.is_none());
    }

    #[test]
    fn i_cancel_then_would_be_trip_stays_cancelled() {
        let hot = Arc::new(AtomicBool::new(false));
        let hot2 = hot.clone();
        let mut s = spec(with_temp(90.0));
        s.verify_every = 1000;
        let mut cancelled = false;
        let tele = temp(move |_, _| Some(if hot2.load(Ordering::SeqCst) { 99.0 } else { 20.0 }));
        let (o, _h, _) = go_with(K::SlowVerify(500), s, tele, vec![], |ev, h| {
            if matches!(ev, RunEvent::Iteration(_)) && !cancelled {
                cancelled = true;
                h.cancel();
                hot.store(true, Ordering::SeqCst);
            }
        });
        assert_eq!(o.sum.status, RunStatus::Cancelled);
        assert!(o.sum.abort.is_none());
        assert!(aborts(&o).is_empty());
    }

    #[test]
    fn i2_late_hw_error_after_body_done_does_not_abort() {
        let mut s = spec(AbortLimits { hw_errors: Some(2), ..AbortLimits::default() });
        s.duration = Duration::from_millis(300);
        let src = Scripted { per_poll: 1, poll_once: true, on_finish: 1 };
        let o = go(K::Spin, s, vec![], vec![Box::new(src)]);
        assert_eq!(o.sum.status, RunStatus::CompletedWithErrors);
        assert_eq!(o.sum.hw_errors, 2);
        assert!(o.sum.abort.is_none());
        assert!(aborts(&o).is_empty());
    }

    /// Reports one counted error once `at` has passed (test-only: times an emission into a soak phase).
    struct ErrorAt {
        at: Instant,
        fired: bool,
    }

    impl HwErrorSource for ErrorAt {
        fn name(&self) -> &str {
            "error-at"
        }
        fn poll(&mut self) -> Vec<HwError> {
            if !self.fired && Instant::now() >= self.at {
                self.fired = true;
                return vec![hw_err()];
            }
            Vec::new()
        }
        fn finish(&mut self) -> Vec<HwError> {
            Vec::new()
        }
    }

    #[test]
    fn soak_cooldown_hw_error_counts_ends_it_early_and_never_aborts() {
        let mut s = spec(AbortLimits::default());
        s.duration = Duration::from_millis(300);
        s.stop_on_error = true;
        s.soak = Some(Soak { idle_before_ms: 0, cooldown_ms: 10_000 });
        let src = ErrorAt { at: Instant::now() + Duration::from_millis(2_000), fired: false };
        let o = go(K::Spin, s, vec![], vec![Box::new(src)]);
        assert_eq!(o.sum.status, RunStatus::CompletedWithErrors);
        assert_eq!(o.sum.hw_errors, 1);
        assert!(o.sum.abort.is_none());
        assert!(aborts(&o).is_empty());
        assert!(o.at_finished < Duration::from_secs(6), "cooldown not cut short: {:?}", o.at_finished);
        let cd = o.evs.iter().position(|e| matches!(e, RunEvent::SoakPhase { phase: SoakPhase::Cooldown, .. }));
        let hw = o.evs.iter().position(|e| matches!(e, RunEvent::HardwareError { .. }));
        assert!(cd.is_some() && hw.is_some() && cd < hw, "error during the cooldown: {cd:?} {hw:?}");
    }

    #[test]
    fn soak_idle_hw_error_counts_and_stop_on_error_ends_before_load() {
        let mut s = spec(AbortLimits::default());
        s.stop_on_error = true;
        s.soak = Some(Soak { idle_before_ms: 10_000, cooldown_ms: 0 });
        let src = ErrorAt { at: Instant::now() + Duration::from_millis(500), fired: false };
        let o = go(K::Spin, s, vec![], vec![Box::new(src)]);
        assert_eq!(o.sum.status, RunStatus::CompletedWithErrors);
        assert_eq!(o.sum.hw_errors, 1);
        assert!(o.sum.abort.is_none());
        assert!(aborts(&o).is_empty());
        assert!(o.at_finished < Duration::from_secs(5), "idle baseline not cut short: {:?}", o.at_finished);
        assert!(!o.evs.iter().any(|e| matches!(e, RunEvent::SoakPhase { phase: SoakPhase::Load, .. })));
        assert!(!o.evs.iter().any(|e| matches!(e, RunEvent::RepeatStarted { .. })));
    }

    #[test]
    fn j_serde() {
        let mut v = serde_json::to_value(RunSpec::new("w", Mode::Stress)).unwrap();
        v.as_object_mut().unwrap().remove("abort");
        let s: RunSpec = serde_json::from_value(v).unwrap();
        assert!(s.abort.is_empty());
        assert_eq!(s.abort.sustain, 1);

        let sum = RunSummary {
            status: RunStatus::Aborted,
            wall_ns: 1,
            iterations: 0,
            errors: 0,
            repeats: vec![],
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: vec![],
            abort: None,
            abandoned_workers: 0,
        };
        let mut v = serde_json::to_value(&sum).unwrap();
        assert_eq!(v["status"], "aborted");
        let o = v.as_object_mut().unwrap();
        o.remove("abort");
        o.remove("abandoned_workers");
        let back: RunSummary = serde_json::from_value(v).unwrap();
        assert!(back.abort.is_none());
        assert_eq!(back.abandoned_workers, 0);

        let l = AbortLimits {
            temp_c: Some(85.0),
            channels: vec![ChannelLimit { channel: "a".into(), max: 1.5 }],
            stall: Some(Duration::from_millis(1500)),
            sustain: 2,
            ..AbortLimits::default()
        };
        let v = serde_json::to_value(&l).unwrap();
        assert_eq!(v["stall"], 1500);
        assert_eq!(serde_json::from_value::<AbortLimits>(v).unwrap(), l);
        assert_eq!(serde_json::from_value::<AbortLimits>(json!({})).unwrap(), AbortLimits::default());
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn gate(live: u32) -> Arc<LoadGate> {
        Arc::new(LoadGate::new(LoadSchedule { load_ms: 100, idle_ms: vec![7, 9] }, live))
    }

    fn never() -> bool {
        false
    }

    #[test]
    fn start_sets_load_end() {
        let g = gate(1);
        assert!(g.load_end().is_none());
        let now = Instant::now();
        g.start(now);
        assert_eq!(g.load_end(), Some(now + Duration::from_millis(100)));
    }

    #[test]
    fn all_parked_workers_get_one_release() {
        let g = gate(3);
        g.start(Instant::now());
        let hs: Vec<_> = (0..3)
            .map(|_| {
                let g = g.clone();
                thread::spawn(move || g.park(never))
            })
            .collect();
        let rel: Vec<Instant> = hs.into_iter().map(|h| h.join().unwrap().expect("released")).collect();
        assert!(rel.iter().all(|r| *r == rel[0]));
        let s = g.lock();
        assert_eq!(s.k, 1);
        assert_eq!(s.parked, 0);
        assert_eq!(s.epoch, 1);
        assert_eq!(s.release_at, rel[0]);
        assert_eq!(s.load_end, Some(rel[0] + Duration::from_millis(100)));
        drop(s);
        // The second cycle uses the next idle length.
        let before = Instant::now();
        let hs: Vec<_> = (0..3)
            .map(|_| {
                let g = g.clone();
                thread::spawn(move || g.park(never))
            })
            .collect();
        let rel2: Vec<Instant> = hs.into_iter().map(|h| h.join().unwrap().expect("released")).collect();
        assert!(rel2.iter().all(|r| *r == rel2[0]));
        assert!(rel2[0] >= before + Duration::from_millis(9));
        assert_eq!(g.lock().k, 2);
    }

    #[test]
    fn leaver_releases_the_parked() {
        let g = gate(3);
        g.start(Instant::now());
        let hs: Vec<_> = (0..2)
            .map(|_| {
                let g = g.clone();
                thread::spawn(move || g.park(never))
            })
            .collect();
        thread::sleep(Duration::from_millis(50));
        g.leave();
        for h in hs {
            assert!(h.join().unwrap().is_some());
        }
        assert_eq!(g.lock().parked, 0);
    }

    #[test]
    fn give_up_does_not_block_the_others() {
        // Four live workers: the quitter, two parkers and one that never parks (left by the test at the end).
        let g = gate(4);
        g.start(Instant::now());
        let flag = Arc::new(AtomicBool::new(false));
        let quitter = {
            let (g, flag) = (g.clone(), flag.clone());
            thread::spawn(move || {
                let r = g.park(|| flag.load(Ordering::SeqCst));
                g.leave();
                r
            })
        };
        let others: Vec<_> = (0..2)
            .map(|_| {
                let g = g.clone();
                thread::spawn(move || g.park(never))
            })
            .collect();
        thread::sleep(Duration::from_millis(50));
        flag.store(true, Ordering::SeqCst);
        assert!(quitter.join().unwrap().is_none());
        g.leave();
        for h in others {
            assert!(h.join().unwrap().is_some());
        }
        assert_eq!(g.lock().parked, 0);
    }

    #[test]
    fn verify_detail_suffix() {
        assert_eq!(idle_suffix(None), "");
        assert_eq!(idle_suffix(Some(20.4)), " (load window after 20 ms idle)");
    }
}

#[cfg(test)]
mod pin_tests {
    use super::*;
    use crate::Registry;
    use serde_json::json;
    use workload_api::{Descriptor, IterationResult, Requirements, WorkloadClass, WorkloadFactory};

    /// Counts `prepare` and `run_iteration` calls across all workers.
    struct Mock {
        prepared: Arc<AtomicU32>,
        iterations: Arc<AtomicU32>,
    }

    impl WorkloadFactory for Mock {
        fn descriptor(&self) -> Descriptor {
            Descriptor {
                id: "test.pinmock".into(),
                version: "1.0.0".into(),
                class: WorkloadClass::Cpu,
                name: "pinmock".into(),
                description: "pinmock".into(),
                stresses: Vec::new(),
                params_schema: json!({"type": "object"}),
                default_params: json!({}),
                ops_unit: "ops".into(),
                requirements: Requirements::default(),
                contract_version: workload_api::CONTRACT_VERSION,
            }
        }
        fn create(&self) -> Box<dyn Workload> {
            Box::new(Wl { prepared: self.prepared.clone(), iterations: self.iterations.clone() })
        }
    }

    struct Wl {
        prepared: Arc<AtomicU32>,
        iterations: Arc<AtomicU32>,
    }

    impl Workload for Wl {
        fn prepare(&mut self, _ctx: &WorkerCtx, _p: &Value) -> Result<(), WlError> {
            self.prepared.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
            self.iterations.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(5));
            Ok(IterationResult { ops: 1, bytes: 0, extra: vec![] })
        }
        fn verify(&mut self, _ctx: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
            VerifyOutcome::Pass
        }
    }

    struct Out {
        evs: Vec<RunEvent>,
        sum: RunSummary,
        elapsed: Duration,
        prepared: u32,
        iterations: u32,
    }

    fn run_with(spec: RunSpec, pin: PinFn) -> Out {
        let prepared = Arc::new(AtomicU32::new(0));
        let iterations = Arc::new(AtomicU32::new(0));
        let mut r = Registry::new();
        r.register(Arc::new(Mock { prepared: prepared.clone(), iterations: iterations.clone() })).expect("register");
        let t0 = Instant::now();
        let h = Engine::new(r).start_inner(spec, vec![], vec![], pin).expect("start");
        let mut evs = Vec::new();
        loop {
            let ev = h.events().recv_timeout(Duration::from_secs(10)).expect("timeout waiting for events");
            let fin = matches!(ev, RunEvent::Finished(_));
            evs.push(ev);
            if fin {
                break;
            }
        }
        let elapsed = t0.elapsed();
        let sum = h.join();
        Out {
            evs,
            sum,
            elapsed,
            prepared: prepared.load(Ordering::SeqCst),
            iterations: iterations.load(Ordering::SeqCst),
        }
    }

    type WlErrEv<'a> = (u32, &'a WlError, Option<platform::LogicalProcessor>);

    fn workload_errors(o: &Out) -> Vec<WlErrEv<'_>> {
        o.evs
            .iter()
            .filter_map(|e| match e {
                RunEvent::WorkloadError { worker, error, lp, .. } => Some((*worker, error, *lp)),
                _ => None,
            })
            .collect()
    }

    fn base_spec() -> RunSpec {
        let mut s = RunSpec::new("test.pinmock", Mode::Stress);
        s.duration = Duration::from_secs(30);
        s.stop_on_error = false;
        s.telemetry_interval = Duration::from_millis(50);
        s
    }

    #[test]
    fn initial_pin_failure_fails_run_before_prepare() {
        if platform::cached().topology.logical_count() < 2 {
            eprintln!("skipped: needs at least 2 logical processors");
            return;
        }
        let mut s = base_spec();
        s.threads = 2;
        s.pinning = Pinning::PhysicalFirst;
        s.max_iterations = Some(5);
        let o = run_with(s, Arc::new(|lp| Err(platform::PlatformError::InvalidLp(lp))));
        assert_eq!(o.sum.status, RunStatus::Failed);
        let mut errs = workload_errors(&o);
        errs.sort_by_key(|e| e.0);
        assert_eq!(errs.len(), 2, "{errs:?}");
        for (w, (worker, e, lp)) in errs.iter().enumerate() {
            assert_eq!(*worker, w as u32);
            assert_eq!(e.kind, ErrorKind::Resource);
            assert!(e.message.starts_with(&format!("pin worker {w} to ")), "{}", e.message);
            assert!(e.message.contains("invalid logical processor"), "{}", e.message);
            assert_eq!(*lp, None);
        }
        assert_eq!(o.prepared, 0);
        assert_eq!(o.iterations, 0);
        assert!(o.elapsed < Duration::from_secs(10), "{:?}", o.elapsed);
    }

    #[test]
    fn core_cycle_repin_failure_fails_run() {
        if platform::cached().topology.cores.iter().filter(|c| !c.lps.is_empty()).count() < 2 {
            eprintln!("skipped: needs at least 2 cores");
            return;
        }
        let mut s = base_spec();
        s.threads = 1;
        s.pinning = Pinning::CoreCycle;
        s.cycle_dwell = Duration::from_millis(100);
        let calls = Arc::new(AtomicU32::new(0));
        let c = calls.clone();
        // The first (initial) pin succeeds without pinning anything; every later one fails.
        let pin: PinFn = Arc::new(move |lp| {
            if c.fetch_add(1, Ordering::SeqCst) == 0 { Ok(()) } else { Err(platform::PlatformError::InvalidLp(lp)) }
        });
        let o = run_with(s, pin);
        assert_eq!(o.sum.status, RunStatus::Failed);
        let cycle = o
            .evs
            .iter()
            .find_map(|e| if let RunEvent::Started { cycle, .. } = e { Some(cycle.clone()) } else { None })
            .expect("started");
        let errs = workload_errors(&o);
        assert_eq!(errs.len(), 1, "{errs:?}");
        let (worker, e, lp) = errs[0];
        assert_eq!(worker, 0);
        assert_eq!(e.kind, ErrorKind::Resource);
        assert!(e.message.starts_with("pin worker 0 to "), "{}", e.message);
        assert_eq!(lp, Some(cycle[0]));
        assert!(o.iterations >= 1);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(o.elapsed < Duration::from_secs(10), "{:?}", o.elapsed);
    }
}
