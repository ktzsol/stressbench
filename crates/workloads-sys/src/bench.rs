//! The four fixed benchmarks (`bench.cpu`, `bench.memory`, `bench.gpu`, `bench.storage`) as built-in workloads.
//!
//! One generic composite runs a `BenchDef` (the table in `analysis::bench`): per repeat every engine worker walks the
//! parts in order, and each part is run exactly as a standalone run of its sub-workload would be (prepare, timed
//! iterations, verify, teardown), one part alive at a time per worker. The workers start every part together and
//! measure it for the same window; the engine attributes only the iterations delegated to a sub-workload to the part
//! (`Workload::part`), so preparation, waiting, verification and teardown never count toward a part's throughput.
use super::{config_err, merge, prefixed};
use analysis::bench::{BENCHMARKS, BenchDef, BenchPart, PART_SECS, PartThreads, family_prefix};
use serde_json::{Map, Value, json};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

/// Longest a single `run_iteration` call waits for the other workers to be ready.
const WAIT_CALL: Duration = Duration::from_millis(100);
/// Sleep granularity while waiting.
const WAIT_SLICE: Duration = Duration::from_millis(5);
/// Longest sleep of an idle worker per `run_iteration` call during a part it does not take part in.
const IDLE_CALL: Duration = Duration::from_millis(250);
/// Sleep granularity of an idle worker (cancel latency).
const IDLE_SLICE: Duration = Duration::from_millis(10);

type Candidates = Vec<Arc<dyn WorkloadFactory>>;

/// The four benchmarks, in table order; `bench.storage` is left out where the storage family has no workloads.
pub fn bench_factories() -> Vec<Arc<dyn WorkloadFactory>> {
    let mut candidates: Candidates = Vec::new();
    candidates.extend(workloads_cpu::factories());
    candidates.extend(workloads_mem::factories());
    candidates.extend(workloads_gpu::factories());
    candidates.extend(workloads_storage::factories());
    let ids: Vec<String> = candidates.iter().map(|f| f.descriptor().id).collect();
    BENCHMARKS
        .iter()
        .filter(|d| ids.iter().any(|id| id.starts_with(family_prefix(d.id))))
        .map(|d| Arc::new(BenchFactory::new(d, candidates.clone(), Duration::from_secs(PART_SECS))) as Arc<dyn WorkloadFactory>)
        .collect()
}

/// Factory of one benchmark.
pub struct BenchFactory {
    inner: Arc<Inner>,
    descriptor: Descriptor,
}

/// What every worker instance of a benchmark shares.
struct Inner {
    def: &'static BenchDef,
    candidates: Candidates,
    /// Measured window of one part.
    window: Duration,
    /// Lookup of the first GPU's Direct3D 12 index (`first_gpu_index`; a stub in tests).
    first_gpu: fn() -> Option<i64>,
    /// The synchronisation state of the repeat being prepared.
    current: Mutex<Option<Arc<Shared>>>,
}

impl BenchFactory {
    /// A benchmark over `candidates` (the sub-workload factories it may pick from) with a measured window of `window`
    /// per part (`PART_SECS` for the built-in benchmarks, shorter in tests).
    pub fn new(def: &'static BenchDef, candidates: Candidates, window: Duration) -> Self {
        Self::with_first_gpu(def, candidates, window, first_gpu_index)
    }

    /// `new` with the lookup of the first GPU's Direct3D 12 index replaced (a benchmark that forwards "device" runs
    /// every part on that GPU when the device is -1), so tests need no GPU.
    fn with_first_gpu(
        def: &'static BenchDef,
        candidates: Candidates,
        window: Duration,
        first_gpu: fn() -> Option<i64>,
    ) -> Self {
        let descriptor = build_descriptor(def, &candidates);
        Self { inner: Arc::new(Inner { def, candidates, window, first_gpu, current: Mutex::new(None) }), descriptor }
    }
}

impl WorkloadFactory for BenchFactory {
    fn descriptor(&self) -> Descriptor {
        self.descriptor.clone()
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Bench {
            inner: Arc::clone(&self.inner),
            worker_index: 0,
            shared: None,
            plan: Vec::new(),
            info: None,
            k: 0,
            phase: Phase::Enter,
            sub: None,
            start: None,
            part_key: None,
            pending: None,
            skipped: Vec::new(),
            ctx: None,
        })
    }
}

fn class_of(def: &BenchDef) -> WorkloadClass {
    match family_prefix(def.id) {
        "mem." => WorkloadClass::Memory,
        "gpu." => WorkloadClass::Gpu,
        "storage." => WorkloadClass::Storage,
        _ => WorkloadClass::Cpu,
    }
}

fn find<'a>(candidates: &'a [Arc<dyn WorkloadFactory>], id: &str) -> Option<(&'a Arc<dyn WorkloadFactory>, Descriptor)> {
    candidates.iter().map(|f| (f, f.descriptor())).find(|(_, d)| d.id == id)
}

fn build_descriptor(def: &'static BenchDef, candidates: &[Arc<dyn WorkloadFactory>]) -> Descriptor {
    let mut stresses: Vec<String> = Vec::new();
    let mut req = Requirements::default();
    let mut features: Vec<String> = Vec::new();
    let mut forwarded: Option<Value> = None;
    let mut forwarded_default: Option<Value> = None;
    for p in def.parts {
        let Some((_, d)) = find(candidates, p.workload_id) else { continue };
        for s in &d.stresses {
            if !stresses.contains(s) {
                stresses.push(s.clone());
            }
        }
        req.needs_admin |= d.requirements.needs_admin;
        req.needs_pawnio |= d.requirements.needs_pawnio;
        features.extend(d.requirements.cpu_features.iter().cloned());
        if let Some(name) = def.forward_param
            && forwarded.is_none()
            && let Some(entry) = d.params_schema.pointer(&format!("/properties/{name}"))
        {
            forwarded = Some(entry.clone());
            forwarded_default = d.default_params.get(name).cloned();
        }
    }
    features.sort();
    features.dedup();
    req.cpu_features = features;

    let mut properties = Map::new();
    let mut defaults = Map::new();
    let mut order: Vec<Value> = Vec::new();
    if let (Some(name), Some(entry)) = (def.forward_param, forwarded) {
        properties.insert(name.into(), entry);
        defaults.insert(name.into(), forwarded_default.unwrap_or(Value::Null));
        order.push(json!(name));
    }
    Descriptor {
        id: def.id.into(),
        version: def.version.into(),
        class: class_of(def),
        name: def.name.into(),
        description: def.description.into(),
        stresses,
        params_schema: json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "x-order": order,
            "properties": properties,
        }),
        default_params: Value::Object(defaults),
        ops_unit: "mixed".into(),
        requirements: req,
        contract_version: CONTRACT_VERSION,
    }
}

/// One part with its sub-workload resolved.
struct PartPlan {
    part: &'static BenchPart,
    factory: Arc<dyn WorkloadFactory>,
    version: String,
    params: Value,
    /// `[<part key> <sub id>] ` prefix of messages coming from the sub-workload.
    tag: String,
}

/// The `device` every part of a benchmark runs on: an explicit device is kept, -1 (the first GPU) becomes the
/// Direct3D 12 index of that GPU (`first`; None when there is no hardware adapter, which keeps -1 so the parts report
/// Unsupported). One GPU for the whole benchmark: no part can pick another adapter by its own "first usable" rule.
fn forward_device(requested: i64, first: Option<i64>) -> i64 {
    if requested == -1 { first.unwrap_or(-1) } else { requested }
}

/// The Direct3D 12 index of the first GPU in Windows high-performance order, if the machine has a hardware adapter.
fn first_gpu_index() -> Option<i64> {
    workloads_gpu::device_info(-1)?.get("d3d12_index")?.as_i64()
}

fn resolve(
    def: &'static BenchDef,
    candidates: &[Arc<dyn WorkloadFactory>],
    params: &Value,
    first_gpu: &dyn Fn() -> Option<i64>,
) -> Result<Vec<PartPlan>, WlError> {
    let Some(user) = params.as_object() else { return Err(config_err("parameters must be an object")) };
    for k in user.keys() {
        if def.forward_param != Some(k.as_str()) {
            return Err(config_err(match def.forward_param {
                Some(f) => format!("{} takes only the parameter {f}, not {k}", def.id),
                None => format!("{} takes no parameters, not {k}", def.id),
            }));
        }
    }
    let mut plan = Vec::with_capacity(def.parts.len());
    for p in def.parts {
        let tag = format!("[{} {}] ", p.key, p.workload_id);
        let (factory, d) = find(candidates, p.workload_id)
            .ok_or_else(|| config_err(format!("{tag}workload {} does not exist", p.workload_id)))?;
        if d.version != p.version {
            return Err(config_err(format!(
                "{tag}{} is at version {}, the benchmark was defined with {}",
                p.workload_id, d.version, p.version
            )));
        }
        let over: Value = serde_json::from_str(p.params_json)
            .map_err(|e| WlError::new(ErrorKind::Internal, format!("{tag}params_json: {e}")))?;
        let mut merged = merge(&d.default_params, &over);
        if let (Some(name), Some(v)) = (def.forward_param, def.forward_param.and_then(|n| user.get(n))) {
            merged[name] = v.clone();
        }
        plan.push(PartPlan { part: p, factory: Arc::clone(factory), version: d.version, params: merged, tag });
    }
    if def.forward_param == Some("device") {
        let requested = plan.first().and_then(|p| p.params.get("device")).and_then(Value::as_i64);
        if let Some(requested) = requested {
            let device = forward_device(requested, if requested == -1 { first_gpu() } else { None });
            for p in &mut plan {
                p.params["device"] = json!(device);
            }
        }
    }
    Ok(plan)
}

/// Synchronisation state shared by the workers of one repeat.
struct Shared {
    workers: u32,
    claimed: Mutex<Vec<bool>>,
    parts: Vec<PartSync>,
    /// The first failure of any worker: (kind, message with the part prefix).
    failed: Mutex<Option<(ErrorKind, String)>>,
}

struct PartSync {
    ready: AtomicU32,
    /// Set by any worker whose sub-workload `prepare` failed with `ErrorKind::Unsupported`; read once every worker is
    /// ready (the flag is stored before the worker counts itself ready).
    unsupported: AtomicBool,
    start: OnceLock<Instant>,
}

impl Shared {
    fn new(workers: u32, parts: usize) -> Self {
        Self {
            workers,
            claimed: Mutex::new(vec![false; workers as usize]),
            parts: (0..parts)
                .map(|_| PartSync {
                    ready: AtomicU32::new(0),
                    unsupported: AtomicBool::new(false),
                    start: OnceLock::new(),
                })
                .collect(),
            failed: Mutex::new(None),
        }
    }

    fn failure(&self) -> Option<(ErrorKind, String)> {
        self.failed.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn fail(&self, e: &WlError) {
        let mut f = self.failed.lock().unwrap_or_else(|e| e.into_inner());
        if f.is_none() {
            *f = Some((e.kind, e.message.clone()));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Enter,
    Wait,
    Measure,
    Leave,
    Done,
}

/// The sub-workload this worker runs for the current part.
struct Sub {
    w: Box<dyn Workload>,
    ctx: WorkerCtx,
}

/// One instance per engine worker.
struct Bench {
    inner: Arc<Inner>,
    worker_index: u32,
    shared: Option<Arc<Shared>>,
    plan: Vec<PartPlan>,
    /// The stressed device as a `gpu.*` workload's `describe()` reports it, resolved in `prepare` (benchmarks that run
    /// on a GPU).
    info: Option<Value>,
    /// Index of the current part.
    k: usize,
    phase: Phase,
    sub: Option<Sub>,
    /// Common start of the current part, once published.
    start: Option<Instant>,
    /// Part of the most recent `run_iteration` call.
    part_key: Option<&'static str>,
    /// A verification failure found when a part ended, waiting for the next `verify`.
    pending: Option<(u64, String)>,
    /// Keys of the parts skipped as unsupported in this repeat.
    skipped: Vec<String>,
    ctx: Option<WorkerCtx>,
}

fn empty() -> IterationResult {
    IterationResult::default()
}

impl Bench {
    fn shared(&self) -> Result<&Arc<Shared>, WlError> {
        self.shared.as_ref().ok_or_else(|| WlError::new(ErrorKind::Internal, "benchmark: run_iteration before a successful prepare"))
    }

    /// Records `e` as the failure of the repeat (waking every worker still waiting) and returns it.
    fn fail(&self, e: WlError) -> WlError {
        if let Some(s) = &self.shared {
            s.fail(&e);
        }
        e
    }

    /// Records that this worker is panicking as the failure of the repeat: peers waiting for this worker in `wait()`
    /// would otherwise loop until the repeat's time cap.
    fn note_panic(&self) {
        let tag = self.plan.get(self.k).map_or("", |p| p.tag.as_str());
        self.fail(WlError::new(ErrorKind::Internal, format!("{tag}a worker panicked")));
    }

    fn cancelled(&self) -> bool {
        self.ctx.as_ref().is_some_and(|c| c.cancel.is_cancelled())
    }

    /// Starts part `k`: creates and prepares this worker's sub-workload, or idles through a `Single` part.
    fn enter(&mut self) -> Result<IterationResult, WlError> {
        let shared = Arc::clone(self.shared()?);
        let k = self.k;
        let Some(ctx) = self.ctx.clone() else {
            return Err(WlError::new(ErrorKind::Internal, "benchmark: no worker context"));
        };
        let p = &self.plan[k];
        let idle = p.part.threads == PartThreads::Single && ctx.worker_index != 0;
        if !idle {
            let sub_ctx = match p.part.threads {
                PartThreads::All => ctx.clone(),
                PartThreads::Single => WorkerCtx { worker_index: 0, worker_count: 1, seed: ctx.seed, cancel: ctx.cancel.clone() },
            };
            let mut w = p.factory.create();
            match w.prepare(&sub_ctx, &p.params) {
                Ok(()) => self.sub = Some(Sub { w, ctx: sub_ctx }),
                // The hardware cannot run the part (no ray tracing, say): the part is skipped by every worker once all
                // are ready, and the run goes on with the next one.
                Err(e) if e.kind == ErrorKind::Unsupported => {
                    w.teardown();
                    shared.parts[k].unsupported.store(true, Ordering::SeqCst);
                }
                Err(e) => {
                    w.teardown();
                    let e = prefixed(&p.tag, e);
                    return Err(self.fail(e));
                }
            }
        }
        shared.parts[k].ready.fetch_add(1, Ordering::SeqCst);
        self.start = None;
        self.phase = Phase::Wait;
        Ok(empty())
    }

    /// Waits (at most `WAIT_CALL`) until every worker is ready for part `k`.
    fn wait(&mut self) -> Result<IterationResult, WlError> {
        let shared = Arc::clone(self.shared()?);
        let k = self.k;
        let until = Instant::now() + WAIT_CALL;
        loop {
            if let Some((kind, msg)) = shared.failure() {
                return Err(WlError::new(kind, msg));
            }
            if self.cancelled() {
                self.phase = Phase::Done;
                return Ok(empty());
            }
            if shared.parts[k].ready.load(Ordering::SeqCst) >= shared.workers {
                if shared.parts[k].unsupported.load(Ordering::SeqCst) {
                    return Ok(self.skip());
                }
                self.start = Some(*shared.parts[k].start.get_or_init(Instant::now));
                self.phase = Phase::Measure;
                return Ok(empty());
            }
            let now = Instant::now();
            if now >= until {
                return Ok(empty());
            }
            std::thread::sleep(WAIT_SLICE.min(until - now));
        }
    }

    /// Skips the current part (the hardware does not support it): tears this worker's sub-workload down without
    /// measuring, notes the part and moves on. No window opens and no time is attributed to the part.
    fn skip(&mut self) -> IterationResult {
        self.teardown();
        self.skipped.push(self.plan[self.k].part.key.to_string());
        self.advance();
        empty()
    }

    /// Moves to the next part, or to `Done` after the last.
    fn advance(&mut self) {
        self.k += 1;
        self.phase = if self.k < self.plan.len() { Phase::Enter } else { Phase::Done };
    }

    /// One iteration of the active sub-workload while the part's window is open; otherwise idles or ends the part.
    fn measure(&mut self) -> Result<IterationResult, WlError> {
        let Some(start) = self.start else {
            return Err(self.fail(WlError::new(ErrorKind::Internal, "benchmark: measuring without a start time")));
        };
        let end = start + self.inner.window;
        let now = Instant::now();
        if now >= end {
            self.phase = Phase::Leave;
            return Ok(empty());
        }
        let key = self.plan[self.k].part.key;
        match self.sub.as_mut() {
            Some(s) => match s.w.run_iteration(&s.ctx) {
                Ok(r) => {
                    self.part_key = Some(key);
                    Ok(r)
                }
                Err(e) => {
                    let e = prefixed(&self.plan[self.k].tag, e);
                    Err(self.fail(e))
                }
            },
            None => {
                let until = now + IDLE_CALL.min(end - now);
                while !self.cancelled() {
                    let left = until.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break;
                    }
                    std::thread::sleep(left.min(IDLE_SLICE));
                }
                Ok(empty())
            }
        }
    }

    /// Ends the part: the sub-workload's end-of-part verification (kept pending), teardown, next part or done.
    fn leave(&mut self) -> Result<IterationResult, WlError> {
        if let Some(mut s) = self.sub.take() {
            if let VerifyOutcome::Fail { errors, detail } = s.w.verify(&s.ctx, VerifyLevel::Full) {
                let detail = format!("{}{detail}", self.plan[self.k].tag);
                self.pending = Some(match self.pending.take() {
                    Some((n, d)) => (n.saturating_add(errors), format!("{d}; {detail}")),
                    None => (errors, detail),
                });
            }
            s.w.teardown();
        }
        self.advance();
        Ok(empty())
    }
}

impl Workload for Bench {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        self.teardown();
        self.shared = None;
        self.plan.clear();
        self.info = None;
        self.k = 0;
        self.phase = Phase::Enter;
        self.start = None;
        self.part_key = None;
        self.pending = None;
        self.skipped.clear();
        self.worker_index = ctx.worker_index;
        self.ctx = Some(ctx.clone());
        if ctx.worker_index >= ctx.worker_count {
            return Err(config_err(format!(
                "worker index {} is outside the {} workers of the run",
                ctx.worker_index, ctx.worker_count
            )));
        }
        let def = self.inner.def;
        // Claim this worker's slot first: a worker that fails below still leaves the slot used, so a later repeat or
        // run never picks up this repeat's state.
        let shared = {
            let mut cur = self.inner.current.lock().unwrap_or_else(|e| e.into_inner());
            let reuse = cur.as_ref().filter(|s| s.workers == ctx.worker_count).and_then(|s| {
                let mut c = s.claimed.lock().unwrap_or_else(|e| e.into_inner());
                let slot = c.get_mut(ctx.worker_index as usize)?;
                if *slot {
                    None
                } else {
                    *slot = true;
                    Some(Arc::clone(s))
                }
            });
            match reuse {
                Some(s) => s,
                None => {
                    let s = Arc::new(Shared::new(ctx.worker_count, def.parts.len()));
                    if let Some(slot) = s.claimed.lock().unwrap_or_else(|e| e.into_inner()).get_mut(ctx.worker_index as usize) {
                        *slot = true;
                    }
                    *cur = Some(Arc::clone(&s));
                    s
                }
            }
        };
        self.shared = Some(shared);
        self.plan = resolve(def, &self.inner.candidates, params, &self.inner.first_gpu)?;
        // A part whose working set cannot fit must fail the benchmark before the first part runs, not minutes into it.
        for p in &self.plan {
            let workers = match p.part.threads {
                PartThreads::All => ctx.worker_count,
                PartThreads::Single => 1,
            };
            if let Err(e) = p.factory.preflight(&p.params, workers) {
                let msg = e.message.strip_suffix('.').unwrap_or(&e.message);
                return Err(WlError::new(
                    e.kind,
                    format!("{}{msg}. The benchmark's settings are fixed and cannot be lowered.", p.tag),
                ));
            }
        }
        if ctx.worker_index == 0 && def.parts.iter().any(|p| p.workload_id.starts_with("gpu.")) {
            // The plan carries the one GPU every part runs on: the recorded identity is the GPU that ran.
            let device = self.plan.iter().find_map(|p| p.params.get("device").and_then(Value::as_i64)).unwrap_or(-1);
            self.info = workloads_gpu::device_info(device);
        }
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        self.part_key = None;
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match self.phase {
            Phase::Enter => self.enter(),
            Phase::Wait => self.wait(),
            Phase::Measure => self.measure(),
            Phase::Leave => self.leave(),
            Phase::Done => Ok(empty()),
        }));
        match ran {
            Ok(r) => r,
            Err(payload) => {
                self.note_panic();
                std::panic::resume_unwind(payload)
            }
        }
    }

    fn verify(&mut self, _ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
        if let Some((errors, detail)) = self.pending.take() {
            return VerifyOutcome::Fail { errors, detail };
        }
        if self.phase != Phase::Measure {
            return VerifyOutcome::Pass;
        }
        let tag = &self.plan[self.k].tag;
        let Some(s) = self.sub.as_mut() else { return VerifyOutcome::Pass };
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.w.verify(&s.ctx, level)));
        match ran {
            Ok(VerifyOutcome::Fail { errors, detail }) => VerifyOutcome::Fail { errors, detail: format!("{tag}{detail}") },
            Ok(pass) => pass,
            Err(payload) => {
                self.note_panic();
                std::panic::resume_unwind(payload)
            }
        }
    }

    fn teardown(&mut self) {
        if let Some(mut s) = self.sub.take() {
            s.w.teardown();
        }
    }

    fn describe(&self) -> Option<Value> {
        if self.worker_index != 0 || self.plan.is_empty() {
            return None;
        }
        let parts: Vec<Value> = self
            .plan
            .iter()
            .map(|p| json!({"key": p.part.key, "workload": p.part.workload_id, "version": p.version, "params": p.params}))
            .collect();
        Some(json!({"parts": parts, "info": self.info.clone().unwrap_or(Value::Null)}))
    }

    fn part(&self) -> Option<&str> {
        self.part_key
    }

    fn finished(&self) -> bool {
        self.phase == Phase::Done
    }

    fn skipped_parts(&self) -> Vec<String> {
        self.skipped.clone()
    }

    fn unfinished_parts(&self) -> Vec<String> {
        let name = |i: usize| self.plan[i].part.name.to_string();
        let k = self.k;
        if self.phase == Phase::Done || k >= self.plan.len() {
            return Vec::new();
        }
        match self.phase {
            // Part k was not measured (yet): it and every later part is missing.
            Phase::Enter | Phase::Wait => (k..self.plan.len()).map(name).collect(),
            // Part k was being measured: its score covers a shortened window.
            Phase::Measure => {
                let cut = format!("{} (cut short)", self.plan[k].part.name);
                std::iter::once(cut).chain((k + 1..self.plan.len()).map(name)).collect()
            }
            // The window of part k was measured in full.
            Phase::Leave => (k + 1..self.plan.len()).map(name).collect(),
            Phase::Done => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests;
