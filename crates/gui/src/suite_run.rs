//! Unattended suite runs for the Run tab: the shared progress state, the cancel plumbing and the driver thread body.
//! The sequencing is `suite::drive_steps` (shared with `stressbench suite run`); every step is a stored run linked to
//! the suite, driven on the suite thread so the UI never blocks on a step.
use crate::controller::{RunOptions, SharedLive, Sources, TelemetryChoice, lock_live, open_sources, pump_events};
use crate::live::{LiveRun, LiveStatus, StoreStatus};
use engine::{AbortLimits, Engine, RunEvent, RunStatus};
use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;
use store::Store;
use suite::{StepCheck, StepDef, StepOutcome, StepRecord, StepRun, SuiteDef, SuiteSummary};
use workload_api::CancelToken;

/// Progress of a suite run, shared between the driver thread and the UI.
pub type SharedSuite = Arc<Mutex<SuiteProgress>>;

/// Locks the suite progress, recovering from poisoning.
pub fn lock_suite(s: &SharedSuite) -> MutexGuard<'_, SuiteProgress> {
    s.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the UI shows of a suite run.
#[derive(Default)]
pub struct SuiteProgress {
    /// Suite name.
    pub name: String,
    /// Stored suite id (None when not stored).
    pub suite_id: Option<i64>,
    /// Number of steps.
    pub planned: u32,
    /// Step being run: (1-based step, title = step name or workload).
    pub current: Option<(u32, String)>,
    /// One record per finished/skipped/not-run step so far, in order.
    pub steps: Vec<StepRecord>,
    /// Step titles, index = step - 1 (from the definition).
    pub titles: Vec<String>,
    /// Pre-flight checks, index = step - 1 (UI shows a Skipped reason for steps without a record yet).
    pub checks: Vec<StepCheck>,
    /// Pre-flight / store / source-difference notes, in order.
    pub notes: Vec<String>,
    /// LiveRun of the current (or last) step.
    pub live: Option<SharedLive>,
    /// Set when the suite ended normally.
    pub summary: Option<SuiteSummary>,
    /// Set when the driver panicked (the suite finished as Failed in the store).
    pub error: Option<String>,
}

// `LiveRun` has no Debug impl, so this one leaves its contents out.
impl std::fmt::Debug for SuiteProgress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SuiteProgress")
            .field("name", &self.name)
            .field("suite_id", &self.suite_id)
            .field("planned", &self.planned)
            .field("current", &self.current)
            .field("steps", &self.steps)
            .field("notes", &self.notes)
            .field("live", &self.live.is_some())
            .field("summary", &self.summary)
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

/// Cancel state shared by the UI and the driver: `press` cancels the current step's token and makes the driver stop
/// after it; `set` installs a step's token and cancels it at once if already pressed; `clear` after the step.
#[derive(Default)]
pub struct SuiteCancel {
    pressed: AtomicBool,
    token: Mutex<Option<CancelToken>>,
}

impl SuiteCancel {
    fn token_guard(&self) -> MutexGuard<'_, Option<CancelToken>> {
        self.token.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Remembers the press and cancels the running step, if any.
    pub fn press(&self) {
        self.pressed.store(true, Ordering::SeqCst);
        if let Some(t) = self.token_guard().as_ref() {
            t.cancel();
        }
    }

    /// Whether `press` was called.
    pub fn is_pressed(&self) -> bool {
        self.pressed.load(Ordering::SeqCst)
    }

    /// Stores the running step's token; a press that already happened cancels it at once (closes the race between
    /// the between-steps check and the engine start).
    pub fn set(&self, t: CancelToken) {
        let mut g = self.token_guard();
        if self.is_pressed() {
            t.cancel();
        }
        *g = Some(t);
    }

    /// Forgets the step's token.
    pub fn clear(&self) {
        *self.token_guard() = None;
    }
}

/// Title of a step in the UI: its name, else its workload id.
pub(crate) fn step_title(step: &StepDef) -> String {
    step.name.clone().unwrap_or_else(|| step.workload.clone())
}

/// Text of a panic payload.
pub(crate) fn panic_text(p: &(dyn Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Everything the driver thread reads (fixed once the suite has started).
pub(crate) struct Driver {
    pub engine: Arc<Engine>,
    pub def: SuiteDef,
    pub checks: Vec<StepCheck>,
    /// Resolved abort limits per step (None for steps that are not runnable).
    pub limits: Vec<Option<AbortLimits>>,
    /// Label override for every run of the suite.
    pub label: Option<String>,
    /// Room temperature entered by the user, recorded in every run's spec.
    pub ambient_c: Option<f64>,
    pub opts: RunOptions,
    /// Telemetry channel ids and hardware-error presence seen by the pre-flight.
    pub pre_ids: Vec<String>,
    pub pre_hw: bool,
    pub suite_id: Option<i64>,
    pub cancel: Arc<SuiteCancel>,
    pub progress: SharedSuite,
}

/// What the driver thread owns and mutates.
pub(crate) struct DriverState {
    /// Sources opened by the pre-flight (with their notes), consumed by the first runnable step.
    pub first: Option<(Sources, Vec<String>)>,
    /// Open only while the suite row exists (no suite row => no step runs are stored).
    pub store: Option<Store>,
}

/// Finishes the stored suite as Failed with the steps known so far (best effort).
pub(crate) fn finish_failed(store: &mut Option<Store>, suite_id: Option<i64>, steps: &[StepRecord], wall_s: f64) {
    if let (Some(s), Some(id)) = (store.as_mut(), suite_id) {
        let summary = SuiteSummary { status: RunStatus::Failed, steps: steps.to_vec(), wall_s };
        if let Ok(json) = serde_json::to_string(&summary) {
            let _ = s.finish_suite(id, RunStatus::Failed, &json);
        }
    }
}

/// The driver thread body: runs the steps in order, finishes the stored suite and fills `progress.summary` (or
/// `progress.error` after a panic, which is not propagated).
pub(crate) fn drive(d: &Driver, st: &mut DriverState) {
    let t0 = Instant::now();
    let mut steps: Vec<StepRecord> = Vec::with_capacity(d.def.steps.len());
    let driven = std::panic::catch_unwind(AssertUnwindSafe(|| {
        suite::drive_steps(&d.def, &d.checks, &|| d.cancel.is_pressed(), &mut steps, |i| {
            let step = &d.def.steps[i];
            let k = u32::try_from(i + 1).unwrap_or(u32::MAX);
            lock_suite(&d.progress).current = Some((k, step_title(step)));
            let r = run_step(d, st, k, i);
            // drive_steps holds `steps` mutably, so this step's record is published from here.
            let mut p = lock_suite(&d.progress);
            p.steps.push(StepRecord { step: k, workload: step.workload.clone(), run_id: r.run_id, outcome: r.outcome.clone() });
            p.current = None;
            r
        });
    }));
    let wall_s = t0.elapsed().as_secs_f64();
    match driven {
        Err(payload) => {
            // The step token is still installed; unwinding drops the RunHandle without cancelling the workload.
            d.cancel.press();
            finish_failed(&mut st.store, d.suite_id, &steps, wall_s);
            let mut p = lock_suite(&d.progress);
            p.steps = steps;
            p.current = None;
            p.error = Some(format!("suite driver panicked: {}", panic_text(&*payload)));
        }
        Ok(()) => {
            let status = suite::rollup(&steps.iter().map(|r| r.outcome.clone()).collect::<Vec<_>>());
            let summary = SuiteSummary { status, steps, wall_s };
            let mut note = None;
            if let (Some(s), Some(id)) = (st.store.as_mut(), d.suite_id) {
                let finished = serde_json::to_string(&summary)
                    .map_err(|e| e.to_string())
                    .and_then(|json| s.finish_suite(id, status, &json).map_err(|e| e.to_string()));
                note = match finished {
                    Ok(true) => None,
                    Ok(false) => Some(format!("suite {id} could not be finished in the store: already finished")),
                    Err(e) => Some(format!("suite {id} could not be finished in the store: {e}")),
                };
            }
            let mut p = lock_suite(&d.progress);
            p.steps = summary.steps.clone();
            p.current = None;
            p.notes.extend(note);
            p.summary = Some(summary);
        }
    }
}

/// Runs step `i` (1-based `k`): sources, engine, event pump with the recorder linked to the suite.
fn run_step(d: &Driver, st: &mut DriverState, k: u32, i: usize) -> StepRun {
    let step = &d.def.steps[i];
    let mut spec = d.def.run_spec(i, d.label.as_deref());
    spec.ambient_c = d.ambient_c;
    if let Some(l) = &d.limits[i] {
        spec.abort = l.clone();
    }
    let start_failed = |e: String| StepRun { outcome: StepOutcome::StartFailed(e), run_id: None };
    let mut step_notes: Vec<String> = Vec::new();
    let sources = match st.first.take() {
        Some((s, notes)) => {
            step_notes = notes;
            s
        }
        None => match open_sources(&d.engine, &spec, &d.opts, &mut step_notes) {
            Ok(s) => {
                let ids = suite::channel_ids(&s.providers);
                let compare = d.opts.telemetry != TelemetryChoice::Synthetic;
                if let Some(diff) = suite::source_diff(&d.pre_ids, d.pre_hw, &ids, !s.hw.is_empty(), compare) {
                    lock_suite(&d.progress)
                        .notes
                        .push(format!("step {k}: telemetry/hardware-error sources differ from pre-flight ({diff})"));
                }
                s
            }
            Err(e) => return start_failed(e),
        },
    };
    let Sources { providers, hw, lp_noted } = sources;
    let handle = match d.engine.start_with(spec, providers, hw) {
        Ok(h) => h,
        Err(e) => return start_failed(e.to_string()),
    };
    d.cancel.set(handle.cancel_token());
    let mut initial = LiveRun::new();
    initial.notes = step_notes;
    initial.lp_noted = lp_noted;
    initial.store = if st.store.is_some() { StoreStatus::Pending } else { StoreStatus::Off };
    let live: SharedLive = Arc::new(Mutex::new(initial));
    lock_suite(&d.progress).live = Some(Arc::clone(&live));
    let rec = st.store.as_mut().zip(d.suite_id).map(|(s, id)| s.recorder_for_suite(id, k));
    let run_id = pump_events(handle.events(), rec, &live);
    let summary = handle.join();
    {
        // The channel closed without Finished (coordinator gone): apply it as the single-run path does.
        let mut g = lock_live(&live);
        if matches!(g.status, LiveStatus::Running) {
            g.apply(&RunEvent::Finished(summary.clone()));
        }
    }
    d.cancel.clear();
    StepRun { outcome: suite::classify(step, &summary), run_id }
}
