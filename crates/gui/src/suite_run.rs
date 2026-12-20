//! Unattended suite runs for the Stress page: the shared progress state, the cancel plumbing and the driver thread
//! body. The sequencing is `suite::drive_steps` (shared with `stressbench suite run`); every step is a stored run
//! linked to the suite, driven on the suite thread so the UI never blocks on a step.
use crate::controller::{
    RunOptions, SharedLive, Sources, StartFailure, TelemetryChoice, lock_live, open_sources, open_store, pump_events,
};
use crate::live::{LiveRun, LiveStatus, StoreStatus};
use engine::{AbortLimits, Engine, RunEvent, RunStatus};
use std::any::Any;
use std::collections::BTreeMap;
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
    /// Score of each step that ran to a summary, keyed by 1-based step (`StepRecord.step`).
    pub step_scores: BTreeMap<u32, store::score::RunScore>,
    /// Some only for a Stress page cycle (a suite the page built from a hardware part's workloads).
    pub cycle: Option<CycleInfo>,
    /// Why a step stopped or was skipped, keyed by 1-based step (the run's own text, without a cycle's workload tag).
    pub step_messages: BTreeMap<u32, String>,
}

/// What a cycle's progress shows besides the suite's own: the part and the plan's shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CycleInfo {
    /// Display label of the part, e.g. "GPU".
    pub part: String,
    /// Workloads per cycle.
    pub workloads: u32,
    /// Number of cycles.
    pub count: u32,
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
            .field("step_scores", &self.step_scores)
            .field("cycle", &self.cycle)
            .field("step_messages", &self.step_messages)
            .finish_non_exhaustive()
    }
}

/// Suite composite once the suite has ended normally (`p.summary` is Some); None otherwise.
pub(crate) fn suite_score(p: &SuiteProgress) -> Option<store::score::SuiteScore> {
    p.summary.as_ref()?;
    let steps: Vec<store::score::SuiteStep<'_>> = (1..=p.planned)
        .map(|k| {
            let rec = p.steps.iter().find(|r| r.step == k);
            store::score::SuiteStep {
                name: p.titles.get(k as usize - 1).map_or("", String::as_str),
                workload_id: rec.map_or("", |r| r.workload.as_str()),
                skipped: rec.is_some_and(|r| matches!(r.outcome, StepOutcome::Skipped(_))),
                score: p.step_scores.get(&k),
            }
        })
        .collect();
    Some(store::score::suite_composite(&steps))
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
    /// True only for a Stress page cycle: every step stops on its first error and a stop on error is a failure, the
    /// run's end text names the workload, and a workload skipped as unsupported is not tried again.
    pub cycle: bool,
}

/// What the driver thread owns and mutates.
pub(crate) struct DriverState {
    /// Sources opened by the pre-flight (with their notes), consumed by the first runnable step.
    pub first: Option<(Sources, Vec<String>)>,
    /// Open only while the suite row exists (no suite row => no step runs are stored).
    pub store: Option<Store>,
}

/// Opens a suite on the driver thread, before its first step: the first runnable step's sources, the abort limits
/// of every runnable step and the store with its suite row (without the row no run of the suite is stored). Fills
/// `d.limits`, `d.pre_ids`, `d.pre_hw`, `d.suite_id` and the progress notes and suite id; the returned state holds the
/// opened sources and store for `drive`. `overlay` is merged over each step's abort limits. An explicit-choice source
/// failure or an unresolvable abort limit is an `Error` (the same text the blocking start returns); a stop that comes
/// before the suite row is written is `Cancelled` and leaves no row.
pub(crate) fn open_suite(d: &mut Driver, overlay: Option<&suite::AbortDef>) -> Result<DriverState, StartFailure> {
    let n = d.def.steps.len();
    let planned = u32::try_from(n).unwrap_or(u32::MAX);
    // Sources are opened once for the first runnable step and reused by it.
    let mut notes: Vec<String> = Vec::new();
    let first = match d.checks.iter().position(|c| *c == StepCheck::Ok) {
        Some(j) => Some(
            open_sources(&d.engine, &d.def.run_spec(j, None), &d.opts, &mut notes).map_err(StartFailure::Error)?,
        ),
        None => None,
    };
    let first_notes = notes.clone();
    let (channels, pre_ids, pre_hw) = match &first {
        Some(s) => (
            s.providers.iter().flat_map(|p| p.channels()).collect::<Vec<_>>(),
            suite::channel_ids(&s.providers),
            !s.hw.is_empty(),
        ),
        None => (Vec::new(), Vec::new(), false),
    };
    let mut limits: Vec<Option<AbortLimits>> = vec![None; n];
    let mut bad: Vec<String> = Vec::new();
    let mut cycle_warns: Vec<String> = Vec::new();
    for (i, slot) in limits.iter_mut().enumerate() {
        if d.checks[i] != StepCheck::Ok {
            continue;
        }
        match d.def.effective_abort_detail(i, overlay).resolve(&channels, pre_hw) {
            Ok((l, warns)) => {
                *slot = Some(l);
                if d.cycle {
                    // Every step of a cycle has the same limits: each distinct warning once, in first-seen order.
                    for w in warns {
                        if !cycle_warns.contains(&w) {
                            cycle_warns.push(w);
                        }
                    }
                } else {
                    notes.extend(warns.into_iter().map(|w| format!("Step {}: {w}", i + 1)));
                }
            }
            Err(m) if d.cycle => {
                let line = format!("Abort limits: {m}");
                if !bad.contains(&line) {
                    bad.push(line);
                }
            }
            Err(m) => bad.push(format!("Step {} ({}): abort limits: {m}", i + 1, step_title(&d.def.steps[i]))),
        }
    }
    notes.extend(cycle_warns);
    if !bad.is_empty() {
        return Err(StartFailure::Error(bad.join("\n")));
    }
    if d.cancel.is_pressed() {
        return Err(StartFailure::Cancelled);
    }

    // Store: a suite row first; without it no run of the suite is stored.
    let mut store = d.opts.store_path.as_deref().and_then(|path| open_store(path, &mut notes));
    let suite_id = match store.as_mut() {
        Some(s) => {
            let new = store::NewSuite {
                uuid: uuid::Uuid::new_v4().to_string(),
                name: d.def.name.clone(),
                label: d.label.clone().or_else(|| d.def.label.clone()),
                definition_json: d.def.to_json(),
                planned_steps: planned,
            };
            match s.begin_suite(&new) {
                Ok(id) => Some(id),
                Err(e) => {
                    notes.push(format!("store disabled: {e}"));
                    None
                }
            }
        }
        None => None,
    };
    if suite_id.is_none() {
        store = None;
    }

    d.limits = limits;
    d.pre_ids = pre_ids;
    d.pre_hw = pre_hw;
    d.suite_id = suite_id;
    {
        let mut p = lock_suite(&d.progress);
        p.suite_id = suite_id;
        p.notes = notes;
    }
    Ok(DriverState { first: first.map(|s| (s, first_notes)), store })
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
            p.error = Some(format!("Suite stopped by an internal error: {}", panic_text(&*payload)));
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
                    Ok(false) => Some(format!("Suite {id} could not be saved as finished: already finished")),
                    Err(e) => Some(format!("Suite {id} could not be saved as finished: {e}")),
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

/// Why a run ended the way it did, in the run's own words (None for a clean finish or a cancel): the workload failure,
/// the abort reason, or the count of verify and hardware errors.
fn step_message(summary: &engine::RunSummary) -> Option<String> {
    if matches!(summary.status, RunStatus::Completed | RunStatus::Cancelled) {
        return None;
    }
    if let Some(f) = &summary.failure {
        return Some(crate::live::failure_label(f));
    }
    if let Some(a) = &summary.abort {
        return Some(format!("Aborted: {}", a.detail));
    }
    (summary.status == RunStatus::CompletedWithErrors)
        .then(|| format!("Completed with errors ({} errors)", summary.errors.saturating_add(summary.hw_errors)))
}

/// Runs step `i` (1-based `k`): sources, engine, event pump with the recorder linked to the suite. A cycle step tries
/// a workload that an earlier step found unsupported no more, stops its run on the first error as a failure and has
/// the workload's name put in front of the failure and abort text it stores.
fn run_step(d: &Driver, st: &mut DriverState, k: u32, i: usize) -> StepRun {
    let step = &d.def.steps[i];
    if d.cycle {
        // Own statement: the guard is gone before the message is stored under a second lock.
        let earlier = lock_suite(&d.progress).steps.iter().find_map(|r| match &r.outcome {
            StepOutcome::Skipped(m) if r.workload == step.workload => Some(m.clone()),
            _ => None,
        });
        if let Some(msg) = earlier {
            lock_suite(&d.progress).step_messages.insert(k, msg.clone());
            return StepRun { outcome: StepOutcome::Skipped(msg), run_id: None };
        }
    }
    let mut spec = d.def.run_spec(i, d.label.as_deref());
    spec.ambient_c = d.ambient_c;
    if let Some(l) = &d.limits[i] {
        spec.abort = l.clone();
    }
    if d.cycle {
        spec.stop_on_error = true;
        spec.error_stop_fails = true;
    }
    let start_failed = |e: String| {
        lock_suite(&d.progress).step_messages.insert(k, e.clone());
        StepRun { outcome: StepOutcome::StartFailed(e), run_id: None }
    };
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
                        .push(format!("Step {k}: sensors differ from the pre-start check ({diff})"));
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
    let tag = d.cycle.then(|| step_title(step));
    let run_id = pump_events(handle.events(), rec, &live, tag.as_deref());
    let summary = handle.join();
    {
        // The channel closed without Finished (coordinator gone): apply it as the single-run path does.
        let mut g = lock_live(&live);
        if matches!(g.status, LiveStatus::Running) {
            let mut shown = summary.clone();
            if let Some(t) = &tag {
                crate::cycle::tag_summary(&mut shown, t);
            }
            g.apply(&RunEvent::Finished(shown));
        }
    }
    let score = lock_live(&live).score();
    {
        let mut p = lock_suite(&d.progress);
        if let Some(s) = score {
            p.step_scores.insert(k, s);
        }
        // The untagged summary: the page names the workload itself.
        if let Some(m) = step_message(&summary) {
            p.step_messages.insert(k, m);
        }
    }
    d.cancel.clear();
    StepRun { outcome: suite::classify(step, &summary), run_id }
}

#[cfg(test)]
mod tests {
    use super::*;
    use store::score::{RunScore, SuiteScore};

    fn scored(v: f64) -> RunScore {
        RunScore::Scored { score: v, repeat_scores: vec![v], ci95_half: None, caveats: Vec::new() }
    }

    fn rec(step: u32, workload: &str, outcome: StepOutcome) -> StepRecord {
        StepRecord { step, workload: workload.into(), run_id: None, outcome }
    }

    fn progress(with_summary: bool) -> SuiteProgress {
        let steps = vec![
            rec(1, "cpu.heat", StepOutcome::Completed),
            rec(2, "cpu.matmul", StepOutcome::Completed),
            rec(3, "gpu.fft", StepOutcome::Skipped("x".into())),
        ];
        let summary = SuiteSummary { status: RunStatus::Completed, steps: steps.clone(), wall_s: 1.0 };
        SuiteProgress {
            planned: 3,
            titles: vec!["a".into(), "b".into(), "c".into()],
            steps,
            summary: with_summary.then_some(summary),
            step_scores: BTreeMap::from([(1, scored(10_000.0)), (2, scored(40_000.0))]),
            ..SuiteProgress::default()
        }
    }

    #[test]
    fn composite_is_geomean_of_scored_steps() {
        let Some(SuiteScore::Scored { score, steps, caveat_steps }) = suite_score(&progress(true)) else {
            panic!("not scored")
        };
        assert_eq!(steps, 2);
        assert!((score - 20_000.0).abs() < 1e-6, "{score}");
        assert!(caveat_steps.is_empty());
    }

    #[test]
    fn caveated_step_is_included_and_named() {
        let mut p = progress(true);
        p.step_scores.insert(
            2,
            RunScore::Scored {
                score: 40_000.0,
                repeat_scores: vec![40_000.0],
                ci95_half: None,
                caveats: vec![store::score::Caveat::Unfinished],
            },
        );
        let Some(SuiteScore::Scored { steps, caveat_steps, .. }) = suite_score(&p) else { panic!("not scored") };
        assert_eq!(steps, 2);
        assert_eq!(caveat_steps, vec!["b".to_string()]);
    }

    #[test]
    fn no_composite_before_the_suite_ends() {
        assert!(suite_score(&progress(false)).is_none());
    }

    #[test]
    fn step_without_score_blocks_the_composite() {
        let mut p = progress(true);
        p.step_scores.remove(&2);
        let Some(SuiteScore::NotScored(why)) = suite_score(&p) else { panic!("scored") };
        assert!(why.contains("no result"), "{why}");
    }
}
