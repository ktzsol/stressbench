//! `suite` command: list, show, validate and run suite definitions.

use analysis::units::fmt_score;
use clap::{ArgGroup, Args, Subcommand};
use engine::Engine;
use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use store::NewSuite;
use store::score::{NotScored, RunScore, SuiteScore, SuiteStep, reference_note, suite_composite};
use suite::{
    Loaded, Source, StepCheck, StepOutcome, StepRecord, StepRun, SuiteDef, SuiteSummary, channel_ids, drive_steps,
    source_diff,
};
use workload_api::CancelToken;

/// Subcommands of `suite`.
#[derive(Subcommand)]
pub enum SuiteCmd {
    /// List built-in and user suites.
    List {
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Print a suite as JSON.
    #[command(group = ArgGroup::new("target").required(true).multiple(false).args(["name", "file"]))]
    Show {
        /// Suite name.
        name: Option<String>,
        /// Read the suite from this file instead.
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Check a suite without running it.
    #[command(group = ArgGroup::new("target").required(true).multiple(false).args(["name", "file"]))]
    Validate {
        /// Suite name.
        name: Option<String>,
        /// Read the suite from this file instead.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Load a plugin DLL (absolute path; repeatable).
        #[arg(long = "plugin", value_name = "PATH")]
        plugins: Vec<PathBuf>,
    },
    /// Check every step, then run them in order.
    #[command(group = ArgGroup::new("target").required(true).multiple(false).args(["name", "file"]))]
    Run(SuiteRunArgs),
}

/// Arguments of `suite run`.
#[derive(Args)]
pub struct SuiteRunArgs {
    /// Suite name.
    name: Option<String>,
    /// Read the suite from this file instead.
    #[arg(long)]
    file: Option<PathBuf>,
    /// Load a plugin DLL (absolute path; repeatable).
    #[arg(long = "plugin", value_name = "PATH")]
    plugins: Vec<PathBuf>,
    /// Label for every run (overrides the suite's; up to 64 characters; not '#' followed by digits).
    #[arg(long)]
    label: Option<String>,
    /// Room temperature in °C, to show temperature over ambient.
    #[arg(long, value_name = "°C", allow_negative_numbers = true, value_parser = crate::parse_ambient)]
    ambient: Option<f64>,
    /// Do not store the suite or its runs.
    #[arg(long)]
    no_store: bool,
    #[command(flatten)]
    src: crate::SourceArgs,
    #[command(flatten)]
    pub(crate) abort: crate::AbortArgs,
}

const DEVICE_NOTE: &str = "note: `suite run` checks core ids, pinning and abort channels before its first step; \
                           a missing device (GPU, storage target) is detected when its step starts";

/// Runs `suite`.
pub fn run(cmd: SuiteCmd, db: &Path) -> Result<u8, String> {
    match cmd {
        SuiteCmd::List { json } => {
            let (loaded, notices) = suite::load_all(suite::user_dir().as_deref());
            for n in &notices {
                eprintln!("{n}");
            }
            println!("{}", render_list(&loaded, json));
            Ok(0)
        }
        SuiteCmd::Show { name, file } => {
            let def = resolve(name, file)?;
            println!("{}", def.to_json());
            Ok(0)
        }
        SuiteCmd::Validate { name, file, plugins } => {
            let def = resolve(name, file)?;
            let (reg, _) = crate::registry(&plugins)?;
            let checks = def.validate(&Engine::new(reg));
            let (text, valid) = render_validate(&def, &checks, true);
            println!("{text}");
            if valid {
                Ok(0)
            } else {
                let bad = checks.iter().filter(|c| matches!(c, StepCheck::Invalid(_))).count();
                Err(format!("suite '{}': {bad} invalid step(s)", def.title()))
            }
        }
        SuiteCmd::Run(a) => {
            let slot = Arc::new(CancelSlot::default());
            install_ctrlc(slot.clone());
            run_suite(a, db, &slot)
        }
    }
}

/// Resolve the suite named on the command line: by name (built-ins and the user folder) or from a file. Every
/// notice of the suite scan goes to stderr before the result is reported.
fn resolve(name: Option<String>, file: Option<PathBuf>) -> Result<SuiteDef, String> {
    match (name, file) {
        (_, Some(path)) => suite::load_file(&path).map_err(|e| e.to_string()),
        (Some(name), None) => {
            let (loaded, notices) = suite::load_all(suite::user_dir().as_deref());
            for n in &notices {
                eprintln!("{n}");
            }
            loaded
                .into_iter()
                .find(|l| l.def.name == name)
                .map(|l| l.def)
                .ok_or_else(|| suite::SuiteError::NotFound(name).to_string())
        }
        (None, None) => Err("give a suite name or --file".to_string()),
    }
}

fn source_text(s: &Source) -> String {
    match s {
        Source::Builtin => "built-in".to_string(),
        Source::File(p) => p.display().to_string(),
    }
}

fn estimate_text(def: &SuiteDef) -> String {
    let (d, lower) = def.estimated();
    let rounded = Duration::from_secs((d.as_secs().saturating_add(30) / 60).saturating_mul(60));
    format!("{}{}", if lower { "≥" } else { "" }, humantime::format_duration(rounded))
}

pub(crate) fn render_list(loaded: &[Loaded], json: bool) -> String {
    if json {
        let rows: Vec<serde_json::Value> = loaded
            .iter()
            .map(|l| {
                let (d, lower) = l.def.estimated();
                serde_json::json!({
                    "name": l.def.name,
                    "title": l.def.title(),
                    "description": l.def.description,
                    "steps": l.def.steps.len(),
                    "estimate_s": d.as_secs(),
                    "estimate_is_lower_bound": lower,
                    "source": match &l.source {
                        Source::Builtin => "builtin".to_string(),
                        Source::File(p) => p.display().to_string(),
                    },
                })
            })
            .collect();
        return serde_json::to_string_pretty(&rows).unwrap_or_else(|_| "[]".to_string());
    }
    let rows: Vec<[String; 6]> = loaded
        .iter()
        .map(|l| {
            [
                l.def.name.clone(),
                if l.def.title() == l.def.name { String::new() } else { l.def.title().to_string() },
                l.def.steps.len().to_string(),
                estimate_text(&l.def),
                source_text(&l.source),
                l.def.description.clone(),
            ]
        })
        .collect();
    let mut widths = [0usize; 5];
    for r in &rows {
        for (w, c) in widths.iter_mut().zip(r.iter()) {
            *w = (*w).max(c.chars().count());
        }
    }
    let pad = |s: &str, w: usize| format!("{s}{}", " ".repeat(w.saturating_sub(s.chars().count())));
    rows.iter()
        .map(|r| {
            let cells: Vec<String> = (0..5).map(|i| pad(&r[i], widths[i])).collect();
            format!("{}  {}", cells.join("  "), r[5]).trim_end().to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn render_validate(def: &SuiteDef, checks: &[StepCheck], device_note: bool) -> (String, bool) {
    let mut lines: Vec<String> = Vec::new();
    for (i, (step, check)) in def.steps.iter().zip(checks).enumerate() {
        let verdict = match check {
            StepCheck::Ok => "ok".to_string(),
            StepCheck::Skipped(why) => format!("skipped: {why}"),
            StepCheck::Invalid(why) => format!("INVALID: {why}"),
        };
        lines.push(format!("  {}  {}  {verdict}", i + 1, step.workload));
    }
    if device_note {
        lines.push(DEVICE_NOTE.to_string());
    }
    let invalid = checks.iter().any(|c| matches!(c, StepCheck::Invalid(_)));
    if !invalid {
        let skipped = checks.iter().filter(|c| matches!(c, StepCheck::Skipped(_))).count();
        lines.push(format!("suite '{}': valid ({skipped} skipped)", def.title()));
    }
    (lines.join("\n"), !invalid)
}

/// Ctrl+C state shared between the process-wide handler and the suite loop.
#[derive(Default)]
pub(crate) struct CancelSlot {
    pressed: AtomicBool,
    presses: AtomicU32,
    token: Mutex<Option<CancelToken>>,
}

impl CancelSlot {
    fn token_guard(&self) -> std::sync::MutexGuard<'_, Option<CancelToken>> {
        self.token.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// First press: remember it and cancel the running step. Second and later press: exit at once.
    fn press(&self) {
        if self.presses.fetch_add(1, Ordering::SeqCst) == 0 {
            self.pressed.store(true, Ordering::SeqCst);
            eprintln!("\ncancelling suite... (press Ctrl+C again to exit immediately)");
            if let Some(t) = self.token_guard().as_ref() {
                t.cancel();
            }
        } else {
            std::process::exit(130);
        }
    }

    /// Store the running step's token; a press that already happened cancels it at once (closes the race between the
    /// between-steps check and `start_with`).
    fn set(&self, t: CancelToken) {
        let mut g = self.token_guard();
        if self.pressed.load(Ordering::SeqCst) {
            t.cancel();
        }
        *g = Some(t);
    }

    fn clear(&self) {
        *self.token_guard() = None;
    }

    fn pressed(&self) -> bool {
        self.pressed.load(Ordering::SeqCst)
    }
}

/// Install the one process-wide Ctrl+C handler.
fn install_ctrlc(slot: Arc<CancelSlot>) {
    if let Err(e) = ctrlc::set_handler(move || slot.press()) {
        eprintln!("warning: cannot install Ctrl+C handler: {e}");
    }
}

fn mode_text(m: workload_api::Mode) -> &'static str {
    match m {
        workload_api::Mode::Stress => "stress",
        workload_api::Mode::Bench => "bench",
    }
}

/// Plain-text suite summary for stdout. `step_scores` is aligned with `s.steps` (None: no score was computed).
pub(crate) fn render_summary(
    def: &SuiteDef,
    s: &SuiteSummary,
    suite_id: Option<i64>,
    step_scores: &[Option<RunScore>],
) -> String {
    let wall = humantime::format_duration(Duration::from_secs(s.wall_s.round() as u64));
    let mut lines = vec![format!(
        "suite {}: {} in {wall}{}",
        def.title(),
        suite::status_text(s.status),
        suite_id.map_or(String::new(), |id| format!(" (suite id {id})"))
    )];
    let mut inputs = Vec::with_capacity(s.steps.len());
    for (i, r) in s.steps.iter().enumerate() {
        let title = def
            .steps
            .get((r.step as usize).wrapping_sub(1))
            .map_or(r.workload.as_str(), |d| d.name.as_deref().unwrap_or(&d.workload));
        let run = r.run_id.map_or(String::new(), |id| format!("  run {id}"));
        let score = step_scores.get(i).and_then(Option::as_ref);
        let shown = match score {
            Some(RunScore::NotScored(NotScored::NotABenchmark)) | None => String::new(),
            Some(sc) => format!("  score {}", sc.cell()),
        };
        lines.push(format!("  {:>3}  {:<24} {}{run}{shown}", r.step, title, suite::outcome_text(&r.outcome)));
        inputs.push(SuiteStep {
            name: title,
            workload_id: &r.workload,
            skipped: matches!(r.outcome, StepOutcome::Skipped(_)),
            score,
        });
    }
    lines.push(match suite_composite(&inputs) {
        SuiteScore::Scored { score, steps, caveat_steps } => {
            let unit = if steps == 1 { "step" } else { "steps" };
            let caveats =
                if caveat_steps.is_empty() { String::new() } else { format!("; caveats in: {}", caveat_steps.join(", ")) };
            format!("suite score: {} (geomean of {steps} {unit}{caveats}; {})", fmt_score(score), reference_note())
        }
        SuiteScore::NotScored(why) => {
            // Step lines that show scores need the note; the composite line carries it exactly once.
            if step_scores.iter().flatten().any(|sc| matches!(sc, RunScore::Scored { .. })) {
                format!("suite score: — ({why}); {}", reference_note())
            } else {
                format!("suite score: — ({why})")
            }
        }
    });
    if step_scores.iter().flatten().any(|sc| !sc.caveats().is_empty()) {
        lines.push(store::score::CAVEAT_LEGEND.to_string());
    }
    lines.join("\n")
}

type Sources = (Vec<Box<dyn telemetry::TelemetryProvider>>, Vec<Box<dyn telemetry::hwerr::HwErrorSource>>);

/// The label of every run of a suite under the shared label rule: the `--label` override when given (checked as `run`
/// does), else the suite file's own label; blank = no label.
pub(crate) fn effective_label(
    over: Option<&str>,
    suite_label: Option<&str>,
    suite: &str,
) -> Result<Option<String>, String> {
    match over {
        Some(_) => crate::checked_label(over),
        None => suite_label
            .map(store::normalize_label)
            .transpose()
            .map(Option::flatten)
            .map_err(|e| format!("invalid label in suite {suite}: {e}")),
    }
}

/// `suite run`; `slot` is the Ctrl+C state (tests pass a fresh one and never install the handler).
pub(crate) fn run_suite(a: SuiteRunArgs, db: &Path, slot: &CancelSlot) -> Result<u8, String> {
    let def = resolve(a.name.clone(), a.file.clone())?;
    let label = effective_label(a.label.as_deref(), def.label.as_deref(), &def.title())?;
    let engine = Engine::new(crate::registry(&a.plugins)?.0);
    let overlay = a.abort.overlay()?;
    let n = def.steps.len();

    // Pre-flight: every step against this machine. Sources are opened for the first runnable step and reused by it.
    let mut checks = def.preflight(&engine, overlay.as_ref());
    let mut first: Option<Sources> = None;
    if let Some(j) = checks.iter().position(|c| *c == StepCheck::Ok) {
        let spec0 = def.run_spec(j, None);
        let providers = crate::open_telemetry(&a.src, spec0.seed, crate::resolve_threads(spec0.threads), false)?;
        let hw = crate::open_hw(&a.src, false)?;
        first = Some((providers, hw));
    }
    let (channels, pre_ids, pre_hw) = match &first {
        Some((providers, hw)) => {
            (providers.iter().flat_map(|p| p.channels()).collect::<Vec<_>>(), channel_ids(providers), !hw.is_empty())
        }
        None => (Vec::new(), Vec::new(), false),
    };
    let mut limits: Vec<Option<engine::AbortLimits>> = vec![None; n];
    for i in 0..n {
        if checks[i] != StepCheck::Ok {
            continue;
        }
        match def.effective_abort_detail(i, overlay.as_ref()).resolve(&channels, pre_hw) {
            Ok((l, warns)) => {
                limits[i] = Some(l);
                for w in warns {
                    eprintln!("step {}: warning: {w}", i + 1);
                }
            }
            Err(m) => checks[i] = StepCheck::Invalid(format!("abort limits: {m}")),
        }
    }
    let bad = checks.iter().filter(|c| matches!(c, StepCheck::Invalid(_))).count();
    if bad > 0 {
        let (text, _) = render_validate(&def, &checks, false);
        println!("{text}");
        return Err(format!("suite '{}': {bad} invalid step(s)", def.title()));
    }
    eprintln!("suite {}: {n} step(s), estimated {}", def.title(), estimate_text(&def));
    if slot.pressed() {
        eprintln!("suite cancelled before its first step");
        return Ok(130);
    }

    // Store: a suite row first; without it no run of the suite is stored.
    let mut store = if a.no_store {
        None
    } else {
        match crate::open_store(db) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("warning: store disabled: {e}");
                None
            }
        }
    };
    let suite_id = match store.as_mut() {
        Some(s) => {
            let new = NewSuite {
                uuid: uuid::Uuid::new_v4().to_string(),
                name: def.name.clone(),
                label: label.clone(),
                definition_json: def.to_json(),
                planned_steps: u32::try_from(n).unwrap_or(u32::MAX),
            };
            match s.begin_suite(&new) {
                Ok(id) => Some(id),
                Err(e) => {
                    eprintln!("warning: store disabled: {e}");
                    None
                }
            }
        }
        None => None,
    };
    if suite_id.is_none() {
        store = None;
    }

    let t0 = Instant::now();
    let mut steps: Vec<StepRecord> = Vec::with_capacity(n);
    let mut step_scores: BTreeMap<u32, RunScore> = BTreeMap::new();
    let synthetic = !a.src.no_telemetry && matches!(a.src.telemetry, crate::TelemetryArg::Synthetic);
    let driven = std::panic::catch_unwind(AssertUnwindSafe(|| {
        drive_steps(&def, &checks, &|| slot.pressed(), &mut steps, |i| {
            let step = &def.steps[i];
            let k = u32::try_from(i + 1).unwrap_or(u32::MAX);
            let mut spec = def.run_spec(i, None);
            spec.label = label.clone();
            spec.ambient_c = a.ambient;
            spec.abort = limits[i].clone().expect("checked Ok");
            eprintln!(
                "\n== step {k}/{n}: {} ({}, {}) ==",
                step.name.as_deref().unwrap_or(&step.workload),
                step.workload,
                mode_text(step.mode)
            );
            let start_failed = |e: String| {
                eprintln!("step {k}: cannot start: {e}");
                StepRun { outcome: StepOutcome::StartFailed(e), run_id: None }
            };
            let (providers, hw) = match first.take() {
                Some(s) => s,
                None => {
                    let threads = crate::resolve_threads(spec.threads);
                    let providers = match crate::open_telemetry(&a.src, spec.seed, threads, true) {
                        Ok(p) => p,
                        Err(e) => return start_failed(e),
                    };
                    let hw = match crate::open_hw(&a.src, true) {
                        Ok(h) => h,
                        Err(e) => return start_failed(e),
                    };
                    let now_ids = channel_ids(&providers);
                    if let Some(d) = source_diff(&pre_ids, pre_hw, &now_ids, !hw.is_empty(), !synthetic) {
                        eprintln!("step {k}: warning: sensor/hardware-error sources differ from pre-flight ({d})");
                    }
                    (providers, hw)
                }
            };
            let handle = match engine.start_with(spec, providers, hw) {
                Ok(h) => h,
                Err(e) => return start_failed(e.to_string()),
            };
            slot.set(handle.cancel_token());
            let rec = match (store.as_mut(), suite_id) {
                (Some(s), Some(id)) => Some(s.recorder_for_suite(id, k)),
                _ => None,
            };
            let (summary, run_id, mut ui) = crate::drive_run(handle, rec);
            slot.clear();
            ui.score_note = false;
            crate::print_run_end(&ui, &summary, run_id, &step.workload, db);
            if let Some(sc) = ui.score(&summary) {
                step_scores.insert(k, sc);
            }
            let outcome = suite::classify(step, &summary);
            if let StepOutcome::Skipped(m) = &outcome {
                eprintln!("step {k}: skipped ({m})");
            }
            StepRun { outcome, run_id }
        });
    }));
    if let Err(p) = driven {
        if let (Some(s), Some(id)) = (store.as_mut(), suite_id) {
            let wall_s = t0.elapsed().as_secs_f64();
            let summary = SuiteSummary { status: engine::RunStatus::Failed, steps: steps.clone(), wall_s };
            if let Ok(json) = serde_json::to_string(&summary) {
                let _ = s.finish_suite(id, engine::RunStatus::Failed, &json);
            }
        }
        std::panic::resume_unwind(p);
    }

    let status = suite::rollup(&steps.iter().map(|r| r.outcome.clone()).collect::<Vec<_>>());
    let summary = SuiteSummary { status, steps, wall_s: t0.elapsed().as_secs_f64() };
    if let (Some(s), Some(id)) = (store.as_mut(), suite_id) {
        let finished = serde_json::to_string(&summary)
            .map_err(|e| e.to_string())
            .and_then(|json| s.finish_suite(id, status, &json).map_err(|e| e.to_string()));
        match finished {
            Ok(true) => {}
            Ok(false) => eprintln!("warning: suite {id} could not be finished in the store: already finished"),
            Err(e) => eprintln!("warning: suite {id} could not be finished in the store: {e}"),
        }
    }
    let scores: Vec<Option<RunScore>> = summary.steps.iter().map(|r| step_scores.get(&r.step).cloned()).collect();
    println!("{}", render_summary(&def, &summary, suite_id, &scores));
    Ok(crate::exit_code(status))
}

#[cfg(test)]
mod tests {
    use super::{
        CancelSlot, StepRun, SuiteCmd, drive_steps, render_list, render_summary, render_validate, run_suite,
        source_diff,
    };
    use store::score::{NotScored, RunScore, reference_note};
    use engine::{Engine, Registry};
    use std::cell::{Cell, RefCell};
    use std::path::{Path, PathBuf};
    use std::time::Duration;
    use suite::{Loaded, Source, StepCheck, StepOutcome, StepRecord, SuiteDef, SuiteSummary};

    fn builtin_loaded() -> Vec<Loaded> {
        suite::builtin().into_iter().map(|def| Loaded { def, source: Source::Builtin }).collect()
    }

    fn engine() -> Engine {
        let mut r = Registry::new();
        let all = workloads_cpu::factories()
            .into_iter()
            .chain(workloads_mem::factories())
            .chain(workloads_gpu::factories())
            .chain(workloads_storage::factories())
            .chain(workloads_sys::factories());
        for f in all {
            r.register(f).expect("register");
        }
        Engine::new(r)
    }

    fn sys_combined_spec(threads: u32) -> engine::RunSpec {
        let mut spec = engine::RunSpec::new("sys.power", workload_api::Mode::Stress);
        spec.params = serde_json::json!({
            "gpu_workload": "none",
            "mem_threads": 1,
            "mem_params": {"size_mib": 1, "pages": "normal"},
            "cpu_params": {"size_log2": 8, "rounds": 1}
        });
        spec.threads = threads;
        spec.duration = Duration::from_secs(1);
        spec.max_iterations = Some(3);
        spec.telemetry_interval = Duration::from_millis(50);
        spec
    }

    /// Drains a run's events until Finished (bounded wait) and joins it.
    fn drain(h: engine::RunHandle) -> (Vec<engine::RunEvent>, engine::RunSummary) {
        let mut evs = Vec::new();
        loop {
            let ev = h.events().recv_timeout(Duration::from_secs(20)).expect("timeout waiting for run events");
            let fin = matches!(ev, engine::RunEvent::Finished(_));
            evs.push(ev);
            if fin {
                break;
            }
        }
        (evs, h.join())
    }

    #[test]
    fn sys_combined_runs_through_engine() {
        use engine::{RunEvent, RunStatus};
        let e = engine();

        let (evs, sum) = drain(e.start(sys_combined_spec(3), vec![]).expect("start"));
        assert_eq!(sum.status, RunStatus::Completed, "{:?}", sum.failure);
        let mut workers: Vec<u32> = evs
            .iter()
            .filter_map(|ev| if let RunEvent::Iteration(r) = ev { Some(r.worker) } else { None })
            .collect();
        workers.sort_unstable();
        workers.dedup();
        assert_eq!(workers, [0, 1, 2]);
        let infos: Vec<(u32, &serde_json::Value)> = evs
            .iter()
            .filter_map(|ev| if let RunEvent::WorkloadInfo { worker, info, .. } = ev { Some((*worker, info)) } else { None })
            .collect();
        assert_eq!(infos.len(), 1, "{infos:?}");
        assert_eq!(infos[0].0, 0);
        let roles = infos[0].1["roles"].as_array().expect("roles[]");
        assert_eq!(roles.len(), 2);
        assert_eq!(
            (roles[0]["role"].as_str(), roles[0]["first_worker"].as_u64(), roles[0]["workers"].as_u64()),
            (Some("mem"), Some(0), Some(1))
        );
        assert_eq!(
            (roles[1]["role"].as_str(), roles[1]["first_worker"].as_u64(), roles[1]["workers"].as_u64()),
            (Some("cpu"), Some(1), Some(2))
        );
        let fft_version = workloads_cpu::factories()
            .iter()
            .map(|f| f.descriptor())
            .find(|d| d.id == "cpu.heat")
            .expect("cpu.heat descriptor")
            .version;
        assert_eq!(roles[1]["workload"].as_str(), Some("cpu.heat"));
        assert_eq!(roles[1]["version"].as_str(), Some(fft_version.as_str()));

        // The per-role throughput computed from the stored iterations adds up to the engine's run total.
        let mut store = store::Store::open_in_memory().expect("store");
        let mut rec = store.recorder();
        let mut run_id = None;
        for ev in &evs {
            if let Some(id) = rec.record(ev).expect("record") {
                run_id = Some(id);
            }
        }
        rec.finish().expect("finish");
        let run_id = run_id.expect("run id");
        let rt = store.role_throughput(run_id).expect("role_throughput").expect("roles");
        assert_eq!(rt.iter().map(|r| r.role.as_str()).collect::<Vec<_>>(), ["mem", "cpu"]);
        let stored = store.summary(run_id).expect("summary").expect("stored summary");
        assert_eq!(stored.repeats.len(), sum.repeats.len());
        for (i, rs) in stored.repeats.iter().enumerate() {
            let total: f64 = rt.iter().map(|r| r.repeats[i].ops_per_sec).sum();
            assert!(
                (total - rs.ops_per_sec).abs() <= 1e-6 * rs.ops_per_sec.max(1.0),
                "repeat {}: role sum {total} vs summary {}",
                rs.repeat,
                rs.ops_per_sec
            );
        }

        // One worker cannot host a memory role plus a CPU role.
        let (evs, sum) = drain(e.start(sys_combined_spec(1), vec![]).expect("start"));
        assert_eq!(sum.status, RunStatus::Failed);
        let msg = evs
            .iter()
            .find_map(|ev| if let RunEvent::WorkloadError { error, .. } = ev { Some(error.message.clone()) } else { None })
            .expect("a workload error");
        assert!(msg.contains("sys.power needs at least"), "{msg}");

        // Sub-params are validated against the chosen sub-workload's schema.
        let mut bad = sys_combined_spec(3);
        bad.params["cpu_params"] = serde_json::json!({"rounds": 0});
        assert!(e.validate(&bad).is_err());
        assert!(e.validate(&sys_combined_spec(3)).is_ok());
    }

    /// Needs a Vulkan GPU; run with `cargo test -p cli sys_combined_live_gpu -- --ignored --test-threads=1`.
    #[test]
    #[ignore]
    fn sys_combined_live_gpu() {
        use engine::{RunEvent, RunStatus};
        let e = engine();
        let mut spec = engine::RunSpec::new("sys.power", workload_api::Mode::Stress);
        spec.params = serde_json::json!({
            "gpu_workload": "gpu.heat",
            "mem_threads": 1,
            "mem_params": {"size_mib": 16, "pages": "normal"},
            "cpu_params": {"size_log2": 8, "rounds": 1}
        });
        spec.threads = 3;
        spec.duration = Duration::from_secs(2);
        spec.telemetry_interval = Duration::from_millis(50);
        let (evs, sum) = drain(e.start(spec, vec![]).expect("start"));
        assert_eq!(sum.status, RunStatus::Completed, "{:?}", sum.failure);
        let mut counts = [0u64; 3];
        for ev in &evs {
            if let RunEvent::Iteration(r) = ev {
                counts[r.worker as usize] += 1;
            }
        }
        eprintln!("iterations per worker: {counts:?}");
        assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
        let infos: Vec<(u32, &serde_json::Value)> = evs
            .iter()
            .filter_map(|ev| if let RunEvent::WorkloadInfo { worker, info, .. } = ev { Some((*worker, info)) } else { None })
            .collect();
        assert_eq!(infos.len(), 1, "{infos:?}");
        assert_eq!(infos[0].0, 0);
        let roles = infos[0].1["roles"].as_array().expect("roles[]");
        assert_eq!(roles.len(), 3);
        for (i, (role, first, n)) in [("gpu", 0, 1), ("mem", 1, 1), ("cpu", 2, 1)].into_iter().enumerate() {
            assert_eq!(
                (roles[i]["role"].as_str(), roles[i]["first_worker"].as_u64(), roles[i]["workers"].as_u64()),
                (Some(role), Some(first), Some(n))
            );
        }
        assert_eq!(roles[0]["workload"].as_str(), Some("gpu.heat"));
    }

    #[test]
    fn list_shows_builtins() {
        let loaded = builtin_loaded();
        let text = render_list(&loaded, false);
        for n in ["quick-check", "overnight-soak", "baseline", "transition-check", "thermal-soak"] {
            assert!(text.contains(n), "{text}");
        }
        assert_eq!(text.lines().count(), 5);
        assert!(text.contains("built-in"));
        let first = text.lines().next().expect("row");
        assert_eq!(first.split_whitespace().take(3).collect::<Vec<_>>(), ["quick-check", "Quick", "4"], "{first}");
        let baseline = text.lines().nth(2).expect("row");
        assert!(!baseline.contains("baseline  baseline"), "{baseline}");
        let v: serde_json::Value = serde_json::from_str(&render_list(&loaded, true)).expect("json");
        let rows = v.as_array().expect("array");
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0]["name"], "quick-check");
        assert_eq!(rows[0]["title"], "Quick");
        assert_eq!(rows[2]["title"], "baseline");
        assert_eq!(rows[0]["source"], "builtin");
        assert_eq!(rows[0]["steps"], 4);
        assert_eq!(rows[0]["estimate_s"], 15 * 60);
        assert_eq!(rows[0]["estimate_is_lower_bound"], false);
    }

    #[test]
    fn show_round_trips() {
        for def in suite::builtin() {
            assert_eq!(SuiteDef::from_json(&def.to_json(), "show").expect("parse"), def);
        }
    }

    #[test]
    fn validate_valid_and_invalid() {
        let e = engine();
        let def = suite::builtin().remove(0);
        let (text, valid) = render_validate(&def, &def.validate(&e), true);
        assert!(valid, "{text}");
        assert!(text.contains("  1  cpu.heat  ok"), "{text}");
        assert!(text.contains("is detected when its step starts"), "{text}");
        assert!(text.ends_with("suite 'Quick': valid (0 skipped)"), "{text}");

        let bad = SuiteDef::from_json(
            r#"{"name": "bad", "steps": [{"workload": "nope.nothing"}, {"workload": "nope.nothing", "optional": true}]}"#,
            "t",
        )
        .expect("parse");
        let checks = bad.validate(&e);
        let (text, valid) = render_validate(&bad, &checks, true);
        assert!(!valid);
        assert!(text.contains("  1  nope.nothing  INVALID: "), "{text}");
        assert!(text.contains("  2  nope.nothing  skipped: "), "{text}");
        assert!(text.contains("is detected when its step starts"));
        assert!(!text.contains("valid ("));
        assert!(matches!(checks[0], StepCheck::Invalid(_)));
        let (text, _) = render_validate(&bad, &checks, false);
        assert!(!text.contains("note:"), "{text}");
    }

    fn def4(on_failure: &str) -> SuiteDef {
        let text = format!(
            r#"{{"name": "t", "on_failure": "{on_failure}", "steps": [
                {{"workload": "cpu.a"}}, {{"workload": "cpu.b"}}, {{"workload": "cpu.c"}}]}}"#
        );
        SuiteDef::from_json(&text, "t").expect("parse")
    }

    /// Run `drive_steps` with a fake step runner returning `outcomes[i]`; returns the records and the called indices.
    fn drive(
        def: &SuiteDef,
        checks: &[StepCheck],
        outcomes: &[StepOutcome],
        cancelled: &dyn Fn() -> bool,
    ) -> (Vec<StepRecord>, Vec<usize>) {
        let called = RefCell::new(Vec::new());
        let mut out = Vec::new();
        drive_steps(def, checks, cancelled, &mut out, |i| {
            called.borrow_mut().push(i);
            StepRun { outcome: outcomes[i].clone(), run_id: Some(100 + i as i64) }
        });
        assert_eq!(out.len(), def.steps.len());
        (out, called.into_inner())
    }

    fn kinds(r: &[StepRecord]) -> Vec<StepOutcome> {
        r.iter().map(|x| x.outcome.clone()).collect()
    }

    fn all_ok(n: usize) -> Vec<StepCheck> {
        vec![StepCheck::Ok; n]
    }

    #[test]
    fn drive_all_completed() {
        let def = def4("stop");
        let done = [StepOutcome::Completed, StepOutcome::Completed, StepOutcome::Completed];
        let (out, called) = drive(&def, &all_ok(3), &done, &|| false);
        assert_eq!(kinds(&out), done);
        assert_eq!(called, [0, 1, 2]);
        assert_eq!(out[1].run_id, Some(101));
        assert_eq!((out[2].step, out[2].workload.as_str()), (3, "cpu.c"));
    }

    #[test]
    fn drive_failure_follows_on_failure() {
        let outcomes = [StepOutcome::Completed, StepOutcome::Failed, StepOutcome::Completed];
        let (out, called) = drive(&def4("stop"), &all_ok(3), &outcomes, &|| false);
        assert_eq!(kinds(&out), [StepOutcome::Completed, StepOutcome::Failed, StepOutcome::NotRun]);
        assert_eq!(called, [0, 1]);
        assert_eq!(out[2].run_id, None);
        let (out, called) = drive(&def4("continue"), &all_ok(3), &outcomes, &|| false);
        assert_eq!(kinds(&out), outcomes);
        assert_eq!(called, [0, 1, 2]);
    }

    #[test]
    fn drive_abort_always_stops() {
        let outcomes = [StepOutcome::Aborted, StepOutcome::Completed, StepOutcome::Completed];
        let (out, called) = drive(&def4("continue"), &all_ok(3), &outcomes, &|| false);
        assert_eq!(kinds(&out), [StepOutcome::Aborted, StepOutcome::NotRun, StepOutcome::NotRun]);
        assert_eq!(called, [0]);
    }

    #[test]
    fn drive_skipped_step_is_not_run_and_does_not_stop() {
        let mut checks = all_ok(3);
        checks[1] = StepCheck::Skipped("x".into());
        let done = [StepOutcome::Completed, StepOutcome::Completed, StepOutcome::Completed];
        let (out, called) = drive(&def4("stop"), &checks, &done, &|| false);
        assert_eq!(kinds(&out), [StepOutcome::Completed, StepOutcome::Skipped("x".into()), StepOutcome::Completed]);
        assert_eq!(called, [0, 2]);
        assert_eq!(out[1].run_id, None);
    }

    #[test]
    fn drive_cancel_between_steps() {
        let def = def4("continue");
        let ran = Cell::new(0);
        let done = [StepOutcome::Completed, StepOutcome::Completed, StepOutcome::Completed];
        let called = RefCell::new(Vec::new());
        let mut out = Vec::new();
        drive_steps(&def, &all_ok(3), &|| ran.get() >= 1, &mut out, |i| {
            ran.set(ran.get() + 1);
            called.borrow_mut().push(i);
            StepRun { outcome: done[i].clone(), run_id: Some(7) }
        });
        assert_eq!(kinds(&out), [StepOutcome::Completed, StepOutcome::Cancelled, StepOutcome::NotRun]);
        assert_eq!(out[1].run_id, None);
        assert_eq!(called.into_inner(), [0]);
    }

    #[test]
    fn drive_start_failure_continues_only_with_continue() {
        let outcomes = [StepOutcome::StartFailed("no".into()), StepOutcome::Completed, StepOutcome::Completed];
        let (out, called) = drive(&def4("continue"), &all_ok(3), &outcomes, &|| false);
        assert_eq!(kinds(&out), outcomes);
        assert_eq!(called, [0, 1, 2]);
        let (out, _) = drive(&def4("stop"), &all_ok(3), &outcomes, &|| false);
        assert_eq!(kinds(&out)[1..], [StepOutcome::NotRun, StepOutcome::NotRun]);
    }

    #[test]
    fn summary_text_is_exact() {
        let def = SuiteDef::from_json(
            r#"{"name": "demo", "steps": [{"name": "CPU FFT", "workload": "cpu.heat"}, {"workload": "gpu.compute"},
                {"workload": "mem.stability"}]}"#,
            "t",
        )
        .expect("parse");
        let mut s = SuiteSummary {
            status: engine::RunStatus::Failed,
            wall_s: 125.4,
            steps: vec![
                StepRecord { step: 1, workload: "cpu.heat".into(), run_id: Some(12), outcome: StepOutcome::Completed },
                StepRecord {
                    step: 2,
                    workload: "gpu.compute".into(),
                    run_id: None,
                    outcome: StepOutcome::Skipped("no gpu".into()),
                },
                StepRecord { step: 3, workload: "mem.stability".into(), run_id: None, outcome: StepOutcome::NotRun },
            ],
        };
        let scored = RunScore::Scored { score: 12_345.6, repeat_scores: vec![12_345.6], ci95_half: None, caveats: Vec::new() };
        let scores = [Some(scored), None, Some(RunScore::NotScored(NotScored::NotABenchmark))];
        let expected = format!(
            "suite demo: failed in 2m 5s (suite id 4)\n\
             \x20   1  CPU FFT                  completed  run 12  score 12,346\n\
             \x20   2  gpu.compute              skipped: no gpu\n\
             \x20   3  mem.stability            not_run\n\
             suite score: 12,346 (geomean of 1 step; {})",
            reference_note()
        );
        assert_eq!(render_summary(&def, &s, Some(4), &scores), expected);
        s.status = engine::RunStatus::CompletedWithErrors;
        assert!(render_summary(&def, &s, None, &[]).starts_with("suite demo: completed_with_errors in 2m 5s\n"));
        let quick = suite::builtin().remove(0);
        assert!(render_summary(&quick, &s, None, &[]).starts_with("suite Quick: completed_with_errors"));
        // A scoreless benchmark step blocks the composite and says which one.
        let text = render_summary(&def, &s, None, &[None, None, None]);
        assert!(text.ends_with("suite score: — (CPU FFT: no result)"), "{text}");
        assert!(!text.contains("  score "), "{text}");
        // A scored step line plus a blocked composite: the reference note appears once, on the composite line.
        s.steps[1].outcome = StepOutcome::Completed;
        let scored = RunScore::Scored { score: 1.0, repeat_scores: vec![1.0], ci95_half: None, caveats: Vec::new() };
        let text = render_summary(&def, &s, None, &[Some(scored), None, None]);
        assert!(text.contains("suite score: —"), "{text}");
        assert_eq!(text.matches(&reference_note()).count(), 1, "{text}");
        assert!(!text.contains(store::score::CAVEAT_LEGEND), "{text}");
    }

    #[test]
    fn caveated_steps_are_scored_starred_and_named() {
        let def =
            SuiteDef::from_json(r#"{"name": "demo", "steps": [{"name": "CPU FFT", "workload": "cpu.heat"}]}"#, "t")
                .expect("parse");
        let s = SuiteSummary {
            status: engine::RunStatus::Completed,
            wall_s: 1.0,
            steps: vec![StepRecord { step: 1, workload: "cpu.heat".into(), run_id: Some(1), outcome: StepOutcome::Completed }],
        };
        let marked = RunScore::Scored {
            score: 9_000.0,
            repeat_scores: vec![9_000.0],
            ci95_half: None,
            caveats: vec![store::score::Caveat::Errors],
        };
        let text = render_summary(&def, &s, None, &[Some(marked)]);
        assert!(text.contains("score 9,000 *"), "{text}");
        assert!(text.contains("suite score: 9,000 (geomean of 1 step; caveats in: CPU FFT;"), "{text}");
        assert_eq!(text.matches(store::score::CAVEAT_LEGEND).count(), 1, "{text}");
    }

    #[test]
    fn source_diff_reports_changes() {
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(source_diff(&ids(&["a", "b"]), true, &ids(&["a", "b"]), true, true), None);
        let d = source_diff(&ids(&["a", "b"]), true, &ids(&["a", "c", "d"]), false, true).expect("diff");
        assert_eq!(d, "1 telemetry channel(s) missing, 2 telemetry channel(s) added, hardware error sources on -> off");
        assert_eq!(source_diff(&ids(&["a"]), false, &ids(&["z"]), false, false), None);
    }

    #[test]
    fn cancel_slot_cancels_a_late_token() {
        let slot = CancelSlot::default();
        assert!(!slot.pressed());
        let early = workload_api::CancelToken::new();
        slot.set(early.clone());
        slot.press();
        assert!(slot.pressed());
        assert!(early.is_cancelled());
        let late = workload_api::CancelToken::new();
        slot.set(late.clone());
        assert!(late.is_cancelled());
        slot.clear();
    }

    fn temp_path(ext: &str) -> PathBuf {
        std::env::temp_dir().join(format!("sb-suite-run-{}.{ext}", uuid::Uuid::new_v4()))
    }

    fn remove_db(db: &Path) {
        for suffix in ["", "-wal", "-shm"] {
            let mut p = db.as_os_str().to_owned();
            p.push(suffix);
            let _ = std::fs::remove_file(PathBuf::from(p));
        }
    }

    fn parse_run(args: &[&str]) -> super::SuiteRunArgs {
        let mut v = vec!["stressbench", "suite", "run"];
        v.extend_from_slice(args);
        match <crate::Cli as clap::Parser>::try_parse_from(v).map(|c| c.cmd) {
            Ok(crate::Cmd::Suite(SuiteCmd::Run(a))) => a,
            _ => panic!("not a suite run: {args:?}"),
        }
    }

    const RUN_SUITE: &str = r#"{"name": "it", "steps": [
        {"workload": "cpu.clock", "params": {"method": "mix"}, "duration": "1s", "threads": 1},
        {"workload": "cpu.clock", "params": {"method": "mix"}, "duration": "1s", "threads": 1},
        {"workload": "cpu.no-such-workload", "optional": true}]}"#;

    #[test]
    fn run_suite_stores_suite_and_runs() {
        let (file, db) = (temp_path("json"), temp_path("db"));
        std::fs::write(&file, RUN_SUITE).expect("write suite");
        let file_s = file.to_str().expect("utf8");
        let a = parse_run(&[
            "--file", file_s, "--telemetry", "none", "--hw-errors", "none", "--label", "t", "--ambient", "21.5",
        ]);
        let res = run_suite(a, &db, &CancelSlot::default());
        let _ = std::fs::remove_file(&file);
        assert_eq!(res, Ok(0));
        let store = store::Store::open(&db).expect("open store");
        let suites = store.list_suites(10).expect("list");
        assert_eq!(suites.len(), 1);
        let row = &suites[0];
        assert_eq!(row.status.as_deref(), Some("completed"));
        assert!(row.finished_at.is_some());
        assert_eq!(row.planned_steps, 3);
        assert_eq!(row.label.as_deref(), Some("t"));
        let runs = store.suite_runs(row.id).expect("suite runs");
        assert_eq!(runs.iter().map(|(step, _)| *step).collect::<Vec<_>>(), [1, 2]);
        let summary: SuiteSummary = serde_json::from_str(row.summary_json.as_deref().expect("summary")).expect("json");
        assert_eq!(summary.status, engine::RunStatus::Completed);
        let outcomes = kinds(&summary.steps);
        assert_eq!(outcomes[..2], [StepOutcome::Completed, StepOutcome::Completed]);
        assert!(matches!(outcomes[2], StepOutcome::Skipped(_)), "{outcomes:?}");
        assert_eq!(summary.steps[0].run_id, Some(runs[0].1.id));
        // --ambient reaches every step's stored spec.
        for (_, run) in &runs {
            let spec = store.get_run(run.id).expect("run").spec_json;
            assert!(spec.contains("\"ambient_c\":21.5"), "{spec}");
        }
        drop(store);
        remove_db(&db);
    }

    #[test]
    fn suite_run_ambient_flag_parses() {
        assert_eq!(parse_run(&["X"]).ambient, None);
        assert_eq!(parse_run(&["X", "--ambient", "-5"]).ambient, Some(-5.0));
        assert_eq!(parse_run(&["X", "--ambient", "22.5"]).ambient, Some(22.5));
        let bad = <crate::Cli as clap::Parser>::try_parse_from(["stressbench", "suite", "run", "X", "--ambient", "61"]);
        assert!(bad.is_err());
    }

    #[test]
    fn run_suite_refuses_unsatisfiable_abort_limits() {
        let (file, db) = (temp_path("json"), temp_path("db"));
        std::fs::write(&file, RUN_SUITE).expect("write suite");
        let file_s = file.to_str().expect("utf8");
        let a = parse_run(&["--file", file_s, "--abort-temp", "90", "--telemetry", "none", "--hw-errors", "none"]);
        let res = run_suite(a, &db, &CancelSlot::default());
        let _ = std::fs::remove_file(&file);
        let err = res.expect_err("pre-flight must fail");
        assert!(err.contains("invalid step"), "{err}");
        if db.exists() {
            let store = store::Store::open(&db).expect("open store");
            assert!(store.list_suites(10).expect("list").is_empty());
            drop(store);
        }
        remove_db(&db);
    }
}
