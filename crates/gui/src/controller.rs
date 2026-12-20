//! Run controller: owns the engine and the run handle, and drains events on a pump thread
//! so the UI never has to (a minimized window cannot let the unbounded channel grow). A suite runs on its own driver
//! thread (see `suite_run`) that drives one run per step through the same helpers.
use crate::live::{LiveRun, LiveStatus, StoreStatus};
use crate::cycle::CyclePlan;
use crate::suite_run::{
    CycleInfo, Driver, SharedSuite, SuiteCancel, SuiteProgress, lock_suite, panic_text, step_title,
};
use engine::{Engine, Registry, RunEvent, RunHandle, RunSpec};
use crossbeam_channel::Receiver;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use store::{Recorder, Store};
use telemetry::TelemetryProvider;
use telemetry::amd_zen::resolve_module_dir;
use telemetry::hwerr::HwErrorSource;
use telemetry::hwerr::mca::McaPoller;
use telemetry::hwerr::whea::WheaSource;
use telemetry::nvml::{NvmlOpenError, NvmlProvider};
use telemetry::synthetic::SyntheticProvider;
use workload_api::Descriptor;

/// Telemetry source selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryChoice {
    /// PawnIO and NVML, each if available, else none.
    Auto,
    /// PawnIO; start fails if unavailable.
    Pawnio,
    /// NVIDIA GPU via NVML; start fails if unavailable.
    Nvml,
    /// Fake data.
    #[default]
    Synthetic,
    /// No telemetry.
    None,
}

/// Hardware-error source selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HwErrorsChoice {
    /// WHEA and MCA, each if available.
    Auto,
    /// WHEA; start fails if unavailable.
    Whea,
    /// MCA; start fails if unavailable.
    Mca,
    /// No hardware-error sources.
    #[default]
    None,
}

/// Sources and persistence for one run. Default = synthetic telemetry, no hw sources, not stored
/// (keeps tests and smoke hardware-independent).
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Telemetry source.
    pub telemetry: TelemetryChoice,
    /// Hardware-error sources.
    pub hw_errors: HwErrorsChoice,
    /// SQLite file to record the run into; None = not stored.
    pub store_path: Option<PathBuf>,
    /// Directory holding the PawnIO module blobs; None = `resolve_module_dir(None)` (env var, else `<exe dir>\pawnio-modules`).
    pub module_dir: Option<PathBuf>,
}

/// Same default as the CLI: %LOCALAPPDATA%\Stressbench\stressbench.db, else ./stressbench.db.
pub fn default_db_path() -> PathBuf {
    match std::env::var_os("LOCALAPPDATA") {
        Some(d) => PathBuf::from(d).join("Stressbench").join("stressbench.db"),
        None => PathBuf::from("./stressbench.db"),
    }
}

/// Live state shared between the pump thread and the UI.
pub type SharedLive = Arc<Mutex<LiveRun>>;

/// Why an asynchronous start produced no run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StartFailure {
    /// Stop (or shutdown) came before the run was committed: nothing was started and there is no error to show.
    Cancelled,
    /// The start failed; the text is what the blocking start returns.
    Error(String),
}

/// A run the starter thread has started: the engine handle and its event pump.
struct Opened {
    handle: RunHandle,
    pump: JoinHandle<()>,
}

/// A single run whose sources, store and engine are being set up on the starter thread.
struct Starting {
    thread: JoinHandle<Result<Opened, StartFailure>>,
    cancel: Arc<AtomicBool>,
    /// The live state the pump fills once the run is up; seeded at the click so the monitor can show "Starting...".
    live: SharedLive,
}

/// Starts, stops and observes runs.
pub struct RunController {
    engine: Arc<Engine>,
    handle: Option<RunHandle>,
    pump: Option<JoinHandle<()>>,
    live: Option<SharedLive>,
    suite: Option<ActiveSuite>,
    last_suite: Option<SharedSuite>,
    starting: Option<Starting>,
    start_error: Option<String>,
    /// Slept at the top of the starter thread and of the suite driver, to prove the work runs off the caller.
    #[cfg(test)]
    start_delay: std::time::Duration,
}

/// A suite whose driver thread has not been reaped yet.
struct ActiveSuite {
    thread: JoinHandle<Result<(), StartFailure>>,
    cancel: Arc<SuiteCancel>,
    progress: SharedSuite,
    /// Set by the driver thread once the suite has opened (sources, abort limits, store), before the first step.
    opened: Arc<AtomicBool>,
}

/// Locks the live state, recovering from poisoning.
pub fn lock_live(l: &SharedLive) -> MutexGuard<'_, LiveRun> {
    l.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Registry with all built-in workloads.
pub fn default_registry() -> Result<Registry, String> {
    let mut r = Registry::new();
    for f in workloads_cpu::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_mem::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_gpu::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_storage::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_sys::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    // The fixed benchmarks: the Stress page does not list them (`picker::group_workloads` skips them), the Bench
    // page runs them.
    for f in workloads_sys::bench_factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    Ok(r)
}

/// Registry after plugin discovery, with the discovery notices and per-workload provenance labels.
pub struct PluginStartup {
    /// Built-ins plus loaded plugin workloads.
    pub registry: Registry,
    /// Human-readable discovery problems (plugin_host notices + an explicit-plugin failure).
    pub notices: Vec<String>,
    /// Workload id -> "plugin {name} {version}, {path}" for every registered plugin workload.
    pub labels: std::collections::BTreeMap<String, String>,
}

/// Provenance labels for every workload a loaded plugin registered.
pub fn labels_from(report: &plugin_host::PluginReport) -> std::collections::BTreeMap<String, String> {
    let mut m = std::collections::BTreeMap::new();
    for l in &report.loaded {
        for id in &l.registered {
            m.insert(
                id.clone(),
                format!("plugin {} {}, {}", l.info.name, l.info.version, l.path.display()),
            );
        }
    }
    m
}

/// Built-ins + plugins (explicit paths, then `<exe dir>\plugins`). Err only when the built-in registry fails.
pub fn startup_registry(plugins: &[PathBuf]) -> Result<PluginStartup, String> {
    startup_registry_in(plugin_host::exe_plugins_dir().as_deref(), plugins)
}

/// Testable core: `plugins_dir` replaces the exe plugins folder.
pub fn startup_registry_in(
    plugins_dir: Option<&std::path::Path>,
    plugins: &[PathBuf],
) -> Result<PluginStartup, String> {
    let mut registry = default_registry()?;
    match plugin_host::load_into(&mut registry, plugins_dir, plugins) {
        Ok(report) => {
            let labels = labels_from(&report);
            Ok(PluginStartup { registry, notices: report.notices, labels })
        }
        Err(e) => {
            // An explicit plugin failed; the registry may hold a partial set, so start over with the scan only.
            let mut registry = default_registry()?;
            let mut notices = vec![format!("plugins: {e}; plugins named with --plugin were not loaded")];
            let mut labels = std::collections::BTreeMap::new();
            match plugin_host::load_into(&mut registry, plugins_dir, &[]) {
                Ok(report) => {
                    labels = labels_from(&report);
                    notices.extend(report.notices);
                }
                Err(e2) => notices.push(format!("plugins: {e2}")),
            }
            Ok(PluginStartup { registry, notices, labels })
        }
    }
}

fn is_finished(ev: &RunEvent) -> bool {
    matches!(ev, RunEvent::Finished(_))
}

/// Opened telemetry providers and hardware-error sources for one run.
pub(crate) struct Sources {
    /// Telemetry providers.
    pub providers: Vec<Box<dyn TelemetryProvider>>,
    /// Hardware-error sources.
    pub hw: Vec<Box<dyn HwErrorSource>>,
    /// Whether the large-page note was added (the live view then skips its own fallback line).
    pub lp_noted: bool,
}

/// Opens the sources chosen in `opts` for `spec` (large-page note first, then telemetry, then hardware errors).
/// Explicit-choice failures return `Err`; Auto failures become notes.
pub(crate) fn open_sources(
    engine: &Engine,
    spec: &RunSpec,
    opts: &RunOptions,
    notes: &mut Vec<String>,
) -> Result<Sources, String> {
    let threads = if spec.threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1))
    } else {
        spec.threads
    };
    let module_dir = resolve_module_dir(opts.module_dir.as_deref());
    let lp_note = engine
        .registry()
        .get(&spec.workload_id)
        .and_then(|f| workloads_mem::large_page_note(&f.descriptor(), &spec.params));
    let lp_noted = lp_note.is_some();
    notes.extend(lp_note);
    let mut providers: Vec<Box<dyn TelemetryProvider>> = Vec::new();
    match opts.telemetry {
        TelemetryChoice::None => notes.push("telemetry: off".into()),
        TelemetryChoice::Synthetic => {
            notes.push("telemetry: synthetic (fake data)".into());
            providers.push(Box::new(SyntheticProvider::new(spec.seed, threads)));
        }
        TelemetryChoice::Pawnio | TelemetryChoice::Nvml | TelemetryChoice::Auto => {
            let auto = opts.telemetry == TelemetryChoice::Auto;
            if auto || opts.telemetry == TelemetryChoice::Pawnio {
                match telemetry::cpu::open_cpu_provider(&module_dir) {
                    Ok(p) => {
                        notes.push(format!("telemetry: {}", p.summary));
                        providers.push(p.provider);
                    }
                    Err(e) => {
                        if !auto {
                            return Err(if e.hint.is_some() {
                                format!(
                                    "PawnIO driver unavailable: {e} \u{2014} Install PawnIO 2.2.0 or newer from \
                                     https://pawnio.eu/, or set Telemetry to Auto"
                                )
                            } else {
                                format!(
                                    "PawnIO telemetry unavailable: {e} \u{2014} Check Advanced \u{203a} PawnIO module \
                                     folder, or set Telemetry to Auto"
                                )
                            });
                        }
                        let hint = if e.hint.is_some() {
                            " \u{2014} install PawnIO 2.2.0 or newer from https://pawnio.eu/"
                        } else {
                            ""
                        };
                        notes.push(format!("telemetry: PawnIO unavailable ({e}){hint}"));
                    }
                }
            }
            if auto || opts.telemetry == TelemetryChoice::Nvml {
                match NvmlProvider::open() {
                    Ok(p) => {
                        notes.push(format!("telemetry: nvml ({})", p.info().summary()));
                        if let Some(s) = p.info().skipped_summary() {
                            notes.push(format!("telemetry: nvml skipped: {s}"));
                        }
                        providers.push(Box::new(p));
                    }
                    Err(e) if !auto => {
                        return Err(format!(
                            "NVIDIA telemetry unavailable: {e} \u{2014} Set Telemetry to Auto to run without it"
                        ));
                    }
                    Err(NvmlOpenError::NotInstalled) => {}
                    Err(e) => notes.push(format!("telemetry: NVML unavailable ({e})")),
                }
            }
            if providers.is_empty() {
                notes.push("telemetry: running without telemetry".into());
            }
        }
    }

    let mut hw: Vec<Box<dyn HwErrorSource>> = Vec::new();
    let (mut whea_on, mut mca_banks) = (false, None);
    // MCA first: its bank kinds let WHEA classify UMC machine checks as memory errors.
    let mut mca = None;
    if matches!(opts.hw_errors, HwErrorsChoice::Auto | HwErrorsChoice::Mca) {
        match McaPoller::open(&module_dir) {
            Ok(m) => mca = Some(m),
            Err(e) if opts.hw_errors == HwErrorsChoice::Mca => {
                return Err(format!("MCA polling unavailable: {e} \u{2014} Set Hardware errors to Auto or WHEA"));
            }
            Err(e) => notes.push(format!("hw-errors: MCA polling unavailable ({e})")),
        }
    }
    if matches!(opts.hw_errors, HwErrorsChoice::Auto | HwErrorsChoice::Whea) {
        match WheaSource::start() {
            Ok(mut w) => {
                // Accepted limitation: whea-only mode, or auto with MCA unavailable, does not classify UMC banks
                // (WHEA 18/19 stay ProcessorCore). Also under a hypervisor: IPIDs read 0, so bank kinds are all
                // Unknown and WHEA 18/19 are not reclassified as Memory either.
                if let Some(m) = &mca {
                    w.set_bank_kinds(m.bank_kinds());
                }
                whea_on = true;
                hw.push(Box::new(w));
            }
            Err(e) if opts.hw_errors == HwErrorsChoice::Whea => {
                return Err(format!("WHEA unavailable: {e} \u{2014} Set Hardware errors to Auto or MCA"));
            }
            Err(e) => notes.push(format!("hw-errors: WHEA subscription unavailable ({e})")),
        }
    }
    if let Some(m) = mca {
        mca_banks = Some((m.banks(), m.bank_kinds().umc_banks(), m.virtualized()));
        hw.push(Box::new(m));
    }
    if opts.hw_errors != HwErrorsChoice::None {
        notes.push(format!(
            "hw-errors: whea {}, mca {}",
            if whea_on { "on" } else { "off" },
            mca_banks.map_or("off".to_string(), |(n, umc, virt)| telemetry::hwerr::mca::mca_status_text(n, umc, virt))
        ));
    }
    Ok(Sources { providers, hw, lp_noted })
}

/// Opens the store at `path`, marks runs and suites left behind by dead processes as interrupted (one note each) and
/// adds a "store: ..." note. Failure becomes a "store disabled" note and `None`.
pub(crate) fn open_store(path: &Path, notes: &mut Vec<String>) -> Option<Store> {
    match Store::open(path) {
        Ok(mut s) => {
            // Post-mortem event-log queries run on the startup sweep thread / CLI only, never on this (UI) path.
            match s.reconcile_interrupted(&store::OsProbe) {
                Ok(runs) => {
                    for r in runs {
                        notes.push(format!(
                            "previous run {} ({}) was interrupted: {}",
                            r.id,
                            r.workload_id,
                            r.report.summary_line()
                        ));
                    }
                }
                Err(e) => notes.push(format!("interrupted-run check failed: {e}")),
            }
            match s.reconcile_interrupted_suites(&store::OsProbe) {
                Ok(suites) => {
                    for x in suites {
                        notes.push(format!(
                            "suite {} ({}, started {}) was interrupted: {}",
                            x.id,
                            suite::title(&x.name),
                            x.started_at,
                            x.report.summary_line()
                        ));
                    }
                }
                Err(e) => notes.push(format!("interrupted-suite check failed: {e}")),
            }
            notes.push(format!("store: {}", path.display()));
            Some(s)
        }
        Err(e) => {
            notes.push(format!("store disabled: {e}"));
            None
        }
    }
}

/// Drains `rx` until `Finished` or disconnect: records outside the live lock (so a slow disk never stalls the UI),
/// applies the events to `live`, then finishes (or, after a recording error, abandons) the recorder. Returns the
/// stored run id, if a run row was created.
///
/// With a `tag` (a Stress page cycle names the workload that ran), the failure and abort text of the `Finished`
/// summary is prefixed with "[tag] " before it is recorded and shown; every other event passes unchanged.
pub(crate) fn pump_events(
    rx: &Receiver<RunEvent>,
    mut rec: Option<Recorder<'_>>,
    live: &SharedLive,
    tag: Option<&str>,
) -> Option<i64> {
    let mut stored_id: Option<i64> = None;
    while let Ok(first) = rx.recv() {
        let mut batch = vec![first];
        while batch.len() < 4_096 && !batch.last().is_some_and(is_finished) {
            match rx.try_recv() {
                Ok(ev) => batch.push(ev),
                Err(_) => break,
            }
        }
        if let Some(tag) = tag {
            for ev in &mut batch {
                if let RunEvent::Finished(summary) = ev {
                    crate::cycle::tag_summary(summary, tag);
                }
            }
        }
        let done = batch.iter().any(is_finished);
        let mut new_state: Option<StoreStatus> = None;
        if let Some(r) = rec.as_mut() {
            for ev in &batch {
                match r.record(ev) {
                    Ok(Some(id)) => {
                        stored_id = Some(id);
                        new_state = Some(StoreStatus::Stored(id));
                    }
                    Ok(None) => {}
                    Err(e) => {
                        new_state = Some(StoreStatus::Failed {
                            id: stored_id,
                            error: e.to_string(),
                        });
                        if let Some(r) = rec.take() {
                            r.abandon(&e.to_string());
                        }
                        break;
                    }
                }
            }
        }
        {
            let mut l = lock_live(live);
            for ev in &batch {
                l.apply(ev);
            }
            if let Some(st) = new_state {
                l.store = st;
            }
        }
        if done {
            break;
        }
    }
    if let Some(r) = rec
        && let Err(e) = r.finish()
    {
        lock_live(live).store = StoreStatus::Failed {
            id: stored_id,
            error: e.to_string(),
        };
    }
    stored_id
}

/// The starter thread body: sources, store and engine for one run, then the event pump. `cancel` is checked between
/// the steps that have side effects (a cancelled start opens no store and starts no run). Same order and error texts
/// as the blocking start always had.
fn start_worker(
    engine: &Engine,
    spec: RunSpec,
    opts: &RunOptions,
    live: &SharedLive,
    cancel: &AtomicBool,
) -> Result<Opened, StartFailure> {
    let cancelled = || cancel.load(Ordering::SeqCst);
    let mut notes: Vec<String> = Vec::new();
    let Sources { providers, hw, lp_noted } =
        open_sources(engine, &spec, opts, &mut notes).map_err(StartFailure::Error)?;
    if cancelled() {
        return Err(StartFailure::Cancelled);
    }
    let store: Option<Store> = opts.store_path.as_deref().and_then(|path| open_store(path, &mut notes));
    if cancelled() {
        return Err(StartFailure::Cancelled);
    }
    let store_status = if store.is_some() { StoreStatus::Pending } else { StoreStatus::Off };
    let handle = engine.start_with(spec, providers, hw).map_err(|e| StartFailure::Error(e.to_string()))?;
    {
        let mut l = lock_live(live);
        l.notes = notes;
        l.lp_noted = lp_noted;
        l.store = store_status;
    }
    let rx = handle.events().clone();
    let pump_live = Arc::clone(live);
    let pump = std::thread::Builder::new().name("gui-event-pump".into()).spawn(move || {
        let mut store = store;
        let rec = store.as_mut().map(Store::recorder);
        pump_events(&rx, rec, &pump_live, None);
    });
    match pump {
        Ok(pump) => {
            if cancelled() {
                handle.cancel();
            }
            Ok(Opened { handle, pump })
        }
        Err(e) => {
            handle.cancel();
            // Off the UI thread here, so the coordinator is joined right away.
            drop(handle.join());
            Err(StartFailure::Error(format!("Cannot start the event pump: {e}")))
        }
    }
}

impl RunController {
    /// Controller over `registry`.
    pub fn new(registry: Registry) -> Self {
        Self {
            engine: Arc::new(Engine::new(registry)),
            handle: None,
            pump: None,
            live: None,
            suite: None,
            last_suite: None,
            starting: None,
            start_error: None,
            #[cfg(test)]
            start_delay: std::time::Duration::ZERO,
        }
    }

    /// Descriptors of all registered workloads.
    pub fn descriptors(&self) -> Vec<Descriptor> {
        self.engine.registry().list()
    }

    /// True from `start` until the run has been reaped by `poll`/`shutdown`; also while a suite is running and while
    /// a run is still being set up by `start_async`.
    pub fn is_running(&self) -> bool {
        self.handle.is_some() || self.suite.is_some() || self.starting.is_some()
    }

    /// True while a single run started by `start_async` is still being set up (sources, store, engine).
    pub fn is_starting(&self) -> bool {
        self.starting.is_some()
    }

    /// The error of the last asynchronous start that failed, once (cleared by the next start).
    pub fn take_start_error(&mut self) -> Option<String> {
        self.start_error.take()
    }

    /// True while a suite driver thread is alive (until reaped by `poll`/`shutdown`).
    pub fn is_suite_running(&self) -> bool {
        self.suite.is_some()
    }

    /// Live state of the current or last run; while a suite is active or was the last thing run, that of its current
    /// (or last) step. While a single run is being set up, its seeded live state.
    pub fn live(&self) -> Option<SharedLive> {
        if let Some(s) = &self.starting {
            return Some(Arc::clone(&s.live));
        }
        match self.suite_progress() {
            Some(p) => lock_suite(&p).live.clone(),
            None => self.live.clone(),
        }
    }

    /// Progress of the active suite, else of the last finished suite (replaced when the next run or suite has
    /// started). None while a single run is being set up, so an old suite does not own the monitor.
    pub fn suite_progress(&self) -> Option<SharedSuite> {
        if self.starting.is_some() {
            return None;
        }
        match &self.suite {
            Some(a) => Some(Arc::clone(&a.progress)),
            None => self.last_suite.clone(),
        }
    }

    /// Static checks of a suite against the registry (`SuiteDef::validate`).
    pub fn validate_suite(&self, def: &suite::SuiteDef) -> Vec<suite::StepCheck> {
        def.validate(&self.engine)
    }

    /// Starts a run with `RunOptions::default()` (synthetic telemetry, no hw sources, not stored).
    pub fn start(&mut self, spec: RunSpec) -> Result<(), String> {
        self.start_with(spec, &RunOptions::default())
    }

    /// Starts a run with the sources and persistence in `opts` and returns once it is up (blocking: the sources, the
    /// store and the engine are set up before it returns). Explicit-choice source failures return `Err` before the
    /// engine starts and before the store opens; Auto failures become notes. The GUI uses `start_async`.
    pub fn start_with(&mut self, spec: RunSpec, opts: &RunOptions) -> Result<(), String> {
        self.start_async(spec, opts)?;
        let Some(s) = self.starting.take() else {
            return Err("Start cancelled".into());
        };
        self.finish_start(s).map_err(|f| match f {
            StartFailure::Cancelled => "Start cancelled".to_string(),
            StartFailure::Error(e) => e,
        })
    }

    /// Starts a run like `start_with` but sets it up on a starter thread, so the caller never waits for the sensors,
    /// the store or the engine. `Err` only for what is known at once: a run is already active or the thread cannot
    /// be spawned. A failure of the setup itself arrives later through `take_start_error` (after `poll`), and
    /// the previous run's monitor stays as it was. Until `poll` has picked the run up, `is_running`/`is_starting` hold
    /// and `live` is a seeded state naming the workload.
    pub fn start_async(&mut self, spec: RunSpec, opts: &RunOptions) -> Result<(), String> {
        self.start_error = None;
        if self.is_running() {
            return Err("a run is already active".into());
        }
        let mut seeded = LiveRun::new();
        // The run's first event names it; until then the id is the spec's (the pages decide who owns the run by it).
        seeded.workload_id = spec.workload_id.clone();
        seeded.store = if opts.store_path.is_some() { StoreStatus::Pending } else { StoreStatus::Off };
        let live: SharedLive = Arc::new(Mutex::new(seeded));
        let cancel = Arc::new(AtomicBool::new(false));
        let engine = Arc::clone(&self.engine);
        let opts = opts.clone();
        let (t_live, t_cancel) = (Arc::clone(&live), Arc::clone(&cancel));
        #[cfg(test)]
        let delay = self.start_delay;
        let spawned = std::thread::Builder::new().name("gui-start".into()).spawn(move || {
            #[cfg(test)]
            std::thread::sleep(delay);
            start_worker(&engine, spec, &opts, &t_live, &t_cancel)
        });
        match spawned {
            Ok(thread) => {
                self.starting = Some(Starting { thread, cancel, live });
                Ok(())
            }
            Err(e) => Err(format!("Cannot start the run: {e}")),
        }
    }

    /// Joins a finished starter and commits its run: the handle, the pump and the live state become the controller's.
    /// A stop that came while the starter was still working cancels the run at once.
    fn finish_start(&mut self, s: Starting) -> Result<(), StartFailure> {
        let Starting { thread, cancel, live } = s;
        match thread.join() {
            Ok(Ok(o)) => {
                if cancel.load(Ordering::SeqCst) {
                    o.handle.cancel();
                }
                self.handle = Some(o.handle);
                self.pump = Some(o.pump);
                self.live = Some(live);
                self.last_suite = None;
                Ok(())
            }
            Ok(Err(f)) => Err(f),
            Err(_) => Err(StartFailure::Error("start failed: internal error".into())),
        }
    }

    /// Runs `def` unattended on a driver thread with the semantics of `stressbench suite run`: pre-flight of every
    /// step, steps in order (each a stored run linked to the suite when `opts.store_path` is set), the suite's stop
    /// rules, `stop`/`shutdown` = cancel the current step and end the suite. `label` overrides the label of every
    /// run; `ambient_c` is the room temperature recorded in every run's spec; `overlay` is merged over each step's
    /// abort limits like the CLI `--abort-*` flags. Returns `Err` (nothing stored, no suite row) when a run or suite
    /// is active, a step is invalid, an abort limit of a runnable step cannot be resolved or an explicitly chosen
    /// source fails. Blocking: it returns once the driver has opened the suite (or failed to).
    pub fn start_suite(
        &mut self,
        def: suite::SuiteDef,
        label: Option<String>,
        ambient_c: Option<f64>,
        overlay: Option<suite::AbortDef>,
        opts: &RunOptions,
    ) -> Result<(), String> {
        self.start_suite_blocking(def, label, ambient_c, overlay, opts, None)
    }

    /// Runs the blocking start of a suite (`cycle` Some = a Stress page cycle, see `start_cycle`).
    fn start_suite_blocking(
        &mut self,
        def: suite::SuiteDef,
        label: Option<String>,
        ambient_c: Option<f64>,
        overlay: Option<suite::AbortDef>,
        opts: &RunOptions,
        cycle: Option<CycleInfo>,
    ) -> Result<(), String> {
        self.start_suite_inner(def, label, ambient_c, overlay, opts, cycle)?;
        loop {
            let Some(a) = &self.suite else {
                return Ok(());
            };
            if a.opened.load(Ordering::SeqCst) {
                return Ok(());
            }
            if a.thread.is_finished() {
                if let Some(a) = self.suite.take() {
                    self.reap_suite(a);
                }
                return self.start_error.take().map_or(Ok(()), Err);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Starts a suite like `start_suite`, but the driver thread opens it (first-step sensors, abort limits, store and
    /// suite row), so the caller never waits for that. `Err` only for what is known at once: a run or suite is
    /// active, a step is invalid or the thread cannot be spawned. An opening failure arrives later through
    /// `take_start_error` (after `poll`) with the text `start_suite` returns, leaving no suite row and the previous
    /// monitor as it was. Until it is reaped, `suite_progress` is the new suite's (with no live step yet).
    pub fn start_suite_async(
        &mut self,
        def: suite::SuiteDef,
        label: Option<String>,
        ambient_c: Option<f64>,
        overlay: Option<suite::AbortDef>,
        opts: &RunOptions,
    ) -> Result<(), String> {
        self.start_suite_inner(def, label, ambient_c, overlay, opts, None)
    }

    /// Starts the Stress page's "Cycle" of a hardware part: the plan's suite (`cycle-<part>`, one stored run per
    /// workload and cycle) on the suite driver, with a cycle's own rules: a run stops on its first error and a stop on
    /// error is a failure, the failure and abort text of a run names its workload ("[GPU Raster] ..."), and a workload
    /// found unsupported is skipped for the rest of the cycle. `overlay` is the page's single-run limits as a strict
    /// suite overlay (`AbortSettings::to_overlay`); the driver resolves them against the sensors before step 1, like
    /// a suite's. Everything else is `start_suite_async`; a plan that cannot run (`CyclePlan::blocker`) is an `Err`.
    pub fn start_cycle_async(
        &mut self,
        plan: CyclePlan,
        label: Option<String>,
        ambient_c: Option<f64>,
        overlay: Option<suite::AbortDef>,
        opts: &RunOptions,
    ) -> Result<(), String> {
        let info = Self::cycle_info(&plan)?;
        self.start_suite_inner(plan.suite_def(), label, ambient_c, overlay, opts, Some(info))
    }

    /// Blocking twin of `start_cycle_async`, with the contract of `start_suite`.
    pub fn start_cycle(
        &mut self,
        plan: CyclePlan,
        label: Option<String>,
        ambient_c: Option<f64>,
        overlay: Option<suite::AbortDef>,
        opts: &RunOptions,
    ) -> Result<(), String> {
        let info = Self::cycle_info(&plan)?;
        self.start_suite_blocking(plan.suite_def(), label, ambient_c, overlay, opts, Some(info))
    }

    /// The progress info of a runnable plan; `Err` with the blocker text otherwise.
    fn cycle_info(plan: &CyclePlan) -> Result<CycleInfo, String> {
        if let Some(why) = plan.blocker() {
            return Err(why);
        }
        Ok(CycleInfo {
            part: plan.part.clone(),
            workloads: u32::try_from(plan.workloads.len()).unwrap_or(u32::MAX),
            count: plan.count,
        })
    }

    /// The suite start both entry points share; `cycle` Some marks a Stress page cycle.
    fn start_suite_inner(
        &mut self,
        def: suite::SuiteDef,
        label: Option<String>,
        ambient_c: Option<f64>,
        overlay: Option<suite::AbortDef>,
        opts: &RunOptions,
        cycle: Option<CycleInfo>,
    ) -> Result<(), String> {
        self.start_error = None;
        if self.is_running() {
            return Err("a run is already active".into());
        }
        let n = def.steps.len();
        let planned = u32::try_from(n).unwrap_or(u32::MAX);
        let title = |i: usize| step_title(&def.steps[i]);
        let checks = def.preflight(&self.engine, overlay.as_ref());
        let invalid: Vec<String> = checks
            .iter()
            .enumerate()
            .filter_map(|(i, c)| match c {
                suite::StepCheck::Invalid(m) => Some(format!("Step {} ({}): {m}", i + 1, title(i))),
                _ => None,
            })
            .collect();
        if !invalid.is_empty() {
            return Err(invalid.join("\n"));
        }

        let progress: SharedSuite = Arc::new(Mutex::new(SuiteProgress {
            name: def.title().to_string(),
            planned,
            titles: (0..n).map(title).collect(),
            checks: checks.clone(),
            cycle: cycle.clone(),
            ..SuiteProgress::default()
        }));
        let cancel = Arc::new(SuiteCancel::default());
        let opened = Arc::new(AtomicBool::new(false));
        let mut driver = Driver {
            engine: Arc::clone(&self.engine),
            def,
            checks,
            limits: vec![None; n],
            label,
            ambient_c,
            opts: opts.clone(),
            pre_ids: Vec::new(),
            pre_hw: false,
            suite_id: None,
            cancel: Arc::clone(&cancel),
            progress: Arc::clone(&progress),
            cycle: cycle.is_some(),
        };
        let thread_opened = Arc::clone(&opened);
        #[cfg(test)]
        let delay = self.start_delay;
        let spawned = std::thread::Builder::new().name("gui-suite-driver".into()).spawn(move || {
            #[cfg(test)]
            std::thread::sleep(delay);
            let mut st = crate::suite_run::open_suite(&mut driver, overlay.as_ref())?;
            thread_opened.store(true, Ordering::SeqCst);
            crate::suite_run::drive(&driver, &mut st);
            Ok(())
        });
        match spawned {
            Ok(thread) => {
                self.suite = Some(ActiveSuite { thread, cancel, progress, opened });
                Ok(())
            }
            Err(e) => Err(format!("Cannot start the suite: {e}")),
        }
    }

    /// Joins a finished (or cancelled) suite driver. A suite that ran keeps its progress as the last suite; one that
    /// failed to open leaves the last suite and live state as they were and reports its error through
    /// `take_start_error`.
    fn reap_suite(&mut self, a: ActiveSuite) {
        match a.thread.join() {
            Ok(Ok(())) => {
                self.live = None;
                self.last_suite = Some(a.progress);
            }
            Ok(Err(StartFailure::Error(e))) => self.start_error = Some(e),
            Ok(Err(StartFailure::Cancelled)) => {}
            Err(p) => {
                {
                    let mut g = lock_suite(&a.progress);
                    if g.error.is_none() {
                        g.error = Some(format!("Suite stopped by an internal error: {}", panic_text(&*p)));
                    }
                }
                self.live = None;
                self.last_suite = Some(a.progress);
            }
        }
    }

    /// Housekeeping: picks up a finished starter and reaps the run once the pump has finished. Never drains events.
    pub fn poll(&mut self) {
        if self.starting.as_ref().is_some_and(|s| s.thread.is_finished())
            && let Some(s) = self.starting.take()
            && let Err(StartFailure::Error(e)) = self.finish_start(s)
        {
            self.start_error = Some(e);
        }
        if self.suite.as_ref().is_some_and(|a| a.thread.is_finished())
            && let Some(a) = self.suite.take()
        {
            self.reap_suite(a);
        }
        let finished = self.pump.as_ref().is_some_and(JoinHandle::is_finished);
        if !finished {
            return;
        }
        if let Some(p) = self.pump.take() {
            let _ = p.join();
        }
        let Some(handle) = self.handle.take() else {
            return;
        };
        let still_running = self
            .live
            .as_ref()
            .is_some_and(|l| matches!(lock_live(l).status, LiveStatus::Running));
        if still_running {
            // Channel disconnected without Finished: the coordinator is gone, so join returns at once.
            let summary = handle.join();
            if let Some(l) = &self.live {
                lock_live(l).apply(&RunEvent::Finished(summary));
            }
        } else {
            std::thread::spawn(move || drop(handle.join()));
        }
    }

    /// Requests cancellation of the active run; a suite stops after cancelling its current step. A run still being
    /// set up is dropped before it starts (or cancelled right after).
    pub fn stop(&self) {
        if let Some(s) = &self.starting {
            s.cancel.store(true, Ordering::SeqCst);
        }
        if let Some(h) = &self.handle {
            h.cancel();
        }
        if let Some(a) = &self.suite {
            a.cancel.press();
        }
    }

    /// Cancels and blocks until the run (or suite) and the pump have finished.
    pub fn shutdown(&mut self) {
        if let Some(s) = self.starting.take() {
            s.cancel.store(true, Ordering::SeqCst);
            if let Ok(Ok(o)) = s.thread.join() {
                o.handle.cancel();
                let _ = o.pump.join();
                let summary = o.handle.join();
                let mut g = lock_live(&s.live);
                if matches!(g.status, LiveStatus::Running) {
                    g.apply(&RunEvent::Finished(summary));
                }
            }
        }
        if let Some(a) = self.suite.take() {
            a.cancel.press();
            self.reap_suite(a);
        }
        let Some(handle) = self.handle.take() else {
            return;
        };
        handle.cancel();
        if let Some(p) = self.pump.take() {
            let _ = p.join();
        }
        let summary = handle.join();
        if let Some(l) = &self.live {
            let mut g = lock_live(l);
            if matches!(g.status, LiveStatus::Running) {
                g.apply(&RunEvent::Finished(summary));
            }
        }
    }
}

#[cfg(test)]
mod plugin_startup_tests {
    use super::*;

    fn ids(r: &Registry) -> Vec<String> {
        r.list().into_iter().map(|d| d.id).collect()
    }

    #[test]
    fn labels_from_report() {
        let report = plugin_host::PluginReport {
            loaded: vec![plugin_host::PluginLoad {
                path: PathBuf::from(r"C:\p\x.dll"),
                source: plugin_host::PluginSource::Explicit,
                info: plugin_host::PluginInfo {
                    name: "demo".into(),
                    version: "1.2".into(),
                    file_name: "x.dll".into(),
                    workload_ids: vec!["cpu.v.a".into(), "cpu.v.b".into()],
                },
                registered: vec!["cpu.v.a".into()],
            }],
            notices: vec![],
        };
        let m = labels_from(&report);
        assert_eq!(m.len(), 1);
        assert_eq!(m["cpu.v.a"], r"plugin demo 1.2, C:\p\x.dll");
    }

    #[test]
    fn startup_without_plugins_matches_builtins() {
        let st = startup_registry_in(None, &[]).unwrap();
        assert_eq!(ids(&st.registry), ids(&default_registry().unwrap()));
        assert!(st.notices.is_empty());
        assert!(st.labels.is_empty());
    }

    #[test]
    fn startup_with_bad_explicit_plugin_falls_back() {
        let st = startup_registry_in(None, &[PathBuf::from("rel.dll")]).unwrap();
        assert_eq!(st.notices.len(), 1);
        assert!(st.notices[0].contains("not loaded"), "{:?}", st.notices);
        assert_eq!(ids(&st.registry), ids(&default_registry().unwrap()));
        assert!(st.labels.is_empty());
    }
}

#[cfg(test)]
mod async_start_tests {
    use super::*;
    use std::time::{Duration, Instant};
    use workload_api::Mode;

    fn controller() -> RunController {
        RunController::new(default_registry().unwrap())
    }

    fn spec(secs: u64) -> RunSpec {
        let mut s = RunSpec::new("cpu.clock", Mode::Stress);
        s.duration = Duration::from_secs(secs);
        s.threads = 2;
        s.params = serde_json::json!({"method": "mix", "mix_steps": 100000});
        s.telemetry_interval = Duration::from_millis(100);
        s
    }

    fn wait_idle(ctrl: &mut RunController) {
        let t0 = Instant::now();
        while ctrl.is_running() {
            assert!(t0.elapsed() < Duration::from_secs(30), "the controller did not become idle");
            ctrl.poll();
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn failing_opts() -> RunOptions {
        let bad = std::env::temp_dir().join(format!("sb-no-such-{}", uuid::Uuid::new_v4()));
        RunOptions {
            telemetry: TelemetryChoice::Pawnio,
            hw_errors: HwErrorsChoice::None,
            store_path: None,
            module_dir: Some(bad),
        }
    }

    fn suite_of(steps: &[&str]) -> suite::SuiteDef {
        let text = format!(r#"{{"name": "async-test", "description": "t", "steps": [{}]}}"#, steps.join(","));
        suite::SuiteDef::from_json(&text, "test").expect("suite json")
    }

    const CPU_STEP: &str = r#"{"workload": "cpu.clock", "mode": "stress", "duration": "1s", "threads": 2,
        "params": {"method": "mix", "mix_steps": 100000}, "telemetry_interval": "100ms"}"#;

    fn drop_db(path: &Path) {
        for ext in ["", "-wal", "-shm"] {
            let mut p = path.to_path_buf().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn start_async_returns_before_the_starter_finishes() {
        let mut ctrl = controller();
        ctrl.start_delay = Duration::from_secs(2);
        let t0 = Instant::now();
        ctrl.start_async(spec(1), &RunOptions::default()).unwrap();
        assert!(t0.elapsed() < Duration::from_millis(500), "start_async took {:?}", t0.elapsed());
        assert!(ctrl.is_running() && ctrl.is_starting());
        let live = ctrl.live().expect("a seeded live state");
        assert_eq!(lock_live(&live).workload_id, "cpu.clock");
        assert!(ctrl.suite_progress().is_none());
        // A second start is refused at once, with the usual text, while the first one is being set up.
        assert_eq!(ctrl.start_async(spec(1), &RunOptions::default()).unwrap_err(), "a run is already active");
        wait_idle(&mut ctrl);
        assert_eq!(ctrl.take_start_error(), None);
        let live = ctrl.live().expect("the run's live state");
        let g = lock_live(&live);
        assert!(matches!(&g.status, LiveStatus::Finished(s) if s.status == engine::RunStatus::Completed));
        assert!(g.notes.iter().any(|n| n.starts_with("telemetry:")), "{:?}", g.notes);
    }

    #[test]
    fn a_failed_async_start_reports_through_take_start_error() {
        let opts = failing_opts();
        let expected = controller().start_with(spec(1), &opts).unwrap_err();
        assert!(expected.contains("PawnIO"), "{expected}");
        let mut ctrl = controller();
        ctrl.start_async(spec(1), &opts).unwrap();
        wait_idle(&mut ctrl);
        assert_eq!(ctrl.take_start_error(), Some(expected));
        assert_eq!(ctrl.take_start_error(), None, "the error is taken once");
        assert!(ctrl.live().is_none(), "no run and no monitor");
    }

    #[test]
    fn a_failed_start_keeps_the_previous_monitor() {
        let mut ctrl = controller();
        ctrl.start(spec(1)).unwrap();
        wait_idle(&mut ctrl);
        let before = ctrl.live().expect("the first run");
        ctrl.start_async(spec(1), &failing_opts()).unwrap();
        wait_idle(&mut ctrl);
        assert!(ctrl.take_start_error().is_some());
        assert!(Arc::ptr_eq(&before, &ctrl.live().expect("the first run is still shown")));
    }

    #[test]
    fn stop_while_starting_leaves_no_error() {
        let mut ctrl = controller();
        ctrl.start_delay = Duration::from_secs(1);
        ctrl.start_async(spec(30), &RunOptions::default()).unwrap();
        ctrl.stop();
        wait_idle(&mut ctrl);
        assert_eq!(ctrl.take_start_error(), None);
        assert!(ctrl.live().is_none(), "the cancelled start left no run");
    }

    #[test]
    fn shutdown_while_starting_returns() {
        let mut ctrl = controller();
        ctrl.start_delay = Duration::from_millis(500);
        ctrl.start_async(spec(30), &RunOptions::default()).unwrap();
        let t0 = Instant::now();
        ctrl.shutdown();
        assert!(t0.elapsed() < Duration::from_secs(20), "shutdown took {:?}", t0.elapsed());
        assert!(!ctrl.is_running() && !ctrl.is_starting());
    }

    #[test]
    fn start_suite_async_returns_before_the_opening_finishes() {
        let mut ctrl = controller();
        ctrl.start_delay = Duration::from_secs(2);
        let t0 = Instant::now();
        ctrl.start_suite_async(suite_of(&[CPU_STEP]), None, None, None, &RunOptions::default()).unwrap();
        assert!(t0.elapsed() < Duration::from_millis(500), "start_suite_async took {:?}", t0.elapsed());
        assert!(ctrl.is_running() && ctrl.is_suite_running());
        // The new suite is shown at once, with no step live yet.
        let p = ctrl.suite_progress().expect("the new suite's progress");
        assert_eq!(lock_suite(&p).planned, 1);
        assert!(ctrl.live().is_none());
        wait_idle(&mut ctrl);
        assert_eq!(ctrl.take_start_error(), None);
        let p = ctrl.suite_progress().expect("the finished suite");
        assert_eq!(lock_suite(&p).steps.len(), 1);
        assert!(lock_suite(&p).summary.is_some());
    }

    #[test]
    fn a_suite_whose_first_source_fails_reports_through_take_start_error() {
        let opts = failing_opts();
        let expected = controller().start_suite(suite_of(&[CPU_STEP]), None, None, None, &opts).unwrap_err();
        assert!(expected.contains("PawnIO"), "{expected}");
        let mut ctrl = controller();
        ctrl.start_suite_async(suite_of(&[CPU_STEP]), None, None, None, &opts).unwrap();
        wait_idle(&mut ctrl);
        assert_eq!(ctrl.take_start_error(), Some(expected));
        assert!(ctrl.suite_progress().is_none(), "no suite is kept");
        assert!(ctrl.live().is_none());
    }

    /// An abort limit that names a channel the step's telemetry lacks (no telemetry at all): the blocking start
    /// returns "Step 1 (...): abort limits: ..."; the async start delivers the same text and leaves no suite row.
    #[test]
    fn an_unresolvable_abort_limit_reports_through_take_start_error_and_stores_nothing() {
        let db = std::env::temp_dir().join(format!("sb-gui-async-{}.db", uuid::Uuid::new_v4()));
        let opts = RunOptions {
            telemetry: TelemetryChoice::None,
            hw_errors: HwErrorsChoice::None,
            store_path: Some(db.clone()),
            module_dir: None,
        };
        let overlay = || Some(suite::AbortDef { temp_c: Some(90.0), ..Default::default() });
        let expected = controller().start_suite(suite_of(&[CPU_STEP]), None, None, overlay(), &opts).unwrap_err();
        assert!(expected.starts_with("Step 1 (") && expected.contains("abort limits: "), "{expected}");
        let mut ctrl = controller();
        ctrl.start_suite_async(suite_of(&[CPU_STEP]), None, None, overlay(), &opts).unwrap();
        wait_idle(&mut ctrl);
        assert_eq!(ctrl.take_start_error(), Some(expected));
        assert!(ctrl.suite_progress().is_none());
        assert!(ctrl.live().is_none());
        if db.exists() {
            assert!(Store::open(&db).unwrap().list_suites(10).unwrap().is_empty(), "a suite row was written");
        }
        drop_db(&db);
    }

    #[test]
    fn stop_while_a_suite_opens_leaves_no_suite_row_and_no_error() {
        let db = std::env::temp_dir().join(format!("sb-gui-async-{}.db", uuid::Uuid::new_v4()));
        let opts = RunOptions { store_path: Some(db.clone()), ..RunOptions::default() };
        let mut ctrl = controller();
        ctrl.start_delay = Duration::from_millis(500);
        ctrl.start_suite_async(suite_of(&[CPU_STEP]), None, None, None, &opts).unwrap();
        ctrl.stop();
        wait_idle(&mut ctrl);
        assert_eq!(ctrl.take_start_error(), None);
        assert!(ctrl.suite_progress().is_none());
        if db.exists() {
            assert!(Store::open(&db).unwrap().list_suites(10).unwrap().is_empty(), "a suite row was written");
        }
        drop_db(&db);
    }
}
