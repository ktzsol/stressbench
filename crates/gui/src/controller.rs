//! Run controller: owns the engine and the run handle, and drains events on a pump thread
//! so the UI never has to (a minimized window cannot let the unbounded channel grow).
use crate::live::{LiveRun, LiveStatus, StoreStatus};
use engine::{Engine, Registry, RunEvent, RunHandle, RunSpec};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use store::Store;
use telemetry::TelemetryProvider;
use telemetry::amd_zen::{AmdZenProvider, resolve_module_dir};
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

/// Starts, stops and observes runs.
pub struct RunController {
    engine: Engine,
    handle: Option<RunHandle>,
    pump: Option<JoinHandle<()>>,
    live: Option<SharedLive>,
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

impl RunController {
    /// Controller over `registry`.
    pub fn new(registry: Registry) -> Self {
        Self {
            engine: Engine::new(registry),
            handle: None,
            pump: None,
            live: None,
        }
    }

    /// Descriptors of all registered workloads.
    pub fn descriptors(&self) -> Vec<Descriptor> {
        self.engine.registry().list()
    }

    /// True from `start` until the run has been reaped by `poll`/`shutdown`.
    pub fn is_running(&self) -> bool {
        self.handle.is_some()
    }

    /// Live state of the current or last run.
    pub fn live(&self) -> Option<SharedLive> {
        self.live.clone()
    }

    /// Starts a run with `RunOptions::default()` (synthetic telemetry, no hw sources, not stored).
    pub fn start(&mut self, spec: RunSpec) -> Result<(), String> {
        self.start_with(spec, &RunOptions::default())
    }

    /// Starts a run with the sources and persistence in `opts`. Explicit-choice source failures
    /// return `Err` before the engine starts and before the store opens; Auto failures become notes.
    pub fn start_with(&mut self, spec: RunSpec, opts: &RunOptions) -> Result<(), String> {
        if self.is_running() {
            return Err("a run is already active".into());
        }
        let threads = if spec.threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1))
        } else {
            spec.threads
        };
        let module_dir = resolve_module_dir(opts.module_dir.as_deref());
        let mut notes: Vec<String> = Vec::new();
        let lp_note = self
            .engine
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
                    match AmdZenProvider::open(&module_dir) {
                        Ok(p) => {
                            let i = p.info();
                            notes.push(format!(
                                "telemetry: amd via PawnIO ({} cores, P0 {} MHz, tctl {})",
                                i.cores,
                                i.p0_mhz.map_or("n/a".to_string(), |v| format!("{v:.0}")),
                                if i.tctl { "on" } else { "off" }
                            ));
                            providers.push(Box::new(p));
                        }
                        Err(e) => {
                            let hint = e.hint().map(|h| format!(" \u{2014} {h}")).unwrap_or_default();
                            if !auto {
                                return Err(format!("telemetry: PawnIO unavailable: {e}{hint}"));
                            }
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
                        Err(e) if !auto => return Err(format!("telemetry: NVML unavailable: {e}")),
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
                    return Err(format!("hw-errors: MCA unavailable: {e}"));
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
                    return Err(format!("hw-errors: WHEA unavailable: {e}"));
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

        let mut store_status = StoreStatus::Off;
        let mut store: Option<Store> = None;
        if let Some(path) = &opts.store_path {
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
                    notes.push(format!("store: {}", path.display()));
                    store_status = StoreStatus::Pending;
                    store = Some(s);
                }
                Err(e) => notes.push(format!("store disabled: {e}")),
            }
        }

        let handle = self
            .engine
            .start_with(spec, providers, hw)
            .map_err(|e| e.to_string())?;
        let mut initial = LiveRun::new();
        initial.notes = notes;
        initial.lp_noted = lp_noted;
        initial.store = store_status;
        let live: SharedLive = Arc::new(Mutex::new(initial));
        let rx = handle.events().clone();
        let pump_live = Arc::clone(&live);
        let pump = std::thread::Builder::new()
            .name("gui-event-pump".into())
            .spawn(move || {
                let mut store = store;
                let mut rec = store.as_mut().map(Store::recorder);
                let mut stored_id: Option<i64> = None;
                while let Ok(first) = rx.recv() {
                    let mut batch = vec![first];
                    while batch.len() < 4_096 && !batch.last().is_some_and(is_finished) {
                        match rx.try_recv() {
                            Ok(ev) => batch.push(ev),
                            Err(_) => break,
                        }
                    }
                    let done = batch.iter().any(is_finished);
                    // Record outside the live lock so a slow disk never stalls the UI.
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
                        let mut l = lock_live(&pump_live);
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
                    lock_live(&pump_live).store = StoreStatus::Failed {
                        id: stored_id,
                        error: e.to_string(),
                    };
                }
            });
        let pump = match pump {
            Ok(p) => p,
            Err(e) => {
                handle.cancel();
                // The coordinator is already running; reap it off-thread so the UI does not block.
                std::thread::spawn(move || drop(handle.join()));
                return Err(format!("failed to spawn event pump: {e}"));
            }
        };
        self.handle = Some(handle);
        self.pump = Some(pump);
        self.live = Some(live);
        Ok(())
    }

    /// Housekeeping: reaps the run once the pump has finished. Never drains events.
    pub fn poll(&mut self) {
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

    /// Requests cancellation of the active run.
    pub fn stop(&self) {
        if let Some(h) = &self.handle {
            h.cancel();
        }
    }

    /// Cancels and blocks until the run and the pump have finished.
    pub fn shutdown(&mut self) {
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
