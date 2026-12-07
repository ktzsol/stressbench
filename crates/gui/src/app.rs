//! egui application: run-setup form, live dashboard and the headless-verifiable smoke mode.
use crate::compare_view::CompareView;
use crate::controller::{
    HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_db_path, lock_live,
};
use crate::export;
use crate::form::{FieldKind, FieldValue, FormState};
use crate::history::{HistoryAction, HistoryView};
use crate::live::{LiveRun, LiveStatus, StoreStatus};
use crate::settings::{self, GuiSettings, RunKind, WindowChoice};
use crate::suite_run::{SuiteProgress, lock_suite};
use crate::theme::{self, ThemeChoice};
use crate::track_view::{self, TrackView};
use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotBounds, PlotPoint, PlotPoints};
use engine::{Pinning, RunSpec};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};
use telemetry::{ChannelDesc, ChannelKind};
use telemetry::amd_zen::resolve_module_dir;
use workload_api::{Descriptor, Mode};

/// Exit code requested by smoke mode; read by the binary after `run_native` returns.
pub static SMOKE_EXIT: AtomicI32 = AtomicI32::new(0);

const SMOKE_TIMEOUT: Duration = Duration::from_secs(60);
const SMOKE_CLOSE_GRACE: Duration = Duration::from_secs(10);
const PLOT_HEIGHT: f32 = 170.0;
const MAX_LEGEND_SERIES: usize = 12;
const SETTINGS_DEBOUNCE: Duration = Duration::from_secs(1);
const SETTINGS_ERROR_CHARS: usize = 60;
const PLUGIN_NOTICE_CHARS: usize = 32;

/// `s` cut to at most `max_chars` characters, ending in "…" when cut; never splits a character.
fn ellipsize(s: &str, max_chars: usize) -> std::borrow::Cow<'_, str> {
    if s.chars().count() <= max_chars {
        return std::borrow::Cow::Borrowed(s);
    }
    if max_chars == 0 {
        return std::borrow::Cow::Owned(String::new());
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    std::borrow::Cow::Owned(out)
}

/// Smoke-mode options.
pub struct SmokeOpts {
    /// Workload to run for a few seconds.
    pub workload_id: String,
}

struct SmokeState {
    opts: SmokeOpts,
    started_at: Option<Instant>,
    reported: bool,
    timed_out_at: Option<Instant>,
    closed: bool,
}

/// Core ids whose selection flag is set, in `ids` order.
pub(crate) fn selected_core_ids(ids: &[u32], sel: &[bool]) -> Vec<u32> {
    ids.iter()
        .zip(sel)
        .filter(|(_, s)| **s)
        .map(|(id, _)| *id)
        .collect()
}

/// `Some(k)` when a core-cycle run of `duration_s` does not give every one of `n_cores` a full dwell of
/// `dwell_s`; `k` is how many cores it visits. Mirrors the CLI warning.
pub(crate) fn cycle_shortfall(duration_s: f64, dwell_s: f64, n_cores: usize) -> Option<usize> {
    if n_cores > 1 && dwell_s > 0.0 && duration_s > 0.0 && duration_s < dwell_s * n_cores as f64 {
        Some(((duration_s / dwell_s).ceil() as usize).min(n_cores))
    } else {
        None
    }
}

/// Warning shown when workers had to be abandoned after a run stopped.
pub(crate) fn abandoned_warning(n: u32) -> String {
    format!("{n} worker(s) did not stop and were abandoned; restart stressbench before the next run")
}

/// Top-level view selected in the navigation bar.
#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Run,
    History,
    Compare,
    Track,
}

/// The application.
pub struct GuiApp {
    ctrl: RunController,
    descriptors: Vec<Descriptor>,
    selected: usize,
    forms: HashMap<String, FormState>,
    mode: Mode,
    duration_secs: u64,
    threads: u32,
    max_threads: u32,
    repeats: u32,
    pinning: Pinning,
    core_ids: Vec<u32>,
    core_lps: Vec<usize>,
    core_sel: Vec<bool>,
    cycle_dwell_secs: f64,
    /// Idle<->load schedule ticked (never persisted).
    transitions: bool,
    load_ms: u64,
    /// Editable idle list text; `idle_ms` is the last valid parse of it.
    idle_text: String,
    idle_ms: Vec<u64>,
    /// Soak phases ticked (never persisted).
    soak: bool,
    idle_before_secs: u64,
    cooldown_secs: u64,
    /// Room temperature ticked (never persisted, like the label).
    ambient_on: bool,
    /// Room temperature, °C (never persisted).
    ambient_c: f64,
    telemetry: TelemetryChoice,
    hw_errors: HwErrorsChoice,
    abort: settings::AbortSettings,
    suite_abort: settings::AbortSettings,
    module_dir: String,
    store_enabled: bool,
    db_path: std::path::PathBuf,
    window: WindowChoice,
    last_error: Option<String>,
    scratch: Vec<Vec<PlotPoint>>,
    smoke: Option<SmokeState>,
    label: String,
    view: View,
    history: HistoryView,
    compare: CompareView,
    track: TrackView,
    track_reminder_days: f64,
    track_reminder: Option<String>,
    reminder_dismissed: bool,
    reminder_checked: bool,
    was_running: bool,
    settings_path: Option<std::path::PathBuf>,
    saved: Option<GuiSettings>,
    dirty_since: Option<Instant>,
    theme: ThemeChoice,
    settings_error: Option<String>,
    default_module_dir: String,
    plugin_notices: Vec<String>,
    plugin_labels: BTreeMap<String, String>,
    form_errors: HashMap<String, String>,
    run_kind: RunKind,
    suites: Vec<suite::Loaded>,
    suite_notices: Vec<String>,
    selected_suite: usize,
    /// Static checks of the selected suite, keyed by its index; cleared on Reload.
    suite_checks: Option<(usize, Vec<suite::StepCheck>)>,
    suite_export: Option<std::thread::JoinHandle<Result<std::path::PathBuf, String>>>,
    suite_export_result: Option<Result<std::path::PathBuf, String>>,
}

/// Text of a duration: "1 h 05 min", "12 min 30 s", "45 s".
fn fmt_secs(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, secs % 3600 / 60, secs % 60);
    if h > 0 {
        format!("{h} h {m:02} min")
    } else if m > 0 && s > 0 {
        format!("{m} min {s} s")
    } else if m > 0 {
        format!("{m} min")
    } else {
        format!("{s} s")
    }
}

/// Splits seconds into (hours, minutes, seconds).
fn split_hms(secs: u64) -> (u64, u64, u64) {
    (secs / 3600, secs % 3600 / 60, secs % 60)
}

/// Joins h/min/s into seconds, clamped to the field's valid range 1..=86_400.
fn join_hms(h: u64, m: u64, s: u64) -> u64 {
    h.saturating_mul(3600)
        .saturating_add(m.saturating_mul(60))
        .saturating_add(s)
        .clamp(1, 86_400)
}

/// Preset durations (seconds, button label) for a mode.
fn duration_presets(mode: Mode) -> &'static [(u64, &'static str)] {
    match mode {
        Mode::Bench => &[(10, "10 s"), (30, "30 s"), (60, "1 min"), (120, "2 min"), (300, "5 min")],
        Mode::Stress => &[
            (900, "15 min"),
            (1800, "30 min"),
            (3600, "1 h"),
            (7200, "2 h"),
            (14_400, "4 h"),
            (28_800, "8 h"),
            (43_200, "12 h"),
        ],
    }
}

/// Duration column of the suite step grid: the duration and/or the iteration bound.
fn step_bound_text(step: &suite::StepDef) -> String {
    let mut parts = Vec::new();
    if !step.duration.is_zero() {
        parts.push(fmt_secs(step.duration.as_secs()));
    }
    if let Some(n) = step.iterations {
        parts.push(format!("{n} iterations"));
    }
    if parts.is_empty() { "-".to_string() } else { parts.join(" or ") }
}

/// Suite report written to the default reports folder (runs on the export thread).
fn export_suite(db: &std::path::Path, id: i64, fmt: reportgen::Format) -> Result<std::path::PathBuf, String> {
    store::Store::open(db)
        .and_then(|s| reportgen::gather_suite(&s, id, true))
        .map_err(|e| format!("suite {id}: {e}"))
        .and_then(|r| {
            let meta = reportgen::Meta::now();
            let content = reportgen::render_suite(&r, fmt, &meta);
            export::write(&reportgen::suite_stem(id, &meta), fmt, &content)
        })
}

/// The suite header of the Run tab: title line, per-step grid, notes. Returns the clicked export format (only offered
/// once a stored suite has ended). Reads `p` only; the caller holds the lock for the duration of the call.
fn suite_header(ui: &mut egui::Ui, p: &SuiteProgress, export_enabled: bool) -> Option<reportgen::Format> {
    let finished = p.summary.is_some() || p.error.is_some();
    if let Some(s) = &p.summary {
        let wall = fmt_secs(s.wall_s.max(0.0).round() as u64);
        let stored = p.suite_id.map_or_else(|| "not saved".to_string(), |id| format!("(suite id {id})"));
        ui.heading(format!("Suite {}: {} in {wall} {stored}", p.name, suite::status_text(s.status)));
    } else if let Some((k, title)) = &p.current {
        ui.heading(format!("Suite {} \u{2014} step {k}/{}: {title}", p.name, p.planned));
    } else if p.error.is_some() {
        ui.heading(format!("Suite {}", p.name));
    } else {
        ui.heading(format!("Suite {} \u{2014} {}/{} steps done", p.name, p.steps.len(), p.planned));
    }
    if let Some(e) = &p.error {
        ui.colored_label(theme::error(ui), e);
    }
    egui::Grid::new("suite-progress-steps").striped(true).show(ui, |ui| {
        for k in 1..=p.planned {
            let i = (k - 1) as usize;
            ui.label(k.to_string());
            ui.label(p.titles.get(i).map_or("", String::as_str));
            let rec = p.steps.iter().find(|r| r.step == k);
            match (rec, &p.current, p.checks.get(i)) {
                (Some(r), _, _) => {
                    ui.label(suite::outcome_text(&r.outcome));
                }
                (None, Some((c, _)), _) if *c == k => {
                    ui.label("running\u{2026}");
                }
                (None, _, Some(suite::StepCheck::Skipped(m))) => {
                    ui.label(egui::RichText::new(format!("skipped: {m}")).weak());
                }
                _ => {
                    ui.label("");
                }
            }
            ui.label(rec.and_then(|r| r.run_id).map_or_else(String::new, |id| format!("run #{id}")));
            ui.end_row();
        }
    });
    for n in &p.notes {
        ui.add(egui::Label::new(egui::RichText::new(n).weak()).wrap());
    }
    if finished && p.suite_id.is_some() { export::buttons(ui, export_enabled) } else { None }
}

impl GuiApp {
    /// Builds the app over a controller; `smoke` enables the automated run.
    pub fn new(ctrl: RunController, smoke: Option<SmokeOpts>) -> Self {
        let descriptors = ctrl.descriptors();
        let mut forms = HashMap::new();
        let mut last_error = None;
        let mut form_errors = HashMap::new();
        for d in &descriptors {
            match FormState::from_descriptor(d) {
                Ok(f) => {
                    forms.insert(d.id.clone(), f);
                }
                Err(e) => {
                    last_error = Some(format!("{}: {e}", d.id));
                    form_errors.insert(d.id.clone(), e.to_string());
                }
            }
        }
        let max_threads =
            std::thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1));
        let (core_ids, core_lps): (Vec<u32>, Vec<usize>) = platform::cached()
            .topology
            .cores
            .iter()
            .filter(|c| !c.lps.is_empty())
            .map(|c| (c.id, c.lps.len()))
            .unzip();
        let default_module_dir = resolve_module_dir(None).display().to_string();
        let (suites, suite_notices) = suite::load_all(suite::user_dir().as_deref());
        Self {
            ctrl,
            descriptors,
            selected: 0,
            forms,
            mode: Mode::Stress,
            duration_secs: 60,
            threads: 0,
            max_threads,
            repeats: 3,
            pinning: Pinning::None,
            core_sel: vec![true; core_ids.len()],
            core_ids,
            core_lps,
            cycle_dwell_secs: 30.0,
            transitions: false,
            load_ms: engine::LoadSchedule::DEFAULT_LOAD_MS,
            idle_text: settings::idle_ms_text(&engine::LoadSchedule::DEFAULT_IDLE_MS),
            idle_ms: engine::LoadSchedule::DEFAULT_IDLE_MS.to_vec(),
            soak: false,
            idle_before_secs: 120,
            cooldown_secs: 300,
            ambient_on: false,
            ambient_c: 22.0,
            telemetry: TelemetryChoice::Auto,
            hw_errors: HwErrorsChoice::Auto,
            abort: settings::AbortSettings::default(),
            suite_abort: settings::AbortSettings::default(),
            module_dir: default_module_dir.clone(),
            store_enabled: true,
            db_path: default_db_path(),
            window: WindowChoice::Min1,
            last_error,
            scratch: Vec::new(),
            smoke: smoke.map(|opts| SmokeState {
                opts,
                started_at: None,
                reported: false,
                timed_out_at: None,
                closed: false,
            }),
            label: String::new(),
            view: View::Run,
            history: HistoryView::new(),
            compare: CompareView::new(),
            track: TrackView::new(),
            track_reminder_days: 7.0,
            track_reminder: None,
            reminder_dismissed: false,
            reminder_checked: false,
            was_running: false,
            settings_path: None,
            saved: None,
            dirty_since: None,
            theme: ThemeChoice::System,
            settings_error: None,
            default_module_dir,
            plugin_notices: Vec::new(),
            plugin_labels: BTreeMap::new(),
            form_errors,
            run_kind: RunKind::Workload,
            suites,
            suite_notices,
            selected_suite: 0,
            suite_checks: None,
            suite_export: None,
            suite_export_result: None,
        }
    }

    /// Applies loaded settings and enables persistence to `path`. Not used in smoke mode.
    pub fn with_settings(mut self, settings: GuiSettings, path: std::path::PathBuf) -> Self {
        let s = settings.sanitized(self.max_threads);
        if let Some(i) = s
            .workload_id
            .as_ref()
            .and_then(|id| self.descriptors.iter().position(|d| &d.id == id))
        {
            self.selected = i;
        }
        self.mode = s.mode;
        self.duration_secs = s.duration_secs;
        self.threads = s.threads;
        self.repeats = s.repeats;
        self.cycle_dwell_secs = s.cycle_dwell_secs;
        self.load_ms = s.load_ms;
        self.idle_text = settings::idle_ms_text(&s.idle_ms);
        self.idle_ms = s.idle_ms.clone();
        self.idle_before_secs = s.idle_before_secs;
        self.cooldown_secs = s.cooldown_secs;
        self.telemetry = s.telemetry;
        self.hw_errors = s.hw_errors;
        self.abort = s.abort.clone();
        self.suite_abort = s.suite_abort.clone();
        self.module_dir = s.module_dir.clone().unwrap_or_else(|| self.default_module_dir.clone());
        self.store_enabled = s.store_enabled;
        self.window = s.window;
        self.theme = s.theme;
        self.track_reminder_days = s.track_reminder_days;
        self.run_kind = s.run_kind;
        self.selected_suite = s
            .suite_name
            .as_ref()
            .and_then(|n| self.suites.iter().position(|l| &l.def.name == n))
            .unwrap_or(0);
        self.settings_path = Some(path);
        self.saved = Some(self.settings_snapshot());
        self
    }

    /// Shows `msg` in the nav bar (e.g. a settings file that could not be loaded).
    pub fn with_settings_error(mut self, msg: String) -> Self {
        self.settings_error = Some(msg);
        self
    }

    /// Plugin discovery notices (shown in the nav bar) and provenance labels per plugin workload id.
    pub fn with_plugins(mut self, notices: Vec<String>, labels: BTreeMap<String, String>) -> Self {
        self.plugin_notices = notices;
        self.plugin_labels = labels;
        self
    }

    /// Name shown in the workload picker: plugin workloads get a " (plugin)" suffix.
    fn workload_label(&self, d: &Descriptor) -> String {
        if self.plugin_labels.contains_key(&d.id) {
            format!("{} (plugin)", d.name)
        } else {
            d.name.clone()
        }
    }

    fn settings_snapshot(&self) -> GuiSettings {
        GuiSettings {
            version: 1,
            theme: self.theme,
            workload_id: self.descriptors.get(self.selected).map(|d| d.id.clone()),
            mode: self.mode,
            duration_secs: self.duration_secs,
            threads: self.threads,
            repeats: self.repeats,
            cycle_dwell_secs: self.cycle_dwell_secs,
            load_ms: self.load_ms,
            idle_ms: self.idle_ms.clone(),
            idle_before_secs: self.idle_before_secs,
            cooldown_secs: self.cooldown_secs,
            telemetry: self.telemetry,
            hw_errors: self.hw_errors,
            abort: self.abort.clone(),
            suite_abort: self.suite_abort.clone(),
            module_dir: if self.module_dir.trim() == self.default_module_dir {
                None
            } else {
                Some(self.module_dir.clone())
            },
            store_enabled: self.store_enabled,
            window: self.window,
            track_reminder_days: self.track_reminder_days,
            run_kind: self.run_kind,
            suite_name: self.suites.get(self.selected_suite).map(|l| l.def.name.clone()),
        }
    }

    /// Rescans the suite folder; the selection stays on the same suite name (else the first).
    fn reload_suites(&mut self) {
        let name = self.suites.get(self.selected_suite).map(|l| l.def.name.clone());
        let (suites, notices) = suite::load_all(suite::user_dir().as_deref());
        self.selected_suite = name.and_then(|n| suites.iter().position(|l| l.def.name == n)).unwrap_or(0);
        self.suites = suites;
        self.suite_notices = notices;
        self.suite_checks = None;
    }

    /// Fills the check cache for the selected suite when it is missing or belongs to another index.
    fn ensure_suite_checks(&mut self) {
        if self.suite_checks.as_ref().is_some_and(|(i, _)| *i == self.selected_suite) {
            return;
        }
        self.suite_checks = self
            .suites
            .get(self.selected_suite)
            .map(|l| (self.selected_suite, self.ctrl.validate_suite(&l.def)));
    }

    /// Whether Start is allowed in Suite mode: nothing running, a suite selected, none of its steps invalid.
    fn suite_start_enabled(&self) -> bool {
        !self.ctrl.is_running()
            && self.suites.get(self.selected_suite).is_some()
            && self.suite_checks.as_ref().is_some_and(|(i, c)| {
                *i == self.selected_suite && !c.iter().any(|c| matches!(c, suite::StepCheck::Invalid(_)))
            })
    }

    /// Writes the suite report on its own thread; `logic` reaps it.
    fn start_suite_export(&mut self, id: i64, fmt: reportgen::Format) {
        if self.suite_export.is_some() {
            return;
        }
        let db = self.db_path.clone();
        match std::thread::Builder::new().name("gui-suite-export".into()).spawn(move || export_suite(&db, id, fmt)) {
            Ok(h) => self.suite_export = Some(h),
            Err(e) => self.suite_export_result = Some(Err(format!("cannot start the export: {e}"))),
        }
    }

    /// Recomputes the nav-bar "baseline overdue" reminder (default label only). No-op without a settings path (smoke
    /// and test apps) and after the user dismissed it.
    fn refresh_reminder(&mut self) {
        if self.settings_path.is_none() || self.reminder_dismissed {
            return;
        }
        self.track_reminder = track_view::overdue_check(
            &self.db_path,
            store::DEFAULT_TRACK_LABEL,
            self.track_reminder_days,
            chrono::Utc::now(),
        );
    }

    /// Debounced save of changed settings (no-op without a settings path).
    fn persist_settings(&mut self, ctx: &egui::Context) {
        let Some(path) = &self.settings_path else { return };
        let snap = self.settings_snapshot();
        if Some(&snap) == self.saved.as_ref() {
            self.dirty_since = None;
            return;
        }
        let since = *self.dirty_since.get_or_insert_with(Instant::now);
        if since.elapsed() >= SETTINGS_DEBOUNCE {
            if let Err(e) = settings::save(path, &snap) {
                self.settings_error = Some(format!("settings not saved: {e}"));
            }
            self.saved = Some(snap);
            self.dirty_since = None;
        } else {
            ctx.request_repaint_after(SETTINGS_DEBOUNCE);
        }
    }

    fn start_run(&mut self, spec: RunSpec, opts: RunOptions) {
        self.suite_export_result = None;
        self.suite_export = None;
        self.last_error = self.ctrl.start_with(spec, &opts).err();
    }

    fn run_options(&self) -> RunOptions {
        let md = self.module_dir.trim();
        RunOptions {
            telemetry: self.telemetry,
            hw_errors: self.hw_errors,
            store_path: self.store_enabled.then(|| self.db_path.clone()),
            module_dir: (!md.is_empty()).then(|| std::path::PathBuf::from(md)),
        }
    }

    fn build_spec(&self) -> Option<RunSpec> {
        let d = self.descriptors.get(self.selected)?;
        let params = self.forms.get(&d.id)?.build_params().ok()?;
        let mut spec = RunSpec::new(d.id.clone(), self.mode);
        spec.params = params;
        spec.duration = Duration::from_secs(self.duration_secs);
        spec.threads = self.threads;
        if self.mode == Mode::Bench {
            spec.repeats = self.repeats;
        }
        spec.pinning = self.pinning;
        spec.abort = self.abort.to_limits();
        let label = self.label.trim();
        spec.label = (!label.is_empty()).then(|| label.to_string());
        spec.ambient_c = self.ambient_on.then_some(self.ambient_c);
        if matches!(self.pinning, Pinning::Cores | Pinning::CoreCycle) {
            spec.cores = selected_core_ids(&self.core_ids, &self.core_sel);
            if spec.cores.is_empty() {
                return None;
            }
        }
        if self.pinning == Pinning::CoreCycle {
            spec.threads = 0;
            spec.cycle_dwell = Duration::from_secs_f64(self.cycle_dwell_secs.max(0.1));
        }
        if self.transitions {
            let idle = settings::parse_idle_ms(&self.idle_text).ok()?;
            spec.load_schedule = Some(engine::LoadSchedule { load_ms: self.load_ms, idle_ms: idle });
        }
        if self.soak {
            if self.idle_before_secs == 0 && self.cooldown_secs == 0 {
                return None;
            }
            spec.soak = Some(engine::Soak {
                idle_before_ms: self.idle_before_secs.min(3600) * 1000,
                cooldown_ms: self.cooldown_secs.min(3600) * 1000,
            });
        }
        Some(spec)
    }

    fn run_view(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("setup")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| {
                self.setup_panel(ui);
            });
        egui::CentralPanel::default().show(ui, |ui| {
            let progress = self.ctrl.suite_progress();
            let live = self.ctrl.live();
            if progress.is_none() && live.is_none() {
                ui.label("Configure a run and press Start.");
                return;
            }
            egui::ScrollArea::vertical().show(ui, |ui| {
                if let Some(p) = &progress {
                    let click = suite_header(ui, &lock_suite(p), self.suite_export.is_none());
                    let id = lock_suite(p).suite_id;
                    if let (Some(fmt), Some(id)) = (click, id) {
                        self.start_suite_export(id, fmt);
                    }
                    if self.suite_export.is_some() {
                        ui.weak("Exporting suite report\u{2026}");
                    }
                    export::result_ui(ui, &self.suite_export_result);
                    ui.separator();
                }
                if let Some(live) = &live {
                    let guard = lock_live(live);
                    dashboard(ui, &guard, &mut self.window, &mut self.scratch);
                }
            });
        });
    }

    fn smoke_step(&mut self, ctx: &egui::Context) {
        let Some(mut sm) = self.smoke.take() else {
            return;
        };
        if !sm.closed {
            ctx.request_repaint_after(Duration::from_millis(100));
            self.smoke_advance(&mut sm, ctx);
        }
        self.smoke = Some(sm);
    }

    fn smoke_fail(sm: &mut SmokeState, ctx: &egui::Context, msg: &str) {
        println!("SMOKE: {msg}");
        SMOKE_EXIT.store(1, Ordering::SeqCst);
        sm.closed = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    fn smoke_advance(&mut self, sm: &mut SmokeState, ctx: &egui::Context) {
        let Some(t0) = sm.started_at else {
            let Some(idx) = self
                .descriptors
                .iter()
                .position(|d| d.id == sm.opts.workload_id)
            else {
                Self::smoke_fail(sm, ctx, "unknown workload");
                return;
            };
            self.selected = idx;
            self.mode = Mode::Stress;
            self.duration_secs = 5;
            self.threads = 2;
            self.pinning = Pinning::None;
            self.transitions = false;
            self.soak = false;
            self.abort = settings::AbortSettings::default();
            if let Some(f) = self.forms.get_mut(&sm.opts.workload_id) {
                f.reset();
            }
            let Some(spec) = self.build_spec() else {
                Self::smoke_fail(sm, ctx, "invalid default params");
                return;
            };
            self.start_run(spec, RunOptions::default());
            if let Some(e) = self.last_error.clone() {
                Self::smoke_fail(sm, ctx, &format!("start failed: {e}"));
                return;
            }
            sm.started_at = Some(Instant::now());
            return;
        };
        let line = self.ctrl.live().and_then(|l| {
            let g = lock_live(&l);
            let LiveStatus::Finished(s) = &g.status else { return None };
            let telemetry_points: usize = g.series.iter().map(|s| s.ring.len()).sum();
            let ok = s.status == engine::RunStatus::Completed && g.iterations > 0 && telemetry_points > 0;
            Some((
                format!(
                    "SMOKE: status={:?} iterations={} errors={} telemetry_points={} throughput_points={}",
                    s.status,
                    g.iterations,
                    g.errors,
                    telemetry_points,
                    g.throughput.len()
                ),
                ok,
            ))
        });
        if let Some((text, ok)) = line {
            if !sm.reported {
                println!("{text}");
                sm.reported = true;
                if !ok {
                    SMOKE_EXIT.store(1, Ordering::SeqCst);
                }
            }
            sm.closed = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if sm.timed_out_at.is_none() && t0.elapsed() > SMOKE_TIMEOUT {
            println!("SMOKE: timeout");
            SMOKE_EXIT.store(1, Ordering::SeqCst);
            self.ctrl.stop();
            sm.timed_out_at = Some(Instant::now());
        }
        if sm
            .timed_out_at
            .is_some_and(|t| t.elapsed() > SMOKE_CLOSE_GRACE)
        {
            sm.closed = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn setup_panel(&mut self, ui: &mut egui::Ui) {
        let running = self.ctrl.is_running();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Run setup");
            ui.add_enabled_ui(!running, |ui| {
                self.setup_form(ui);
            });
            ui.separator();
            if self.run_kind == RunKind::Suite {
                self.ensure_suite_checks();
                ui.horizontal(|ui| {
                    if ui.add_enabled(self.suite_start_enabled(), egui::Button::new("Start")).clicked()
                        && let Some(def) = self.suites.get(self.selected_suite).map(|l| l.def.clone())
                    {
                        let label = self.label.trim();
                        let label = (!label.is_empty()).then(|| label.to_string());
                        let opts = self.run_options();
                        self.suite_export_result = None;
                        self.suite_export = None;
                        let overlay = self.suite_abort.to_overlay();
                        let ambient_c = self.ambient_on.then_some(self.ambient_c);
                        self.last_error = self.ctrl.start_suite(def, label, ambient_c, overlay, &opts).err();
                    }
                    if ui.add_enabled(running, egui::Button::new("Stop")).clicked() {
                        self.ctrl.stop();
                    }
                });
                if let Some(e) = &self.last_error {
                    ui.colored_label(theme::error(ui), e);
                }
                return;
            }
            let params = self
                .descriptors
                .get(self.selected)
                .and_then(|d| self.forms.get(&d.id))
                .map(FormState::build_params);
            let valid = matches!(params, Some(Ok(_)));
            if let Some(Err(errs)) = &params {
                for e in errs {
                    ui.colored_label(theme::error(ui), e);
                }
            }
            let no_cores = matches!(self.pinning, Pinning::Cores | Pinning::CoreCycle)
                && !self.core_sel.iter().any(|s| *s);
            if no_cores {
                ui.colored_label(theme::error(ui), "select at least one core");
            }
            let idle_ok = !self.transitions || settings::parse_idle_ms(&self.idle_text).is_ok();
            let soak_ok = !self.soak || self.idle_before_secs + self.cooldown_secs > 0;
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!running && valid && !no_cores && idle_ok && soak_ok, egui::Button::new("Start"))
                    .clicked()
                    && let Some(spec) = self.build_spec()
                {
                    let opts = self.run_options();
                    self.start_run(spec, opts);
                }
                if ui.add_enabled(running, egui::Button::new("Stop")).clicked() {
                    self.ctrl.stop();
                }
            });
            if let Some(e) = &self.last_error {
                ui.colored_label(theme::error(ui), e);
            }
        });
    }

    /// Collapsed-by-default abort limit rows (per-channel limits are CLI-only).
    /// `for_suite` edits the separate suite overlay limits instead of the single-run ones.
    fn abort_section(&mut self, ui: &mut egui::Ui, for_suite: bool) {
        let needs_tele = self.telemetry == TelemetryChoice::None;
        let needs_hw = self.hw_errors == HwErrorsChoice::None;
        let a = if for_suite { &mut self.suite_abort } else { &mut self.abort };
        let n = a.enabled_count();
        let base = if for_suite { "Extra abort limits" } else { "Abort limits" };
        let title = if n > 0 { format!("{base} ({n} on)") } else { base.to_string() };
        let sustain_hover = if for_suite {
            "Consecutive telemetry samples at or over a temperature/power limit needed to stop the run. 1 = keep the suite's own sustain; above 1 replaces it for all temperature/power/channel limits."
        } else {
            "Consecutive telemetry samples at or over a temperature/power limit needed to stop the run."
        };
        egui::CollapsingHeader::new(title)
            .id_salt(if for_suite { "suite-abort-limits" } else { "abort-limits" })
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut a.temp_on, "Temperature ≥").on_hover_text(
                        "Stop the run when any temperature channel reaches this value. Needs telemetry.",
                    );
                    ui.add_enabled(
                        a.temp_on,
                        egui::DragValue::new(&mut a.temp_c).range(1.0..=150.0).speed(0.5).suffix(" °C"),
                    );
                });
                if a.temp_on && needs_tele {
                    ui.colored_label(theme::warn(ui), "needs telemetry");
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut a.power_on, "Power ≥").on_hover_text(
                        "Stop the run when any measured power channel (CPU package, per-core, GPU board) reaches this value. Needs telemetry.",
                    );
                    ui.add_enabled(a.power_on, egui::DragValue::new(&mut a.power_w).range(1.0..=5000.0).suffix(" W"));
                });
                if a.power_on && needs_tele {
                    ui.colored_label(theme::warn(ui), "needs telemetry");
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut a.hw_on, "Hardware errors ≥").on_hover_text(
                        "Stop the run after this many counted WHEA/MCA hardware errors. Replaces stop-on-first-hardware-error. Needs hardware error detection.",
                    );
                    ui.add_enabled(a.hw_on, egui::DragValue::new(&mut a.hw_errors).range(1..=100_000));
                });
                if a.hw_on && needs_hw {
                    ui.colored_label(theme::warn(ui), "needs hardware error detection");
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut a.stall_on, "Iteration stall >").on_hover_text(
                        "Watchdog: stop the run when one iteration takes longer than this. Workers still stuck 10 s after the stop are abandoned; restart Stressbench afterwards.",
                    );
                    ui.add_enabled(
                        a.stall_on,
                        egui::DragValue::new(&mut a.stall_secs).range(1.0..=86_400.0).suffix(" s"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Sustain (samples)");
                    ui.add(egui::DragValue::new(&mut a.sustain).range(1..=100)).on_hover_text(sustain_hover);
                });
            });
    }

    fn core_picker(&mut self, ui: &mut egui::Ui) {
        if self.core_ids.is_empty() {
            ui.colored_label(theme::error(ui), "core topology unavailable");
            return;
        }
        ui.horizontal(|ui| {
            if ui.button("All").clicked() {
                self.core_sel.fill(true);
            }
            if ui.button("None").clicked() {
                self.core_sel.fill(false);
            }
        });
        ui.horizontal_wrapped(|ui| {
            for i in 0..self.core_ids.len() {
                let id = self.core_ids[i];
                ui.checkbox(&mut self.core_sel[i], format!("C{id}"))
                    .on_hover_text(format!(
                        "core {id}: {} logical processors",
                        self.core_lps[i]
                    ));
            }
        });
        if self.pinning == Pinning::CoreCycle {
            ui.horizontal(|ui| {
                ui.label("Dwell");
                ui.add(
                    egui::DragValue::new(&mut self.cycle_dwell_secs)
                        .range(0.1..=3600.0)
                        .speed(0.5)
                        .suffix(" s"),
                )
                .on_hover_text("Time on each selected core before moving to the next");
            });
            let n = self.core_sel.iter().filter(|s| **s).count();
            match cycle_shortfall(self.duration_secs as f64, self.cycle_dwell_secs, n) {
                Some(k) if k < n => {
                    ui.colored_label(
                        theme::warn(ui),
                        format!("duration covers only {k} of {n} cores"),
                    );
                }
                Some(_) => {
                    ui.colored_label(
                        theme::warn(ui),
                        "the last core gets less than a full dwell",
                    );
                }
                None => {}
            }
        }
    }

    /// Suite mode of the setup form: suite picker, step list with pre-checks, label and the shared sources.
    /// Optional room temperature entered by the user (single runs and suites): thermal results also show the steady
    /// temperature over it.
    fn ambient_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.ambient_on, "Room temperature")
                .on_hover_text("Optional, entered by you: thermal results also show the steady temperature over it.");
            if self.ambient_on {
                ui.add(
                    egui::DragValue::new(&mut self.ambient_c)
                        .range(engine::AMBIENT_MIN_C..=engine::AMBIENT_MAX_C)
                        .speed(0.1)
                        .suffix(" °C"),
                );
            }
        });
    }

    fn suite_form(&mut self, ui: &mut egui::Ui) {
        self.ensure_suite_checks();
        let names: Vec<(String, String)> = self
            .suites
            .iter()
            .map(|l| {
                let src = match &l.source {
                    suite::Source::Builtin => "built-in".to_string(),
                    suite::Source::File(p) => p.display().to_string(),
                };
                (l.def.name.clone(), src)
            })
            .collect();
        ui.horizontal(|ui| {
            ui.label("Suite");
            let shown = names.get(self.selected_suite).map_or("(none)", |n| n.0.as_str());
            egui::ComboBox::from_id_salt("suite-pick").selected_text(shown).show_ui(ui, |ui| {
                for (i, (n, src)) in names.iter().enumerate() {
                    ui.selectable_value(&mut self.selected_suite, i, n.as_str()).on_hover_text(src.as_str());
                }
            });
            if ui.button("Reload").on_hover_text("Rescan the user suite folder").clicked() {
                self.reload_suites();
            }
        });
        for n in &self.suite_notices {
            ui.add(egui::Label::new(egui::RichText::new(n).color(theme::warn(ui))).wrap());
        }
        let Some(def) = self.suites.get(self.selected_suite).map(|l| l.def.clone()) else {
            ui.label("No suites available.");
            return;
        };
        ui.add(egui::Label::new(egui::RichText::new(&def.description).weak()).wrap());
        let (est, lower_bound) = def.estimated();
        let prefix = if lower_bound { "at least " } else { "" };
        ui.label(format!("Estimated: {prefix}{}", fmt_secs(est.as_secs())));
        let checks = self
            .suite_checks
            .as_ref()
            .filter(|(i, _)| *i == self.selected_suite)
            .map(|(_, c)| c.as_slice())
            .unwrap_or_default();
        egui::Grid::new("suite-steps").striped(true).show(ui, |ui| {
            for h in ["#", "Name", "Workload", "Mode", "Duration", "", "Check"] {
                ui.strong(h);
            }
            ui.end_row();
            for (i, s) in def.steps.iter().enumerate() {
                ui.label((i + 1).to_string());
                ui.label(s.name.as_deref().unwrap_or(""));
                ui.label(s.workload.as_str());
                ui.label(match s.mode {
                    Mode::Stress => "stress",
                    Mode::Bench => "bench",
                });
                ui.label(step_bound_text(s));
                ui.label(if s.optional { "optional" } else { "" });
                match checks.get(i) {
                    Some(suite::StepCheck::Skipped(m)) => {
                        ui.colored_label(theme::warn(ui), format!("skipped: {m}"));
                    }
                    Some(suite::StepCheck::Invalid(m)) => {
                        ui.colored_label(theme::error(ui), format!("invalid: {m}"));
                    }
                    _ => {
                        ui.label("");
                    }
                }
                ui.end_row();
            }
        });
        ui.horizontal(|ui| {
            ui.label("Label");
            ui.text_edit_singleline(&mut self.label).on_hover_text(
                "Config label (e.g. 'PBO +200, CO -20'); replaces the label of the suite and its runs",
            );
        });
        self.ambient_row(ui);
        ui.separator();
        self.sources_section(ui);
        ui.checkbox(&mut self.store_enabled, "Save run to history")
            .on_hover_text(self.db_path.display().to_string());
        ui.add(
            egui::Label::new(
                egui::RichText::new(
                    "Extra abort limits apply to every step on top of the suite's own; a limit set here replaces the \
                     suite's value for that limit. They are strict: Start fails if a needed telemetry or hardware \
                     error source is missing.",
                )
                .weak(),
            )
            .wrap(),
        );
        self.abort_section(ui, true);
    }

    /// Telemetry, hardware-error and PawnIO module settings shared by both run kinds.
    fn sources_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Sources");
        ui.horizontal(|ui| {
            ui.label("Telemetry");
            egui::ComboBox::from_id_salt("telemetry")
                .selected_text(match self.telemetry {
                    TelemetryChoice::Auto => "Auto (PawnIO + NVML, else none)",
                    TelemetryChoice::Pawnio => "PawnIO",
                    TelemetryChoice::Nvml => "NVIDIA (NVML)",
                    TelemetryChoice::Synthetic => "Synthetic (fake data)",
                    TelemetryChoice::None => "None",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.telemetry, TelemetryChoice::Auto, "Auto (PawnIO + NVML, else none)");
                    ui.selectable_value(&mut self.telemetry, TelemetryChoice::Pawnio, "PawnIO");
                    ui.selectable_value(&mut self.telemetry, TelemetryChoice::Nvml, "NVIDIA (NVML)");
                    ui.selectable_value(&mut self.telemetry, TelemetryChoice::Synthetic, "Synthetic (fake data)");
                    ui.selectable_value(&mut self.telemetry, TelemetryChoice::None, "None");
                })
                .response
                .on_hover_text(
                    concat!(
                        "Clock, temperature and power sampling\n",
                        "Auto: PawnIO (AMD or Intel CPU) and NVML (NVIDIA GPU), each if available\n",
                        "NVIDIA: GPU clocks, power, temperature, utilisation and clock-limit reasons via NVML\n",
                        "Synthetic: fake data for testing the GUI",
                    ),
                );
        });
        ui.horizontal(|ui| {
            ui.label("Hardware errors");
            egui::ComboBox::from_id_salt("hw-errors")
                .selected_text(match self.hw_errors {
                    HwErrorsChoice::Auto => "Auto (WHEA + MCA)",
                    HwErrorsChoice::Whea => "WHEA",
                    HwErrorsChoice::Mca => "MCA",
                    HwErrorsChoice::None => "None",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.hw_errors, HwErrorsChoice::Auto, "Auto (WHEA + MCA)");
                    ui.selectable_value(&mut self.hw_errors, HwErrorsChoice::Whea, "WHEA");
                    ui.selectable_value(&mut self.hw_errors, HwErrorsChoice::Mca, "MCA");
                    ui.selectable_value(&mut self.hw_errors, HwErrorsChoice::None, "None");
                })
                .response
                .on_hover_text(
                    concat!(
                        "WHEA: Windows hardware error events\n",
                        "MCA: machine-check bank polling (needs PawnIO)\n",
                        "Auto: both",
                    ),
                );
        });
        if matches!(self.telemetry, TelemetryChoice::Auto | TelemetryChoice::Pawnio)
            || matches!(self.hw_errors, HwErrorsChoice::Auto | HwErrorsChoice::Mca)
        {
            ui.label("PawnIO modules");
            let hover = format!("folder containing AMDFamily17.bin / IntelMSR.bin / RyzenSMU.bin\n{}", self.module_dir);
            ui.add(egui::TextEdit::singleline(&mut self.module_dir).desired_width(f32::INFINITY))
                .on_hover_text(hover);
        }
    }

    fn setup_form(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Run");
            ui.radio_value(&mut self.run_kind, RunKind::Workload, "Workload");
            ui.radio_value(&mut self.run_kind, RunKind::Suite, "Suite");
        });
        ui.separator();
        if self.run_kind == RunKind::Suite {
            self.suite_form(ui);
            return;
        }
        let Some(cur) = self.descriptors.get(self.selected).cloned() else {
            ui.label("No workloads registered.");
            return;
        };
        let names: Vec<String> = self.descriptors.iter().map(|d| self.workload_label(d)).collect();
        egui::ComboBox::from_label("Workload")
            .selected_text(self.workload_label(&cur))
            .show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(&mut self.selected, i, n.as_str());
                }
            });
        ui.add(egui::Label::new(egui::RichText::new(&cur.description).weak()).wrap());
        if let Some(label) = self.plugin_labels.get(&cur.id) {
            ui.label(egui::RichText::new(format!("From {label}")).weak());
        }
        ui.label(format!("Unit: {}", cur.ops_unit));
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Mode");
            ui.radio_value(&mut self.mode, Mode::Stress, "Stress")
                .on_hover_text("Runs continuously for the duration (one repeat); for stability testing");
            ui.radio_value(&mut self.mode, Mode::Bench, "Bench")
                .on_hover_text("Timed repeats; History shows mean ± CI across repeats");
        });
        ui.horizontal(|ui| {
            ui.label("Label");
            ui.text_edit_singleline(&mut self.label).on_hover_text(
                "Config label (e.g. 'PBO +200, CO -20'); History and Compare group runs by it",
            );
        });
        self.ambient_row(ui);
        ui.horizontal(|ui| {
            ui.label("Duration");
            let tip = "Run time per repeat (Bench) or total run time (Stress)";
            let (mut h, mut m, mut s) = split_hms(self.duration_secs);
            let mut changed = ui
                .add(egui::DragValue::new(&mut h).range(0..=24).suffix(" h"))
                .on_hover_text(tip)
                .changed();
            changed |= ui
                .add(egui::DragValue::new(&mut m).range(0..=59).suffix(" min"))
                .on_hover_text(tip)
                .changed();
            changed |= ui
                .add(egui::DragValue::new(&mut s).range(0..=59).suffix(" s"))
                .on_hover_text(tip)
                .changed();
            if changed {
                self.duration_secs = join_hms(h, m, s);
            }
        });
        ui.horizontal_wrapped(|ui| {
            for &(secs, label) in duration_presets(self.mode) {
                if ui.selectable_label(self.duration_secs == secs, label).clicked() {
                    self.duration_secs = secs;
                }
            }
        });
        let cycle = self.pinning == Pinning::CoreCycle;
        let thread_max = if self.pinning == Pinning::Cores {
            let n: usize = self
                .core_lps
                .iter()
                .zip(&self.core_sel)
                .filter(|(_, s)| **s)
                .map(|(n, _)| *n)
                .sum();
            u32::try_from(n).unwrap_or(u32::MAX)
        } else {
            self.max_threads
        };
        ui.horizontal(|ui| {
            ui.label("Threads");
            if cycle {
                ui.add_enabled(false, egui::Label::new("1 (core cycle)"));
            } else if self.pinning == Pinning::Cores {
                ui.add(egui::DragValue::new(&mut self.threads).range(0..=thread_max))
                    .on_hover_text("0 = one per selected core");
                ui.weak("0 = one per selected core");
            } else {
                ui.add(egui::DragValue::new(&mut self.threads).range(0..=thread_max))
                    .on_hover_text("0 = all");
                ui.weak("0 = all");
            }
        });
        let no_cores = self.pinning == Pinning::Cores && !self.core_sel.iter().any(|s| *s);
        if !cycle && !no_cores {
            self.threads = self.threads.min(thread_max);
        }
        if self.mode == Mode::Bench {
            ui.horizontal(|ui| {
                ui.label("Repeats");
                ui.add(egui::DragValue::new(&mut self.repeats).range(1..=100))
                    .on_hover_text("Number of timed repeats; more repeats give a tighter confidence interval");
            });
        }
        ui.horizontal(|ui| {
            ui.label("Pinning");
            egui::ComboBox::from_id_salt("pinning")
                .selected_text(match self.pinning {
                    Pinning::None => "None",
                    Pinning::PhysicalFirst => "Physical first",
                    Pinning::Cores => "Selected cores",
                    Pinning::CoreCycle => "Core cycle",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.pinning, Pinning::None, "None");
                    ui.selectable_value(
                        &mut self.pinning,
                        Pinning::PhysicalFirst,
                        "Physical first",
                    );
                    ui.selectable_value(&mut self.pinning, Pinning::Cores, "Selected cores");
                    ui.selectable_value(&mut self.pinning, Pinning::CoreCycle, "Core cycle");
                })
                .response
                .on_hover_text(
                    concat!(
                        "None: the OS schedules threads\n",
                        "Physical first: one thread per core first, then SMT siblings\n",
                        "Selected cores: pin to the ticked cores\n",
                        "Core cycle: one thread moves through the cores, Dwell per core",
                    ),
                );
        });
        if matches!(self.pinning, Pinning::Cores | Pinning::CoreCycle) {
            self.core_picker(ui);
        }
        ui.checkbox(&mut self.transitions, "Load transitions").on_hover_text(concat!(
            "Alternate load and idle: all workers run for the load window, then idle together for the next ",
            "idle length.\n",
            "Faults of an undervolt or Curve Optimizer setting often show at the load step after an idle."
        ));
        if self.transitions {
            ui.horizontal(|ui| {
                ui.label("Load");
                ui.add(egui::DragValue::new(&mut self.load_ms).range(10..=600_000).speed(5).suffix(" ms"))
                    .on_hover_text("Load window per cycle");
                ui.label("Idle");
                ui.add(egui::TextEdit::singleline(&mut self.idle_text).desired_width(140.0))
                    .on_hover_text("Idle lengths in ms, comma-separated, used in turn");
                ui.weak("ms");
            });
            ui.weak("Live ops/s includes the idle time.");
            if self.pinning != Pinning::None {
                ui.weak("Per-core clock and power appear only when the idles are short next to the load window.");
            }
        }
        match settings::parse_idle_ms(&self.idle_text) {
            Ok(v) => self.idle_ms = v,
            Err(e) if self.transitions => {
                ui.colored_label(theme::error(ui), e);
            }
            Err(_) => {}
        }
        ui.checkbox(&mut self.soak, "Soak phases").on_hover_text(concat!(
            "Idle baseline before the load and a cooldown after it, with telemetry running. ",
            "°C/W needs the idle baseline; the cooldown measures recovery."
        ));
        if self.soak {
            ui.horizontal(|ui| {
                ui.label("Idle before");
                ui.add(egui::DragValue::new(&mut self.idle_before_secs).range(0..=3600).suffix(" s"));
                ui.label("Cooldown");
                ui.add(egui::DragValue::new(&mut self.cooldown_secs).range(0..=3600).suffix(" s"));
            });
            if self.idle_before_secs == 0 && self.cooldown_secs == 0 {
                ui.colored_label(theme::error(ui), "set an idle baseline or a cooldown");
            } else if self.idle_before_secs == 0 {
                ui.weak("Without an idle baseline there is no °C/W.");
            }
            if !self.store_enabled {
                ui.weak("The thermal analysis is only computed for saved runs.");
            }
        }
        ui.separator();
        self.sources_section(ui);
        self.abort_section(ui, false);
        ui.checkbox(&mut self.store_enabled, "Save run to history")
            .on_hover_text(self.db_path.display().to_string());
        ui.separator();
        ui.heading("Parameters");
        if let Some(form) = self.forms.get_mut(&cur.id) {
            for f in &mut form.fields {
                ui.horizontal(|ui| {
                    ui.label(&f.label);
                    let resp = match (&f.kind, &mut f.value) {
                        (FieldKind::Integer { min, max }, FieldValue::Int(v)) => ui.add(
                            egui::DragValue::new(v)
                                .range(min.unwrap_or(i64::MIN)..=max.unwrap_or(i64::MAX)),
                        ),
                        (FieldKind::Number { min, max }, FieldValue::Num(v)) => {
                            ui.add(egui::DragValue::new(v).range(
                                min.unwrap_or(f64::NEG_INFINITY)..=max.unwrap_or(f64::INFINITY),
                            ))
                        }
                        (FieldKind::Boolean, FieldValue::Bool(v)) => ui.checkbox(v, ""),
                        (FieldKind::Enum(opts), FieldValue::Text(s)) => {
                            egui::ComboBox::from_id_salt(&f.key)
                                .selected_text(s.as_str())
                                .show_ui(ui, |ui| {
                                    for o in opts {
                                        ui.selectable_value(s, o.clone(), o);
                                    }
                                })
                                .response
                        }
                        (FieldKind::Text, FieldValue::Text(s)) => ui.text_edit_singleline(s),
                        (FieldKind::Json, FieldValue::Text(s)) => ui.add(
                            egui::TextEdit::multiline(s)
                                .font(egui::TextStyle::Monospace)
                                .desired_rows(3)
                                .desired_width(f32::INFINITY),
                        ),
                        _ => ui.label("(invalid field state)"),
                    };
                    if let Some(h) = &f.help {
                        resp.on_hover_text(h);
                    }
                });
            }
            if ui.button("Reset to defaults").clicked() {
                form.reset();
            }
        } else {
            let why = self.form_errors.get(&cur.id).map_or("no form", String::as_str);
            ui.colored_label(
                theme::error(ui),
                format!("This workload's parameters could not be shown: {why}"),
            );
        }
    }
}

const KIND_ORDER: [(ChannelKind, &str); 8] = [
    (ChannelKind::ClockMhz, "Clock"),
    (ChannelKind::EffectiveClockMhz, "Effective clock"),
    (ChannelKind::TemperatureC, "Temperature"),
    (ChannelKind::PowerW, "Power"),
    (ChannelKind::VoltageV, "Voltage"),
    (ChannelKind::Percent, "Percent"),
    (ChannelKind::Counter, "Counter"),
    (ChannelKind::Other, "Other"),
];

/// One telemetry plot: the series (indices into the descriptor slice) that share a kind, provider and unit.
#[derive(Debug, PartialEq)]
struct ChartGroup {
    id: String,
    title: String,
    series: Vec<usize>,
}

/// Group channels into plots by (kind, provider, unit): clocks of a CPU and a GPU must not share one y-axis, and `Other`
/// mixes units. The provider is the id text before the first '.'. Titles carry a `provider · ` prefix only when the
/// channels span more than one provider.
fn chart_groups(descs: &[&ChannelDesc]) -> Vec<ChartGroup> {
    fn provider(d: &ChannelDesc) -> &str {
        d.id.split_once('.').map_or(d.id.as_str(), |(p, _)| p)
    }
    let mut providers: Vec<&str> = descs.iter().map(|d| provider(d)).collect();
    providers.sort_unstable();
    providers.dedup();
    let multi = providers.len() > 1;
    let mut groups = Vec::new();
    for (kind, label) in KIND_ORDER {
        let mut keys: Vec<(&str, &str)> = Vec::new();
        for d in descs.iter().filter(|d| d.kind == kind) {
            let key = (provider(d), d.unit.as_str());
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        for (prov, unit) in keys {
            let series: Vec<usize> = (0..descs.len())
                .filter(|&i| descs[i].kind == kind && provider(descs[i]) == prov && descs[i].unit == unit)
                .collect();
            let base = if unit.is_empty() { label.to_string() } else { format!("{label} ({unit})") };
            let title = if multi { format!("{prov} \u{b7} {base}") } else { base };
            groups.push(ChartGroup { id: format!("kind-{label}-{prov}-{unit}"), title, series });
        }
    }
    groups
}

fn y_range(sets: &[&Vec<PlotPoint>]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in sets.iter().flat_map(|s| s.iter()) {
        if p.y.is_finite() {
            lo = lo.min(p.y);
            hi = hi.max(p.y);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if hi - lo < 1e-12 {
        return (lo - 1.0, hi + 1.0);
    }
    let pad = (hi - lo) * 0.05;
    (lo - pad, hi + pad)
}

fn draw_plot(
    ui: &mut egui::Ui,
    id: &str,
    title: &str,
    x: (f64, f64),
    lines: &[(&str, &Vec<PlotPoint>)],
) {
    ui.strong(title);
    let sets: Vec<&Vec<PlotPoint>> = lines.iter().map(|l| l.1).collect();
    let (y0, y1) = y_range(&sets);
    let mut plot = Plot::new(id)
        .height(PLOT_HEIGHT)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false);
    if lines.len() <= MAX_LEGEND_SERIES {
        plot = plot.legend(Legend::default());
    }
    plot.show(ui, |plot_ui| {
        plot_ui.set_plot_bounds(PlotBounds::from_min_max([x.0, y0], [x.1, y1]));
        for (name, pts) in lines {
            plot_ui.line(Line::new(*name, PlotPoints::Borrowed(pts)));
        }
    });
}

fn dashboard(
    ui: &mut egui::Ui,
    live: &LiveRun,
    window: &mut WindowChoice,
    scratch: &mut Vec<Vec<PlotPoint>>,
) {
    // Status row.
    ui.horizontal_wrapped(|ui| {
        match &live.status {
            LiveStatus::Running => ui.label("Running"),
            LiveStatus::Finished(s) => ui.label(format!("Finished: {:?}", s.status)),
        };
        ui.label(live.workload_name.as_str());
        ui.label(format!("elapsed {:.1} s", live.latest_t().unwrap_or(0.0)));
        ui.label(format!("iterations {}", live.iterations));
        let err = format!("errors {}", live.errors);
        if live.errors > 0 {
            ui.colored_label(theme::error(ui), err);
        } else {
            ui.label(err);
        }
        let mut hw = format!("hw errors {}", live.hw_errors);
        if live.hw_detections > live.hw_errors {
            hw.push_str(&format!(" (+{} not counted)", live.hw_detections - live.hw_errors));
        }
        if live.hw_errors > 0 {
            ui.colored_label(theme::error(ui), hw);
        } else {
            ui.label(hw);
        }
        match &live.store {
            StoreStatus::Off => ui.label("not stored"),
            StoreStatus::Pending => ui.label("storing…"),
            StoreStatus::Stored(id) => ui.label(format!("stored #{id}")),
            StoreStatus::Failed { .. } => ui.colored_label(theme::error(ui), "store error"),
        };
        if let Some(v) = live.current_ops_per_sec() {
            ui.label(format!("{v:.1} {}/s", live.ops_unit));
        }
    });
    ui.horizontal(|ui| {
        ui.label("Window");
        ui.selectable_value(window, WindowChoice::Min1, "1 min");
        ui.selectable_value(window, WindowChoice::Min5, "5 min");
        ui.selectable_value(window, WindowChoice::Min15, "15 min");
        ui.selectable_value(window, WindowChoice::All, "All");
    });

    // X range.
    let x1 = live.latest_t().unwrap_or(0.0);
    let x0 = match window.secs() {
        // Clamp to the first sample so a young run fills the plot instead of hugging the right edge.
        Some(w) => (x1 - w).max(live.earliest_t().unwrap_or(0.0)),
        None => live.earliest_t().unwrap_or(0.0),
    };
    let x = if x1 > x0 { (x0, x1) } else { (0.0, 1.0) };

    // Decimation into reused scratch vectors: slot 0 = throughput, 1.. = telemetry series.
    let ppp = ui.ctx().pixels_per_point();
    let columns = ((ui.available_width() * ppp) as usize).max(1);
    while scratch.len() < live.series.len() + 1 {
        scratch.push(Vec::new());
    }
    for v in scratch.iter_mut() {
        v.clear();
    }
    live.throughput.decimate(x.0, x.1, columns, |t, v| {
        scratch[0].push(PlotPoint::new(t, v))
    });
    for (i, s) in live.series.iter().enumerate() {
        s.ring.decimate(x.0, x.1, columns, |t, v| {
            scratch[i + 1].push(PlotPoint::new(t, v))
        });
    }
    let scratch: &Vec<Vec<PlotPoint>> = scratch;

    draw_plot(
        ui,
        "throughput",
        &format!("Throughput ({}/s)", live.ops_unit),
        x,
        &[("throughput", &scratch[0])],
    );
    let descs: Vec<&ChannelDesc> = live.series.iter().map(|s| &s.desc).collect();
    for group in chart_groups(&descs) {
        let lines: Vec<(&str, &Vec<PlotPoint>)> = group
            .series
            .iter()
            .map(|&i| (live.series[i].desc.name.as_str(), &scratch[i + 1]))
            .collect();
        draw_plot(ui, &group.id, &group.title, x, &lines);
    }

    if let LiveStatus::Finished(s) = &live.status {
        ui.group(|ui| {
            ui.heading("Summary");
            ui.label(format!("Status: {:?}", s.status));
            ui.label(format!("Wall time: {:.2} s", s.wall_ns as f64 / 1e9));
            ui.label(format!("Iterations: {}", s.iterations));
            ui.label(format!("Errors: {}", s.errors));
            let sources = if s.hw_sources.is_empty() {
                "none".to_string()
            } else {
                s.hw_sources.join(", ")
            };
            let mem = if s.hw_memory_errors > 0 { format!(" ({} memory)", s.hw_memory_errors) } else { String::new() };
            ui.label(format!("Hardware errors: {}{mem} (sources: {sources})", s.hw_errors));
            match &live.store {
                StoreStatus::Stored(id) => {
                    ui.label(format!("History: stored as run #{id}"));
                }
                StoreStatus::Failed { id, error } => {
                    let mut t = format!("History: store error: {error}");
                    if let Some(id) = id {
                        t.push_str(&format!(" (run #{id} partially stored)"));
                    }
                    ui.colored_label(theme::error(ui), t);
                }
                StoreStatus::Off | StoreStatus::Pending => {
                    ui.label("History: not stored");
                }
            }
            if live.late_dropped() > 0 {
                ui.weak(format!("chart dropped late ops from {} iterations", live.late_dropped()));
            }
            if let Some(f) = &s.failure {
                ui.colored_label(theme::error(ui), format!("Failure: {f}"));
            }
            if let Some(a) = &s.abort {
                ui.colored_label(theme::warn(ui), format!("Aborted: {}", a.detail));
            }
            if s.abandoned_workers > 0 {
                ui.colored_label(theme::warn(ui), abandoned_warning(s.abandoned_workers));
            }
            for r in &s.repeats {
                ui.label(format!(
                    "repeat {}: {:.2} {}/s",
                    r.repeat, r.ops_per_sec, live.ops_unit
                ));
            }
            let d = store::drift::run_drift(&live.workload_id, s, None, &analysis::drift::DriftParams::default());
            if let Some(line) = store::drift::drift_summary(&d, s.repeats.len()) {
                ui.label(line);
            }
            if let Some(w) = store::drift::drift_warning(&d) {
                ui.colored_label(theme::warn(ui), w);
            }
        });
    }

    egui::CollapsingHeader::new(format!("Event log ({})", live.log.len()))
        .id_salt("event-log")
        .default_open(true)
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .max_height(200.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in &live.log {
                        ui.monospace(line);
                    }
                });
        });
}

impl eframe::App for GuiApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.theme = theme::current(ctx);
        self.persist_settings(ctx);
        self.ctrl.poll();
        let running = self.ctrl.is_running();
        if running {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if !self.reminder_checked {
            self.reminder_checked = true;
            self.refresh_reminder();
        }
        if self.was_running && !running {
            self.history.mark_stale();
            self.track.mark_stale();
            self.refresh_reminder();
        }
        self.was_running = running;
        if self.suite_export.as_ref().is_some_and(std::thread::JoinHandle::is_finished)
            && let Some(h) = self.suite_export.take()
        {
            self.suite_export_result =
                Some(h.join().unwrap_or_else(|_| Err("the report export thread panicked".to_string())));
        }
        if self.suite_export.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        self.history.set_import_blocked(running);
        self.smoke_step(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let dropped = crate::bundles::dropped_paths(ui.ctx());
        if !dropped.is_empty() {
            self.history.import_paths(&self.db_path, &dropped);
            self.view = View::History;
            self.refresh_reminder();
        }
        egui::Panel::top("nav").show(ui, |ui| {
            ui.horizontal(|ui| {
                let before = self.view;
                ui.selectable_value(&mut self.view, View::Run, "Run");
                ui.selectable_value(&mut self.view, View::History, "History");
                ui.selectable_value(&mut self.view, View::Compare, "Compare");
                ui.selectable_value(&mut self.view, View::Track, "Track");
                if self.view != before {
                    match self.view {
                        View::History => self.history.mark_stale(),
                        View::Track => self.track.mark_stale(),
                        _ => {}
                    }
                    self.refresh_reminder();
                }
                if ui.ctx().input(|i| !i.raw.hovered_files.is_empty()) {
                    ui.strong("Drop .sbrun to import into History");
                }
                if self.ctrl.is_running() {
                    ui.weak("● run in progress");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::global_theme_preference_buttons(ui);
                    if let Some(msg) = &self.settings_error {
                        let clear = ui.small_button("✕").clicked();
                        ui.colored_label(theme::warn(ui), ellipsize(msg, SETTINGS_ERROR_CHARS)).on_hover_text(msg.as_str());
                        if clear {
                            self.settings_error = None;
                        }
                    }
                    if let Some(first) = self.plugin_notices.first() {
                        let clear = ui.small_button("✕").clicked();
                        let mut text = ellipsize(first, PLUGIN_NOTICE_CHARS).into_owned();
                        if self.plugin_notices.len() > 1 {
                            text.push_str(&format!(" (+{} more)", self.plugin_notices.len() - 1));
                        }
                        ui.colored_label(theme::warn(ui), text).on_hover_text(self.plugin_notices.join("\n"));
                        if clear {
                            self.plugin_notices.clear();
                        }
                    }
                    if let Some(msg) = self.track_reminder.clone() {
                        if ui.small_button("✕").clicked() {
                            self.track_reminder = None;
                            self.reminder_dismissed = true;
                        }
                        let text = egui::RichText::new(ellipsize(&msg, PLUGIN_NOTICE_CHARS)).color(theme::warn(ui));
                        let resp = ui
                            .add(egui::Label::new(text).sense(egui::Sense::click()))
                            .on_hover_text(format!("{msg}\nClick to open Track"));
                        if resp.clicked() {
                            self.view = View::Track;
                            self.track.mark_stale();
                        }
                    }
                });
            });
        });
        match self.view {
            View::Run => self.run_view(ui),
            View::History => {
                let workloads: Vec<String> = self.descriptors.iter().map(|d| d.id.clone()).collect();
                egui::CentralPanel::default().show(ui, |ui| {
                    if let HistoryAction::Compare(ids) = self.history.ui(ui, &self.db_path, &workloads) {
                        self.compare.set_runs(ids);
                        self.view = View::Compare;
                    }
                });
            }
            View::Compare => {
                egui::CentralPanel::default().show(ui, |ui| self.compare.ui(ui, &self.db_path));
            }
            View::Track => {
                let workloads: Vec<String> = self.descriptors.iter().map(|d| d.id.clone()).collect();
                let act = egui::CentralPanel::default()
                    .show(ui, |ui| self.track.ui(ui, &self.db_path, &mut self.track_reminder_days, &workloads))
                    .inner;
                if act.reminder_days_committed {
                    self.refresh_reminder();
                }
            }
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(path) = &self.settings_path {
            let snap = self.settings_snapshot();
            if Some(&snap) != self.saved.as_ref() {
                let _ = settings::save(path, &snap);
            }
        }
        self.ctrl.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::{GuiApp, SETTINGS_ERROR_CHARS, chart_groups, cycle_shortfall, ellipsize, selected_core_ids};
    use crate::controller::{RunController, default_registry};
    use crate::settings::{GuiSettings, RunKind};
    use eframe::egui;
    use std::borrow::Cow;
    use std::collections::BTreeMap;
    use workload_api::Descriptor;
    use telemetry::{ChannelDesc, ChannelKind};

    fn ch(id: &str, unit: &str, kind: ChannelKind) -> ChannelDesc {
        ChannelDesc { id: id.into(), name: id.into(), unit: unit.into(), kind }
    }

    fn titles(descs: &[ChannelDesc]) -> Vec<String> {
        let refs: Vec<&ChannelDesc> = descs.iter().collect();
        chart_groups(&refs).into_iter().map(|g| g.title).collect()
    }

    #[test]
    fn reminder_is_off_without_settings_path() {
        let mut a = app();
        a.refresh_reminder();
        assert!(a.track_reminder.is_none());
    }

    #[test]
    fn chart_groups_single_provider_matches_kind_titles() {
        let d = [
            ch("amd.core0_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.core1_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.tctl", "C", ChannelKind::TemperatureC),
            ch("amd.package_power", "W", ChannelKind::PowerW),
        ];
        assert_eq!(titles(&d), ["Clock (MHz)", "Temperature (C)", "Power (W)"]);
        let refs: Vec<&ChannelDesc> = d.iter().collect();
        assert_eq!(chart_groups(&refs)[0].series, [0, 1]);
    }

    #[test]
    fn chart_groups_split_by_provider() {
        let d = [
            ch("amd.core0_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("nvml.gpu0_graphics_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.core1_active_clock", "MHz", ChannelKind::ClockMhz),
        ];
        assert_eq!(titles(&d), ["amd \u{b7} Clock (MHz)", "nvml \u{b7} Clock (MHz)"]);
        let refs: Vec<&ChannelDesc> = d.iter().collect();
        let g = chart_groups(&refs);
        assert_eq!(g[0].series, [0, 2]);
        assert_eq!(g[1].series, [1]);
        assert_ne!(g[0].id, g[1].id);
        let d = [d[1].clone(), d[0].clone()];
        assert_eq!(titles(&d), ["nvml \u{b7} Clock (MHz)", "amd \u{b7} Clock (MHz)"]);
    }

    #[test]
    fn chart_groups_other_splits_by_unit() {
        let d = [
            ch("nvml.sample_ms", "ms", ChannelKind::Other),
            ch("nvml.gpu0_pstate", "", ChannelKind::Other),
            ch("nvml.gpu0_clock_reasons", "bits", ChannelKind::Other),
            ch("nvml.gpu0_pcie_gen", "", ChannelKind::Other),
        ];
        assert_eq!(titles(&d), ["Other (ms)", "Other", "Other (bits)"]);
        let refs: Vec<&ChannelDesc> = d.iter().collect();
        assert_eq!(chart_groups(&refs)[1].series, [1, 3]);
    }

    #[test]
    fn chart_groups_empty() {
        assert!(chart_groups(&[]).is_empty());
    }

    fn app() -> GuiApp {
        GuiApp::new(RunController::new(default_registry().unwrap()), None)
    }

    #[test]
    fn ellipsize_edges() {
        assert!(matches!(ellipsize("short", SETTINGS_ERROR_CHARS), Cow::Borrowed("short")));
        let exact = "a".repeat(60);
        assert_eq!(ellipsize(&exact, 60), exact.as_str());
        let s61 = "a".repeat(61);
        let long = ellipsize(&s61, 60);
        assert_eq!(long.chars().count(), 60);
        assert!(long.ends_with('…'));
        let s70 = "é".repeat(70);
        let multi = ellipsize(&s70, 60);
        assert_eq!(multi.chars().count(), 60);
        assert!(multi.ends_with('…'));
        assert_eq!(ellipsize("abc", 0), "");
    }

    #[test]
    fn with_settings_sanitizes_and_does_not_write() {
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs = GuiSettings {
            duration_secs: 42,
            threads: u32::MAX,
            workload_id: Some("no.such.workload".into()),
            ..GuiSettings::default()
        };
        let mut a = app().with_settings(gs, path.clone());
        assert_eq!(a.duration_secs, 42);
        assert!(a.threads <= a.max_threads);
        assert_eq!(a.selected, 0);
        assert_eq!(a.settings_path.as_ref(), Some(&path));
        assert_eq!(a.saved, Some(a.settings_snapshot()));
        assert!(!path.exists());
        a.ctrl.shutdown();
    }

    #[test]
    fn abort_settings_reach_the_spec() {
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs = GuiSettings {
            abort: crate::settings::AbortSettings { temp_on: true, ..Default::default() },
            ..GuiSettings::default()
        };
        let mut a = app().with_settings(gs, path);
        assert_eq!(a.build_spec().unwrap().abort.temp_c, Some(95.0));
        a.ctrl.shutdown();
        let mut d = app();
        assert!(d.build_spec().unwrap().abort.is_empty());
        d.ctrl.shutdown();
    }

    #[test]
    fn transitions_reach_the_spec_and_the_tick_is_not_persisted() {
        let mut d = app();
        assert!(d.build_spec().unwrap().load_schedule.is_none());
        d.ctrl.shutdown();
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs = GuiSettings { load_ms: 300, idle_ms: vec![5, 50], ..Default::default() };
        let mut a = app().with_settings(gs, path);
        assert!(a.build_spec().unwrap().load_schedule.is_none());
        a.transitions = true;
        assert_eq!(
            a.build_spec().unwrap().load_schedule,
            Some(engine::LoadSchedule { load_ms: 300, idle_ms: vec![5, 50] })
        );
        a.idle_text = "x".into();
        assert!(a.build_spec().is_none());
        let snap = a.settings_snapshot();
        assert_eq!((snap.load_ms, snap.idle_ms), (300, vec![5, 50]));
        a.ctrl.shutdown();
    }

    #[test]
    fn soak_reaches_the_spec_and_the_tick_is_not_persisted() {
        let mut d = app();
        assert!(d.build_spec().unwrap().soak.is_none());
        d.ctrl.shutdown();
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs = GuiSettings { idle_before_secs: 60, cooldown_secs: 0, ..Default::default() };
        let mut a = app().with_settings(gs, path);
        assert!(a.build_spec().unwrap().soak.is_none());
        a.soak = true;
        assert_eq!(a.build_spec().unwrap().soak, Some(engine::Soak { idle_before_ms: 60_000, cooldown_ms: 0 }));
        let snap = a.settings_snapshot();
        assert_eq!((snap.idle_before_secs, snap.cooldown_secs), (60, 0));
        a.idle_before_secs = 0;
        assert!(a.build_spec().is_none());
        a.ctrl.shutdown();
    }

    #[test]
    fn ambient_reaches_the_spec_and_is_not_persisted() {
        let mut a = app();
        assert_eq!(a.build_spec().unwrap().ambient_c, None);
        a.ambient_c = 18.5;
        assert_eq!(a.build_spec().unwrap().ambient_c, None, "unticked");
        a.ambient_on = true;
        assert_eq!(a.build_spec().unwrap().ambient_c, Some(18.5));
        let snap = serde_json::to_string(&a.settings_snapshot()).unwrap();
        assert!(!snap.contains("ambient"), "{snap}");
        a.ctrl.shutdown();
    }

    fn desc(template: &Descriptor, id: &str, name: &str) -> Descriptor {
        let mut d = template.clone();
        d.id = id.into();
        d.name = name.into();
        d
    }

    #[test]
    fn with_plugins_stores_and_labels_only_plugin_ids() {
        let mut labels = BTreeMap::new();
        labels.insert("cpu.v.x".to_string(), "plugin p 1, C:/p.dll".to_string());
        let mut a = app().with_plugins(vec!["plugins: n".into()], labels);
        let t = a.descriptors[0].clone();
        assert_eq!(a.plugin_notices, vec!["plugins: n".to_string()]);
        assert_eq!(a.workload_label(&desc(&t, "cpu.v.x", "X")), "X (plugin)");
        assert_eq!(a.workload_label(&desc(&t, "cpu.fp32", "Fp")), "Fp");
        a.ctrl.shutdown();
    }

    fn render(a: &mut GuiApp, size: egui::Vec2) {
        let ctx = egui::Context::default();
        let _ = crate::fonts::install(&ctx);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            ..Default::default()
        };
        for _ in 0..2 {
            ctx.run_ui(input.clone(), |ui| a.setup_form(ui)).drop_without_applying_deltas();
        }
    }

    #[test]
    fn missing_form_renders_without_panic_and_cannot_start() {
        let a = app();
        let id = a.descriptors[0].id.clone();
        let mut labels = BTreeMap::new();
        labels.insert(id.clone(), "plugin p 1, x".to_string());
        let mut a = a.with_plugins(vec!["a".into(), "b".into()], labels);
        a.forms.remove(&id);
        a.form_errors.insert(id, "bad schema".into());
        render(&mut a, egui::vec2(960.0, 600.0));
        assert!(a.build_spec().is_none());
        a.ctrl.shutdown();
    }

    #[test]
    fn with_settings_error_sets_message() {
        let mut a = app().with_settings_error("boom".into());
        assert_eq!(a.settings_error.as_deref(), Some("boom"));
        a.ctrl.shutdown();
    }

    fn bad_suite() -> suite::Loaded {
        let text = r#"{"name": "bad", "description": "d",
            "steps": [{"workload": "no.such.workload", "mode": "stress", "duration": "1s"}]}"#;
        suite::Loaded {
            def: suite::SuiteDef::from_json(text, "test").unwrap(),
            source: suite::Source::Builtin,
        }
    }

    #[test]
    fn suite_mode_renders_and_start_is_blocked_by_invalid_checks() {
        let mut a = app();
        a.run_kind = RunKind::Suite;
        render(&mut a, egui::vec2(960.0, 600.0));
        assert!(matches!(&a.suite_checks, Some((0, c)) if c.len() == a.suites[0].def.steps.len()));
        assert!(a.suite_start_enabled());
        a.suites.push(bad_suite());
        a.selected_suite = a.suites.len() - 1;
        render(&mut a, egui::vec2(960.0, 600.0));
        let (i, checks) = a.suite_checks.clone().unwrap();
        assert_eq!(i, a.selected_suite);
        assert!(matches!(checks[0], suite::StepCheck::Invalid(_)), "{checks:?}");
        assert!(!a.suite_start_enabled());
        // A stale cache of another suite never enables Start.
        a.suite_checks = Some((0, vec![suite::StepCheck::Ok]));
        assert!(!a.suite_start_enabled());
        a.ctrl.shutdown();
    }

    #[test]
    fn suite_abort_settings_persist_independently() {
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let sa = crate::settings::AbortSettings { power_on: true, ..Default::default() };
        let gs = GuiSettings { suite_abort: sa.clone(), run_kind: RunKind::Suite, ..GuiSettings::default() };
        let mut a = app().with_settings(gs, path);
        assert_eq!(a.settings_snapshot().suite_abort, sa);
        assert_eq!(a.abort, crate::settings::AbortSettings::default());
        render(&mut a, egui::vec2(960.0, 600.0));
        a.ctrl.shutdown();
    }

    #[test]
    fn suite_progress_header_renders() {
        let mut a = app();
        a.telemetry = crate::controller::TelemetryChoice::Synthetic;
        a.hw_errors = crate::controller::HwErrorsChoice::None;
        a.store_enabled = false;
        a.run_kind = RunKind::Suite;
        let text = r#"{"name": "hdr", "description": "d", "steps": [
            {"workload": "cpu.int-mix", "mode": "stress", "duration": "1s", "threads": 1}]}"#;
        let def = suite::SuiteDef::from_json(text, "test").unwrap();
        a.ctrl.start_suite(def, None, None, None, &a.run_options()).unwrap();
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(960.0, 600.0))),
            ..Default::default()
        };
        ctx.run_ui(input.clone(), |ui| a.run_view(ui)).drop_without_applying_deltas();
        let t0 = std::time::Instant::now();
        while a.ctrl.is_running() {
            assert!(t0.elapsed() < std::time::Duration::from_secs(30), "suite did not finish");
            a.ctrl.poll();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        ctx.run_ui(input, |ui| a.run_view(ui)).drop_without_applying_deltas();
        let p = a.ctrl.suite_progress().expect("suite progress");
        assert!(crate::suite_run::lock_suite(&p).summary.is_some());
        a.ctrl.shutdown();
    }

    #[test]
    fn settings_restore_run_kind_and_suite_by_name() {
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let preset = suite::builtin()[1].name.clone();
        let gs = GuiSettings {
            run_kind: RunKind::Suite,
            suite_name: Some(preset.clone()),
            ..GuiSettings::default()
        };
        let mut a = app().with_settings(gs, path.clone());
        assert_eq!(a.run_kind, RunKind::Suite);
        assert_eq!(a.selected_suite, 1);
        let snap = a.settings_snapshot();
        assert_eq!(snap.run_kind, RunKind::Suite);
        assert_eq!(snap.suite_name.as_deref(), Some(preset.as_str()));
        a.ctrl.shutdown();
        let gs = GuiSettings { suite_name: Some("no-such-suite".into()), ..GuiSettings::default() };
        let mut b = app().with_settings(gs, path);
        assert_eq!(b.selected_suite, 0);
        assert_eq!(b.run_kind, RunKind::Workload);
        b.ctrl.shutdown();
    }

    #[test]
    fn duration_text() {
        assert_eq!(super::fmt_secs(45), "45 s");
        assert_eq!(super::fmt_secs(750), "12 min 30 s");
        assert_eq!(super::fmt_secs(720), "12 min");
        assert_eq!(super::fmt_secs(3900), "1 h 05 min");
    }

    #[test]
    fn duration_hms() {
        assert_eq!(super::split_hms(3725), (1, 2, 5));
        assert_eq!(super::join_hms(1, 2, 5), 3725);
        assert_eq!(super::join_hms(0, 0, 0), 1);
        assert_eq!(super::join_hms(24, 59, 59), 86_400);
        for mode in [super::Mode::Bench, super::Mode::Stress] {
            for &(secs, _) in super::duration_presets(mode) {
                assert!((1..=86_400).contains(&secs));
                let (h, m, s) = super::split_hms(secs);
                assert_eq!(super::join_hms(h, m, s), secs);
            }
        }
    }

    #[test]
    fn selects_in_order() {
        assert_eq!(selected_core_ids(&[0, 1, 4, 7], &[true, false, true, true]), vec![0, 4, 7]);
        assert!(selected_core_ids(&[], &[]).is_empty());
        assert!(selected_core_ids(&[1, 2], &[false, false]).is_empty());
    }

    #[test]
    fn shortfall_edges() {
        assert_eq!(cycle_shortfall(61.0, 30.0, 3), Some(3));
        assert_eq!(cycle_shortfall(60.0, 30.0, 2), None);
        assert_eq!(cycle_shortfall(10.0, 30.0, 4), Some(1));
        assert_eq!(cycle_shortfall(10.0, 30.0, 1), None);
        assert_eq!(cycle_shortfall(10.0, 30.0, 0), None);
        assert_eq!(cycle_shortfall(60.0, 0.0, 4), None);
        assert_eq!(cycle_shortfall(60.0, 30.0, 4), Some(2));
    }
}
