//! egui application: run-setup form, live dashboard and the headless-verifiable smoke mode.
use crate::compare_view::CompareView;
use crate::controller::{
    HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_db_path, lock_live,
};
use crate::form::{FieldKind, FieldValue, FormState};
use crate::history::{HistoryAction, HistoryView};
use crate::live::{LiveRun, LiveStatus, StoreStatus};
use crate::settings::{self, GuiSettings, WindowChoice};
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
    telemetry: TelemetryChoice,
    hw_errors: HwErrorsChoice,
    abort: settings::AbortSettings,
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
            telemetry: TelemetryChoice::Auto,
            hw_errors: HwErrorsChoice::Auto,
            abort: settings::AbortSettings::default(),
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
        self.telemetry = s.telemetry;
        self.hw_errors = s.hw_errors;
        self.abort = s.abort.clone();
        self.module_dir = s.module_dir.clone().unwrap_or_else(|| self.default_module_dir.clone());
        self.store_enabled = s.store_enabled;
        self.window = s.window;
        self.theme = s.theme;
        self.track_reminder_days = s.track_reminder_days;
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
            telemetry: self.telemetry,
            hw_errors: self.hw_errors,
            abort: self.abort.clone(),
            module_dir: if self.module_dir.trim() == self.default_module_dir {
                None
            } else {
                Some(self.module_dir.clone())
            },
            store_enabled: self.store_enabled,
            window: self.window,
            track_reminder_days: self.track_reminder_days,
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
            let Some(live) = self.ctrl.live() else {
                ui.label("Configure a run and press Start.");
                return;
            };
            let guard = lock_live(&live);
            egui::ScrollArea::vertical().show(ui, |ui| {
                dashboard(ui, &guard, &mut self.window, &mut self.scratch);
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
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!running && valid && !no_cores, egui::Button::new("Start"))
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
    fn abort_section(&mut self, ui: &mut egui::Ui) {
        let n = self.abort.enabled_count();
        let title = if n > 0 { format!("Abort limits ({n} on)") } else { "Abort limits".to_string() };
        let needs_tele = self.telemetry == TelemetryChoice::None;
        let needs_hw = self.hw_errors == HwErrorsChoice::None;
        let a = &mut self.abort;
        egui::CollapsingHeader::new(title)
            .id_salt("abort-limits")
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
                    ui.add(egui::DragValue::new(&mut a.sustain).range(1..=100)).on_hover_text(
                        "Consecutive telemetry samples at or over a temperature/power limit needed to stop the run.",
                    );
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

    fn setup_form(&mut self, ui: &mut egui::Ui) {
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
        ui.horizontal(|ui| {
            ui.label("Duration");
            ui.add(
                egui::DragValue::new(&mut self.duration_secs)
                    .range(1..=86_400)
                    .suffix(" s"),
            )
            .on_hover_text("Run time per repeat (Bench) or total run time (Stress)");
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
        ui.separator();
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
            let hover = format!("folder containing AMDFamily17.bin / IntelMSR.bin\n{}", self.module_dir);
            ui.add(egui::TextEdit::singleline(&mut self.module_dir).desired_width(f32::INFINITY))
                .on_hover_text(hover);
        }
        self.abort_section(ui);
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
    use crate::settings::GuiSettings;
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
