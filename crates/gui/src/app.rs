//! egui application: run-setup form, live dashboard and the headless-verifiable smoke mode.
use crate::controller::{
    HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_db_path, lock_live,
};
use crate::cycle;
use crate::bench_view::{self, BenchState};
use crate::drives;
use crate::export;
use crate::form::{Field, FieldKind, FieldValue, FormState};
use crate::history::HistoryView;
use crate::live::LiveStatus;
use crate::monitor;
use crate::options::{self, Widget};
use crate::picker;
use crate::settings::{self, GuiSettings, RunKind, WindowChoice};
use crate::suite_run::{SuiteProgress, lock_suite, suite_score};
use crate::theme;
use crate::track_view::{self, TrackView};
use analysis::bench::{BENCH_REPEATS, BENCHMARKS, run_duration_secs};
use analysis::units::fmt_score;
use eframe::egui;
use egui_plot::PlotPoint;
use engine::{Pinning, RunSpec};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};
use workload_api::{Descriptor, Mode, WorkloadClass};

/// Exit code requested by smoke mode; read by the binary after `run_native` returns.
pub static SMOKE_EXIT: AtomicI32 = AtomicI32::new(0);

const SMOKE_TIMEOUT: Duration = Duration::from_secs(60);
const SMOKE_CLOSE_GRACE: Duration = Duration::from_secs(10);
const SETTINGS_DEBOUNCE: Duration = Duration::from_secs(1);
const SETTINGS_ERROR_CHARS: usize = 60;
/// Nav-bar Track reminder: two overdue benchmarks, the longest text being 52 chars, fit; more are cut, the full text on
/// hover.
const REMINDER_CHARS: usize = 60;
/// Heading of the benchmarks in the History workload filter.
const BENCH_GROUP: &str = "Benchmarks";
/// Why Start is disabled while a bundle import runs (the import and a run would both write the database).
const IMPORTING: &str = "Importing a bundle\u{2026}";
const STARTUP_NOTICE_CHARS: usize = 60;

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
    /// How long the run may take before smoke gives up (a benchmark gets its nominal length on top).
    timeout: Duration,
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

/// Core selection applies to CPU-stress workloads only (id prefix "cpu.", class Cpu). sys.power (class Cpu, id "sys.")
/// and memory/storage/GPU workloads always run unpinned from the GUI.
pub(crate) fn pinning_applies(d: &Descriptor) -> bool {
    d.class == WorkloadClass::Cpu && d.id.starts_with("cpu.")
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
    let workers = if n == 1 { "worker" } else { "workers" };
    format!("{n} {workers} did not stop; restart Stressbench before the next run")
}

/// (id, display name) of every registered workload; plugin workloads carry the picker's " (plugin)" suffix.
pub(crate) fn workload_names(
    descriptors: &[Descriptor],
    plugin_labels: &BTreeMap<String, String>,
) -> Vec<(String, String)> {
    descriptors.iter().map(|d| (d.id.clone(), display_name(d, plugin_labels))).collect()
}

/// Display name of `id`, or `id` itself when unknown (for example a plugin that is not loaded).
pub(crate) fn workload_name<'a>(workloads: &'a [(String, String)], id: &'a str) -> &'a str {
    workloads.iter().find(|(i, _)| i == id).map_or(id, |(_, n)| n.as_str())
}

/// Hover text for a workload shown by name: "{name} ({id})", or just the id when it has no known name.
pub(crate) fn workload_hover(workloads: &[(String, String)], id: &str) -> String {
    let name = workload_name(workloads, id);
    if name == id { id.to_string() } else { format!("{name} ({id})") }
}

/// Picker name of a workload: plugin workloads get a " (plugin)" suffix.
fn display_name(d: &Descriptor, plugin_labels: &BTreeMap<String, String>) -> String {
    if plugin_labels.contains_key(&d.id) { format!("{} (plugin)", d.name) } else { d.name.clone() }
}

/// Display word of a suite step outcome (the live monitor's words).
pub(crate) fn step_outcome_text(o: &suite::StepOutcome) -> String {
    use suite::StepOutcome as O;
    match o {
        O::Completed => "Completed".to_string(),
        O::CompletedWithErrors => "Completed with errors".to_string(),
        O::Failed => "Failed".to_string(),
        O::Aborted => "Aborted".to_string(),
        O::Cancelled => "Cancelled".to_string(),
        O::Skipped(m) => format!("Skipped: {m}"),
        O::NotRun => "Not run".to_string(),
        O::StartFailed(m) => format!("Start failed: {m}"),
    }
}

/// Splits a start error "<cause> — <action>" into the cause (cut at 90 characters) and the action; an error without
/// the separator is one line cut at 90 characters.
fn error_lines(e: &str) -> (String, Option<String>) {
    match e.rsplit_once(" \u{2014} ") {
        Some((cause, action)) => (ellipsize(cause, 90).into_owned(), Some(action.to_string())),
        None => (ellipsize(e, 90).into_owned(), None),
    }
}

/// Title of a collapsed "Advanced" section; `n` is the number of settings changed from their defaults.
fn advanced_title(n: usize) -> String {
    if n > 0 { format!("Advanced ({n} changed)") } else { "Advanced".to_string() }
}

/// Top-level view selected in the navigation bar.
#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    /// The 18 workloads and the suites.
    Stress,
    /// The four fixed benchmarks.
    Bench,
    History,
    Track,
}

/// What a picker category last had selected: its Cycle entry or one workload (an index into the descriptors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Choice {
    Cycle,
    Workload(usize),
}

/// The application.
pub struct GuiApp {
    ctrl: RunController,
    descriptors: Vec<Descriptor>,
    selected: usize,
    /// The part whose "Cycle" entry is selected (None: the single workload `selected` is). While it is Some,
    /// `selected` is a workload of that part, so `shown_category` keeps naming the part.
    stress_cycle_part: Option<picker::Category>,
    /// Cycles of the Cycle entry.
    stress_cycle_count: u32,
    /// Seconds each workload of the Cycle runs per cycle.
    stress_cycle_secs: u64,
    /// "Custom" chip of the cycle's workload duration ticked (never persisted).
    stress_cycle_custom: bool,
    /// Raw h/min/s of the cycle's custom workload duration while one of its fields is being edited.
    stress_cycle_dur_edit: Option<(u64, u64, u64)>,
    /// What was last selected in each picker category this session: its Cycle or one of its workloads (never
    /// persisted).
    last_in_category: HashMap<picker::Category, Choice>,
    forms: HashMap<String, FormState>,
    duration_secs: u64,
    /// "Custom" duration chip ticked (never persisted); a duration that matches no preset also counts as custom.
    duration_custom: bool,
    /// Worker threads: 0 (auto) except in smoke mode (never persisted, no control).
    threads: u32,
    /// Hardware GPU names in `device` order (see `workloads_gpu::gpu_names`); filled once at start.
    gpu_names: Vec<String>,
    pinning: Pinning,
    core_ids: Vec<u32>,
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
    abort: settings::AbortSettings,
    suite_abort: settings::AbortSettings,
    store_enabled: bool,
    db_path: std::path::PathBuf,
    window: WindowChoice,
    /// Page of the live monitor (never persisted).
    monitor_page: monitor::MonitorPage,
    /// Sensor types hidden on the run view's Graphs and Table pages; saved in the settings.
    hidden_sensors: monitor::HiddenSensors,
    last_error: Option<String>,
    /// The page `last_error` belongs to: the error of a failed Start is shown under that page's action bar only.
    last_error_page: View,
    scratch: Vec<Vec<PlotPoint>>,
    smoke: Option<SmokeState>,
    /// Label of the hardware configuration, shared by the Stress and Bench pages (never persisted).
    label: String,
    view: View,
    bench: BenchState,
    history: HistoryView,
    track: TrackView,
    track_reminder_days: f64,
    track_reminder: Option<String>,
    reminder_dismissed: bool,
    reminder_checked: bool,
    /// The running reminder query (on a worker thread) and the "Remind after" days it was started with.
    reminder_job: Option<(std::thread::JoinHandle<Option<String>>, f64)>,
    /// The reminder was asked for again while a query ran; recompute when it lands.
    reminder_dirty: bool,
    /// Drive letters offered by the "Drive to test" picker; None until the first storage form is shown.
    volumes: Option<Vec<platform::VolumeEntry>>,
    /// "Other folder…" of the drive picker ticked (never persisted); a folder that is no drive also shows it.
    other_folder: bool,
    was_running: bool,
    /// Finished steps of the running suite seen so far (0 outside a suite): a rise refreshes History and Track.
    suite_steps_seen: usize,
    settings_path: Option<std::path::PathBuf>,
    saved: Option<GuiSettings>,
    dirty_since: Option<Instant>,
    settings_error: Option<String>,
    /// False when the settings file is unreadable and could not be kept aside: nothing is written over it.
    save_settings: bool,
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
    /// Raw h/min/s of the Custom duration while one of its fields is being edited (never persisted); None re-splits
    /// `duration_secs`, which carries 75 min into 1 h 15 min once the edit is committed.
    dur_edit: Option<(u64, u64, u64)>,
    /// Why the PawnIO driver was not found when the app started; None when it is present or not probed.
    pawnio_missing: Option<String>,
}

/// Text of a duration: "1 h 05 min", "12 min 30 s", "45 s".
pub(crate) fn fmt_secs(secs: u64) -> String {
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

/// Preset durations of a stress run (seconds, button label).
const DURATION_PRESETS: &[(u64, &str)] = &[
    (60, "1 min"),
    (900, "15 min"),
    (1800, "30 min"),
    (3600, "1 h"),
    (7200, "2 h"),
    (14_400, "4 h"),
    (28_800, "8 h"),
    (43_200, "12 h"),
];

/// Whether the h/min/s fields show: the "Custom" chip is ticked or `secs` is none of the presets.
fn duration_is_custom(secs: u64, flag: bool) -> bool {
    flag || !DURATION_PRESETS.iter().any(|&(p, _)| p == secs)
}

/// The duration choice of a setup form: the preset chips and "Custom" with its h/min/s editor, bound to `secs`.
/// `custom_flag` is the Custom chip and `edit` the raw h/min/s while one of the fields is being edited (the caller
/// keeps both, never persisted); the next frame re-splits `secs`, which carries 75 min into 1 h 15 min.
fn duration_editor(
    ui: &mut egui::Ui,
    label: &str,
    secs: &mut u64,
    custom_flag: &mut bool,
    edit: &mut Option<(u64, u64, u64)>,
) {
    let custom = duration_is_custom(*secs, *custom_flag);
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        for &(preset, name) in DURATION_PRESETS {
            if ui.selectable_label(!custom && *secs == preset, name).clicked() {
                *secs = preset;
                *custom_flag = false;
            }
        }
        if ui.selectable_label(custom, "Custom").clicked() {
            *custom_flag = true;
        }
    });
    if duration_is_custom(*secs, *custom_flag) {
        ui.horizontal(|ui| {
            // The raw fields while one is being edited, else the carried split of the duration.
            let (mut h, mut m, mut s) = edit.unwrap_or_else(|| split_hms(*secs));
            let rh = ui.add(egui::DragValue::new(&mut h).range(0..=24).suffix(" h"));
            let rm = ui.add(egui::DragValue::new(&mut m).range(0..=1440).suffix(" min"));
            let rs = ui.add(egui::DragValue::new(&mut s).range(0..=86_400).suffix(" s"));
            if rh.changed() || rm.changed() || rs.changed() {
                *edit = Some((h, m, s));
                *secs = join_hms(h, m, s);
                // Keep the fields on screen when the edit lands on a preset value.
                *custom_flag = true;
            }
            // The edit is committed once no field is focused or dragged: the next frame re-splits (carries).
            let editing = [&rh, &rm, &rs].iter().any(|r| r.has_focus() || r.dragged());
            if !editing {
                *edit = None;
            }
        });
    } else {
        *edit = None;
    }
}

/// The Stress page's opening choice from ONE grouping: (index of the first listed workload or 0, the first part when it
/// has a Cycle). The benchmarks are not listed.
fn default_stress_choice(descriptors: &[Descriptor]) -> (usize, Option<picker::Category>) {
    let groups = picker::group_workloads(descriptors, &BTreeMap::new());
    let first = groups.first();
    let selected = first.and_then(|(_, rows)| rows.first().copied()).unwrap_or(0);
    (selected, first.map(|(c, _)| *c).filter(|c| c.has_cycle()))
}

/// Index of the first workload the Stress page lists (the benchmarks are not listed); 0 when there is none.
#[cfg(test)]
fn first_listed(descriptors: &[Descriptor]) -> usize {
    default_stress_choice(descriptors).0
}

/// `def` as the Stress page runs it: every step in stress mode and without repeats. The page has no bench mode, so a
/// suite step written for bench mode runs as a stress step; the CLI is unchanged.
fn stress_only(def: &suite::SuiteDef) -> suite::SuiteDef {
    let mut def = def.clone();
    for step in &mut def.steps {
        step.mode = Mode::Stress;
        step.repeats = None;
    }
    def
}

/// `stress_only` over a loaded suite.
fn stress_only_loaded(mut l: suite::Loaded) -> suite::Loaded {
    l.def = stress_only(&l.def);
    l
}

/// Whether the app lists `l`. A built-in suite whose steps are all bench mode (today `baseline`) is for the CLI: the
/// app runs benchmarks from the Bench page and runs every suite step in stress mode. A user suite is always listed,
/// also when all its steps say bench mode (`stress_only` turns them into stress steps). Call it on the suite as
/// loaded, before `stress_only`.
fn offered_in_app(l: &suite::Loaded) -> bool {
    let all_bench = !l.def.steps.is_empty() && l.def.steps.iter().all(|s| s.mode == Mode::Bench);
    !(l.source == suite::Source::Builtin && all_bench)
}

/// The suites the app lists (see `offered_in_app`), every step in stress mode, with the load notices. `dir` is the
/// user suite folder.
fn load_offered(dir: Option<&std::path::Path>) -> (Vec<suite::Loaded>, Vec<String>) {
    let (loaded, notices) = suite::load_all(dir);
    let suites = loaded.into_iter().filter(offered_in_app).map(stress_only_loaded).collect();
    (suites, notices)
}

/// The first sentence of `s`, trimmed: up to and including the first '.' that is followed by whitespace; the whole
/// trimmed text when there is none ("v1.5" does not end a sentence).
fn first_sentence(s: &str) -> &str {
    let s = s.trim();
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c == '.' && chars.peek().is_some_and(|&(_, n)| n.is_whitespace()) {
            return &s[..=i];
        }
    }
    s
}

/// One-line warnings the About tile shows under the description (write size, wear, data loss), by workload id. A test
/// checks each id is a built-in workload.
const ABOUT_WARNINGS: &[(&str, &str)] = &[("storage.sustained", "Writes a lot of data and wears the drive")];

/// The kept one-line warning of workload `id`, if any.
fn about_warning(id: &str) -> Option<&'static str> {
    ABOUT_WARNINGS.iter().find(|(w, _)| *w == id).map(|(_, text)| *text)
}

/// Duration column of the suite step grid: the duration and/or the iteration bound, then the step's idle baseline and
/// cooldown when it has them ("30 min + idle baseline 2 min + cooldown 5 min"), as `SuiteDef::estimated` counts them.
fn step_bound_text(step: &suite::StepDef) -> String {
    let mut parts = Vec::new();
    if !step.duration.is_zero() {
        parts.push(fmt_secs(step.duration.as_secs()));
    }
    if let Some(n) = step.iterations {
        parts.push(format!("{n} iterations"));
    }
    let mut text = if parts.is_empty() { "-".to_string() } else { parts.join(" or ") };
    if let Some(idle) = step.idle_before.filter(|d| !d.is_zero()) {
        text.push_str(&format!(" + idle baseline {}", fmt_secs(idle.as_secs())));
    }
    if let Some(cd) = step.cooldown.filter(|d| !d.is_zero()) {
        text.push_str(&format!(" + cooldown {}", fmt_secs(cd.as_secs())));
    }
    text
}

/// Suite report written to the default reports folder (runs on the export thread).
fn export_suite(db: &std::path::Path, id: i64, fmt: reportgen::Format) -> Result<std::path::PathBuf, String> {
    store::Store::open(db)
        .and_then(|s| reportgen::gather_suite(&s, id, true))
        .map_err(|e| format!("Suite {id}: {e}"))
        .and_then(|r| {
            let meta = reportgen::Meta::now();
            let content = reportgen::render_suite(&r, fmt, &meta);
            export::write(&reportgen::suite_stem(id, &meta), fmt, &content)
        })
}

/// How a suite step outcome is drawn (the monitor's colours; steps carry no hardware-check info, so no pass colour).
enum StepTone {
    Colour(egui::Color32),
    Weak,
    Plain,
}

fn step_outcome_colour(ui: &egui::Ui, o: &suite::StepOutcome) -> StepTone {
    use suite::StepOutcome as O;
    match o {
        O::CompletedWithErrors | O::Failed | O::StartFailed(_) => StepTone::Colour(theme::error(ui)),
        O::Aborted | O::Cancelled => StepTone::Colour(theme::warn(ui)),
        O::Skipped(_) | O::NotRun => StepTone::Weak,
        O::Completed => StepTone::Plain,
    }
}

/// Controller notes that only confirm a healthy setup (the store path, working telemetry, a working error source);
/// the suite header hides them. A deny-list: every other note, including unknown ones, is shown. The strings are the
/// ones `controller.rs` pushes.
pub(crate) fn is_info_note(n: &str) -> bool {
    n == "telemetry: off"
        || n.starts_with("store: ")
        || n.starts_with("telemetry: nvml (")
        || (n.starts_with("telemetry: ") && n.contains(" via PawnIO ("))
        || (n.starts_with("hw-errors: whea ") && n != "hw-errors: whea off, mca off" && !n.contains("likely blind"))
}

/// "cycle 2 of 3, workload 1 of 4": where step `k` of a cycle sits.
fn cycle_place(c: &crate::suite_run::CycleInfo, k: u32) -> String {
    let (cycle_no, at) = cycle::position_of(c.workloads, k);
    format!("cycle {cycle_no} of {}, workload {at} of {}", c.count, c.workloads)
}

/// The lines a cycle's header adds under its heading: what stopped it (the first step that failed, aborted, could not
/// start or ended with errors, with the run's own reason; or the workload the user stopped), the workloads this PC does
/// not support and, when nothing at all ran, why.
fn cycle_lines(ui: &mut egui::Ui, p: &SuiteProgress, c: &crate::suite_run::CycleInfo) {
    use suite::StepOutcome as O;
    let title = |k: u32| p.titles.get((k as usize).saturating_sub(1)).map_or("", String::as_str);
    let stopper = p.steps.iter().find(|r| {
        matches!(r.outcome, O::Failed | O::Aborted | O::StartFailed(_) | O::CompletedWithErrors | O::Cancelled)
    });
    if let Some(r) = stopper {
        let place = format!("Stopped during {} ({})", title(r.step), cycle_place(c, r.step));
        if matches!(r.outcome, O::Cancelled) {
            ui.label(place);
        } else {
            let text = match p.step_messages.get(&r.step) {
                Some(m) => format!("{place}: {m}"),
                None => place,
            };
            ui.add(egui::Label::new(egui::RichText::new(text).color(theme::error(ui))).wrap());
        }
    }
    let mut skipped: Vec<(&str, &str)> = Vec::new();
    for r in &p.steps {
        if let O::Skipped(msg) = &r.outcome {
            let name = title(r.step);
            if !skipped.iter().any(|(n, _)| *n == name) {
                skipped.push((name, msg.as_str()));
            }
        }
    }
    if !skipped.is_empty() {
        let list: Vec<String> = skipped.iter().map(|(n, m)| format!("{n} ({m})")).collect();
        ui.add(egui::Label::new(format!("Not supported here, skipped: {}", list.join(", "))).wrap());
    }
    let all_skipped = !p.steps.is_empty()
        && p.steps.len() == p.planned as usize
        && p.steps.iter().all(|r| matches!(r.outcome, O::Skipped(_)));
    if p.summary.is_some() && all_skipped {
        ui.label(format!("Nothing ran: no {} workload is supported on this PC.", c.part));
    }
}

/// The suite header of the Stress page: title line, per-step grid, warning notes. Returns the clicked export action
/// (only offered once a stored suite has ended). Reads `p` only; the caller holds the lock for the duration of the
/// call.
fn suite_header(ui: &mut egui::Ui, p: &SuiteProgress, export_enabled: bool) -> Option<export::ExportAction> {
    let finished = p.summary.is_some() || p.error.is_some();
    let cyc = p.cycle.as_ref();
    if let Some(s) = &p.summary {
        let wall = fmt_secs(s.wall_s.max(0.0).round() as u64);
        let stored = p.suite_id.map_or_else(|| "(not saved)".to_string(), |id| format!("(suite #{id})"));
        let what = match cyc {
            Some(c) => format!("Cycle {}", c.part),
            None => format!("Suite {}", p.name),
        };
        ui.heading(format!("{what}: {} in {wall} {stored}", crate::live::status_word(s.status)));
    } else if let Some((k, title)) = &p.current {
        match cyc {
            Some(c) => {
                ui.heading(format!("Cycle {} \u{2014} {}: {title}", c.part, cycle_place(c, *k)));
            }
            None => {
                ui.heading(format!("Suite {} \u{2014} step {k}/{}: {title}", p.name, p.planned));
            }
        }
    } else if p.error.is_some() {
        ui.heading(match cyc {
            Some(c) => format!("Cycle {}", c.part),
            None => format!("Suite {}", p.name),
        });
    } else {
        let what = match cyc {
            Some(c) => format!("Cycle {}", c.part),
            None => format!("Suite {}", p.name),
        };
        ui.heading(format!("{what} \u{2014} {}/{} steps done", p.steps.len(), p.planned));
    }
    if let Some(e) = &p.error {
        ui.colored_label(theme::error(ui), e);
    }
    if let Some(c) = cyc {
        cycle_lines(ui, p, c);
    } else {
        match suite_score(p) {
            Some(store::score::SuiteScore::Scored { score, caveat_steps, .. }) => {
                ui.label(egui::RichText::new(format!("Suite score {}", fmt_score(score))).size(20.0).strong());
                ui.weak(store::score::reference_note());
                if !caveat_steps.is_empty() {
                    ui.weak(format!("With caveats: {}", caveat_steps.join(", ")));
                }
            }
            Some(store::score::SuiteScore::NotScored(reason)) => {
                ui.weak(format!("Suite score \u{2014} ({reason})"));
            }
            None => {}
        }
    }
    egui::Grid::new("suite-progress-steps").striped(true).show(ui, |ui| {
        for k in 1..=p.planned {
            let i = (k - 1) as usize;
            match cyc {
                Some(c) => {
                    let (cycle_no, at) = cycle::position_of(c.workloads, k);
                    ui.label(format!("{cycle_no}.{at}"));
                }
                None => {
                    ui.label(k.to_string());
                }
            }
            ui.label(p.titles.get(i).map_or("", String::as_str));
            let rec = p.steps.iter().find(|r| r.step == k);
            match (rec, &p.current, p.checks.get(i)) {
                (Some(r), _, _) => {
                    let text = step_outcome_text(&r.outcome);
                    match step_outcome_colour(ui, &r.outcome) {
                        StepTone::Colour(c) => ui.colored_label(c, text),
                        StepTone::Weak => ui.weak(text),
                        StepTone::Plain => ui.label(text),
                    };
                }
                (None, Some((c, _)), _) if *c == k => {
                    ui.label("Running\u{2026}");
                }
                (None, _, Some(suite::StepCheck::Skipped(m))) => {
                    ui.label(egui::RichText::new(format!("Skipped: {m}")).weak());
                }
                _ => {
                    ui.label("");
                }
            }
            match p.step_scores.get(&k) {
                Some(s) if !matches!(s, store::score::RunScore::NotScored(store::score::NotScored::NotABenchmark)) => {
                    let (text, _, hover) = monitor::score_parts(s);
                    let text = if s.caveats().is_empty() { text } else { format!("{text} *") };
                    ui.label(text).on_hover_text(hover);
                }
                _ => {
                    ui.label("");
                }
            }
            ui.label(rec.and_then(|r| r.run_id).map_or_else(String::new, |id| format!("run #{id}")));
            ui.end_row();
        }
    });
    if p.step_scores.values().any(|s| !s.caveats().is_empty()) {
        ui.weak(store::score::CAVEAT_LEGEND);
    }
    for n in p.notes.iter().filter(|n| !is_info_note(n)) {
        ui.add(egui::Label::new(egui::RichText::new(n).weak()).wrap());
    }
    if finished && p.suite_id.is_some() { export::export_menu(ui, export_enabled, false) } else { None }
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
        let core_ids: Vec<u32> =
            platform::cached().topology.cores.iter().filter(|c| !c.lps.is_empty()).map(|c| c.id).collect();
        let (suites, suite_notices) = load_offered(suite::user_dir().as_deref());
        // The Stress page opens on the Cycle entry of its first part (the CPU tile) when that part has one.
        let (selected, stress_cycle_part) = default_stress_choice(&descriptors);
        Self {
            ctrl,
            descriptors,
            selected,
            stress_cycle_part,
            stress_cycle_count: cycle::DEFAULT_COUNT,
            stress_cycle_secs: cycle::DEFAULT_WORKLOAD_SECS,
            stress_cycle_custom: false,
            stress_cycle_dur_edit: None,
            last_in_category: HashMap::new(),
            forms,
            duration_secs: 60,
            duration_custom: false,
            threads: 0,
            gpu_names: workloads_gpu::gpu_names(),
            pinning: Pinning::None,
            core_sel: vec![true; core_ids.len()],
            core_ids,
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
            abort: settings::AbortSettings::default(),
            suite_abort: settings::AbortSettings::default(),
            store_enabled: true,
            db_path: default_db_path(),
            window: WindowChoice::Min1,
            monitor_page: monitor::MonitorPage::default(),
            hidden_sensors: monitor::HiddenSensors::default(),
            last_error,
            last_error_page: View::Stress,
            scratch: Vec::new(),
            smoke: smoke.map(|opts| SmokeState {
                opts,
                started_at: None,
                timeout: SMOKE_TIMEOUT,
                reported: false,
                timed_out_at: None,
                closed: false,
            }),
            label: String::new(),
            view: View::Stress,
            bench: BenchState::default(),
            history: HistoryView::new(),
            track: TrackView::new(),
            track_reminder_days: 7.0,
            track_reminder: None,
            reminder_dismissed: false,
            reminder_checked: false,
            reminder_job: None,
            reminder_dirty: false,
            volumes: None,
            other_folder: false,
            was_running: false,
            suite_steps_seen: 0,
            settings_path: None,
            saved: None,
            dirty_since: None,
            settings_error: None,
            save_settings: true,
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
            dur_edit: None,
            pawnio_missing: None,
        }
    }

    /// Applies loaded settings and enables persistence to `path`. Not used in smoke mode.
    pub fn with_settings(mut self, settings: GuiSettings, path: std::path::PathBuf) -> Self {
        let s = settings.sanitized();
        // A saved Cycle of a part that has one and workloads wins; else a saved workload (also in every settings file
        // written before the Cycle existed; a benchmark id, which the Stress page never lists, is ignored); else the
        // selection `new` made stays.
        let cycle_rows = s
            .stress_cycle_part
            .as_deref()
            .and_then(picker::Category::from_key)
            .filter(|c| c.has_cycle())
            .and_then(|c| {
                let groups = picker::group_workloads(&self.descriptors, &self.plugin_labels);
                groups.into_iter().find(|(g, rows)| *g == c && !rows.is_empty()).map(|(_, rows)| (c, rows[0]))
            });
        if let Some((part, first)) = cycle_rows {
            self.selected = first;
            self.stress_cycle_part = Some(part);
        } else if let Some(i) = s.workload_id.as_ref().and_then(|id| {
            self.descriptors.iter().position(|d| &d.id == id && !analysis::bench::is_benchmark(&d.id))
        }) {
            self.selected = i;
            self.stress_cycle_part = None;
        }
        self.stress_cycle_count = s.stress_cycle_count;
        self.stress_cycle_secs = s.stress_cycle_secs;
        // Pinning is not persisted: every restore starts on all cores.
        self.pinning = Pinning::None;
        self.duration_secs = s.duration_secs;
        self.cycle_dwell_secs = s.cycle_dwell_secs;
        self.load_ms = s.load_ms;
        self.idle_text = settings::idle_ms_text(&s.idle_ms);
        self.idle_ms = s.idle_ms.clone();
        self.idle_before_secs = s.idle_before_secs;
        self.cooldown_secs = s.cooldown_secs;
        self.abort = s.abort.clone();
        self.suite_abort = s.suite_abort.clone();
        self.store_enabled = s.store_enabled;
        self.window = s.window;
        self.track_reminder_days = s.track_reminder_days;
        self.run_kind = s.run_kind;
        self.selected_suite = s
            .suite_name
            .as_ref()
            .and_then(|n| self.suites.iter().position(|l| &l.def.name == n))
            .unwrap_or(0);
        // "Show window" is remembered per workload. An unknown id, a workload without that option or a field of
        // another kind is ignored.
        for id in &s.show_window {
            if let Some(f) = self.show_window_field_mut(id) {
                f.value = FieldValue::Bool(true);
            }
        }
        self.hidden_sensors = monitor::HiddenSensors::from_keys(s.hidden_sensors.iter().cloned());
        self.bench.stop_on_error = s.bench_stop_on_error;
        self.settings_path = Some(path);
        self.saved = Some(self.settings_snapshot());
        self
    }

    /// The "Show window" field (key "visible", a boolean) of workload `id`'s form, only when the screen shows that
    /// option for the workload.
    fn show_window_field_mut(&mut self, id: &str) -> Option<&mut Field> {
        if !options::shown(id)?.iter().any(|e| e.key == "visible") {
            return None;
        }
        self.forms
            .get_mut(id)?
            .fields
            .iter_mut()
            .find(|f| f.key == "visible" && matches!(f.value, FieldValue::Bool(_)))
    }

    /// Records `i` as the last workload selected in its category.
    fn remember_in_category(&mut self, i: usize) {
        if let Some(d) = self.descriptors.get(i) {
            self.last_in_category.insert(picker::workload_category(&d.id, d.class), Choice::Workload(i));
        }
    }

    /// Records what is selected now (the Cycle of its part, else the workload) as the last choice of its category.
    fn remember_current(&mut self) {
        match self.stress_cycle_part {
            Some(c) => {
                self.last_in_category.insert(c, Choice::Cycle);
            }
            None => self.remember_in_category(self.selected),
        }
    }

    /// Selects workload `i` (leaving a Cycle if one is selected); the pinning choice carries over unchanged. Entering a
    /// storage workload re-lists the drives.
    fn select_workload(&mut self, i: usize) {
        // The Stress page never selects a fixed benchmark (those run on the Bench page).
        if self.descriptors.get(i).is_none_or(|d| analysis::bench::is_benchmark(&d.id)) {
            return;
        }
        if (i != self.selected || self.stress_cycle_part.is_some()) && let Some(d) = self.descriptors.get(i) {
            // Entering a storage workload re-lists the drives (free space and removable drives change).
            if picker::workload_category(&d.id, d.class) == picker::Category::Storage {
                self.volumes = None;
            }
        }
        // `selected` may have been set directly (startup, settings, smoke), so the choice left is recorded here too.
        self.remember_current();
        self.stress_cycle_part = None;
        self.selected = i;
        self.remember_in_category(i);
    }

    /// Selects the Cycle entry of `cat` (a part with workloads and a Cycle). `selected` stays a workload of the part:
    /// the current one, else the one last selected there, else the first.
    fn select_cycle(&mut self, cat: picker::Category) {
        if !cat.has_cycle() {
            return;
        }
        let groups = picker::group_workloads(&self.descriptors, &self.plugin_labels);
        let Some((_, rows)) = groups.iter().find(|(c, _)| *c == cat) else {
            return;
        };
        self.remember_current();
        if !rows.contains(&self.selected) {
            self.selected = match self.last_in_category.get(&cat) {
                Some(Choice::Workload(i)) if rows.contains(i) => *i,
                _ => rows[0],
            };
        }
        self.stress_cycle_part = Some(cat);
        self.last_in_category.insert(cat, Choice::Cycle);
    }

    /// Shows `cat`: stays when it is the shown part, else the choice made there this session, else its Cycle, else
    /// (System, which has none) its first workload.
    fn select_category(&mut self, cat: picker::Category) {
        let groups = picker::group_workloads(&self.descriptors, &self.plugin_labels);
        let Some((_, rows)) = groups.iter().find(|(c, _)| *c == cat) else {
            return;
        };
        if rows.contains(&self.selected) {
            return;
        }
        match self.last_in_category.get(&cat).copied() {
            Some(Choice::Workload(i)) if rows.contains(&i) => self.select_workload(i),
            _ if cat.has_cycle() => self.select_cycle(cat),
            _ => self.select_workload(rows[0]),
        }
    }

    /// A click on a category tab: back to single-workload runs, on a workload of `cat`.
    fn pick_category(&mut self, cat: picker::Category) {
        self.run_kind = RunKind::Workload;
        self.select_category(cat);
    }

    /// The pinning a run of the selected workload gets: the user's `pinning` where core selection applies and the core
    /// list is known, else None.
    fn effective_pinning(&self) -> Pinning {
        match self.descriptors.get(self.selected) {
            // The screen shows PhysicalFirst as "All".
            Some(d) if pinning_applies(d) && !self.core_ids.is_empty() => match self.pinning {
                Pinning::PhysicalFirst => Pinning::None,
                p => p,
            },
            _ => Pinning::None,
        }
    }

    /// Shows `msg` in the nav bar (e.g. a settings file that could not be loaded).
    pub fn with_settings_error(mut self, msg: String) -> Self {
        self.settings_error = Some(msg);
        self
    }

    /// Never writes the settings file (it is unreadable and could not be kept aside).
    pub fn without_saving(mut self) -> Self {
        self.save_settings = false;
        self
    }

    /// Plugin discovery notices (shown in the nav bar) and provenance labels per plugin workload id.
    pub fn with_plugins(mut self, notices: Vec<String>, labels: BTreeMap<String, String>) -> Self {
        self.plugin_notices = notices;
        self.plugin_labels = labels;
        self
    }

    /// The launch-time PawnIO probe (`driver_open`, probe `error`): a missing driver adds an info line above Start. It
    /// never blocks a run. Not used in smoke mode.
    pub fn with_pawnio_status(mut self, driver_open: bool, error: Option<String>) -> Self {
        self.pawnio_missing = (!driver_open).then(|| error.unwrap_or_else(|| "not found".into()));
        self
    }

    /// Name shown in the workload picker: plugin workloads get a " (plugin)" suffix.
    fn workload_label(&self, d: &Descriptor) -> String {
        display_name(d, &self.plugin_labels)
    }

    /// Category the picker shows: the selected workload's (none for a benchmark, which the picker does not list).
    fn shown_category(&self) -> Option<picker::Category> {
        self.descriptors
            .get(self.selected)
            .filter(|d| !analysis::bench::is_benchmark(&d.id))
            .map(|d| picker::workload_category(&d.id, d.class))
    }

    /// The entries of the workload dropdown for the shown part: "Cycle" first when the part has one, then its
    /// workloads in picker order.
    fn picker_entries(&self) -> Vec<Choice> {
        let Some(shown) = self.shown_category() else {
            return Vec::new();
        };
        let rows = self.cycle_rows(shown);
        let cycle = (shown.has_cycle() && !rows.is_empty()).then_some(Choice::Cycle);
        cycle.into_iter().chain(rows.into_iter().map(Choice::Workload)).collect()
    }

    /// Ids of the workloads whose "Show window" option is shown and ticked, sorted.
    fn show_window_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .forms
            .iter()
            .filter(|(id, form)| {
                options::shown(id).is_some_and(|l| l.iter().any(|e| e.key == "visible"))
                    && form.fields.iter().any(|f| f.key == "visible" && f.value == FieldValue::Bool(true))
            })
            .map(|(id, _)| id.clone())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    fn settings_snapshot(&self) -> GuiSettings {
        GuiSettings {
            version: 1,
            workload_id: self.descriptors.get(self.selected).map(|d| d.id.clone()),
            stress_cycle_part: self.stress_cycle_part.map(|c| c.key().to_string()),
            stress_cycle_count: self.stress_cycle_count,
            stress_cycle_secs: self.stress_cycle_secs,
            duration_secs: self.duration_secs,
            cycle_dwell_secs: self.cycle_dwell_secs,
            load_ms: self.load_ms,
            idle_ms: self.idle_ms.clone(),
            idle_before_secs: self.idle_before_secs,
            cooldown_secs: self.cooldown_secs,
            abort: self.abort.clone(),
            suite_abort: self.suite_abort.clone(),
            store_enabled: self.store_enabled,
            window: self.window,
            track_reminder_days: self.track_reminder_days,
            run_kind: self.run_kind,
            suite_name: self.suites.get(self.selected_suite).map(|l| l.def.name.clone()),
            show_window: self.show_window_ids(),
            hidden_sensors: self.hidden_sensors.keys(),
            bench_stop_on_error: self.bench.stop_on_error,
        }
    }

    /// Rescans the suite folder; the selection stays on the same suite name (else the first).
    fn reload_suites(&mut self) {
        let name = self.suites.get(self.selected_suite).map(|l| l.def.name.clone());
        let (suites, notices) = load_offered(suite::user_dir().as_deref());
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
    #[cfg(test)]
    fn suite_start_enabled(&self) -> bool {
        self.suite_blocker().is_none()
    }

    /// Why Start is disabled in Suite mode, or None when it is allowed.
    fn suite_blocker(&self) -> Option<String> {
        if let Some(reason) = self.benchmark_blocker() {
            return Some(reason);
        }
        if self.ctrl.is_running() {
            return Some("Run in progress".into());
        }
        if self.history.is_importing() {
            return Some(IMPORTING.into());
        }
        if let Some(reason) = self.label_blocker() {
            return Some(reason);
        }
        let Some(def) = self.suites.get(self.selected_suite).map(|l| &l.def) else {
            return Some("No suite selected".into());
        };
        // A blank Label field leaves the suite's own label in force: it must pass the label rule too.
        if self.label.trim().is_empty()
            && let Some(why) = def.label.as_deref().and_then(bench_view::label_error)
        {
            return Some(format!("Invalid label in suite {}: {why}", def.title()));
        }
        let Some((_, checks)) = self.suite_checks.as_ref().filter(|(i, _)| *i == self.selected_suite) else {
            return Some("Checking the suite\u{2026}".into());
        };
        let k = checks.iter().position(|c| matches!(c, suite::StepCheck::Invalid(_)))?;
        Some(format!("Step {} is invalid", k + 1))
    }

    /// The params a run of `d` gets from `form`: only the options the screen shows (`options::shown`; None = all
    /// fields) come from the form, every other field is sent at its schema default. A GPU option is hidden (device
    /// -1) unless 2+ GPUs exist, and with 2+ GPUs an index outside the GPU list is sent as -1.
    fn run_params(&self, d: &Descriptor, form: &FormState) -> Result<serde_json::Value, Vec<String>> {
        let Some(list) = options::shown(&d.id) else {
            return form.build_params();
        };
        let gpus = self.gpu_names.len();
        let keys: Vec<&str> =
            list.iter().filter(|e| gpus >= 2 || !matches!(e.widget, Widget::Gpu)).map(|e| e.key).collect();
        let mut params = form.build_params_shown(Some(&keys))?;
        if gpus >= 2 {
            for e in list.iter().filter(|e| matches!(e.widget, Widget::Gpu)) {
                if let Some(v) = params.get_mut(e.key) {
                    let in_range = v.as_i64().is_some_and(|i| i == -1 || usize::try_from(i).is_ok_and(|i| i < gpus));
                    if !in_range {
                        *v = serde_json::Value::from(-1);
                    }
                }
            }
        }
        Ok(params)
    }

    /// The plan of the selected part's Cycle: the part's dropdown workloads, each with the params its own Stress form
    /// holds now. The Start button, the start blocker and the tests all build it here. None for a part without a Cycle
    /// or without workloads; `Err` names the first workload whose form has errors.
    fn cycle_plan(&self, part: picker::Category) -> Option<Result<cycle::CyclePlan, String>> {
        cycle::plan_for(
            part,
            &self.descriptors,
            &self.plugin_labels,
            self.stress_cycle_count,
            self.stress_cycle_secs,
            |d| match self.forms.get(&d.id) {
                Some(form) => self.run_params(d, form),
                None => Err(vec!["Options unavailable".to_string()]),
            },
        )
    }

    /// Starts the selected Cycle (the caller checked `start_blocker`): the page's label, room temperature and abort
    /// limits go with it, like a suite's. A plan that cannot be built is left to the blocker.
    fn start_cycle(&mut self, part: picker::Category) {
        let opts = self.run_options();
        self.start_cycle_with(part, &opts);
    }

    /// `start_cycle` with the sources and storage given (tests pass synthetic telemetry and no store).
    fn start_cycle_with(&mut self, part: picker::Category, opts: &RunOptions) {
        let Some(Ok(plan)) = self.cycle_plan(part) else {
            return;
        };
        let label = store::normalize_label(&self.label).ok().flatten();
        let ambient_c = self.ambient_on.then_some(self.ambient_c);
        self.suite_export_result = None;
        self.suite_export = None;
        self.last_error = self.ctrl.start_cycle_async(plan, label, ambient_c, self.abort.to_overlay(), opts).err();
        self.last_error_page = View::Stress;
    }

    /// Why Start is disabled by the Label field: the one label rule refuses the text (None when it is allowed or
    /// blank).
    fn label_blocker(&self) -> Option<String> {
        bench_view::label_error(&self.label).map(|e| format!("Invalid label: {e}"))
    }

    /// `start` with the Label field's error as its hover while that is why it is disabled.
    fn start_hover(&self, start: egui::Response) -> egui::Response {
        match bench_view::label_error(&self.label) {
            Some(why) => start.on_disabled_hover_text(why),
            None => start,
        }
    }

    /// Why the Stress page cannot start while the Bench page's run is active: a benchmark is running.
    fn benchmark_blocker(&self) -> Option<String> {
        (self.ctrl.is_running() && self.live_is_benchmark()).then(|| "A benchmark is running (Bench page)".to_string())
    }

    /// Why Start is disabled on the Bench page, or None when Start is allowed.
    fn bench_blocker(&self) -> Option<String> {
        if self.ctrl.is_running() {
            return Some(if self.live_is_benchmark() {
                "Run in progress".to_string()
            } else {
                "A stress run is in progress (Stress page)".to_string()
            });
        }
        if self.history.is_importing() {
            return Some(IMPORTING.to_string());
        }
        if let Some(reason) = self.label_blocker() {
            return Some(reason);
        }
        let id = self.bench.def().id;
        if !self.descriptors.iter().any(|d| d.id == id) {
            return Some("Not available on this system".to_string());
        }
        None
    }

    /// Why Start is disabled for the current run kind, or None when Start is allowed. The Start button is enabled iff
    /// this returns None. In Suite kind `ensure_suite_checks` must have run first.
    fn start_blocker(&self) -> Option<String> {
        if self.run_kind == RunKind::Suite {
            return self.suite_blocker();
        }
        if let Some(reason) = self.benchmark_blocker() {
            return Some(reason);
        }
        if self.ctrl.is_running() {
            return Some("Run in progress".into());
        }
        if self.history.is_importing() {
            return Some(IMPORTING.into());
        }
        if let Some(reason) = self.label_blocker() {
            return Some(reason);
        }
        if let Some(part) = self.stress_cycle_part {
            // The hidden single-workload settings (pinning, cores, transitions, soak) do not apply to a cycle.
            return match self.cycle_plan(part) {
                None => Some(cycle::NO_WORKLOADS.to_string()),
                Some(Err(e)) => Some(e),
                Some(Ok(plan)) => plan.blocker(),
            };
        }
        let Some(d) = self.descriptors.get(self.selected) else {
            return Some("No workload selected".into());
        };
        let Some(form) = self.forms.get(&d.id) else {
            return Some("Options unavailable".into());
        };
        if let Err(errs) = self.run_params(d, form) {
            return Some(format!("Invalid option: {}", errs.first().map_or("", String::as_str)));
        }
        let cores_wanted = matches!(self.effective_pinning(), Pinning::Cores | Pinning::CoreCycle);
        if cores_wanted && !self.core_sel.iter().any(|s| *s) {
            return Some("Select at least one core".into());
        }
        if self.transitions && settings::parse_idle_ms(&self.idle_text).is_err() {
            return Some("Invalid idle list (Advanced \u{203a} Load transitions)".into());
        }
        if self.soak && self.idle_before_secs + self.cooldown_secs == 0 {
            return Some("Set an idle baseline or a cooldown (Advanced \u{203a} Soak phases)".into());
        }
        None
    }

    /// Number of Advanced-section settings that differ from their defaults for the current run kind.
    fn advanced_changed(&self) -> usize {
        let common = [self.ambient_on, !self.store_enabled];
        let n = common.into_iter().filter(|c| *c).count();
        if self.run_kind == RunKind::Suite {
            n + usize::from(self.suite_abort.enabled_count() > 0)
        } else if self.stress_cycle_part.is_some() {
            // A cycle has no transitions or soak phases.
            n + usize::from(self.abort.enabled_count() > 0)
        } else {
            n + [self.transitions, self.soak, self.abort.enabled_count() > 0].into_iter().filter(|c| *c).count()
        }
    }

    /// Writes the suite report on its own thread; `logic` reaps it.
    fn start_suite_export(&mut self, id: i64, fmt: reportgen::Format) {
        if self.suite_export.is_some() {
            return;
        }
        let db = self.db_path.clone();
        match std::thread::Builder::new().name("gui-suite-export".into()).spawn(move || export_suite(&db, id, fmt)) {
            Ok(h) => self.suite_export = Some(h),
            Err(e) => self.suite_export_result = Some(Err(format!("Cannot start the export: {e}"))),
        }
    }

    /// Recomputes the nav-bar "baseline overdue" reminder (default label only) on a worker thread; `poll_reminder`
    /// applies it. No-op without a settings path (smoke and test apps) and after the user dismissed it. Asked again
    /// while a query runs, it recomputes once that one lands.
    fn refresh_reminder(&mut self) {
        if self.settings_path.is_none() || self.reminder_dismissed {
            return;
        }
        if self.reminder_job.is_some() {
            self.reminder_dirty = true;
            return;
        }
        let db = self.db_path.clone();
        let days = self.track_reminder_days;
        let workloads = workload_names(&self.descriptors, &self.plugin_labels);
        let now = chrono::Utc::now();
        // Best-effort hint: a failed spawn leaves the reminder as it was.
        if let Ok(h) = std::thread::Builder::new().name("gui-reminder".into()).spawn(move || {
            track_view::overdue_check(&db, store::DEFAULT_TRACK_LABEL, days, now, &workloads)
        }) {
            self.reminder_job = Some((h, days));
        }
    }

    /// Applies a finished reminder query unless the reminder was dismissed or its days changed meanwhile, then reruns
    /// it when it was asked for again. True while a query still runs.
    fn poll_reminder(&mut self) -> bool {
        if !self.reminder_job.as_ref().is_some_and(|(h, _)| h.is_finished()) {
            return self.reminder_job.is_some();
        }
        if let Some((h, days_used)) = self.reminder_job.take() {
            let r = h.join().unwrap_or(None);
            if !self.reminder_dismissed && self.settings_path.is_some() && days_used == self.track_reminder_days {
                self.track_reminder = r;
            }
        }
        if self.reminder_dirty {
            self.reminder_dirty = false;
            self.refresh_reminder();
        }
        self.reminder_job.is_some()
    }

    /// Waits until the running reminder query has finished (tests); false on timeout. `poll_reminder` applies it.
    #[cfg(test)]
    fn wait_reminder(&mut self, timeout: Duration) -> bool {
        let t0 = Instant::now();
        while self.reminder_job.as_ref().is_some_and(|(h, _)| !h.is_finished()) {
            if t0.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        true
    }

    /// Debounced save of changed settings (no-op without a settings path).
    fn persist_settings(&mut self, ctx: &egui::Context) {
        let Some(path) = &self.settings_path else { return };
        let snap = self.settings_snapshot();
        if !self.save_settings || Some(&snap) == self.saved.as_ref() {
            self.dirty_since = None;
            return;
        }
        let since = *self.dirty_since.get_or_insert_with(Instant::now);
        if since.elapsed() >= SETTINGS_DEBOUNCE {
            if let Err(e) = settings::save(path, &snap) {
                self.settings_error = Some(format!("Settings not saved\n{e}"));
            }
            self.saved = Some(snap);
            self.dirty_since = None;
        } else {
            ctx.request_repaint_after(SETTINGS_DEBOUNCE);
        }
    }

    /// Starts a run without waiting for it: the sensors, the store and the engine are set up on a starter thread and
    /// `logic` picks up a failure (`take_start_error`). `last_error` holds what is known at once.
    fn start_run(&mut self, spec: RunSpec, opts: RunOptions) {
        self.begin_run(spec, opts, false);
    }

    /// `start_run`, blocking until the run is up or has failed when `blocking` (the smoke test).
    fn begin_run(&mut self, spec: RunSpec, opts: RunOptions, blocking: bool) {
        self.suite_export_result = None;
        self.suite_export = None;
        let is_bench = analysis::bench::is_benchmark(&spec.workload_id);
        self.last_error = if blocking {
            self.ctrl.start_with(spec, &opts).err()
        } else {
            self.ctrl.start_async(spec, &opts).err()
        };
        self.last_error_page = if is_bench { View::Bench } else { View::Stress };
    }

    /// Sources and storage of a GUI run: every source on Auto, the default PawnIO module folder, stored unless
    /// "Save run to history" is off.
    fn run_options(&self) -> RunOptions {
        RunOptions {
            telemetry: TelemetryChoice::Auto,
            hw_errors: HwErrorsChoice::Auto,
            store_path: self.store_enabled.then(|| self.db_path.clone()),
            module_dir: None,
        }
    }

    /// The selected suite as a Start runs it: its own label under the one label rule (trimmed, None when blank), so
    /// the label a run stores is never the raw text of the suite file. Only a valid label reaches here (`suite_blocker`
    /// refuses the rest); a Label field override is passed separately (`suite_start_args`).
    fn suite_for_start(&self) -> Option<suite::SuiteDef> {
        let mut def = self.suites.get(self.selected_suite)?.def.clone();
        def.label = def.label.as_deref().and_then(|l| store::normalize_label(l).ok().flatten());
        Some(def)
    }

    /// What a suite Start passes besides the suite: the label (the one label rule: trimmed, None when blank), the
    /// room temperature when ticked and the extra abort limits (None when none is on).
    fn suite_start_args(&self) -> (Option<String>, Option<f64>, Option<suite::AbortDef>) {
        let label = store::normalize_label(&self.label).ok().flatten();
        (label, self.ambient_on.then_some(self.ambient_c), self.suite_abort.to_overlay())
    }

    /// The single run the page starts; None while a Cycle is selected (a cycle starts through `start_cycle`).
    fn build_spec(&self) -> Option<RunSpec> {
        if self.stress_cycle_part.is_some() {
            return None;
        }
        let d = self.descriptors.get(self.selected)?;
        let params = self.run_params(d, self.forms.get(&d.id)?).ok()?;
        let mut spec = RunSpec::new(d.id.clone(), Mode::Stress);
        spec.params = params;
        spec.duration = Duration::from_secs(self.duration_secs);
        spec.threads = self.threads;
        let pinning = self.effective_pinning();
        spec.pinning = pinning;
        spec.abort = self.abort.to_limits();
        spec.label = store::normalize_label(&self.label).ok().flatten();
        spec.ambient_c = self.ambient_on.then_some(self.ambient_c);
        if matches!(pinning, Pinning::Cores | Pinning::CoreCycle) {
            spec.cores = selected_core_ids(&self.core_ids, &self.core_sel);
            if spec.cores.is_empty() {
                return None;
            }
        }
        if pinning == Pinning::CoreCycle {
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

    /// Whether the live run is a benchmark (started on the Bench page); false while a suite is in progress or shown.
    /// Never call it while a `LiveRun` guard is held.
    fn live_is_benchmark(&self) -> bool {
        if self.ctrl.suite_progress().is_some() {
            return false;
        }
        let Some(live) = self.ctrl.live() else {
            return false;
        };
        // The controller seeds the live run's id from the spec, so this holds from the moment of Start.
        let id = lock_live(&live).workload_id.clone();
        analysis::bench::is_benchmark(&id)
    }

    /// The Stress page: the setup panel and the monitor of the stress run or suite the page started.
    fn stress_view(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("setup")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| {
                self.setup_panel(ui);
            });
        let bench_live = self.live_is_benchmark();
        egui::CentralPanel::default().show(ui, |ui| {
            let progress = self.ctrl.suite_progress();
            let live = if bench_live { None } else { self.ctrl.live() };
            if progress.is_none() && live.is_none() {
                return;
            }
            if let Some(p) = &progress {
                let max_h = if live.is_some() { ui.available_height() * 0.4 } else { ui.available_height() };
                let mut start = None;
                egui::ScrollArea::vertical()
                    .id_salt("suite-header-scroll")
                    .max_height(max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let click = suite_header(ui, &lock_suite(p), self.suite_export.is_none());
                        let id = lock_suite(p).suite_id;
                        if let (Some(export::ExportAction::Report(fmt)), Some(id)) = (click, id) {
                            start = Some((id, fmt));
                        }
                        if self.suite_export.is_some() {
                            ui.weak("Exporting suite report\u{2026}");
                        }
                        export::result_ui(ui, &self.suite_export_result);
                    });
                if let Some((id, fmt)) = start {
                    self.start_suite_export(id, fmt);
                }
                ui.separator();
            }
            if let Some(live) = &live {
                let guard = lock_live(live);
                monitor::ui(
                    ui,
                    &guard,
                    &mut self.monitor_page,
                    &mut self.window,
                    &mut self.hidden_sensors,
                    &mut self.scratch,
                );
            }
        });
    }

    /// The Bench page: the setup panel and the monitor of the benchmark the page started.
    fn bench_view(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("bench-setup")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| {
                self.bench_panel(ui);
            });
        let bench_live = self.live_is_benchmark();
        egui::CentralPanel::default().show(ui, |ui| {
            if !bench_live {
                return;
            }
            if let Some(live) = self.ctrl.live() {
                let guard = lock_live(&live);
                monitor::ui(
                    ui,
                    &guard,
                    &mut self.monitor_page,
                    &mut self.window,
                    &mut self.hidden_sensors,
                    &mut self.scratch,
                );
            }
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
            let spec = if let Some(def) = analysis::bench::bench_def(&sm.opts.workload_id) {
                // A fixed benchmark runs on the Bench page with its own setup; the run may take as long as its cap
                // (per part, per repeat) on top of the usual allowance.
                self.view = View::Bench;
                self.bench.selected = BENCHMARKS.iter().position(|b| b.id == def.id).unwrap_or(0);
                sm.timeout = SMOKE_TIMEOUT + Duration::from_secs(run_duration_secs(def) * u64::from(BENCH_REPEATS));
                bench_view::bench_spec(def, &self.bench, self.gpu_names.len(), &self.label)
            } else {
                self.stress_cycle_part = None;
                self.selected = idx;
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
                spec
            };
            self.begin_run(spec, RunOptions::default(), true);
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
        if sm.timed_out_at.is_none() && t0.elapsed() > sm.timeout {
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

    /// A tab was clicked. Opening History or Track refreshes it (History keeps the page it was left on); clicking the
    /// History tab while it is open goes back to its run list.
    fn open_tab(&mut self, view: View) {
        let before = self.view;
        self.view = view;
        match view {
            View::History => {
                if before == View::History {
                    self.history.show_list();
                }
                self.history.mark_stale();
            }
            View::Track => self.track.mark_stale(),
            View::Stress | View::Bench => {}
        }
        if view != before {
            self.refresh_reminder();
        }
    }

    /// The History filter groups: the picker's categories, then the benchmarks (runs of their own, in `BENCHMARKS`
    /// order) when any is registered.
    fn history_groups(&self) -> Vec<(&'static str, Vec<usize>)> {
        let picked = picker::group_workloads(&self.descriptors, &self.plugin_labels);
        let mut groups: Vec<(&'static str, Vec<usize>)> = picked.iter().map(|(c, v)| (c.label(), v.clone())).collect();
        let benches: Vec<usize> =
            BENCHMARKS.iter().filter_map(|b| self.descriptors.iter().position(|d| d.id == b.id)).collect();
        if !benches.is_empty() {
            groups.push((BENCH_GROUP, benches));
        }
        groups
    }

    /// Notes the run state of this frame: History and Track refresh when a run ends, and when a step of a running
    /// suite finishes (`suite_steps` counts the finished steps of the running suite, 0 outside one).
    fn note_run_state(&mut self, running: bool, suite_steps: usize) {
        let step_finished = suite_steps > self.suite_steps_seen;
        self.suite_steps_seen = suite_steps;
        if step_finished {
            self.history.mark_stale();
            self.track.mark_stale();
        }
        if self.was_running && !running {
            self.history.mark_stale();
            self.track.mark_stale();
            self.refresh_reminder();
        }
        self.was_running = running;
    }

    /// The navigation bar: view tabs, run state and the settings / startup / track notices.
    fn nav_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let mut clicked = None;
            let tabs = [
                (View::Stress, "Stress"),
                (View::Bench, "Bench"),
                (View::History, "History"),
                (View::Track, "Track"),
            ];
            for (view, name) in tabs {
                if ui.selectable_label(self.view == view, name).clicked() {
                    clicked = Some(view);
                }
            }
            if let Some(view) = clicked {
                self.open_tab(view);
            }
            if ui.ctx().input(|i| !i.raw.hovered_files.is_empty()) {
                ui.strong("Drop to import");
            }
            if self.ctrl.is_running() {
                ui.weak("● Running");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(msg) = &self.settings_error {
                    let clear = ui.small_button("✕").clicked();
                    let first = msg.lines().next().unwrap_or_default();
                    ui.colored_label(theme::warn(ui), ellipsize(first, SETTINGS_ERROR_CHARS))
                        .on_hover_text(msg.as_str());
                    if clear {
                        self.settings_error = None;
                    }
                }
                if !self.plugin_notices.is_empty() {
                    let clear = ui.small_button("✕").clicked();
                    let text = match self.plugin_notices.as_slice() {
                        [one] => ellipsize(one.lines().next().unwrap_or_default(), STARTUP_NOTICE_CHARS).into_owned(),
                        many => format!("{} startup problems", many.len()),
                    };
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
                    let text = egui::RichText::new(ellipsize(&msg, REMINDER_CHARS)).color(theme::warn(ui));
                    let resp = ui
                        .add(egui::Label::new(text).sense(egui::Sense::click()))
                        .on_hover_text(msg.as_str());
                    if resp.clicked() {
                        self.view = View::Track;
                        self.track.mark_stale();
                    }
                }
            });
        });
    }

    fn setup_panel(&mut self, ui: &mut egui::Ui) {
        let running = self.ctrl.is_running();
        egui::Panel::bottom("setup-actions").resizable(false).show(ui, |ui| {
            if !running {
                let limits = match self.run_kind {
                    RunKind::Suite => self.suite_abort.enabled_count() > 0,
                    _ => self.abort.enabled_count() > 0,
                };
                self.pawnio_line(ui, limits);
            }
            self.action_bar(ui);
        });
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_enabled_ui(!running, |ui| {
                self.setup_form(ui);
            });
        });
    }

    /// The PawnIO info line above Start: (line, hover, warn colour). Only inform: a missing driver never blocks a run
    /// (the GUI runs telemetry and hardware errors on Auto). None when the driver is present or was not probed.
    /// `page_has_limits`: a temperature or power abort limit is on, which needs a sensor the missing driver takes away.
    fn pawnio_info(&self, page_has_limits: bool) -> Option<(String, String, bool)> {
        let reason = self.pawnio_missing.as_ref()?;
        let mut hover = format!(
            "PawnIO driver not found ({reason}). Runs still start, without CPU temperature, power and clock sensors \
             and without MCA error polling; WHEA error checks still run. Install PawnIO 2.2.0 or newer from \
             https://pawnio.eu/. (Checked when the app started.)"
        );
        if page_has_limits {
            hover.push_str(
                " A temperature or power abort limit needs a matching sensor; without one the run will not start.",
            );
        }
        Some(("CPU sensors unavailable \u{2014} install PawnIO".to_string(), hover, page_has_limits))
    }

    /// Draws `pawnio_info` as one line (above the action bar).
    fn pawnio_line(&self, ui: &mut egui::Ui, page_has_limits: bool) {
        if let Some((line, hover, warn)) = self.pawnio_info(page_has_limits) {
            let text = egui::RichText::new(line);
            let resp = if warn { ui.label(text.color(theme::warn(ui))) } else { ui.label(text.weak()) };
            resp.on_hover_text(hover);
        }
    }

    /// The sticky bottom bar of the setup panel: Start (primary) and Stop, the reason Start is disabled and the last
    /// start error.
    fn action_bar(&mut self, ui: &mut egui::Ui) {
        // Stop is for a run this page owns: the Bench page stops a benchmark.
        let owns_run = self.ctrl.is_running() && !self.live_is_benchmark();
        if self.run_kind == RunKind::Suite {
            self.ensure_suite_checks();
        }
        let blocker = self.start_blocker();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let start = theme::primary_button(ui, "Start");
            let start = self.start_hover(ui.add_enabled(blocker.is_none(), start));
            if start.clicked() {
                if self.run_kind == RunKind::Suite {
                    if let Some(def) = self.suite_for_start() {
                        let (label, ambient_c, overlay) = self.suite_start_args();
                        let opts = self.run_options();
                        self.suite_export_result = None;
                        self.suite_export = None;
                        self.last_error = self.ctrl.start_suite_async(def, label, ambient_c, overlay, &opts).err();
                        self.last_error_page = View::Stress;
                    }
                } else if let Some(part) = self.stress_cycle_part {
                    self.start_cycle(part);
                } else if let Some(spec) = self.build_spec() {
                    let opts = self.run_options();
                    self.start_run(spec, opts);
                }
            }
            if ui.add_enabled(owns_run, egui::Button::new("Stop").min_size(egui::vec2(70.0, 30.0))).clicked() {
                self.ctrl.stop();
            }
        });
        self.reason_and_error(ui, blocker.as_deref(), View::Stress);
        ui.add_space(4.0);
    }

    /// The bottom bar of the Bench page: Start (primary) and Stop, the reason Start is disabled and the last start
    /// error.
    fn bench_action_bar(&mut self, ui: &mut egui::Ui) {
        let owns_run = self.ctrl.is_running() && self.live_is_benchmark();
        let blocker = self.bench_blocker();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let start = theme::primary_button(ui, "Start");
            let start = self.start_hover(ui.add_enabled(blocker.is_none(), start));
            if start.clicked() {
                let spec = bench_view::bench_spec(self.bench.def(), &self.bench, self.gpu_names.len(), &self.label);
                let opts = self.run_options();
                self.start_run(spec, opts);
            }
            if ui.add_enabled(owns_run, egui::Button::new("Stop").min_size(egui::vec2(70.0, 30.0))).clicked() {
                self.ctrl.stop();
            }
        });
        self.reason_and_error(ui, blocker.as_deref(), View::Bench);
        ui.add_space(4.0);
    }

    /// The Bench page's setup panel: the form (disabled while any run is active) above the sticky action bar.
    fn bench_panel(&mut self, ui: &mut egui::Ui) {
        let running = self.ctrl.is_running();
        egui::Panel::bottom("bench-actions").resizable(false).show(ui, |ui| {
            if !running {
                self.pawnio_line(ui, false);
            }
            self.bench_action_bar(ui);
        });
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_enabled_ui(!running, |ui| {
                bench_view::setup_form(
                    ui,
                    &mut self.bench,
                    &self.gpu_names,
                    &mut self.volumes,
                    &mut self.label,
                    &mut self.store_enabled,
                );
            });
        });
    }

    /// The reason Start is disabled (a plain "Run in progress" is not repeated: the disabled Start, the enabled Stop
    /// and the nav "Running" already say it) and the last start error when it belongs to `page`, under the buttons of
    /// that page's action bar.
    fn reason_and_error(&self, ui: &mut egui::Ui, blocker: Option<&str>, page: View) {
        if let Some(reason) = blocker {
            let shown = ellipsize(reason, 70).into_owned();
            let hover = if reason.starts_with("Invalid option") {
                Some(
                    self.descriptors
                        .get(self.selected)
                        .and_then(|d| self.run_params(d, self.forms.get(&d.id)?).err())
                        .map_or_else(|| reason.to_string(), |errs| errs.join("\n")),
                )
            } else {
                // Only a cut line needs its full text on hover.
                (shown != reason).then(|| reason.to_string())
            };
            // The disabled Start, the enabled Stop and the nav "Running" already say a run is active.
            if reason != "Run in progress" {
                let resp = ui.add(egui::Label::new(egui::RichText::new(shown).color(theme::warn(ui))).wrap());
                if let Some(h) = hover {
                    resp.on_hover_text(h);
                }
            }
        }
        if let Some(e) = self.last_error.clone().filter(|_| self.last_error_page == page) {
            let (cause, action) = error_lines(&e);
            ui.add(egui::Label::new(egui::RichText::new(cause).color(theme::error(ui))).wrap()).on_hover_text(e);
            if let Some(action) = action {
                ui.add(egui::Label::new(action).wrap());
            }
        }
    }

    /// The "About this run" tile directly under the workload or suite picker: the first sentence of the description
    /// and, for a workload, what it stresses. Nothing is drawn when there is nothing to show.
    fn about_tile(&self, ui: &mut egui::Ui) {
        if self.run_kind == RunKind::Suite {
            let Some(def) = self.suites.get(self.selected_suite).map(|l| &l.def) else {
                return;
            };
            let about = first_sentence(&def.description);
            if !about.is_empty() {
                monitor::card(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(about).weak()).wrap());
                });
            }
            return;
        }
        if let Some(part) = self.stress_cycle_part {
            let rows = self.cycle_rows(part);
            if rows.is_empty() {
                return;
            }
            let names: Vec<String> = rows.iter().map(|&i| self.workload_label(&self.descriptors[i])).collect();
            monitor::card(ui, |ui| {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!(
                            "Runs each {} workload in turn: {}.",
                            part.label(),
                            names.join(", ")
                        ))
                        .weak(),
                    )
                    .wrap(),
                );
                for (&i, name) in rows.iter().zip(&names) {
                    if let Some(w) = about_warning(&self.descriptors[i].id) {
                        let text = egui::RichText::new(format!("{name}: {w}")).color(theme::warn(ui));
                        ui.add(egui::Label::new(text).wrap());
                    }
                }
            });
            return;
        }
        let Some(cur) = self.descriptors.get(self.selected) else {
            return;
        };
        let about = first_sentence(&cur.description);
        let warning = about_warning(&cur.id);
        if about.is_empty() && cur.stresses.is_empty() && warning.is_none() {
            return;
        }
        monitor::card(ui, |ui| {
            if !about.is_empty() {
                ui.add(egui::Label::new(egui::RichText::new(about).weak()).wrap());
            }
            if !cur.stresses.is_empty() {
                ui.add(egui::Label::new(format!("Stresses: {}", cur.stresses.join(" · "))).wrap());
            }
            if let Some(w) = warning {
                ui.add(egui::Label::new(egui::RichText::new(w).color(theme::warn(ui))).wrap());
            }
        });
    }

    /// The setup form while the Cycle of `part` is selected: what runs, how many cycles, how long each workload runs,
    /// the total, the label and the Advanced settings that apply (room temperature, saving, abort limits). The
    /// workloads' own options, the core selection, load transitions and soak phases do not show.
    fn cycle_form(&mut self, ui: &mut egui::Ui, part: picker::Category) {
        self.about_tile(ui);
        ui.horizontal(|ui| {
            ui.label("Cycles");
            ui.add(egui::DragValue::new(&mut self.stress_cycle_count).range(1..=cycle::MAX_COUNT));
        });
        duration_editor(
            ui,
            "Workload duration",
            &mut self.stress_cycle_secs,
            &mut self.stress_cycle_custom,
            &mut self.stress_cycle_dur_edit,
        );
        let n = self.cycle_rows(part).len();
        let count = self.stress_cycle_count;
        let total = (n as u64).saturating_mul(u64::from(count)).saturating_mul(self.stress_cycle_secs);
        ui.label(format!(
            "Total: {n} {} \u{d7} {count} {} \u{d7} {} = {}",
            if n == 1 { "workload" } else { "workloads" },
            if count == 1 { "cycle" } else { "cycles" },
            fmt_secs(self.stress_cycle_secs),
            fmt_secs(total)
        ));
        ui.add(
            egui::Label::new(
                egui::RichText::new(
                    "Workloads this PC does not support are skipped. \
                     Each workload uses the options set on its own entry.",
                )
                .weak(),
            )
            .wrap(),
        );
        ui.separator();
        bench_view::label_row(ui, &mut self.label);
        let title = advanced_title(self.advanced_changed());
        egui::CollapsingHeader::new(title).id_salt("advanced").default_open(false).show(ui, |ui| {
            self.common_advanced(ui);
            self.abort_section(ui, false);
        });
    }

    /// Descriptor indices of `part`'s dropdown workloads, in dropdown order (empty without any).
    fn cycle_rows(&self, part: picker::Category) -> Vec<usize> {
        picker::group_workloads(&self.descriptors, &self.plugin_labels)
            .into_iter()
            .find(|(c, _)| *c == part)
            .map(|(_, rows)| rows)
            .unwrap_or_default()
    }

    /// Collapsed-by-default abort limit rows: temperature and power (the other limits are CLI-only).
    /// `for_suite` edits the separate suite overlay limits instead of the single-run ones.
    fn abort_section(&mut self, ui: &mut egui::Ui, for_suite: bool) {
        let a = if for_suite { &mut self.suite_abort } else { &mut self.abort };
        let n = a.enabled_count();
        let base = if for_suite { "Extra abort limits" } else { "Abort limits" };
        let title = if n > 0 { format!("{base} ({n} on)") } else { base.to_string() };
        let shown = egui::CollapsingHeader::new(title)
            .id_salt(if for_suite { "suite-abort-limits" } else { "abort-limits" })
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut a.temp_on, "Temperature ≥");
                    ui.add_enabled(
                        a.temp_on,
                        egui::DragValue::new(&mut a.temp_c).range(1.0..=150.0).speed(0.5).suffix(" °C"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut a.power_on, "Power ≥");
                    ui.add_enabled(a.power_on, egui::DragValue::new(&mut a.power_w).range(1.0..=5000.0).suffix(" W"));
                });
            });
        if for_suite {
            shown.header_response.on_hover_text("Applies to every step; replaces the suite's value where set");
        }
    }

    /// The "Cores" choice of a CPU-stress workload (All / Core cycle / Specific cores) and, for the last two, the core
    /// picker. Only drawn where `pinning_applies` and the core list is known.
    fn cores_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Cores");
            egui::ComboBox::from_id_salt("pinning")
                .selected_text(match self.pinning {
                    Pinning::None | Pinning::PhysicalFirst => "All",
                    Pinning::CoreCycle => "Core cycle",
                    Pinning::Cores => "Specific cores",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.pinning, Pinning::None, "All");
                    ui.selectable_value(&mut self.pinning, Pinning::CoreCycle, "Core cycle");
                    ui.selectable_value(&mut self.pinning, Pinning::Cores, "Specific cores");
                })
                .response
                .on_hover_text("Core cycle: one core at a time");
        });
        if matches!(self.pinning, Pinning::Cores | Pinning::CoreCycle) {
            self.core_picker(ui);
        }
    }

    fn core_picker(&mut self, ui: &mut egui::Ui) {
        if self.core_ids.is_empty() {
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
                ui.checkbox(&mut self.core_sel[i], format!("C{id}"));
            }
        });
        if self.pinning == Pinning::CoreCycle {
            ui.horizontal(|ui| {
                ui.label("Per core");
                ui.add(
                    egui::DragValue::new(&mut self.cycle_dwell_secs)
                        .range(0.1..=3600.0)
                        .speed(0.5)
                        .suffix(" s"),
                );
            });
            let n = self.core_sel.iter().filter(|s| **s).count();
            match cycle_shortfall(self.duration_secs as f64, self.cycle_dwell_secs, n) {
                Some(k) if k < n => {
                    ui.colored_label(
                        theme::warn(ui),
                        format!("Duration covers only {k} of {n} cores"),
                    );
                }
                Some(_) => {
                    ui.colored_label(theme::warn(ui), "Last core gets a shorter turn");
                }
                None => {}
            }
        }
    }

    /// Optional room temperature entered by the user (single runs and suites): thermal results also show the steady
    /// temperature over it.
    fn ambient_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.ambient_on, "Room temperature");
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

    /// The Advanced settings both run kinds share: room temperature and "Save run to history".
    fn common_advanced(&mut self, ui: &mut egui::Ui) {
        self.ambient_row(ui);
        ui.checkbox(&mut self.store_enabled, "Save run to history");
    }

    /// Suite mode of the setup form: suite picker, step list with pre-checks, label and Advanced.
    fn suite_form(&mut self, ui: &mut egui::Ui) {
        self.ensure_suite_checks();
        let names: Vec<String> = self.suites.iter().map(|l| l.def.title().to_string()).collect();
        ui.horizontal(|ui| {
            ui.label("Suite");
            let shown = names.get(self.selected_suite).map_or("(none)", String::as_str);
            egui::ComboBox::from_id_salt("suite-pick").selected_text(shown).show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(&mut self.selected_suite, i, n.as_str());
                }
            });
            if ui.button("Reload").clicked() {
                self.reload_suites();
            }
        });
        for n in &self.suite_notices {
            ui.add(egui::Label::new(egui::RichText::new(n).color(theme::warn(ui))).wrap());
        }
        self.about_tile(ui);
        let Some(def) = self.suites.get(self.selected_suite).map(|l| l.def.clone()) else {
            ui.label("No suites available.");
            return;
        };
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
            for h in ["#", "Step", "Duration", "Check"] {
                ui.strong(h);
            }
            ui.end_row();
            for (i, s) in def.steps.iter().enumerate() {
                ui.label((i + 1).to_string());
                let mut step = s.name.clone().unwrap_or_else(|| s.workload.clone());
                if s.optional {
                    step.push_str(" (optional)");
                }
                ui.label(step);
                ui.label(step_bound_text(s));
                match checks.get(i) {
                    Some(suite::StepCheck::Skipped(m)) => {
                        ui.colored_label(theme::warn(ui), format!("Skipped: {m}"));
                    }
                    Some(suite::StepCheck::Invalid(m)) => {
                        ui.colored_label(theme::error(ui), format!("Invalid: {m}"));
                    }
                    _ => {
                        ui.label("");
                    }
                }
                ui.end_row();
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Label");
            ui.add(egui::TextEdit::singleline(&mut self.label))
                .on_hover_text("Overrides the suite's labels");
        });
        bench_view::label_error_line(ui, &self.label);
        let title = advanced_title(self.advanced_changed());
        egui::CollapsingHeader::new(title).id_salt("suite-advanced").default_open(false).show(ui, |ui| {
            self.common_advanced(ui);
            self.abort_section(ui, true);
        });
    }

    /// Load transitions, room temperature, "Save run to history", soak phases and abort limits of a single run: the
    /// body of the collapsed "Advanced" section.
    fn workload_advanced(&mut self, ui: &mut egui::Ui) {
        let mut transitions_tip = String::from("Live throughput includes the idle time");
        if self.effective_pinning() != Pinning::None {
            transitions_tip.push_str("\nPer-core clocks need short idles");
        }
        ui.checkbox(&mut self.transitions, "Load transitions").on_hover_text(transitions_tip);
        if self.transitions {
            ui.horizontal(|ui| {
                ui.label("Load");
                ui.add(egui::DragValue::new(&mut self.load_ms).range(10..=600_000).speed(5).suffix(" ms"));
                ui.label("Idle");
                ui.add(egui::TextEdit::singleline(&mut self.idle_text).desired_width(140.0));
                ui.weak("ms");
            });
        }
        match settings::parse_idle_ms(&self.idle_text) {
            Ok(v) => self.idle_ms = v,
            Err(e) if self.transitions => {
                ui.colored_label(theme::error(ui), e);
            }
            Err(_) => {}
        }
        self.common_advanced(ui);
        ui.checkbox(&mut self.soak, "Soak phases");
        if self.soak {
            ui.horizontal(|ui| {
                ui.label("Idle before");
                ui.add(egui::DragValue::new(&mut self.idle_before_secs).range(0..=3600).suffix(" s"));
                ui.label("Cooldown");
                ui.add(egui::DragValue::new(&mut self.cooldown_secs).range(0..=3600).suffix(" s"));
            });
            if self.idle_before_secs == 0 && self.cooldown_secs > 0 {
                ui.weak("°C/W needs Idle before");
            }
            if !self.store_enabled {
                ui.weak("Thermal analysis needs Save run to history");
            }
        }
        self.abort_section(ui, false);
    }

    /// The tile row at the top of the setup form: one tile per workload category, then "Suites".
    fn run_tabs(&mut self, ui: &mut egui::Ui) {
        let groups = picker::group_workloads(&self.descriptors, &self.plugin_labels);
        let mut items: Vec<(&str, Option<&str>)> = groups.iter().map(|(c, _)| (c.label(), None)).collect();
        items.push(("Suites", None));
        let selected = if self.run_kind == RunKind::Suite {
            Some(groups.len())
        } else {
            self.shown_category().and_then(|s| groups.iter().position(|(c, _)| *c == s))
        };
        if let Some(i) = theme::choice_tiles(ui, "run-kind", &items, selected) {
            match groups.get(i) {
                Some((c, _)) => self.pick_category(*c),
                None => self.run_kind = RunKind::Suite,
            }
        }
        ui.separator();
    }

    fn setup_form(&mut self, ui: &mut egui::Ui) {
        self.run_tabs(ui);
        if self.run_kind == RunKind::Suite {
            self.dur_edit = None;
            self.stress_cycle_dur_edit = None;
            self.suite_form(ui);
            return;
        }
        if self.descriptors.get(self.selected).is_none() {
            self.dur_edit = None;
            self.stress_cycle_dur_edit = None;
            ui.label("No workloads registered.");
            return;
        }
        let names: Vec<String> = self.descriptors.iter().map(|d| self.workload_label(d)).collect();
        // A tab click above or a pick below changes the selection within this frame.
        let entries = self.picker_entries();
        let in_cycle = self.stress_cycle_part.is_some();
        let mut picked = None;
        egui::ComboBox::from_id_salt("workload")
            .width(ui.available_width().min(320.0))
            .selected_text(if in_cycle { "Cycle" } else { names[self.selected].as_str() })
            .show_ui(ui, |ui| {
                for &e in &entries {
                    let (on, text) = match e {
                        Choice::Cycle => (in_cycle, "Cycle"),
                        Choice::Workload(i) => (!in_cycle && self.selected == i, names[i].as_str()),
                    };
                    if ui.selectable_label(on, text).clicked() {
                        picked = Some(e);
                    }
                }
            });
        match picked {
            Some(Choice::Cycle) => {
                if let Some(c) = self.shown_category() {
                    self.select_cycle(c);
                }
            }
            Some(Choice::Workload(i)) => self.select_workload(i),
            None => {}
        }
        if let Some(part) = self.stress_cycle_part {
            self.dur_edit = None;
            self.cycle_form(ui, part);
            return;
        }
        self.stress_cycle_dur_edit = None;
        let Some(cur) = self.descriptors.get(self.selected).cloned() else {
            return;
        };
        self.about_tile(ui);
        duration_editor(ui, "Duration", &mut self.duration_secs, &mut self.duration_custom, &mut self.dur_edit);
        let show_cores = pinning_applies(&cur) && !self.core_ids.is_empty();
        let curated = options::shown(&cur.id);
        let gpus = self.gpu_names.len();
        let has_options = match curated {
            Some(list) => list.iter().any(|e| gpus >= 2 || !matches!(e.widget, Widget::Gpu)),
            None => self.forms.get(&cur.id).is_some_and(|f| !f.fields.is_empty()),
        };
        if show_cores || has_options {
            ui.separator();
        }
        if show_cores {
            self.cores_row(ui);
        }
        if let Some(form) = self.forms.get_mut(&cur.id) {
            match curated {
                Some(list) => {
                    for e in list {
                        if let Some(f) = form.fields.iter_mut().find(|f| f.key == e.key) {
                            curated_option(ui, e, f, &mut self.volumes, &mut self.other_folder, &self.gpu_names);
                        }
                    }
                }
                None => {
                    generic_options(ui, form, &mut self.volumes, &mut self.other_folder);
                }
            }
        } else {
            let why = self.form_errors.get(&cur.id).map_or("no form", String::as_str);
            ui.colored_label(theme::error(ui), format!("Options unavailable: {why}"));
        }
        if has_options && let Some(form) = self.forms.get(&cur.id) {
            if let Err(errs) = self.run_params(&cur, form) {
                for e in errs {
                    ui.colored_label(theme::error(ui), e);
                }
            }
            if ui.button("Reset").clicked()
                && let Some(form) = self.forms.get_mut(&cur.id)
            {
                form.reset();
            }
        }
        ui.separator();
        bench_view::label_row(ui, &mut self.label);
        let title = advanced_title(self.advanced_changed());
        egui::CollapsingHeader::new(title).id_salt("advanced").default_open(false).show(ui, |ui| {
            self.workload_advanced(ui);
        });
    }
}

/// The generic field list of a workload without a curated option list (plugins): every field with its schema help and
/// per-option help on hover.
fn generic_options(
    ui: &mut egui::Ui,
    form: &mut FormState,
    volumes: &mut Option<Vec<platform::VolumeEntry>>,
    other_folder: &mut bool,
) {
    for f in &mut form.fields {
        if let (Some("volume"), FieldKind::Text, FieldValue::Text(dir)) = (f.widget.as_deref(), &f.kind, &mut f.value) {
            volume_picker(ui, volumes, other_folder, dir, f.help.as_deref());
            continue;
        }
        ui.horizontal(|ui| {
            ui.label(&f.label);
            let resp = match (&f.kind, &mut f.value) {
                (FieldKind::Integer { min, max }, FieldValue::Int(v)) => {
                    ui.add(egui::DragValue::new(v).range(min.unwrap_or(i64::MIN)..=max.unwrap_or(i64::MAX)))
                }
                (FieldKind::Number { min, max }, FieldValue::Num(v)) => {
                    ui.add(egui::DragValue::new(v).range(min.unwrap_or(f64::NEG_INFINITY)..=max.unwrap_or(f64::INFINITY)))
                }
                (FieldKind::Boolean, FieldValue::Bool(v)) => ui.checkbox(v, ""),
                (FieldKind::Enum(opts), FieldValue::Text(s)) => {
                    egui::ComboBox::from_id_salt(&f.key)
                        .selected_text(s.as_str())
                        .show_ui(ui, |ui| {
                            for (i, o) in opts.iter().enumerate() {
                                let r = ui.selectable_value(s, o.clone(), o);
                                if let Some(h) = f.option_help.get(i) {
                                    r.on_hover_text(h);
                                }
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
}

/// Drop-down entries for the GPU option: the names in `device` order; a name that occurs twice gets " ({i})".
pub(crate) fn gpu_labels(names: &[String]) -> Vec<String> {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| if names.iter().filter(|m| *m == n).count() > 1 { format!("{n} ({i})") } else { n.clone() })
        .collect()
}

/// Draws one curated option of a built-in workload: its consumer label and widget, no hover text (the Drive picker
/// keeps its data-safety hover).
fn curated_option(
    ui: &mut egui::Ui,
    e: &options::Shown,
    f: &mut Field,
    volumes: &mut Option<Vec<platform::VolumeEntry>>,
    other_folder: &mut bool,
    gpu_names: &[String],
) {
    match (&e.widget, &f.kind, &mut f.value) {
        (Widget::Choice(opts), _, FieldValue::Text(s)) => {
            ui.horizontal(|ui| {
                ui.label(e.label);
                let shown = opts.iter().find(|(v, _)| *v == s.as_str()).map_or(s.as_str(), |(_, name)| *name);
                egui::ComboBox::from_id_salt(e.key).selected_text(shown).show_ui(ui, |ui| {
                    for (v, name) in *opts {
                        ui.selectable_value(s, (*v).to_string(), *name);
                    }
                });
            });
        }
        (Widget::Number(suffix), FieldKind::Integer { min, max }, FieldValue::Int(v)) => {
            ui.horizontal(|ui| {
                ui.label(e.label);
                ui.add(
                    egui::DragValue::new(v).range(min.unwrap_or(i64::MIN)..=max.unwrap_or(i64::MAX)).suffix(*suffix),
                );
            });
        }
        (Widget::MibAsGib, FieldKind::Integer { min, max }, FieldValue::Int(v)) => {
            let lo = ((min.unwrap_or(1024) + 1023) / 1024).max(1);
            let hi = (max.unwrap_or(i64::MAX) / 1024).max(lo);
            let mut gib = *v / 1024;
            ui.horizontal(|ui| {
                ui.label(e.label);
                if ui.add(egui::DragValue::new(&mut gib).range(lo..=hi).suffix(" GiB")).changed() {
                    *v = gib * 1024;
                }
            });
        }
        (Widget::Number(suffix), FieldKind::Number { min, max }, FieldValue::Num(v)) => {
            ui.horizontal(|ui| {
                ui.label(e.label);
                ui.add(
                    egui::DragValue::new(v)
                        .range(min.unwrap_or(f64::NEG_INFINITY)..=max.unwrap_or(f64::INFINITY))
                        .suffix(*suffix),
                );
            });
        }
        (Widget::Toggle, _, FieldValue::Bool(b)) => {
            ui.checkbox(b, e.label);
        }
        (Widget::Drive, FieldKind::Text, FieldValue::Text(dir)) => volume_picker(ui, volumes, other_folder, dir, None),
        (Widget::Gpu, _, FieldValue::Int(v)) if gpu_names.len() >= 2 => {
            let labels = gpu_labels(gpu_names);
            ui.horizontal(|ui| {
                ui.label(e.label);
                let shown = usize::try_from(*v).ok().and_then(|i| labels.get(i)).map_or("Auto", String::as_str);
                egui::ComboBox::from_id_salt(e.key).selected_text(shown).show_ui(ui, |ui| {
                    ui.selectable_value(v, -1, "Auto");
                    for (i, name) in labels.iter().enumerate() {
                        ui.selectable_value(v, i64::try_from(i).unwrap_or(-1), name);
                    }
                });
            });
        }
        _ => {}
    }
}

/// The "Drive to test" picker for a storage `dir` field: one selectable line per drive letter and the effective test
/// folder. A free-text folder (and Refresh) sits behind "Other folder…", open while `dir` is not a listed drive. Lines
/// wrap in the narrow setup panel.
fn volume_picker(
    ui: &mut egui::Ui,
    volumes: &mut Option<Vec<platform::VolumeEntry>>,
    other_folder: &mut bool,
    dir: &mut String,
    help: Option<&str>,
) {
    let vols = volumes.get_or_insert_with(platform::list_volumes);
    let temp = std::env::temp_dir().to_string_lossy().into_owned();
    let windows_drive = drives::drive_letter(&std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into()));
    ui.label("Drive to test").on_hover_text("Writes a temporary test file here and deletes it afterwards");
    let none_found = vols.is_empty();
    if none_found {
        ui.weak("No drives found");
    }
    for v in vols.iter() {
        let text = drives::volume_text(v, windows_drive);
        if ui.selectable_label(drives::is_selected(v, dir, &temp), text).clicked() {
            *dir = drives::button_value(v, &temp);
        }
    }
    ui.weak(format!("Test file goes to: {}", drives::effective_folder(dir, &temp)));
    let show_other = *other_folder || drives::is_custom_folder(dir, vols, &temp);
    let mut refresh = false;
    if none_found {
        refresh |= ui.small_button("Refresh").clicked();
    }
    if ui.selectable_label(show_other, "Other folder\u{2026}").clicked() {
        *other_folder = !*other_folder;
    }
    if show_other {
        if !none_found {
            refresh |= ui.small_button("Refresh").clicked();
        }
        ui.horizontal(|ui| {
            ui.label("Folder");
            let resp = ui.text_edit_singleline(dir);
            if let Some(h) = help {
                resp.on_hover_text(h);
            }
        });
    }
    if refresh {
        *volumes = Some(platform::list_volumes());
    }
}

impl eframe::App for GuiApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.persist_settings(ctx);
        self.poll_controller();
        let running = self.ctrl.is_running();
        if running {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if self.history.poll_import() {
            self.refresh_reminder();
        }
        // A relabel changes what the Track page and the "baseline overdue" reminder (default label) find.
        if self.history.take_labels_changed() {
            self.track.mark_stale();
            self.refresh_reminder();
        }
        if self.history.is_importing() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        self.history.poll_results();
        if self.history.is_loading_results() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if !self.reminder_checked {
            self.reminder_checked = true;
            self.refresh_reminder();
        }
        self.poll_reminder();
        let suite_steps = if self.ctrl.is_suite_running() {
            self.ctrl.suite_progress().map_or(0, |p| lock_suite(&p).steps.len())
        } else {
            0
        };
        self.note_run_state(running, suite_steps);
        if self.suite_export.as_ref().is_some_and(std::thread::JoinHandle::is_finished)
            && let Some(h) = self.suite_export.take()
        {
            self.suite_export_result =
                Some(h.join().unwrap_or_else(|_| Err("Report export failed (internal error)".to_string())));
        }
        if self.suite_export.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        self.history.set_import_blocked(running);
        self.smoke_step(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.handle_drops(ui.ctx());
        egui::Panel::top("nav").show(ui, |ui| self.nav_bar(ui));
        self.page(ui);
        // Jobs started during this frame (`logic` ran before it) keep frames coming until they are applied.
        if self.reminder_job.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(path) = self.settings_path.as_ref().filter(|_| self.save_settings) {
            let snap = self.settings_snapshot();
            if Some(&snap) != self.saved.as_ref() {
                let _ = settings::save(path, &snap);
            }
        }
        self.ctrl.shutdown();
    }
}

impl GuiApp {
    /// Reaps the controller's finished work; the error of a start that failed on its starter thread becomes the last
    /// start error (it was shown under the page that asked, `last_error_page` is set at the click).
    fn poll_controller(&mut self) {
        self.ctrl.poll();
        if let Some(e) = self.ctrl.take_start_error() {
            self.last_error = Some(e);
        }
    }

    /// Imports the files dropped on the window this frame (on a worker thread; `logic` applies the result) and shows
    /// the History page, where the result lines are.
    fn handle_drops(&mut self, ctx: &egui::Context) {
        let dropped = crate::bundles::dropped_paths(ctx);
        if !dropped.is_empty() {
            self.history.import_paths(&self.db_path, &dropped);
            self.view = View::History;
        }
    }

    /// The page of the current tab, below the nav bar.
    fn page(&mut self, ui: &mut egui::Ui) {
        match self.view {
            View::Stress => self.stress_view(ui),
            View::Bench => self.bench_view(ui),
            View::History => {
                let workloads = workload_names(&self.descriptors, &self.plugin_labels);
                let groups = self.history_groups();
                egui::CentralPanel::default().show(ui, |ui| self.history.ui(ui, &self.db_path, &workloads, &groups));
            }
            View::Track => {
                let workloads = workload_names(&self.descriptors, &self.plugin_labels);
                let act = egui::CentralPanel::default()
                    .show(ui, |ui| self.track.ui(ui, &self.db_path, &mut self.track_reminder_days, &workloads))
                    .inner;
                if act.reminder_days_committed {
                    self.refresh_reminder();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ABOUT_WARNINGS, GuiApp, REMINDER_CHARS, SETTINGS_DEBOUNCE, SETTINGS_ERROR_CHARS, abandoned_warning,
        cycle_shortfall, duration_is_custom, ellipsize, first_sentence, is_info_note, selected_core_ids,
        step_outcome_text, suite_header, workload_hover, workload_name, workload_names, View,
    };
    use crate::controller::{HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_registry};
    use crate::form::FieldValue;
    use crate::picker;
    use crate::settings::{GuiSettings, RunKind};
    use eframe::egui;
    use std::borrow::Cow;
    use std::collections::BTreeMap;
    use std::time::Instant;
    use workload_api::Descriptor;

    #[test]
    fn reminder_is_off_without_settings_path() {
        let mut a = app();
        a.refresh_reminder();
        assert!(a.track_reminder.is_none());
    }

    /// The app as `new` builds it, apart from the host's GPUs: on the CPU tile with the Cycle entry selected.
    fn fresh_app() -> GuiApp {
        let mut a = GuiApp::new(RunController::new(default_registry().unwrap()), None);
        // Tests do not depend on the host's GPUs.
        a.gpu_names = Vec::new();
        a
    }

    /// `fresh_app` on its single workload (the first listed): most tests are about running one workload, which the
    /// Cycle selection (the default of a fresh app) would hide.
    fn app() -> GuiApp {
        let mut a = fresh_app();
        a.stress_cycle_part = None;
        a
    }

    fn idx(a: &GuiApp, id: &str) -> usize {
        a.descriptors.iter().position(|d| d.id == id).unwrap()
    }

    /// App on `from` with the given pinning and a known two-core list.
    fn app_on(from: &str, pinning: engine::Pinning) -> GuiApp {
        let mut a = app();
        a.core_ids = vec![0, 1];
        a.core_sel = vec![true; 2];
        a.selected = idx(&a, from);
        a.pinning = pinning;
        a
    }

    #[test]
    fn selecting_cpu_clock_keeps_all_cores() {
        let mut a = app_on("cpu.heat", engine::Pinning::None);
        assert!(!a.core_ids.is_empty());
        let i = idx(&a, "cpu.clock");
        a.select_workload(i);
        assert_eq!(a.selected, i);
        assert_eq!(a.pinning, engine::Pinning::None);
        assert_eq!(a.effective_pinning(), engine::Pinning::None);
        a.ctrl.shutdown();
    }

    #[test]
    fn selecting_another_workload_keeps_the_pinning() {
        let mut a = app_on("cpu.clock", engine::Pinning::PhysicalFirst);
        let i = idx(&a, "cpu.heat");
        a.select_workload(i);
        assert_eq!(a.pinning, engine::Pinning::PhysicalFirst);
        // User pinning chosen on CPU Clock survives leaving it.
        let mut b = app_on("cpu.heat", engine::Pinning::None);
        let clock = idx(&b, "cpu.clock");
        b.select_workload(clock);
        b.pinning = engine::Pinning::Cores;
        let lat = idx(&b, "mem.latency");
        b.select_workload(lat);
        assert_eq!(b.pinning, engine::Pinning::Cores);
        a.ctrl.shutdown();
        b.ctrl.shutdown();
    }

    #[test]
    fn reselecting_cpu_clock_keeps_the_users_pinning() {
        let mut a = app_on("cpu.heat", engine::Pinning::None);
        assert!(!a.core_ids.is_empty());
        let i = idx(&a, "cpu.clock");
        a.select_workload(i);
        a.pinning = engine::Pinning::CoreCycle;
        a.select_workload(i);
        assert_eq!(a.pinning, engine::Pinning::CoreCycle);
        assert_eq!(a.effective_pinning(), engine::Pinning::CoreCycle);
        a.ctrl.shutdown();
    }

    #[test]
    fn fresh_app_runs_cpu_workloads_on_all_cores() {
        let fresh = app();
        assert_eq!(fresh.pinning, engine::Pinning::None);
        assert_eq!(fresh.effective_pinning(), engine::Pinning::None);
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let mut a = fresh.with_settings(GuiSettings::default(), path);
        assert_eq!(a.pinning, engine::Pinning::None);
        assert_eq!(a.effective_pinning(), engine::Pinning::None);
        // A known core list, so the checks below cannot pass just because there are no cores.
        if a.core_ids.is_empty() {
            a.core_ids = vec![0, 1];
            a.core_sel = vec![true; 2];
        }
        for id in ["cpu.heat", "cpu.clock", "cpu.memory"] {
            let i = idx(&a, id);
            a.select_workload(i);
            assert_eq!(a.pinning, engine::Pinning::None, "{id}");
            assert_eq!(a.effective_pinning(), engine::Pinning::None, "{id}");
            let spec = a.build_spec().unwrap_or_else(|| panic!("{id}: no spec"));
            assert_eq!(spec.pinning, engine::Pinning::None, "{id}");
            assert_eq!(spec.threads, 0, "{id}");
            assert!(spec.cores.is_empty(), "{id}");
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn restoring_a_workload_resets_pinning_to_all_cores() {
        let mut a = app();
        a.core_ids = vec![0, 1];
        a.core_sel = vec![true; 2];
        a.pinning = engine::Pinning::CoreCycle;
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs = GuiSettings { workload_id: Some("mem.bandwidth".into()), ..GuiSettings::default() };
        let mut a = a.with_settings(gs, path);
        assert_eq!(a.descriptors[a.selected].id, "mem.bandwidth");
        assert_eq!(a.pinning, engine::Pinning::None);
        a.ctrl.shutdown();
    }

    #[test]
    fn restoring_cpu_clock_runs_all_cores() {
        let mut a = app();
        a.core_ids = vec![0, 1];
        a.core_sel = vec![true; 2];
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs = GuiSettings { workload_id: Some("cpu.clock".into()), ..GuiSettings::default() };
        let mut a = a.with_settings(gs, path);
        assert_eq!(a.descriptors[a.selected].id, "cpu.clock");
        assert_eq!(a.pinning, engine::Pinning::None);
        assert_eq!(a.effective_pinning(), engine::Pinning::None);
        a.ctrl.shutdown();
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
    fn reminder_fits_two_overdue_benchmarks() {
        for text in [
            "Re-run baseline: Storage benchmark, Memory benchmark",
            "Re-run baseline: Memory benchmark",
            "Re-run baseline: Storage benchmark",
        ] {
            let shown = ellipsize(text, REMINDER_CHARS);
            assert!(matches!(shown, Cow::Borrowed(_)), "{text}");
            assert_eq!(shown, text);
        }
    }

    #[test]
    fn without_saving_never_writes() {
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let mut a = app().with_settings(GuiSettings::default(), path.clone()).without_saving();
        assert!(!a.save_settings);
        a.duration_secs += 7;
        let ctx = egui::Context::default();
        a.persist_settings(&ctx);
        // Past the debounce: the first call would have started the clock, the second would have saved.
        a.dirty_since = Some(Instant::now() - SETTINGS_DEBOUNCE * 2);
        a.persist_settings(&ctx);
        assert!(a.dirty_since.is_none());
        assert!(!path.exists(), "debounced save wrote the file");
        eframe::App::on_exit(&mut a, None);
        assert!(!path.exists(), "on_exit wrote the file");
        a.ctrl.shutdown();
    }

    #[test]
    fn with_settings_sanitizes_and_does_not_write() {
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs = GuiSettings {
            duration_secs: 42,
            workload_id: Some("no.such.workload".into()),
            ..GuiSettings::default()
        };
        let mut a = app().with_settings(gs, path.clone());
        assert_eq!(a.duration_secs, 42);
        assert_eq!(a.selected, super::first_listed(&a.descriptors), "an unknown id keeps the first listed workload");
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

    #[test]
    fn workload_names_resolve_ids_and_fall_back_to_the_id() {
        let mut labels = BTreeMap::new();
        labels.insert("cpu.v.x".to_string(), "plugin p 1, C:/p.dll".to_string());
        let a = app().with_plugins(Vec::new(), labels);
        let t = a.descriptors[0].clone();
        let ds = [desc(&t, "cpu.v.x", "X"), desc(&t, "cpu.fp32", "Fp")];
        let names = workload_names(&ds, &a.plugin_labels);
        let want = vec![
            ("cpu.v.x".to_string(), "X (plugin)".to_string()),
            ("cpu.fp32".to_string(), "Fp".to_string()),
        ];
        assert_eq!(names, want);
        assert_eq!(workload_name(&names, "cpu.fp32"), "Fp");
        assert_eq!(workload_name(&names, "gone.plugin"), "gone.plugin");
        assert_eq!(workload_hover(&names, "cpu.fp32"), "Fp (cpu.fp32)");
        assert_eq!(workload_hover(&names, "gone.plugin"), "gone.plugin");
        let mut a = a;
        a.ctrl.shutdown();
    }

    #[test]
    fn abandoned_warning_is_singular_or_plural() {
        assert_eq!(abandoned_warning(1), "1 worker did not stop; restart Stressbench before the next run");
        assert_eq!(abandoned_warning(3), "3 workers did not stop; restart Stressbench before the next run");
    }

    #[test]
    fn step_outcome_words_are_the_monitor_words() {
        use suite::StepOutcome as O;
        for (o, want) in [
            (O::Completed, "Completed"),
            (O::CompletedWithErrors, "Completed with errors"),
            (O::Failed, "Failed"),
            (O::Aborted, "Aborted"),
            (O::Cancelled, "Cancelled"),
            (O::Skipped("no GPU".into()), "Skipped: no GPU"),
            (O::NotRun, "Not run"),
            (O::StartFailed("busy".into()), "Start failed: busy"),
        ] {
            assert_eq!(step_outcome_text(&o), want);
        }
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

    fn render_panel(a: &mut GuiApp, size: egui::Vec2) {
        let ctx = egui::Context::default();
        let _ = crate::fonts::install(&ctx);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            ..Default::default()
        };
        for _ in 0..2 {
            ctx.run_ui(input.clone(), |ui| a.setup_panel(ui)).drop_without_applying_deltas();
        }
    }

    /// The Stress page's setup panel keeps its 320 px default width with its real content, so the monitor's scroll
    /// area gets the screen width less 320 and the 8 px margin on each side of the central panel: 1064 px in the
    /// default window (1400 x 900), 624 px in the smallest (960 x 600). `monitor::tests` lays the Table out at these
    /// widths with a stand-in for the panel content.
    #[test]
    fn the_setup_panel_leaves_the_monitor_the_screen_less_336_px() {
        for size in [egui::vec2(1400.0, 900.0), egui::vec2(960.0, 600.0)] {
            let mut a = app();
            let ctx = egui::Context::default();
            let _ = crate::fonts::install(&ctx);
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                ..Default::default()
            };
            let (mut panel_width, mut scroll_width) = (0.0, 0.0);
            for _ in 0..4 {
                ctx.run_ui(input.clone(), |ui| {
                    let panel = egui::Panel::left("setup").resizable(true).default_size(320.0).show(ui, |ui| {
                        a.setup_panel(ui);
                    });
                    panel_width = panel.response.rect.width();
                    egui::CentralPanel::default().show(ui, |ui| {
                        egui::ScrollArea::vertical().id_salt("monitor-table").auto_shrink([false, false]).show(
                            ui,
                            |ui| scroll_width = ui.available_width(),
                        );
                    });
                })
                .drop_without_applying_deltas();
            }
            assert_eq!(panel_width, 320.0, "{size:?}");
            assert_eq!(scroll_width, size.x - 336.0, "{size:?}");
            a.ctrl.shutdown();
        }
    }

    #[test]
    fn start_blocker_default_is_none() {
        let mut a = app();
        assert_eq!(a.start_blocker(), None);
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        render_panel(&mut a, egui::vec2(1400.0, 900.0));
        a.ctrl.shutdown();
    }

    #[test]
    fn start_blocker_reasons() {
        let mut a = app_on("cpu.heat", engine::Pinning::Cores);
        a.core_sel = vec![false; a.core_ids.len()];
        let r = a.start_blocker().expect("no core ticked");
        assert!(r.contains("Select at least one core"), "{r}");
        assert!(a.build_spec().is_none());
        a.pinning = engine::Pinning::None;
        a.transitions = true;
        a.idle_text = "x".into();
        let r = a.start_blocker().expect("bad idle list");
        assert!(r.contains("idle"), "{r}");
        assert!(a.build_spec().is_none());
        a.transitions = false;
        a.soak = true;
        a.idle_before_secs = 0;
        a.cooldown_secs = 0;
        let r = a.start_blocker().expect("empty soak");
        assert!(r.contains("idle baseline"), "{r}");
        assert!(a.build_spec().is_none());
        a.soak = false;
        assert_eq!(a.start_blocker(), None);
        let id = a.descriptors[a.selected].id.clone();
        a.forms.remove(&id);
        let r = a.start_blocker().expect("no form");
        assert!(r.starts_with("Options unavailable"), "{r}");
        assert!(a.build_spec().is_none());
        a.ctrl.shutdown();
    }

    #[test]
    fn empty_core_list_runs_unpinned() {
        let mut a = app_on("cpu.clock", engine::Pinning::Cores);
        a.core_ids.clear();
        a.core_sel.clear();
        assert_eq!(a.start_blocker(), None);
        let spec = a.build_spec().expect("spec without a core list");
        assert_eq!(spec.pinning, engine::Pinning::None);
        assert!(spec.cores.is_empty());
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        a.pinning = engine::Pinning::CoreCycle;
        assert_eq!(a.start_blocker(), None);
        assert_eq!(a.build_spec().unwrap().pinning, engine::Pinning::None);
        a.ctrl.shutdown();
    }

    #[test]
    fn pinning_never_reaches_a_non_cpu_run() {
        let eng = engine::Engine::new(default_registry().unwrap());
        let default_dwell = engine::RunSpec::new("x", workload_api::Mode::Stress).cycle_dwell;
        let mut gpu_seen = 0;
        for id in ["gpu.heat", "gpu.compute", "mem.latency", "storage.throughput", "sys.power"] {
            for (from, pinning, no_cores_ticked) in [
                ("cpu.clock", engine::Pinning::CoreCycle, false),
                ("cpu.heat", engine::Pinning::Cores, true),
            ] {
                let mut a = app_on(from, pinning);
                if no_cores_ticked {
                    a.core_sel = vec![false; a.core_ids.len()];
                }
                let Some(i) = a.descriptors.iter().position(|d| d.id == id) else {
                    a.ctrl.shutdown();
                    continue;
                };
                a.select_workload(i);
                match a.start_blocker() {
                    None => {}
                    Some(r) => {
                        assert!(id.starts_with("storage."), "{id}: unexpected blocker {r}");
                        assert!(!r.to_lowercase().contains("core"), "{id}: {r}");
                    }
                }
                let spec = a.build_spec().unwrap_or_else(|| panic!("{id} from {from}: no spec"));
                assert_eq!(spec.pinning, engine::Pinning::None, "{id} from {from}");
                assert!(spec.cores.is_empty(), "{id} from {from}");
                assert_eq!(spec.cycle_dwell, default_dwell, "{id} from {from}");
                if id.starts_with("gpu.") {
                    gpu_seen += 1;
                    eng.validate(&spec).unwrap_or_else(|e| panic!("{id} from {from}: {e}"));
                    if id == "gpu.heat" {
                        // Negative control: the engine still refuses pinning on a GPU workload.
                        let mut bad = spec.clone();
                        bad.pinning = engine::Pinning::CoreCycle;
                        bad.cores = vec![0];
                        let e = eng.validate(&bad).expect_err("gpu workload with pinning").to_string();
                        assert!(e.contains("gpu workloads do not support pinning"), "{e}");
                    }
                }
                a.ctrl.shutdown();
            }
        }
        assert_eq!(gpu_seen, 4, "gpu.heat and gpu.compute must both be registered");
    }

    #[test]
    fn pinning_survives_a_detour_to_gpu() {
        let mut a = app_on("cpu.heat", engine::Pinning::Cores);
        a.select_workload(idx(&a, "gpu.heat"));
        assert_eq!(a.effective_pinning(), engine::Pinning::None);
        assert_eq!(a.build_spec().unwrap().pinning, engine::Pinning::None);
        a.select_workload(idx(&a, "cpu.heat"));
        assert_eq!(a.effective_pinning(), engine::Pinning::Cores);
        assert_eq!(a.build_spec().unwrap().pinning, engine::Pinning::Cores);
        // The screen shows PhysicalFirst as "All", and so does the run.
        a.pinning = engine::Pinning::PhysicalFirst;
        assert_eq!(a.effective_pinning(), engine::Pinning::None);
        a.ctrl.shutdown();
    }

    fn names(n: &[&str]) -> Vec<String> {
        n.iter().map(|s| (*s).to_string()).collect()
    }

    fn set_field(a: &mut GuiApp, id: &str, key: &str, v: FieldValue) {
        a.forms.get_mut(id).unwrap().fields.iter_mut().find(|f| f.key == key).unwrap().value = v;
    }

    fn schema_default(a: &GuiApp, id: &str, key: &str) -> serde_json::Value {
        a.descriptors[idx(a, id)].params_schema["properties"][key]["default"].clone()
    }

    #[test]
    fn default_run_params_are_unchanged() {
        for gpus in [names(&["A", "B"]), Vec::new()] {
            let mut a = app();
            a.gpu_names = gpus.clone();
            let (benches, workloads): (Vec<_>, Vec<_>) =
                a.descriptors.iter().partition(|d| analysis::bench::is_benchmark(&d.id));
            assert_eq!(workloads.len(), 18);
            assert_eq!(benches.len(), if cfg!(windows) { 4 } else { 3 });
            for d in &a.descriptors {
                let form = &a.forms[&d.id];
                assert_eq!(a.run_params(d, form), form.build_params(), "{} with {} GPUs", d.id, gpus.len());
            }
            a.ctrl.shutdown();
        }
    }

    #[test]
    fn mib_option_shows_in_gib() {
        let mut a = app();
        let default = schema_default(&a, "storage.sustained", "file_mib").as_i64().unwrap();
        assert_eq!(default, 65536);
        assert_eq!(default / 1024, 64);
        a.ctrl.shutdown();
    }

    #[test]
    fn hidden_params_never_reach_a_run() {
        let mut a = app();
        set_field(&mut a, "cpu.clock", "hash_rounds", FieldValue::Int(7));
        set_field(&mut a, "cpu.clock", "method", FieldValue::Text("mix".into()));
        set_field(&mut a, "gpu.raster", "width", FieldValue::Int(999));
        set_field(&mut a, "storage.sustained", "confirm", FieldValue::Int(9));
        for (id, key) in [("cpu.clock", "hash_rounds"), ("gpu.raster", "width"), ("storage.sustained", "confirm")] {
            a.select_workload(idx(&a, id));
            let params = a.build_spec().unwrap().params;
            assert_eq!(params[key], schema_default(&a, id, key), "{id}.{key}");
            if id == "cpu.clock" {
                assert_eq!(params["method"], "mix");
            }
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn gpu_picker_maps_names_to_device() {
        let mut a = app();
        a.gpu_names = names(&["A", "B"]);
        for (id, key) in [("gpu.heat", "device"), ("sys.power", "gpu_device")] {
            a.select_workload(idx(&a, id));
            set_field(&mut a, id, key, FieldValue::Int(1));
            assert_eq!(a.build_spec().unwrap().params[key], 1, "{id}");
            set_field(&mut a, id, key, FieldValue::Int(5));
            assert_eq!(a.build_spec().unwrap().params[key], -1, "{id} out of range");
            assert_eq!(a.start_blocker(), None, "{id}");
        }
        a.gpu_names = names(&["A"]);
        for (id, key) in [("gpu.heat", "device"), ("sys.power", "gpu_device")] {
            a.select_workload(idx(&a, id));
            set_field(&mut a, id, key, FieldValue::Int(1));
            assert_eq!(a.build_spec().unwrap().params[key], -1, "{id} with one GPU");
            assert_eq!(a.start_blocker(), None, "{id}");
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn duplicate_gpu_names_get_an_index_suffix() {
        assert_eq!(super::gpu_labels(&names(&["A", "B"])), names(&["A", "B"]));
        assert_eq!(super::gpu_labels(&names(&["A", "A", "B"])), names(&["A (0)", "A (1)", "B"]));
    }

    #[test]
    fn stale_threads_setting_is_ignored() {
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let gs: GuiSettings = serde_json::from_str(r#"{"threads": 8, "workload_id": "cpu.heat"}"#).unwrap();
        let mut a = app().with_settings(gs, path);
        assert_eq!(a.descriptors[a.selected].id, "cpu.heat");
        assert_eq!(a.build_spec().unwrap().threads, 0);
        a.ctrl.shutdown();
    }

    #[test]
    fn setup_form_renders_every_workload_with_and_without_gpu_names() {
        let size = egui::vec2(960.0, 600.0);
        let mut a = app();
        for gpus in [Vec::new(), names(&["A", "B"]), names(&["A", "A"])] {
            a.gpu_names = gpus;
            for i in 0..a.descriptors.len() {
                a.select_workload(i);
                render(&mut a, size);
            }
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn pinning_applies_only_to_cpu_workloads() {
        let mut a = app();
        for d in &a.descriptors {
            assert_eq!(super::pinning_applies(d), d.id.starts_with("cpu."), "{}", d.id);
        }
        for id in ["cpu.heat", "cpu.clock"] {
            assert!(super::pinning_applies(&a.descriptors[idx(&a, id)]), "{id}");
        }
        for prefix in ["sys.", "mem.", "storage.", "gpu."] {
            assert!(a.descriptors.iter().any(|d| d.id.starts_with(prefix)), "{prefix}");
            for d in a.descriptors.iter().filter(|d| d.id.starts_with(prefix)) {
                assert!(!super::pinning_applies(d), "{}", d.id);
            }
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn setup_form_renders_the_cores_control_where_it_applies() {
        let size = egui::vec2(960.0, 600.0);
        let mut a = app_on("cpu.clock", engine::Pinning::CoreCycle);
        render(&mut a, size);
        a.select_workload(idx(&a, "cpu.heat"));
        a.pinning = engine::Pinning::Cores;
        render(&mut a, size);
        a.pinning = engine::Pinning::CoreCycle;
        a.select_workload(idx(&a, "gpu.heat"));
        render(&mut a, size);
        a.select_workload(idx(&a, "cpu.heat"));
        a.core_ids.clear();
        a.core_sel.clear();
        render(&mut a, size);
        a.ctrl.shutdown();
    }

    #[test]
    fn suite_blocker() {
        let mut a = app();
        a.run_kind = RunKind::Suite;
        a.ensure_suite_checks();
        assert_eq!(a.start_blocker(), None);
        assert!(a.suite_start_enabled());
        a.suites.push(bad_suite());
        a.selected_suite = a.suites.len() - 1;
        assert_eq!(a.start_blocker().as_deref(), Some("Checking the suite\u{2026}"));
        a.ensure_suite_checks();
        let r = a.start_blocker().expect("invalid suite");
        assert!(r.starts_with("Step 1 is invalid"), "{r}");
        assert!(!a.suite_start_enabled());
        a.ctrl.shutdown();
    }

    #[test]
    fn advanced_changed_counts() {
        let mut a = app();
        // Pinning lives in the options section, not in Advanced.
        a.pinning = engine::Pinning::CoreCycle;
        assert_eq!(a.advanced_changed(), 0);
        a.store_enabled = false;
        a.ambient_on = true;
        a.abort.temp_on = true;
        assert_eq!(a.advanced_changed(), 3);
        a.run_kind = RunKind::Suite;
        assert_eq!(a.advanced_changed(), 2);
        a.suite_abort.power_on = true;
        assert_eq!(a.advanced_changed(), 3);
        a.ctrl.shutdown();
    }

    #[test]
    fn picker_shows_the_selected_workloads_category() {
        let mut a = app();
        let groups = picker::group_workloads(&a.descriptors, &a.plugin_labels);
        let (last_cat, last_idxs) = groups.last().unwrap().clone();
        let id = a.descriptors[last_idxs[0]].id.clone();
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        a.ctrl.shutdown();
        let gs = GuiSettings { workload_id: Some(id), ..GuiSettings::default() };
        let mut a = app().with_settings(gs, path);
        assert_eq!(a.selected, last_idxs[0]);
        assert_eq!(a.shown_category(), Some(last_cat));
        let first = groups[0].1[0];
        a.select_workload(first);
        assert_eq!(a.shown_category(), Some(groups[0].0));
        a.ctrl.shutdown();
    }

    #[test]
    fn category_tab_selects_a_workload() {
        let mut a = app_on("cpu.heat", engine::Pinning::None);
        a.select_category(picker::Category::Gpu);
        assert!(a.descriptors[a.selected].id.starts_with("gpu."), "{}", a.descriptors[a.selected].id);
        a.select_category(picker::Category::Gpu);
        let gpu = a.selected;
        a.select_category(picker::Category::Cpu);
        assert_eq!(a.descriptors[a.selected].id, "cpu.heat");
        a.select_workload(idx(&a, "cpu.clock"));
        a.select_category(picker::Category::Cpu);
        assert_eq!(a.descriptors[a.selected].id, "cpu.clock", "the current workload stays");
        a.select_category(picker::Category::Gpu);
        assert_eq!(a.selected, gpu);
        a.ctrl.shutdown();
    }

    #[test]
    fn category_tab_returns_to_the_last_workload() {
        let mut a = app_on("cpu.heat", engine::Pinning::None);
        a.select_category(picker::Category::Gpu);
        a.select_category(picker::Category::Cpu);
        assert_eq!(a.descriptors[a.selected].id, "cpu.heat");
        assert_eq!(a.pinning, engine::Pinning::None);
        a.ctrl.shutdown();
    }

    #[test]
    fn panel_renders_every_picker_category_and_an_empty_description() {
        let mut a = app();
        let groups = picker::group_workloads(&a.descriptors, &a.plugin_labels);
        for (c, _) in &groups {
            a.select_category(*c);
            assert_eq!(a.shown_category(), Some(*c));
            render_panel(&mut a, egui::vec2(960.0, 600.0));
        }
        a.descriptors[a.selected].description.clear();
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        a.ctrl.shutdown();
    }

    #[test]
    fn panel_renders_suite_and_advanced_settings() {
        let mut a = app();
        a.run_kind = RunKind::Suite;
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        a.suites.push(bad_suite());
        a.selected_suite = a.suites.len() - 1;
        a.last_error = Some("PawnIO driver unavailable: x \u{2014} Install PawnIO".into());
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        a.run_kind = RunKind::Workload;
        a.pinning = engine::Pinning::CoreCycle;
        a.transitions = true;
        a.soak = true;
        a.ambient_on = true;
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        render_panel(&mut a, egui::vec2(1400.0, 900.0));
        a.ctrl.shutdown();
    }

    fn render_with(size: egui::Vec2, mut f: impl FnMut(&mut egui::Ui)) {
        let ctx = egui::Context::default();
        let _ = crate::fonts::install(&ctx);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            ..Default::default()
        };
        for _ in 0..2 {
            ctx.run_ui(input.clone(), &mut f).drop_without_applying_deltas();
        }
    }

    #[test]
    fn advanced_bodies_render() {
        let size = egui::vec2(960.0, 600.0);
        let mut a = app();
        a.pinning = engine::Pinning::CoreCycle;
        a.transitions = true;
        a.soak = true;
        a.idle_before_secs = 0;
        a.cooldown_secs = 0;
        a.ambient_on = true;
        render_with(size, |ui| a.workload_advanced(ui));
        a.core_ids.clear();
        a.core_sel.clear();
        a.pinning = engine::Pinning::Cores;
        render_with(size, |ui| a.workload_advanced(ui));
        a.run_kind = RunKind::Suite;
        render_with(size, |ui| {
            a.common_advanced(ui);
            a.abort_section(ui, true);
        });
        a.ctrl.shutdown();
    }

    #[test]
    fn stress_view_renders_nested_panels() {
        let mut a = app();
        for size in [egui::vec2(960.0, 600.0), egui::vec2(1400.0, 900.0)] {
            render_with(size, |ui| a.stress_view(ui));
        }
        a.duration_secs = 1;
        a.threads = 1;
        let spec = a.build_spec().unwrap();
        a.ctrl.start(spec).unwrap();
        assert!(a.ctrl.is_running());
        for size in [egui::vec2(960.0, 600.0), egui::vec2(1400.0, 900.0)] {
            render_with(size, |ui| a.stress_view(ui));
        }
        a.ctrl.shutdown();
    }

    fn page_text(width: f32, f: impl FnMut(&mut egui::Ui)) -> Vec<String> {
        crate::monitor::test_text::rendered_lines(width, f)
    }

    fn has_line(lines: &[String], text: &str) -> bool {
        lines.iter().any(|l| l == text)
    }

    /// Positions of `names` among the rendered lines, in the order given; panics when one is missing.
    fn positions(lines: &[String], names: &[&str]) -> Vec<usize> {
        names
            .iter()
            .map(|n| lines.iter().position(|l| l == n).unwrap_or_else(|| panic!("{n} missing in {lines:?}")))
            .collect()
    }

    fn bench_spec_of(a: &GuiApp, id: &str) -> engine::RunSpec {
        let def = analysis::bench::bench_def(id).unwrap();
        crate::bench_view::bench_spec(def, &a.bench, a.gpu_names.len(), &a.label)
    }

    #[test]
    fn the_app_opens_on_the_stress_page_and_the_tabs_are_stress_bench_history_track() {
        let mut a = app();
        assert!(matches!(a.view, View::Stress));
        let lines = page_text(1200.0, |ui| a.nav_bar(ui));
        let at = positions(&lines, &["Stress", "Bench", "History", "Track"]);
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{lines:?}");
        assert!(!has_line(&lines, "Run"), "{lines:?}");
        // The Stress and Bench pages (with the shared monitor) render in every size the app is used at.
        for size in [egui::vec2(960.0, 600.0), egui::vec2(1400.0, 900.0)] {
            render_with(size, |ui| a.stress_view(ui));
            render_with(size, |ui| a.bench_view(ui));
        }
        // All four pages render through the page switch the window uses. History and Track read a store at a temp
        // path, never the real one.
        a.db_path = std::env::temp_dir().join(format!("sb-gui-pages-{}.db", uuid::Uuid::new_v4()));
        for view in [View::Stress, View::Bench, View::History, View::Track] {
            a.view = view;
            for size in [egui::vec2(960.0, 600.0), egui::vec2(1400.0, 900.0)] {
                render_with(size, |ui| a.page(ui));
            }
        }
        // Opening the store may have created the temp file and its journal files.
        for ext in ["", "-wal", "-shm", "-journal"] {
            let mut p = a.db_path.clone().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn the_stress_page_has_no_mode_or_repeats_and_lists_the_18_workloads_only() {
        let mut a = app();
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        for t in ["Mode", "Bench", "Per repeat", "Repeats"] {
            assert!(!has_line(&lines, t), "{t} in {lines:?}");
        }
        let listed: Vec<usize> =
            picker::group_workloads(&a.descriptors, &a.plugin_labels).into_iter().flat_map(|(_, v)| v).collect();
        let ids: Vec<&str> = listed.iter().map(|&i| a.descriptors[i].id.as_str()).collect();
        assert_eq!(ids.len(), 18, "{ids:?}");
        assert!(ids.iter().all(|id| !id.starts_with("bench.")), "{ids:?}");
        assert_eq!(a.descriptors.len() - ids.len(), analysis::bench::BENCHMARKS.len());
        let default_repeats = engine::RunSpec::new("x", workload_api::Mode::Stress).repeats;
        for &i in &listed {
            a.select_workload(i);
            let spec = a.build_spec().unwrap_or_else(|| panic!("{}: no spec", a.descriptors[i].id));
            assert_eq!(spec.mode, workload_api::Mode::Stress, "{}", a.descriptors[i].id);
            assert_eq!(spec.repeats, default_repeats, "{}", a.descriptors[i].id);
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn old_settings_with_a_bench_mode_and_a_benchmark_workload_open_as_a_stress_run() {
        let gs: GuiSettings =
            serde_json::from_str(r#"{"mode":"bench","repeats":7,"workload_id":"bench.cpu"}"#).expect("loads");
        let path = std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()));
        let mut a = app().with_settings(gs, path);
        let id = a.descriptors[a.selected].id.clone();
        assert!(!id.starts_with("bench."), "{id}");
        assert_eq!(a.selected, super::first_listed(&a.descriptors));
        let spec = a.build_spec().expect("spec");
        assert_eq!(spec.mode, workload_api::Mode::Stress);
        assert_eq!(spec.repeats, engine::RunSpec::new("x", workload_api::Mode::Stress).repeats);
        // A benchmark cannot be selected on the Stress page.
        let before = a.selected;
        a.select_workload(idx(&a, "bench.cpu"));
        assert_eq!(a.selected, before);
        assert!(a.shown_category().is_some());
        a.ctrl.shutdown();
    }

    #[test]
    fn a_bench_step_in_a_suite_file_runs_as_a_stress_step_on_the_stress_page() {
        let text = r#"{"name": "mixed", "description": "d", "steps": [
            {"workload": "cpu.clock", "mode": "bench", "duration": "5s", "repeats": 3, "threads": 2},
            {"workload": "cpu.heat", "mode": "stress", "duration": "7s", "threads": 1}]}"#;
        let def = suite::SuiteDef::from_json(text, "test").unwrap();
        assert_eq!(def.steps[0].mode, workload_api::Mode::Bench);
        let got = super::stress_only(&def);
        let mut want = def.clone();
        want.steps[0].mode = workload_api::Mode::Stress;
        want.steps[0].repeats = None;
        assert_eq!(got, want, "only the mode and the repeats change");
        assert_eq!(super::stress_only(&got), got);
    }

    #[test]
    fn the_suite_table_has_no_mode_column_and_a_suite_naming_a_benchmark_cannot_start() {
        let mut a = app();
        a.run_kind = RunKind::Suite;
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(!has_line(&lines, "Mode"), "{lines:?}");
        assert!(has_line(&lines, "Duration") && has_line(&lines, "Check"), "{lines:?}");
        let text = r#"{"name": "no-bench", "description": "d",
            "steps": [{"workload": "cpu.clock", "duration": "1s"}, {"workload": "bench.cpu", "duration": "1s"}]}"#;
        a.suites.push(suite::Loaded {
            def: suite::SuiteDef::from_json(text, "test").unwrap(),
            source: suite::Source::Builtin,
        });
        a.selected_suite = a.suites.len() - 1;
        a.ensure_suite_checks();
        let r = a.start_blocker().expect("the benchmark step is invalid");
        assert!(r.starts_with("Step 2 is invalid"), "{r}");
        a.ctrl.shutdown();
    }

    #[test]
    fn the_stress_page_picks_its_hardware_from_one_tile_row() {
        use crate::monitor::test_text::{assert_tile_selection, rendered_shapes};
        let mut a = app();
        let groups = picker::group_workloads(&a.descriptors, &a.plugin_labels);
        let mut names: Vec<&str> = groups.iter().map(|(c, _)| c.label()).collect();
        assert_eq!(names.first(), Some(&"CPU"), "{names:?}");
        names.push("Suites");
        let suites = names.len() - 1;
        a.run_kind = RunKind::Workload;
        let shown = a.shown_category().and_then(|s| groups.iter().position(|(c, _)| *c == s));
        assert!(shown.is_some());
        let p = rendered_shapes(1000.0, |ui| a.setup_form(ui));
        assert_tile_selection(&p, &names, shown);
        a.run_kind = RunKind::Suite;
        let p = rendered_shapes(1000.0, |ui| a.setup_form(ui));
        assert_tile_selection(&p, &names, Some(suites));
        // Picking a category from the tiles leaves the suites and marks that tile.
        if let Some(other) = groups.iter().position(|(c, _)| Some(*c) != a.shown_category()) {
            a.pick_category(groups[other].0);
            let p = rendered_shapes(1000.0, |ui| a.setup_form(ui));
            assert_tile_selection(&p, &names, Some(other));
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn the_suite_picker_shows_titles_and_keeps_ids() {
        let mut a = app();
        let quick = a.suites.iter().position(|l| l.def.name == "quick-check").expect("quick-check is offered");
        a.selected_suite = quick;
        let lines = page_text(1000.0, |ui| a.suite_form(ui));
        assert!(has_line(&lines, "Quick"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("quick-check")), "{lines:?}");
        // The id is what is saved and restored.
        assert_eq!(a.settings_snapshot().suite_name.as_deref(), Some("quick-check"));
        a.ctrl.shutdown();
    }

    #[test]
    fn the_bench_page_marks_the_selected_benchmark_tile() {
        use crate::monitor::test_text::{assert_tile_selection, rendered_shapes};
        let mut a = app();
        let names = ["CPU", "Memory", "GPU", "Storage"];
        for selected in [0, 2, 3] {
            a.bench.selected = selected;
            let p = rendered_shapes(1000.0, |ui| a.bench_view(ui));
            assert_tile_selection(&p, &names, Some(selected));
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn the_bench_page_lists_the_four_benchmarks_and_nothing_else() {
        let mut a = app();
        let lines = page_text(1000.0, |ui| a.bench_view(ui));
        let at = positions(&lines, &["CPU", "Memory", "GPU", "Storage"]);
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{lines:?}");
        for d in a.descriptors.iter().filter(|d| !d.id.starts_with("bench.")) {
            assert!(!has_line(&lines, &d.name), "{} listed on the Bench page", d.name);
        }
        assert!(lines.iter().any(|l| l.starts_with("About ") && l.ends_with(" min")), "{lines:?}");
        a.ctrl.shutdown();
    }

    #[test]
    fn the_bench_page_has_a_minimal_setup() {
        let mut a = app();
        a.gpu_names = vec!["Alpha Card".into(), "Beta Card".into()];
        // The CPU benchmark: no GPU choice, whatever the machine has.
        let lines = page_text(1000.0, |ui| a.bench_view(ui));
        for t in ["Mode", "Duration", "Repeats", "Threads", "Advanced", "Reset", "Pinning", "Per repeat"] {
            assert!(!has_line(&lines, t), "{t} in {lines:?}");
        }
        assert!(has_line(&lines, "Label") && has_line(&lines, "Save run to history"), "{lines:?}");
        assert!(has_line(&lines, "Stop on error"), "{lines:?}");
        let at = positions(&lines, &["Label", "Stop on error", "Save run to history"]);
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("Alpha Card")), "{lines:?}");
        // The GPU benchmark with two GPUs asks which one.
        a.bench.selected = analysis::bench::BENCHMARKS.iter().position(|b| b.id == "bench.gpu").unwrap();
        let lines = page_text(1000.0, |ui| a.bench_view(ui));
        assert!(lines.iter().any(|l| l.contains("Alpha Card")), "{lines:?}");
        assert_eq!(bench_spec_of(&a, "bench.gpu").params, serde_json::json!({"device": 0}));
        // With one GPU there is nothing to choose.
        a.gpu_names = vec!["Alpha Card".into()];
        let lines = page_text(1000.0, |ui| a.bench_view(ui));
        assert!(!lines.iter().any(|l| l.contains("Alpha Card")), "{lines:?}");
        a.ctrl.shutdown();
    }

    #[test]
    fn the_stop_on_error_checkbox_is_saved_restored_and_reaches_the_bench_spec() {
        let mut d = app();
        assert!(d.bench.stop_on_error);
        assert!(d.settings_snapshot().bench_stop_on_error);
        let spec = bench_spec_of(&d, "bench.cpu");
        assert_eq!((spec.stop_on_error, spec.error_stop_fails), (true, true));
        d.ctrl.shutdown();
        let path = temp_settings_path();
        let gs = GuiSettings { bench_stop_on_error: false, ..GuiSettings::default() };
        let mut a = app().with_settings(gs, path.clone());
        assert!(!a.bench.stop_on_error);
        assert!(!path.exists());
        assert_eq!(a.saved, Some(a.settings_snapshot()), "a restore does not mark the settings changed");
        for def in analysis::bench::BENCHMARKS {
            let spec = bench_spec_of(&a, def.id);
            assert_eq!((spec.stop_on_error, spec.error_stop_fails), (false, false), "{}", def.id);
        }
        // The Stress page is not affected by the Bench page's checkbox.
        assert!(a.build_spec().unwrap().stop_on_error);
        assert!(!a.build_spec().unwrap().error_stop_fails);
        // Ticking it is a settings change the same way as the other checkboxes (snapshot against the saved copy).
        a.bench.stop_on_error = true;
        assert!(a.settings_snapshot().bench_stop_on_error);
        assert_ne!(Some(a.settings_snapshot()), a.saved);
        assert!(bench_spec_of(&a, "bench.cpu").stop_on_error);
        a.ctrl.shutdown();
    }

    #[test]
    fn a_benchmark_stopped_on_error_shows_failed_and_names_the_error() {
        use engine::{RunEvent, RunStatus};
        use workload_api::{ErrorKind, Mode, WlError, WorkloadClass};
        let def = analysis::bench::bench_def("bench.cpu").unwrap();
        let mut spec = crate::bench_view::bench_spec(def, &crate::bench_view::BenchState::default(), 1, "");
        spec.duration = std::time::Duration::from_secs(1);
        assert_eq!((spec.mode, spec.stop_on_error, spec.error_stop_fails), (Mode::Bench, true, true));
        let mut live = crate::live::LiveRun::new();
        live.apply(&RunEvent::Started {
            run_id: uuid::Uuid::nil(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: workload_api::Descriptor {
                id: def.id.into(),
                version: "1".into(),
                class: WorkloadClass::Cpu,
                name: "CPU".into(),
                description: String::new(),
                stresses: Vec::new(),
                params_schema: serde_json::json!({}),
                default_params: serde_json::json!({}),
                ops_unit: "op".into(),
                requirements: Default::default(),
                contract_version: workload_api::CONTRACT_VERSION,
            },
            resolved_params: serde_json::json!({}),
            threads: 1,
            channels: Vec::new(),
            system: Default::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        });
        let message = "Stopped on error: verify failed: [single cpu.clock] x";
        live.apply(&RunEvent::Finished(engine::RunSummary {
            status: RunStatus::Failed,
            wall_ns: 1_000_000_000,
            iterations: 3,
            errors: 1,
            repeats: Vec::new(),
            failure: Some(WlError::new(ErrorKind::HardwareFault, message)),
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }));
        let mut a = app();
        let lines = page_text(1400.0, |ui| {
            crate::monitor::ui(
                ui,
                &live,
                &mut a.monitor_page,
                &mut a.window,
                &mut a.hidden_sensors,
                &mut a.scratch,
            );
        });
        assert!(lines.iter().any(|l| l.contains("Stopped on error: verify failed:")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Failed")), "{lines:?}");
        a.ctrl.shutdown();
    }

    #[test]
    fn one_label_serves_both_pages() {
        let mut a = app();
        a.label = "rig-7".into();
        let stress = page_text(1000.0, |ui| a.setup_form(ui));
        let bench = page_text(1000.0, |ui| a.bench_view(ui));
        assert!(has_line(&stress, "rig-7"), "{stress:?}");
        assert!(has_line(&bench, "rig-7"), "{bench:?}");
        assert_eq!(bench_spec_of(&a, "bench.cpu").label.as_deref(), Some("rig-7"));
        assert_eq!(a.build_spec().unwrap().label.as_deref(), Some("rig-7"));
        // The label is never persisted.
        assert!(!serde_json::to_string(&a.settings_snapshot()).unwrap().contains("rig-7"));
        a.ctrl.shutdown();
    }

    #[test]
    fn an_invalid_label_blocks_every_start_and_is_explained_under_the_field() {
        let mut a = app();
        a.ensure_suite_checks();
        for ok in ["", "   ", "rig-7", " 12 ", "#", "#a"] {
            a.label = ok.into();
            for kind in [RunKind::Workload, RunKind::Suite] {
                a.run_kind = kind;
                assert_eq!(a.start_blocker(), None, "{ok:?} {kind:?}");
            }
            assert_eq!(a.bench_blocker(), None, "{ok:?}");
        }
        for bad in ["#3", " #007 ", "a\tb", &"x".repeat(65)] {
            a.label = bad.into();
            for kind in [RunKind::Workload, RunKind::Suite] {
                a.run_kind = kind;
                let r = a.start_blocker().unwrap_or_else(|| panic!("{bad:?} {kind:?}"));
                assert!(r.starts_with("Invalid label: "), "{r}");
            }
            assert!(a.suite_blocker().is_some_and(|r| r.starts_with("Invalid label: ")));
            assert!(a.bench_blocker().is_some_and(|r| r.starts_with("Invalid label: ")));
            // A spec is never built from it.
            assert_eq!(a.build_spec().and_then(|s| s.label), None);
            assert_eq!(bench_spec_of(&a, "bench.cpu").label, None);
            assert_eq!(a.suite_start_args().0, None);
        }
        a.label = "#3".into();
        a.run_kind = RunKind::Workload;
        let error = store::normalize_label("#3").unwrap_err().to_string();
        let stress = page_text(1000.0, |ui| a.setup_form(ui));
        let bench = page_text(1000.0, |ui| a.bench_view(ui));
        assert!(has_line(&stress, &error), "{stress:?}");
        assert!(has_line(&bench, &error), "{bench:?}");
        a.run_kind = RunKind::Suite;
        let suite = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(has_line(&suite, &error), "{suite:?}");
        // The valid label is passed on trimmed, and no error is drawn.
        a.label = " rig-7 ".into();
        assert_eq!(a.suite_start_args().0.as_deref(), Some("rig-7"));
        let suite = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(!has_line(&suite, &error), "{suite:?}");
        a.ctrl.shutdown();
    }

    #[test]
    fn history_filters_by_category_then_by_the_benchmarks() {
        let mut a = app();
        let groups = a.history_groups();
        let (last, rest) = groups.split_last().unwrap();
        assert_eq!(last.0, super::BENCH_GROUP);
        let ids: Vec<&str> = last.1.iter().map(|&i| a.descriptors[i].id.as_str()).collect();
        assert_eq!(ids, ["bench.cpu", "bench.memory", "bench.gpu", "bench.storage"]);
        for (_, idxs) in rest {
            assert!(idxs.iter().all(|&i| !a.descriptors[i].id.starts_with("bench.")));
        }
        a.ctrl.shutdown();
    }

    /// Stops the run (or suite) and waits for it to end, as the controller tests do; returns how long it took.
    fn stop_and_wait(a: &mut GuiApp) -> std::time::Duration {
        let t0 = std::time::Instant::now();
        a.ctrl.stop();
        while a.ctrl.is_running() {
            assert!(t0.elapsed() < std::time::Duration::from_secs(30), "the run did not stop");
            a.ctrl.poll();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        a.ctrl.shutdown();
        t0.elapsed()
    }

    #[test]
    fn a_running_benchmark_belongs_to_the_bench_page_and_blocks_the_stress_page() {
        let mut a = app();
        assert!(!a.live_is_benchmark());
        assert_eq!(a.bench_blocker(), None);
        let spec = bench_spec_of(&a, "bench.cpu");
        a.start_run(spec, RunOptions::default());
        assert_eq!(a.last_error, None);
        assert!(a.ctrl.is_running());
        // True from the moment of Start, before the first event names the run.
        assert!(a.live_is_benchmark());
        assert_eq!(a.start_blocker().as_deref(), Some("A benchmark is running (Bench page)"));
        a.run_kind = RunKind::Suite;
        assert_eq!(a.start_blocker().as_deref(), Some("A benchmark is running (Bench page)"));
        a.run_kind = RunKind::Workload;
        assert_eq!(a.bench_blocker().as_deref(), Some("Run in progress"));
        // The Bench page shows the monitor of the run, the Stress page does not.
        let bench = page_text(1400.0, |ui| a.bench_view(ui));
        let stress = page_text(1400.0, |ui| a.stress_view(ui));
        assert!(bench.iter().any(|l| l.starts_with("Status\n")), "{bench:?}");
        assert!(!stress.iter().any(|l| l.starts_with("Status\n")), "{stress:?}");
        // The run is stopped right away (it would take minutes) and waited for before the test returns.
        let stopped_in = stop_and_wait(&mut a);
        eprintln!("bench.cpu started and stopped again in {stopped_in:?}");
        assert!(!a.ctrl.is_running());
        assert_eq!(a.bench_blocker(), None);
    }

    #[test]
    fn the_live_run_of_a_benchmark_is_named_from_the_moment_of_start() {
        let mut a = app();
        let spec = bench_spec_of(&a, "bench.cpu");
        a.start_run(spec, RunOptions::default());
        assert_eq!(a.last_error, None);
        // No event has been applied yet: the controller seeded the id.
        let live = a.ctrl.live().expect("a live run");
        assert_eq!(crate::controller::lock_live(&live).workload_id, "bench.cpu");
        assert!(a.live_is_benchmark());
        let bench = page_text(1400.0, |ui| a.bench_view(ui));
        assert!(!bench.iter().any(|l| l.starts_with("Throughput")), "{bench:?}");
        stop_and_wait(&mut a);
        // A stress run is not one.
        a.duration_secs = 1;
        a.threads = 1;
        let spec = a.build_spec().unwrap();
        a.start_run(spec, RunOptions::default());
        let live = a.ctrl.live().expect("a live run");
        assert_eq!(crate::controller::lock_live(&live).workload_id, a.descriptors[a.selected].id);
        assert!(!a.live_is_benchmark());
        stop_and_wait(&mut a);
    }

    #[test]
    fn a_failed_start_shows_its_error_only_under_its_own_pages_buttons() {
        let mut a = app();
        a.duration_secs = 1;
        a.threads = 1;
        let spec = a.build_spec().unwrap();
        a.start_run(spec.clone(), RunOptions::default());
        assert_eq!(a.last_error, None);
        // A second Start fails because a run is active; the error belongs to the page that asked.
        a.start_run(bench_spec_of(&a, "bench.cpu"), RunOptions::default());
        let err = a.last_error.clone().expect("the second start fails");
        assert!(a.last_error_page == View::Bench);
        let cause = super::error_lines(&err).0;
        let bench = page_text(1400.0, |ui| a.bench_view(ui));
        let stress = page_text(1400.0, |ui| a.stress_view(ui));
        assert!(bench.iter().any(|l| l.contains(&cause)), "{cause} in {bench:?}");
        assert!(!stress.iter().any(|l| l.contains(&cause)), "{cause} in {stress:?}");
        a.start_run(spec, RunOptions::default());
        assert!(a.last_error_page == View::Stress && a.last_error.is_some());
        let bench = page_text(1400.0, |ui| a.bench_view(ui));
        let stress = page_text(1400.0, |ui| a.stress_view(ui));
        assert!(stress.iter().any(|l| l.contains(&cause)), "{cause} in {stress:?}");
        assert!(!bench.iter().any(|l| l.contains(&cause)), "{cause} in {bench:?}");
        stop_and_wait(&mut a);
    }

    #[test]
    fn an_async_start_error_lands_under_its_page() {
        let mut a = app();
        let spec = bench_spec_of(&a, "bench.cpu");
        let bad = std::env::temp_dir().join(format!("sb-no-such-{}", uuid::Uuid::new_v4()));
        let opts = RunOptions {
            telemetry: TelemetryChoice::Pawnio,
            hw_errors: HwErrorsChoice::None,
            store_path: None,
            module_dir: Some(bad),
        };
        a.start_run(spec, opts);
        // Nothing is known yet: the sensors are opened off this thread, and the benchmark owns the monitor.
        assert_eq!(a.last_error, None);
        assert!(a.ctrl.is_running() && a.live_is_benchmark());
        let t0 = Instant::now();
        while a.ctrl.is_running() {
            assert!(t0.elapsed() < std::time::Duration::from_secs(30), "the start did not finish");
            a.poll_controller();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let err = a.last_error.clone().expect("the start failed");
        assert!(err.contains("PawnIO"), "{err}");
        assert!(a.last_error_page == View::Bench);
        assert!(a.ctrl.live().is_none(), "no monitor for a run that never started");
        let cause = super::error_lines(&err).0;
        let bench = page_text(1400.0, |ui| a.bench_view(ui));
        let stress = page_text(1400.0, |ui| a.stress_view(ui));
        assert!(bench.iter().any(|l| l.contains(&cause)), "{cause} in {bench:?}");
        assert!(!stress.iter().any(|l| l.contains(&cause)), "{cause} in {stress:?}");
        a.ctrl.shutdown();
    }

    #[test]
    fn start_is_blocked_while_importing() {
        let mut a = app();
        let db = std::env::temp_dir().join(format!("sb-gui-app-{}.db", uuid::Uuid::new_v4()));
        a.db_path = db.clone();
        a.history.import_delay = std::time::Duration::from_secs(2);
        a.history.import_paths(&db, &[std::env::temp_dir().join("x.txt")]);
        assert!(a.history.is_importing());
        let want = Some("Importing a bundle\u{2026}".to_string());
        assert_eq!(a.start_blocker(), want);
        assert_eq!(a.bench_blocker(), want);
        a.run_kind = RunKind::Suite;
        assert_eq!(a.start_blocker(), want);
        assert_eq!(a.suite_blocker(), want);
        a.run_kind = RunKind::Workload;
        assert!(a.history.wait_import(std::time::Duration::from_secs(10)));
        assert_eq!(a.start_blocker(), None);
        assert_eq!(a.bench_blocker(), None);
        a.run_kind = RunKind::Suite;
        a.ensure_suite_checks();
        assert_eq!(a.suite_blocker(), None);
        a.ctrl.shutdown();
    }

    #[derive(Debug)]
    struct FakeDrop(std::path::PathBuf);

    impl egui::DroppedFile for FakeDrop {
        fn path(&self) -> &std::path::Path {
            &self.0
        }

        fn bytes(&self) -> Result<Vec<u8>, String> {
            std::fs::read(&self.0).map_err(|e| e.to_string())
        }
    }

    fn drop_on(a: &mut GuiApp, path: &std::path::Path) {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            dropped_files: vec![std::sync::Arc::new(FakeDrop(path.to_path_buf()))],
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0))),
            ..Default::default()
        };
        ctx.run_ui(input, |ui| a.handle_drops(ui.ctx())).drop_without_applying_deltas();
    }

    fn temp_db() -> std::path::PathBuf {
        std::env::temp_dir().join(format!("sb-gui-app-{}.db", uuid::Uuid::new_v4()))
    }

    fn remove_db(path: &std::path::Path) {
        for ext in ["", "-wal", "-shm"] {
            let mut p = path.to_path_buf().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn a_dropped_bundle_is_imported_through_the_app() {
        // One short stored run, exported as a bundle.
        let src = temp_db();
        let mut ctrl = RunController::new(default_registry().unwrap());
        let opts = RunOptions {
            telemetry: TelemetryChoice::Synthetic,
            hw_errors: HwErrorsChoice::None,
            store_path: Some(src.clone()),
            module_dir: None,
        };
        let mut spec = engine::RunSpec::new("cpu.clock", workload_api::Mode::Stress);
        spec.duration = std::time::Duration::from_secs(1);
        spec.threads = 2;
        spec.params = serde_json::json!({"method": "mix", "mix_steps": 100000});
        spec.telemetry_interval = std::time::Duration::from_millis(100);
        ctrl.start_with(spec, &opts).unwrap();
        let t0 = Instant::now();
        while ctrl.is_running() {
            assert!(t0.elapsed() < std::time::Duration::from_secs(30), "the run did not finish");
            ctrl.poll();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let live = ctrl.live().unwrap();
        let crate::live::StoreStatus::Stored(id) = crate::controller::lock_live(&live).store.clone() else {
            panic!("the run was not stored")
        };
        let bundles = std::env::temp_dir().join(format!("sb-gui-app-bundles-{}", uuid::Uuid::new_v4()));
        let mut h = crate::history::HistoryView::new();
        h.set_bundles_dir(bundles.clone());
        h.save_bundle(&src, &[id]);
        let bundle = h.bundle_result().cloned().unwrap().unwrap();

        // Dropped on the app: the History page opens and the worker imports into the app's database.
        let mut a = app();
        a.db_path = temp_db();
        assert!(a.view == View::Stress);
        drop_on(&mut a, &bundle);
        assert!(a.view == View::History);
        assert!(a.history.wait_import(std::time::Duration::from_secs(10)), "the import did not finish");
        let ok = a.history.import_results()[0].clone().unwrap();
        assert!(ok.contains("imported 1 run"), "{ok}");
        assert!(a.history.is_stale());

        // A run in progress refuses the drop at once, and nothing is imported.
        let mut spec = engine::RunSpec::new("cpu.clock", workload_api::Mode::Stress);
        spec.duration = std::time::Duration::from_secs(60);
        spec.threads = 1;
        spec.params = serde_json::json!({"method": "mix", "mix_steps": 100000});
        a.ctrl.start_with(spec, &RunOptions::default()).unwrap();
        a.history.set_import_blocked(a.ctrl.is_running());
        a.view = View::Stress;
        drop_on(&mut a, &bundle);
        assert!(a.view == View::History);
        assert!(!a.history.is_importing());
        let results = a.history.import_results();
        assert!(matches!(results, [Err(e)] if e == "Can't import during a run."), "{results:?}");
        a.ctrl.shutdown();
        remove_db(&src);
        remove_db(&a.db_path);
        let _ = std::fs::remove_dir_all(&bundles);
    }

    #[test]
    fn a_running_stress_run_belongs_to_the_stress_page_and_blocks_the_bench_page() {
        let mut a = app();
        a.duration_secs = 1;
        a.threads = 1;
        let spec = a.build_spec().unwrap();
        a.start_run(spec, RunOptions::default());
        assert_eq!(a.last_error, None);
        assert!(a.ctrl.is_running() && !a.live_is_benchmark());
        assert_eq!(a.start_blocker().as_deref(), Some("Run in progress"));
        assert_eq!(a.bench_blocker().as_deref(), Some("A stress run is in progress (Stress page)"));
        let bench = page_text(1400.0, |ui| a.bench_view(ui));
        let stress = page_text(1400.0, |ui| a.stress_view(ui));
        assert!(stress.iter().any(|l| l.starts_with("Status\n")), "{stress:?}");
        assert!(!bench.iter().any(|l| l.starts_with("Status\n")), "{bench:?}");
        assert!(bench.iter().any(|l| l == "A stress run is in progress (Stress page)"), "{bench:?}");
        stop_and_wait(&mut a);
    }

    #[test]
    fn a_benchmark_the_registry_lacks_cannot_start() {
        let mut a = app();
        a.descriptors.retain(|d| d.id != "bench.cpu");
        assert_eq!(a.bench_blocker().as_deref(), Some("Not available on this system"));
        a.ctrl.shutdown();
    }

    #[test]
    fn error_lines_split_on_the_last_dash() {
        assert_eq!(super::error_lines("plain"), ("plain".to_string(), None));
        let (c, act) = super::error_lines("cause \u{2014} more \u{2014} do this");
        assert_eq!((c.as_str(), act.as_deref()), ("cause \u{2014} more", Some("do this")));
        let (c, act) = super::error_lines(&format!("{} \u{2014} act", "a".repeat(200)));
        assert_eq!(c.chars().count(), 90);
        assert_eq!(act.as_deref(), Some("act"));
        assert_eq!(super::error_lines(&"b".repeat(200)).0.chars().count(), 90);
    }

    #[test]
    fn nav_bar_renders_problem_states() {
        let ctx = egui::Context::default();
        let _ = crate::fonts::install(&ctx);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(960.0, 600.0))),
            ..Default::default()
        };
        let mut a = app()
            .with_settings_error("Settings file unreadable; using defaults\nC:\\x: bad".into())
            .with_plugins(vec!["first problem\nmore".into(), "second".into()], BTreeMap::new());
        for _ in 0..2 {
            ctx.run_ui(input.clone(), |ui| a.nav_bar(ui)).drop_without_applying_deltas();
        }
        a.plugin_notices.truncate(1);
        ctx.run_ui(input.clone(), |ui| a.nav_bar(ui)).drop_without_applying_deltas();
        a.duration_secs = 1;
        a.threads = 1;
        let spec = a.build_spec().unwrap();
        a.ctrl.start(spec).unwrap();
        assert!(a.ctrl.is_running());
        ctx.run_ui(input.clone(), |ui| a.nav_bar(ui)).drop_without_applying_deltas();
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        assert_eq!(a.start_blocker().as_deref(), Some("Run in progress"));
        a.ctrl.shutdown();
    }

    #[test]
    fn missing_form_renders_without_panic_and_cannot_start() {
        let a = app();
        let id = a.descriptors[a.selected].id.clone();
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
        a.run_kind = RunKind::Suite;
        let text = r#"{"name": "hdr", "description": "d", "steps": [
            {"workload": "cpu.clock", "params": {"method": "mix"}, "mode": "stress", "duration": "1s",
             "threads": 1}]}"#;
        let def = suite::SuiteDef::from_json(text, "test").unwrap();
        // Synthetic telemetry, no hardware sources, not stored: the test never opens real PawnIO, WHEA or NVML.
        a.ctrl.start_suite(def, None, None, None, &RunOptions::default()).unwrap();
        // A suite never counts as a benchmark, whatever its steps' live runs are named.
        assert!(!a.live_is_benchmark());
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(960.0, 600.0))),
            ..Default::default()
        };
        ctx.run_ui(input.clone(), |ui| a.stress_view(ui)).drop_without_applying_deltas();
        let t0 = std::time::Instant::now();
        while a.ctrl.is_running() {
            assert!(t0.elapsed() < std::time::Duration::from_secs(30), "suite did not finish");
            a.ctrl.poll();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        ctx.run_ui(input, |ui| a.stress_view(ui)).drop_without_applying_deltas();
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

    /// A suite JSON text named `name` with one step per `modes` entry ("stress" or "bench").
    fn suite_json(name: &str, modes: &[&str]) -> String {
        let steps: Vec<String> = modes
            .iter()
            .map(|m| format!(r#"{{ "workload": "cpu.heat", "mode": "{m}", "repeats": 3, "duration": "20s" }}"#))
            .collect();
        format!(r#"{{ "name": "{name}", "description": "t", "steps": [{}] }}"#, steps.join(", "))
    }

    /// A user suite with one valid step and the given own label.
    fn labelled_suite(label: &str) -> suite::Loaded {
        let text = serde_json::json!({
            "name": "labelled", "description": "d", "label": label,
            "steps": [{"workload": "cpu.heat", "mode": "stress", "repeats": 3, "duration": "20s"}]
        })
        .to_string();
        suite::Loaded { def: suite::SuiteDef::from_json(&text, "test").unwrap(), source: suite::Source::Builtin }
    }

    #[test]
    fn the_suites_own_label_must_pass_the_label_rule_and_is_started_normalized() {
        let mut a = app();
        a.run_kind = RunKind::Suite;
        for bad in ["#5", &"x".repeat(70), "a\tb"] {
            a.suites.push(labelled_suite(bad));
            a.selected_suite = a.suites.len() - 1;
            a.label = String::new();
            let r = a.start_blocker().unwrap_or_else(|| panic!("{bad:?}"));
            let why = store::normalize_label(bad).unwrap_err();
            assert_eq!(r, format!("Invalid label in suite labelled: {why}"));
            assert_eq!(a.suite_blocker().as_deref(), Some(r.as_str()));
            // A blank-after-trim field is no override.
            a.label = "   ".into();
            assert_eq!(a.start_blocker().as_deref(), Some(r.as_str()));
            // A non-blank field overrides the suite's label: only the field is checked.
            a.label = "rig".into();
            a.ensure_suite_checks();
            assert_eq!(a.start_blocker(), None, "{bad:?}");
            assert_eq!(a.suite_start_args().0.as_deref(), Some("rig"));
            a.label = "#3".into();
            assert!(a.start_blocker().is_some_and(|r| r.starts_with("Invalid label: ")));
        }
        // Padded or blank suite labels reach the run trimmed or absent.
        a.suites.push(labelled_suite(" rig "));
        a.selected_suite = a.suites.len() - 1;
        a.label = String::new();
        a.ensure_suite_checks();
        assert_eq!(a.start_blocker(), None);
        assert_eq!(a.suite_for_start().unwrap().label.as_deref(), Some("rig"));
        let over = a.suite_start_args().0;
        let spec = a.suite_for_start().unwrap().run_spec(0, over.as_deref());
        assert_eq!(spec.label.as_deref(), Some("rig"));
        a.suites.push(labelled_suite("   "));
        a.selected_suite = a.suites.len() - 1;
        a.ensure_suite_checks();
        assert_eq!(a.start_blocker(), None);
        assert_eq!(a.suite_for_start().unwrap().run_spec(0, None).label, None);
        a.ctrl.shutdown();
    }

    #[test]
    fn a_builtin_suite_of_only_bench_steps_is_not_offered_but_stress_and_mixed_ones_are() {
        let (all, _) = suite::load_all(None);
        let baseline = all.iter().find(|l| l.def.name == "baseline").expect("built-in baseline");
        assert!(baseline.def.steps.iter().all(|s| s.mode == workload_api::Mode::Bench));
        assert!(!super::offered_in_app(baseline));
        for l in all.iter().filter(|l| l.def.name != "baseline") {
            assert!(super::offered_in_app(l), "{} is offered", l.def.name);
        }
        // A built-in with a bench step among stress steps is offered; one with no steps counts as not all bench.
        let mut mixed = all.iter().find(|l| l.def.name == "quick-check").unwrap().clone();
        mixed.def.steps[0].mode = workload_api::Mode::Bench;
        assert!(mixed.def.steps.len() > 1 && super::offered_in_app(&mixed));
        mixed.def.steps.clear();
        assert!(super::offered_in_app(&mixed));
    }

    #[test]
    fn a_user_suite_of_only_bench_steps_is_listed_and_runs_as_stress() {
        let dir = std::env::temp_dir().join(format!("sb-gui-suites-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("mine.json"), suite_json("mine", &["bench", "bench"])).unwrap();
        // A user file cannot take a built-in's name: it is skipped with a notice and the built-in stays hidden.
        std::fs::write(dir.join("baseline.json"), suite_json("baseline", &["bench"])).unwrap();
        let (suites, notices) = super::load_offered(Some(&dir));
        let _ = std::fs::remove_dir_all(&dir);
        let mine = suites.iter().find(|l| l.def.name == "mine").expect("the user suite is listed");
        assert!(matches!(mine.source, suite::Source::File(_)));
        assert_eq!(mine.def.steps.len(), 2);
        assert!(mine.def.steps.iter().all(|s| s.mode == workload_api::Mode::Stress && s.repeats.is_none()));
        assert!(suites.iter().all(|l| l.def.name != "baseline"));
        assert_eq!(notices.len(), 1, "{notices:?}");
    }

    #[test]
    fn every_listed_suite_runs_in_stress_mode_and_baseline_is_not_listed() {
        let mut a = app();
        assert!(a.suites.iter().all(|l| l.def.name != "baseline"));
        assert!(!a.suites.is_empty());
        for l in &a.suites {
            assert!(l.def.steps.iter().all(|s| s.mode == workload_api::Mode::Stress && s.repeats.is_none()));
        }
        a.selected_suite = a.suites.len() - 1;
        a.reload_suites();
        assert!(a.suites.iter().all(|l| l.def.name != "baseline"));
        assert!(a.selected_suite < a.suites.len());
        a.ctrl.shutdown();
    }

    #[test]
    fn a_saved_selection_of_a_hidden_suite_falls_back_to_the_default_without_a_message() {
        let gs =
            GuiSettings { run_kind: RunKind::Suite, suite_name: Some("baseline".into()), ..GuiSettings::default() };
        let mut a = app().with_settings(gs, temp_settings_path());
        assert_eq!(a.selected_suite, 0);
        assert!(a.suites.get(a.selected_suite).is_some_and(|l| l.def.name != "baseline"));
        assert!(a.settings_error.is_none() && a.last_error.is_none());
        assert!(a.suite_notices.iter().all(|n| !n.contains("baseline")), "{:?}", a.suite_notices);
        a.ctrl.shutdown();
    }

    fn temp_settings_path() -> std::path::PathBuf {
        std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()))
    }

    /// An app whose store holds one overdue baseline benchmark run (30 days old) and a reminder after 7 days. The
    /// settings path is only set (never written) so the reminder is active.
    fn app_with_an_overdue_baseline() -> GuiApp {
        let mut a = app();
        a.db_path = temp_db();
        crate::track_view::tests::record_bench_memory(
            &a.db_path,
            store::DEFAULT_TRACK_LABEL,
            chrono::Utc::now() - chrono::Duration::days(30),
            1.0,
        );
        a.settings_path = Some(temp_settings_path());
        a.track_reminder_days = 7.0;
        a
    }

    #[test]
    fn the_overdue_reminder_is_computed_off_the_ui_thread() {
        let mut a = app_with_an_overdue_baseline();
        a.refresh_reminder();
        let running = a.reminder_job.is_some();
        let waited = a.wait_reminder(std::time::Duration::from_secs(10));
        let still_running = a.poll_reminder();
        let expected = crate::track_view::overdue_check(
            &a.db_path,
            store::DEFAULT_TRACK_LABEL,
            7.0,
            chrono::Utc::now(),
            &workload_names(&a.descriptors, &a.plugin_labels),
        );
        let applied = a.track_reminder.clone();
        remove_db(&a.db_path);
        a.ctrl.shutdown();
        assert!(running);
        assert!(waited && !still_running);
        assert!(expected.is_some(), "the fixture must be overdue");
        assert_eq!(applied, expected);
    }

    #[test]
    fn a_dismissed_reminder_stays_dismissed_when_its_job_lands() {
        let mut a = app_with_an_overdue_baseline();
        a.refresh_reminder();
        let running = a.reminder_job.is_some();
        a.reminder_dismissed = true;
        a.track_reminder = None;
        let waited = a.wait_reminder(std::time::Duration::from_secs(10));
        a.poll_reminder();
        let shown = a.track_reminder.clone();
        remove_db(&a.db_path);
        a.ctrl.shutdown();
        assert!(running && waited);
        assert_eq!(shown, None);
    }

    #[test]
    fn stale_source_settings_are_ignored() {
        let gs: GuiSettings = serde_json::from_str(
            r#"{"telemetry":"none","hw_errors":"mca","module_dir":"X:\\nope","workload_id":"cpu.heat"}"#,
        )
        .unwrap();
        let mut a = app().with_settings(gs, temp_settings_path());
        assert_eq!(a.descriptors[a.selected].id, "cpu.heat");
        let o = a.run_options();
        assert_eq!(o.telemetry, TelemetryChoice::Auto);
        assert_eq!(o.hw_errors, HwErrorsChoice::Auto);
        assert_eq!(o.module_dir, None);
        let snap = serde_json::to_string(&a.settings_snapshot()).unwrap();
        for gone in ["telemetry", "module_dir", "hw_errors"] {
            assert!(!snap.contains(gone), "{gone} in {snap}");
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn stale_track_settings_are_ignored() {
        let gs: GuiSettings = serde_json::from_str(
            r#"{"track_reminder_days":3,"track_last":5,"track_include_failed":true,"track_drop_pct":1}"#,
        )
        .unwrap();
        let mut a = app().with_settings(gs, temp_settings_path());
        assert_eq!(a.track_reminder_days, 3.0);
        let req = a.track.request(a.track_reminder_days, chrono::Utc::now());
        assert_eq!(req.last, crate::track_view::DEFAULT_LAST);
        assert!(!req.include_failed);
        assert_eq!(crate::track_view::TrackView::params(), analysis::longitudinal::LongParams::default());
        let snap = serde_json::to_string(&a.settings_snapshot()).unwrap();
        for gone in ["track_last", "track_include_failed", "track_drop_pct"] {
            assert!(!snap.contains(gone), "{gone} in {snap}");
        }
        a.ctrl.shutdown();
    }

    #[test]
    fn history_and_track_refresh_on_tab_open_run_end_and_suite_step_end() {
        let mut a = app();
        // Fresh views start stale; draw them as fresh.
        let fresh = |a: &mut GuiApp| {
            a.history.refresh(&std::env::temp_dir());
            a.track.recompute(&std::env::temp_dir(), 0.0, chrono::Utc::now());
            assert!(!a.history.is_stale() && !a.track.is_stale());
        };
        fresh(&mut a);
        // Tab open: History and Track refresh, the Stress and Bench pages do not.
        a.open_tab(View::Stress);
        assert!(!a.history.is_stale() && !a.track.is_stale());
        a.open_tab(View::Bench);
        assert!(!a.history.is_stale() && !a.track.is_stale());
        a.open_tab(View::History);
        assert!(a.history.is_stale() && !a.track.is_stale());
        fresh(&mut a);
        a.open_tab(View::Track);
        assert!(a.track.is_stale() && !a.history.is_stale());
        fresh(&mut a);
        // A run ends: both refresh, once.
        a.note_run_state(true, 0);
        assert!(!a.history.is_stale() && !a.track.is_stale());
        a.note_run_state(false, 0);
        assert!(a.history.is_stale() && a.track.is_stale());
        fresh(&mut a);
        a.note_run_state(false, 0);
        assert!(!a.history.is_stale() && !a.track.is_stale());
        // A step of a running suite finishes: both refresh while the suite is still running.
        a.note_run_state(true, 0);
        a.note_run_state(true, 1);
        assert!(a.history.is_stale() && a.track.is_stale());
        fresh(&mut a);
        a.note_run_state(true, 1);
        assert!(!a.history.is_stale() && !a.track.is_stale(), "no new step, no refresh");
        a.note_run_state(true, 2);
        assert!(a.history.is_stale() && a.track.is_stale());
        fresh(&mut a);
        // The suite ends (its step count resets), then a new one starts: its first step refreshes again.
        a.note_run_state(false, 0);
        fresh(&mut a);
        a.note_run_state(true, 0);
        a.note_run_state(true, 1);
        assert!(a.history.is_stale());
        a.ctrl.shutdown();
    }

    #[test]
    fn clicking_the_open_history_tab_returns_to_the_list() {
        let mut a = app();
        a.open_tab(View::History);
        a.history.open_compare(vec![1, 2]);
        a.open_tab(View::Track);
        a.open_tab(View::History);
        assert_eq!(a.history.page(), crate::history::HistoryPage::Compare, "entering History keeps the page");
        assert!(a.history.is_stale());
        a.history.refresh(&std::env::temp_dir());
        a.open_tab(View::History);
        assert_eq!(a.history.page(), crate::history::HistoryPage::List);
        assert!(a.history.is_stale(), "clicking the open tab refreshes it");
        a.ctrl.shutdown();
    }

    #[test]
    fn stale_abort_extras_are_ignored() {
        let stale = r#"{"temp_on":true,"hw_on":true,"hw_errors":5,"stall_on":true,"stall_secs":3,"sustain":9}"#;
        let gs: GuiSettings =
            serde_json::from_str(&format!(r#"{{"abort":{stale},"suite_abort":{stale}}}"#)).unwrap();
        let mut a = app().with_settings(gs, temp_settings_path());
        let lim = a.build_spec().unwrap().abort;
        assert_eq!(lim.temp_c, Some(95.0));
        assert_eq!((lim.hw_errors, lim.stall, lim.power_w, lim.sustain), (None, None, None, 1));
        let overlay = a.suite_start_args().2.expect("temperature is on");
        assert_eq!(overlay.temp_c, Some(95.0));
        assert_eq!((overlay.hw_errors, overlay.stall, overlay.sustain), (None, None, None));
        a.ctrl.shutdown();
        // Only a removed limit on: nothing is on any more.
        let gs: GuiSettings =
            serde_json::from_str(r#"{"suite_abort":{"hw_on":true},"abort":{"stall_on":true},"run_kind":"suite"}"#)
                .unwrap();
        let mut b = app().with_settings(gs, temp_settings_path());
        assert!(b.suite_start_args().2.is_none());
        assert_eq!(b.advanced_changed(), 0);
        assert!(b.build_spec().unwrap().abort.is_empty());
        b.ctrl.shutdown();
    }

    #[test]
    fn suite_start_args_trim_the_label_and_follow_the_ticks() {
        let mut a = app();
        assert_eq!(a.suite_start_args(), (None, None, None));
        a.label = "  PBO +200 ".into();
        a.ambient_c = 21.5;
        assert_eq!(a.suite_start_args(), (Some("PBO +200".into()), None, None));
        a.ambient_on = true;
        a.label = "   ".into();
        a.suite_abort.power_on = true;
        let (label, ambient, overlay) = a.suite_start_args();
        assert_eq!((label, ambient), (None, Some(21.5)));
        assert_eq!(overlay.expect("power is on").power_w, Some(250.0));
        a.ctrl.shutdown();
    }

    #[test]
    fn saved_store_off_reaches_the_run_and_counts() {
        let mut d = app();
        assert!(d.run_options().store_path.is_some());
        d.ctrl.shutdown();
        let gs: GuiSettings = serde_json::from_str(r#"{"store_enabled":false}"#).unwrap();
        let mut a = app().with_settings(gs, temp_settings_path());
        assert_eq!(a.run_options().store_path, None);
        assert_eq!(a.advanced_changed(), 1);
        a.run_kind = RunKind::Suite;
        assert_eq!(a.advanced_changed(), 1);
        a.store_enabled = true;
        assert!(a.run_options().store_path.is_some());
        assert_eq!(a.advanced_changed(), 0);
        a.ctrl.shutdown();
    }

    fn visible_of(a: &GuiApp, id: &str) -> Option<FieldValue> {
        a.forms[id].fields.iter().find(|f| f.key == "visible").map(|f| f.value.clone())
    }

    #[test]
    fn show_window_is_remembered_per_workload() {
        let mut d = app();
        assert_eq!(visible_of(&d, "gpu.raster"), Some(FieldValue::Bool(false)));
        assert_eq!(d.settings_snapshot().show_window, GuiSettings::default().show_window);
        assert!(d.settings_snapshot().show_window.is_empty());
        d.ctrl.shutdown();
        let path = temp_settings_path();
        let gs = GuiSettings {
            show_window: vec!["gpu.raster".into(), "cpu.heat".into(), "nope".into()],
            ..GuiSettings::default()
        };
        let mut a = app().with_settings(gs, path.clone());
        assert_eq!(visible_of(&a, "gpu.raster"), Some(FieldValue::Bool(true)));
        assert_eq!(visible_of(&a, "gpu.ray"), Some(FieldValue::Bool(false)));
        assert_eq!(visible_of(&a, "cpu.heat"), None);
        assert!(!path.exists());
        assert_eq!(a.saved, Some(a.settings_snapshot()), "a restore does not mark the settings changed");
        assert_eq!(a.settings_snapshot().show_window, ["gpu.raster"]);
        // The restored tick reaches the run.
        let raster = a.descriptors[idx(&a, "gpu.raster")].clone();
        let ray = a.descriptors[idx(&a, "gpu.ray")].clone();
        assert_eq!(a.run_params(&raster, &a.forms["gpu.raster"]).unwrap()["visible"], true);
        assert_eq!(a.run_params(&ray, &a.forms["gpu.ray"]).unwrap()["visible"], false);
        // Ticking the other one is saved too, sorted.
        set_field(&mut a, "gpu.ray", "visible", FieldValue::Bool(true));
        assert_eq!(a.settings_snapshot().show_window, ["gpu.raster", "gpu.ray"]);
        set_field(&mut a, "gpu.raster", "visible", FieldValue::Bool(false));
        assert_eq!(a.settings_snapshot().show_window, ["gpu.ray"]);
        a.ctrl.shutdown();
    }

    #[test]
    fn hidden_sensors_are_restored_snapshotted_and_saved_when_they_change() {
        let mut d = app();
        assert!(d.hidden_sensors.is_empty());
        assert!(d.settings_snapshot().hidden_sensors.is_empty());
        d.ctrl.shutdown();
        let path = temp_settings_path();
        let gs = GuiSettings {
            hidden_sensors: vec!["gpu/PowerW/W/power".into(), "cpu/ClockMhz/MHz/active_clock".into()],
            ..GuiSettings::default()
        };
        let mut a = app().with_settings(gs, path.clone());
        assert_eq!(a.hidden_sensors.keys(), ["cpu/ClockMhz/MHz/active_clock", "gpu/PowerW/W/power"]);
        assert_eq!(a.settings_snapshot().hidden_sensors, ["cpu/ClockMhz/MHz/active_clock", "gpu/PowerW/W/power"]);
        assert!(!path.exists());
        assert_eq!(a.saved, Some(a.settings_snapshot()), "a restore does not mark the settings changed");
        // A change in the menu changes the snapshot, which is what gets a save going.
        a.hidden_sensors.set_hidden("cpu/EffectiveClockMhz/MHz/eff_clock", true);
        assert_ne!(a.saved, Some(a.settings_snapshot()));
        assert_eq!(a.settings_snapshot().hidden_sensors.len(), 3);
        a.hidden_sensors.show_all();
        assert!(a.settings_snapshot().hidden_sensors.is_empty());
        assert_ne!(a.saved, Some(a.settings_snapshot()));
        a.ctrl.shutdown();
    }

    #[test]
    fn setup_panel_renders_suite_tab() {
        let mut a = app();
        a.run_kind = RunKind::Suite;
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        render_panel(&mut a, egui::vec2(1400.0, 900.0));
        a.descriptors.clear();
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        a.run_kind = RunKind::Workload;
        render_panel(&mut a, egui::vec2(960.0, 600.0));
        a.ctrl.shutdown();
    }

    #[test]
    fn category_tab_leaves_suite_kind() {
        let mut a = app_on("cpu.heat", engine::Pinning::None);
        a.run_kind = RunKind::Suite;
        a.pick_category(picker::Category::Gpu);
        assert_eq!(a.run_kind, RunKind::Workload);
        assert!(a.descriptors[a.selected].id.starts_with("gpu."), "{}", a.descriptors[a.selected].id);
        a.ctrl.shutdown();
    }

    #[test]
    fn duration_custom_rules() {
        assert!(super::DURATION_PRESETS.iter().any(|&(s, _)| s == 60));
        for &(secs, _) in super::DURATION_PRESETS {
            assert!(!duration_is_custom(secs, false), "{secs}");
            assert!(duration_is_custom(secs, true), "{secs}");
        }
        assert!(duration_is_custom(61, false));
        // The short presets of the old bench mode are gone.
        assert!(duration_is_custom(10, false));
        let size = egui::vec2(960.0, 600.0);
        let mut a = app();
        render(&mut a, size);
        a.duration_custom = true;
        render(&mut a, size);
        a.duration_secs = 61;
        a.duration_custom = false;
        render(&mut a, size);
        a.ctrl.shutdown();
    }

    #[test]
    fn selecting_storage_relists_drives() {
        let mut a = app();
        a.select_workload(idx(&a, "cpu.heat"));
        a.volumes = Some(Vec::new());
        a.select_workload(idx(&a, "gpu.heat"));
        assert!(a.volumes.is_some(), "a non-storage workload keeps the list");
        let st = idx(&a, "storage.throughput");
        a.select_workload(st);
        assert!(a.volumes.is_none());
        a.volumes = Some(Vec::new());
        a.select_workload(st);
        assert!(a.volumes.is_some(), "re-selecting keeps the list");
        // Leaving a Cycle for the storage workload that was hidden behind it re-lists the drives too.
        a.select_cycle(picker::Category::Storage);
        assert_eq!(a.selected, st);
        a.volumes = Some(Vec::new());
        a.select_workload(st);
        assert!(a.volumes.is_none());
        a.ctrl.shutdown();
    }

    #[test]
    fn drive_picker_renders_with_and_without_other_folder() {
        let size = egui::vec2(960.0, 600.0);
        let mut a = app_on("storage.throughput", engine::Pinning::None);
        render(&mut a, size);
        a.other_folder = true;
        render(&mut a, size);
        a.other_folder = false;
        set_field(&mut a, "storage.throughput", "dir", FieldValue::Text("D:\\no\\such\\folder".into()));
        render(&mut a, size);
        a.volumes = Some(Vec::new());
        render(&mut a, size);
        a.other_folder = true;
        render(&mut a, size);
        a.ctrl.shutdown();
    }

    #[test]
    fn first_sentence_edges() {
        assert_eq!(first_sentence(""), "");
        assert_eq!(first_sentence("   "), "");
        assert_eq!(first_sentence("One."), "One.");
        assert_eq!(first_sentence("One. Two."), "One.");
        assert_eq!(first_sentence("No dot"), "No dot");
        assert_eq!(first_sentence("v1.5 is x. Y"), "v1.5 is x.");
        assert_eq!(first_sentence("  Padded.  Next"), "Padded.");
        assert_eq!(first_sentence("Line one.\nLine two."), "Line one.");
        assert_eq!(first_sentence("é. ü"), "é.");
    }

    #[test]
    fn about_tile_text_comes_from_the_descriptions() {
        let mut a = app();
        for d in a.descriptors.iter().filter(|d| !analysis::bench::is_benchmark(&d.id)) {
            let first = first_sentence(&d.description);
            assert!(!first.is_empty(), "{}", d.id);
            assert!(first.ends_with('.'), "{}: {first}", d.id);
            assert_eq!(first, d.description.trim(), "{}: one sentence", d.id);
        }
        // Each warning belongs to a built-in workload.
        for (id, text) in ABOUT_WARNINGS {
            assert!(a.descriptors.iter().any(|d| d.id == *id), "{id}: not a registered workload");
            assert!(!text.contains('\n') && text.chars().count() <= 48, "{text}");
        }
        a.ctrl.shutdown();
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
        for &(secs, _) in super::DURATION_PRESETS {
            assert!((1..=86_400).contains(&secs));
            let (h, m, s) = super::split_hms(secs);
            assert_eq!(super::join_hms(h, m, s), secs);
        }
    }

    #[test]
    fn step_bound_text_shows_idle_and_cooldown() {
        let text = r#"{"name": "soak", "description": "d", "steps": [
            {"workload": "cpu.heat", "duration": "45s"},
            {"workload": "cpu.heat", "duration": "10m", "idle_before": "30s"},
            {"workload": "cpu.heat", "duration": "30m", "idle_before": "2m", "cooldown": "5m"},
            {"workload": "cpu.heat", "duration": "20s", "iterations": 5, "cooldown": "1m"},
            {"workload": "cpu.heat", "duration": "45s", "idle_before": "0s", "cooldown": "0s"}]}"#;
        let def = suite::SuiteDef::from_json(text, "test").unwrap();
        let got: Vec<String> = def.steps.iter().map(super::step_bound_text).collect();
        assert_eq!(
            got,
            [
                "45 s",
                "10 min + idle baseline 30 s",
                "30 min + idle baseline 2 min + cooldown 5 min",
                "20 s or 5 iterations + cooldown 1 min",
                "45 s",
            ]
        );
    }

    #[test]
    fn a_custom_duration_edit_carries_into_hours_when_committed() {
        let mut a = app();
        a.duration_custom = true;
        a.dur_edit = Some((0, 75, 0));
        a.duration_secs = 4500;
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(a.dur_edit.is_none());
        assert_eq!(super::split_hms(a.duration_secs), (1, 15, 0));
        assert!(lines.concat().contains("1 h15 min0 s"), "{lines:?}");
        // The seconds carry the same way: 0:59:61 is 1 h 0 min 1 s.
        a.dur_edit = Some((0, 59, 61));
        a.duration_secs = super::join_hms(0, 59, 61);
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(a.dur_edit.is_none());
        assert_eq!(super::split_hms(a.duration_secs), (1, 0, 1));
        assert!(lines.concat().contains("1 h0 min1 s"), "{lines:?}");
        // The most the field holds is 24 h.
        a.dur_edit = Some((24, 30, 0));
        a.duration_secs = super::join_hms(24, 30, 0);
        page_text(1000.0, |ui| a.setup_form(ui));
        assert!(a.dur_edit.is_none());
        assert_eq!(a.duration_secs, 86_400);
        // Picking a preset leaves nothing of an old edit behind.
        a.duration_custom = false;
        a.duration_secs = 60;
        a.dur_edit = Some((0, 1, 0));
        page_text(1000.0, |ui| a.setup_form(ui));
        assert!(a.dur_edit.is_none());
        a.ctrl.shutdown();
    }

    #[test]
    fn a_default_app_shows_no_pawnio_line() {
        let mut a = app();
        assert!(a.pawnio_info(false).is_none());
        let lines = page_text(1000.0, |ui| a.setup_panel(ui));
        assert!(!lines.iter().any(|l| l.contains("PawnIO")), "{lines:?}");
        a.ctrl.shutdown();
    }

    #[test]
    fn a_missing_driver_informs_but_never_blocks() {
        let mut a = app().with_pawnio_status(false, Some("x".into()));
        let (line, hover, warn) = a.pawnio_info(false).expect("info");
        assert_eq!(line, "CPU sensors unavailable \u{2014} install PawnIO");
        assert!(!warn);
        assert!(hover.contains("(x)") && hover.contains("WHEA"), "{hover}");
        assert!(!hover.contains("abort limit"), "{hover}");
        assert_eq!(a.start_blocker(), None);
        a.abort.temp_on = true;
        let (_, hover, warn) = a.pawnio_info(a.abort.enabled_count() > 0).expect("info");
        assert!(warn && hover.contains("abort limit"), "{hover}");
        assert_eq!(a.start_blocker(), None);
        // A driver that is present (or a probe without a reason) says what it knows.
        assert!(app().with_pawnio_status(true, None).pawnio_info(false).is_none());
        let b = app().with_pawnio_status(false, None);
        assert!(b.pawnio_info(false).unwrap().1.contains("(not found)"));
        // The line shows above Start on the Stress page (both tabs) and on the Bench page.
        a.abort.temp_on = false;
        let lines = page_text(1000.0, |ui| a.setup_panel(ui));
        assert!(has_line(&lines, "CPU sensors unavailable \u{2014} install PawnIO"), "{lines:?}");
        a.run_kind = RunKind::Suite;
        let lines = page_text(1000.0, |ui| a.setup_panel(ui));
        assert!(has_line(&lines, "CPU sensors unavailable \u{2014} install PawnIO"), "{lines:?}");
        let lines = page_text(1000.0, |ui| a.bench_panel(ui));
        assert!(has_line(&lines, "CPU sensors unavailable \u{2014} install PawnIO"), "{lines:?}");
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

    #[test]
    fn info_notes_are_the_healthy_setup_confirmations() {
        // Hidden: producer strings of controller.rs / telemetry that only confirm a working setup.
        for n in [
            "telemetry: off",
            "store: C:\\Users\\x\\stressbench.db",
            "telemetry: nvml (RTX 4090, driver 555)",
            "telemetry: amd via PawnIO (16 cores, P0 4300 MHz, tctl on)",
            "telemetry: intel via PawnIO (24 cores, hybrid, base 3200 MHz, temp on, power pkg+pp0, vid 8/24 cores)",
            "hw-errors: whea on, mca on (32 banks)",
            "hw-errors: whea on, mca on (32 banks, 16 memory)",
            "hw-errors: whea on, mca off",
            "hw-errors: whea off, mca on (32 banks)",
        ] {
            assert!(is_info_note(n), "{n}");
        }
        // Shown: failures, skips, fakes, blind sources and anything unknown.
        for n in [
            "telemetry: PawnIO unavailable (driver missing) \u{2014} install PawnIO",
            "telemetry: NVML unavailable (no dll)",
            "telemetry: nvml skipped: 1 device",
            "telemetry: synthetic (fake data)",
            "telemetry: running without telemetry",
            "hw-errors: whea off, mca off",
            "hw-errors: whea on, mca on (32 banks; virtualized: hypervisor present, likely blind)",
            "hw-errors: MCA polling unavailable (x)",
            "hw-errors: WHEA subscription unavailable (x)",
            "store disabled: cannot open",
            "interrupted-run check failed: x",
            "interrupted-suite check failed: x",
            "previous run 3 (cpu.clock) was interrupted: x",
            "Step 2: sensors differ from the pre-start check (x)",
            "Step 1: some pre-flight warning",
            "Suite 3 could not be saved as finished: already finished",
            "note: large pages unavailable, memory workloads use 4 KiB pages: x",
            "something nobody has seen",
        ] {
            assert!(!is_info_note(n), "{n}");
        }
    }

    fn suite_header_lines(p: &crate::suite_run::SuiteProgress) -> Vec<String> {
        crate::monitor::test_text::rendered_lines(900.0, |ui| {
            suite_header(ui, p, true);
        })
    }

    #[test]
    fn suite_header_hides_info_notes_and_shows_warnings() {
        let p = crate::suite_run::SuiteProgress {
            name: "t".into(),
            notes: vec!["store: C:\\x".into(), "store disabled: x".into(), "telemetry: off".into()],
            ..Default::default()
        };
        let lines = suite_header_lines(&p);
        assert!(lines.iter().any(|l| l.starts_with("Suite t")), "{lines:?}");
        assert!(lines.iter().any(|l| l == "store disabled: x"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("store: C:") || l == "telemetry: off"), "{lines:?}");
        // The notes themselves are untouched.
        assert_eq!(p.notes.len(), 3);
    }

    #[test]
    fn suite_header_offers_one_export_menu_once_stored_and_ended() {
        let mut p =
            crate::suite_run::SuiteProgress { name: "t".into(), error: Some("boom".into()), ..Default::default() };
        let lines = suite_header_lines(&p);
        assert!(!lines.iter().any(|l| l.contains("Export")), "not stored: {lines:?}");
        p.suite_id = Some(3);
        let lines = suite_header_lines(&p);
        assert!(lines.iter().any(|l| l == "Export \u{25be}"), "{lines:?}");
        assert!(!lines.iter().any(|l| l == "Export HTML" || l == "Export Markdown"), "{lines:?}");
    }

    // ---- the Cycle entry of the Stress page ----

    fn settings_path() -> std::path::PathBuf {
        std::env::temp_dir().join(format!("sb-gui-settings-{}.json", uuid::Uuid::new_v4()))
    }

    /// The dropdown of the shown part as the page lists it: "Cycle" (when it has one), then the workload names.
    fn entry_names(a: &GuiApp) -> Vec<String> {
        a.picker_entries()
            .iter()
            .map(|e| match e {
                super::Choice::Cycle => "Cycle".to_string(),
                super::Choice::Workload(i) => a.descriptors[*i].name.clone(),
            })
            .collect()
    }

    fn name_of(a: &GuiApp, id: &str) -> String {
        a.descriptors[idx(a, id)].name.clone()
    }

    #[test]
    fn cycle_is_selected_by_default_on_the_cpu_tile_and_listed_first() {
        let mut a = fresh_app();
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        assert_eq!(a.shown_category(), Some(picker::Category::Cpu));
        assert_eq!(entry_names(&a), ["Cycle".to_string(), name_of(&a, "cpu.clock"), name_of(&a, "cpu.heat")]);
        // The invariant: the hidden single workload is one of the part.
        let cur = &a.descriptors[a.selected];
        assert_eq!(picker::workload_category(&cur.id, cur.class), picker::Category::Cpu);
        assert_eq!((a.stress_cycle_count, a.stress_cycle_secs), (1, 900));
        assert!(a.build_spec().is_none(), "no single-run path starts a cycle");
        assert_eq!(a.start_blocker(), None);
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(has_line(&lines, "Cycle"), "the dropdown shows Cycle: {lines:?}");
        a.ctrl.shutdown();
    }

    #[test]
    fn dropdown_order_matches_the_cycle_of_every_part() {
        use picker::Category;
        let mut a = fresh_app();
        let want = |part: Category| -> Vec<&'static str> {
            match part {
                Category::Cpu => vec!["cpu.clock", "cpu.heat"],
                Category::Memory => vec!["mem.bandwidth", "mem.latency", "mem.stability"],
                Category::Gpu => vec![
                    "gpu.compute",
                    "gpu.raster",
                    "gpu.ray",
                    "gpu.mixed",
                    "gpu.heat",
                    "gpu.bandwidth",
                    "gpu.vram",
                    "gpu.pcie",
                ],
                Category::Storage if cfg!(windows) => {
                    vec!["storage.responsiveness", "storage.throughput", "storage.sustained"]
                }
                _ => Vec::new(),
            }
        };
        for part in [Category::Cpu, Category::Memory, Category::Gpu, Category::Storage] {
            let ids = want(part);
            if ids.is_empty() {
                assert!(a.cycle_plan(part).is_none(), "{part:?}");
                continue;
            }
            a.pick_category(part);
            a.select_cycle(part);
            let plan = a.cycle_plan(part).expect("a part with workloads").expect("params");
            let plan_ids: Vec<&str> = plan.workloads.iter().map(|w| w.id.as_str()).collect();
            assert_eq!(plan_ids, ids, "{part:?}");
            let mut names = vec!["Cycle".to_string()];
            names.extend(plan.workloads.iter().map(|w| w.name.clone()));
            assert_eq!(entry_names(&a), names, "{part:?}: the dropdown and the Cycle share one order");
        }
        a.pick_category(Category::System);
        assert_eq!(entry_names(&a), [name_of(&a, "cpu.memory"), name_of(&a, "sys.power")]);
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_every_part_but_system_lists_it_first_and_system_has_none() {
        let mut a = fresh_app();
        let groups = picker::group_workloads(&a.descriptors, &a.plugin_labels);
        for (c, rows) in &groups {
            a.pick_category(*c);
            assert_eq!(a.shown_category(), Some(*c));
            let names = entry_names(&a);
            if c.has_cycle() {
                assert_eq!(a.stress_cycle_part, Some(*c), "{c:?}");
                assert_eq!(names[0], "Cycle");
                assert_eq!(names.len(), rows.len() + 1);
            } else {
                assert_eq!(*c, picker::Category::System);
                assert_eq!(a.stress_cycle_part, None);
                assert!(!names.iter().any(|n| n == "Cycle"), "{names:?}");
                assert_eq!(names.len(), rows.len());
                assert!(a.build_spec().is_some());
            }
        }
        assert!(groups.iter().any(|(c, _)| *c == picker::Category::System));
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_saved_single_workload_is_kept_and_each_tile_remembers_its_choice() {
        let gs = GuiSettings { workload_id: Some("mem.latency".into()), ..GuiSettings::default() };
        let mut a = fresh_app().with_settings(gs, settings_path());
        assert_eq!(a.descriptors[a.selected].id, "mem.latency");
        assert_eq!(a.stress_cycle_part, None);
        a.pick_category(picker::Category::Gpu);
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Gpu), "a tile never visited shows its Cycle");
        a.pick_category(picker::Category::Memory);
        assert_eq!(a.stress_cycle_part, None);
        assert_eq!(a.descriptors[a.selected].id, "mem.latency");
        // Cycle -> other tile -> back: the Cycle again. Workload -> other tile -> back: the workload.
        a.pick_category(picker::Category::Cpu);
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        a.pick_category(picker::Category::Memory);
        assert_eq!(a.descriptors[a.selected].id, "mem.latency");
        a.pick_category(picker::Category::Cpu);
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        // Picking a workload from the dropdown leaves the Cycle; picking Cycle again returns to it.
        a.select_workload(idx(&a, "cpu.heat"));
        assert_eq!(a.stress_cycle_part, None);
        assert!(a.build_spec().is_some());
        a.select_cycle(picker::Category::Cpu);
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        assert!(a.build_spec().is_none());
        a.pick_category(picker::Category::Gpu);
        a.pick_category(picker::Category::Cpu);
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_saved_part_restores_its_cycle_and_bad_keys_are_ignored() {
        let gs = GuiSettings { stress_cycle_part: Some("gpu".into()), ..GuiSettings::default() };
        let mut a = fresh_app().with_settings(gs, settings_path());
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Gpu));
        assert_eq!(a.shown_category(), Some(picker::Category::Gpu));
        assert!(a.descriptors[a.selected].id.starts_with("gpu."));
        assert_eq!(a.settings_snapshot().stress_cycle_part.as_deref(), Some("gpu"));
        a.ctrl.shutdown();
        // The Cycle wins over the saved workload id, which a snapshot writes alongside it.
        let gs = GuiSettings {
            stress_cycle_part: Some("memory".into()),
            workload_id: Some("cpu.heat".into()),
            ..GuiSettings::default()
        };
        let mut a = fresh_app().with_settings(gs, settings_path());
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Memory));
        assert!(a.descriptors[a.selected].id.starts_with("mem."));
        a.ctrl.shutdown();
        // An unknown key, System (no Cycle) and an empty part fall back to the saved workload.
        for key in ["nope", "system", ""] {
            let gs = GuiSettings {
                stress_cycle_part: Some(key.into()),
                workload_id: Some("mem.latency".into()),
                ..GuiSettings::default()
            };
            let mut a = fresh_app().with_settings(gs, settings_path());
            assert_eq!(a.stress_cycle_part, None, "{key:?}");
            assert_eq!(a.descriptors[a.selected].id, "mem.latency", "{key:?}");
            a.ctrl.shutdown();
        }
        // Settings with neither leave the page on its default selection.
        let mut a = fresh_app().with_settings(GuiSettings::default(), settings_path());
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_settings_snapshot_round_trips_count_secs_and_part() {
        let mut a = fresh_app();
        a.stress_cycle_count = 7;
        a.stress_cycle_secs = 125;
        a.select_cycle(picker::Category::Memory);
        let snap = a.settings_snapshot();
        assert_eq!(
            (snap.stress_cycle_part.as_deref(), snap.stress_cycle_count, snap.stress_cycle_secs),
            (Some("memory"), 7, 125)
        );
        a.ctrl.shutdown();
        let mut b = fresh_app().with_settings(snap, settings_path());
        assert_eq!(b.stress_cycle_part, Some(picker::Category::Memory));
        assert_eq!((b.stress_cycle_count, b.stress_cycle_secs), (7, 125));
        // A single workload selected: no part is saved.
        b.select_workload(idx(&b, "mem.latency"));
        assert_eq!(b.settings_snapshot().stress_cycle_part, None);
        // Out-of-range saved values are clamped.
        let gs = GuiSettings { stress_cycle_count: 500, stress_cycle_secs: 0, ..GuiSettings::default() };
        let mut c = fresh_app().with_settings(gs, settings_path());
        assert_eq!((c.stress_cycle_count, c.stress_cycle_secs), (99, 1));
        b.ctrl.shutdown();
        c.ctrl.shutdown();
    }

    #[test]
    fn cycle_form_shows_its_own_controls_and_hides_the_single_run_ones() {
        let mut a = fresh_app();
        a.core_ids = vec![0, 1];
        a.core_sel = vec![true; 2];
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        let total = "Total: 2 workloads \u{d7} 1 cycle \u{d7} 15 min = 30 min";
        for want in ["Cycles", "Workload duration", total, "Label"] {
            assert!(has_line(&lines, want), "{want:?} missing: {lines:?}");
        }
        assert!(
            has_line(
                &lines,
                "Workloads this PC does not support are skipped. Each workload uses the options set on its own entry."
            ),
            "{lines:?}"
        );
        let (clock, heat) = (name_of(&a, "cpu.clock"), name_of(&a, "cpu.heat"));
        let about = format!("Runs each CPU workload in turn: {clock}, {heat}.");
        assert!(has_line(&lines, &about), "{about:?} missing: {lines:?}");
        for hidden in ["Duration", "Cores", "Reset", "Instruction set", "Load"] {
            assert!(!has_line(&lines, hidden), "{hidden:?} is shown in a cycle: {lines:?}");
        }
        assert!(lines.iter().any(|l| l.starts_with("Advanced")), "{lines:?}");
        // The total follows the count and the duration, with singular and plural.
        a.stress_cycle_count = 3;
        a.stress_cycle_secs = 60;
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(has_line(&lines, "Total: 2 workloads \u{d7} 3 cycles \u{d7} 1 min = 6 min"), "{lines:?}");
        a.pick_category(picker::Category::Memory);
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(has_line(&lines, "Total: 3 workloads \u{d7} 3 cycles \u{d7} 1 min = 9 min"), "{lines:?}");
        // The single-run form is back for a workload, and its duration is its own.
        a.select_workload(idx(&a, "mem.latency"));
        let lines = page_text(1000.0, |ui| a.setup_form(ui));
        assert!(has_line(&lines, "Duration") && !has_line(&lines, "Workload duration"), "{lines:?}");
        assert_eq!(a.duration_secs, 60);
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_form_renders_in_every_size_part_and_custom_duration() {
        let mut a = fresh_app();
        let groups = picker::group_workloads(&a.descriptors, &a.plugin_labels);
        for (c, _) in &groups {
            a.pick_category(*c);
            for size in [egui::vec2(960.0, 600.0), egui::vec2(1400.0, 900.0)] {
                render(&mut a, size);
                render_panel(&mut a, size);
            }
        }
        a.pick_category(picker::Category::Cpu);
        a.stress_cycle_secs = 75;
        a.stress_cycle_custom = true;
        a.stress_cycle_dur_edit = Some((0, 1, 15));
        render(&mut a, egui::vec2(960.0, 600.0));
        assert_eq!(a.duration_secs, 60, "the cycle's duration is not the single run's");
        assert!(a.dur_edit.is_none());
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_advanced_counts_only_what_a_cycle_has() {
        let mut a = fresh_app();
        a.transitions = true;
        a.soak = true;
        assert_eq!(a.advanced_changed(), 0, "transitions and soak do not apply to a cycle");
        a.abort.temp_on = true;
        a.ambient_on = true;
        assert_eq!(a.advanced_changed(), 2);
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_start_blocker_names_too_many_cycles_and_invalid_workload_forms() {
        let mut a = fresh_app();
        a.pick_category(picker::Category::Memory);
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Memory));
        a.stress_cycle_count = 85;
        assert_eq!(a.start_blocker(), None);
        a.stress_cycle_count = 99;
        assert_eq!(
            a.start_blocker().as_deref(),
            Some("A cycle runs at most 256 workloads: lower Cycles to 85 or less.")
        );
        a.stress_cycle_count = 1;
        // One workload's own form holds an invalid value: the blocker names that workload.
        set_field(&mut a, "mem.stability", "memory_pct", FieldValue::Int(0));
        let why = a.start_blocker().expect("an invalid option blocks the cycle");
        let name = name_of(&a, "mem.stability");
        assert!(why.starts_with(&format!("{name}: ")), "{why}");
        assert!(!why.starts_with("Invalid option"));
        // The single-workload checks of the hidden workload do not apply.
        a.forms.get_mut("mem.stability").unwrap().reset();
        a.pinning = engine::Pinning::Cores;
        a.core_sel = vec![false; a.core_ids.len()];
        a.transitions = true;
        a.idle_text = "x".into();
        assert_eq!(a.start_blocker(), None);
        // The generic blockers still apply.
        a.label = "x".repeat(300);
        assert!(a.start_blocker().is_some_and(|r| r.starts_with("Invalid label")));
        a.label.clear();
        // A part without workloads.
        a.descriptors.retain(|d| !d.id.starts_with("mem."));
        a.stress_cycle_part = Some(picker::Category::Memory);
        assert_eq!(a.start_blocker().as_deref(), Some("This part has no workloads to cycle."));
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_steps_carry_the_options_set_on_each_workloads_own_form() {
        let mut a = fresh_app();
        set_field(&mut a, "cpu.heat", "isa", FieldValue::Text("sse2".into()));
        a.stress_cycle_count = 2;
        a.stress_cycle_secs = 30;
        // The plan the Start button runs.
        let plan = a.cycle_plan(picker::Category::Cpu).expect("CPU has a cycle").expect("valid forms");
        let def = plan.suite_def();
        let ids: Vec<&str> = def.steps.iter().map(|s| s.workload.as_str()).collect();
        assert_eq!(ids, ["cpu.clock", "cpu.heat", "cpu.clock", "cpu.heat"]);
        for (i, step) in def.steps.iter().enumerate() {
            assert_eq!(step.duration, std::time::Duration::from_secs(30));
            let want = if step.workload == "cpu.heat" { "sse2" } else { "auto" };
            if step.workload == "cpu.heat" {
                assert_eq!(step.params["isa"], want, "step {}", i + 1);
            } else {
                assert_ne!(step.params["isa"], "sse2");
            }
        }
        // The same params a single run of that workload starts with.
        a.select_workload(idx(&a, "cpu.heat"));
        assert_eq!(a.build_spec().unwrap().params, def.steps[1].params);
        a.ctrl.shutdown();
    }

    fn cycle_progress() -> crate::suite_run::SuiteProgress {
        crate::suite_run::SuiteProgress {
            name: "cycle-gpu".into(),
            planned: 4,
            titles: vec!["Alpha".into(), "Beta".into(), "Alpha".into(), "Beta".into()],
            cycle: Some(crate::suite_run::CycleInfo { part: "GPU".into(), workloads: 2, count: 2 }),
            ..Default::default()
        }
    }

    fn record(step: u32, workload: &str, outcome: suite::StepOutcome) -> suite::StepRecord {
        suite::StepRecord { step, workload: workload.into(), run_id: None, outcome }
    }

    fn finish(p: &mut crate::suite_run::SuiteProgress, status: engine::RunStatus) {
        p.summary = Some(suite::SuiteSummary { status, steps: p.steps.clone(), wall_s: 3.0 });
    }

    #[test]
    fn cycle_header_names_the_cycle_and_workload_that_is_running() {
        let mut p = cycle_progress();
        p.steps =
            vec![record(1, "gpu.a", suite::StepOutcome::Completed), record(2, "gpu.b", suite::StepOutcome::Completed)];
        p.current = Some((3, "Alpha".into()));
        let lines = suite_header_lines(&p);
        assert!(
            has_line(&lines, "Cycle GPU \u{2014} cycle 2 of 2, workload 1 of 2: Alpha"),
            "{lines:?}"
        );
        assert!(!lines.iter().any(|l| l.contains("Suite")), "{lines:?}");
        // The step column reads cycle.workload.
        assert!(has_line(&lines, "2.1") && has_line(&lines, "1.2"), "{lines:?}");
        p.current = Some((2, "Beta".into()));
        let lines = suite_header_lines(&p);
        assert!(has_line(&lines, "Cycle GPU \u{2014} cycle 1 of 2, workload 2 of 2: Beta"), "{lines:?}");
        // An ordinary suite keeps its own heading.
        let mut plain = cycle_progress();
        plain.cycle = None;
        plain.current = Some((3, "Alpha".into()));
        let lines = suite_header_lines(&plain);
        assert!(has_line(&lines, "Suite cycle-gpu \u{2014} step 3/4: Alpha"), "{lines:?}");
    }

    #[test]
    fn cycle_header_names_the_workload_that_stopped_it() {
        let mut p = cycle_progress();
        p.steps = vec![
            record(1, "gpu.a", suite::StepOutcome::Completed),
            record(2, "gpu.b", suite::StepOutcome::Failed),
            record(3, "gpu.a", suite::StepOutcome::NotRun),
            record(4, "gpu.b", suite::StepOutcome::NotRun),
        ];
        p.step_messages.insert(2, "Stopped on error: verify failed: wrong result".into());
        finish(&mut p, engine::RunStatus::Failed);
        let lines = suite_header_lines(&p);
        assert!(has_line(&lines, "Cycle GPU: Failed in 3 s (not saved)"), "{lines:?}");
        assert!(
            has_line(
                &lines,
                "Stopped during Beta (cycle 1 of 2, workload 2 of 2): Stopped on error: verify failed: wrong result"
            ),
            "{lines:?}"
        );
        assert!(!lines.iter().any(|l| l.starts_with("Suite score")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Nothing ran")), "{lines:?}");
        // A stop in the second cycle says so; an abort carries its own words.
        p.steps[1].outcome = suite::StepOutcome::Completed;
        p.steps[2].outcome = suite::StepOutcome::Aborted;
        p.step_messages.insert(3, "Aborted: temperature 90 C over 1 C".into());
        finish(&mut p, engine::RunStatus::Aborted);
        let lines = suite_header_lines(&p);
        assert!(
            has_line(
                &lines,
                "Stopped during Alpha (cycle 2 of 2, workload 1 of 2): Aborted: temperature 90 C over 1 C"
            ),
            "{lines:?}"
        );
        // A step without a message still names the workload.
        p.step_messages.clear();
        let lines = suite_header_lines(&p);
        assert!(has_line(&lines, "Stopped during Alpha (cycle 2 of 2, workload 1 of 2)"), "{lines:?}");
    }

    #[test]
    fn cycle_header_says_when_the_user_stopped_it_and_lists_skipped_workloads() {
        let mut p = cycle_progress();
        p.steps = vec![
            record(1, "gpu.a", suite::StepOutcome::Completed),
            record(2, "gpu.b", suite::StepOutcome::Skipped("no such device".into())),
            record(3, "gpu.a", suite::StepOutcome::Cancelled),
            record(4, "gpu.b", suite::StepOutcome::NotRun),
        ];
        finish(&mut p, engine::RunStatus::Cancelled);
        let lines = suite_header_lines(&p);
        assert!(has_line(&lines, "Cycle GPU: Cancelled in 3 s (not saved)"), "{lines:?}");
        assert!(has_line(&lines, "Stopped during Alpha (cycle 2 of 2, workload 1 of 2)"), "{lines:?}");
        assert!(has_line(&lines, "Not supported here, skipped: Beta (no such device)"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Nothing ran")), "{lines:?}");
    }

    #[test]
    fn cycle_header_says_nothing_ran_when_every_workload_was_skipped() {
        let mut p = cycle_progress();
        p.steps = (1..=4)
            .map(|k| {
                let workload = if k % 2 == 1 { "gpu.a" } else { "gpu.b" };
                record(k, workload, suite::StepOutcome::Skipped("no device".into()))
            })
            .collect();
        finish(&mut p, engine::RunStatus::Completed);
        let lines = suite_header_lines(&p);
        assert!(has_line(&lines, "Cycle GPU: Completed in 3 s (not saved)"), "{lines:?}");
        assert!(has_line(&lines, "Nothing ran: no GPU workload is supported on this PC."), "{lines:?}");
        assert!(has_line(&lines, "Not supported here, skipped: Alpha (no device), Beta (no device)"), "{lines:?}");
    }

    #[test]
    fn cycle_selected_then_the_suites_tile_starts_the_suite_not_the_cycle() {
        let mut a = fresh_app();
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        let mut single = app();
        for x in [&mut a, &mut single] {
            x.run_kind = RunKind::Suite;
            x.ensure_suite_checks();
        }
        assert_eq!(a.start_blocker(), single.start_blocker());
        assert_eq!(a.start_blocker(), None);
        a.suites.push(bad_suite());
        a.selected_suite = a.suites.len() - 1;
        a.ensure_suite_checks();
        let r = a.start_blocker().expect("the suite's own check blocks, not the cycle's");
        assert!(r.starts_with("Step 1 is invalid"), "{r}");
        // The tile row still reads Suites, and a category tile leaves the suites for the Cycle.
        a.pick_category(picker::Category::Cpu);
        assert_eq!(a.run_kind, RunKind::Workload);
        assert_eq!(a.stress_cycle_part, Some(picker::Category::Cpu));
        a.ctrl.shutdown();
        single.ctrl.shutdown();
    }

    #[test]
    fn cycle_start_runs_the_cpu_workloads_in_dropdown_order_to_completion() {
        let mut a = fresh_app();
        a.stress_cycle_secs = 1;
        a.stress_cycle_count = 1;
        // The shortest default load of CPU Clock; CPU Heat's one-second run still takes about 15 s in a debug build
        // (its iteration and stop latency are the workload's own, not the cycle's).
        set_field(&mut a, "cpu.clock", "method", FieldValue::Text("mix".into()));
        assert_eq!(a.start_blocker(), None);
        // The Start path with synthetic telemetry and no store (the button's options are the real sources and
        // database).
        a.start_cycle_with(picker::Category::Cpu, &RunOptions::default());
        assert_eq!(a.last_error, None);
        let t0 = Instant::now();
        while a.ctrl.is_running() {
            assert!(t0.elapsed() < std::time::Duration::from_secs(60), "the cycle did not finish");
            a.ctrl.poll();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let p = a.ctrl.suite_progress().expect("suite progress");
        let g = crate::suite_run::lock_suite(&p);
        assert!(g.error.is_none(), "{:?}", g.error);
        assert!(g.cycle.is_some());
        let got: Vec<(&str, &suite::StepOutcome)> = g.steps.iter().map(|r| (r.workload.as_str(), &r.outcome)).collect();
        assert_eq!(
            got,
            [("cpu.clock", &suite::StepOutcome::Completed), ("cpu.heat", &suite::StepOutcome::Completed)]
        );
        drop(g);
        a.ctrl.shutdown();
    }

    #[test]
    fn cycle_plans_of_every_part_build_from_the_real_forms_and_validate() {
        let mut a = fresh_app();
        let groups = picker::group_workloads(&a.descriptors, &a.plugin_labels);
        let mut checked = 0;
        for (part, _) in groups.iter().filter(|(c, _)| c.has_cycle()) {
            let plan = a.cycle_plan(*part).expect("a part with workloads has a plan");
            let plan = plan.expect("the default forms are valid");
            assert_eq!(plan.blocker(), None, "{part:?}");
            let def = plan.suite_def();
            let back = suite::SuiteDef::from_json(&def.to_json(), "cycle").expect("the definition parses");
            assert_eq!(back, def, "{part:?}");
            for (k, check) in a.ctrl.validate_suite(&def).iter().enumerate() {
                assert!(!matches!(check, suite::StepCheck::Invalid(_)), "{part:?} step {}: {check:?}", k + 1);
            }
            checked += 1;
        }
        assert!(checked >= 3, "CPU, Memory and GPU at least");
        a.ctrl.shutdown();
    }
}
