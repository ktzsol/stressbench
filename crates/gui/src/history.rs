//! History view: filtered run table with mean ±CI, multi-select for Compare, and a run detail panel.
use crate::app::workload_name;
use crate::compare_view::CompareView;
use crate::picker::Category;
use crate::{bundles, core_grid, export, theme};
use analysis::fps::{derived_fps, with_fps};
use analysis::units::{fmt_rate, fmt_score};
use analysis::sample_stats;
use eframe::egui;
use engine::RepeatSummary;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use store::{RunFilter, RunRow, Store};
use workload_api::Mode;

const COL_CHECK: f32 = 22.0;
const COL_ID: f32 = 40.0;
const COL_STARTED: f32 = 120.0;
const COL_WORKLOAD: f32 = 130.0;
const COL_STATUS: f32 = 170.0;
const COL_SCORE: f32 = 70.0;
const COL_OPS: f32 = 250.0;
const COL_ERRORS: f32 = 46.0;
const TABLE_HEIGHT: f32 = 260.0;

/// Hover text of the run id and workload cells of the list.
const OPEN_RUN_HOVER: &str = "Open run details";

/// Shown instead of the table while the database holds no runs.
pub const EMPTY_DB_HINT: &str = "No runs yet.";
/// Shown instead of the table when the filters match no run.
pub const NO_MATCH_HINT: &str = "No matching runs.";
/// Shown instead of the table when the list is empty and a status or part toggle is off.
pub const TOGGLES_HIDE_ALL_HINT: &str = "No runs match. Some statuses or parts are switched off.";

/// The status toggles in display order: stored value (None = unfinished). Words come from `status_text`.
pub const STATUS_FILTERS: [Option<&str>; 7] = [
    Some("completed"),
    Some("completed_with_errors"),
    Some("failed"),
    Some("cancelled"),
    Some("aborted"),
    Some(store::INTERRUPTED),
    None,
];

/// The hardware-part toggles in display order (labels from `Category::label`).
pub(crate) const PART_FILTERS: [Category; 4] = [Category::Cpu, Category::Memory, Category::Gpu, Category::Storage];

/// Hover/hint text of the part toggles.
pub const PART_HINT: &str = "A run that loads several parts (such as System Power) shows while any of them is on.";

/// Hardware parts a stored run's workload loads; None when they cannot be worked out (the run stays visible).
/// System Power loads CPU, Memory and GPU, CPU Memory loads CPU and Memory; a benchmark counts as the part it
/// measures; any other id counts by its first segment (so plugin ids `<class>.<vendor>.<name>` work too).
pub(crate) fn run_parts(workload_id: &str) -> Option<&'static [Category]> {
    const CPU: &[Category] = &[Category::Cpu];
    const MEMORY: &[Category] = &[Category::Memory];
    const GPU: &[Category] = &[Category::Gpu];
    const STORAGE: &[Category] = &[Category::Storage];
    match workload_id {
        "sys.power" => return Some(&[Category::Cpu, Category::Memory, Category::Gpu]),
        "cpu.memory" => return Some(&[Category::Cpu, Category::Memory]),
        _ => {}
    }
    if analysis::bench::is_benchmark(workload_id) {
        return match analysis::bench::family_prefix(workload_id) {
            "cpu." => Some(CPU),
            "mem." => Some(MEMORY),
            "gpu." => Some(GPU),
            "storage." => Some(STORAGE),
            _ => None,
        };
    }
    match workload_id.split('.').next().unwrap_or(workload_id) {
        "cpu" => Some(CPU),
        "mem" => Some(MEMORY),
        "gpu" => Some(GPU),
        "storage" => Some(STORAGE),
        _ => None,
    }
}

/// What the status and part toggles leave out of the list: the statuses to exclude (None = unfinished) and the
/// workload ids (of `workload_ids`, the ids stored runs have) whose every known part is switched off. A run whose parts
/// cannot be worked out is never excluded.
fn exclusions(
    status_on: &[bool; 7],
    part_on: &[bool; 4],
    workload_ids: &[String],
) -> (Vec<Option<String>>, Vec<String>) {
    let statuses = STATUS_FILTERS
        .iter()
        .zip(status_on)
        .filter(|(_, on)| !**on)
        .map(|(status, _)| status.map(str::to_string))
        .collect();
    let part_shown = |part: &Category| PART_FILTERS.iter().zip(part_on).any(|(f, on)| *on && f == part);
    let workloads = workload_ids
        .iter()
        .filter(|id| run_parts(id).is_some_and(|parts| !parts.iter().any(part_shown)))
        .cloned()
        .collect();
    (statuses, workloads)
}

/// The count line above the list: "5 runs" when all runs are listed, "2 of 5 runs" when filters or the Last limit
/// leave some out.
fn count_text(n: usize, total: u64) -> String {
    if n as u64 == total {
        return if n == 1 { "1 run".to_string() } else { format!("{n} runs") };
    }
    format!("{n} of {total} run{}", if total == 1 { "" } else { "s" })
}

/// How a status is coloured (same tones as the live monitor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusTone {
    /// Default text colour.
    Normal,
    /// Failed.
    Bad,
    /// Something to look at.
    Warn,
    /// No final status.
    Muted,
    /// A verified-clean run (see `row_passed`).
    Pass,
}

/// Display word and tone of a stored status (`None` = unfinished); the words are the live monitor's.
pub fn status_text(status: Option<&str>) -> (String, StatusTone) {
    let (word, tone) = match status {
        Some("completed") => ("Completed", StatusTone::Normal),
        Some("completed_with_errors") => ("Completed with errors", StatusTone::Bad),
        Some("cancelled") => ("Cancelled", StatusTone::Warn),
        Some("aborted") => ("Aborted", StatusTone::Warn),
        Some("failed") => ("Failed", StatusTone::Bad),
        Some("interrupted") => ("Interrupted", StatusTone::Warn),
        None => ("Unfinished", StatusTone::Muted),
        Some(other) => return (other.to_string(), StatusTone::Normal),
    };
    (word.to_string(), tone)
}

/// Whether a stored run is a verified pass: completed with zero errors, and its summary passes
/// `live::clean_pass` (hardware-error detection ran and found nothing). `None` summary -> false. A benchmark whose
/// every headline is "not supported" is never a pass: it measured nothing.
pub fn row_passed(row: &RunRow, summary: Option<&engine::RunSummary>) -> bool {
    row.status.as_deref() == Some("completed")
        && row.errors == Some(0)
        && summary.is_some_and(crate::live::clean_pass)
        && !store::score::all_not_supported(&row.headlines)
}

/// The Score cell of a run and its hover. A benchmark's cell lists the headlines that count in the overall score
/// (`overall_headlines_cell`). The hover has one line per headline, then the overall score when there is one; a
/// headline outside the overall score shows its value and `outside_overall_suffix` there. Any other run shows its
/// score.
fn score_cell(r: &RunRow) -> (String, String) {
    if r.headlines.is_empty() {
        return (r.score.cell(), crate::monitor::score_parts(&r.score).2);
    }
    let mut lines: Vec<String> = r
        .headlines
        .iter()
        .map(|h| {
            let hover = crate::monitor::score_parts(&h.score).2;
            if h.in_overall {
                format!("{}: {hover}", h.name)
            } else {
                format!("{}{}: {hover}", h.compact(), store::score::outside_overall_suffix(false))
            }
        })
        .collect();
    if matches!(r.score, store::score::RunScore::Scored { .. }) {
        lines.push(format!("Overall: {}", r.score.cell()));
    }
    (store::score::overall_headlines_cell(&r.headlines), lines.join("\n"))
}

/// "YYYY-MM-DD HH:MM" in local time from an RFC 3339 string; falls back to the first 16 characters with 'T' as ' '.
pub fn started_text(started_at: &str) -> String {
    match chrono::DateTime::parse_from_rfc3339(started_at) {
        Ok(t) => t.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M").to_string(),
        Err(_) => started_at.chars().take(16).map(|c| if c == 'T' { ' ' } else { c }).collect(),
    }
}

/// "Stress" / "Bench" for the stored mode; anything else unchanged.
pub(crate) fn mode_text(mode: &str) -> String {
    match mode {
        "stress" => "Stress".to_string(),
        "bench" => "Bench".to_string(),
        other => other.to_string(),
    }
}

/// Which page of the History tab is showing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryPage {
    /// The run list.
    List,
    /// The comparison of the ticked runs.
    Compare,
    /// One run's detail.
    Detail,
}

/// The Last filter's default (and its value on a new view).
const DEFAULT_LIMIT: u32 = 200;

/// "<mean rate> ±9.1%" with at least two repeats, "<mean rate>" with one, "-" without samples (rate in human units).
/// Scene runs (GPU Raster, GPU Ray) append " · <n> FPS" (derived wall-clock FPS at the same mean). A benchmark's
/// summed rate adds different units, so its cell is "\u{2014}" (its scores are in the Score column).
pub fn ops_ci_text(row: &RunRow) -> String {
    if analysis::bench::is_benchmark(&row.workload_id) {
        return "\u{2014}".to_string();
    }
    let Some(st) = sample_stats(&row.repeat_ops_per_sec) else {
        return "-".to_string();
    };
    let rate = if st.n >= 2 && st.mean > 0.0 {
        format!("{} ±{:.1}%", fmt_rate(st.mean, row.unit()), st.ci95_half / st.mean * 100.0)
    } else {
        fmt_rate(st.mean, row.unit())
    };
    match row.fps(st.mean) {
        Some(fps) => format!("{rate} · {}", analysis::fps::fmt_fps_compact(fps)),
        None => rate,
    }
}

/// Display strings of one table row, computed once per refresh.
struct RowText {
    id: i64,
    id_text: String,
    started: String,
    /// Workload id (resolved to a display name at draw time).
    workload: String,
    status: String,
    status_tone: StatusTone,
    /// Verified pass (see `row_passed`): the status and errors cells use the pass colour.
    passed: bool,
    score: String,
    score_hover: String,
    ops: String,
    errors: String,
    label: String,
}

impl RowText {
    fn new(r: &RunRow, passed: bool) -> Self {
        let (status, mut status_tone) = status_text(r.status.as_deref());
        if passed {
            status_tone = StatusTone::Pass;
        }
        let score = score_cell(r);
        Self {
            id: r.id,
            id_text: r.id.to_string(),
            started: started_text(&r.started_at),
            workload: r.workload_id.clone(),
            status,
            status_tone,
            passed,
            score: score.0,
            score_hover: score.1,
            ops: ops_ci_text(r),
            errors: r.errors.map_or("-".to_string(), |e| e.to_string()),
            label: r.label.clone().unwrap_or_default(),
        }
    }
}

/// Loaded detail of one run.
struct Detail {
    run_id: i64,
    workload_id: String,
    mode: String,
    status: String,
    status_tone: StatusTone,
    label: Option<String>,
    /// Error count of the run (None while it has not finished).
    errors: Option<i64>,
    stats: String,
    /// Neutral within-run drift line (the warning, if any, is in `warnings`).
    drift: Option<String>,
    /// Neutral per-role drift lines of a sys.* run (role warnings go to `warnings`).
    role_drift: Vec<String>,
    /// PCIe link health: the summary line and, as its hover, the throughput lines and notes (one per line); the
    /// warning, if any, is in `warnings`.
    link: Option<(String, String)>,
    /// Thermal analysis per subject: the short line and, as its hover, the full summary line; a still-heating
    /// warning, if any, is in `warnings`.
    thermal: Vec<(String, String)>,
    /// Frame-time line of an M6 scene run (or the "not available" line).
    frame_times: Option<String>,
    repeats: Vec<RepeatSummary>,
    /// `result.*` values per repeat (store text); filled by `poll_results` once the worker finishes, empty until then.
    results: Vec<store::RepeatResults>,
    /// "Failures by preceding idle" of a scheduled run; filled by `poll_results` together with `results`.
    idle_failures: Option<store::IdleFailures>,
    /// Mean ops/s over the repeats (None without samples); the FPS figure follows it.
    mean_ops: Option<f64>,
    /// The mean rate with its interval as the Throughput figure prints it (None without samples).
    throughput_text: Option<String>,
    /// The run's resolved params (the FPS of a scene workload needs its frame size).
    figure_params: Option<serde_json::Value>,
    /// Sensor values of the headline figures; None until the worker has reported (`poll_results`).
    figure_values: Option<Vec<(crate::figures::FigureKind, Option<f64>)>>,
    /// Run score (shown above the stats).
    score: store::score::RunScore,
    /// Headline scores and per-part results of a benchmark run (shown in place of the score line).
    bench: Option<(Vec<store::score::Headline>, Vec<store::score::PartScore>)>,
    /// Unit of the per-core map (a sys.* run's map covers the CPU role, not the run unit).
    core_unit: String,
    /// Per-repeat score cells aligned with `repeats` ("" when not scored).
    repeat_scores: Vec<String>,
    /// Per-repeat throughput cells aligned with `repeats` (rate plus the derived FPS of a scene run).
    repeat_rates: Vec<String>,
    /// Per-role table (header, rows) of a composite (sys.*) run, each role in its own unit.
    roles: Option<(Vec<String>, Vec<Vec<String>>)>,
    hw: Option<String>,
    /// The run is a verified pass: the hardware-errors line uses the pass colour.
    hw_pass: bool,
    /// No hardware error source ran: the line uses the warning colour.
    hw_unchecked: bool,
    failure: Option<String>,
    warnings: Vec<String>,
    /// Per-core quality map of a pinned `cpu.*` run, or of the CPU role's workers of a pinned sys.* run.
    core_map: Option<store::CoreMap>,
    /// Why there is no map (cpu runs and sys runs with a CPU role only).
    core_hint: Option<String>,
    /// Scope note shown above the map of a sys.* run (the map covers the CPU role's workers only).
    core_note: Option<String>,
    params: String,
    spec: String,
    system: String,
}

/// The detail header: "Run #id · workload · mode · status[ · label]" with the status in its tone colour.
fn detail_header(ui: &mut egui::Ui, d: &Detail, workloads: &[(String, String)]) {
    let name = workload_name(workloads, &d.workload_id);
    let mut job = egui::text::LayoutJob::default();
    let mut add = |text: String, colour: Option<egui::Color32>| {
        let rich = egui::RichText::new(text).strong();
        let rich = match colour {
            Some(c) => rich.color(c),
            None => rich,
        };
        rich.append_to(&mut job, ui.style(), egui::FontSelection::Default, egui::Align::Center);
    };
    add(format!("Run #{} \u{b7} {name} \u{b7} {} \u{b7} ", d.run_id, d.mode), None);
    add(d.status.clone(), tone_colour(ui, d.status_tone));
    if let Some(l) = &d.label {
        add(format!(" \u{b7} {l}"), None);
    }
    ui.label(job);
}

/// The headline figures of a stored run as a row of tiles. Until the worker has reported the sensor values, every
/// figure but throughput and FPS (which need no telemetry) shows "…".
fn figure_row(ui: &mut egui::Ui, d: &Detail) {
    use crate::figures::FigureKind;
    let loading = d.figure_values.is_none();
    let mut figures = crate::figures::stored_figures(
        &d.workload_id,
        d.figure_params.as_ref(),
        d.mean_ops,
        d.throughput_text.clone(),
        d.figure_values.as_deref().unwrap_or_default(),
    );
    if loading {
        for f in figures.iter_mut().filter(|f| !matches!(f.kind, FigureKind::Throughput | FigureKind::Fps)) {
            f.value = Some("\u{2026}".to_string());
        }
    }
    if figures.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(22.0, 6.0);
        for f in &figures {
            crate::monitor::figure_tile(ui, f, 20.0);
        }
    });
}

/// The label line of the run page ("Label:" and the label, or a weak "none", with "Edit label") and, while it is open,
/// the editor of this run's label under it. Returns what the user did in the editor.
fn label_line(ui: &mut egui::Ui, d: &Detail, editor: &mut Option<LabelEditor>) -> Option<EditorOutcome> {
    ui.horizontal_wrapped(|ui| {
        ui.label("Label:");
        match &d.label {
            Some(l) => ui.label(l),
            None => ui.weak("none"),
        };
        if editor.is_none() && ui.small_button("Edit label").clicked() {
            let text = d.label.clone().unwrap_or_default();
            *editor = Some(LabelEditor::new(EditorPlace::Detail, vec![d.run_id], text));
        }
    });
    let ed = editor.as_mut().filter(|e| e.place == EditorPlace::Detail)?;
    label_editor_ui(ui, ed, ("Save", "Clear label"), (true, d.label.is_some()))
}

/// `s` with its first letter upper-case ("role" -> "Role"); other text is unchanged.
fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
}

fn pretty(s: &str) -> String {
    serde_json::from_str::<serde_json::Value>(s)
        .and_then(|v| serde_json::to_string_pretty(&v))
        .unwrap_or_else(|_| s.to_string())
}

fn load_detail(db: &Path, id: i64) -> Result<Detail, store::StoreError> {
    let store = Store::open(db)?;
    let d = store.get_run(id)?;
    let summary = store.summary(id)?;
    let r = &d.row;
    let hw_pass = row_passed(r, summary.as_ref());
    let (status, mut status_tone) = status_text(r.status.as_deref());
    if hw_pass {
        status_tone = StatusTone::Pass;
    }
    let label = r.label.clone().filter(|l| !l.is_empty());
    let resolved_params = serde_json::from_str::<serde_json::Value>(&d.resolved_params_json).ok();
    let mean_text = |mean: f64| {
        with_fps(fmt_rate(mean, r.unit()), derived_fps(&r.workload_id, resolved_params.as_ref(), mean))
    };
    let is_bench = analysis::bench::is_benchmark(&r.workload_id);
    // The mean rate and its text (no FPS suffix: the FPS has its own figure) for the headline figures.
    let (mean_ops, throughput_text) = match crate::figures::mean_rate(&r.repeat_ops_per_sec, r.unit()) {
        Some((mean, text)) => (Some(mean), Some(text)),
        None => (None, None),
    };
    let stats = match sample_stats(&r.repeat_ops_per_sec) {
        // A benchmark's summed rate adds different units: only the number of repeats is stated.
        Some(st) if is_bench => format!("{} {}", st.n, if st.n == 1 { "repeat" } else { "repeats" }),
        Some(st) if st.n >= 2 && st.mean > 0.0 => format!(
            "Mean {} ±{:.1}% (95% CI) · CV {:.2}% · {} repeats",
            mean_text(st.mean),
            st.ci95_half / st.mean * 100.0,
            st.cv_pct,
            st.n
        ),
        Some(st) => {
            format!("Mean {} · {} {}", mean_text(st.mean), st.n, if st.n == 1 { "repeat" } else { "repeats" })
        }
        None => "No repeats recorded".to_string(),
    };
    let mut warnings = Vec::new();
    let mut failure = None;
    let mut drift = None;
    let mut role_drift = Vec::new();
    // Ok(None) for a run without roles or without a summary.
    let role_tp: Option<Vec<store::RoleThroughput>> = match store.role_throughput(id) {
        Ok(Some(v)) if !v.is_empty() => Some(v),
        Ok(_) => None,
        Err(e) => {
            warnings.push(format!("Per-role throughput unavailable: {e}"));
            None
        }
    };
    let mut hw_unchecked = false;
    let (repeats, hw) = match summary {
        Some(s) => {
            // Load the per-repeat clock only when a confirmed drop has to be classified.
            let params = analysis::drift::DriftParams::default();
            // A benchmark has no drift line or warning: its drift would be that of the summed rate.
            if !is_bench {
                let mut dr = store::drift::run_drift(&r.workload_id, &s, None, &params);
                if store::drift::needs_points(&dr)
                    && let Ok(p) = store.repeat_points(id)
                {
                    dr = store::drift::run_drift(&r.workload_id, &s, Some(&p), &params);
                }
                if let Some(w) = store::drift::drift_warning(&dr) {
                    warnings.push(w);
                }
                drift = store::drift::drift_summary(&dr, s.repeats.len());
            }
            if let Some(v) = &role_tp {
                // Load the role clocks only when a confirmed drop of a cpu./gpu. role has to be classified.
                let mut ds = store::drift::role_drifts(&s, v, None, &params);
                if store::drift::role_needs_points(&ds)
                    && let Ok(Some(p)) = store.role_points(id)
                {
                    ds = store::drift::role_drifts(&s, v, Some(&p), &params);
                }
                for d in ds {
                    if let Some(w) = store::drift::role_drift_warning(&d) {
                        warnings.push(w);
                    }
                    if let Some(line) = store::drift::role_drift_summary(&d, s.repeats.len()) {
                        role_drift.push(line);
                    }
                }
            }
            let monitored = !s.hw_sources.is_empty() || s.hw_errors > 0;
            let mem = if s.hw_memory_errors > 0 { format!(" ({} memory)", s.hw_memory_errors) } else { String::new() };
            if let Some(a) = &s.abort {
                warnings.push(format!("Aborted: {}", a.detail));
            }
            if s.abandoned_workers > 0 {
                warnings.push(crate::app::abandoned_warning(s.abandoned_workers));
            }
            failure = s.failure.as_ref().map(crate::live::failure_label);
            let hw = if monitored {
                format!("Hardware errors: {}{mem}", s.hw_errors)
            } else {
                hw_unchecked = true;
                "Hardware errors: not checked".to_string()
            };
            (s.repeats, Some(hw))
        }
        None => (Vec::new(), None),
    };
    // The shared role table has lower-case headers (CLI words); the screen capitalises them.
    let roles = role_tp.as_ref().map(|v| {
        let (head, rows) = reportgen::role_table(v);
        (head.iter().map(|h| capitalise(h)).collect(), rows)
    });
    if let Some(c) = &d.crash {
        warnings.push(format!("Interrupted: {}", c.summary_line()));
    }
    let mut link = None;
    if let Ok(Some(h)) = store.link_health(id) {
        link = Some(link_lines(&h));
        if let Some(w) = h.warning() {
            warnings.push(w);
        }
    }
    let mut thermal = Vec::new();
    match store.thermal(id) {
        Ok(Some(ts)) => {
            let channels: Vec<telemetry::ChannelDesc> = serde_json::from_str(&d.channels_json).unwrap_or_default();
            let one_gpu = ts.iter().filter(|t| t.label.starts_with("GPU")).count() <= 1;
            for t in &ts {
                let plain = plain_subject(t, &channels);
                thermal.push((thermal_short(&plain, one_gpu), plain.summary_line()));
                warnings.extend(t.warning());
            }
        }
        Ok(None) => {}
        Err(e) => warnings.push(format!("Thermal analysis unavailable: {e}")),
    }
    let frame_times = match store.frame_times(id) {
        Ok(Some(f)) => Some(f.summary_line()),
        Ok(None) => None,
        Err(e) => {
            warnings.push(format!("Frame-time analysis unavailable: {e}"));
            None
        }
    };
    let (mut core_map, mut core_hint, mut core_note) = (None, None, None);
    let cpu_role = store::roles_of_json(d.devices_json.as_deref()).is_some_and(|rs| rs.iter().any(|x| x.role == "cpu"));
    if r.workload_id.starts_with("cpu.") || cpu_role {
        match store.core_map(id) {
            Ok(Some(m)) => {
                core_map = Some(m);
                if cpu_role {
                    core_note = Some("CPU role workers only; other cores show no iterations".into());
                }
            }
            Ok(None) => {
                let pinning = serde_json::from_str::<serde_json::Value>(&d.spec_json)
                    .ok()
                    .and_then(|v| v.get("pinning").and_then(|p| p.as_str().map(str::to_string)));
                if pinning.as_deref() == Some("none") {
                    core_hint = Some("No core map".into());
                }
            }
            Err(e) => warnings.push(format!("Per-core quality map unavailable: {e}")),
        }
    }
    let repeat_ops: Vec<f64> = repeats.iter().map(|x| x.ops_per_sec).collect();
    // A benchmark's table has neither the summed rate nor a score derived from it.
    let (repeat_scores, repeat_rates) = if is_bench {
        (Vec::new(), Vec::new())
    } else {
        (
            repeat_score_cells(r, resolved_params.as_ref(), &repeat_ops),
            repeat_rate_cells(r, resolved_params.as_ref(), &repeat_ops),
        )
    };
    let core_unit = if r.workload_id.starts_with("sys.") { "ops".to_string() } else { r.unit().to_string() };
    Ok(Detail {
        run_id: r.id,
        workload_id: r.workload_id.clone(),
        mode: mode_text(&r.mode),
        status,
        status_tone,
        label,
        errors: r.errors,
        stats,
        drift,
        role_drift,
        link,
        thermal,
        frame_times,
        repeats,
        results: Vec::new(),
        idle_failures: None,
        mean_ops,
        throughput_text,
        figure_params: resolved_params,
        figure_values: None,
        score: r.score.clone(),
        bench: store::score::part_scores_json(&r.workload_id, &r.workload_version, d.summary_json.as_deref())
            .map(|parts| (r.headlines.clone(), parts)),
        core_unit,
        repeat_scores,
        repeat_rates,
        roles,
        hw,
        hw_pass,
        hw_unchecked,
        failure,
        warnings,
        core_map,
        core_hint,
        core_note,
        params: pretty(&d.resolved_params_json),
        spec: pretty(&d.spec_json),
        system: d.system_json.as_deref().map(pretty).unwrap_or_else(|| "Not recorded".to_string()),
    })
}

/// The link health line of the run detail (the summary) and its hover (the throughput lines, then the notes, one per
/// line; empty when there are none).
fn link_lines(h: &store::LinkHealth) -> (String, String) {
    let mut more = h.throughput_lines();
    more.extend(h.notes());
    (h.summary_line(), more.join("\n"))
}

/// The short thermal line of the run detail: "CPU temperature: 40 → 78 °C, peak 80 °C, steady after 100 s". The sensor
/// name is "CPU temperature" for the CPU package, "GPU temperature" for the only GPU (`one_gpu`), else the subject's label.
fn thermal_short(t: &store::ThermalSubject, one_gpu: bool) -> String {
    let f = &t.fit;
    let name = if t.label == "CPU package" {
        "CPU temperature"
    } else if one_gpu && t.label.starts_with("GPU") {
        "GPU temperature"
    } else {
        t.label.as_str()
    };
    let steadiness = match (f.slope_c_per_min, f.steady, f.time_to_steady_s) {
        (None, _, _) => "steadiness unknown".to_string(),
        // The same duration format as the hover text (the store's summary line), so the two never disagree.
        (Some(_), true, Some(s)) if s < 120.0 => format!("steady after {s:.0} s"),
        (Some(_), true, Some(s)) => {
            let t = s.round() as u64;
            format!("steady after {}m{:02}s", t / 60, t % 60)
        }
        (Some(_), true, None) => "steady".to_string(),
        (Some(_), false, _) => "NOT steady".to_string(),
    };
    let first = if f.baseline_kind == analysis::thermal::BaselineKind::LoadStart {
        format!("{:.0} \u{b0}C at load start \u{2192} {:.0}", f.baseline_temp_c, f.steady_temp_c)
    } else {
        format!("{:.0} \u{2192} {:.0}", f.baseline_temp_c, f.steady_temp_c)
    };
    format!("{name}: {first} \u{b0}C, peak {:.0} \u{b0}C, {steadiness}", f.peak_temp_c)
}

/// The subject with its temperature channel id replaced by the channel's plain display name (the id when the channel
/// is unknown). For showing only; the stored subject is not changed.
fn plain_subject(t: &store::ThermalSubject, channels: &[telemetry::ChannelDesc]) -> store::ThermalSubject {
    let mut t = t.clone();
    if let Some(c) = channels.iter().find(|c| c.id == t.temp_channel) {
        t.temp_channel = crate::monitor::plain_name(&c.name);
    }
    t
}

/// Per-repeat score cells aligned with `ops`: the repeat's score when the run is scored and the workload has a
/// reference for its resolved `params` (variant workloads need them to pick the row), "" otherwise.
fn repeat_score_cells(row: &RunRow, params: Option<&serde_json::Value>, ops: &[f64]) -> Vec<String> {
    let scored = matches!(row.score, store::score::RunScore::Scored { .. });
    ops.iter()
        .map(|&o| {
            scored
                .then(|| store::score::repeat_score_for(&row.workload_id, &row.workload_version, params, o))
                .flatten()
                .map_or(String::new(), fmt_score)
        })
        .collect()
}

/// Per-repeat throughput cells aligned with `ops`: the rate in the run's unit, followed by the derived FPS of a scene
/// run (`gpu.raster`, `gpu.ray`) whose resolved `params` give a frame size.
fn repeat_rate_cells(row: &RunRow, params: Option<&serde_json::Value>, ops: &[f64]) -> Vec<String> {
    ops.iter()
        .map(|&o| with_fps(fmt_rate(o, row.unit()), derived_fps(&row.workload_id, params, o)))
        .collect()
}

/// Label cell like `cell` that also shows `hover` on hover.
fn hover_cell(ui: &mut egui::Ui, w: f32, text: &str, hover: &str) {
    ui.allocate_ui_with_layout(
        egui::vec2(w, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            ui.add(egui::Label::new(text).truncate()).on_hover_text(hover);
        },
    );
}

fn cell(ui: &mut egui::Ui, w: f32, text: &str) {
    ui.allocate_ui_with_layout(
        egui::vec2(w, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            ui.add(egui::Label::new(text).truncate());
        },
    );
}

/// Header cell for columns whose data cells are selectable labels (which
/// carry button padding), so header text lines up with the data text.
fn padded_cell(ui: &mut egui::Ui, w: f32, text: &str) {
    ui.allocate_ui_with_layout(
        egui::vec2(w, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            ui.add_space(ui.spacing().button_padding.x);
            ui.add(egui::Label::new(text).truncate());
        },
    );
}

/// Text drawn as a link in a fixed-width cell (truncated; strong while it is the open run) with `hover` as its hover
/// text. Returns whether it was clicked.
fn link_cell(ui: &mut egui::Ui, w: f32, text: &str, open: bool, hover: &str) -> bool {
    ui.allocate_ui_with_layout(
        egui::vec2(w, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            let rich = egui::RichText::new(text).color(ui.visuals().hyperlink_color);
            let rich = if open { rich.strong() } else { rich };
            let label = egui::Label::new(rich).truncate().sense(egui::Sense::click());
            ui.add(label).on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(hover).clicked()
        },
    )
    .inner
}

/// Colour of a status tone (`None` = default text colour).
fn tone_colour(ui: &egui::Ui, tone: StatusTone) -> Option<egui::Color32> {
    match tone {
        StatusTone::Normal => None,
        StatusTone::Bad => Some(theme::error(ui)),
        StatusTone::Warn => Some(theme::warn(ui)),
        StatusTone::Muted => Some(theme::muted(ui)),
        StatusTone::Pass => Some(theme::pass(ui)),
    }
}

/// Text in the given colour (default colour for `None`) in a fixed-width cell.
fn tinted_cell(ui: &mut egui::Ui, w: f32, text: &str, colour: Option<egui::Color32>) {
    ui.allocate_ui_with_layout(
        egui::vec2(w, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            let rich = match colour {
                Some(c) => egui::RichText::new(text).color(c),
                None => egui::RichText::new(text),
            };
            ui.add(egui::Label::new(rich).truncate());
        },
    );
}

/// Status word in its tone colour (truncated; the full word is the hover).
fn status_cell(ui: &mut egui::Ui, w: f32, text: &str, tone: StatusTone) {
    let colour = tone_colour(ui, tone);
    ui.allocate_ui_with_layout(
        egui::vec2(w, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            let rich = match colour {
                Some(c) => egui::RichText::new(text).color(c),
                None => egui::RichText::new(text),
            };
            ui.add(egui::Label::new(rich).truncate()).on_hover_text(text);
        },
    );
}

fn clickable_cell(ui: &mut egui::Ui, w: f32, text: &str, selected: bool) -> bool {
    ui.allocate_ui_with_layout(
        egui::vec2(w, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(w);
            ui.selectable_label(selected, text).clicked()
        },
    )
    .inner
}

/// Help under the label editor.
const LABEL_HELP: &str = "Compare groups runs by label; a run without a label is compared on its own as #<run number>. \
Up to 64 characters; '#' followed by digits is not allowed.";

/// Where the label editor is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorPlace {
    /// Under the label line of the run page (one run).
    Detail,
    /// Under the button row of the run list (the ticked runs).
    List,
}

/// The open label editor: the runs it labels, the text typed and why the last attempt was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LabelEditor {
    place: EditorPlace,
    ids: Vec<i64>,
    text: String,
    /// The refusal of the last Save/Apply (the store's message); the text stays as typed.
    error: Option<String>,
    /// The text field takes the keyboard focus on its first frame.
    focus: bool,
}

impl LabelEditor {
    fn new(place: EditorPlace, ids: Vec<i64>, text: String) -> Self {
        Self { place, ids, text, error: None, focus: true }
    }
}

/// What the user did in the label editor this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorOutcome {
    Apply,
    Clear,
    Cancel,
}

/// Draws the label editor: the text field, the buttons (`apply` and `clear` captions; Enter applies), the last refusal
/// in the error colour and the weak help.
fn label_editor_ui(
    ui: &mut egui::Ui,
    ed: &mut LabelEditor,
    (apply, clear): (&str, &str),
    (can_apply, can_clear): (bool, bool),
) -> Option<EditorOutcome> {
    let mut outcome = None;
    ui.horizontal_wrapped(|ui| {
        let r = ui.add(egui::TextEdit::singleline(&mut ed.text).hint_text("New label").desired_width(220.0));
        if std::mem::take(&mut ed.focus) {
            r.request_focus();
        }
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if ui.add_enabled(can_apply, egui::Button::new(apply)).clicked() || (enter && can_apply) {
            outcome = Some(EditorOutcome::Apply);
        }
        if ui.add_enabled(can_clear, egui::Button::new(clear)).clicked() {
            outcome = Some(EditorOutcome::Clear);
        }
        if ui.button("Cancel").clicked() {
            outcome = Some(EditorOutcome::Cancel);
        }
    });
    if let Some(e) = &ed.error {
        ui.colored_label(theme::error(ui), e);
    }
    ui.weak(LABEL_HELP);
    outcome
}

/// The History view state.
pub struct HistoryView {
    page: HistoryPage,
    /// The comparison shown on the Compare page.
    compare: CompareView,
    label: String,
    workload: Option<String>,
    mode: Option<Mode>,
    limit: u32,
    /// Which statuses are listed, parallel to `STATUS_FILTERS` (memory only).
    status_on: [bool; 7],
    /// Which hardware parts are listed, parallel to `PART_FILTERS` (memory only).
    part_on: [bool; 4],
    rows: Vec<RunRow>,
    texts: Vec<RowText>,
    checked: BTreeSet<i64>,
    detail: Option<(i64, Detail)>,
    error: Option<String>,
    stale: bool,
    /// Whether the last successful refresh used any filter (including a status or part toggle that is off).
    filtered: bool,
    /// Number of runs in the database at the last successful refresh.
    total: u64,
    /// The row limit the listed rows were loaded with.
    listed_limit: u32,
    /// Outcome of the last report export of the selected run.
    export_result: Option<Result<PathBuf, String>>,
    bundles_dir: PathBuf,
    /// Outcome of the last Save bundle.
    bundle_result: Option<Result<PathBuf, String>>,
    import_path: String,
    /// Outcome lines of the last import action.
    import_results: Vec<Result<String, String>>,
    /// A run is in progress.
    import_blocked: bool,
    /// The worker of the import in progress; it hands back one outcome line per path.
    import_job: Option<std::thread::JoinHandle<Vec<Result<String, String>>>>,
    /// The import in progress came from the paste box (a lone success then clears the box).
    import_from_box: bool,
    /// Why a second import was refused while one runs; cleared when the running one is applied.
    import_refusal: Option<String>,
    /// Worker reading the open detail's result values and idle failures: (run id, handle). Replaced when another
    /// detail is opened.
    results_job: Option<(i64, ResultsHandle)>,
    /// The open label editor (one at a time).
    label_editor: Option<LabelEditor>,
    /// A relabel succeeded since `take_labels_changed` was last called.
    labels_changed: bool,
    /// Slept at the top of the import worker, to prove the import runs off the calling thread.
    #[cfg(test)]
    pub(crate) import_delay: std::time::Duration,
}

/// What the background read of an open run delivers: the `result.*` values and the idle failures.
#[derive(Default)]
struct DetailExtras {
    results: Vec<store::RepeatResults>,
    idle_failures: Option<store::IdleFailures>,
    /// Sensor values of the headline figures (empty when they could not be read).
    figure_values: Vec<(crate::figures::FigureKind, Option<f64>)>,
}

/// The worker that reads one run's `result.*` values, its "Failures by preceding idle" and its figure values.
type ResultsHandle = std::thread::JoinHandle<Result<DetailExtras, String>>;

const IMPORT_BLOCKED: &str = "Can't import during a run.";
const IMPORT_RUNNING: &str = "An import is already running.";

/// Drag and drop from a non-elevated Explorer cannot reach the elevated app.
const DROP_HINT: &str = "Files dropped from Explorer reach the app only when Explorer also runs as administrator.";

impl Default for HistoryView {
    fn default() -> Self {
        Self::new()
    }
}

impl HistoryView {
    /// Empty view that refreshes on the next `ui` call.
    pub fn new() -> Self {
        Self {
            page: HistoryPage::List,
            compare: CompareView::new(),
            label: String::new(),
            workload: None,
            mode: None,
            limit: DEFAULT_LIMIT,
            status_on: [true; 7],
            part_on: [true; 4],
            rows: Vec::new(),
            texts: Vec::new(),
            checked: BTreeSet::new(),
            detail: None,
            error: None,
            stale: true,
            filtered: false,
            total: 0,
            listed_limit: DEFAULT_LIMIT,
            export_result: None,
            bundles_dir: store::default_bundles_dir(),
            bundle_result: None,
            import_path: String::new(),
            import_results: Vec::new(),
            import_blocked: false,
            import_job: None,
            import_from_box: false,
            import_refusal: None,
            results_job: None,
            label_editor: None,
            labels_changed: false,
            #[cfg(test)]
            import_delay: std::time::Duration::ZERO,
        }
    }

    /// Requests a refresh on the next `ui` call.
    pub fn mark_stale(&mut self) {
        self.stale = true;
    }

    /// Whether the next `ui` call refreshes the list first.
    pub fn is_stale(&self) -> bool {
        self.stale
    }

    /// The page showing: the run list or the comparison.
    pub fn page(&self) -> HistoryPage {
        self.page
    }

    /// Shows the comparison of runs `ids` on the Compare page.
    pub fn open_compare(&mut self, ids: Vec<i64>) {
        self.label_editor = None;
        self.compare.set_runs(ids);
        self.page = HistoryPage::Compare;
    }

    /// Goes back to the run list (the last opened run stays highlighted).
    pub fn show_list(&mut self) {
        self.label_editor = None;
        self.page = HistoryPage::List;
    }

    /// The comparison of the Compare page.
    pub fn compare(&self) -> &CompareView {
        &self.compare
    }

    /// Sets the label filter (exact match; empty = any).
    pub fn set_label_filter(&mut self, label: &str) {
        self.label = label.to_string();
    }

    /// Sets whether runs with status `STATUS_FILTERS[i]` are listed; the list refreshes on the next frame.
    pub fn set_status_shown(&mut self, i: usize, on: bool) {
        if let Some(slot) = self.status_on.get_mut(i) {
            *slot = on;
            self.stale = true;
        }
    }

    /// Sets whether runs of hardware part `PART_FILTERS[i]` are listed; the list refreshes on the next frame.
    pub fn set_part_shown(&mut self, i: usize, on: bool) {
        if let Some(slot) = self.part_on.get_mut(i) {
            *slot = on;
            self.stale = true;
        }
    }

    /// Switches every status and part toggle on; the list refreshes on the next frame.
    pub fn show_all_statuses_and_parts(&mut self) {
        self.status_on = [true; 7];
        self.part_on = [true; 4];
        self.stale = true;
    }

    /// Number of runs in the database at the last successful refresh.
    pub fn total_runs(&self) -> u64 {
        self.total
    }

    /// Reloads the rows matching the filters; on failure keeps the old rows and records the error.
    pub fn refresh(&mut self, db: &Path) {
        self.stale = false;
        self.listed_limit = self.limit;
        let label = self.label.trim();
        let mut filter = RunFilter {
            label: (!label.is_empty()).then(|| label.to_string()),
            workload_id: self.workload.clone(),
            mode: self.mode.map(|m| if m == Mode::Bench { "bench" } else { "stress" }.to_string()),
            limit: self.limit,
            ..RunFilter::default()
        };
        let (status_on, part_on) = (self.status_on, self.part_on);
        let toggled = status_on.contains(&false) || part_on.contains(&false);
        let listed = Store::open(db).and_then(|s| {
            // The part toggles leave out the workload ids stored runs have that load none of the parts left on.
            let ids = if part_on.contains(&false) { s.workload_ids()? } else { Vec::new() };
            (filter.exclude_statuses, filter.exclude_workloads) = exclusions(&status_on, &part_on, &ids);
            let total = s.count_runs()?;
            let rows = s.list_runs_filtered(&filter)?;
            // Only a completed zero-error run can pass; the summary of any other row is not read.
            let passed: Vec<bool> = rows
                .iter()
                .map(|r| {
                    r.status.as_deref() == Some("completed")
                        && r.errors == Some(0)
                        && row_passed(r, s.summary(r.id).ok().flatten().as_ref())
                })
                .collect();
            Ok((rows, passed, total))
        });
        match listed {
            Ok((rows, passed, total)) => {
                self.texts = rows.iter().zip(passed).map(|(r, p)| RowText::new(r, p)).collect();
                self.rows = rows;
                self.total = total;
                self.filtered =
                    filter.label.is_some() || filter.workload_id.is_some() || filter.mode.is_some() || toggled;
                let visible: BTreeSet<i64> = self.rows.iter().map(|r| r.id).collect();
                self.checked.retain(|id| visible.contains(id));
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    /// Sets the bundles folder.
    pub fn set_bundles_dir(&mut self, dir: PathBuf) {
        self.bundles_dir = dir;
    }

    /// Blocks imports while a run is in progress.
    pub fn set_import_blocked(&mut self, blocked: bool) {
        self.import_blocked = blocked;
    }

    /// Outcome of the last Save bundle.
    pub fn bundle_result(&self) -> Option<&Result<PathBuf, String>> {
        self.bundle_result.as_ref()
    }

    /// Outcome lines of the last import action.
    pub fn import_results(&self) -> &[Result<String, String>] {
        &self.import_results
    }

    /// Whether an import is running on its worker thread.
    pub fn is_importing(&self) -> bool {
        self.import_job.is_some()
    }

    /// Why the last import request was refused while another one ran (cleared when that one is applied).
    pub fn import_refusal(&self) -> Option<&str> {
        self.import_refusal.as_deref()
    }

    /// Applies the results of a finished import: the outcome lines, a stale list after any success and the paste box
    /// cleared after a lone success from it. True on the call that applied them; the app calls it every frame.
    pub fn poll_import(&mut self) -> bool {
        if !self.import_job.as_ref().is_some_and(std::thread::JoinHandle::is_finished) {
            return false;
        }
        let Some(job) = self.import_job.take() else {
            return false;
        };
        self.import_results = job.join().unwrap_or_else(|_| vec![Err("Import failed (internal error)".to_string())]);
        self.import_refusal = None;
        if self.import_results.iter().any(Result::is_ok) {
            self.stale = true;
        }
        if self.import_from_box && matches!(self.import_results.as_slice(), [Ok(_)]) {
            self.import_path.clear();
        }
        true
    }

    /// Waits (polling every few milliseconds) until a running import has been applied; true at once when none runs,
    /// false when `timeout` passes first. For tests and callers that must see the result.
    pub fn wait_import(&mut self, timeout: std::time::Duration) -> bool {
        let t0 = std::time::Instant::now();
        while self.import_job.is_some() {
            if self.poll_import() {
                return true;
            }
            if t0.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    /// Whether the background read of the results and idle failures is running.
    pub fn is_loading_results(&self) -> bool {
        self.results_job.is_some()
    }

    /// Applies a finished results read to the open detail (only when its run id matches). True on the call that
    /// applied it; the app calls it every frame.
    pub fn poll_results(&mut self) -> bool {
        if !self.results_job.as_ref().is_some_and(|(_, h)| h.is_finished()) {
            return false;
        }
        let Some((id, handle)) = self.results_job.take() else {
            return false;
        };
        let outcome = handle.join().unwrap_or_else(|_| Err("internal error".to_string()));
        if let Some((_, d)) = self.detail.as_mut().filter(|(did, _)| *did == id) {
            match outcome {
                Ok(x) => {
                    d.results = x.results;
                    d.idle_failures = x.idle_failures;
                    d.figure_values = Some(x.figure_values);
                }
                Err(e) => {
                    // Nothing was read: the sensor figures read "not available" instead of loading for ever.
                    d.figure_values = Some(Vec::new());
                    d.warnings.push(format!("Results unavailable: {e}"));
                }
            }
        }
        true
    }

    /// Polls every few milliseconds until the running read is applied (true at once when none runs); false when
    /// `timeout` passes first. For tests.
    pub fn wait_results(&mut self, timeout: std::time::Duration) -> bool {
        let t0 = std::time::Instant::now();
        while self.results_job.is_some() {
            if self.poll_results() {
                return true;
            }
            if t0.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    /// The rows of the last successful refresh, most recent first.
    pub fn rows(&self) -> &[RunRow] {
        &self.rows
    }

    /// Ids ticked for Compare.
    pub fn checked(&self) -> &BTreeSet<i64> {
        &self.checked
    }

    /// Whether every listed run is ticked (false for an empty list).
    fn all_checked(&self) -> bool {
        !self.rows.is_empty() && self.rows.iter().all(|r| self.checked.contains(&r.id))
    }

    /// Whether some but not all listed runs are ticked (the header checkbox shows its "indeterminate" mark).
    fn some_checked(&self) -> bool {
        !self.checked.is_empty() && !self.all_checked()
    }

    /// The header checkbox: ticks every listed run, or clears the ticks when all are ticked.
    fn toggle_all(&mut self) {
        if self.all_checked() {
            self.checked.clear();
        } else {
            self.checked = self.rows.iter().map(|r| r.id).collect();
        }
    }

    /// Ticks or unticks a run.
    pub fn set_checked(&mut self, id: i64, on: bool) {
        if on {
            self.checked.insert(id);
        } else {
            self.checked.remove(&id);
        }
    }

    /// The last refresh or detail error.
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Loads run `id` and shows its detail page; on failure records the error, keeps the previous detail and stays
    /// on the current page.
    pub fn open_detail(&mut self, db: &Path, id: i64) {
        match load_detail(db, id) {
            Ok(d) => {
                self.label_editor = None;
                let workload_id = d.workload_id.clone();
                self.detail = Some((id, d));
                let db = db.to_path_buf();
                self.results_job = Some((
                    id,
                    std::thread::spawn(move || {
                        Store::open(&db)
                            .and_then(|s| {
                                let results = s.run_results(id)?;
                                // A failed idle or sensor read must not discard the results.
                                Ok(DetailExtras {
                                    results,
                                    idle_failures: s.idle_failures(id).unwrap_or(None),
                                    figure_values: crate::figures::stored_values(&s, id, &workload_id)
                                        .unwrap_or_default(),
                                })
                            })
                            .map_err(|e| e.to_string())
                    }),
                ));
                self.export_result = None;
                self.error = None;
                self.page = HistoryPage::Detail;
            }
            Err(e) => self.error = Some(format!("run {id}: {e}")),
        }
    }

    /// Sets the label of runs `ids` to `text` (blank clears it), all or nothing, in one synchronous store call (like
    /// `refresh` and `open_detail`). On success the list refreshes on the next frame, the open run's page and the
    /// Compare page follow, the editor closes and the label written is returned. On failure nothing is written, the
    /// editor (if open) stays open with its text and shows the message (the label rule's text, or the store error), and
    /// the message is returned.
    pub fn apply_label(&mut self, db: &Path, ids: &[i64], text: &str) -> Result<Option<String>, String> {
        let written = Store::open(db).and_then(|s| s.set_labels(ids, Some(text))).map_err(|e| e.to_string());
        match &written {
            Ok(label) => {
                self.stale = true;
                self.labels_changed = true;
                self.compare.mark_stale();
                self.label_editor = None;
                if let Some((id, d)) = self.detail.as_mut().filter(|(id, _)| ids.contains(id)) {
                    d.label = label.clone();
                    // The "Run spec" text carries the label too.
                    if let Ok(run) = Store::open(db).and_then(|s| s.get_run(*id)) {
                        d.spec = pretty(&run.spec_json);
                    }
                }
            }
            Err(e) => {
                if let Some(ed) = &mut self.label_editor {
                    ed.error = Some(e.clone());
                }
            }
        }
        written
    }

    /// Whether a relabel succeeded since the last call (the flag is cleared): the app refreshes what depends on the
    /// stored labels (the Track page, the "baseline overdue" reminder).
    pub fn take_labels_changed(&mut self) -> bool {
        std::mem::take(&mut self.labels_changed)
    }

    /// Carries out what the user did in the label editor.
    fn handle_editor(&mut self, db: &Path, outcome: Option<EditorOutcome>) {
        let Some(outcome) = outcome else { return };
        let Some(ed) = &self.label_editor else { return };
        let (ids, text) = (ed.ids.clone(), ed.text.clone());
        // A refusal is shown by the editor itself.
        match outcome {
            EditorOutcome::Apply => drop(self.apply_label(db, &ids, &text)),
            EditorOutcome::Clear => drop(self.apply_label(db, &ids, "")),
            EditorOutcome::Cancel => self.label_editor = None,
        }
    }

    /// Id of the run whose detail is open.
    pub fn detail_id(&self) -> Option<i64> {
        self.detail.as_ref().map(|d| d.0)
    }

    fn filter_row(
        &mut self,
        ui: &mut egui::Ui,
        workloads: &[(String, String)],
        groups: &[(&'static str, Vec<usize>)],
    ) -> bool {
        let mut refresh = false;
        let (workload_before, mode_before) = (self.workload.clone(), self.mode);
        ui.horizontal_wrapped(|ui| {
            let r = ui.add(egui::TextEdit::singleline(&mut self.label).hint_text("Label").desired_width(140.0));
            // Enter ends the edit like a click elsewhere does: both refresh.
            if r.lost_focus() {
                refresh = true;
            }
            egui::ComboBox::from_id_salt("history-workload")
                .selected_text(self.workload.as_deref().map_or("Any workload", |id| workload_name(workloads, id)))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.workload, None, "Any workload");
                    for (label, idxs) in groups {
                        ui.label(egui::RichText::new(*label).weak().small());
                        for (id, name) in idxs.iter().filter_map(|&i| workloads.get(i)) {
                            ui.selectable_value(&mut self.workload, Some(id.clone()), name);
                        }
                    }
                });
        });
        // Mode, Last, the status toggles and the part toggles are rarely changed: they sit in a collapsible section
        // whose title counts the active ones, so an active filter is never hidden without a cue.
        let on = self.active_filters();
        let title = if on == 0 { "Filter".to_string() } else { format!("Filter ({on} on)") };
        let mut editing = false;
        egui::CollapsingHeader::new(title).id_salt("history-filter").default_open(on > 0).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("history-mode")
                    .selected_text(match self.mode {
                        None => "Any mode",
                        Some(Mode::Stress) => "Stress",
                        Some(Mode::Bench) => "Bench",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.mode, None, "Any mode");
                        ui.selectable_value(&mut self.mode, Some(Mode::Stress), "Stress");
                        ui.selectable_value(&mut self.mode, Some(Mode::Bench), "Bench");
                    });
                ui.label("Last");
                let r = ui.add(egui::DragValue::new(&mut self.limit).range(10..=5000).suffix(" runs"));
                editing = r.has_focus() || r.dragged();
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Status");
                for (i, status) in STATUS_FILTERS.iter().enumerate() {
                    refresh |= ui.checkbox(&mut self.status_on[i], status_text(*status).0).changed();
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Parts").on_hover_text(PART_HINT);
                for (i, part) in PART_FILTERS.iter().enumerate() {
                    refresh |= ui.checkbox(&mut self.part_on[i], part.label()).on_hover_text(PART_HINT).changed();
                }
            });
        });
        // Reload once the edit is over (also when the section is closed mid-edit) and the list is out of date.
        if !editing && self.limit != self.listed_limit {
            refresh = true;
        }
        if self.workload != workload_before || self.mode != mode_before {
            refresh = true;
        }
        refresh
    }

    /// How many of the filters inside the Filter section are off their defaults: Mode, Last, the status toggles (one
    /// for all of them) and the part toggles (one for all of them).
    fn active_filters(&self) -> usize {
        usize::from(self.mode.is_some())
            + usize::from(self.limit != DEFAULT_LIMIT)
            + usize::from(self.status_on.contains(&false))
            + usize::from(self.part_on.contains(&false))
    }

    fn table(&mut self, ui: &mut egui::Ui, workloads: &[(String, String)]) -> Option<i64> {
        let mut clicked = None;
        let h = ui.spacing().interact_size.y;
        let (all, some) = (self.all_checked(), self.some_checked());
        let mut toggle = false;
        ui.horizontal(|ui| {
            ui.set_height(h);
            // The header checkbox ticks every listed run, or clears them when all are ticked.
            ui.allocate_ui_with_layout(
                egui::vec2(COL_CHECK, h),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(COL_CHECK);
                    let mut on = all;
                    if ui.add(egui::Checkbox::without_text(&mut on).indeterminate(some)).clicked() {
                        toggle = true;
                    }
                },
            );
            for (w, t) in [
                (COL_ID, "Run"),
                (COL_STARTED, "Started"),
                (COL_WORKLOAD, "Workload"),
                (COL_STATUS, "Status"),
                (COL_SCORE, "Score"),
                (COL_OPS, "Throughput"),
                (COL_ERRORS, "Errors"),
            ] {
                if t == "Throughput" {
                    hover_cell(
                        ui,
                        w,
                        t,
                        "Mean ± 95% CI. FPS: wall clock (GPU Raster/Ray).",
                    );
                } else {
                    cell(ui, w, t);
                }
            }
            padded_cell(ui, ui.available_width().max(60.0), "Label");
        });
        if toggle {
            self.toggle_all();
        }
        let detail_id = self.detail_id();
        let texts = &self.texts;
        let checked = &mut self.checked;
        egui::ScrollArea::vertical()
            .id_salt("history-table")
            .max_height(TABLE_HEIGHT)
            .auto_shrink([false, true])
            .show_rows(ui, h, texts.len(), |ui, range| {
                for t in &texts[range] {
                    ui.horizontal(|ui| {
                        ui.set_height(h);
                        let mut on = checked.contains(&t.id);
                        ui.allocate_ui_with_layout(
                            egui::vec2(COL_CHECK, h),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.set_min_width(COL_CHECK);
                                ui.checkbox(&mut on, "")
                            },
                        );
                        if on {
                            checked.insert(t.id);
                        } else {
                            checked.remove(&t.id);
                        }
                        let sel = detail_id == Some(t.id);
                        if link_cell(ui, COL_ID, &t.id_text, sel, OPEN_RUN_HOVER) {
                            clicked = Some(t.id);
                        }
                        cell(ui, COL_STARTED, &t.started);
                        if link_cell(ui, COL_WORKLOAD, workload_name(workloads, &t.workload), sel, OPEN_RUN_HOVER) {
                            clicked = Some(t.id);
                        }
                        status_cell(ui, COL_STATUS, &t.status, t.status_tone);
                        if analysis::bench::is_benchmark(&t.workload) {
                            // The headline scores need the width of the Score and Throughput columns (a benchmark
                            // has no throughput); Errors and Label stay aligned with the other rows.
                            let w = COL_SCORE + ui.spacing().item_spacing.x + COL_OPS;
                            hover_cell(ui, w, &t.score, &t.score_hover);
                        } else {
                            hover_cell(ui, COL_SCORE, &t.score, &t.score_hover);
                            cell(ui, COL_OPS, &t.ops);
                        }
                        tinted_cell(ui, COL_ERRORS, &t.errors, t.passed.then(|| theme::pass(ui)));
                        if clickable_cell(ui, ui.available_width().max(60.0), &t.label, sel) {
                            clicked = Some(t.id);
                        }
                    });
                }
            });
        // A benchmark's cell lists several scores: any of them may carry the mark.
        if self.texts.iter().any(|t| t.score.contains(" *")) {
            ui.weak(store::score::CAVEAT_LEGEND);
        }
        clicked
    }

    /// Draws the detail panel; returns the Export menu entry that was clicked and what the user did in the label
    /// editor (`editor` is the view's, taken out while the panel is drawn).
    fn detail_ui(
        &self,
        ui: &mut egui::Ui,
        workloads: &[(String, String)],
        editor: &mut Option<LabelEditor>,
    ) -> (Option<export::ExportAction>, Option<EditorOutcome>) {
        let Some((_, d)) = self.detail.as_ref() else { return (None, None) };
        detail_header(ui, d, workloads);
        let outcome = label_line(ui, d, editor);
        match &d.bench {
            Some((headlines, parts)) => {
                crate::bench_view::result_ui(ui, headlines, &d.score, parts);
                let texts = crate::bench_view::result_texts(headlines, &d.score, parts);
                if crate::bench_view::has_unexplained_mark(&texts) {
                    ui.weak(store::score::CAVEAT_LEGEND);
                }
            }
            None => {
                crate::monitor::score_line(ui, &d.score, 20.0);
                figure_row(ui, d);
            }
        }
        let headline_scored = d.bench.as_ref().is_some_and(|(h, _)| h.iter().any(|x| x.score.value().is_some()));
        if matches!(d.score, store::score::RunScore::Scored { .. }) || headline_scored {
            ui.weak(store::score::reference_note());
        }
        let action = export::export_menu(ui, true, true);
        export::result_ui(ui, &self.export_result);
        ui.label(&d.stats);
        if let Some(line) = &d.drift {
            ui.weak(line);
        }
        for l in &d.role_drift {
            ui.weak(l);
        }
        if let Some((line, more)) = &d.link {
            let resp = ui.weak(line);
            if !more.is_empty() {
                resp.on_hover_text(more);
            }
        }
        for (line, full) in &d.thermal {
            ui.weak(line).on_hover_text(full);
        }
        if let Some(l) = &d.frame_times {
            ui.weak(l);
        }
        if !d.repeats.is_empty() {
            // A benchmark has no rate and no per-repeat score columns (same as its exported report).
            let bench = d.bench.is_some();
            egui::Grid::new("history-repeats").striped(true).show(ui, |ui| {
                let heads: &[&str] = if bench {
                    &["Repeat", "Iterations", "Errors", "Time (s)"]
                } else {
                    &["Repeat", "Throughput", "Score", "Iterations", "Errors", "Time (s)"]
                };
                for h in heads {
                    ui.strong(*h);
                }
                ui.end_row();
                for (idx, r) in d.repeats.iter().enumerate() {
                    // Counted from 1 for display; stored values, exports and bundles keep the 0-based index.
                    ui.label((r.repeat + 1).to_string());
                    if !bench {
                        ui.label(d.repeat_rates.get(idx).map_or("", String::as_str));
                        ui.label(d.repeat_scores.get(idx).map_or("", String::as_str));
                    }
                    ui.label(r.iterations.to_string());
                    ui.label(r.errors.to_string());
                    ui.label(format!("{:.2}", r.wall_ns as f64 / 1e9));
                    ui.end_row();
                }
            });
        }
        if !d.results.is_empty() {
            ui.weak("Results");
            for rep in &d.results {
                ui.label(rep.heading());
                ui.indent(("history-results", rep.repeat), |ui| {
                    for l in rep.lines() {
                        ui.label(l);
                    }
                });
            }
        }
        if let Some((head, rows)) = &d.roles {
            ui.weak("Per role");
            egui::Grid::new("history-roles").striped(true).show(ui, |ui| {
                for h in head {
                    ui.strong(h);
                }
                ui.end_row();
                for row in rows {
                    for c in row {
                        ui.label(c);
                    }
                    ui.end_row();
                }
            });
        }
        if let Some(n) = d.errors {
            let colour = if d.hw_pass {
                Some(theme::pass(ui))
            } else if n > 0 {
                Some(theme::error(ui))
            } else {
                None
            };
            let text = format!("Errors: {n}");
            match colour {
                Some(c) => ui.colored_label(c, text),
                None => ui.label(text),
            };
        }
        if let Some(hw) = &d.hw {
            let colour = if d.hw_unchecked {
                Some(theme::warn(ui))
            } else if d.hw_pass {
                Some(theme::pass(ui))
            } else {
                None
            };
            match colour {
                Some(c) => ui.colored_label(c, hw),
                None => ui.label(hw),
            };
        }
        if let Some(f) = &d.failure {
            ui.colored_label(theme::error(ui), f);
        }
        if let Some(f) = &d.idle_failures {
            ui.weak(store::IdleFailures::HEADING);
            ui.indent("history-idle-failures", |ui| {
                for l in f.lines() {
                    ui.label(l);
                }
            });
        }
        for w in &d.warnings {
            ui.colored_label(theme::warn(ui), w);
        }
        if let Some(m) = &d.core_map {
            let title = if d.core_note.is_some() { "Per-core quality (CPU role)" } else { "Per-core quality" };
            let section = egui::CollapsingHeader::new(title)
                .id_salt(("history-detail", "Per-core quality"))
                .default_open(true)
                .show(ui, |ui| core_grid::ui(ui, m, &d.core_unit));
            if let Some(n) = &d.core_note {
                section.header_response.on_hover_text(n);
            }
        } else if let Some(hint) = &d.core_hint {
            ui.weak(hint);
        }
        egui::CollapsingHeader::new("Details").id_salt(("history-detail", "Details")).default_open(false).show(ui, |ui| {
            for (title, text) in [("Parameters", &d.params), ("Run spec", &d.spec), ("System", &d.system)] {
                ui.strong(title);
                ui.monospace(text);
            }
        });
        (action, outcome)
    }

    /// Exports the selected run's report (blocking, on the UI thread).
    fn export_run(&mut self, db: &Path, fmt: reportgen::Format) {
        let Some((id, _)) = &self.detail else { return };
        let id = *id;
        let result = Store::open(db)
            .and_then(|s| reportgen::gather_run(&s, id))
            .map_err(|e| format!("run {id}: {e}"))
            .and_then(|r| {
                let meta = reportgen::Meta::now();
                let content = reportgen::render_run(&r, fmt, &meta);
                export::write(&reportgen::run_stem(id, &meta), fmt, &content)
            });
        self.export_result = Some(result);
    }

    /// Message to show instead of the table when the last refresh succeeded with zero rows; `None` otherwise.
    /// Distinguishes "no match" from "empty db" using the filters of the last successful refresh.
    pub fn empty_hint(&self) -> Option<&'static str> {
        if self.error.is_some() || !self.rows.is_empty() {
            return None;
        }
        Some(if self.status_on.contains(&false) || self.part_on.contains(&false) {
            TOGGLES_HIDE_ALL_HINT
        } else if self.filtered {
            NO_MATCH_HINT
        } else {
            EMPTY_DB_HINT
        })
    }

    /// Draws the view; refreshes first if stale. Store reads happen only on refresh and on detail clicks.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        db: &Path,
        workloads: &[(String, String)],
        groups: &[(&'static str, Vec<usize>)],
    ) {
        if self.stale {
            self.refresh(db);
        }
        if self.page == HistoryPage::Compare {
            if ui.button("\u{2190} Back").clicked() {
                self.show_list();
            } else {
                self.compare.ui(ui, db, workloads);
                return;
            }
        }
        if self.page == HistoryPage::Detail {
            if self.detail.is_none() || ui.button("\u{2190} Back").clicked() {
                self.show_list();
            } else {
                export::bundle_result_ui(ui, &self.bundle_result);
                let mut editor = self.label_editor.take();
                let (action, outcome) = egui::ScrollArea::vertical()
                    .id_salt("history-detail-scroll")
                    .show(ui, |ui| self.detail_ui(ui, workloads, &mut editor))
                    .inner;
                self.label_editor = editor;
                self.handle_export(db, action);
                self.handle_editor(db, outcome);
                return;
            }
        }
        // Nothing saved yet: filters, count and table would only be noise. Runs hidden by filters or toggles are
        // still runs: the controls stay.
        let empty_db = self.error.is_none() && self.total == 0 && self.rows.is_empty();
        if empty_db {
            ui.weak(EMPTY_DB_HINT);
            self.import_section(ui, db);
            export::bundle_result_ui(ui, &self.bundle_result);
            return;
        }
        if self.filter_row(ui, workloads, groups) {
            self.refresh(db);
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(count_text(self.rows.len(), self.total));
            if let Some(e) = &self.error {
                ui.colored_label(theme::error(ui), e);
            }
        });
        self.import_section(ui, db);
        export::bundle_result_ui(ui, &self.bundle_result);
        let mut save_ids: Option<Vec<i64>> = None;
        let mut compare_ids: Option<Vec<i64>> = None;
        let mut outcome = None;
        if let Some(h) = self.empty_hint() {
            ui.weak(h);
            if h == TOGGLES_HIDE_ALL_HINT && ui.button("Show all statuses and parts").clicked() {
                self.show_all_statuses_and_parts();
                self.refresh(db);
            }
        } else {
            if let Some(id) = self.table(ui, workloads) {
                self.open_detail(db, id);
            }
            ui.horizontal(|ui| {
                let n = self.checked.len();
                let compare = ui
                    .add_enabled(n >= 1, egui::Button::new(format!("Compare ({n})")))
                    .on_disabled_hover_text("Tick runs to compare");
                if compare.clicked() {
                    compare_ids = Some(self.checked.iter().copied().collect());
                }
                let save = ui
                    .add_enabled(n >= 1, egui::Button::new(format!("Save bundle ({n})")))
                    .on_hover_text("User paths are removed")
                    .on_disabled_hover_text("Tick runs to save");
                if save.clicked() {
                    save_ids = Some(self.checked.iter().copied().collect());
                }
                let label = ui
                    .add_enabled(n >= 1, egui::Button::new(format!("Label ({n})")))
                    .on_hover_text("Set or clear the label of the ticked runs")
                    .on_disabled_hover_text("Tick runs to label");
                if label.clicked() {
                    let ids = self.checked.iter().copied().collect();
                    self.label_editor = Some(LabelEditor::new(EditorPlace::List, ids, String::new()));
                }
            });
            // The editor labels the runs ticked now: ticks stay and may change while it is open.
            let ticked: Vec<i64> = self.checked.iter().copied().collect();
            if let Some(ed) = self.label_editor.as_mut().filter(|e| e.place == EditorPlace::List) {
                ed.ids = ticked;
                let any = !ed.ids.is_empty();
                outcome = label_editor_ui(ui, ed, ("Apply", "Clear labels"), (any, any));
            }
        }
        self.handle_editor(db, outcome);
        if let Some(ids) = save_ids {
            self.save_bundle(db, &ids);
        }
        if let Some(ids) = compare_ids {
            self.open_compare(ids);
        }
    }

    /// Carries out the Export menu entry clicked on the detail page.
    fn handle_export(&mut self, db: &Path, action: Option<export::ExportAction>) {
        match action {
            Some(export::ExportAction::Report(fmt)) => self.export_run(db, fmt),
            Some(export::ExportAction::SaveBundle) => {
                if let Some((id, _)) = &self.detail {
                    let id = *id;
                    self.save_bundle(db, &[id]);
                }
            }
            None => {}
        }
    }

    /// Saves the given runs as a redacted bundle in the bundles folder (blocking, on the UI thread).
    pub fn save_bundle(&mut self, db: &Path, ids: &[i64]) {
        self.bundle_result = Some(bundles::save_bundle_in(db, &self.bundles_dir, ids));
    }

    /// Imports each path in order on a worker thread; `poll_import` replaces `import_results` with one line per path
    /// when it is done. Goes back to the run list, where the result lines are. Refused at once during a run (the
    /// result line says so) and while another import runs (`import_refusal`; that one keeps running).
    pub fn import_paths(&mut self, db: &Path, paths: &[PathBuf]) {
        self.start_import(db, paths, false);
    }

    /// `import_paths`; `from_box` marks a paste-box import (a lone success then clears the box).
    fn start_import(&mut self, db: &Path, paths: &[PathBuf], from_box: bool) {
        self.label_editor = None;
        self.page = HistoryPage::List;
        if self.import_blocked {
            self.import_results = vec![Err(IMPORT_BLOCKED.to_string())];
            return;
        }
        if self.import_job.is_some() {
            self.import_refusal = Some(IMPORT_RUNNING.to_string());
            return;
        }
        let (db, paths) = (db.to_path_buf(), paths.to_vec());
        #[cfg(test)]
        let delay = self.import_delay;
        let spawned = std::thread::Builder::new().name("gui-import".into()).spawn(move || {
            #[cfg(test)]
            std::thread::sleep(delay);
            paths.iter().map(|p| bundles::import_into(&db, p)).collect()
        });
        match spawned {
            Ok(job) => {
                self.import_job = Some(job);
                self.import_from_box = from_box;
                self.import_results.clear();
                self.import_refusal = None;
            }
            Err(e) => self.import_results = vec![Err(format!("Cannot start the import: {e}"))],
        }
    }

    /// Draws the import results line(s) and the collapsed "Import bundle" section.
    fn import_section(&mut self, ui: &mut egui::Ui, db: &Path) {
        let importing = self.is_importing();
        if importing {
            ui.weak("Importing\u{2026}");
            if let Some(why) = &self.import_refusal {
                ui.colored_label(theme::warn(ui), why);
            }
        }
        for r in &self.import_results {
            match r {
                Ok(t) => {
                    ui.label(t);
                }
                Err(e) => {
                    ui.colored_label(theme::error(ui), e);
                }
            }
        }
        let mut import: Option<Vec<PathBuf>> = None;
        let blocked = self.import_blocked;
        egui::CollapsingHeader::new("Import bundle").id_salt("history-import").default_open(false).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let r = ui.add(
                    egui::TextEdit::singleline(&mut self.import_path).desired_width(420.0).hint_text("Paste a .sbrun path"),
                );
                let parsed = bundles::parse_pasted_path(&self.import_path);
                let enabled = !blocked && !importing && parsed.is_some();
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.add_enabled(enabled, egui::Button::new("Import")).clicked() || enter)
                    && enabled
                    && let Some(p) = parsed
                {
                    import = Some(vec![p]);
                }
                if ui.button("Open bundles folder").clicked() {
                    let _ = std::fs::create_dir_all(&self.bundles_dir);
                    export::explorer(&self.bundles_dir);
                }
            });
            ui.weak(DROP_HINT);
            if blocked {
                ui.colored_label(theme::warn(ui), IMPORT_BLOCKED);
            }
        });
        if let Some(paths) = import {
            self.start_import(db, &paths, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn row(samples: &[f64]) -> RunRow {
        RunRow {
            id: 1,
            uuid: "u".into(),
            workload_id: "w".into(),
            mode: "bench".into(),
            label: None,
            started_at: "2026-01-01T00:00:00+00:00".into(),
            status: Some("completed".into()),
            ops_per_sec_mean: None,
            repeat_ops_per_sec: samples.to_vec(),
            errors: None,
            workload_version: "1.0.0".into(),
            score: store::score::RunScore::NotScored(store::score::NotScored::NoData),
            ops_unit: None,
            ops_per_frame: None,
            headlines: Vec::new(),
        }
    }

    #[test]
    fn ops_ci_text_cases() {
        assert_eq!(ops_ci_text(&row(&[])), "-");
        assert_eq!(ops_ci_text(&row(&[6.682e8])), fmt_rate(6.682e8, "ops"));
        let t = ops_ci_text(&row(&[100.0, 110.0, 90.0]));
        let prefix = format!("{} ±", fmt_rate(100.0, "ops"));
        assert!(t.starts_with(&prefix) && t.ends_with('%'), "{t}");
    }

    #[test]
    fn ops_ci_text_appends_fps_for_scene_runs_only() {
        let scene = |samples: &[f64], frame: Option<u64>| {
            let mut r = row(samples);
            r.workload_id = "gpu.raster".into();
            r.ops_per_frame = frame;
            r
        };
        let t = ops_ci_text(&scene(&[1.0e6, 3.0e6], Some(1000)));
        assert!(t.ends_with(" · 2000 FPS"), "{t}");
        let one = ops_ci_text(&scene(&[2.0e6], Some(1000)));
        assert_eq!(one, format!("{} · 2000 FPS", fmt_rate(2.0e6, "ops")));
        let none = ops_ci_text(&scene(&[1.0e6, 3.0e6], None));
        assert!(!none.contains("FPS"), "{none}");
        let cpu = ops_ci_text(&row(&[1.0e6, 3.0e6]));
        assert!(!cpu.contains("FPS"), "{cpu}");
        assert_eq!(ops_ci_text(&scene(&[], Some(1000))), "-");
    }

    #[test]
    fn status_text_words_and_tones() {
        use StatusTone::*;
        for (raw, word, tone) in [
            (Some("completed"), "Completed", Normal),
            (Some("completed_with_errors"), "Completed with errors", Bad),
            (Some("cancelled"), "Cancelled", Warn),
            (Some("aborted"), "Aborted", Warn),
            (Some("failed"), "Failed", Bad),
            (Some("interrupted"), "Interrupted", Warn),
            (None, "Unfinished", Muted),
            (Some("something_new"), "something_new", Normal),
        ] {
            assert_eq!(status_text(raw), (word.to_string(), tone), "{raw:?}");
        }
    }

    #[test]
    fn started_text_local_and_fallback() {
        let t = started_text("2026-12-08T14:03:22.123+00:00");
        let c: Vec<char> = t.chars().collect();
        assert_eq!(c.len(), 16, "{t}");
        assert!(!t.contains('T'), "{t}");
        let digit = |i: usize| c[i].is_ascii_digit();
        let shape = [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15].iter().all(|&i| digit(i))
            && c[4] == '-'
            && c[7] == '-'
            && c[10] == ' '
            && c[13] == ':';
        assert!(shape, "{t}");
        assert_eq!(started_text("2026-01-01T00:00:00garbage"), "2026-01-01 00:00");
        assert_eq!(started_text("x"), "x");
    }

    #[test]
    fn repeat_score_cells_only_when_scored() {
        let ops = [1.0e9, 2.0e9];
        let r = row(&ops);
        assert_eq!(repeat_score_cells(&r, None, &ops), vec![String::new(), String::new()]);
        let reference = &analysis::score::REFERENCES[0];
        let mut r = row(&ops);
        r.workload_id = reference.workload_id.into();
        r.workload_version = reference.version.into();
        r.score = store::score::RunScore::Scored {
            score: 1.0,
            repeat_scores: vec![1.0, 2.0],
            ci95_half: None,
            caveats: vec![store::score::Caveat::Errors],
        };
        let cells = repeat_score_cells(&r, None, &ops);
        assert_eq!(cells.len(), 2);
        for (c, o) in cells.iter().zip(ops) {
            let want = fmt_score(store::score::repeat_score(&r.workload_id, &r.workload_version, o).unwrap());
            assert_eq!(c, &want);
            assert!(!c.is_empty());
        }
    }

    #[test]
    fn repeat_score_cells_for_a_variant_workload_need_its_params() {
        let ops = [1.0e10, 2.0e10];
        let mut r = row(&ops);
        r.workload_id = "cpu.clock".into();
        r.workload_version = "1.0.0".into();
        r.score = store::score::RunScore::Scored {
            score: 1.0,
            repeat_scores: vec![1.0, 2.0],
            ci95_half: None,
            caveats: Vec::new(),
        };
        let params = serde_json::json!({
            "method": "hash", "hash_buffer_kib": 256, "hash_rounds": 1500, "mix_steps": 3_700_000,
            "sort_elements": 65536, "sort_rounds": 110, "chase_size_kib": 8192, "chase_hops": 2_000_000
        });
        let cells = repeat_score_cells(&r, Some(&params), &ops);
        assert_eq!(cells.len(), 2);
        assert!(cells.iter().all(|c| !c.is_empty()), "{cells:?}");
        assert_ne!(cells[0], cells[1]);
        // Without the params the selector workload has no per-repeat score.
        assert_eq!(repeat_score_cells(&r, None, &ops), vec![String::new(), String::new()]);
    }

    #[test]
    fn repeat_rate_cells_show_fps_only_for_scene_runs() {
        let ops = [1.0e6, 2.0e6];
        let params = serde_json::json!({ "width": 100, "height": 10 });
        let mut r = row(&ops);
        r.workload_id = "gpu.raster".into();
        let cells = repeat_rate_cells(&r, Some(&params), &ops);
        assert_eq!(cells.len(), 2);
        assert!(cells[0].starts_with(&fmt_rate(1.0e6, r.unit())), "{cells:?}");
        assert!(cells[0].contains("1000 FPS (wall clock)"), "{cells:?}");
        assert!(cells[1].contains("2000 FPS (wall clock)"), "{cells:?}");
        // No resolved params: the plain rate.
        let cells = repeat_rate_cells(&r, None, &ops);
        assert!(cells.iter().all(|c| !c.contains("FPS")), "{cells:?}");
        assert_eq!(cells[0], fmt_rate(1.0e6, r.unit()));
        // A non-scene workload ignores width/height params.
        r.workload_id = "cpu.heat".into();
        let cells = repeat_rate_cells(&r, Some(&params), &ops);
        assert!(cells.iter().all(|c| !c.contains("FPS")), "{cells:?}");
    }

    fn summary(hw_sources: &[&str]) -> engine::RunSummary {
        engine::RunSummary {
            status: engine::RunStatus::Completed,
            wall_ns: 1,
            iterations: 1,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: hw_sources.iter().map(|s| (*s).to_string()).collect(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    #[test]
    fn row_passed_needs_a_clean_checked_run() {
        let mut r = row(&[]);
        r.errors = Some(0);
        assert!(!row_passed(&r, None));
        assert!(!row_passed(&r, Some(&summary(&[]))), "no hardware error source ran");
        assert!(row_passed(&r, Some(&summary(&["whea"]))));
        let mut bad = row(&[]);
        bad.errors = Some(1);
        assert!(!row_passed(&bad, Some(&summary(&["whea"]))));
        let mut hw = summary(&["whea"]);
        hw.hw_errors = 1;
        assert!(!row_passed(&r, Some(&hw)));
        let mut unfinished = r.clone();
        unfinished.status = None;
        assert!(!row_passed(&unfinished, Some(&summary(&["whea"]))));
    }

    #[test]
    fn refresh_marks_only_checked_clean_runs_as_pass() {
        let db = temp_db();
        record_with(&db, "cpu.mock", engine::Pinning::None, true, &[]);
        record_with(&db, "cpu.mock", engine::Pinning::None, true, &["whea"]);
        let mut h = HistoryView::new();
        h.refresh(&db);
        let _ = std::fs::remove_file(&db);
        assert!(h.error().is_none(), "{:?}", h.error());
        let by_id = |id: i64| h.rows.iter().position(|r| r.id == id).map(|i| h.texts[i].status_tone).unwrap();
        // Ids ascend in recording order: the first run had no hardware error source, the second had WHEA.
        let mut ids: Vec<i64> = h.rows.iter().map(|r| r.id).collect();
        ids.sort_unstable();
        assert_eq!(by_id(ids[0]), StatusTone::Normal);
        assert_eq!(by_id(ids[1]), StatusTone::Pass);
    }

    #[test]
    fn plain_subject_maps_the_channel_id_to_its_plain_name() {
        let fit = analysis::thermal::ThermalFit {
            baseline_kind: analysis::thermal::BaselineKind::Idle,
            baseline_temp_c: 40.0,
            baseline_power_w: None,
            load_s: 60.0,
            peak_temp_c: 80.0,
            steady_window_s: 30.0,
            steady_temp_c: 78.0,
            steady_power_w: None,
            rise_c: 38.0,
            slope_c_per_min: None,
            steady: true,
            time_to_steady_s: None,
            c_per_w: None,
            cooldown: None,
            ambient_c: None,
            over_ambient_c: None,
        };
        let subject = store::ThermalSubject {
            label: "CPU package".into(),
            temp_channel: "amd.tctl".into(),
            power_channel: None,
            fit,
        };
        let channels = vec![telemetry::ChannelDesc {
            id: "amd.tctl".into(),
            name: "Tctl".into(),
            unit: "C".into(),
            kind: telemetry::ChannelKind::TemperatureC,
        }];
        let plain = plain_subject(&subject, &channels);
        assert_eq!(plain.temp_channel, crate::monitor::plain_name("Tctl"));
        assert_ne!(plain.temp_channel, "amd.tctl");
        // The stored subject is untouched, an unknown channel keeps its id.
        assert_eq!(subject.temp_channel, "amd.tctl");
        assert_eq!(plain_subject(&subject, &[]).temp_channel, "amd.tctl");
    }

    #[test]
    fn scored_with_caveats_shows_the_star_and_the_legend() {
        let mut r = row(&[]);
        r.score = store::score::RunScore::Scored {
            score: 12345.0,
            repeat_scores: Vec::new(),
            ci95_half: None,
            caveats: vec![store::score::Caveat::Errors],
        };
        let mut h = HistoryView::new();
        h.texts = vec![RowText::new(&r, false)];
        h.rows = vec![r];
        h.stale = false;
        let db = temp_db();
        let workloads = [("w".to_string(), "Workload".to_string())];
        let lines = crate::monitor::test_text::rendered_lines(1600.0, |ui| {
            h.ui(ui, &db, &workloads, &[("CPU", vec![0])]);
        });
        let _ = std::fs::remove_file(&db);
        assert!(lines.iter().any(|l| l.ends_with(" *")), "{lines:?}");
        assert!(lines.iter().any(|l| l == store::score::CAVEAT_LEGEND), "{lines:?}");
    }

    fn scored_with(score: f64, caveats: Vec<store::score::Caveat>) -> store::score::RunScore {
        store::score::RunScore::Scored { score, repeat_scores: vec![score], ci95_half: None, caveats }
    }

    fn unsupported(parts: &[&str]) -> store::score::RunScore {
        store::score::RunScore::NotScored(store::score::NotScored::NotSupported {
            parts: parts.iter().map(|p| p.to_string()).collect(),
        })
    }

    fn bench_row(headlines: Vec<store::score::Headline>, overall: store::score::RunScore) -> RunRow {
        let mut r = row(&[]);
        r.workload_id = "bench.gpu".into();
        r.headlines = headlines;
        r.score = overall;
        r
    }

    fn headline(name: &str, score: store::score::RunScore) -> store::score::Headline {
        let in_overall = !matches!(name, "VRAM" | "3D mixed");
        store::score::Headline { key: name.to_lowercase(), name: name.into(), in_overall, score }
    }

    #[test]
    fn the_hover_of_a_headline_outside_the_overall_score_says_so() {
        let r = bench_row(
            vec![headline("Compute", scored_with(10_120.0, Vec::new())), headline("VRAM", scored_with(10_200.0, Vec::new()))],
            scored_with(10_120.0, Vec::new()),
        );
        let (cell, hover) = score_cell(&r);
        // The cell lists only the headlines in the overall score; the hover line of the VRAM headline carries its value
        // and the suffix, the others do not.
        assert_eq!(cell, "Compute 10,120");
        let lines: Vec<&str> = hover.lines().collect();
        let vram = lines.iter().find(|l| l.starts_with("VRAM ")).expect("a VRAM line");
        assert!(vram.starts_with("VRAM 10,200 (not in the overall score): "), "{hover}");
        assert!(lines.iter().filter(|l| l.contains("not in the overall score")).count() == 1, "{hover}");
        assert!(lines.iter().any(|l| l.starts_with("Compute: ")), "{hover}");
        assert!(hover.contains("Overall: 10,120"), "{hover}");
        // A caveat makes the detail several lines: the suffix is still on the line that starts with the headline.
        let caveat = scored_with(10_200.0, vec![store::score::Caveat::Errors]);
        let r = bench_row(
            vec![headline("Compute", scored_with(10_120.0, Vec::new())), headline("VRAM", caveat)],
            scored_with(10_120.0, Vec::new()),
        );
        let (cell, hover) = score_cell(&r);
        assert_eq!(cell, "Compute 10,120");
        assert!(crate::monitor::score_parts(&r.headlines[1].score).2.contains('\n'), "the detail is multi-line");
        let lines: Vec<&str> = hover.lines().collect();
        let vram = lines.iter().find(|l| l.starts_with("VRAM ")).expect("a VRAM line");
        assert!(vram.starts_with("VRAM 10,200 * (not in the overall score): "), "{hover}");
        assert_eq!(lines.iter().filter(|l| l.contains("not in the overall score")).count(), 1, "{hover}");
        // Not supported, too.
        let r = bench_row(vec![headline("VRAM", unsupported(&["VRAM bandwidth"]))], unsupported(&["VRAM bandwidth"]));
        let (cell, hover) = score_cell(&r);
        assert_eq!(cell, "");
        assert!(hover.starts_with("VRAM n/s (not in the overall score): "), "{hover}");
        // No score at all.
        let r = bench_row(vec![headline("VRAM", store::score::RunScore::NotScored(store::score::NotScored::NoData))], unsupported(&["x"]));
        assert!(score_cell(&r).1.starts_with("VRAM — (not in the overall score): "), "{}", score_cell(&r).1);
    }

    #[test]
    fn a_benchmark_row_shows_its_headlines_and_lists_them_in_the_hover() {
        use store::score::Caveat;
        let r = bench_row(
            vec![
                headline("Compute", scored_with(10_120.0, Vec::new())),
                headline("Raster", scored_with(9_980.0, vec![Caveat::Errors])),
                headline("Ray tracing", unsupported(&["Ray tracing"])),
            ],
            unsupported(&["Ray tracing"]),
        );
        let (cell, hover) = score_cell(&r);
        assert_eq!(cell, "Compute 10,120 · Raster 9,980 * · Ray tracing n/s");
        let lines: Vec<&str> = hover.lines().collect();
        assert!(lines[0].starts_with("Compute: "), "{hover}");
        assert!(hover.contains("\nRaster: ") && hover.contains("\nRay tracing: "), "{hover}");
        // No overall score, so no Overall line.
        assert!(!hover.contains("Overall:"), "{hover}");
        let t = RowText::new(&r, false);
        assert_eq!(t.score, cell);

        let both = bench_row(
            vec![
                headline("Compute", scored_with(100.0, Vec::new())),
                headline("Memory", scored_with(400.0, Vec::new())),
            ],
            scored_with(200.0, Vec::new()),
        );
        let (cell, hover) = score_cell(&both);
        assert_eq!(cell, "Compute 100 · Memory 400");
        assert!(hover.ends_with(&format!("Overall: {}", both.score.cell())), "{hover}");
    }

    #[test]
    fn a_benchmark_row_with_every_headline_unsupported_reads_not_supported_and_is_no_pass() {
        let r = bench_row(
            vec![headline("Compute", unsupported(&["Compute"])), headline("Raster", unsupported(&["Raster"]))],
            unsupported(&["Compute", "Raster"]),
        );
        assert_eq!(score_cell(&r).0, store::score::NOT_SUPPORTED);
        let mut r = r;
        r.errors = Some(0);
        assert!(!row_passed(&r, Some(&summary(&["whea"]))), "it measured nothing");
        // The same clean run with a scored headline passes.
        r.headlines[0] = headline("Compute", scored_with(100.0, Vec::new()));
        assert!(row_passed(&r, Some(&summary(&["whea"]))));
        // A run that is not a benchmark has no headlines and keeps its score cell.
        let plain = row(&[]);
        assert_eq!(score_cell(&plain).0, plain.score.cell());
    }

    #[test]
    fn the_legend_shows_for_a_star_inside_a_benchmark_cell() {
        use store::score::Caveat;
        let r = bench_row(
            vec![
                headline("Compute", scored_with(10_120.0, vec![Caveat::Errors])),
                headline("Raster", scored_with(9_980.0, Vec::new())),
            ],
            scored_with(10_000.0, vec![Caveat::Errors]),
        );
        assert!(!RowText::new(&r, false).score.ends_with(" *"), "the star is not the last character");
        let mut h = HistoryView::new();
        h.texts = vec![RowText::new(&r, false)];
        h.rows = vec![r];
        h.stale = false;
        let db = temp_db();
        let workloads = [("bench.gpu".to_string(), "GPU".to_string())];
        let lines = crate::monitor::test_text::rendered_lines(1600.0, |ui| {
            h.ui(ui, &db, &workloads, &[("Benchmarks", vec![0])]);
        });
        let _ = std::fs::remove_file(&db);
        assert!(lines.iter().any(|l| l == store::score::CAVEAT_LEGEND), "{lines:?}");
    }

    /// The worst realistic benchmark cell: the five GPU headlines, each scored 10,120 and carrying a caveat. The VRAM
    /// and 3D mixed headlines are outside the overall score, so the list cell shows the other three.
    fn worst_bench_row() -> RunRow {
        use store::score::Caveat;
        let scored = || scored_with(10_120.0, vec![Caveat::Errors]);
        bench_row(
            vec![
                headline("Compute", scored()),
                headline("Raster", scored()),
                headline("Ray tracing", scored()),
                headline("VRAM", scored()),
                headline("3D mixed", scored()),
            ],
            scored(),
        )
    }

    /// Runs `f` for two frames on a fresh context with the installed fonts and returns the text and `elided` flag of
    /// every galley painted in the second frame.
    fn galleys(width: f32, mut f: impl FnMut(&mut egui::Ui)) -> Vec<(String, bool)> {
        fn collect(shape: &egui::Shape, out: &mut Vec<(String, bool)>) {
            match shape {
                egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.galley.elided)),
                egui::Shape::Vec(v) => v.iter().for_each(|s| collect(s, out)),
                _ => {}
            }
        }
        let ctx = egui::Context::default();
        crate::fonts::install(&ctx);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 4000.0))),
            ..Default::default()
        };
        let mut out = Vec::new();
        for _ in 0..3 {
            let pass = ctx.run_ui(input.clone(), |u| f(u));
            out.clear();
            for clipped in &pass.shapes {
                collect(&clipped.shape, &mut out);
            }
            pass.drop_without_applying_deltas();
        }
        out
    }

    #[test]
    fn the_worst_benchmark_cell_fits_the_score_and_throughput_columns() {
        let text = score_cell(&worst_bench_row()).0;
        assert_eq!(text, "Compute 10,120 * · Raster 10,120 * · Ray tracing 10,120 *");
        let ctx = egui::Context::default();
        crate::fonts::install(&ctx);
        let input = egui::RawInput::default();
        let mut measured = None;
        for _ in 0..3 {
            let pass = ctx.run_ui(input.clone(), |ui| {
                let font = egui::TextStyle::Body.resolve(ui.style());
                let galley = ui.painter().layout_no_wrap(text.clone(), font, egui::Color32::WHITE);
                measured = Some((galley.size().x, COL_SCORE + ui.spacing().item_spacing.x + COL_OPS));
            });
            pass.drop_without_applying_deltas();
        }
        let (width, budget) = measured.expect("measured");
        eprintln!("worst benchmark cell: {width} px of {budget} px");
        assert!(width <= budget, "{text:?} is {width} px wide, the Score and Throughput columns give {budget} px");
    }

    #[test]
    fn benchmark_row_score_spans_score_and_throughput() {
        let r = worst_bench_row();
        let cell = score_cell(&r).0;
        let mut h = HistoryView::new();
        h.texts = vec![RowText::new(&r, false)];
        h.rows = vec![r];
        h.stale = false;
        let db = temp_db();
        let workloads = [("bench.gpu".to_string(), "GPU".to_string())];
        let galleys = galleys(1200.0, |ui| {
            h.ui(ui, &db, &workloads, &[("Benchmarks", vec![0])]);
        });
        let _ = std::fs::remove_file(&db);
        let shown: Vec<&(String, bool)> = galleys.iter().filter(|(t, _)| t == &cell).collect();
        assert_eq!(shown.len(), 1, "{cell:?} in {galleys:?}");
        assert!(!shown[0].1, "the headline cell is cut off: {cell:?}");
        assert!(galleys.iter().all(|(t, _)| !t.contains('\u{2026}')), "{galleys:?}");
        assert!(galleys.iter().all(|(t, _)| t != "\u{2014}"), "no throughput text for a benchmark: {galleys:?}");
        assert!(galleys.iter().any(|(t, _)| t == "Throughput"), "the header is drawn: {galleys:?}");
    }

    #[test]
    fn import_section_shows_the_drop_hint() {
        let mut h = HistoryView::new();
        let db = temp_db();
        let closed = crate::monitor::test_text::rendered_lines(900.0, |ui| h.import_section(ui, &db));
        assert!(closed.iter().any(|l| l == "Import bundle"), "{closed:?}");
        assert!(!closed.iter().any(|l| l == DROP_HINT), "hint is inside the collapsed section: {closed:?}");
        let open = crate::monitor::test_text::rendered_lines(900.0, |ui| {
            // The header draws its body inside a child Ui, so its id cannot be rebuilt here: show every collapsed body.
            ui.ctx().memory_mut(|m| m.set_everything_is_visible(true));
            h.import_section(ui, &db);
        });
        assert!(open.iter().any(|l| l == DROP_HINT), "{open:?}");
    }

    /// Five repeats whose summed rate falls from 123,456,789; a benchmark's repeats also carry every part at its
    /// reference rate.
    fn falling_repeats(workload: &str) -> Vec<engine::RepeatSummary> {
        let parts: Vec<engine::PartSummary> = analysis::bench::bench_def(workload)
            .map(|def| {
                def.parts
                    .iter()
                    .map(|p| {
                        let (id, version, variant) = p.reference;
                        let row = analysis::score::reference_variant(id, version, variant).expect("a reference row");
                        engine::PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec: row.ops_per_sec }
                    })
                    .collect()
            })
            .unwrap_or_default();
        (0..5u32)
            .map(|i| engine::RepeatSummary {
                repeat: i,
                wall_ns: 10_000_000_000,
                busy_ns: 10_000_000_000,
                ops: 1,
                bytes: 0,
                ops_per_sec: 123_456_789.0 * (1.0 - 0.1 * f64::from(i)),
                iterations: 400,
                errors: 0,
                parts: parts.clone(),
                skipped_parts: Vec::new(),
            })
            .collect()
    }

    #[test]
    fn a_benchmark_row_and_detail_show_no_summed_rate_and_the_other_workloads_still_do() {
        let db = temp_db();
        let bench = record_full(&db, "bench.cpu", engine::Pinning::None, true, &["whea"], falling_repeats("bench.cpu"));
        let plain = record_full(&db, "cpu.mock", engine::Pinning::None, true, &["whea"], falling_repeats("cpu.mock"));
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.open_detail(&db, bench);
        let bench_lines = detail_lines(&h);
        let bench_detail = h.detail.take().expect("detail").1;
        h.open_detail(&db, plain);
        let plain_lines = detail_lines(&h);
        let plain_detail = h.detail.take().expect("detail").1;
        let (bench_row, plain_row) = (
            h.texts.iter().find(|t| t.id == bench).expect("row").ops.clone(),
            h.texts.iter().find(|t| t.id == plain).expect("row").ops.clone(),
        );
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
        let rates: Vec<String> = falling_repeats("cpu.mock").iter().map(|r| fmt_rate(r.ops_per_sec, "ops")).collect();
        assert_eq!(rates.len(), 5);
        // The list cell is a dash for a benchmark and the mean rate for the control.
        assert_eq!(bench_row, "\u{2014}");
        assert!(plain_row.starts_with(&fmt_rate(123_456_789.0 * 0.8, "ops")), "{plain_row}");
        // The detail has no rate anywhere: no statistics line, no column, no cell, no drift.
        for r in &rates {
            assert!(!bench_lines.iter().any(|l| l.contains(r.as_str())), "{r} in {bench_lines:?}");
        }
        assert!(!bench_lines.iter().any(|l| l == "Throughput" || l.starts_with("Mean ")), "{bench_lines:?}");
        assert_eq!(bench_detail.stats, "5 repeats");
        assert!(bench_detail.drift.is_none() && bench_detail.warnings.is_empty(), "{:?}", bench_detail.warnings);
        // What is not derived from the rate stays: the repeat table with its iterations, errors and time.
        for h in ["Repeat", "Iterations", "Errors", "Time (s)"] {
            assert!(bench_lines.iter().any(|l| l == h), "{h} in {bench_lines:?}");
        }
        // Control: the rate, its statistics and the drift are all there.
        assert!(plain_lines.iter().any(|l| l == "Throughput"), "{plain_lines:?}");
        for r in &rates {
            assert!(plain_lines.iter().any(|l| l.contains(r.as_str())), "{r} in {plain_lines:?}");
        }
        assert!(plain_detail.stats.starts_with("Mean "), "{}", plain_detail.stats);
        assert!(plain_detail.drift.is_some() || !plain_detail.warnings.is_empty());
    }

    fn detail_lines(h: &HistoryView) -> Vec<String> {
        let workloads = [("bench.cpu".to_string(), "CPU".to_string()), ("cpu.mock".to_string(), "Mock".to_string())];
        crate::monitor::test_text::rendered_lines(1600.0, |ui| {
            h.detail_ui(ui, &workloads, &mut None);
        })
    }

    #[test]
    fn a_benchmark_row_cell_is_a_dash_whatever_its_repeats_hold() {
        let mut r = bench_row(Vec::new(), store::score::RunScore::NotScored(store::score::NotScored::NoData));
        r.repeat_ops_per_sec = vec![123_456_789.0, 120_000_000.0];
        assert_eq!(ops_ci_text(&r), "\u{2014}");
        assert_eq!(RowText::new(&r, false).ops, "\u{2014}");
        r.workload_id = "cpu.mock".into();
        assert!(ops_ci_text(&r).starts_with(&fmt_rate(121_728_394.5, "ops")), "{}", ops_ci_text(&r));
    }

    fn temp_db() -> PathBuf {
        std::env::temp_dir().join(format!("stressbench-gui-{}.db", uuid::Uuid::new_v4()))
    }

    /// Records a run with an optional Finished event; returns its id.
    fn record(db: &Path, workload: &str, pinning: engine::Pinning, finish: bool) -> i64 {
        record_with(db, workload, pinning, finish, &[])
    }

    /// Like `record`, with the hardware-error sources the finished run reports.
    fn record_with(db: &Path, workload: &str, pinning: engine::Pinning, finish: bool, hw_sources: &[&str]) -> i64 {
        record_full(db, workload, pinning, finish, hw_sources, Vec::new())
    }

    /// Like `record_with`, with the repeats the finished run reports (the benchmark version for a benchmark id).
    fn record_full(
        db: &Path,
        workload: &str,
        pinning: engine::Pinning,
        finish: bool,
        hw_sources: &[&str],
        repeats: Vec<engine::RepeatSummary>,
    ) -> i64 {
        let ended = Ended { status: engine::RunStatus::Completed, errors: 0, failure: None };
        record_mode(db, workload, Mode::Bench, pinning, finish.then_some(ended), hw_sources, repeats)
    }

    /// How a recorded run ended.
    struct Ended {
        status: engine::RunStatus,
        errors: u64,
        failure: Option<workload_api::WlError>,
    }

    /// Records a run of `mode`; `ended` None leaves it unfinished.
    fn record_mode(
        db: &Path,
        workload: &str,
        mode: Mode,
        pinning: engine::Pinning,
        ended: Option<Ended>,
        hw_sources: &[&str],
        repeats: Vec<engine::RepeatSummary>,
    ) -> i64 {
        record_mode_iterations(db, workload, mode, pinning, ended, hw_sources, repeats, Vec::new())
    }

    /// Like `record_mode`, with the iterations recorded between the start and the end of the run.
    #[allow(clippy::too_many_arguments)]
    fn record_mode_iterations(
        db: &Path,
        workload: &str,
        mode: Mode,
        pinning: engine::Pinning,
        ended: Option<Ended>,
        hw_sources: &[&str],
        repeats: Vec<engine::RepeatSummary>,
        iterations: Vec<engine::IterationRecord>,
    ) -> i64 {
        let events = iterations.into_iter().map(engine::RunEvent::Iteration).collect();
        record_run_events(db, workload, mode, pinning, None, ended, hw_sources, repeats, events)
    }

    /// Like `record_mode_iterations`, with a load schedule and any events recorded between the start and the end.
    #[allow(clippy::too_many_arguments)]
    fn record_run_events(
        db: &Path,
        workload: &str,
        mode: Mode,
        pinning: engine::Pinning,
        schedule: Option<Vec<u64>>,
        ended: Option<Ended>,
        hw_sources: &[&str],
        repeats: Vec<engine::RepeatSummary>,
        events: Vec<engine::RunEvent>,
    ) -> i64 {
        use engine::{RunEvent, RunSpec, RunSummary};
        use serde_json::json;
        let mut store = Store::open(db).unwrap();
        let mut spec = RunSpec::new(workload, mode);
        spec.pinning = pinning;
        spec.load_schedule = schedule.map(|idle_ms| engine::LoadSchedule { load_ms: 250, idle_ms });
        let core = |id: u32, a: u8| json!({"id": id, "lps": [{"group": 0, "number": a}]});
        let system = serde_json::from_value(json!({"topology": {"cores": [core(0, 0), core(1, 1)]}})).unwrap();
        let descriptor = workload_api::Descriptor {
            id: workload.into(),
            version: analysis::bench::bench_def(workload).map_or("1", |d| d.version).into(),
            class: workload_api::WorkloadClass::Cpu,
            name: "mock".into(),
            description: "mock".into(),
            stresses: Vec::new(),
            params_schema: json!({"type": "object"}),
            default_params: json!({}),
            ops_unit: "ops".into(),
            requirements: workload_api::Requirements::default(),
            contract_version: workload_api::CONTRACT_VERSION,
        };
        let mut rec = store.recorder();
        let id = rec
            .record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec,
                descriptor,
                resolved_params: json!({}),
                threads: 1,
                channels: Vec::new(),
                system,
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        for ev in &events {
            rec.record(ev).unwrap();
        }
        if let Some(e) = ended {
            rec.record(&RunEvent::Finished(RunSummary {
                status: e.status,
                wall_ns: 1,
                iterations: 1,
                errors: e.errors,
                repeats,
                failure: e.failure,
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: hw_sources.iter().map(|s| (*s).to_string()).collect(),
                abort: None,
                abandoned_workers: 0,
            }))
            .unwrap();
        }
        rec.finish().unwrap();
        id
    }

    #[test]
    fn load_detail_core_map_cases() {
        let db = temp_db();
        let interrupted = record(&db, "cpu.mock", engine::Pinning::CoreCycle, false);
        let non_cpu = record(&db, "mem.mock", engine::Pinning::CoreCycle, true);
        let unpinned = record(&db, "cpu.mock", engine::Pinning::None, true);
        let (a, b, c) = (load_detail(&db, interrupted), load_detail(&db, non_cpu), load_detail(&db, unpinned));
        let _ = std::fs::remove_file(&db);
        let a = a.unwrap();
        let m = a.core_map.expect("interrupted cycle run has a map");
        assert_eq!(m.suspect_cores.len(), 1);
        let b = b.unwrap();
        assert!(b.core_map.is_none() && b.core_hint.is_none());
        let c = c.unwrap();
        assert!(c.core_map.is_none());
        assert_eq!(c.core_hint.as_deref(), Some("No core map"));
    }

    #[test]
    fn load_detail_link_health_cases() {
        use engine::{RunEvent, RunSpec};
        use serde_json::json;
        let db = temp_db();
        let gpu = {
            let mut store = Store::open(&db).unwrap();
            let descriptor = workload_api::Descriptor {
                id: "gpu.fp32".into(),
                version: "1".into(),
                class: workload_api::WorkloadClass::Gpu,
                name: "mock".into(),
                description: "mock".into(),
                stresses: Vec::new(),
                params_schema: json!({"type": "object"}),
                default_params: json!({}),
                ops_unit: "ops".into(),
                requirements: workload_api::Requirements::default(),
                contract_version: workload_api::CONTRACT_VERSION,
            };
            let mut rec = store.recorder();
            let id = rec
                .record(&RunEvent::Started {
                    run_id: uuid::Uuid::new_v4(),
                    started_at: chrono::Utc::now(),
                    spec: RunSpec::new("gpu.fp32", Mode::Bench),
                    descriptor,
                    resolved_params: json!({}),
                    threads: 1,
                    channels: Vec::new(),
                    system: engine::SystemInfo::default(),
                    affinity: Vec::new(),
                    cycle: Vec::new(),
                })
                .unwrap()
                .unwrap();
            let dev = telemetry::TelemetryDevice {
                provider: "nvml".into(),
                channel_prefix: "nvml.gpu0_".into(),
                name: "RTX".into(),
                pci_bus_id: Some("00000000:01:00.0".into()),
                pcie: Some(telemetry::PcieCaps {
                    max_gen: Some(5),
                    max_width: Some(16),
                    device_max_gen: Some(5),
                    device_max_width: Some(16),
                }),
            };
            rec.record(&RunEvent::TelemetryDevices { t_ns: 0, devices: vec![dev] }).unwrap();
            rec.record(&RunEvent::WorkloadInfo {
                repeat: 0,
                worker: 0,
                t_ns: 1,
                info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:01:00.0", "luid": null}),
            })
            .unwrap();
            let readings = [("nvml.gpu0_pcie_gen", 3.0), ("nvml.gpu0_pcie_width", 16.0)]
                .iter()
                .map(|(c, v)| telemetry::Reading { channel: (*c).into(), value: *v })
                .collect();
            rec.record(&RunEvent::Telemetry { t_ns: 2, readings }).unwrap();
            // Interrupted on purpose: link health must not depend on a summary.
            rec.finish().unwrap();
            id
        };
        let cpu = record(&db, "cpu.mock", engine::Pinning::None, true);
        let (g, c) = (load_detail(&db, gpu), load_detail(&db, cpu));
        let _ = std::fs::remove_file(&db);
        let g = g.unwrap();
        let (line, _) = g.link.as_ref().expect("a GPU run has a link line");
        assert!(line.contains("Gen3 x16 under load"), "{line}");
        assert!(g.warnings.iter().any(|w| w.contains("below the slot's capability")), "{:?}", g.warnings);
        assert!(c.unwrap().link.is_none());
    }

    #[test]
    fn link_lines_hover_holds_the_throughput_lines_and_notes() {
        use store::{LinkCaps, LinkHealth, LinkSubject, LinkThroughput, LinkVerdict};
        let mut h = LinkHealth {
            subject: LinkSubject::Gpu { name: "RTX".into() },
            loaded_gen: Some(4),
            loaded_width: Some(16),
            caps: LinkCaps {
                slot_max_gen: Some(3),
                slot_max_width: Some(16),
                device_max_gen: Some(4),
                device_max_width: Some(16),
            },
            verdict: LinkVerdict::AtCapability,
            slot_limited: true,
            throughput: vec![LinkThroughput { name: "h2d".into(), gbs: 20.0, theoretical_gbs: Some(31.5), pct: Some(63.5) }],
            not_recorded_reason: None,
            drives: Vec::new(),
        };
        let (line, hover) = link_lines(&h);
        assert_eq!(line, h.summary_line());
        let mut want = h.throughput_lines();
        want.extend(h.notes());
        assert_eq!(want.len(), 2, "{want:?}");
        assert_eq!(hover, want.join("\n"));
        assert!(!hover.contains(&line));
        h.throughput.clear();
        h.slot_limited = false;
        assert_eq!(link_lines(&h).1, "");
    }

    fn subject(label: &str, steady: bool, slope: Option<f64>, time_to_steady_s: Option<f64>) -> store::ThermalSubject {
        let fit = analysis::thermal::ThermalFit {
            baseline_kind: analysis::thermal::BaselineKind::Idle,
            baseline_temp_c: 40.4,
            baseline_power_w: None,
            load_s: 300.0,
            peak_temp_c: 82.2,
            steady_window_s: 60.0,
            steady_temp_c: 78.6,
            steady_power_w: None,
            rise_c: 38.0,
            slope_c_per_min: slope,
            steady,
            time_to_steady_s,
            c_per_w: None,
            cooldown: None,
            ambient_c: None,
            over_ambient_c: None,
        };
        store::ThermalSubject { label: label.into(), temp_channel: "amd.tctl".into(), power_channel: None, fit }
    }

    #[test]
    fn thermal_short_names_the_sensor_and_the_steadiness() {
        let cpu = |steady, slope, tts| thermal_short(&subject("CPU package", steady, slope, tts), true);
        assert_eq!(cpu(true, Some(0.0), Some(95.0)), "CPU temperature: 40 \u{2192} 79 \u{b0}C, peak 82 \u{b0}C, steady after 95 s");
        assert!(cpu(true, Some(0.0), Some(119.4)).ends_with(", steady after 119 s"));
        // The same format as the hover text (the store's summary line).
        assert!(cpu(true, Some(0.0), Some(150.0)).ends_with(", steady after 2m30s"), "{}", cpu(true, Some(0.0), Some(150.0)));
        assert!(cpu(true, Some(0.0), Some(180.0)).ends_with(", steady after 3m00s"), "{}", cpu(true, Some(0.0), Some(180.0)));
        assert!(cpu(true, Some(0.0), Some(200.0)).ends_with(", steady after 3m20s"), "{}", cpu(true, Some(0.0), Some(200.0)));
        assert!(cpu(true, Some(0.0), None).ends_with(", steady"));
        assert!(cpu(false, Some(1.5), None).ends_with(", NOT steady"));
        assert!(cpu(false, None, None).ends_with(", steadiness unknown"));
        assert!(cpu(true, None, Some(30.0)).ends_with(", steadiness unknown"), "unknown slope wins");
        let gpu = subject("GPU RTX 4090", true, Some(0.0), None);
        assert!(thermal_short(&gpu, true).starts_with("GPU temperature: "));
        assert!(thermal_short(&gpu, false).starts_with("GPU RTX 4090: "));
        assert!(thermal_short(&subject("GPU", true, Some(0.0), None), true).starts_with("GPU temperature: "));
        assert!(thermal_short(&subject("Memory", true, Some(0.0), None), true).starts_with("Memory: "));
        let idle = thermal_short(&subject("CPU package", true, Some(0.0), None), true);
        assert!(!idle.contains("at load start"), "{idle}");
        let mut warm = subject("CPU package", true, Some(0.0), None);
        warm.fit.baseline_kind = analysis::thermal::BaselineKind::LoadStart;
        assert_eq!(
            thermal_short(&warm, true),
            "CPU temperature: 40 \u{b0}C at load start \u{2192} 79 \u{b0}C, peak 82 \u{b0}C, steady"
        );
    }

    /// Runs `f` for one headless frame.
    fn frame(mut f: impl FnMut(&mut egui::Ui)) {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(960.0, 600.0))),
            ..Default::default()
        };
        ctx.run_ui(input, &mut f).drop_without_applying_deltas();
    }

    #[test]
    fn filter_section_renders_when_a_filter_is_on() {
        let mut h = HistoryView::new();
        h.mode = Some(Mode::Bench);
        frame(|ui| {
            h.filter_row(ui, &[], &[]);
        });
        assert_eq!(h.active_filters(), 1);
    }

    #[test]
    fn an_out_of_date_limit_reloads_once_the_edit_is_over() {
        let mut h = HistoryView::new();
        h.limit = 50;
        let mut refresh = false;
        frame(|ui| refresh = h.filter_row(ui, &[], &[]));
        assert!(refresh, "the listed limit is out of date and nothing is being edited");
        h.listed_limit = h.limit;
        frame(|ui| refresh = h.filter_row(ui, &[], &[]));
        assert!(!refresh);
    }

    #[test]
    fn toggle_all_cycles_none_all_none_and_reports_the_partial_state() {
        let mut h = HistoryView::new();
        let rows: Vec<RunRow> = (1..=3)
            .map(|id| {
                let mut r = row(&[]);
                r.id = id;
                r
            })
            .collect();
        h.texts = rows.iter().map(|r| RowText::new(r, false)).collect();
        h.rows = rows;
        assert!(!h.all_checked() && !h.some_checked());
        h.toggle_all();
        assert!(h.all_checked() && !h.some_checked());
        assert_eq!(h.checked().len(), 3);
        h.toggle_all();
        assert!(h.checked().is_empty() && !h.all_checked());
        h.set_checked(2, true);
        assert!(!h.all_checked() && h.some_checked(), "one of three ticked is the indeterminate state");
        h.toggle_all();
        assert!(h.all_checked(), "a partial selection is completed, not cleared");
        // No rows: nothing to tick, never "all".
        let mut empty = HistoryView::new();
        empty.toggle_all();
        assert!(!empty.all_checked() && empty.checked().is_empty());
    }

    #[test]
    fn active_filters_count_mode_and_last() {
        let mut h = HistoryView::new();
        assert_eq!(h.active_filters(), 0);
        h.mode = Some(Mode::Bench);
        assert_eq!(h.active_filters(), 1);
        h.limit = 50;
        assert_eq!(h.active_filters(), 2);
        h.mode = None;
        h.limit = DEFAULT_LIMIT;
        assert_eq!(h.active_filters(), 0);
    }

    #[test]
    fn open_compare_and_show_list_switch_pages() {
        let mut h = HistoryView::new();
        assert_eq!(h.page(), HistoryPage::List);
        h.open_compare(vec![1, 2]);
        assert_eq!(h.page(), HistoryPage::Compare);
        h.show_list();
        assert_eq!(h.page(), HistoryPage::List);
        // A drop or paste import returns to the list, where its result lines are, even when it is refused.
        h.open_compare(vec![1]);
        h.set_import_blocked(true);
        h.import_paths(Path::new("none.db"), &[PathBuf::from("x.sbrun")]);
        assert_eq!(h.page(), HistoryPage::List);
    }

    const BACK: &str = "\u{2190} Back";

    fn page_workloads() -> Vec<(String, String)> {
        vec![("cpu.mock".to_string(), "Mock".to_string()), ("bench.cpu".to_string(), "CPU".to_string())]
    }

    /// One frame of `h.ui` on `ctx` with `events`: every painted galley text with the centre of its galley.
    fn page_frame(
        ctx: &egui::Context,
        h: &mut HistoryView,
        db: &Path,
        events: Vec<egui::Event>,
    ) -> Vec<(String, egui::Pos2)> {
        fn collect(shape: &egui::Shape, out: &mut Vec<(String, egui::Pos2)>) {
            match shape {
                egui::Shape::Text(t) => {
                    out.push((t.galley.text().to_string(), t.pos + t.galley.rect.center().to_vec2()));
                }
                egui::Shape::Vec(v) => v.iter().for_each(|s| collect(s, out)),
                _ => {}
            }
        }
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 2000.0))),
            events,
            ..Default::default()
        };
        let workloads = page_workloads();
        let out = ctx.run_ui(input, |ui| h.ui(ui, db, &workloads, &[]));
        let mut texts = Vec::new();
        for c in &out.shapes {
            collect(&c.shape, &mut texts);
        }
        out.drop_without_applying_deltas();
        texts
    }

    /// The text lines the page paints once it has settled (two frames).
    fn page_lines(h: &mut HistoryView, db: &Path) -> Vec<String> {
        let ctx = egui::Context::default();
        page_frame(&ctx, h, db, Vec::new());
        page_frame(&ctx, h, db, Vec::new()).into_iter().map(|(t, _)| t).collect()
    }

    fn has(lines: &[String], text: &str) -> bool {
        lines.iter().any(|l| l == text)
    }

    fn completed() -> Option<Ended> {
        Some(Ended { status: engine::RunStatus::Completed, errors: 0, failure: None })
    }

    #[test]
    fn a_stress_run_opens_on_its_own_page_with_back() {
        let db = temp_db();
        let id = record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, completed(), &["whea"], Vec::new());
        let mut h = HistoryView::new();
        h.refresh(&db);
        assert_eq!(h.page(), HistoryPage::List);
        h.open_detail(&db, id);
        assert_eq!((h.page(), h.detail_id()), (HistoryPage::Detail, Some(id)));
        let lines = page_lines(&mut h, &db);
        assert_eq!(h.page(), HistoryPage::Detail, "drawing the page does not leave it");
        assert!(has(&lines, BACK), "{lines:?}");
        let header = lines.iter().find(|l| l.starts_with(&format!("Run #{id} "))).expect("the run header");
        assert!(header.contains("Mock") && header.contains("Stress") && header.ends_with("Completed"), "{header}");
        assert!(has(&lines, "Errors: 0"), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Hardware errors:")), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("No repeats recorded")), "{lines:?}");
        let (value, reason, _) = crate::monitor::score_parts(&h.detail.as_ref().expect("detail").1.score);
        assert!(has(&lines, &value), "the score line {value:?}: {lines:?}");
        assert!(reason.is_none_or(|r| has(&lines, &r)), "the score note: {lines:?}");
        // The list is not drawn under the detail.
        for list_only in ["Started", "Status", "Throughput", "Label", "Compare (0)"] {
            assert!(!has(&lines, list_only), "{list_only} in {lines:?}");
        }
        // Back returns to the list, which is drawn again with the run still marked as the open one.
        h.show_list();
        assert_eq!((h.page(), h.detail_id()), (HistoryPage::List, Some(id)));
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, "Started") && has(&lines, "Compare (0)"), "{lines:?}");
        assert!(!has(&lines, BACK) && !has(&lines, "Errors: 0"), "{lines:?}");
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_benchmark_run_opens_on_its_own_page_with_its_headlines() {
        let db = temp_db();
        let repeats = falling_repeats("bench.cpu");
        let id = record_mode(&db, "bench.cpu", Mode::Bench, engine::Pinning::None, completed(), &["whea"], repeats);
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.open_detail(&db, id);
        assert_eq!(h.page(), HistoryPage::Detail);
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, BACK) && has(&lines, "Errors: 0"), "{lines:?}");
        let (heads, _) = h.detail.as_ref().and_then(|(_, d)| d.bench.clone()).expect("a benchmark result");
        assert!(!heads.is_empty());
        for head in &heads {
            assert!(lines.iter().any(|l| l.starts_with(&head.name)), "{} in {lines:?}", head.name);
        }
        assert!(lines.iter().any(|l| l.starts_with(&format!("Run #{id} "))), "{lines:?}");
        assert!(!has(&lines, "Started"), "{lines:?}");
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_failed_run_shows_its_failure_and_error_count_on_its_page() {
        let db = temp_db();
        let ended = Ended {
            status: engine::RunStatus::Failed,
            errors: 3,
            failure: Some(workload_api::WlError::new(workload_api::ErrorKind::Resource, "no buffer for the test")),
        };
        let id = record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, Some(ended), &[], Vec::new());
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, "no buffer for the test"), "{lines:?}");
        assert!(has(&lines, "Errors: 3"), "{lines:?}");
        let header = lines.iter().find(|l| l.starts_with(&format!("Run #{id} "))).expect("the run header");
        assert!(header.ends_with("Failed"), "{header}");
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn an_unfinished_run_has_no_errors_line() {
        let db = temp_db();
        let id = record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, None, &[], Vec::new());
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, BACK), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Errors:")), "{lines:?}");
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_click_on_the_run_id_or_the_workload_opens_the_detail_page() {
        let db = temp_db();
        let rec = || record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, completed(), &["whea"], Vec::new());
        let (first, second) = (rec(), rec());
        for (target, expect) in [(second.to_string(), second), ("Mock".to_string(), second)] {
            let mut h = HistoryView::new();
            let ctx = egui::Context::default();
            page_frame(&ctx, &mut h, &db, Vec::new());
            let texts = page_frame(&ctx, &mut h, &db, Vec::new());
            assert_eq!(h.page(), HistoryPage::List);
            // The newest run is the first row: its cell is the first galley with this text.
            let pos = texts.iter().find(|(t, _)| *t == target).map(|(_, p)| *p).expect("the cell is painted");
            let press = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            page_frame(&ctx, &mut h, &db, vec![egui::Event::PointerMoved(pos)]);
            page_frame(&ctx, &mut h, &db, vec![press(true)]);
            page_frame(&ctx, &mut h, &db, vec![press(false)]);
            assert_eq!((h.page(), h.detail_id()), (HistoryPage::Detail, Some(expect)), "click on {target}");
            let lines: Vec<String> = page_frame(&ctx, &mut h, &db, Vec::new()).into_iter().map(|(t, _)| t).collect();
            assert!(has(&lines, BACK), "{lines:?}");
            assert_ne!(first, second);
            assert!(h.wait_results(Duration::from_secs(10)));
        }
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn the_back_button_returns_to_the_list() {
        let db = temp_db();
        let id = record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, completed(), &["whea"], Vec::new());
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.open_detail(&db, id);
        let ctx = egui::Context::default();
        page_frame(&ctx, &mut h, &db, Vec::new());
        let texts = page_frame(&ctx, &mut h, &db, Vec::new());
        let pos = texts.iter().find(|(t, _)| t == BACK).map(|(_, p)| *p).expect("the Back button");
        let press = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        page_frame(&ctx, &mut h, &db, vec![egui::Event::PointerMoved(pos)]);
        page_frame(&ctx, &mut h, &db, vec![press(true)]);
        let after = page_frame(&ctx, &mut h, &db, vec![press(false)]);
        assert_eq!(h.page(), HistoryPage::List);
        assert!(after.iter().any(|(t, _)| t == "Started"), "the list is drawn in the same frame");
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_detail_page_without_a_detail_falls_back_to_the_list() {
        let db = temp_db();
        record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, completed(), &["whea"], Vec::new());
        let mut h = HistoryView::new();
        h.page = HistoryPage::Detail;
        let lines = page_lines(&mut h, &db);
        assert_eq!(h.page(), HistoryPage::List);
        assert!(has(&lines, "Started") && !has(&lines, BACK), "{lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn an_export_result_shows_on_the_detail_page() {
        let db = temp_db();
        let id = record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, completed(), &["whea"], Vec::new());
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        h.export_result = Some(Err("disk full".to_string()));
        h.bundle_result = Some(Err("no folder".to_string()));
        let lines = page_lines(&mut h, &db);
        assert!(lines.iter().any(|l| l.contains("disk full")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("no folder")), "{lines:?}");
        // A bundle saved from the detail's Export menu lands in the bundles folder and is reported there too.
        let dir = std::env::temp_dir().join(format!("stressbench-bundles-{}", uuid::Uuid::new_v4()));
        h.set_bundles_dir(dir.clone());
        h.handle_export(&db, Some(export::ExportAction::SaveBundle));
        assert!(matches!(h.bundle_result(), Some(Ok(_))), "{:?}", h.bundle_result());
        let lines = page_lines(&mut h, &db);
        assert!(!lines.iter().any(|l| l.contains("no folder")), "{lines:?}");
        assert_eq!(h.page(), HistoryPage::Detail);
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_failed_import_leaves_the_list_fresh() {
        let mut h = HistoryView::new();
        h.stale = false;
        h.import_paths(Path::new("nonexistent-dir/none.db"), &[PathBuf::from("x.txt")]);
        assert!(h.wait_import(Duration::from_secs(10)));
        assert!(h.import_results()[0].is_err());
        assert!(!h.is_stale(), "a failed import changes nothing");
        h.mark_stale();
        assert!(h.is_stale());
    }

    #[test]
    fn import_returns_before_the_worker_finishes() {
        let mut h = HistoryView::new();
        h.import_delay = Duration::from_secs(2);
        let db = Path::new("nonexistent-dir/none.db");
        let t0 = std::time::Instant::now();
        h.import_paths(db, &[PathBuf::from("x.txt")]);
        assert!(t0.elapsed() < Duration::from_millis(500), "import_paths took {:?}", t0.elapsed());
        assert!(h.is_importing());
        assert!(h.import_results().is_empty());
        assert!(!h.poll_import(), "the worker is still sleeping");
        // A second request is refused at once; the running import keeps going.
        h.import_paths(db, &[PathBuf::from("y.txt")]);
        assert_eq!(h.import_refusal(), Some("An import is already running."));
        assert!(h.is_importing());
        assert!(h.wait_import(Duration::from_secs(10)));
        assert!(!h.is_importing());
        assert_eq!(h.import_refusal(), None);
        assert_eq!(h.import_results().len(), 1, "only the first import's outcome");
        assert!(h.import_results()[0].as_ref().unwrap_err().contains("x.txt"));
        // Nothing is pending after a refusal for a run either: wait_import returns at once.
        h.set_import_blocked(true);
        h.import_paths(db, &[PathBuf::from("x.txt")]);
        assert_eq!(h.import_results(), [Err(IMPORT_BLOCKED.to_string())]);
        assert!(!h.is_importing());
        let t0 = std::time::Instant::now();
        assert!(h.wait_import(Duration::from_secs(10)));
        assert!(t0.elapsed() < Duration::from_millis(500));
    }

    #[test]
    fn a_lone_pasted_success_clears_the_box_but_a_dropped_one_does_not() {
        let mut h = HistoryView::new();
        h.import_path = "x.sbrun".into();
        h.import_job = Some(std::thread::spawn(|| vec![Ok("x: imported 1 run as #1".to_string())]));
        h.import_from_box = true;
        assert!(h.wait_import(Duration::from_secs(10)));
        assert!(h.import_path.is_empty());
        assert!(h.is_stale());
        h.import_path = "x.sbrun".into();
        h.import_job = Some(std::thread::spawn(|| vec![Ok("x: imported 1 run as #2".to_string())]));
        h.import_from_box = false;
        assert!(h.wait_import(Duration::from_secs(10)));
        assert_eq!(h.import_path, "x.sbrun");
    }

    /// Iterations of repeats 0 and 1 (worker 0) with `result.*` extras scaled by `base`, plus a non-result metric.
    fn result_iterations(base: f64) -> Vec<engine::IterationRecord> {
        let m = |name: &str, value: f64, unit: &str| workload_api::Metric {
            name: name.into(),
            unit: unit.into(),
            value,
        };
        (0..2u32)
            .map(|repeat| engine::IterationRecord {
                repeat,
                worker: 0,
                index: 0,
                t_start_ns: 0,
                duration_ns: 1,
                ops: 1,
                bytes: 0,
                extra: vec![
                    m("result.plateau_mibs", base + f64::from(repeat), "MiB/s"),
                    m("result.cliff_pct", 12.5, "%"),
                    m("large_pages", 1.0, ""),
                ],
                lp: None,
            })
            .collect()
    }

    fn record_with_results(db: &Path, base: f64) -> i64 {
        let ended = Some(Ended { status: engine::RunStatus::Completed, errors: 0, failure: None });
        let it = result_iterations(base);
        record_mode_iterations(db, "cpu.mock", Mode::Stress, engine::Pinning::None, ended, &[], Vec::new(), it)
    }

    #[test]
    fn run_detail_shows_result_values_per_repeat() {
        let db = temp_db();
        let id = record_with_results(&db, 3000.0);
        // load_detail is synchronous and never reads the results.
        assert!(load_detail(&db, id).unwrap().results.is_empty());
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        assert!(h.wait_results(Duration::from_secs(10)));
        assert!(!h.is_loading_results());
        let expected = Store::open(&db).unwrap().run_results(id).unwrap();
        assert_eq!(expected.len(), 2);
        let d = &h.detail.as_ref().expect("detail").1;
        assert_eq!(d.results, expected);
        let lines = detail_lines(&h);
        assert!(has(&lines, "Results"), "{lines:?}");
        for rep in &expected {
            assert!(has(&lines, &rep.heading()), "{lines:?}");
            for l in rep.lines() {
                assert!(has(&lines, &l), "{l} in {lines:?}");
            }
        }
        assert!(has(&lines, "Repeat 1") && has(&lines, "Repeat 2"), "{lines:?}");
        assert!(has(&lines, "plateau_mibs = 3000.00 MiB/s"), "{lines:?}");
        assert!(has(&lines, "cliff_pct = 12.50 %"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("large_pages")), "{lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn run_detail_without_results_shows_no_results_heading() {
        let db = temp_db();
        let id = record_mode(&db, "cpu.mock", Mode::Stress, engine::Pinning::None, completed(), &[], Vec::new());
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        assert!(h.wait_results(Duration::from_secs(10)));
        let d = &h.detail.as_ref().expect("detail").1;
        assert!(d.results.is_empty());
        assert!(!d.warnings.iter().any(|w| w.starts_with("Results unavailable")), "{:?}", d.warnings);
        let lines = detail_lines(&h);
        assert!(!has(&lines, "Results"), "{lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    /// Events of a scheduled run (idles 2 ms, 20 ms): one worker with two `idle_before` marks and a verify failure in
    /// the window of the second (k = 1, 20 ms).
    fn idle_events() -> Vec<engine::RunEvent> {
        const MS: u64 = 1_000_000;
        let it = |index: u64, t_ms: u64, idle: Option<f64>| {
            engine::RunEvent::Iteration(engine::IterationRecord {
                repeat: 0,
                worker: 0,
                index,
                t_start_ns: t_ms * MS,
                duration_ns: 1,
                ops: 1,
                bytes: 0,
                extra: idle
                    .map(|v| workload_api::Metric { name: "idle_before".into(), unit: "ms".into(), value: v })
                    .into_iter()
                    .collect(),
                lp: None,
            })
        };
        vec![
            it(0, 10, None),
            it(1, 100, Some(45.0)),
            it(2, 200, Some(61.0)),
            engine::RunEvent::VerifyFailed {
                repeat: 0,
                worker: 0,
                index: 2,
                t_ns: 210 * MS,
                errors: 2,
                detail: "2 mismatches (load window after 61 ms idle)".into(),
                lp: None,
            },
        ]
    }

    fn record_scheduled(db: &Path, schedule: Option<Vec<u64>>) -> i64 {
        let ended = Some(Ended { status: engine::RunStatus::CompletedWithErrors, errors: 2, failure: None });
        let events = idle_events();
        record_run_events(db, "cpu.mock", Mode::Stress, engine::Pinning::None, schedule, ended, &[], Vec::new(), events)
    }

    #[test]
    fn run_detail_shows_failures_by_preceding_idle_of_a_scheduled_run() {
        let db = temp_db();
        let id = record_scheduled(&db, Some(vec![2, 20]));
        // load_detail is synchronous and never reads the iterations.
        assert!(load_detail(&db, id).unwrap().idle_failures.is_none());
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        assert!(h.wait_results(Duration::from_secs(10)));
        let expected = Store::open(&db).unwrap().idle_failures(id).unwrap().expect("section");
        assert_eq!(h.detail.as_ref().expect("detail").1.idle_failures.as_ref(), Some(&expected));
        let lines = detail_lines(&h);
        assert!(has(&lines, store::IdleFailures::HEADING), "{lines:?}");
        assert!(has(&lines, "after 2 ms idle: no failures in 1 load window"), "{lines:?}");
        assert!(has(&lines, "after 20 ms idle: 1 failure in 1 load window (1 verify)"), "{lines:?}");
        let h_at = lines.iter().position(|l| l == store::IdleFailures::HEADING).unwrap();
        assert!(h_at + 2 < lines.len() && lines[h_at + 1].starts_with("after 2 ms idle"), "{lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn run_detail_without_a_schedule_shows_no_idle_failures() {
        let db = temp_db();
        let id = record_scheduled(&db, None);
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        assert!(h.wait_results(Duration::from_secs(10)));
        let d = &h.detail.as_ref().expect("detail").1;
        assert!(d.idle_failures.is_none());
        assert!(!d.warnings.iter().any(|w| w.starts_with("Results unavailable")), "{:?}", d.warnings);
        let lines = detail_lines(&h);
        assert!(!has(&lines, store::IdleFailures::HEADING), "{lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn stale_results_job_is_ignored() {
        let db = temp_db();
        let a = record_with_results(&db, 1000.0);
        let b = record_with_results(&db, 2000.0);
        let mut h = HistoryView::new();
        h.open_detail(&db, a);
        h.open_detail(&db, b);
        assert!(h.wait_results(Duration::from_secs(10)));
        let expected_b = Store::open(&db).unwrap().run_results(b).unwrap();
        let (did, d) = h.detail.as_ref().expect("detail");
        assert_eq!(*did, b);
        assert_eq!(d.results, expected_b);
        assert_eq!(d.results[0].values[0].value, 2000.0);
        // A finished job of another run is taken and reported, but changes nothing.
        h.results_job = Some((a, std::thread::spawn(|| Ok(DetailExtras::default()))));
        assert!(h.wait_results(Duration::from_secs(10)));
        assert!(!h.is_loading_results());
        assert_eq!(h.detail.as_ref().expect("detail").1.results, expected_b);
        // A failed read of the open run is a warning, not a panic.
        h.results_job = Some((b, std::thread::spawn(|| Err("boom".to_string()))));
        assert!(h.wait_results(Duration::from_secs(10)));
        let d = &h.detail.as_ref().expect("detail").1;
        assert!(d.warnings.iter().any(|w| w == "Results unavailable: boom"), "{:?}", d.warnings);
        assert_eq!(d.results, expected_b);
        let _ = std::fs::remove_file(&db);
    }

    // ---- headline figures ----

    /// Records a finished stress run of `workload` whose AMD and NVML sensors read constant values every 500 ms from
    /// 0 to 8 s (CPU clock 4500 MHz, Tctl 70 C, package power 95 W, GPU power 300 W) around work from 1 s to 7 s, with
    /// two repeats of 1.0 and 1.2 Gop/s.
    fn record_figure_run(db: &Path, workload: &str) -> i64 {
        use engine::{RunEvent, RunSpec};
        use telemetry::{ChannelDesc, ChannelKind, Reading};
        const MS: u64 = 1_000_000;
        let ids = [
            ("amd.core0_active_clock", 4500.0),
            ("amd.core1_active_clock", 4500.0),
            ("amd.tctl", 70.0),
            ("amd.package_power", 95.0),
            ("nvml.gpu0_power", 300.0),
        ];
        let mut store = Store::open(db).unwrap();
        let descriptor = workload_api::Descriptor {
            id: workload.into(),
            version: "1".into(),
            class: workload_api::WorkloadClass::Cpu,
            name: "mock".into(),
            description: "mock".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "ops".into(),
            requirements: workload_api::Requirements::default(),
            contract_version: workload_api::CONTRACT_VERSION,
        };
        let mut rec = store.recorder();
        let id = rec
            .record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec: RunSpec::new(workload, Mode::Stress),
                descriptor,
                resolved_params: serde_json::json!({}),
                threads: 1,
                channels: ids
                    .iter()
                    .map(|(id, _)| ChannelDesc {
                        id: (*id).into(),
                        name: (*id).into(),
                        unit: "u".into(),
                        kind: ChannelKind::Other,
                    })
                    .collect(),
                system: Default::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        for i in 0..60u64 {
            let it = engine::IterationRecord {
                repeat: 0,
                worker: 0,
                index: i,
                t_start_ns: (1_000 + i * 100) * MS,
                duration_ns: 100 * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: None,
            };
            rec.record(&RunEvent::Iteration(it)).unwrap();
        }
        for k in 0..=16u64 {
            let readings = ids.iter().map(|(c, v)| Reading { channel: (*c).into(), value: *v }).collect();
            rec.record(&RunEvent::Telemetry { t_ns: k * 500 * MS, readings }).unwrap();
        }
        let repeats = [1.0e9, 1.2e9]
            .iter()
            .enumerate()
            .map(|(i, &ops_per_sec)| engine::RepeatSummary {
                repeat: i as u32,
                wall_ns: 3_000_000_000,
                busy_ns: 3_000_000_000,
                ops: 0,
                bytes: 0,
                ops_per_sec,
                iterations: 30,
                errors: 0,
                parts: Vec::new(),
                skipped_parts: Vec::new(),
            })
            .collect();
        rec.record(&RunEvent::Finished(engine::RunSummary {
            status: engine::RunStatus::Completed,
            wall_ns: 8_000_000_000,
            iterations: 60,
            errors: 0,
            repeats,
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        id
    }

    /// The text of the tile with this caption (everything after its first line).
    fn figure_tile_text<'a>(lines: &'a [String], caption: &str) -> Option<&'a str> {
        lines.iter().find_map(|l| l.strip_prefix(&format!("{caption}\n")))
    }

    #[test]
    fn a_stored_run_shows_its_figures_and_the_sensor_ones_load_after_the_throughput() {
        use crate::figures::{FigureKind::*, format_value};
        let db = temp_db();
        let id = record_figure_run(&db, "cpu.memory");
        let loaded = load_detail(&db, id).unwrap();
        assert!(loaded.figure_values.is_none(), "the worker has not reported");
        assert_eq!(loaded.mean_ops, Some(1.1e9));
        let text = loaded.throughput_text.as_deref();
        assert!(text.is_some_and(|t| t.contains('\u{b1}')), "{text:?}");
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        // Before the worker reports: the throughput is there at once, the sensor figures read "...".
        let lines = detail_lines(&h);
        let mean = figure_tile_text(&lines, "Throughput (mean)").unwrap_or_else(|| panic!("{lines:?}"));
        assert_eq!(mean, loaded.throughput_text.as_deref().unwrap(), "{lines:?}");
        for c in ["CPU active clock (avg)", "CPU temperature (peak)", "CPU package power (avg)"] {
            assert_eq!(figure_tile_text(&lines, c), Some("\u{2026}"), "{c}: {lines:?}");
        }
        assert!(!lines.iter().any(|l| l.contains("not available")), "{lines:?}");
        // The "Mean" line stays as it is.
        assert!(lines.iter().any(|l| l.starts_with("Mean ")), "{lines:?}");
        assert!(h.wait_results(Duration::from_secs(10)));
        assert!(h.detail.as_ref().expect("detail").1.figure_values.is_some());
        let lines = detail_lines(&h);
        assert_eq!(figure_tile_text(&lines, "Throughput (mean)"), Some(mean), "{lines:?}");
        let want = [
            ("CPU active clock (avg)", format_value(CpuClock, 4500.0, "")),
            ("CPU temperature (peak)", format_value(CpuTemp, 70.0, "")),
            ("CPU package power (avg)", format_value(CpuPower, 95.0, "")),
        ];
        for (caption, text) in &want {
            assert_eq!(figure_tile_text(&lines, caption), Some(text.as_str()), "{caption}: {lines:?}");
        }
        assert!(!lines.iter().any(|l| l.contains('\u{2026}') && l.contains("(avg)")), "{lines:?}");
        // A failed worker read leaves the sensor figures "not available" instead of loading for ever.
        let (did, _) = h.detail.as_ref().expect("detail");
        h.results_job = Some((*did, std::thread::spawn(|| Err("boom".to_string()))));
        h.detail.as_mut().unwrap().1.figure_values = None;
        assert!(h.wait_results(Duration::from_secs(10)));
        let lines = detail_lines(&h);
        assert_eq!(figure_tile_text(&lines, "CPU temperature (peak)"), Some("not available"), "{lines:?}");
        assert_eq!(figure_tile_text(&lines, "Throughput (mean)"), Some(mean), "{lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_stored_sys_power_run_shows_the_power_figures_and_keeps_the_mean_line() {
        use crate::figures::{FigureKind::*, format_value};
        let db = temp_db();
        let id = record_figure_run(&db, "sys.power");
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        assert!(h.wait_results(Duration::from_secs(10)));
        let lines = detail_lines(&h);
        let want = [
            ("CPU + GPU power (avg)", format_value(CpuGpuPower, 395.0, "")),
            ("CPU package power (avg)", format_value(CpuPower, 95.0, "")),
            ("GPU power (avg)", format_value(GpuPower, 300.0, "")),
        ];
        for (caption, text) in &want {
            assert_eq!(figure_tile_text(&lines, caption), Some(text.as_str()), "{caption}: {lines:?}");
        }
        // (The repeats grid's "Throughput" column header is not a figure tile.)
        assert!(!lines.iter().any(|l| l.starts_with("Throughput (")), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Mean ")), "the throughput lives on this line: {lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_stored_benchmark_page_has_no_figure_tile() {
        let db = temp_db();
        let repeats = vec![engine::RepeatSummary {
            repeat: 0,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: 1.0e6,
            iterations: 1,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        }];
        let id = record_full(&db, "bench.cpu", engine::Pinning::None, true, &[], repeats);
        let mut h = HistoryView::new();
        h.open_detail(&db, id);
        assert!(h.wait_results(Duration::from_secs(10)));
        let lines = detail_lines(&h);
        // Control: the page is drawn (its header names the run), and a stress run's page has figure tiles.
        assert!(lines.iter().any(|l| l.starts_with("Run #")), "{lines:?}");
        let tile = |l: &String| ["(mean)\n", "(now)\n", "(peak)\n", "(avg)\n"].iter().any(|q| l.contains(q));
        assert!(!lines.iter().any(|l| tile(l)), "{lines:?}");
        let other = record_figure_run(&db, "cpu.memory");
        h.open_detail(&db, other);
        assert!(h.wait_results(Duration::from_secs(10)));
        assert!(detail_lines(&h).iter().any(|l| tile(l)));
        let _ = std::fs::remove_file(&db);
    }

    // ---- relabel ----

    /// Records a completed stress run without a label (the GUI never sets one on a recorded run).
    fn record_plain(db: &Path) -> i64 {
        record_mode(db, "cpu.mock", Mode::Stress, engine::Pinning::None, completed(), &[], Vec::new())
    }

    /// The label and spec_json label key of run `id` as the store holds them.
    fn stored_label(db: &Path, id: i64) -> (Option<String>, Option<String>) {
        let d = Store::open(db).unwrap().get_run(id).unwrap();
        let spec: serde_json::Value = serde_json::from_str(&d.spec_json).unwrap();
        (d.row.label, spec.get("label").and_then(|v| v.as_str()).map(str::to_string))
    }

    /// Clicks on the first painted galley whose text is `target`.
    fn click(ctx: &egui::Context, h: &mut HistoryView, db: &Path, target: &str) {
        let texts = page_frame(ctx, h, db, Vec::new());
        let pos = texts.iter().find(|(t, _)| t == target).map(|(_, p)| *p);
        let pos = pos.unwrap_or_else(|| panic!("{target} is painted: {texts:?}"));
        let press = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        page_frame(ctx, h, db, vec![egui::Event::PointerMoved(pos)]);
        page_frame(ctx, h, db, vec![press(true)]);
        page_frame(ctx, h, db, vec![press(false)]);
    }

    /// Types `text` into the focused field.
    fn type_text(ctx: &egui::Context, h: &mut HistoryView, db: &Path, text: &str) {
        page_frame(ctx, h, db, vec![egui::Event::Text(text.to_string())]);
    }

    fn press_enter(ctx: &egui::Context, h: &mut HistoryView, db: &Path) {
        let key = |pressed| egui::Event::Key {
            key: egui::Key::Enter,
            physical_key: Some(egui::Key::Enter),
            pressed,
            repeat: false,
            modifiers: Default::default(),
        };
        page_frame(ctx, h, db, vec![key(true)]);
        page_frame(ctx, h, db, vec![key(false)]);
    }

    fn lines_of(ctx: &egui::Context, h: &mut HistoryView, db: &Path) -> Vec<String> {
        page_frame(ctx, h, db, Vec::new()).into_iter().map(|(t, _)| t).collect()
    }

    #[test]
    fn apply_label_labels_every_ticked_run_and_the_list_follows() {
        let db = temp_db();
        let (a, b) = (record_plain(&db), record_plain(&db));
        Store::open(&db).unwrap().set_labels(&[b], Some("old")).unwrap();
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.set_checked(a, true);
        h.set_checked(b, true);
        assert!(!h.is_stale());
        assert_eq!(h.apply_label(&db, &[a, b], "  rig-1 "), Ok(Some("rig-1".to_string())));
        assert!(h.is_stale(), "the list refreshes on the next frame");
        for id in [a, b] {
            assert_eq!(stored_label(&db, id), (Some("rig-1".into()), Some("rig-1".into())));
        }
        let lines = page_lines(&mut h, &db);
        assert_eq!(lines.iter().filter(|l| *l == "rig-1").count(), 2, "{lines:?}");
        assert!(!lines.iter().any(|l| l == "old"), "{lines:?}");
        assert_eq!(h.checked().iter().copied().collect::<Vec<_>>(), [a, b], "ticks are kept");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn apply_label_updates_the_open_run_page_and_clears_with_a_blank_text() {
        let db = temp_db();
        let (a, b) = (record_plain(&db), record_plain(&db));
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.open_detail(&db, a);
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, "Label:") && has(&lines, "none") && has(&lines, "Edit label"), "{lines:?}");
        // A run that is not open leaves the open page alone.
        h.apply_label(&db, &[b], "other").unwrap();
        assert_eq!(h.detail.as_ref().unwrap().1.label, None);
        h.apply_label(&db, &[a, b], "rig").unwrap();
        let d = &h.detail.as_ref().unwrap().1;
        assert_eq!(d.label.as_deref(), Some("rig"));
        assert!(d.spec.contains("\"label\": \"rig\""), "{}", d.spec);
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, "rig") && !has(&lines, "none"), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with(&format!("Run #{a} ")) && l.ends_with("rig")), "{lines:?}");
        // Blank clears it, on the page and in the store.
        assert_eq!(h.apply_label(&db, &[a], "   "), Ok(None));
        assert_eq!(h.detail.as_ref().unwrap().1.label, None);
        assert_eq!(stored_label(&db, a).0, None);
        assert_eq!(stored_label(&db, b).0.as_deref(), Some("rig"));
        assert!(has(&page_lines(&mut h, &db), "none"));
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_refused_label_writes_nothing_and_the_editor_shows_why() {
        let db = temp_db();
        let (a, b) = (record_plain(&db), record_plain(&db));
        Store::open(&db).unwrap().set_labels(&[b], Some("keep")).unwrap();
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.set_checked(a, true);
        h.set_checked(b, true);
        h.label_editor = Some(LabelEditor::new(EditorPlace::List, vec![a, b], "#3".into()));
        let err = h.apply_label(&db, &[a, b], "#3").unwrap_err();
        assert!(err.contains("'#3'") && err.contains("not allowed"), "{err}");
        assert_eq!(stored_label(&db, a), (None, None));
        assert_eq!(stored_label(&db, b), (Some("keep".into()), Some("keep".into())));
        let ed = h.label_editor.as_ref().expect("the editor stays open");
        assert_eq!((ed.text.as_str(), ed.error.as_deref()), ("#3", Some(err.as_str())));
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, &err), "{lines:?}");
        for caption in ["Apply", "Clear labels", "Cancel", LABEL_HELP] {
            assert!(has(&lines, caption), "{caption} in {lines:?}");
        }
        // Too long and control characters are refused with the rule's text too.
        assert!(h.apply_label(&db, &[a], &"x".repeat(65)).unwrap_err().contains("too long"));
        assert!(h.apply_label(&db, &[a], "a\nb").unwrap_err().contains("control characters"));
        // An unknown run is the store's error and nothing is written.
        assert!(h.apply_label(&db, &[a, 9999], "ok").is_err());
        assert_eq!(stored_label(&db, a), (None, None));
        // The same refusal is drawn on the run page.
        h.open_detail(&db, a);
        h.label_editor = Some(LabelEditor::new(EditorPlace::Detail, vec![a], "#3".into()));
        let err = h.apply_label(&db, &[a], "#3").unwrap_err();
        assert!(has(&page_lines(&mut h, &db), &err));
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn the_label_editor_closes_when_the_page_changes() {
        let db = temp_db();
        let (a, b) = (record_plain(&db), record_plain(&db));
        let mut h = HistoryView::new();
        h.refresh(&db);
        for close in [0, 1, 2, 3] {
            h.open_detail(&db, a);
            h.label_editor = Some(LabelEditor::new(EditorPlace::Detail, vec![a], String::new()));
            match close {
                0 => h.show_list(),
                1 => h.open_detail(&db, b),
                2 => h.open_compare(vec![a, b]),
                _ => h.import_paths(&db, &[]),
            }
            assert!(h.label_editor.is_none(), "case {close}");
            h.wait_import(Duration::from_secs(10));
        }
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn edit_label_on_the_run_page_saves_with_a_click_or_enter_and_cancels() {
        let db = temp_db();
        let a = record_plain(&db);
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.open_detail(&db, a);
        let ctx = egui::Context::default();
        page_frame(&ctx, &mut h, &db, Vec::new());
        click(&ctx, &mut h, &db, "Edit label");
        assert_eq!(h.label_editor.as_ref().map(|e| (e.place, e.ids.clone())), Some((EditorPlace::Detail, vec![a])));
        let lines = lines_of(&ctx, &mut h, &db);
        for caption in ["Save", "Clear label", "Cancel", LABEL_HELP] {
            assert!(has(&lines, caption), "{caption} in {lines:?}");
        }
        assert!(!has(&lines, "Edit label"), "one editor at a time: {lines:?}");
        // Cancel closes it without writing.
        type_text(&ctx, &mut h, &db, "zzz");
        click(&ctx, &mut h, &db, "Cancel");
        assert!(h.label_editor.is_none());
        assert_eq!(stored_label(&db, a).0, None);
        // Save with the button.
        click(&ctx, &mut h, &db, "Edit label");
        type_text(&ctx, &mut h, &db, " rig-2 ");
        click(&ctx, &mut h, &db, "Save");
        assert_eq!(stored_label(&db, a).0.as_deref(), Some("rig-2"));
        assert!(h.label_editor.is_none());
        assert!(has(&lines_of(&ctx, &mut h, &db), "rig-2"));
        // The editor is prefilled with the label; Enter saves the edit.
        click(&ctx, &mut h, &db, "Edit label");
        assert_eq!(h.label_editor.as_ref().map(|e| e.text.as_str()), Some("rig-2"));
        type_text(&ctx, &mut h, &db, "b");
        press_enter(&ctx, &mut h, &db);
        assert_eq!(stored_label(&db, a).0.as_deref(), Some("rig-2b"));
        assert!(h.label_editor.is_none());
        // Clear label removes it.
        click(&ctx, &mut h, &db, "Edit label");
        click(&ctx, &mut h, &db, "Clear label");
        assert_eq!(stored_label(&db, a), (None, None));
        assert!(h.label_editor.is_none());
        assert!(has(&lines_of(&ctx, &mut h, &db), "none"));
        assert!(h.wait_results(Duration::from_secs(10)));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn the_list_label_button_labels_the_ticked_runs() {
        let db = temp_db();
        let (a, b, c) = (record_plain(&db), record_plain(&db), record_plain(&db));
        let mut h = HistoryView::new();
        let ctx = egui::Context::default();
        page_frame(&ctx, &mut h, &db, Vec::new());
        let lines = lines_of(&ctx, &mut h, &db);
        assert!(has(&lines, "Label (0)") && has(&lines, "Compare (0)"), "{lines:?}");
        // Nothing ticked: the button does nothing.
        click(&ctx, &mut h, &db, "Label (0)");
        assert!(h.label_editor.is_none());
        h.set_checked(a, true);
        h.set_checked(c, true);
        click(&ctx, &mut h, &db, "Label (2)");
        assert_eq!(h.label_editor.as_ref().map(|e| (e.place, e.ids.clone())), Some((EditorPlace::List, vec![a, c])));
        let lines = lines_of(&ctx, &mut h, &db);
        for caption in ["Apply", "Clear labels", "Cancel", LABEL_HELP] {
            assert!(has(&lines, caption), "{caption} in {lines:?}");
        }
        type_text(&ctx, &mut h, &db, "stock");
        click(&ctx, &mut h, &db, "Apply");
        assert!(h.label_editor.is_none());
        assert_eq!(stored_label(&db, a).0.as_deref(), Some("stock"));
        assert_eq!(stored_label(&db, c).0.as_deref(), Some("stock"));
        assert_eq!(stored_label(&db, b).0, None);
        let lines = lines_of(&ctx, &mut h, &db);
        assert_eq!(lines.iter().filter(|l| *l == "stock").count(), 2, "{lines:?}");
        assert!(has(&lines, "Label (2)"), "ticks are kept: {lines:?}");
        // Clear labels.
        click(&ctx, &mut h, &db, "Label (2)");
        click(&ctx, &mut h, &db, "Clear labels");
        assert_eq!((stored_label(&db, a), stored_label(&db, c)), ((None, None), (None, None)));
        // Cancel keeps everything.
        click(&ctx, &mut h, &db, "Label (2)");
        click(&ctx, &mut h, &db, "Cancel");
        assert!(h.label_editor.is_none());
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_successful_relabel_sets_the_labels_changed_flag_once() {
        let db = temp_db();
        let a = record_plain(&db);
        let mut h = HistoryView::new();
        assert!(!h.take_labels_changed());
        assert!(h.apply_label(&db, &[a], "#3").is_err());
        assert!(h.apply_label(&db, &[a, 9999], "ok").is_err());
        assert!(!h.take_labels_changed(), "a refused label changes nothing");
        h.apply_label(&db, &[a], "rig").unwrap();
        assert!(h.take_labels_changed());
        assert!(!h.take_labels_changed());
        h.apply_label(&db, &[a], "").unwrap();
        assert!(h.take_labels_changed());
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_relabel_marks_the_compare_page_stale() {
        let db = temp_db();
        let (a, b) = (record_plain(&db), record_plain(&db));
        let mut h = HistoryView::new();
        h.open_compare(vec![a, b]);
        h.compare.recompute(&db);
        let names = |h: &HistoryView| match h.compare().result() {
            Some(Ok(r)) => r.groups.iter().map(|g| g.group.name.clone()).collect::<Vec<_>>(),
            other => panic!("{other:?}"),
        };
        assert_eq!(names(&h), [format!("#{a}"), format!("#{b}")]);
        h.apply_label(&db, &[a, b], "same").unwrap();
        h.compare.recompute(&db);
        assert_eq!(names(&h), ["same"]);
        let _ = std::fs::remove_file(&db);
    }

    // ---- status and part toggles ----

    /// Records a run of `workload` that ended as `status`; `None` leaves it without a Finished event, which the store
    /// closes as interrupted.
    fn record_as(db: &Path, workload: &str, status: Option<engine::RunStatus>) -> i64 {
        let ended = status.map(|status| Ended { status, errors: 0, failure: None });
        record_mode(db, workload, Mode::Bench, engine::Pinning::None, ended, &[], Vec::new())
    }

    /// Records a run that was started and never closed (as after a hard kill): its status stays NULL.
    fn record_unfinished(db: &Path, workload: &str) -> i64 {
        use serde_json::json;
        let mut store = Store::open(db).unwrap();
        let mut rec = store.recorder();
        let id = rec
            .record(&engine::RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec: engine::RunSpec::new(workload, Mode::Bench),
                descriptor: workload_api::Descriptor {
                    id: workload.into(),
                    version: "1".into(),
                    class: workload_api::WorkloadClass::Cpu,
                    name: "mock".into(),
                    description: "mock".into(),
                    stresses: Vec::new(),
                    params_schema: json!({"type": "object"}),
                    default_params: json!({}),
                    ops_unit: "ops".into(),
                    requirements: workload_api::Requirements::default(),
                    contract_version: workload_api::CONTRACT_VERSION,
                },
                resolved_params: json!({}),
                threads: 1,
                channels: Vec::new(),
                system: engine::SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        std::mem::forget(rec);
        id
    }

    /// One `cpu.mock` run per entry of `STATUS_FILTERS`, in that order: the ids.
    fn status_db(db: &Path) -> [i64; 7] {
        use engine::RunStatus as S;
        let interrupted = record_as(db, "cpu.mock", None);
        let ended = |s| record_as(db, "cpu.mock", Some(s));
        let (completed, with_errors, failed) = (ended(S::Completed), ended(S::CompletedWithErrors), ended(S::Failed));
        let (cancelled, aborted) = (ended(S::Cancelled), ended(S::Aborted));
        let unfinished = record_unfinished(db, "cpu.mock");
        [completed, with_errors, failed, cancelled, aborted, interrupted, unfinished]
    }

    /// The ids of the listed rows, ascending.
    fn shown(h: &HistoryView) -> Vec<i64> {
        let mut ids: Vec<i64> = h.rows().iter().map(|r| r.id).collect();
        ids.sort_unstable();
        ids
    }

    fn sorted(mut ids: Vec<i64>) -> Vec<i64> {
        ids.sort_unstable();
        ids
    }

    /// Part toggles with only the parts at `on` (indexes into `PART_FILTERS`) shown.
    fn only_parts(h: &mut HistoryView, on: &[usize]) {
        for i in 0..PART_FILTERS.len() {
            h.set_part_shown(i, on.contains(&i));
        }
    }

    #[test]
    fn exclusions_follow_the_toggles() {
        let ids = ["cpu.heat", "gpu.ray", "sys.power", "cpu.memory", "bench.gpu", "x.y"].map(String::from).to_vec();
        assert_eq!(exclusions(&[true; 7], &[true; 4], &ids), (Vec::new(), Vec::new()));
        for (i, status) in STATUS_FILTERS.iter().enumerate() {
            let mut on = [true; 7];
            on[i] = false;
            let (statuses, workloads) = exclusions(&on, &[true; 4], &ids);
            assert_eq!(statuses, vec![status.map(str::to_string)], "toggle {i}");
            assert!(workloads.is_empty());
        }
        // A status this build does not know is not in STATUS_FILTERS, so it is never excluded.
        let (statuses, _) = exclusions(&[false; 7], &[true; 4], &ids);
        assert_eq!(statuses.len(), 7);
        assert!(!statuses.contains(&Some("weird".to_string())));
        // GPU only: what loads no GPU goes, what loads one of several parts stays, what is unknown stays.
        let (statuses, workloads) = exclusions(&[true; 7], &[false, false, true, false], &ids);
        assert!(statuses.is_empty());
        assert_eq!(workloads, ["cpu.heat", "cpu.memory"]);
        let (_, workloads) = exclusions(&[true; 7], &[false; 4], &ids);
        assert_eq!(workloads, ["cpu.heat", "gpu.ray", "sys.power", "cpu.memory", "bench.gpu"]);
    }

    #[test]
    fn every_run_status_has_a_toggle_with_its_word() {
        use engine::RunStatus as S;
        // No wildcard: a new status fails to compile here until it is listed.
        fn stored(s: S) -> &'static str {
            match s {
                S::Completed => "completed",
                S::CompletedWithErrors => "completed_with_errors",
                S::Cancelled => "cancelled",
                S::Failed => "failed",
                S::Aborted => "aborted",
            }
        }
        for s in [S::Completed, S::CompletedWithErrors, S::Cancelled, S::Failed, S::Aborted] {
            assert!(STATUS_FILTERS.contains(&Some(stored(s))), "{s:?}");
            assert_eq!(serde_json::to_value(s).unwrap(), serde_json::json!(stored(s)));
        }
        assert!(STATUS_FILTERS.contains(&Some(store::INTERRUPTED)) && STATUS_FILTERS.contains(&None));
        for status in STATUS_FILTERS {
            let word = status_text(status).0;
            assert_ne!(Some(word.as_str()), status, "{status:?} has a word of its own");
        }
        let words: Vec<String> = STATUS_FILTERS.iter().map(|s| status_text(*s).0).collect();
        assert_eq!(
            words,
            ["Completed", "Completed with errors", "Failed", "Cancelled", "Aborted", "Interrupted", "Unfinished"]
        );
    }

    #[test]
    fn run_parts_by_workload_id() {
        use Category::{Cpu, Gpu, Memory, Storage};
        let cases: [(&str, Option<&[Category]>); 15] = [
            ("sys.power", Some(&[Cpu, Memory, Gpu])),
            ("cpu.memory", Some(&[Cpu, Memory])),
            ("bench.cpu", Some(&[Cpu])),
            ("bench.memory", Some(&[Memory])),
            ("bench.gpu", Some(&[Gpu])),
            ("bench.storage", Some(&[Storage])),
            ("cpu.heat", Some(&[Cpu])),
            ("mem.latency", Some(&[Memory])),
            ("gpu.ray", Some(&[Gpu])),
            ("storage.throughput", Some(&[Storage])),
            ("gpu.acme.x", Some(&[Gpu])),
            ("sys.other", None),
            ("test.mock", None),
            ("x", None),
            ("", None),
        ];
        for (id, parts) in cases {
            assert_eq!(run_parts(id), parts, "{id}");
        }
        // Every workload the app registers is classified.
        let reg = crate::controller::default_registry().unwrap();
        let listed = reg.list();
        assert!(listed.len() >= 20, "{} built-in workloads", listed.len());
        for d in listed {
            assert!(run_parts(&d.id).is_some(), "{} has no hardware part", d.id);
        }
    }

    #[test]
    fn count_text_cases() {
        assert_eq!(count_text(0, 0), "0 runs");
        assert_eq!(count_text(1, 1), "1 run");
        assert_eq!(count_text(5, 5), "5 runs");
        assert_eq!(count_text(2, 5), "2 of 5 runs");
        assert_eq!(count_text(0, 5), "0 of 5 runs");
        assert_eq!(count_text(0, 1), "0 of 1 run");
    }

    #[test]
    fn active_filters_count_the_status_and_part_toggles() {
        let mut h = HistoryView::new();
        assert_eq!(h.active_filters(), 0);
        h.set_status_shown(3, false);
        h.set_status_shown(4, false);
        assert_eq!(h.active_filters(), 1, "the status toggles count once");
        h.set_part_shown(2, false);
        assert_eq!(h.active_filters(), 2);
        h.set_status_shown(3, true);
        assert_eq!(h.active_filters(), 2, "one status is still off");
        h.mode = Some(Mode::Bench);
        assert_eq!(h.active_filters(), 3);
        h.show_all_statuses_and_parts();
        assert_eq!(h.active_filters(), 1);
        assert!(h.is_stale());
        // An index past the end changes nothing.
        h.stale = false;
        h.set_status_shown(7, false);
        h.set_part_shown(4, false);
        assert!(!h.is_stale() && h.active_filters() == 1);
    }

    #[test]
    fn each_status_toggle_hides_exactly_its_runs() {
        let db = temp_db();
        let ids = status_db(&db);
        for (i, hidden) in ids.iter().enumerate() {
            let mut h = HistoryView::new();
            h.refresh(&db);
            assert_eq!(shown(&h), sorted(ids.to_vec()));
            h.set_status_shown(i, false);
            assert!(h.is_stale());
            h.refresh(&db);
            let expected: Vec<i64> = ids.iter().copied().filter(|id| id != hidden).collect();
            assert_eq!(shown(&h), sorted(expected), "toggle {i}");
            assert_eq!(h.total_runs(), 7);
            assert_eq!(h.empty_hint(), None);
        }
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn several_status_toggles_hide_their_runs_together() {
        let db = temp_db();
        let ids = status_db(&db);
        let mut h = HistoryView::new();
        for i in [3, 4, 6] {
            h.set_status_shown(i, false);
        }
        h.refresh(&db);
        assert_eq!(shown(&h), sorted(vec![ids[0], ids[1], ids[2], ids[5]]));
        for i in 0..STATUS_FILTERS.len() {
            h.set_status_shown(i, false);
        }
        h.refresh(&db);
        assert!(h.rows().is_empty());
        assert_eq!(h.empty_hint(), Some(TOGGLES_HIDE_ALL_HINT));
        let _ = std::fs::remove_file(&db);
    }

    /// One completed run per workload id (ids ascending with the order of `ids`).
    fn parts_db(db: &Path, ids: &[&str]) -> Vec<i64> {
        ids.iter().map(|wl| record_as(db, wl, Some(engine::RunStatus::Completed))).collect()
    }

    const PART_IDS: [&str; 8] =
        ["cpu.heat", "mem.latency", "gpu.ray", "storage.throughput", "sys.power", "cpu.memory", "bench.gpu", "x.y"];

    #[test]
    fn the_part_toggles_keep_runs_that_load_any_part_left_on() {
        let db = temp_db();
        let r = parts_db(&db, &PART_IDS);
        let id_of = |name: &&str| r[PART_IDS.iter().position(|p| p == name).unwrap()];
        let by_name = |names: &[&str]| sorted(names.iter().map(id_of).collect());
        let mut h = HistoryView::new();
        h.refresh(&db);
        assert_eq!(shown(&h), sorted(r.clone()));
        // GPU only.
        only_parts(&mut h, &[2]);
        h.refresh(&db);
        assert_eq!(shown(&h), by_name(&["gpu.ray", "sys.power", "bench.gpu", "x.y"]));
        // CPU off only: System Power and CPU Memory load other parts too.
        h.show_all_statuses_and_parts();
        h.set_part_shown(0, false);
        h.refresh(&db);
        assert_eq!(shown(&h), sorted(r.iter().copied().filter(|id| *id != r[0]).collect()));
        // Memory off only: CPU Memory still loads the CPU; only the memory workload goes.
        h.show_all_statuses_and_parts();
        h.set_part_shown(1, false);
        h.refresh(&db);
        assert_eq!(shown(&h), sorted(r.iter().copied().filter(|id| *id != r[1]).collect()));
        // Storage only: the benchmark counts as the part it measures.
        only_parts(&mut h, &[3]);
        h.refresh(&db);
        assert_eq!(shown(&h), by_name(&["storage.throughput", "x.y"]));
        // All four off: only the run whose part is unknown stays.
        only_parts(&mut h, &[]);
        h.refresh(&db);
        assert_eq!(shown(&h), by_name(&["x.y"]));
        assert_eq!(h.total_runs(), 8);
        assert!(h.empty_hint().is_none());
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn status_and_part_toggles_combine_with_each_other_and_with_last() {
        use engine::RunStatus as S;
        let db = temp_db();
        let cpu_done = record_as(&db, "cpu.heat", Some(S::Completed));
        record_as(&db, "cpu.heat", Some(S::Cancelled));
        let gpu_done = record_as(&db, "gpu.ray", Some(S::Completed));
        let gpu_cancelled = record_as(&db, "gpu.ray", Some(S::Cancelled));
        let mut h = HistoryView::new();
        h.set_status_shown(3, false);
        only_parts(&mut h, &[2]);
        h.refresh(&db);
        assert_eq!(shown(&h), [gpu_done]);
        only_parts(&mut h, &[0, 1, 2, 3]);
        h.refresh(&db);
        assert_eq!(shown(&h), sorted(vec![cpu_done, gpu_done]));
        h.show_all_statuses_and_parts();
        h.set_part_shown(0, false);
        h.refresh(&db);
        assert_eq!(shown(&h), sorted(vec![gpu_done, gpu_cancelled]));
        // "Last N runs" counts the runs shown: the newest GPU run is the cancelled one, and with Cancelled off the
        // one run listed is the completed one (it is not "the newest run, then filtered").
        h.show_all_statuses_and_parts();
        only_parts(&mut h, &[2]);
        h.limit = 1;
        h.refresh(&db);
        assert_eq!(shown(&h), [gpu_cancelled]);
        h.set_status_shown(3, false);
        h.refresh(&db);
        assert_eq!(shown(&h), [gpu_done]);
        assert_eq!(h.total_runs(), 4);
        assert_eq!(count_text(h.rows().len(), h.total_runs()), "1 of 4 runs");
        let _ = std::fs::remove_file(&db);
    }

    const SHOW_ALL: &str = "Show all statuses and parts";

    /// The page lines once the opening or closing animation of the Filter section is over.
    fn settled_lines(ctx: &egui::Context, h: &mut HistoryView, db: &Path) -> Vec<String> {
        for _ in 0..20 {
            page_frame(ctx, h, db, Vec::new());
        }
        lines_of(ctx, h, db)
    }

    #[test]
    fn the_filter_section_lists_the_status_and_part_toggles() {
        let db = temp_db();
        record_as(&db, "cpu.mock", Some(engine::RunStatus::Completed));
        let mut h = HistoryView::new();
        let ctx = egui::Context::default();
        page_frame(&ctx, &mut h, &db, Vec::new());
        let closed = lines_of(&ctx, &mut h, &db);
        assert!(has(&closed, "Filter") && !has(&closed, "Parts"), "{closed:?}");
        click(&ctx, &mut h, &db, "Filter");
        let lines = settled_lines(&ctx, &mut h, &db);
        let words =
            ["Completed", "Completed with errors", "Failed", "Cancelled", "Aborted", "Interrupted", "Unfinished"];
        for text in ["Status", "Parts", "CPU", "Memory", "GPU", "Storage"].into_iter().chain(words) {
            assert!(has(&lines, text), "{text} in {lines:?}");
        }
        assert!(!has(&lines, "System"), "no System toggle: {lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn clicking_a_status_or_part_toggle_hides_runs_and_the_count_line_says_so() {
        use engine::RunStatus as S;
        let db = temp_db();
        let done = record_as(&db, "cpu.mock", Some(S::Completed));
        let cancelled = record_as(&db, "cpu.mock", Some(S::Cancelled));
        let gpu = record_as(&db, "gpu.ray", Some(S::Completed));
        let mut h = HistoryView::new();
        let ctx = egui::Context::default();
        page_frame(&ctx, &mut h, &db, Vec::new());
        assert!(has(&lines_of(&ctx, &mut h, &db), "3 runs"));
        click(&ctx, &mut h, &db, "Filter");
        settled_lines(&ctx, &mut h, &db);
        click(&ctx, &mut h, &db, "Cancelled");
        let lines = lines_of(&ctx, &mut h, &db);
        assert_eq!(shown(&h), sorted(vec![done, gpu]));
        assert!(has(&lines, "2 of 3 runs") && !has(&lines, "3 runs"), "{lines:?}");
        assert!(lines.iter().any(|l| l == "Filter (1 on)"), "{lines:?}");
        click(&ctx, &mut h, &db, "GPU");
        let lines = lines_of(&ctx, &mut h, &db);
        assert_eq!(shown(&h), [done]);
        assert!(has(&lines, "1 of 3 runs") && has(&lines, "Filter (2 on)"), "{lines:?}");
        assert_ne!(cancelled, done);
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn the_count_line_is_plain_only_when_every_run_is_listed() {
        let db = temp_db();
        for _ in 0..8 {
            record_as(&db, "cpu.mock", Some(engine::RunStatus::Completed));
        }
        for _ in 0..4 {
            record_as(&db, "cpu.mock", Some(engine::RunStatus::Failed));
        }
        let mut h = HistoryView::new();
        assert!(has(&page_lines(&mut h, &db), "12 runs"));
        h.set_status_shown(2, false);
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, "8 of 12 runs") && !has(&lines, "12 runs"), "{lines:?}");
        h.set_status_shown(2, true);
        h.set_status_shown(0, false);
        assert!(has(&page_lines(&mut h, &db), "4 of 12 runs"));
        h.show_all_statuses_and_parts();
        assert!(has(&page_lines(&mut h, &db), "12 runs"));
        // The Last limit alone also leaves runs out.
        h.limit = 10;
        h.refresh(&db);
        assert!(has(&page_lines(&mut h, &db), "10 of 12 runs"));
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn toggles_that_hide_every_run_keep_the_controls_and_offer_the_way_back() {
        let db = temp_db();
        let ids = parts_db(&db, &["cpu.heat", "gpu.ray", "storage.throughput"]);
        let mut h = HistoryView::new();
        h.refresh(&db);
        only_parts(&mut h, &[]);
        let ctx = egui::Context::default();
        page_frame(&ctx, &mut h, &db, Vec::new());
        let lines = lines_of(&ctx, &mut h, &db);
        assert!(h.rows().is_empty());
        assert!(has(&lines, TOGGLES_HIDE_ALL_HINT) && has(&lines, SHOW_ALL), "{lines:?}");
        assert!(has(&lines, "Filter (1 on)") && has(&lines, "0 of 3 runs"), "the controls stay: {lines:?}");
        assert!(!has(&lines, EMPTY_DB_HINT) && !has(&lines, NO_MATCH_HINT), "{lines:?}");
        click(&ctx, &mut h, &db, SHOW_ALL);
        let lines = lines_of(&ctx, &mut h, &db);
        assert_eq!(shown(&h), sorted(ids));
        assert!(has(&lines, "3 runs") && !has(&lines, TOGGLES_HIDE_ALL_HINT) && !has(&lines, SHOW_ALL), "{lines:?}");
        assert_eq!(h.active_filters(), 0);
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn a_tick_on_a_run_the_toggles_hide_is_dropped() {
        let db = temp_db();
        let ids = parts_db(&db, &["cpu.heat", "gpu.ray"]);
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.set_checked(ids[0], true);
        h.set_checked(ids[1], true);
        let lines = page_lines(&mut h, &db);
        assert!(has(&lines, "Compare (2)") && has(&lines, "Label (2)"), "{lines:?}");
        h.set_part_shown(2, false);
        let lines = page_lines(&mut h, &db);
        assert_eq!(h.checked().iter().copied().collect::<Vec<_>>(), [ids[0]]);
        assert!(has(&lines, "Compare (1)") && has(&lines, "Save bundle (1)") && has(&lines, "Label (1)"), "{lines:?}");
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn an_open_label_editor_never_labels_runs_the_toggles_hide() {
        let db = temp_db();
        let ids = parts_db(&db, &["cpu.heat", "gpu.ray"]);
        let mut h = HistoryView::new();
        h.refresh(&db);
        h.set_checked(ids[1], true);
        let ctx = egui::Context::default();
        click(&ctx, &mut h, &db, "Label (1)");
        assert_eq!(h.label_editor.as_ref().map(|e| e.ids.clone()), Some(vec![ids[1]]));
        // Hiding the ticked run drops its tick; the editor follows the ticks, so it holds no ids and cannot apply.
        h.set_part_shown(2, false);
        lines_of(&ctx, &mut h, &db);
        assert!(h.checked().is_empty());
        assert_eq!(h.label_editor.as_ref().map(|e| e.ids.clone()), Some(Vec::new()));
        let _ = std::fs::remove_file(&db);
    }
}
