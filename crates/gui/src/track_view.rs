//! Track view: longitudinal baseline series (the GUI side of `stressbench track`) and the nav-bar overdue reminder.
use crate::app::{workload_hover, workload_name};
use crate::theme;
use analysis::longitudinal::{LongParams, LongVerdict, Metric, long_verdict_text};
use chrono::{DateTime, Utc};
use eframe::egui;
use egui_plot::{HLine, Legend, Line, Plot, PlotPoints, Points};
use std::path::Path;
use store::compare::CompareNote;
use store::{DEFAULT_TRACK_LABEL, Series, Store, TrackReport, TrackRequest};

const CHART_HEIGHT: f32 = 160.0;
/// Newest runs per series the Track tab loads (not adjustable in the GUI; the CLI's `--last` default).
pub const DEFAULT_LAST: usize = 30;
const MAX_REMINDER_IDS: usize = 3;

/// How a verdict is coloured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    /// Degradation.
    Bad,
    /// Something to look at.
    Warn,
    /// Not enough data to say.
    Muted,
    /// Nothing wrong.
    Good,
}

/// Colour class of a verdict.
pub fn verdict_tone(v: &LongVerdict) -> Tone {
    match v {
        LongVerdict::SameClockDrop | LongVerdict::ScoreFalling => Tone::Bad,
        LongVerdict::ClockDrop
        | LongVerdict::ClockUnknownDrop
        | LongVerdict::EfficiencyDrop
        | LongVerdict::StretchRising
        | LongVerdict::CoolingDegrading => Tone::Warn,
        LongVerdict::Unconfirmed | LongVerdict::Insufficient { .. } | LongVerdict::ShortSpan { .. } => Tone::Muted,
        LongVerdict::Improved | LongVerdict::Stable | LongVerdict::CoolingImproved => Tone::Good,
    }
}

/// Text of a metric's total change, e.g. "+1.23 %" / "-0.40 pp"; "n/a" without a trend. `negate` flips the sign
/// (stretch: the trend is over 100 - stretch, so a falling trend = rising stretch).
pub fn change_text(m: &Metric, unit: &str, negate: bool) -> String {
    match &m.trend {
        Some(t) => format!("{:+.2} {unit}", if negate { -t.total_pct } else { t.total_pct }),
        None => "n/a".to_string(),
    }
}

/// Trend cell text for a drift-verdict key (`DriftVerdict::key`, "n/a" without a verdict): "Down", "Down?", "Up",
/// "Up?", "Stable" and "\u{2013}"; an unknown key passes through.
pub fn trend_text(key: &str) -> String {
    match key {
        "down" => "Down",
        "down_unconfirmed" => "Down?",
        "up" => "Up",
        "up_unconfirmed" => "Up?",
        "stable" => "Stable",
        "n/a" => "\u{2013}",
        other => other,
    }
    .to_string()
}

/// Normalized chart lines of a series: each metric as percent of its first present value, x = days.
pub struct NormLines {
    /// ops/s.
    pub ops: Vec<[f64; 2]>,
    /// Reference clock.
    pub clock: Vec<[f64; 2]>,
    /// ops/MHz.
    pub ops_per_mhz: Vec<[f64; 2]>,
}

fn norm(values: impl Iterator<Item = (f64, Option<f64>)>) -> Vec<[f64; 2]> {
    let mut base: Option<f64> = None;
    let mut out = Vec::new();
    for (days, v) in values {
        let Some(v) = v.filter(|v| v.is_finite()) else { continue };
        match base {
            Some(b) => out.push([days, v / b * 100.0]),
            None if v > 0.0 => {
                base = Some(v);
                out.push([days, 100.0]);
            }
            None => {}
        }
    }
    out
}

/// Normalized lines of a series.
pub fn norm_lines(series: &Series) -> NormLines {
    let pts = || series.runs.iter().map(|r| &r.point);
    NormLines {
        ops: norm(pts().map(|p| (p.days, Some(p.ops_per_sec)))),
        clock: norm(pts().map(|p| (p.days, p.clock_mhz))),
        ops_per_mhz: norm(pts().map(|p| (p.days, p.ops_per_mhz))),
    }
}

/// Whether the series is of a fixed benchmark: Track shows its latest headline scores and one trend per headline
/// score instead of the summed-throughput trend.
fn is_bench(se: &Series) -> bool {
    analysis::bench::is_benchmark(&se.workload_id)
}

/// The headline trends of a benchmark series that have a verdict (all but the not-supported ones) with that verdict.
fn bench_verdicts(se: &Series) -> impl Iterator<Item = (&store::HeadlineTrend, &LongVerdict)> {
    se.headline_trends.iter().filter(|t| !t.not_supported).filter_map(|t| t.verdict.as_ref().map(|v| (t, v)))
}

/// Whether a verdict is flagged (shown in the header and opening the section).
fn flagged(v: &LongVerdict) -> bool {
    matches!(verdict_tone(v), Tone::Bad | Tone::Warn)
}

/// Nav-bar reminder text, None when no series is overdue.
pub fn overdue_summary(r: &TrackReport, workloads: &[(String, String)]) -> Option<String> {
    let mut ids: Vec<&str> = Vec::new();
    for se in r.series.iter().filter(|se| se.overdue) {
        if !ids.contains(&se.workload_id.as_str()) {
            ids.push(&se.workload_id);
        }
    }
    if ids.is_empty() {
        return None;
    }
    let name_of = |id: &&str| {
        let name = workload_name(workloads, id);
        if analysis::bench::is_benchmark(id) { format!("{name} benchmark") } else { name.to_string() }
    };
    let shown = ids.iter().take(MAX_REMINDER_IDS).map(name_of).collect::<Vec<_>>().join(", ");
    let more = if ids.len() > MAX_REMINDER_IDS { format!(" (+{} more)", ids.len() - MAX_REMINDER_IDS) } else { String::new() };
    Some(format!("Re-run {}: {shown}{more}", r.label))
}

/// Whether a series' collapsing header starts open.
pub fn default_open(se: &Series, n_series: usize) -> bool {
    n_series == 1
        || se.overdue
        || se.analysis.verdicts.iter().any(|v| matches!(verdict_tone(v), Tone::Bad | Tone::Warn))
        || bench_verdicts(se).any(|(_, v)| flagged(v))
        || se.thermal.iter().flat_map(|t| &t.analysis.verdicts).any(|v| matches!(verdict_tone(v), Tone::Bad | Tone::Warn))
}

fn tone_colour(ui: &egui::Ui, v: &LongVerdict) -> egui::Color32 {
    match verdict_tone(v) {
        Tone::Bad => theme::error(ui),
        Tone::Warn => theme::warn(ui),
        Tone::Muted => theme::muted(ui),
        Tone::Good => ui.visuals().text_color(),
    }
}

/// Reminder check used by the app: None if `max_age_days <= 0`, the db file does not exist, the store fails or
/// nothing is overdue. Never creates the database.
pub fn overdue_check(
    db: &Path,
    label: &str,
    max_age_days: f64,
    now: DateTime<Utc>,
    workloads: &[(String, String)],
) -> Option<String> {
    if max_age_days.is_nan() || max_age_days <= 0.0 || !db.exists() {
        return None;
    }
    let store = Store::open(db).ok()?;
    let req = TrackRequest {
        label: label.to_string(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last: 1,
        max_age_days: Some(max_age_days),
        now,
    };
    let report = store.track(&req, &LongParams::default()).ok()?;
    overdue_summary(&report, workloads)
}

/// What the Track tab asks of the app this frame.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TrackAction {
    /// The "Remind after" value was committed this frame.
    pub reminder_days_committed: bool,
}

/// The Track view state.
pub struct TrackView {
    label: String,
    workload: Option<String>,
    result: Option<Result<TrackReport, String>>,
    queried_max_age: f64,
    stale: bool,
    /// The running background query, if any.
    job: Option<TrackJob>,
    /// Test-only pause inside the worker, so a test can observe the loading state.
    #[cfg(test)]
    pub(crate) delay: std::time::Duration,
}

/// A running Track query and the "Remind after" value it was started with.
struct TrackJob {
    handle: std::thread::JoinHandle<Result<TrackReport, String>>,
    max_age: f64,
}

/// One Track query: the store read shared by the worker thread and the synchronous `recompute`.
fn compute(db: &Path, req: &TrackRequest) -> Result<TrackReport, String> {
    Store::open(db).and_then(|s| s.track(req, &TrackView::params())).map_err(|e| e.to_string())
}

impl Default for TrackView {
    fn default() -> Self {
        Self::new()
    }
}

/// The text shown instead of the series when the report has none: what the view is for, or why the runs found are
/// unusable (their reasons are listed below it).
pub fn empty_text(report: &TrackReport) -> String {
    if report.skipped.is_empty() {
        format!("No runs labelled \"{}\" yet.", report.label)
    } else {
        format!("No usable runs labelled \"{}\".", report.label)
    }
}

/// "off" for 0 (reminder disabled), else "N days".
fn days_text(v: f64) -> String {
    if v <= 0.0 {
        "off".to_string()
    } else if v.fract() == 0.0 {
        format!("{v:.0} days")
    } else {
        format!("{v:.1} days")
    }
}

/// Parses the "Remind after" text: "off" is 0, otherwise a number with or without a trailing "days".
fn parse_days(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("off") {
        return Some(0.0);
    }
    let n = t.strip_suffix("days").map_or(t, str::trim_end);
    n.trim().parse().ok()
}

/// Local date (YYYY-MM-DD) of a stored start time, converted like History's Started column.
fn local_date(started_at: &str) -> String {
    crate::history::started_text(started_at).chars().take(10).collect()
}

impl TrackView {
    /// Default filters, recomputed on the next `ui` call.
    pub fn new() -> Self {
        Self {
            label: DEFAULT_TRACK_LABEL.to_string(),
            workload: None,
            result: None,
            queried_max_age: 0.0,
            stale: true,
            job: None,
            #[cfg(test)]
            delay: std::time::Duration::ZERO,
        }
    }

    /// Recompute on the next `ui` call.
    pub fn mark_stale(&mut self) {
        self.stale = true;
    }

    /// Whether the next `ui` call recomputes the report first.
    pub fn is_stale(&self) -> bool {
        self.stale
    }

    /// The analysis thresholds of the Track tab: always the defaults (the GUI has no controls for them).
    pub fn params() -> LongParams {
        LongParams::default()
    }

    /// The last report; `None` before the first recompute.
    pub fn result(&self) -> Option<&Result<TrackReport, String>> {
        self.result.as_ref()
    }

    /// The store request for the current filters; `max_age_days <= 0` means no overdue check.
    pub fn request(&self, max_age_days: f64, now: DateTime<Utc>) -> TrackRequest {
        TrackRequest {
            label: self.label.trim().to_string(),
            workload_id: self.workload.clone(),
            mode: None,
            include_failed: false,
            last: DEFAULT_LAST,
            max_age_days: (max_age_days > 0.0).then_some(max_age_days),
            now,
        }
    }

    /// Recomputes the report from the store, synchronously. Detaches a running background query so its older result
    /// can never overwrite this one.
    pub fn recompute(&mut self, db: &Path, max_age_days: f64, now: DateTime<Utc>) {
        self.job = None;
        self.stale = false;
        self.queried_max_age = max_age_days;
        let req = self.request(max_age_days, now);
        self.result = Some(compute(db, &req));
    }

    /// Starts a background query from the current filters unless one is running. Clears `stale`.
    fn start_job(&mut self, db: &Path, max_age_days: f64, now: DateTime<Utc>) {
        if self.job.is_some() {
            return;
        }
        self.stale = false;
        let req = self.request(max_age_days, now);
        let db = db.to_path_buf();
        #[cfg(test)]
        let delay = self.delay;
        let spawned = std::thread::Builder::new().name("gui-track".into()).spawn(move || {
            #[cfg(test)]
            std::thread::sleep(delay);
            compute(&db, &req)
        });
        match spawned {
            Ok(handle) => self.job = Some(TrackJob { handle, max_age: max_age_days }),
            Err(e) => {
                self.queried_max_age = max_age_days;
                self.result = Some(Err(format!("Track query failed to start: {e}")));
            }
        }
    }

    /// Applies a finished query; returns true when a result was applied. A result whose inputs changed while it ran
    /// (stale set again) is dropped, so the next frame starts a fresh query.
    pub fn poll(&mut self) -> bool {
        if !self.job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            return false;
        }
        let Some(job) = self.job.take() else {
            return false;
        };
        let r = job.handle.join().unwrap_or_else(|_| Err("Track query failed (internal error)".to_string()));
        if self.stale {
            return false;
        }
        self.result = Some(r);
        self.queried_max_age = job.max_age;
        true
    }

    /// A query is running.
    pub fn is_loading(&self) -> bool {
        self.job.is_some()
    }

    /// Blocks up to `timeout` for the running query (tests and headless callers); true when it finished and was polled.
    pub fn wait(&mut self, timeout: std::time::Duration) -> bool {
        let t0 = std::time::Instant::now();
        while self.job.as_ref().is_some_and(|j| !j.handle.is_finished()) {
            if t0.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        self.poll();
        self.job.is_none()
    }

    /// Draws the tab. The nav reminder is never written here; only a committed "Remind after" is reported.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        db: &Path,
        max_age_days: &mut f64,
        workloads: &[(String, String)],
    ) -> TrackAction {
        let mut action = TrackAction::default();
        self.poll();
        if self.stale && self.job.is_none() {
            self.start_job(db, *max_age_days, Utc::now());
        }
        if self.job.is_some() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Label");
            let resp = ui.add(egui::TextEdit::singleline(&mut self.label).desired_width(120.0));
            if resp.lost_focus() {
                self.stale = true;
            }
            ui.label("Workload");
            let current = self.workload.clone();
            egui::ComboBox::from_id_salt("track-workload")
                .selected_text(current.as_deref().map_or("Any workload", |id| workload_name(workloads, id)))
                .show_ui(ui, |ui| {
                    if ui.selectable_label(current.is_none(), "Any workload").clicked() && current.is_some() {
                        self.workload = None;
                        self.stale = true;
                    }
                    for (id, name) in workloads {
                        if ui.selectable_label(current.as_deref() == Some(id.as_str()), name).clicked()
                            && current.as_deref() != Some(id.as_str())
                        {
                            self.workload = Some(id.clone());
                            self.stale = true;
                        }
                    }
                });
            ui.label("Remind after");
            let resp = ui.add(
                egui::DragValue::new(max_age_days)
                    .range(0.0..=365.0)
                    .speed(0.5)
                    .custom_formatter(|v, _| days_text(v))
                    .custom_parser(parse_days),
            );
            if resp.drag_stopped() || resp.lost_focus() {
                self.stale = true;
                action.reminder_days_committed = true;
            }
        });
        ui.separator();
        let loading = self.job.is_some();
        egui::ScrollArea::vertical().id_salt("track-scroll").show(ui, |ui| match &self.result {
            None => {
                if loading {
                    ui.weak("Loading\u{2026}");
                }
            }
            Some(Err(e)) => {
                ui.colored_label(theme::error(ui), e);
            }
            Some(Ok(report)) => show_report(ui, report, self.queried_max_age, workloads),
        });
        action
    }
}

fn show_report(ui: &mut egui::Ui, report: &TrackReport, interval_days: f64, workloads: &[(String, String)]) {
    for note in &report.notes {
        let note: &CompareNote = note;
        ui.colored_label(theme::warn(ui), crate::compare_view::note_text(note));
    }
    if report.series.is_empty() {
        ui.colored_label(theme::muted(ui), empty_text(report));
        for k in &report.skipped {
            ui.colored_label(theme::muted(ui), k);
        }
        return;
    }
    let n = report.series.len();
    let mut seen: Vec<(&Series, usize)> = Vec::new();
    for se in &report.series {
        let same = |o: &Series| {
            o.workload_id == se.workload_id && o.config == se.config && o.hardware == se.hardware && o.role == se.role
        };
        let ordinal = report.series.iter().take_while(|o| !std::ptr::eq(*o, se)).filter(|o| same(o)).count();
        seen.push((se, ordinal));
    }
    // Series that differ only in hardware or parameters (now in the hover) would read alike: number them.
    let headers = number_duplicates(report.series.iter().map(|se| series_header(se, workloads)).collect());
    for ((se, ordinal), header) in seen.into_iter().zip(headers) {
        series_ui(ui, se, header, ordinal, n, interval_days, workloads);
    }
    if report.series.iter().any(latest_score_starred) {
        ui.weak(store::score::CAVEAT_LEGEND);
    }
    if !report.skipped.is_empty() {
        egui::CollapsingHeader::new(format!("Skipped runs ({})", report.skipped.len())).default_open(false).show(ui, |ui| {
            for k in &report.skipped {
                ui.colored_label(theme::muted(ui), k);
            }
        });
    }
}

/// Whether the series' latest score carries caveats (its cell then has a " *"): the score's own, or those of any
/// headline of a benchmark run.
fn latest_score_starred(se: &Series) -> bool {
    se.runs.last().is_some_and(|l| {
        (l.score.is_some() && !l.score_caveats.is_empty()) || l.headlines.iter().any(|h| !h.caveats.is_empty())
    })
}

/// The caveats of a series run's score, or of its headlines (each once, in order) for a benchmark.
fn run_caveats(r: &store::SeriesRun) -> Vec<String> {
    let mut out = r.score_caveats.clone();
    for c in r.headlines.iter().flat_map(|h| &h.caveats) {
        if !out.contains(c) {
            out.push(c.clone());
        }
    }
    out
}

/// The "Hardware: ..." line of a series (shown in the series header's hover).
fn hardware_line(hw: &store::HardwareKey) -> String {
    let mut parts = vec![hw.cpu.clone()];
    parts.extend(hw.bios.as_ref().map(|b| format!("BIOS {b}")));
    parts.extend(hw.board.as_ref().map(|b| format!("Board {b}")));
    parts.extend(hw.memory.as_ref().map(|m| format!("Memory {m}")));
    format!("Hardware: {}", parts.join(" \u{b7} "))
}

/// The header text of a series: "{workload} · {mode}" (a composite run's role in brackets after the workload), then
/// the verdicts and the flagged thermal verdicts. The full configuration and the hardware are in the hover.
fn series_header(se: &Series, workloads: &[(String, String)]) -> String {
    let a = &se.analysis;
    // The configuration summary starts with the stored mode ("stress" / "bench").
    let mode = crate::history::mode_text(se.config.split(" \u{b7} ").next().unwrap_or_default());
    let mut header = match &se.role {
        None => format!("{} \u{b7} {mode}", workload_name(workloads, &se.workload_id)),
        Some(r) => {
            let name = workload_name(workloads, &se.workload_id);
            let role_workload = workload_name(workloads, &r.workload);
            format!("{name} [{}: {role_workload}, {}/s] \u{b7} {mode}", r.role, r.ops_unit)
        }
    };
    // A benchmark's header adds the flagged verdicts of its headline scores; no thermal verdict applies.
    if is_bench(se) {
        let texts: Vec<String> = bench_verdicts(se)
            .filter(|(_, v)| flagged(v))
            .map(|(t, v)| format!("{}: {}", t.name, long_verdict_text(v)))
            .collect();
        if !texts.is_empty() {
            header.push_str(" \u{2014} ");
            header.push_str(&texts.join("; "));
        }
        return header;
    }
    if !a.verdicts.is_empty() {
        let texts: Vec<String> = a.verdicts.iter().map(long_verdict_text).collect();
        header.push_str(" \u{2014} ");
        header.push_str(&texts.join("; "));
    }
    let flagged: Vec<String> = se
        .thermal
        .iter()
        .flat_map(|t| t.analysis.verdicts.iter().map(move |v| (t, v)))
        .filter(|(_, v)| matches!(verdict_tone(v), Tone::Bad | Tone::Warn))
        .map(|(t, v)| format!("{}: {}", t.subject, long_verdict_text(v)))
        .collect();
    if !flagged.is_empty() {
        header.push_str(if a.verdicts.is_empty() { " \u{2014} " } else { "; " });
        header.push_str(&flagged.join("; "));
    }
    header
}

/// `headers` with " #k" appended to the k-th occurrence (k = 2, 3, ...) of a text seen before; the first of each stays.
fn number_duplicates(headers: Vec<String>) -> Vec<String> {
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    headers
        .into_iter()
        .map(|h| {
            let k = counts.entry(h.clone()).or_insert(0);
            *k += 1;
            if *k == 1 { h } else { format!("{h} #{k}") }
        })
        .collect()
}

/// The line naming the runs a headline trend left out because they have no score, worded like the CLI's: "Single-thread:
/// left out: 2 runs without a score: run 12 (no data), run 15 (not supported)"; `None` when nothing was left out.
fn left_out_text(t: &store::HeadlineTrend) -> Option<String> {
    if t.left_out.is_empty() {
        return None;
    }
    let count = match t.left_out.len() {
        1 => "1 run".to_string(),
        n => format!("{n} runs"),
    };
    let list: Vec<String> = t.left_out.iter().map(|l| format!("run {} ({})", l.run_id, l.reason)).collect();
    Some(format!("{}: left out: {count} without a score: {}", t.name, list.join(", ")))
}

fn series_ui(
    ui: &mut egui::Ui,
    se: &Series,
    header: String,
    ordinal: usize,
    n_series: usize,
    interval_days: f64,
    workloads: &[(String, String)],
) {
    let hw = &se.hardware;
    let sid = egui::Id::unique((
        "track-series",
        &se.workload_id,
        &se.config,
        &hw.cpu,
        &hw.bios,
        &hw.board,
        &hw.memory,
        se.role.as_ref().map(|r| r.role.as_str()),
        ordinal,
    ));
    let a = &se.analysis;
    let collapsing = egui::CollapsingHeader::new(header).id_salt(sid).default_open(default_open(se, n_series));
    let section = collapsing.show(ui, |ui| {
        if let (Some(first), Some(last)) = (se.runs.first(), se.runs.last()) {
            let n = se.runs.len();
            ui.label(format!(
                "{n} {} · {} → {} · last run {:.1} days ago",
                if n == 1 { "run" } else { "runs" },
                local_date(&first.started_at),
                local_date(&last.started_at),
                se.last_run_age_days
            ));
            if !last.headlines.is_empty() {
                // A benchmark series shows its latest headline scores here and its trends below.
                let line = ui.label(format!("Latest scores {}", store::series_headlines_cell(&last.headlines)));
                let caveats = run_caveats(last);
                if !caveats.is_empty() {
                    line.on_hover_text(format!("Caveats: {}", caveats.join(", ")));
                }
            } else if let Some(v) = last.score {
                let line = ui.label(format!("Latest score {}", store::score::score_cell(v, &last.score_caveats)));
                if !last.score_caveats.is_empty() {
                    line.on_hover_text(format!("Caveats: {}", last.score_caveats.join(", ")));
                }
            }
        }
        if is_bench(se) {
            if !se.headline_trends.is_empty() {
                egui::Grid::new(sid.with("headline-trends")).striped(true).show(ui, |ui| {
                    for h in ["Score", "Runs", "Change", "Trend"] {
                        ui.strong(h);
                    }
                    ui.end_row();
                    for t in &se.headline_trends {
                        ui.label(&t.name);
                        if t.not_supported {
                            for cell in ["\u{2014}", "\u{2014}", store::score::NOT_SUPPORTED] {
                                ui.label(cell);
                            }
                        } else {
                            ui.label(t.metric.n.to_string());
                            ui.label(change_text(&t.metric, "%", false));
                            ui.label(trend_text(t.metric.verdict.map_or("n/a", |v| v.key())));
                        }
                        ui.end_row();
                    }
                });
            }
            // Runs without a score are left out of a headline's trend; say which (information, not a verdict).
            for text in se.headline_trends.iter().filter_map(left_out_text) {
                ui.label(text);
            }
            // The flagged verdicts are already in the header; only the others (stable, improved, too little data)
            // are shown here.
            for (t, v) in bench_verdicts(se).filter(|(_, v)| !flagged(v)) {
                ui.colored_label(tone_colour(ui, v), format!("{}: {}", t.name, long_verdict_text(v)));
            }
            link_and_overdue_ui(ui, se, interval_days);
            return;
        }
        egui::Grid::new(sid.with("metrics")).striped(true).show(ui, |ui| {
            for h in ["Metric", "Runs", "Change", "Trend"] {
                ui.strong(h);
            }
            ui.end_row();
            let rows: [(&str, &Metric, &str, bool); 4] = [
                ("Throughput", &a.ops, "%", false),
                ("Clock (MHz)", &a.clock, "%", false),
                ("Ops/MHz", &a.ops_per_mhz, "%", false),
                ("Stretch", &a.stretch, "pp", true),
            ];
            for (name, m, unit, negate) in rows {
                ui.label(name);
                ui.label(m.n.to_string());
                ui.label(change_text(m, unit, negate));
                ui.label(trend_text(m.verdict.map_or("n/a", |v| v.key())));
                ui.end_row();
            }
            for t in &se.thermal {
                let m = &t.analysis.c_per_w;
                ui.label(format!("°C/W ({})", t.subject));
                ui.label(m.n.to_string());
                ui.label(change_text(m, "%", false));
                ui.label(trend_text(m.verdict.map_or("n/a", |v| v.key())));
                ui.end_row();
            }
        });
        // The series verdicts and the flagged thermal ones are already in the header; only the unflagged thermal
        // verdicts (stable / improved) are shown here.
        for t in &se.thermal {
            for v in t.analysis.verdicts.iter().filter(|v| !matches!(verdict_tone(v), Tone::Bad | Tone::Warn)) {
                ui.colored_label(tone_colour(ui, v), format!("{}: {}", t.subject, long_verdict_text(v)));
            }
            if t.excluded > 0 {
                ui.colored_label(
                    theme::muted(ui),
                    format!(
                        "{}: {} {} without a steady idle baseline",
                        t.subject,
                        t.excluded,
                        if t.excluded == 1 { "run" } else { "runs" }
                    ),
                );
            }
        }
        if let Some(note) = &se.clock_note {
            ui.colored_label(theme::muted(ui), note);
        }
        link_and_overdue_ui(ui, se, interval_days);
        if se.runs.len() >= 2 {
            chart(ui, se, sid);
        }
    });
    section.header_response.on_hover_text(format!(
        "{}\n{}\n{}",
        workload_hover(workloads, &se.workload_id),
        se.config,
        hardware_line(hw)
    ));
}

/// The PCIe link note and the "Re-run due" line of a series.
fn link_and_overdue_ui(ui: &mut egui::Ui, se: &Series, interval_days: f64) {
    if let Some(note) = &se.link_note {
        ui.colored_label(theme::warn(ui), note);
    }
    if se.overdue {
        ui.colored_label(theme::warn(ui), format!("Re-run due (every {interval_days} days)"));
    }
}

fn chart(ui: &mut egui::Ui, se: &Series, sid: egui::Id) {
    let muted = theme::muted(ui);
    let lines = norm_lines(se);
    Plot::new(sid.with("chart"))
        .height(CHART_HEIGHT)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .legend(Legend::default())
        .x_axis_label("Days")
        .y_axis_label("% of first run")
        .show(ui, |plot_ui| {
            plot_ui.hline(HLine::new("100 %", 100.0).color(muted));
            let named = [("Throughput", lines.ops), ("Clock (MHz)", lines.clock), ("Ops/MHz", lines.ops_per_mhz)];
            for (k, (name, pts)) in named.into_iter().enumerate() {
                if pts.is_empty() {
                    continue;
                }
                let color = theme::series(k);
                plot_ui.line(Line::new(name, PlotPoints::new(pts.clone())).color(color));
                plot_ui.points(Points::new(name, PlotPoints::new(pts)).color(color).radius(2.5));
            }
        });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use analysis::drift::{DriftVerdict, Trend};
    use analysis::longitudinal::{Point, analyze};
    use store::{HardwareKey, SeriesRun};

    #[test]
    fn days_text_and_parse() {
        assert_eq!(days_text(0.0), "off");
        assert_eq!(days_text(7.0), "7 days");
        assert_eq!(days_text(0.5), "0.5 days");
        assert_eq!(parse_days("off"), Some(0.0));
        assert_eq!(parse_days("14 days"), Some(14.0));
        assert_eq!(parse_days("14"), Some(14.0));
        assert_eq!(parse_days("x"), None);
    }

    fn point(id: i64, days: f64, ops: f64, clock: Option<f64>) -> Point {
        Point {
            run_id: id,
            days,
            ops_per_sec: ops,
            clock_mhz: clock,
            ops_per_mhz: clock.map(|c| ops / c),
            stretch_pct: None,
        }
    }

    fn series_of(workload: &str, pts: Vec<Point>, overdue: bool) -> Series {
        let analysis = analyze(&pts, &LongParams::default());
        Series {
            workload_id: workload.into(),
            config: "bench".into(),
            hardware: HardwareKey { cpu: "CPU".into(), bios: None, board: None, memory: None },
            runs: pts
                .into_iter()
                .map(|p| SeriesRun { run_id: p.run_id, started_at: "2026-01-01T00:00:00Z".into(), point: p, score: None, score_caveats: Vec::new(), headlines: Vec::new() })
                .collect(),
            analysis,
            last_run_age_days: 10.0,
            overdue,
            clock_note: None,
            link_note: None,
            thermal: vec![],
            role: None,
            headline_trends: Vec::new(),
        }
    }

    fn two(workload: &str, overdue: bool) -> Series {
        series_of(workload, vec![point(1, 0.0, 100.0, Some(4000.0)), point(2, 1.0, 100.0, Some(4000.0))], overdue)
    }

    fn report(series: Vec<Series>) -> TrackReport {
        TrackReport { label: "baseline".into(), series, notes: Vec::new(), skipped: Vec::new() }
    }

    fn metric_with(total_pct: Option<f64>) -> Metric {
        Metric {
            n: 3,
            trend: total_pct.map(|t| Trend { n: 3, slope: 0.0, slope_pct_per_step: 0.0, total_pct: t, t: 0.0, df: 1.0 }),
            verdict: total_pct.map(|_| DriftVerdict::Stable),
        }
    }

    #[test]
    fn tones_cover_all_variants() {
        use LongVerdict::*;
        assert_eq!(verdict_tone(&SameClockDrop), Tone::Bad);
        for v in [ClockDrop, ClockUnknownDrop, EfficiencyDrop, StretchRising, CoolingDegrading] {
            assert_eq!(verdict_tone(&v), Tone::Warn);
        }
        for v in [Unconfirmed, Insufficient { n: 1, need: 3 }, ShortSpan { days: 0.5, need_days: 1.0 }] {
            assert_eq!(verdict_tone(&v), Tone::Muted);
        }
        for v in [Improved, Stable, CoolingImproved] {
            assert_eq!(verdict_tone(&v), Tone::Good);
        }
    }

    #[test]
    fn change_text_formats() {
        let m = metric_with(Some(1.234));
        assert_eq!(change_text(&m, "%", false), "+1.23 %");
        assert_eq!(change_text(&m, "pp", true), "-1.23 pp");
        assert_eq!(change_text(&metric_with(None), "%", false), "n/a");
    }

    #[test]
    fn norm_lines_use_first_present_positive_value() {
        let se = series_of(
            "w",
            vec![point(1, 0.0, 0.0, None), point(2, 1.0, 50.0, Some(2000.0)), point(3, 2.0, 100.0, Some(1000.0))],
            false,
        );
        let l = norm_lines(&se);
        // ops base 0.0 is not usable: the line starts at the first positive value
        assert_eq!(l.ops, vec![[1.0, 100.0], [2.0, 200.0]]);
        // clock is absent on the 1st point: base is the 2nd
        assert_eq!(l.clock, vec![[1.0, 100.0], [2.0, 50.0]]);
        assert_eq!(l.ops_per_mhz.len(), 2);
        assert!((l.ops_per_mhz[0][1] - 100.0).abs() < 1e-9);
        let zero = series_of("w", vec![point(1, 0.0, 0.0, None), point(2, 1.0, 0.0, None)], false);
        assert!(norm_lines(&zero).ops.is_empty());
    }

    #[test]
    fn overdue_summary_dedups_and_truncates() {
        assert_eq!(overdue_summary(&report(vec![two("a", false)]), &[]), None);
        let r = report(vec![two("cpu.x", true), two("cpu.x", true), two("mem.y", true), two("z", false)]);
        assert_eq!(overdue_summary(&r, &[]).as_deref(), Some("Re-run baseline: cpu.x, mem.y"));
        let names = [("cpu.x".to_string(), "Mixed integer".to_string())];
        assert_eq!(overdue_summary(&r, &names).as_deref(), Some("Re-run baseline: Mixed integer, mem.y"));
        let five = report((1..=5).map(|i| two(&format!("w{i}"), true)).collect());
        assert_eq!(overdue_summary(&five, &[]).as_deref(), Some("Re-run baseline: w1, w2, w3 (+2 more)"));
    }

    #[test]
    fn overdue_summary_suffixes_only_benchmark_series() {
        let r = report(vec![two("cpu.x", true), two("bench.memory", true)]);
        let names = [("cpu.x".to_string(), "Mixed integer".to_string()), ("bench.memory".to_string(), "Memory".to_string())];
        assert_eq!(overdue_summary(&r, &names).as_deref(), Some("Re-run baseline: Mixed integer, Memory benchmark"));
    }

    #[test]
    fn default_open_rules() {
        let calm = two("a", false);
        assert!(default_open(&calm, 1));
        assert!(!default_open(&calm, 2));
        assert!(default_open(&two("a", true), 2));
        let mut rising = two("a", false);
        rising.analysis.verdicts = vec![LongVerdict::StretchRising];
        assert!(default_open(&rising, 2));
    }

    fn thermal_with(verdict: LongVerdict) -> store::ThermalSeries {
        use analysis::longitudinal::{ThermalAnalysis, ThermalPoint};
        store::ThermalSeries {
            subject: "CPU package".into(),
            runs: vec![ThermalPoint {
                run_id: 1,
                days: 0.0,
                c_per_w: 0.3,
                steady_temp_c: 70.0,
                steady_power_w: Some(120.0),
                time_to_steady_s: None,
            }],
            analysis: ThermalAnalysis { c_per_w: metric_with(Some(12.0)), verdicts: vec![verdict] },
            excluded: 0,
        }
    }

    #[test]
    fn cooling_degrading_opens_a_collapsed_series() {
        let mut hot = two("a", false);
        hot.thermal = vec![thermal_with(LongVerdict::CoolingDegrading)];
        assert!(default_open(&hot, 2));
        let mut fine = two("b", false);
        fine.thermal = vec![thermal_with(LongVerdict::CoolingImproved)];
        assert!(!default_open(&fine, 2));
        let mut quiet = two("c", false);
        quiet.thermal = vec![thermal_with(LongVerdict::Insufficient { n: 2, need: 3 })];
        assert!(!default_open(&quiet, 2));
    }

    #[test]
    fn overdue_check_never_creates_the_db() {
        let dir = std::env::temp_dir().join(format!("sb-track-{}", std::process::id()));
        let db = dir.join("none.db");
        assert_eq!(overdue_check(&db, "baseline", 7.0, Utc::now(), &[]), None);
        assert!(!db.exists());
        assert!(!dir.exists());
        assert_eq!(overdue_check(&db, "baseline", 0.0, Utc::now(), &[]), None);
    }

    #[test]
    fn trend_cells_use_words_and_pass_unknown_keys_through() {
        for (key, text) in [
            ("down", "Down"),
            ("down_unconfirmed", "Down?"),
            ("up", "Up"),
            ("up_unconfirmed", "Up?"),
            ("stable", "Stable"),
            ("n/a", "\u{2013}"),
            ("sideways", "sideways"),
        ] {
            assert_eq!(trend_text(key), text);
        }
    }

    #[test]
    fn empty_text_cases() {
        let mut r = report(Vec::new());
        assert!(empty_text(&r).starts_with("No runs labelled \"baseline\""), "{}", empty_text(&r));
        r.skipped = vec!["run 3: no samples".into()];
        assert_eq!(empty_text(&r), "No usable runs labelled \"baseline\".");
    }

    /// Draws `show_report` for `r` in a headless frame (twice, like the integration tests).
    fn draw(r: &TrackReport) {
        let ctx = egui::Context::default();
        let _ = crate::fonts::install(&ctx);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0))),
            ..Default::default()
        };
        let workloads = [("cpu.x".to_string(), "Mixed integer".to_string())];
        for _ in 0..2 {
            ctx.run_ui(input.clone(), |ui| show_report(ui, r, 7.0, &workloads)).drop_without_applying_deltas();
        }
    }

    #[test]
    fn show_report_draws_series_lines() {
        draw(&report(vec![two("cpu.x", false)]));
        let mut se = two("cpu.x", true);
        let last = se.runs.last_mut().unwrap();
        last.score = Some(1.5);
        last.score_caveats = vec!["errors".into()];
        let mut r = report(vec![se]);
        r.skipped = vec!["run 9: unfinished".into()];
        draw(&r);
    }

    fn series_head(name: &str, score: Option<f64>, caveats: &[&str], not_supported: bool) -> store::SeriesHeadline {
        store::SeriesHeadline {
            key: name.to_lowercase(),
            name: name.into(),
            score,
            caveats: caveats.iter().map(|c| c.to_string()).collect(),
            not_supported,
            no_score: None,
        }
    }

    /// The text lines `show_report` draws for `r` (one series, so it is open).
    fn lines_of(r: &TrackReport) -> Vec<String> {
        let workloads = [
            ("bench.cpu".to_string(), "CPU".to_string()),
            ("cpu.x".to_string(), "Mixed integer".to_string()),
        ];
        crate::monitor::test_text::rendered_lines(1200.0, |ui| show_report(ui, r, 7.0, &workloads))
    }

    /// A two-run series of `workload` whose summed rate is 123,456,789 and whose clock moves, with a verdict and a
    /// clock note (the things a rate trend would produce).
    fn rate_series(workload: &str) -> Series {
        let mut se = series_of(
            workload,
            vec![point(1, 0.0, 123_456_789.0, Some(4000.0)), point(2, 1.0, 100_000_000.0, Some(4100.0))],
            false,
        );
        se.analysis.verdicts = vec![LongVerdict::StretchRising];
        se.clock_note = Some("the clock explains the change".into());
        se
    }

    fn trend_of(key: &str, name: &str, scores: &[f64], not_supported: bool) -> store::HeadlineTrend {
        let pts: Vec<(f64, f64)> = scores.iter().enumerate().map(|(i, v)| (i as f64 * 7.0, *v)).collect();
        let (metric, verdict) = analysis::longitudinal::analyze_score(&pts, &LongParams::default());
        let (metric, verdict) =
            if not_supported { (Metric { n: 0, trend: None, verdict: None }, None) } else { (metric, Some(verdict)) };
        let left_out = Vec::new();
        store::HeadlineTrend { key: key.into(), name: name.into(), not_supported, metric, verdict, left_out }
    }

    /// A two-run `bench.cpu` series, like `rate_series`, with the headline trends of a real five-run series: Single-thread
    /// falls, Multi-thread is flat and Ray tracing is not supported.
    fn bench_series_with_trends() -> Series {
        let mut se = rate_series("bench.cpu");
        se.analysis.verdicts.clear();
        se.runs.last_mut().unwrap().headlines = vec![series_head("Single-thread", Some(1234.0), &[], false)];
        se.headline_trends = vec![
            trend_of("single", "Single-thread", &[10_000.0, 9_900.0, 9_790.0, 9_700.0, 9_500.0], false),
            trend_of("multi", "Multi-thread", &[20_000.0, 20_010.0, 19_990.0, 20_005.0, 19_995.0], false),
            trend_of("ray", "Ray tracing", &[], true),
        ];
        se
    }

    #[test]
    fn a_benchmark_series_shows_one_trend_per_headline_and_none_of_the_summed_rate_rows() {
        let mut se = bench_series_with_trends();
        // Everything a stress trend view would draw: sensor trends, thermal data and verdicts, notes.
        se.thermal = vec![thermal_with(LongVerdict::CoolingDegrading), thermal_with(LongVerdict::CoolingImproved)];
        se.link_note = Some("the link is slow".into());
        se.overdue = true;
        assert!(se.runs.iter().all(|r| r.point.clock_mhz.is_some()), "the fixture has clock data");
        let lines = lines_of(&report(vec![se]));
        let has = |t: &str| lines.iter().any(|l| l == t);
        // The falling headline is flagged in the header (and not repeated in the body).
        assert!(has("CPU \u{b7} Bench \u{2014} Single-thread: score falling"), "{lines:?}");
        assert!(!has("Single-thread: score falling"), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("2 runs \u{b7} ")), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Latest scores Single-thread ")), "{lines:?}");
        // The trend grid: one row per headline, its own words.
        for t in ["Score", "Runs", "Change", "Trend", "Single-thread", "Multi-thread", "Ray tracing"] {
            assert!(has(t), "{t} in {lines:?}");
        }
        assert!(has("-4.79 %") && has("Down"), "{lines:?}");
        assert!(has("Stable"), "{lines:?}");
        assert!(has(store::score::NOT_SUPPORTED), "{lines:?}");
        // The not-flagged verdict has a line of its own; a not-supported headline has none.
        assert!(has("Multi-thread: stable"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Ray tracing:")), "{lines:?}");
        // Still nothing derived from the summed rate: no rate rows, no thermal rows or verdicts, no clock note.
        for t in ["Metric", "Throughput", "Clock (MHz)", "Ops/MHz", "Stretch", "the clock explains the change"] {
            assert!(!lines.iter().any(|l| l.contains(t)), "{t} in {lines:?}");
        }
        assert!(!lines.iter().any(|l| l.contains("CPU package") || l.contains("°C/W")), "{lines:?}");
        // The link note and the overdue line are shown for a benchmark like for any other series.
        assert!(has("the link is slow") && has("Re-run due (every 7 days)"), "{lines:?}");
        assert!(!has("Days"), "no chart: {lines:?}");
    }

    #[test]
    fn a_benchmark_series_without_a_flagged_headline_keeps_a_plain_header_and_only_an_overdue_series_nags() {
        let mut se = bench_series_with_trends();
        se.headline_trends.remove(0);
        let lines = lines_of(&report(vec![se.clone()]));
        assert!(lines.iter().any(|l| l == "CPU \u{b7} Bench"), "the plain header: {lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Re-run due")), "{lines:?}");
        // The header of a series with a falling headline opens a collapsed section; a calm one does not.
        assert!(!default_open(&se, 2));
        se.overdue = true;
        assert!(default_open(&se, 2));
        let mut falling = bench_series_with_trends();
        assert!(default_open(&falling, 2));
        falling.headline_trends[0].verdict = Some(LongVerdict::Unconfirmed);
        assert!(!default_open(&falling, 2));
        // A series without any headline trend (an older report) draws no grid and nothing else changes.
        let mut bare = bench_series_with_trends();
        bare.headline_trends.clear();
        let lines = lines_of(&report(vec![bare]));
        assert!(!lines.iter().any(|l| l == "Score" || l == "Runs"), "{lines:?}");
    }

    fn left_out_run(run_id: store::RunId, reason: &str) -> store::LeftOutRun {
        store::LeftOutRun { run_id, reason: reason.into() }
    }

    #[test]
    fn left_out_text_names_the_runs_like_the_cli() {
        let mut t = trend_of("single", "Single-thread", &[10_000.0, 9_900.0, 9_790.0], false);
        assert_eq!(left_out_text(&t), None);
        t.left_out = vec![left_out_run(15, "no reference (v2)")];
        assert_eq!(
            left_out_text(&t).as_deref(),
            Some("Single-thread: left out: 1 run without a score: run 15 (no reference (v2))")
        );
        t.left_out = vec![left_out_run(12, "no data"), left_out_run(15, "not supported")];
        assert_eq!(
            left_out_text(&t).as_deref(),
            Some("Single-thread: left out: 2 runs without a score: run 12 (no data), run 15 (not supported)")
        );
    }

    #[test]
    fn a_benchmark_series_names_the_runs_a_trend_left_out_and_changes_nothing_else() {
        let line = "Single-thread: left out: 2 runs without a score: run 12 (no data), run 15 (not supported)";
        let plain = bench_series_with_trends();
        let before = lines_of(&report(vec![plain.clone()]));
        assert!(!before.iter().any(|l| l.contains("left out")), "{before:?}");
        let mut se = plain;
        se.headline_trends[0].left_out = vec![left_out_run(12, "no data"), left_out_run(15, "not supported")];
        let after = lines_of(&report(vec![se]));
        assert_eq!(after.iter().filter(|l| l.as_str() == line).count(), 1, "{after:?}");
        assert_eq!(after.iter().filter(|l| l.contains("left out")).count(), 1, "{after:?}");
        let stripped: Vec<String> = after.into_iter().filter(|l| !l.contains("left out")).collect();
        assert_eq!(stripped, before);
    }

    #[test]
    fn a_falling_headline_is_bad() {
        assert_eq!(verdict_tone(&LongVerdict::ScoreFalling), Tone::Bad);
    }

    #[test]
    fn headline_caveats_star_the_latest_scores_and_show_the_legend_and_the_hover_caveats() {
        let mut se = two("bench.cpu", false);
        se.runs.last_mut().unwrap().headlines = vec![
            series_head("Single-thread", Some(1234.0), &["errors"], false),
            series_head("Multi-thread", Some(9876.0), &["errors", "custom settings"], false),
        ];
        assert!(latest_score_starred(&se));
        assert_eq!(run_caveats(se.runs.last().unwrap()), ["errors", "custom settings"], "each once, in order");
        let lines = lines_of(&report(vec![se.clone()]));
        assert!(lines.iter().any(|l| l == store::score::CAVEAT_LEGEND), "{lines:?}");
        // No caveat on any headline: no star, no legend.
        for h in &mut se.runs.last_mut().unwrap().headlines {
            h.caveats.clear();
        }
        assert!(!latest_score_starred(&se));
        let lines = lines_of(&report(vec![se]));
        assert!(!lines.iter().any(|l| l == store::score::CAVEAT_LEGEND), "{lines:?}");
    }

    #[test]
    fn the_same_series_of_another_workload_keeps_its_rate_rows_chart_verdict_and_note() {
        let lines = lines_of(&report(vec![rate_series("cpu.x")]));
        for t in ["Throughput", "Ops/MHz", "Clock (MHz)", "Metric"] {
            assert!(lines.iter().any(|l| l == t), "{t} in {lines:?}");
        }
        assert!(lines.iter().any(|l| l.contains("the clock explains")), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Mixed integer \u{b7} Bench \u{2014} ")), "{lines:?}");
        let n = norm_lines(&rate_series("cpu.x"));
        assert!(n.ops.len() == 2 && n.ops_per_mhz.len() == 2 && n.clock.len() == 2);
    }

    #[test]
    fn a_benchmark_series_shows_the_headline_scores_of_its_latest_run_and_a_trend_row_per_headline() {
        let mut se = two("bench.cpu", false);
        se.runs.last_mut().unwrap().headlines =
            vec![
                series_head("Single-thread", Some(1234.0), &["errors"], false),
                series_head("Multi-thread", Some(9876.0), &[], false),
            ];
        let want = format!("Latest scores {}", store::series_headlines_cell(&se.runs[1].headlines));
        assert!(want.contains("Single-thread") && want.contains("Multi-thread"), "{want}");
        let lines = lines_of(&report(vec![se.clone()]));
        assert!(lines.contains(&want), "{want} not in {lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Latest score ")), "{lines:?}");
        // Every headline unsupported reads as one phrase, not as a row of dashes.
        se.runs.last_mut().unwrap().headlines = vec![series_head("Single-thread", None, &[], true)];
        let lines = lines_of(&report(vec![se.clone()]));
        let want = format!("Latest scores {}", store::score::NOT_SUPPORTED);
        assert!(lines.contains(&want), "{want} not in {lines:?}");
        // Its trend row says so as well, with no verdict line.
        se.headline_trends = vec![trend_of("single", "Single-thread", &[], true)];
        let lines = lines_of(&report(vec![se]));
        assert!(lines.iter().any(|l| l == "Single-thread"), "{lines:?}");
        assert!(lines.iter().filter(|l| *l == store::score::NOT_SUPPORTED).count() == 1, "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Single-thread:")), "{lines:?}");
    }

    #[test]
    fn latest_score_starred_follows_the_last_run_caveats() {
        let mut se = two("cpu.x", false);
        assert!(!latest_score_starred(&se));
        let last = se.runs.last_mut().unwrap();
        last.score = Some(1.5);
        assert!(!latest_score_starred(&se));
        se.runs.last_mut().unwrap().score_caveats = vec!["errors".into()];
        assert!(latest_score_starred(&se));
    }

    #[test]
    fn local_date_is_ten_chars() {
        assert_eq!(local_date("garbage").len(), 7);
        let d = local_date("2026-01-01T12:00:00Z");
        assert_eq!(d.len(), 10);
        assert!(d.starts_with("2026-0") || d.starts_with("2025-12"), "{d}");
    }

    #[test]
    fn request_reflects_filters() {
        let v = TrackView::new();
        let now = Utc::now();
        let r = v.request(0.0, now);
        assert_eq!(r.max_age_days, None);
        assert_eq!(r.label, "baseline");
        assert_eq!(r.last, DEFAULT_LAST);
        assert_eq!(DEFAULT_LAST, 30);
        assert!(r.mode.is_none() && r.workload_id.is_none() && !r.include_failed);
        assert_eq!(v.request(7.0, now).max_age_days, Some(7.0));
        assert_eq!(TrackView::params(), LongParams::default());
    }

    #[test]
    fn header_suffixes_duplicates() {
        let h = |s: &str| s.to_string();
        let same = number_duplicates(vec![h("A · Bench"), h("B · Bench"), h("A · Bench"), h("A · Bench")]);
        assert_eq!(same, ["A · Bench", "B · Bench", "A · Bench #2", "A · Bench #3"]);
        assert_eq!(number_duplicates(vec![h("x"), h("y")]), ["x", "y"]);
        assert!(number_duplicates(Vec::new()).is_empty());
    }

    #[test]
    fn series_header_reads_workload_and_mode() {
        let names = [("cpu.x".to_string(), "Mixed integer".to_string())];
        let mut se = two("cpu.x", false);
        se.analysis.verdicts.clear();
        assert_eq!(series_header(&se, &names), "Mixed integer · Bench");
        let mut stress = two("cpu.x", false);
        stress.analysis.verdicts.clear();
        stress.config = "stress · threads 8 · pinning none".into();
        assert_eq!(series_header(&stress, &names), "Mixed integer · Stress");
        // The configuration and the hardware are in the hover text, not the header.
        assert!(!series_header(&stress, &names).contains("threads"));
        assert_eq!(hardware_line(&se.hardware), "Hardware: CPU");
        let mut flagged = two("cpu.x", false);
        flagged.analysis.verdicts = vec![LongVerdict::StretchRising];
        assert!(series_header(&flagged, &names).starts_with("Mixed integer · Bench — "), "{}", series_header(&flagged, &names));
    }

    #[test]
    fn overdue_summary_names_an_overdue_benchmark_series() {
        let mut se = bench_series_with_trends();
        assert_eq!(overdue_summary(&report(vec![se.clone()]), &[]), None);
        se.overdue = true;
        let names = [("bench.cpu".to_string(), "CPU".to_string())];
        assert_eq!(overdue_summary(&report(vec![se.clone()]), &names).as_deref(), Some("Re-run baseline: CPU benchmark"));
        assert_eq!(overdue_summary(&report(vec![se]), &[]).as_deref(), Some("Re-run baseline: bench.cpu benchmark"));
    }

    /// Records a finished `bench.memory` run labelled `label` that started at `at`, every part at `rate` times its
    /// reference throughput.
    pub(crate) fn record_bench_memory(db: &Path, label: &str, at: DateTime<Utc>, rate: f64) {
        use engine::{PartSummary, RepeatSummary, RunEvent, RunSpec, RunStatus};
        use serde_json::json;
        let def = analysis::bench::bench_def("bench.memory").unwrap();
        let mut store = Store::open(db).unwrap();
        let mut spec = RunSpec::new(def.id, workload_api::Mode::Bench);
        spec.label = Some(label.into());
        let descriptor = workload_api::Descriptor {
            id: def.id.into(),
            version: def.version.into(),
            class: workload_api::WorkloadClass::Memory,
            name: "bench".into(),
            description: "bench".into(),
            stresses: Vec::new(),
            params_schema: json!({"type": "object"}),
            default_params: json!({}),
            ops_unit: "mixed".into(),
            requirements: workload_api::Requirements::default(),
            contract_version: workload_api::CONTRACT_VERSION,
        };
        let mut rec = store.recorder();
        rec.record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: at,
            spec,
            descriptor,
            resolved_params: json!({}),
            threads: 4,
            channels: Vec::new(),
            system: engine::SystemInfo { schema: 1, ..engine::SystemInfo::default() },
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .unwrap();
        let repeats: Vec<RepeatSummary> = (0..3u32)
            .map(|i| {
                let parts: Vec<PartSummary> = def
                    .parts
                    .iter()
                    .map(|p| {
                        let (rid, version, variant) = p.reference;
                        let row = analysis::score::reference_variant(rid, version, variant).expect("a reference row");
                        let ops_per_sec = row.ops_per_sec * rate * (1.0 + f64::from(i) * 0.001);
                        PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec }
                    })
                    .collect();
                RepeatSummary {
                    repeat: i,
                    wall_ns: 1,
                    busy_ns: 1,
                    ops: 1,
                    bytes: 0,
                    ops_per_sec: parts.iter().map(|p| p.ops_per_sec).sum(),
                    iterations: 1,
                    errors: 0,
                    parts,
                    skipped_parts: Vec::new(),
                }
            })
            .collect();
        rec.record(&RunEvent::Finished(engine::RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 3,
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
    }

    /// The nav-bar path: the reminder the app computes from the store with the workload list it builds from the
    /// registered descriptors (`app::workload_names`), which lists the benchmarks under their display names.
    #[test]
    fn the_nav_bar_reminder_of_an_overdue_benchmark_names_it_as_a_benchmark() {
        let db = std::env::temp_dir().join(format!("sb-track-bench-{}.db", uuid::Uuid::new_v4()));
        let now = Utc::now();
        record_bench_memory(&db, DEFAULT_TRACK_LABEL, now - chrono::Duration::days(30), 1.0);
        // Built the way `GuiApp::refresh_reminder` does: the registry's descriptors, no plugin labels.
        let ctrl = crate::controller::RunController::new(crate::controller::default_registry().unwrap());
        let workloads = crate::app::workload_names(&ctrl.descriptors(), &std::collections::BTreeMap::new());
        let overdue = overdue_check(&db, DEFAULT_TRACK_LABEL, 7.0, now, &workloads);
        let fresh = overdue_check(&db, DEFAULT_TRACK_LABEL, 60.0, now, &workloads);
        let other_label = overdue_check(&db, "nightly", 7.0, now, &workloads);
        for ext in ["", "-wal", "-shm"] {
            let mut p = db.clone().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
        assert_eq!(workload_name(&workloads, "bench.memory"), "Memory");
        assert_eq!(overdue.as_deref(), Some("Re-run baseline: Memory benchmark"));
        assert_eq!(fresh, None);
        assert_eq!(other_label, None);
    }

    /// A real benchmark series from the store, drawn by the view: its trend rows, header verdicts and no overall row.
    #[test]
    fn track_renders_a_benchmark_series_from_the_store() {
        let db = std::env::temp_dir().join(format!("sb-track-render-{}.db", uuid::Uuid::new_v4()));
        let now = Utc::now();
        for (days, rate) in [(21, 1.0), (14, 0.95), (7, 0.90), (1, 0.85)] {
            record_bench_memory(&db, DEFAULT_TRACK_LABEL, now - chrono::Duration::days(days), rate);
        }
        let workloads = [("bench.memory".to_string(), "Memory".to_string())];
        let mut view = TrackView::new();
        view.recompute(&db, 7.0, now);
        let lines = crate::monitor::test_text::rendered_lines(1200.0, |ui| {
            view.ui(ui, &db, &mut 7.0, &workloads);
        });
        for ext in ["", "-wal", "-shm"] {
            let mut p = db.clone().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
        let def = analysis::bench::bench_def("bench.memory").unwrap();
        let names: Vec<&str> = def.groups.iter().map(|g| g.name).collect();
        assert!(!names.is_empty());
        // One trend row per headline, every one falling; no overall row.
        for name in &names {
            assert_eq!(lines.iter().filter(|l| l == name).count(), 1, "{name} in {lines:?}");
        }
        assert!(!lines.iter().any(|l| l.starts_with("Overall")), "{lines:?}");
        let falling: Vec<String> = names.iter().map(|n| format!("{n}: score falling")).collect();
        let header = format!("Memory \u{b7} Bench \u{2014} {}", falling.join("; "));
        assert!(lines.contains(&header), "{header} not in {lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("4 runs \u{b7} ")), "{lines:?}");
    }

    fn remove_db(db: &Path) {
        for ext in ["", "-wal", "-shm"] {
            let mut p = db.to_path_buf().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
    }

    /// The query runs on a worker: starting it returns at once, the old state stays until it lands, and the report
    /// is the one the synchronous path computes.
    #[test]
    fn track_query_runs_off_the_ui_thread() {
        let db = std::env::temp_dir().join(format!("sb-track-job-{}.db", uuid::Uuid::new_v4()));
        let now = Utc::now();
        for (days, rate) in [(14, 1.0), (7, 0.95), (1, 0.90)] {
            record_bench_memory(&db, DEFAULT_TRACK_LABEL, now - chrono::Duration::days(days), rate);
        }
        let mut view = TrackView::new();
        view.delay = std::time::Duration::from_secs(2);
        let t0 = std::time::Instant::now();
        view.start_job(&db, 7.0, now);
        let started_in = t0.elapsed();
        let loading = view.is_loading();
        let polled_early = view.poll();
        let finished = view.wait(std::time::Duration::from_secs(10));
        let mut sync = TrackView::new();
        sync.recompute(&db, 7.0, now);
        let (async_result, sync_result) = (format!("{:?}", view.result()), format!("{:?}", sync.result()));
        let still_loading = view.is_loading();
        remove_db(&db);
        assert!(started_in < std::time::Duration::from_millis(500), "{started_in:?}");
        assert!(loading);
        assert!(!polled_early);
        assert!(finished);
        assert!(!still_loading);
        assert!(matches!(view.result(), Some(Ok(_))), "{async_result}");
        assert_eq!(async_result, sync_result);
    }

    /// A result computed for filters that changed while it ran is dropped (the next frame queries again).
    #[test]
    fn a_track_result_whose_filters_changed_is_dropped() {
        let db = std::env::temp_dir().join(format!("sb-track-drop-{}.db", uuid::Uuid::new_v4()));
        record_bench_memory(&db, DEFAULT_TRACK_LABEL, Utc::now() - chrono::Duration::days(1), 1.0);
        let mut view = TrackView::new();
        view.delay = std::time::Duration::from_millis(300);
        view.start_job(&db, 7.0, Utc::now());
        view.mark_stale();
        let finished = view.wait(std::time::Duration::from_secs(10));
        remove_db(&db);
        assert!(finished);
        assert!(view.result().is_none());
        assert!(view.is_stale());
    }
}
