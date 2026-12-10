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
const DEFAULT_LAST: usize = 30;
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
        LongVerdict::SameClockDrop => Tone::Bad,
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
    let shown = ids.iter().take(MAX_REMINDER_IDS).map(|id| workload_name(workloads, id)).collect::<Vec<_>>().join(", ");
    let more = if ids.len() > MAX_REMINDER_IDS { format!(" (+{} more)", ids.len() - MAX_REMINDER_IDS) } else { String::new() };
    Some(format!("Re-run {}: {shown}{more}", r.label))
}

/// Whether a series' collapsing header starts open.
pub fn default_open(se: &Series, n_series: usize) -> bool {
    n_series == 1
        || se.overdue
        || se.analysis.verdicts.iter().any(|v| matches!(verdict_tone(v), Tone::Bad | Tone::Warn))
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
    include_failed: bool,
    last: usize,
    params: LongParams,
    result: Option<Result<TrackReport, String>>,
    queried_max_age: f64,
    stale: bool,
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
            include_failed: false,
            last: DEFAULT_LAST,
            params: LongParams::default(),
            result: None,
            queried_max_age: 0.0,
            stale: true,
        }
    }

    /// Recompute on the next `ui` call.
    pub fn mark_stale(&mut self) {
        self.stale = true;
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
            include_failed: self.include_failed,
            last: self.last,
            max_age_days: (max_age_days > 0.0).then_some(max_age_days),
            now,
        }
    }

    /// Recomputes the report from the store.
    pub fn recompute(&mut self, db: &Path, max_age_days: f64, now: DateTime<Utc>) {
        self.stale = false;
        self.queried_max_age = max_age_days;
        let req = self.request(max_age_days, now);
        self.result = Some(Store::open(db).and_then(|s| s.track(&req, &self.params)).map_err(|e| e.to_string()));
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
        if self.stale {
            self.recompute(db, *max_age_days, Utc::now());
        }
        ui.horizontal(|ui| {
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
            if ui.checkbox(&mut self.include_failed, "Include failed").changed() {
                self.stale = true;
            }
            ui.label("Last");
            let resp = ui
                .add(egui::DragValue::new(&mut self.last).range(0..=1000))
                .on_hover_text("Newest runs per series (0 = all)");
            if resp.drag_stopped() || resp.lost_focus() {
                self.stale = true;
            }
            if ui.button("Refresh").clicked() {
                self.stale = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Remind after");
            let resp = ui
                .add(egui::DragValue::new(max_age_days).range(0.0..=365.0).speed(0.5).suffix(" days"))
                .on_hover_text("0 = off");
            if resp.drag_stopped() || resp.lost_focus() {
                self.stale = true;
                action.reminder_days_committed = true;
            }
            egui::CollapsingHeader::new("Thresholds").id_salt("track-thresholds").default_open(false).show(ui, |ui| {
                ui.horizontal(|ui| {
                    let p = &mut self.params;
                    let mut changed = false;
                    let mut drag = |ui: &mut egui::Ui, label: &str, v: &mut f64, lo: f64, hi: f64, suffix: &str, tip: &str| {
                        ui.label(label);
                        let r = ui
                            .add(egui::DragValue::new(v).range(lo..=hi).speed(0.1).suffix(suffix))
                            .on_hover_text(tip);
                        changed |= r.drag_stopped() || r.lost_focus();
                    };
                    drag(ui, "Drop", &mut p.drop_pct, 0.1, 50.0, " %", "Throughput change that counts as drift");
                    drag(
                        ui,
                        "Clock tolerance",
                        &mut p.clock_tol_pct,
                        0.0,
                        50.0,
                        " %",
                        "Clock fall above which a drop is put down to the clock",
                    );
                    let tip = "Rise in clock stretch that counts as drift";
                    drag(ui, "Stretch", &mut p.stretch_pp, 0.1, 50.0, " pp", tip);
                    drag(ui, "Min span", &mut p.min_span_days, 0.0, 365.0, " days", "Shortest series span to judge");
                    if changed {
                        self.stale = true;
                    }
                });
            });
        });
        ui.separator();
        egui::ScrollArea::vertical().id_salt("track-scroll").show(ui, |ui| match &self.result {
            None => {}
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
    for (se, ordinal) in seen {
        series_ui(ui, se, ordinal, n, interval_days, workloads);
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

/// Whether the series' latest score carries caveats (its cell then ends with " *").
fn latest_score_starred(se: &Series) -> bool {
    se.runs.last().is_some_and(|l| l.score.is_some() && !l.score_caveats.is_empty())
}

fn series_ui(
    ui: &mut egui::Ui,
    se: &Series,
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
    let mut header = match &se.role {
        None => format!("{} · {}", workload_name(workloads, &se.workload_id), se.config),
        Some(r) => {
            let name = workload_name(workloads, &se.workload_id);
            let role_workload = workload_name(workloads, &r.workload);
            format!("{name} [{}: {role_workload}, {}/s] · {}", r.role, r.ops_unit, se.config)
        }
    };
    if !a.verdicts.is_empty() {
        let texts: Vec<String> = a.verdicts.iter().map(long_verdict_text).collect();
        header.push_str(" — ");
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
        header.push_str(if a.verdicts.is_empty() { " — " } else { "; " });
        header.push_str(&flagged.join("; "));
    }
    let collapsing = egui::CollapsingHeader::new(header).id_salt(sid).default_open(default_open(se, n_series));
    let section = collapsing.show(ui, |ui| {
        let mut parts = vec![hw.cpu.clone()];
        parts.extend(hw.bios.as_ref().map(|b| format!("BIOS {b}")));
        parts.extend(hw.board.as_ref().map(|b| format!("Board {b}")));
        parts.extend(hw.memory.as_ref().map(|m| format!("Memory {m}")));
        ui.colored_label(theme::muted(ui), format!("Hardware: {}", parts.join(" · ")));
        if let (Some(first), Some(last)) = (se.runs.first(), se.runs.last()) {
            let n = se.runs.len();
            ui.label(format!(
                "{n} {} · {} → {} · last run {:.1} days ago",
                if n == 1 { "run" } else { "runs" },
                local_date(&first.started_at),
                local_date(&last.started_at),
                se.last_run_age_days
            ));
            if let Some(v) = last.score {
                let line = ui.label(format!("Latest score {}", store::score::score_cell(v, &last.score_caveats)));
                if !last.score_caveats.is_empty() {
                    line.on_hover_text(format!("Caveats: {}", last.score_caveats.join(", ")));
                }
            }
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
        if let Some(note) = &se.link_note {
            ui.colored_label(theme::warn(ui), note);
        }
        if se.overdue {
            ui.colored_label(
                theme::warn(ui),
                format!("Re-run due (every {interval_days} days)"),
            );
        }
        if se.runs.len() >= 2 {
            chart(ui, se, sid);
        }
    });
    section.header_response.on_hover_text(workload_hover(workloads, &se.workload_id));
}

fn chart(ui: &mut egui::Ui, se: &Series, sid: egui::Id) {
    let dark = ui.visuals().dark_mode;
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
                let color = theme::series(k, dark);
                plot_ui.line(Line::new(name, PlotPoints::new(pts.clone())).color(color));
                plot_ui.points(Points::new(name, PlotPoints::new(pts)).color(color).radius(2.5));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use analysis::drift::{DriftVerdict, Trend};
    use analysis::longitudinal::{Point, analyze};
    use store::{HardwareKey, SeriesRun};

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
                .map(|p| SeriesRun { run_id: p.run_id, started_at: "2026-01-01T00:00:00Z".into(), point: p, score: None, score_caveats: Vec::new() })
                .collect(),
            analysis,
            last_run_age_days: 10.0,
            overdue,
            clock_note: None,
            link_note: None,
            thermal: vec![],
            role: None,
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
        assert_eq!(r.last, 30);
        assert!(r.mode.is_none() && r.workload_id.is_none() && !r.include_failed);
        assert_eq!(v.request(7.0, now).max_age_days, Some(7.0));
    }
}
