//! Compare view: labelled run groups with mean, CI, Welch significance and a chart.
use crate::app::{workload_hover, workload_name};
use crate::{export, theme};
use analysis::RegressionParams;
use analysis::units::fmt_compact;
use eframe::egui;
use egui_plot::{GridMark, HLine, Line, Plot, PlotPoints, Points};
use std::path::{Path, PathBuf};
use store::compare::{
    BASELINE_NOT_FOUND, CompareNote, CompareReport, CompareRequest, GROUP_COLUMNS, MULTIPLE_WORKLOADS, THERMAL_COLUMNS,
    group_cells, thermal_cells,
};
use store::{RegressionInput, RegressionReport, Store, StoreError};

const CHART_HEIGHT: f32 = 260.0;
const CAP_HALF_WIDTH: f64 = 0.1;
const JITTER_SPAN: f64 = 0.16;

/// Shown instead of the view while no runs are selected.
pub const EMPTY_HINT: &str = "Tick runs in History, then press Compare.";

/// GUI table headers, same length and order as [`GROUP_COLUMNS`] (which are the CLI's and stay in the hovers' source).
pub const GROUP_HEADERS: [&str; 11] =
    ["Label", "Runs", "Repeats", "Errors", "Score", "Mean", "95% CI", "CV", "Min", "Max", "Vs baseline"];

/// GUI thermal table headers, same length and order as [`THERMAL_COLUMNS`] (shown as the hovers).
pub const THERMAL_HEADERS: [&str; 11] = [
    "Label",
    "Run",
    "Sensor",
    "Start temp",
    "Steady",
    "Rise",
    "Over ambient",
    "Time to steady",
    "°C/W",
    "Vs baseline",
    "Cooldown",
];

const CI_HOVER: &str = "95% confidence interval of the mean. Repeats are pooled across runs; repeats within one run are \
    correlated, so the interval is optimistic when a label has several runs.";

fn label_str(l: &Option<String>) -> &str {
    l.as_deref().unwrap_or("(unlabelled)")
}

/// Short list of what differs, from a `StoreError::MixedConfigs` description.
pub fn mixed_fields(desc: &str) -> String {
    let mut fields: Vec<String> = Vec::new();
    for line in desc.lines() {
        let Some((_, rest)) = line.split_once("differs in ") else { continue };
        let list = rest.split(" (").next().unwrap_or(rest);
        for f in list.split(", ").map(str::trim).filter(|f| !f.is_empty()) {
            if !fields.iter().any(|x| x == f) {
                fields.push(f.to_string());
            }
        }
    }
    if fields.is_empty() {
        fields.push("configuration".to_string());
    }
    if desc.contains("unresolved") {
        match fields.iter_mut().find(|f| f.as_str() == "stressed GPU") {
            Some(f) => *f = "stressed GPU (not recorded for some runs)".to_string(),
            None => fields.push("GPU (not recorded for some runs)".to_string()),
        }
    }
    fields.join(", ")
}

/// GUI vs-baseline cell of a non-baseline group.
pub fn vs_text(w: Option<&analysis::Welch>) -> String {
    let Some(w) = w else { return "needs 2+ repeats".to_string() };
    if !w.diff_pct.is_finite() {
        return "-".to_string();
    }
    let mut t = format!("{:+.2}% {}", w.diff_pct, if w.diff_pct >= 0.0 { "faster" } else { "slower" });
    if !w.significant_95 {
        t.push_str(" (within noise)");
    }
    t
}

/// A compare note as one sentence-case line.
pub(crate) fn note_text(n: &CompareNote) -> String {
    match n {
        CompareNote::DroppedStatus { run_id, status } => format!("Run #{run_id} left out ({status})"),
        CompareNote::Unfinished(id) => format!("Run #{id} left out (unfinished)"),
        other => {
            let t = other.to_string();
            let mut c = t.chars();
            c.next().map_or(t.clone(), |f| f.to_uppercase().chain(c).collect())
        }
    }
}

fn user_error(e: &StoreError) -> String {
    match e {
        StoreError::MixedConfigs(d) => format!("Can't compare: runs differ in {}.", mixed_fields(d)),
        StoreError::Compare(m) if m.starts_with(MULTIPLE_WORKLOADS) => {
            "Runs are from different workloads. Tick runs of one workload in History.".to_string()
        }
        other => other.to_string(),
    }
}

/// Horizontal offset of sample `k` within its group column: deterministic, within ±`JITTER_SPAN / 2`.
fn jitter(k: usize) -> f64 {
    ((k * 7) % 11) as f64 / 10.0 * JITTER_SPAN - JITTER_SPAN / 2.0
}

/// What the cached regression input was loaded for: (run ids, include_failed, allow_mixed).
type RegKey = (Vec<i64>, bool, bool);

/// The Compare view state.
pub struct CompareView {
    run_ids: Vec<i64>,
    baseline: Option<String>,
    include_failed: bool,
    allow_mixed: bool,
    result: Option<Result<CompareReport, String>>,
    notes: Vec<CompareNote>,
    stale: bool,
    params: RegressionParams,
    /// Per-repeat points of the selected runs: expensive to load, so cached across recomputes (a baseline change
    /// never reloads them).
    reg_input: Option<(RegKey, Result<RegressionInput, String>)>,
    regression: Option<Result<RegressionReport, String>>,
    /// Outcome of the last report export.
    export_result: Option<Result<PathBuf, String>>,
    /// Full description of the last mixed-configuration refusal (the error line itself is short).
    mixed_refusal: Option<String>,
    /// The last frame's compare section already showed the "error bars" advice (the regression section then skips its
    /// own repeats advice).
    repeats_hint_shown: bool,
}

impl Default for CompareView {
    fn default() -> Self {
        Self::new()
    }
}

impl CompareView {
    /// Empty view (nothing selected).
    pub fn new() -> Self {
        Self {
            run_ids: Vec::new(),
            baseline: None,
            include_failed: false,
            allow_mixed: false,
            result: None,
            notes: Vec::new(),
            stale: true,
            params: RegressionParams::default(),
            reg_input: None,
            regression: None,
            export_result: None,
            mixed_refusal: None,
            repeats_hint_shown: false,
        }
    }

    /// Selects the runs to compare; resets the baseline and recomputes on the next `ui` call.
    pub fn set_runs(&mut self, ids: Vec<i64>) {
        self.run_ids = ids;
        self.baseline = None;
        self.export_result = None;
        self.reg_input = None;
        self.stale = true;
    }

    /// Keep failed and cancelled runs.
    pub fn set_include_failed(&mut self, v: bool) {
        self.include_failed = v;
        self.stale = true;
    }

    /// Compare runs even if their configurations differ.
    pub fn set_allow_mixed(&mut self, v: bool) {
        self.allow_mixed = v;
        self.stale = true;
    }

    /// Result, notes, whether the requested baseline was not found, and the description of a mixed-config refusal.
    fn run_once(&self, store: &Store) -> (Result<CompareReport, String>, Vec<CompareNote>, bool, Option<String>) {
        let req = CompareRequest {
            run_ids: self.run_ids.clone(),
            baseline: self.baseline.clone(),
            include_failed: self.include_failed,
            allow_mixed: self.allow_mixed,
            ..CompareRequest::default()
        };
        match store.compare(&req) {
            Ok(r) => {
                let notes = r.notes.clone();
                (Ok(r), notes, false, None)
            }
            Err(e) => {
                let baseline_missing = matches!(&e.error, StoreError::Compare(m) if m.starts_with(BASELINE_NOT_FOUND));
                let mixed = if let StoreError::MixedConfigs(d) = &e.error { Some(d.clone()) } else { None };
                (Err(user_error(&e.error)), e.notes, baseline_missing, mixed)
            }
        }
    }

    /// Recomputes the comparison from the store. With no runs selected the store is not touched.
    pub fn recompute(&mut self, db: &Path) {
        self.stale = false;
        self.notes.clear();
        self.regression = None;
        self.export_result = None;
        self.mixed_refusal = None;
        if self.run_ids.is_empty() {
            self.result = None;
            return;
        }
        let store = match Store::open(db) {
            Ok(s) => s,
            Err(e) => {
                self.result = Some(Err(e.to_string()));
                return;
            }
        };
        let (mut res, mut notes, missing, mut mixed) = self.run_once(&store);
        if missing && self.baseline.is_some() {
            self.baseline = None;
            (res, notes, _, mixed) = self.run_once(&store);
        }
        let compared = res.is_ok();
        self.result = Some(res);
        self.notes = notes;
        self.mixed_refusal = mixed;
        if compared {
            let key: RegKey = (self.run_ids.clone(), self.include_failed, self.allow_mixed);
            if self.reg_input.as_ref().is_none_or(|(k, _)| *k != key) {
                let req = CompareRequest {
                    run_ids: self.run_ids.clone(),
                    include_failed: self.include_failed,
                    allow_mixed: self.allow_mixed,
                    ..CompareRequest::default()
                };
                let input = store.regression_input(&req).map_err(|e| user_error(&e.error));
                self.reg_input = Some((key, input));
            }
            self.rebuild_regression();
        }
    }

    /// Recomputes the report from the cached input (pure, no store access).
    fn rebuild_regression(&mut self) {
        self.regression = self.reg_input.as_ref().map(|(_, i)| i.as_ref().map(|i| i.report(&self.params)).map_err(Clone::clone));
    }

    /// Changes the regression thresholds; the report is rebuilt from the cached input without touching the store.
    pub fn set_regression_params(&mut self, p: RegressionParams) {
        self.params = p;
        self.export_result = None;
        if self.regression.is_some() {
            self.rebuild_regression();
        }
    }

    /// The last regression analysis; `None` while no runs are selected or the comparison failed.
    pub fn regression(&self) -> Option<&Result<RegressionReport, String>> {
        self.regression.as_ref()
    }

    /// The last comparison; `None` while no runs are selected.
    pub fn result(&self) -> Option<&Result<CompareReport, String>> {
        self.result.as_ref()
    }

    /// Notes of the last recompute, success or error.
    pub fn notes(&self) -> &[CompareNote] {
        &self.notes
    }

    /// Full description of the last mixed-configuration refusal; `None` when the last recompute was not refused.
    pub fn mixed_refusal(&self) -> Option<&str> {
        self.mixed_refusal.as_deref()
    }

    fn header(&mut self, ui: &mut egui::Ui) {
        let ids = self.run_ids.iter().map(|i| format!("#{i}")).collect::<Vec<_>>().join(", ");
        ui.label(format!("Runs: {ids}"));
        // The store resolves "no baseline" to the first group, so that entry is shown under the first group's label.
        let (first, others): (String, Vec<String>) = match &self.result {
            Some(Ok(r)) => (
                r.groups.first().map_or("First", |g| label_str(&g.group.label)).to_string(),
                r.groups.iter().skip(1).filter_map(|g| g.group.label.clone()).collect(),
            ),
            _ => ("First".to_string(), Vec::new()),
        };
        ui.horizontal_wrapped(|ui| {
            ui.label("Baseline");
            let before = self.baseline.clone();
            egui::ComboBox::from_id_salt("compare-baseline")
                .selected_text(self.baseline.as_deref().unwrap_or(first.as_str()))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.baseline, None, &first);
                    for l in &others {
                        ui.selectable_value(&mut self.baseline, Some(l.clone()), l);
                    }
                });
            if self.baseline != before {
                self.stale = true;
            }
            if ui
                .checkbox(&mut self.include_failed, "Include failed")
                .on_hover_text("Keep failed, cancelled and aborted runs")
                .changed()
            {
                self.stale = true;
            }
            if ui.checkbox(&mut self.allow_mixed, "Allow mixed configs").changed() {
                self.stale = true;
            }
        });
    }

    fn notes_ui(&self, ui: &mut egui::Ui) {
        for n in &self.notes {
            ui.weak(note_text(n));
        }
    }

    fn regression_ui(&mut self, ui: &mut egui::Ui) {
        if !matches!(self.result, Some(Ok(_))) {
            return;
        }
        let section = egui::CollapsingHeader::new("Peak before regression").default_open(true).show(ui, |ui| {
            let mut p = self.params;
            ui.horizontal_wrapped(|ui| {
                ui.label("Drop");
                ui.add(egui::DragValue::new(&mut p.drop_pct).range(0.1..=50.0).speed(0.1).suffix(" %"))
                    .on_hover_text("Throughput drop that counts as a regression");
                ui.label("Clock tolerance");
                ui.add(egui::DragValue::new(&mut p.clock_tol_pct).range(0.0..=50.0).speed(0.1).suffix(" %"))
                    .on_hover_text("Clock change allowed between configs");
            });
            if p != self.params {
                self.set_regression_params(p);
            }
            match &self.regression {
                None => {}
                Some(Err(e)) => {
                    ui.colored_label(theme::error(ui), e);
                }
                Some(Ok(r)) => crate::regression_view::ui(ui, r, self.repeats_hint_shown),
            }
        });
        section.header_response.on_hover_text("Clock-normalised: finds the best config before throughput drops");
    }

    /// Exports the current comparison (and its regression section, if any); blocking, on the UI thread.
    fn export(&mut self, fmt: reportgen::Format) {
        let Some(Ok(c)) = &self.result else { return };
        let reg = match &self.regression {
            Some(Ok(r)) => Some(Ok(r)),
            Some(Err(e)) => Some(Err(e.as_str())),
            None => None,
        };
        let meta = reportgen::Meta::now();
        let content = reportgen::render_compare(c, reg, fmt, &meta);
        self.export_result = Some(export::write(&reportgen::compare_stem(&c.workload_id, &meta), fmt, &content));
    }

    /// Draws the view; recomputes first when stale.
    pub fn ui(&mut self, ui: &mut egui::Ui, db: &Path, workloads: &[(String, String)]) {
        if self.stale {
            self.recompute(db);
        }
        if self.run_ids.is_empty() {
            ui.weak(EMPTY_HINT);
            return;
        }
        self.header(ui);
        let ok = matches!(self.result, Some(Ok(_)));
        if let Some(fmt) = export::buttons(ui, ok) {
            self.export(fmt);
        }
        export::result_ui(ui, &self.export_result);
        if self.stale {
            self.recompute(db);
        }
        let mut compare_anyway = false;
        self.repeats_hint_shown = false;
        egui::ScrollArea::both().id_salt("compare-scroll").show(ui, |ui| {
            self.notes_ui(ui);
            match &self.result {
                None => {}
                Some(Err(e)) => match &self.mixed_refusal {
                    Some(full) => {
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(theme::error(ui), e).on_hover_text(full);
                            if ui.button("Compare anyway").on_hover_text("Results may not be comparable").clicked() {
                                compare_anyway = true;
                            }
                        });
                    }
                    None => {
                        ui.colored_label(theme::error(ui), e);
                    }
                },
                Some(Ok(r)) => self.repeats_hint_shown = report_ui(ui, r, workloads),
            }
            self.regression_ui(ui);
        });
        if compare_anyway {
            self.set_allow_mixed(true);
        }
    }
}

/// Draws the comparison; returns whether it showed the "error bars" repeats advice.
fn report_ui(ui: &mut egui::Ui, r: &CompareReport, workloads: &[(String, String)]) -> bool {
    if r.groups.len() == 1 {
        ui.weak("All runs share one label. To compare, give runs different labels (Label on the Run tab).");
    }
    if let Some(d) = &r.mixed {
        ui.colored_label(theme::warn(ui), format!("Mixed configurations: {}", mixed_fields(d))).on_hover_text(d);
    }
    ui.label(format!("Workload: {}", workload_name(workloads, &r.workload_id)))
        .on_hover_text(workload_hover(workloads, &r.workload_id));
    let repeats_hint = r.groups.iter().all(|g| g.group.stats.is_none_or(|s| s.n < 2));
    if repeats_hint {
        ui.weak("For error bars, use Bench mode or several runs per label.");
    }
    egui::Grid::new("compare-table").striped(true).show(ui, |ui| {
        debug_assert_eq!(GROUP_HEADERS.len(), GROUP_COLUMNS.len());
        for (j, h) in GROUP_HEADERS.into_iter().enumerate() {
            let resp = ui.strong(h);
            match j {
                4 => {
                    resp.on_hover_text(analysis::score::SCORE_HELP);
                }
                6 => {
                    resp.on_hover_text(CI_HOVER);
                }
                10 => {
                    resp.on_hover_text("Mean throughput vs the baseline label. Within noise: not significant at 95%");
                }
                _ => {}
            }
        }
        ui.end_row();
        for i in 0..r.groups.len() {
            let cells = group_cells(r, i);
            for (j, c) in cells.into_iter().enumerate() {
                let resp = match j {
                    0 if i == r.baseline => ui.label(egui::RichText::new(c).strong()),
                    10 if i != r.baseline => ui.label(vs_text(r.groups[i].vs_baseline.as_ref())),
                    _ => ui.label(c),
                };
                // Column 4 is the score; its hover names the caveats of a starred cell.
                if j == 4 && !r.groups[i].score_caveats.is_empty() {
                    resp.on_hover_text(format!("Caveats: {}", r.groups[i].score_caveats.join(", ")));
                }
            }
            ui.end_row();
        }
    });
    if r.groups.iter().any(|g| g.score.is_some()) {
        ui.weak(store::score::reference_note());
    }
    if r.groups.iter().any(|g| !g.score_caveats.is_empty()) {
        ui.weak(store::score::CAVEAT_LEGEND);
    }
    let unit = if r.ops_unit.is_empty() || r.ops_unit == "mixed" { "ops" } else { r.ops_unit.as_str() };
    let caption = if r.ops_unit == store::compare::MIXED_UNITS {
        "Throughput per repeat (units differ between groups, see the table), higher is better".to_string()
    } else {
        format!("Throughput per repeat ({unit}/s), higher is better")
    };
    ui.weak(caption).on_hover_text("Dots: repeats. Large dot: mean. Bars: 95% CI.");
    chart(ui, r);
    if !r.thermal.is_empty() {
        ui.strong("Thermal").on_hover_text(
            "°C/W needs an idle baseline. Compare runs that started from the same idle state, fans and room \
             temperature.",
        );
        egui::Grid::new("compare-thermal").striped(true).show(ui, |ui| {
            for (h, full) in THERMAL_HEADERS.into_iter().zip(THERMAL_COLUMNS) {
                ui.strong(h).on_hover_text(full);
            }
            ui.end_row();
            for i in 0..r.thermal.len() {
                for cell in thermal_cells(r, i) {
                    ui.label(cell);
                }
                ui.end_row();
            }
        });
    }
    repeats_hint
}

fn chart(ui: &mut egui::Ui, r: &CompareReport) {
    let names: Vec<String> = r.groups.iter().map(|g| label_str(&g.group.label).to_string()).collect();
    let n = names.len();
    let dark = ui.visuals().dark_mode;
    let muted = theme::muted(ui);
    Plot::new("compare-chart")
        .height(CHART_HEIGHT)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .include_x(-0.5)
        .include_x(n as f64 - 0.5)
        .y_axis_formatter(|mark: GridMark, _| fmt_compact(mark.value))
        .x_axis_formatter(move |mark: GridMark, _| {
            let v = mark.value;
            if (v - v.round()).abs() < 1e-6 && v >= 0.0 && (v.round() as usize) < names.len() {
                names[v.round() as usize].clone()
            } else {
                String::new()
            }
        })
        .show(ui, |plot_ui| {
            if let Some(st) = r.groups[r.baseline].group.stats {
                plot_ui.hline(HLine::new("Baseline mean", st.mean).color(muted));
            }
            for (i, g) in r.groups.iter().enumerate() {
                let color = theme::series(i, dark);
                let name = label_str(&g.group.label).to_string();
                let x = i as f64;
                let pts: Vec<[f64; 2]> = g.group.samples.iter().enumerate().map(|(k, y)| [x + jitter(k), *y]).collect();
                plot_ui.points(Points::new(format!("{name}: samples"), PlotPoints::new(pts)).color(color).radius(2.5));
                let Some(st) = g.group.stats else { continue };
                if st.n >= 2 {
                    let (lo, hi) = (st.ci95_low, st.ci95_high);
                    let segs = [
                        vec![[x, lo], [x, hi]],
                        vec![[x - CAP_HALF_WIDTH, lo], [x + CAP_HALF_WIDTH, lo]],
                        vec![[x - CAP_HALF_WIDTH, hi], [x + CAP_HALF_WIDTH, hi]],
                    ];
                    for s in segs {
                        plot_ui.line(Line::new(format!("{name}: 95% CI"), PlotPoints::new(s)).color(color).width(2.0));
                    }
                }
                let mean = Points::new(format!("{name}: mean"), PlotPoints::new(vec![[x, st.mean]]));
                plot_ui.points(mean.color(color).radius(5.0));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const MIXED: &str = "runs have differing configurations:\n  runs 1: first configuration\n  \
         runs 2: differs in threads\n  runs 3: differs in stressed GPU (gpu: unresolved (device param 3))";

    #[test]
    fn mixed_fields_lists_what_differs() {
        assert_eq!(mixed_fields(MIXED), "threads, stressed GPU (not recorded for some runs)");
        assert_eq!(mixed_fields("runs have differing configurations:\n  runs 1: first configuration"), "configuration");
        // Deduplicated in first-seen order; trailing suffixes are dropped.
        let d = "x:\n  runs 2: differs in threads, pinning (pages: 4k)\n  runs 3: differs in pinning, params";
        assert_eq!(mixed_fields(d), "threads, pinning, params");
        // An unresolved GPU without a reported GPU difference is still named.
        assert_eq!(
            mixed_fields("x:\n  runs 2: differs in threads (gpu: unresolved (device param absent))"),
            "threads, GPU (not recorded for some runs)"
        );
    }

    fn welch(diff_pct: f64, significant_95: bool) -> analysis::Welch {
        analysis::Welch { diff: 1.0, diff_pct, t: 2.0, df: 4.0, significant_95 }
    }

    #[test]
    fn vs_text_cases() {
        assert_eq!(vs_text(None), "needs 2+ repeats");
        assert_eq!(vs_text(Some(&welch(3.2, true))), "+3.20% faster");
        assert_eq!(vs_text(Some(&welch(-1.1, false))), "-1.10% slower (within noise)");
        assert_eq!(vs_text(Some(&welch(f64::NAN, true))), "-");
    }

    #[test]
    fn note_text_is_sentence_case() {
        let dropped = CompareNote::DroppedStatus { run_id: 4, status: "cancelled".into() };
        assert_eq!(note_text(&dropped), "Run #4 left out (cancelled)");
        assert_eq!(note_text(&CompareNote::Unfinished(7)), "Run #7 left out (unfinished)");
        assert_eq!(note_text(&CompareNote::NoRunsForLabel("x".into())), "No runs for label x");
    }

    #[test]
    fn headers_match_store_columns() {
        assert_eq!(GROUP_HEADERS.len(), GROUP_COLUMNS.len());
        assert_eq!(THERMAL_HEADERS.len(), THERMAL_COLUMNS.len());
    }

    #[test]
    fn changing_params_clears_export_line() {
        let mut v = CompareView::new();
        v.export_result = Some(Ok(PathBuf::from("x.html")));
        v.set_regression_params(RegressionParams { drop_pct: 7.5, clock_tol_pct: 3.0 });
        assert!(v.export_result.is_none());
    }
}
