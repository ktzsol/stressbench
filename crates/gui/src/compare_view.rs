//! Compare view: labelled run groups with mean, CI, Welch significance and a chart.
use crate::{export, theme};
use analysis::RegressionParams;
use eframe::egui;
use egui_plot::{GridMark, HLine, Line, Plot, PlotPoints, Points};
use std::path::{Path, PathBuf};
use store::compare::{
    BASELINE_NOT_FOUND, CompareNote, CompareReport, CompareRequest, GroupReport, MULTIPLE_WORKLOADS, THERMAL_COLUMNS,
    THERMAL_COMPARE_NOTE, thermal_cells,
};
use store::{RegressionInput, RegressionReport, Store, StoreError};

const CHART_HEIGHT: f32 = 260.0;
const CAP_HALF_WIDTH: f64 = 0.1;
const JITTER_SPAN: f64 = 0.16;
const CAVEAT: &str = store::compare::CAVEAT;

fn label_str(l: &Option<String>) -> &str {
    l.as_deref().unwrap_or("(unlabelled)")
}

fn user_error(e: &StoreError) -> String {
    match e {
        StoreError::MixedConfigs(d) => format!("{d}\ntick 'Allow mixed configs' to compare anyway"),
        StoreError::Compare(m) if m.starts_with(MULTIPLE_WORKLOADS) => {
            "Selected runs span several workloads — filter History by workload".to_string()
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

    fn run_once(&self, store: &Store) -> (Result<CompareReport, String>, Vec<CompareNote>, bool) {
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
                (Ok(r), notes, false)
            }
            Err(e) => {
                let baseline_missing = matches!(&e.error, StoreError::Compare(m) if m.starts_with(BASELINE_NOT_FOUND));
                (Err(user_error(&e.error)), e.notes, baseline_missing)
            }
        }
    }

    /// Recomputes the comparison from the store. With no runs selected the store is not touched.
    pub fn recompute(&mut self, db: &Path) {
        self.stale = false;
        self.notes.clear();
        self.regression = None;
        self.export_result = None;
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
        let (mut res, mut notes, missing) = self.run_once(&store);
        if missing && self.baseline.is_some() {
            self.baseline = None;
            (res, notes, _) = self.run_once(&store);
        }
        let compared = res.is_ok();
        self.result = Some(res);
        self.notes = notes;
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

    fn header(&mut self, ui: &mut egui::Ui) {
        let ids = self.run_ids.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
        ui.label(format!("Runs: {ids}"));
        let labels: Vec<String> = match &self.result {
            Some(Ok(r)) => r.groups.iter().filter_map(|g| g.group.label.clone()).collect(),
            _ => Vec::new(),
        };
        ui.horizontal_wrapped(|ui| {
            ui.label("Baseline");
            let before = self.baseline.clone();
            egui::ComboBox::from_id_salt("compare-baseline")
                .selected_text(self.baseline.as_deref().unwrap_or("(first)"))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.baseline, None, "(first)");
                    for l in &labels {
                        ui.selectable_value(&mut self.baseline, Some(l.clone()), l);
                    }
                });
            if self.baseline != before {
                self.stale = true;
            }
            if ui.checkbox(&mut self.include_failed, "Include failed/cancelled/aborted").changed() {
                self.stale = true;
            }
            if ui.checkbox(&mut self.allow_mixed, "Allow mixed configs").changed() {
                self.stale = true;
            }
        });
    }

    fn notes_ui(&self, ui: &mut egui::Ui) {
        for n in &self.notes {
            let mut t = format!("note: {n}");
            if matches!(n, CompareNote::DroppedStatus { .. }) {
                t.push_str(" — tick 'Include failed/cancelled/aborted' to keep it");
            }
            ui.weak(t);
        }
    }

    fn regression_ui(&mut self, ui: &mut egui::Ui) {
        if !matches!(self.result, Some(Ok(_))) {
            return;
        }
        egui::CollapsingHeader::new("Peak before regression (clock-normalised)").default_open(true).show(ui, |ui| {
            let mut p = self.params;
            ui.horizontal_wrapped(|ui| {
                ui.label("Regression if ops/s drops ≥");
                ui.add(egui::DragValue::new(&mut p.drop_pct).range(0.1..=50.0).speed(0.1).suffix(" %"));
                ui.label("Clock held within");
                ui.add(egui::DragValue::new(&mut p.clock_tol_pct).range(0.0..=50.0).speed(0.1).suffix(" %"));
            });
            if p != self.params {
                self.set_regression_params(p);
            }
            match &self.regression {
                None => {}
                Some(Err(e)) => {
                    ui.colored_label(theme::error(ui), e);
                }
                Some(Ok(r)) => crate::regression_view::ui(ui, r),
            }
        });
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
    pub fn ui(&mut self, ui: &mut egui::Ui, db: &Path) {
        if self.stale {
            self.recompute(db);
        }
        if self.run_ids.is_empty() {
            ui.label("No runs selected. Tick runs in History, then press Compare selected.");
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
        egui::ScrollArea::both().id_salt("compare-scroll").show(ui, |ui| {
            self.notes_ui(ui);
            match &self.result {
                None => {}
                Some(Err(e)) => {
                    ui.colored_label(theme::error(ui), e);
                }
                Some(Ok(r)) => report_ui(ui, r),
            }
            self.regression_ui(ui);
        });
    }
}

fn group_row(ui: &mut egui::Ui, g: &GroupReport, is_baseline: bool) {
    let dash = || "-".to_string();
    let (n, mean, ci, cv, min, max) = match &g.group.stats {
        Some(st) => (
            st.n,
            format!("{:.4e}", st.mean),
            if st.n >= 2 && st.mean != 0.0 { format!("±{:.1}%", st.ci95_half / st.mean.abs() * 100.0) } else { dash() },
            if st.n >= 2 { format!("{:.2}%", st.cv_pct) } else { dash() },
            format!("{:.4e}", st.min),
            format!("{:.4e}", st.max),
        ),
        None => (0, dash(), dash(), dash(), dash(), dash()),
    };
    let vs = if is_baseline {
        "baseline".to_string()
    } else {
        match &g.vs_baseline {
            Some(w) => format!("{:+.2}%{}", w.diff_pct, if w.significant_95 { " *" } else { "" }),
            None => "n<2".to_string(),
        }
    };
    ui.label(label_str(&g.group.label));
    ui.label(g.group.run_ids.len().to_string());
    ui.label(n.to_string());
    ui.label(g.errors.to_string());
    ui.label(mean);
    ui.label(ci);
    ui.label(cv);
    ui.label(min);
    ui.label(max);
    ui.label(vs);
    ui.end_row();
}

fn report_ui(ui: &mut egui::Ui, r: &CompareReport) {
    if let Some(d) = &r.mixed {
        ui.colored_label(theme::warn(ui), format!("warning: {d}"));
    }
    ui.label(format!("workload: {}  baseline: {}", r.workload_id, label_str(&r.groups[r.baseline].group.label)));
    if r.groups.len() == 1 {
        ui.weak("All selected runs share one label — set a Label in the Run setup to compare configurations.");
    }
    if r.groups.iter().all(|g| g.group.stats.is_none_or(|s| s.n < 2)) {
        ui.weak("Use Bench mode with ≥2 repeats, or several runs per label, to get confidence intervals.");
    }
    egui::Grid::new("compare-table").striped(true).show(ui, |ui| {
        for h in ["label", "runs", "n", "errors", "mean", "±CI95", "CV", "min", "max", "vs baseline"] {
            ui.strong(h);
        }
        ui.end_row();
        for (i, g) in r.groups.iter().enumerate() {
            group_row(ui, g, i == r.baseline);
        }
    });
    chart(ui, r);
    ui.weak(CAVEAT);
    if !r.thermal.is_empty() {
        ui.strong("Thermal");
        egui::Grid::new("compare-thermal").striped(true).show(ui, |ui| {
            for h in THERMAL_COLUMNS {
                ui.strong(h);
            }
            ui.end_row();
            for i in 0..r.thermal.len() {
                for cell in thermal_cells(r, i) {
                    ui.label(cell);
                }
                ui.end_row();
            }
        });
        ui.weak(THERMAL_COMPARE_NOTE);
    }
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
        .y_axis_formatter(|mark: GridMark, _| format!("{:.2e}", mark.value))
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
                plot_ui.hline(HLine::new("baseline mean", st.mean).color(muted));
            }
            for (i, g) in r.groups.iter().enumerate() {
                let color = theme::series(i, dark);
                let name = label_str(&g.group.label).to_string();
                let x = i as f64;
                let pts: Vec<[f64; 2]> = g.group.samples.iter().enumerate().map(|(k, y)| [x + jitter(k), *y]).collect();
                plot_ui.points(Points::new(format!("{name} samples"), PlotPoints::new(pts)).color(color).radius(2.5));
                let Some(st) = g.group.stats else { continue };
                if st.n >= 2 {
                    let (lo, hi) = (st.ci95_low, st.ci95_high);
                    let segs = [
                        vec![[x, lo], [x, hi]],
                        vec![[x - CAP_HALF_WIDTH, lo], [x + CAP_HALF_WIDTH, lo]],
                        vec![[x - CAP_HALF_WIDTH, hi], [x + CAP_HALF_WIDTH, hi]],
                    ];
                    for s in segs {
                        plot_ui.line(Line::new(format!("{name} 95% CI"), PlotPoints::new(s)).color(color).width(2.0));
                    }
                }
                plot_ui.points(Points::new(format!("{name} mean"), PlotPoints::new(vec![[x, st.mean]])).color(color).radius(5.0));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn changing_params_clears_export_line() {
        let mut v = CompareView::new();
        v.export_result = Some(Ok(PathBuf::from("x.html")));
        v.set_regression_params(RegressionParams { drop_pct: 7.5, clock_tol_pct: 3.0 });
        assert!(v.export_result.is_none());
    }
}
