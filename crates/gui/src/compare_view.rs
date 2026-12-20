//! Compare view: labelled run groups with mean, CI, Welch significance and a chart.
use crate::app::workload_name;
use crate::{export, theme};
use analysis::RegressionParams;
use analysis::units::fmt_compact;
use eframe::egui;
use egui_plot::{GridMark, HLine, Line, Plot, PlotPoints, Points};
use std::path::{Path, PathBuf};
use store::compare::{
    BASELINE_NOT_FOUND, BASELINE_RUN_NOT_FOUND, CompareNote, CompareReport, CompareRequest, GROUP_COLUMNS,
    MULTIPLE_WORKLOADS, POWER_HOVER, POWER_NOTE, group_cells, power_table, thermal_cells,
};
use store::{
    AnyRegressionInput, BenchRegressionInput, BenchRegressionReport, RegressionInput, RegressionReport, Store,
    StoreError, group_name,
};

const CHART_HEIGHT: f32 = 260.0;
const CAP_HALF_WIDTH: f64 = 0.1;
const JITTER_SPAN: f64 = 0.16;

/// GUI table headers, same length and order as [`GROUP_COLUMNS`] (the CLI's names).
pub const GROUP_HEADERS: [&str; 11] =
    ["Label", "Runs", "Repeats", "Errors", "Score", "Mean", "95% CI", "CV", "Min", "Max", "Vs baseline"];

/// GUI thermal table headers, same length and order as `THERMAL_COLUMNS`.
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

/// Columns of the group table that are shown: indices into [`GROUP_HEADERS`] / the store's `GROUP_COLUMNS` (CV, Min
/// and Max are left out).
pub const GROUP_SHOWN: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 10];

/// Columns of the thermal table that are shown: indices into [`THERMAL_HEADERS`] / the store's `THERMAL_COLUMNS`. The
/// others (Start temp, Over ambient, Time to steady, Cooldown) are the hover of the Steady cell.
pub const THERMAL_SHOWN: [usize; 7] = [0, 1, 2, 4, 5, 8, 9];

/// Index of the Steady column in [`THERMAL_HEADERS`] (it carries the hover with the dropped columns).
const THERMAL_STEADY: usize = 4;

const CI_HOVER: &str = "95% CI of the mean; optimistic when a label has several runs";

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
            "Runs are from different workloads.".to_string()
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
    /// The baseline the user picked: a run of the baseline group (None = the first group). A run, not a label, because
    /// an unlabelled group has no label to name it by.
    baseline_run: Option<i64>,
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
    /// Headline scores of the selected benchmark runs, cached like `reg_input` (a benchmark has no per-repeat points).
    bench_reg_input: Option<(RegKey, Result<BenchRegressionInput, String>)>,
    bench_regression: Option<Result<BenchRegressionReport, String>>,
    /// Outcome of the last report export.
    export_result: Option<Result<PathBuf, String>>,
    /// Full description of the last mixed-configuration refusal (the error line itself is short).
    mixed_refusal: Option<String>,
    /// Frame times per selected run id (None = the run has none; a failed read is not cached); filled lazily by `recompute`,
    /// cleared by `set_runs` (a baseline/filter change never re-reads them).
    frame_cache: std::collections::HashMap<i64, Option<store::FrameTimes>>,
    /// Rows of the frame-time table: (group index, run id, frame times), in group then run order; rebuilt by recompute.
    frame_rows: Vec<(usize, i64, store::FrameTimes)>,
    /// Average power per compared run id (`Store::run_power`; a failed read is not cached): expensive to read (it
    /// scans the run's iterations), so cleared by `set_runs` only. A label, baseline or filter change never changes
    /// a run's power.
    power_cache: std::collections::HashMap<i64, Vec<store::RunPower>>,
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
            baseline_run: None,
            include_failed: false,
            allow_mixed: false,
            result: None,
            notes: Vec::new(),
            stale: true,
            params: RegressionParams::default(),
            reg_input: None,
            regression: None,
            bench_reg_input: None,
            bench_regression: None,
            export_result: None,
            mixed_refusal: None,
            frame_cache: std::collections::HashMap::new(),
            frame_rows: Vec::new(),
            power_cache: std::collections::HashMap::new(),
        }
    }

    /// Selects the runs to compare; resets the baseline and recomputes on the next `ui` call.
    pub fn set_runs(&mut self, ids: Vec<i64>) {
        self.run_ids = ids;
        self.baseline_run = None;
        self.export_result = None;
        self.reg_input = None;
        self.bench_reg_input = None;
        self.frame_cache.clear();
        self.frame_rows.clear();
        self.power_cache.clear();
        self.stale = true;
    }

    /// The stored labels of the compared runs changed: the next `ui` call recomputes, and the cached regression input
    /// (it holds each run's label) is read again.
    pub fn mark_stale(&mut self) {
        self.reg_input = None;
        self.bench_reg_input = None;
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
    fn run_once(&mut self, store: &Store) -> (Result<CompareReport, String>, Vec<CompareNote>, bool, Option<String>) {
        let req = CompareRequest {
            run_ids: self.run_ids.clone(),
            baseline: None,
            baseline_run: self.baseline_run,
            include_failed: self.include_failed,
            allow_mixed: self.allow_mixed,
            ..CompareRequest::default()
        };
        match store.compare_cached(&req, &mut self.power_cache) {
            Ok(r) => {
                let notes = r.notes.clone();
                (Ok(r), notes, false, None)
            }
            Err(e) => {
                let baseline_missing = matches!(&e.error, StoreError::Compare(m)
                    if m.starts_with(BASELINE_NOT_FOUND) || m.starts_with(BASELINE_RUN_NOT_FOUND));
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
        self.bench_regression = None;
        self.export_result = None;
        self.mixed_refusal = None;
        self.frame_rows.clear();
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
        if missing && self.baseline_run.is_some() {
            self.baseline_run = None;
            (res, notes, _, mixed) = self.run_once(&store);
        }
        let compared = res.is_ok();
        // A benchmark gets one verdict per headline score instead of the clock-normalised throughput progression.
        let bench = matches!(&res, Ok(r) if analysis::bench::is_benchmark(&r.workload_id));
        self.result = Some(res);
        self.notes = notes;
        self.mixed_refusal = mixed;
        if compared && !bench {
            self.load_frame_rows(&store);
        }
        if compared {
            let key: RegKey = (self.run_ids.clone(), self.include_failed, self.allow_mixed);
            let cached = if bench {
                self.bench_reg_input.as_ref().map(|(k, _)| k)
            } else {
                self.reg_input.as_ref().map(|(k, _)| k)
            };
            if cached != Some(&key) {
                let req = CompareRequest {
                    run_ids: self.run_ids.clone(),
                    include_failed: self.include_failed,
                    allow_mixed: self.allow_mixed,
                    ..CompareRequest::default()
                };
                match store.any_regression_input(&req).map_err(|e| user_error(&e.error)) {
                    Ok(AnyRegressionInput::Stress(i)) => self.reg_input = Some((key, Ok(i))),
                    Ok(AnyRegressionInput::Bench(i)) => self.bench_reg_input = Some((key, Ok(i))),
                    // An error belongs to the section the comparison's workload shows.
                    Err(e) if bench => self.bench_reg_input = Some((key, Err(e))),
                    Err(e) => self.reg_input = Some((key, Err(e))),
                }
            }
            if bench {
                self.reg_input = None;
            } else {
                self.bench_reg_input = None;
            }
            self.rebuild_regression();
        }
    }

    /// Rebuilds `frame_rows` from the comparison's runs, reading each run's frame times once (a failed read is left
    /// uncached, so the next recompute retries it, and adds no row).
    fn load_frame_rows(&mut self, store: &Store) {
        let Some(Ok(r)) = &self.result else { return };
        let ids: Vec<(usize, i64)> =
            r.groups.iter().enumerate().flat_map(|(gi, g)| g.group.run_ids.iter().map(move |&id| (gi, id))).collect();
        for (gi, id) in ids {
            if !self.frame_cache.contains_key(&id)
                && let Ok(v) = store.frame_times(id)
            {
                self.frame_cache.insert(id, v);
            }
            if let Some(Some(f)) = self.frame_cache.get(&id) {
                self.frame_rows.push((gi, id, f.clone()));
            }
        }
    }

    /// Recomputes the report from the cached input (pure, no store access).
    fn rebuild_regression(&mut self) {
        self.regression = self.reg_input.as_ref().map(|(_, i)| i.as_ref().map(|i| i.report(&self.params)).map_err(Clone::clone));
        self.bench_regression = self
            .bench_reg_input
            .as_ref()
            .map(|(_, i)| i.as_ref().map(|i| i.report(&self.params)).map_err(Clone::clone));
    }

    /// Changes the regression thresholds; the report is rebuilt from the cached input without touching the store.
    pub fn set_regression_params(&mut self, p: RegressionParams) {
        self.params = p;
        self.export_result = None;
        if self.regression.is_some() || self.bench_regression.is_some() {
            self.rebuild_regression();
        }
    }

    /// The last regression analysis; `None` while no runs are selected, the comparison failed or it is a benchmark
    /// (see [`CompareView::bench_regression`]).
    pub fn regression(&self) -> Option<&Result<RegressionReport, String>> {
        self.regression.as_ref()
    }

    /// The last benchmark regression analysis (one verdict per headline score); `None` unless the comparison is of
    /// benchmark runs.
    pub fn bench_regression(&self) -> Option<&Result<BenchRegressionReport, String>> {
        self.bench_regression.as_ref()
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
        let n = self.run_ids.len();
        ui.label(if n == 1 { "1 run".to_string() } else { format!("{n} runs") }).on_hover_text(ids);
        // The store resolves "no baseline" to the first group, so that entry is shown under the first group's name. The
        // other entries are the other groups, each picked by its first run.
        let (first, others): (String, Vec<(String, i64)>) = match &self.result {
            Some(Ok(r)) => (
                r.groups.first().map_or("First", |g| g.group.name.as_str()).to_string(),
                r.groups
                    .iter()
                    .skip(1)
                    .filter_map(|g| g.group.run_ids.first().map(|&id| (g.group.name.clone(), id)))
                    .collect(),
            ),
            _ => ("First".to_string(), Vec::new()),
        };
        let chosen = self.baseline_run.map(|id| match &self.result {
            Some(Ok(r)) => r
                .groups
                .iter()
                .find(|g| g.group.run_ids.contains(&id))
                .map_or_else(|| group_name(None, id), |g| g.group.name.clone()),
            _ => group_name(None, id),
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Baseline");
            let before = self.baseline_run;
            egui::ComboBox::from_id_salt("compare-baseline")
                .selected_text(chosen.as_deref().unwrap_or(first.as_str()))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.baseline_run, None, &first);
                    for (name, id) in &others {
                        ui.selectable_value(&mut self.baseline_run, Some(*id), name);
                    }
                });
            if self.baseline_run != before {
                self.stale = true;
            }
            if ui.checkbox(&mut self.include_failed, "Include failed").changed() {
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

    /// The "Peak before regression" section: only for a successful comparison whose regression has at least two
    /// configs (a single config has no progression to show); a regression error is always shown.
    fn regression_ui(&mut self, ui: &mut egui::Ui) {
        match &self.result {
            Some(Ok(r)) if analysis::bench::is_benchmark(&r.workload_id) => return self.bench_regression_ui(ui),
            Some(Ok(_)) => {}
            _ => return,
        }
        match &self.regression {
            None => return,
            Some(Err(e)) => {
                ui.colored_label(theme::error(ui), e);
                return;
            }
            Some(Ok(r)) if r.progression.configs.len() < 2 => return,
            Some(Ok(_)) => {}
        }
        egui::CollapsingHeader::new("Peak before regression").default_open(false).show(ui, |ui| {
            egui::CollapsingHeader::new("Thresholds").id_salt("compare-thresholds").default_open(false).show(ui, |ui| {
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
            });
            if let Some(Ok(r)) = &self.regression {
                for line in extra_regression_notes(&self.notes, &r.notes) {
                    ui.weak(line);
                }
                crate::regression_view::ui(ui, r);
            }
        });
    }

    /// The benchmark form of the "Peak before regression" section: one verdict table per headline score, with only
    /// the drop threshold (there is no clock).
    fn bench_regression_ui(&mut self, ui: &mut egui::Ui) {
        match &self.bench_regression {
            None => return,
            Some(Err(e)) => {
                ui.colored_label(theme::error(ui), e);
                return;
            }
            Some(Ok(r)) if r.headlines.iter().all(|h| h.progression.configs.len() < 2) => return,
            Some(Ok(_)) => {}
        }
        egui::CollapsingHeader::new("Peak before regression").default_open(false).show(ui, |ui| {
            egui::CollapsingHeader::new("Thresholds").id_salt("compare-thresholds").default_open(false).show(ui, |ui| {
                let mut p = self.params;
                ui.horizontal_wrapped(|ui| {
                    ui.label("Drop");
                    ui.add(egui::DragValue::new(&mut p.drop_pct).range(0.1..=50.0).speed(0.1).suffix(" %"))
                        .on_hover_text("Score drop that counts as a regression");
                });
                if p != self.params {
                    self.set_regression_params(p);
                }
            });
            if let Some(Ok(r)) = &self.bench_regression {
                for line in extra_regression_notes(&self.notes, &r.notes) {
                    ui.weak(line);
                }
                crate::regression_view::bench_ui(ui, r);
            }
        });
    }

    /// Exports the current comparison (and its regression section, if any); blocking, on the UI thread.
    fn export(&mut self, fmt: reportgen::Format) {
        let Some((stem, content)) = self.export_content(fmt) else { return };
        self.export_result = Some(export::write(&stem, fmt, &content));
    }

    /// The report file name stem and text `export` writes; None without a comparison.
    fn export_content(&self, fmt: reportgen::Format) -> Option<(String, String)> {
        let Some(Ok(c)) = &self.result else { return None };
        let meta = reportgen::Meta::now();
        let content = if let Some(b) = &self.bench_regression {
            let reg = b.as_ref().map_err(String::as_str);
            reportgen::render_bench_compare(c, Some(reg), fmt, &meta)
        } else {
            let reg = match &self.regression {
                Some(Ok(r)) => Some(Ok(r)),
                Some(Err(e)) => Some(Err(e.as_str())),
                None => None,
            };
            reportgen::render_compare(c, reg, fmt, &meta)
        };
        Some((reportgen::compare_stem(&c.workload_id, &meta), content))
    }

    /// Draws the view; recomputes first when stale.
    pub fn ui(&mut self, ui: &mut egui::Ui, db: &Path, workloads: &[(String, String)]) {
        if self.stale {
            self.recompute(db);
        }
        if self.run_ids.is_empty() {
            return;
        }
        self.header(ui);
        let ok = matches!(self.result, Some(Ok(_)));
        if let Some(export::ExportAction::Report(fmt)) = export::export_menu(ui, ok, false) {
            self.export(fmt);
        }
        export::result_ui(ui, &self.export_result);
        if self.stale {
            self.recompute(db);
        }
        let mut compare_anyway = false;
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
                Some(Ok(r)) => {
                    report_ui(ui, r, workloads);
                    frame_times_ui(ui, r, &self.frame_rows);
                }
            }
            self.regression_ui(ui);
        });
        if compare_anyway {
            self.set_allow_mixed(true);
        }
    }
}

/// Hover of cell `col` of power line `k` (the cells of `store::compare::power_cells`: 0 the label, then one per group,
/// then the changes vs the baseline): the reason of a group cell without a reading, the readings of a group of
/// several runs ("Run #12: 231 W, Run #13: 229 W") or the sensor channel of a single run, and a note on the changes.
fn power_cell_hover(r: &CompareReport, k: usize, col: usize) -> Option<String> {
    let n = r.groups.len();
    if col == 0 || r.groups.first()?.power.get(k).is_none() {
        return None;
    }
    if col > n {
        return Some(POWER_HOVER.to_string());
    }
    let p = r.groups[col - 1].power.get(k)?;
    match &p.watts {
        Err(why) => Some(why.clone()),
        Ok(_) if p.runs.len() > 1 => Some(
            p.runs
                .iter()
                .map(|(id, rp)| match &rp.watts {
                    Ok(w) => format!("Run #{id}: {}", analysis::units::fmt_value(*w, "W")),
                    Err(why) => format!("Run #{id}: {why}"),
                })
                .collect::<Vec<_>>()
                .join(", "),
        ),
        Ok(_) => p.runs.first().and_then(|(_, rp)| rp.channel.clone()),
    }
}

/// Draws the comparison.
fn report_ui(ui: &mut egui::Ui, r: &CompareReport, workloads: &[(String, String)]) {
    if r.groups.len() == 1 {
        // An unlabelled run is a group of its own, so a lone group of one is a single run.
        if r.groups[0].group.label.as_deref().is_none_or(|l| l.trim().is_empty()) {
            ui.weak("Tick at least two runs to compare.");
        } else {
            ui.weak("All runs share one label.");
        }
    }
    if let Some(d) = &r.mixed {
        ui.colored_label(theme::warn(ui), format!("Mixed configurations: {}", mixed_fields(d))).on_hover_text(d);
    }
    ui.label(format!("Workload: {}", workload_name(workloads, &r.workload_id)));
    if analysis::bench::is_benchmark(&r.workload_id)
        && let Some((header, rows)) = store::compare::headline_table(r)
    {
        egui::Grid::new("compare-headlines").striped(true).show(ui, |ui| {
            for (j, h) in header.iter().enumerate() {
                // The first column is the headline name; the others carry the group names (a label, or #<run number>).
                ui.strong(if j == 0 { "Headline" } else { h.as_str() });
            }
            ui.end_row();
            let n_headlines = r.groups.first().map_or(0, |g| g.headlines.len());
            for (ri, row) in rows.iter().enumerate() {
                for (j, cell) in row.iter().enumerate() {
                    let resp = ui.label(cell);
                    // The rows after the headlines are power lines (no colour: lower power is not "better").
                    if ri >= n_headlines
                        && let Some(hover) = power_cell_hover(r, ri - n_headlines, j)
                    {
                        resp.on_hover_text(hover);
                    }
                }
                ui.end_row();
            }
        });
        if r.groups.iter().any(|g| !g.power.is_empty()) {
            ui.weak(POWER_NOTE);
        }
    }
    egui::Grid::new("compare-table").striped(true).show(ui, |ui| {
        debug_assert_eq!(GROUP_HEADERS.len(), GROUP_COLUMNS.len());
        for j in GROUP_SHOWN {
            let resp = ui.strong(GROUP_HEADERS[j]);
            match j {
                6 => {
                    resp.on_hover_text(CI_HOVER);
                }
                10 => {
                    resp.on_hover_text("Within noise = not significant (95%)");
                }
                _ => {}
            }
        }
        ui.end_row();
        for i in 0..r.groups.len() {
            let mut cells = group_cells(r, i);
            for j in GROUP_SHOWN {
                // Cell `j` of the store's list; the per-column cases below match on that store index.
                let c = std::mem::take(&mut cells[j]);
                let resp = match j {
                    0 if i == r.baseline => ui.label(egui::RichText::new(c).strong()),
                    // A benchmark's cell is the store's ("see headlines"): the summed rate's Welch test is no result.
                    10 if i != r.baseline && !analysis::bench::is_benchmark(&r.workload_id) => {
                        ui.label(vs_text(r.groups[i].vs_baseline.as_ref()))
                    }
                    _ => ui.label(c),
                };
                // Column 4 is the score; its hover names the caveats of a starred cell.
                let caveats = store::compare::group_caveats(&r.groups[i]);
                if j == 4 && !caveats.is_empty() {
                    resp.on_hover_text(format!("Caveats: {}", caveats.join(", ")));
                }
            }
            ui.end_row();
        }
    });
    if let Some((header, rows)) = power_table(r) {
        egui::Grid::new("compare-power").striped(true).show(ui, |ui| {
            for (j, h) in header.iter().enumerate() {
                ui.strong(if j == 0 { "Power" } else { h.as_str() });
            }
            ui.end_row();
            for (k, row) in rows.iter().enumerate() {
                for (j, cell) in row.iter().enumerate() {
                    let resp = ui.label(cell);
                    if let Some(hover) = power_cell_hover(r, k, j) {
                        resp.on_hover_text(hover);
                    }
                }
                ui.end_row();
            }
        });
        ui.weak(POWER_NOTE);
    }
    if r.groups.iter().any(|g| g.score.is_some() || g.headlines.iter().any(|h| h.score.is_some())) {
        ui.weak(store::score::reference_note());
    }
    if r.groups.iter().any(|g| !store::compare::group_caveats(g).is_empty()) {
        ui.weak(store::score::CAVEAT_LEGEND);
    }
    // A benchmark's summed throughput adds different units: no chart of it (the headline table is its result).
    if !analysis::bench::is_benchmark(&r.workload_id) {
        let unit = if r.ops_unit.is_empty() || r.ops_unit == "mixed" { "ops" } else { r.ops_unit.as_str() };
        let caption = if r.ops_unit == store::compare::MIXED_UNITS {
            "Throughput (units differ between groups, see the table), higher is better".to_string()
        } else {
            format!("Throughput ({unit}/s), higher is better")
        };
        ui.weak(caption).on_hover_text("Dots: repeats. Large dot: mean. Bars: 95% CI.");
        chart(ui, r);
    }
    if !r.thermal.is_empty() {
        ui.strong("Thermal")
            .on_hover_text("Compare only runs with the same idle start, fans and room temperature");
        egui::Grid::new("compare-thermal").striped(true).show(ui, |ui| {
            for j in THERMAL_SHOWN {
                ui.strong(THERMAL_HEADERS[j]);
            }
            ui.end_row();
            for i in 0..r.thermal.len() {
                let (shown, dropped) = thermal_shown(&thermal_cells(r, i));
                for (j, cell) in THERMAL_SHOWN.into_iter().zip(shown) {
                    let resp = ui.label(cell);
                    if j == THERMAL_STEADY {
                        resp.on_hover_text(&dropped);
                    }
                }
                ui.end_row();
            }
        });
    }
}

/// Keys of `FrameTimes::key_values` shown as cells (the rest is in the Median cell's hover via summary_line).
const FRAME_SHOWN: [&str; 4] = ["Median", "p99", "1% low", "Stutter"];

/// The shown cells of a frame-time row, one per [`FRAME_SHOWN`] entry: the store's value text, "-" when absent. A
/// run that is not resolvable shows its status (the text before the first ':') in the first cell.
fn frame_cells(ft: &store::FrameTimes) -> Vec<String> {
    let kv = ft.key_values();
    let get = |k: &str| kv.iter().find(|(key, _)| key == k).map(|(_, v)| v.as_str());
    if !ft.stats.resolvable {
        let status = get("Status").map_or("-", |s| s.split(':').next().unwrap_or(s).trim());
        let mut cells = vec!["-".to_string(); FRAME_SHOWN.len()];
        cells[0] = status.to_string();
        return cells;
    }
    FRAME_SHOWN.iter().map(|k| get(k).unwrap_or("-").to_string()).collect()
}

/// The frame-time table (one row per compared run that has frame times); nothing when there are none.
fn frame_times_ui(ui: &mut egui::Ui, r: &CompareReport, rows: &[(usize, i64, store::FrameTimes)]) {
    if rows.is_empty() {
        return;
    }
    ui.strong("Frame times").on_hover_text(store::FRAME_TIMES_NOTE);
    egui::Grid::new("compare-frame-times").striped(true).show(ui, |ui| {
        ui.strong("Label");
        ui.strong("Run");
        for k in FRAME_SHOWN {
            ui.strong(k);
        }
        ui.end_row();
        for (gi, id, ft) in rows {
            let Some(g) = r.groups.get(*gi) else { continue };
            ui.label(&g.group.name);
            ui.label(format!("#{id}"));
            for (j, cell) in frame_cells(ft).into_iter().enumerate() {
                let resp = ui.label(cell);
                if j == 0 {
                    resp.on_hover_text(ft.summary_line());
                }
            }
            ui.end_row();
        }
    });
}

/// The lines of the regression's own notes that the page does not already show, in order.
fn extra_regression_notes(page: &[CompareNote], reg: &[CompareNote]) -> Vec<String> {
    reg.iter().filter(|n| !page.contains(n)).map(note_text).collect()
}

/// The shown cells of a thermal row (`cells` in the store's order, one per [`THERMAL_SHOWN`] entry) and the hover of
/// its Steady cell: one "{header}: {value}" line per column that is not shown.
fn thermal_shown(cells: &[String]) -> (Vec<String>, String) {
    let shown = THERMAL_SHOWN.iter().map(|&j| cells[j].clone()).collect();
    let hover = (0..cells.len())
        .filter(|j| !THERMAL_SHOWN.contains(j))
        .map(|j| format!("{}: {}", THERMAL_HEADERS[j], cells[j]))
        .collect::<Vec<_>>()
        .join("\n");
    (shown, hover)
}

fn chart(ui: &mut egui::Ui, r: &CompareReport) {
    let names: Vec<String> = r.groups.iter().map(|g| g.group.name.clone()).collect();
    let n = names.len();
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
                let color = theme::series(i);
                let name = g.group.name.clone();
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
        // The headers pair with the store's 11-wide lists by index; the shown columns are index maps into them.
        assert_eq!(GROUP_HEADERS.len(), GROUP_COLUMNS.len());
        assert_eq!(THERMAL_HEADERS.len(), store::compare::THERMAL_COLUMNS.len());
        assert_eq!(GROUP_SHOWN.len(), 8);
        assert!(GROUP_SHOWN.iter().all(|&j| j < GROUP_COLUMNS.len()));
        assert_eq!(GROUP_COLUMNS[GROUP_SHOWN[6]], "95% CI");
        assert_eq!(GROUP_HEADERS[GROUP_SHOWN[6]], "95% CI");
        assert_eq!(GROUP_COLUMNS[GROUP_SHOWN[GROUP_SHOWN.len() - 1]], "vs baseline");
        assert_eq!(GROUP_COLUMNS[GROUP_SHOWN[5]], "mean");
        assert_eq!(THERMAL_SHOWN.len(), 7);
        assert!(THERMAL_SHOWN.iter().all(|&j| j < store::compare::THERMAL_COLUMNS.len()));
        assert_eq!(store::compare::THERMAL_COLUMNS[THERMAL_SHOWN[THERMAL_SHOWN.len() - 1]], "vs baseline");
        assert_eq!(store::compare::THERMAL_COLUMNS[THERMAL_SHOWN[5]], "°C/W");
        assert_eq!(store::compare::THERMAL_COLUMNS[THERMAL_SHOWN[3]], "steady");
        assert_eq!(THERMAL_SHOWN[3], THERMAL_STEADY);
        // Both maps ascend, so the shown columns keep the store's order.
        assert!(GROUP_SHOWN.windows(2).all(|w| w[0] < w[1]));
        assert!(THERMAL_SHOWN.windows(2).all(|w| w[0] < w[1]));
    }

    /// A one-group report with one thermal row (every optional value present except the cooldown).
    fn thermal_report() -> CompareReport {
        use store::compare::{GroupReport, ThermalRow};
        let fit = analysis::thermal::ThermalFit {
            baseline_kind: analysis::thermal::BaselineKind::Idle,
            baseline_temp_c: 40.0,
            baseline_power_w: Some(20.0),
            load_s: 300.0,
            peak_temp_c: 80.0,
            steady_window_s: 60.0,
            steady_temp_c: 78.0,
            steady_power_w: Some(120.0),
            rise_c: 38.0,
            slope_c_per_min: Some(0.0),
            steady: true,
            time_to_steady_s: Some(100.0),
            c_per_w: Some(0.3),
            cooldown: None,
            ambient_c: Some(22.0),
            over_ambient_c: Some(56.0),
        };
        let subject =
            store::ThermalSubject { label: "CPU package".into(), temp_channel: "amd.tctl".into(), power_channel: None, fit };
        CompareReport {
            workload_id: "w".into(),
            baseline: 0,
            groups: vec![GroupReport {
                group: analysis::ConfigGroup {
                    label: Some("a".into()),
                    name: "a".into(),
                    run_ids: vec![7],
                    samples: vec![1.0],
                    stats: None,
                },
                run_means: Vec::new(),
                errors: 0,
                vs_baseline: None,
                score: None,
                score_caveats: Vec::new(),
                ops_unit: "ops".into(),
                headlines: Vec::new(),
                power: Vec::new(),
            }],
            notes: Vec::new(),
            mixed: None,
            thermal: vec![ThermalRow { group: 0, run_id: 7, subject, vs_baseline_pct: Some(5.0) }],
            ops_unit: "ops".into(),
        }
    }

    #[test]
    fn thermal_shown_lines_up_with_the_shown_headers() {
        let r = thermal_report();
        let cells = thermal_cells(&r, 0);
        assert_eq!(cells.len(), THERMAL_HEADERS.len());
        let (shown, hover) = thermal_shown(&cells);
        assert_eq!(shown.len(), THERMAL_SHOWN.len());
        let at = |header: &str| THERMAL_SHOWN.iter().position(|&j| THERMAL_HEADERS[j] == header).expect(header);
        assert_eq!(shown[at("Label")], "a");
        assert_eq!(shown[at("Run")], "7");
        assert_eq!(shown[at("°C/W")], "0.300");
        assert_eq!(shown[at("Vs baseline")], "+5.0 %");
        assert_eq!(shown[at("Steady")], cells[THERMAL_STEADY]);
        // The Steady hover holds the four columns that are not shown, with their headers.
        let lines: Vec<&str> = hover.lines().collect();
        assert_eq!(lines.len(), 4, "{hover}");
        for (line, j) in lines.iter().zip([3, 6, 7, 10]) {
            assert_eq!(*line, format!("{}: {}", THERMAL_HEADERS[j], cells[j]));
        }
        assert!(hover.contains("Over ambient: +56.0 °C"), "{hover}");
    }

    #[test]
    fn thermal_table_renders_only_the_shown_columns() {
        let r = thermal_report();
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &r, &[]));
        let has = |t: &str| lines.iter().any(|l| l == t);
        for j in THERMAL_SHOWN {
            assert!(has(THERMAL_HEADERS[j]), "missing header {}: {lines:?}", THERMAL_HEADERS[j]);
        }
        for j in (0..THERMAL_HEADERS.len()).filter(|j| !THERMAL_SHOWN.contains(j)) {
            assert!(!has(THERMAL_HEADERS[j]), "dropped header shown: {}", THERMAL_HEADERS[j]);
        }
        assert!(has("0.300"), "{lines:?}");
        assert!(!has("+56.0 °C"), "{lines:?}");
    }

    #[test]
    fn group_table_renders_only_the_shown_columns() {
        let r = thermal_report();
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &r, &[]));
        for j in GROUP_SHOWN {
            assert!(lines.iter().any(|l| l == GROUP_HEADERS[j]), "missing {}: {lines:?}", GROUP_HEADERS[j]);
        }
        for j in (0..GROUP_HEADERS.len()).filter(|j| !GROUP_SHOWN.contains(j)) {
            assert!(!lines.iter().any(|l| l == GROUP_HEADERS[j]), "dropped header shown: {}", GROUP_HEADERS[j]);
        }
    }

    fn head(name: &str, score: Option<f64>, caveats: &[&str], not_supported: bool) -> store::compare::HeadlineReport {
        store::compare::HeadlineReport {
            key: name.to_lowercase(),
            name: name.into(),
            in_overall: name != "VRAM",
            score,
            caveats: caveats.iter().map(|c| c.to_string()).collect(),
            not_supported,
            vs_baseline: None,
        }
    }

    /// A two-group `bench.gpu` report: the first group has all its headlines, the second cannot run Raster.
    fn bench_report() -> CompareReport {
        let mut r = thermal_report();
        r.workload_id = "bench.gpu".into();
        r.thermal.clear();
        r.ops_unit = store::compare::MIXED_UNITS.into();
        r.groups[0].ops_unit = store::compare::MIXED_UNITS.into();
        let mut b = r.groups[0].clone();
        r.groups[0].headlines =
            vec![
                head("Compute", Some(1000.0), &[], false),
                head("Raster", Some(2000.0), &["errors"], false),
                head("VRAM", Some(3000.0), &[], false),
            ];
        b.group.label = Some("b".into());
        b.group.name = "b".into();
        b.group.run_ids = vec![8];
        b.headlines = vec![
            head("Compute", Some(1100.0), &[], false),
            head("Raster", None, &[], true),
            head("VRAM", Some(3100.0), &[], false),
        ];
        r.groups.push(b);
        r
    }

    #[test]
    fn a_benchmark_report_shows_the_headline_table_and_no_summed_throughput_chart() {
        let r = bench_report();
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &r, &[]));
        let has = |t: &str| lines.iter().any(|l| l == t);
        assert!(has("Headline") && has("Compute") && has("Raster"), "{lines:?}");
        // The headline outside the overall score (the table also has a Score column) says so in its label.
        assert!(has("VRAM (not in the overall score)") && !has("VRAM"), "{lines:?}");
        assert!(has("a") && has("b"), "{lines:?}");
        assert!(has(store::score::NOT_SUPPORTED), "{lines:?}");
        assert!(has("vs baseline (b)"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Throughput (")), "{lines:?}");
        // The caveat of a group's headline is explained; the reference note is there because a headline has a score.
        assert!(has(store::score::CAVEAT_LEGEND), "{lines:?}");
        assert!(has(&store::score::reference_note()), "{lines:?}");
        // A stress report keeps its throughput caption and has no headline table.
        let s = thermal_report();
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &s, &[]));
        assert!(lines.iter().any(|l| l.starts_with("Throughput (")), "{lines:?}");
        assert!(!lines.iter().any(|l| l == "Headline"), "{lines:?}");
    }

    #[test]
    fn a_benchmark_group_table_has_no_rate_and_no_rate_comparison_but_another_workload_keeps_both() {
        let mut r = bench_report();
        let w = welch(3.2, true);
        for (g, mean) in r.groups.iter_mut().zip([123_456_789.0, 120_000_000.0]) {
            g.group.stats = analysis::sample_stats(&[mean, mean * 1.01, mean * 0.99]);
            g.vs_baseline = Some(w);
        }
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &r, &[]));
        let rate = |v: f64| analysis::units::fmt_rate(v, "ops");
        for v in [123_456_789.0, 120_000_000.0, 123_456_789.0 * 0.99, 120_000_000.0 * 1.01] {
            assert!(!lines.iter().any(|l| l.contains(&rate(v))), "{} in {lines:?}", rate(v));
        }
        assert!(lines.iter().any(|l| l == store::compare::MIXED_UNITS), "{lines:?}");
        assert!(lines.iter().any(|l| l == "see headlines"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("faster") || l.contains("slower")), "{lines:?}");
        // Control: a workload that is not a benchmark shows its rate and its comparison.
        let mut s = thermal_report();
        s.groups[0].group.stats = analysis::sample_stats(&[123_456_789.0, 123_456_789.0 * 1.01]);
        s.groups.push(s.groups[0].clone());
        s.groups[1].group.label = Some("b".into());
        s.groups[1].group.name = "b".into();
        s.groups[1].vs_baseline = Some(w);
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &s, &[]));
        assert!(lines.iter().any(|l| l.contains(&rate(123_456_789.0 * 1.005))), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("faster")), "{lines:?}");
    }

    /// A `bench.gpu` regression report of `labels` (one run each): Compute falls by 10 % from the second label on,
    /// Raster holds and Ray tracing is not supported by the second label.
    fn bench_regression_report(labels: &[&str]) -> BenchRegressionReport {
        use store::score::{Headline, NotScored, RunScore};
        let scored = |v: f64| RunScore::Scored {
            score: v,
            repeat_scores: vec![v - 5.0, v, v + 5.0],
            ci95_half: None,
            caveats: Vec::new(),
        };
        let h = |key: &str, name: &str, score| Headline { key: key.into(), name: name.into(), in_overall: true, score };
        let runs = labels
            .iter()
            .enumerate()
            .map(|(i, l)| store::BenchRun {
                run_id: i as i64 + 1,
                label: Some((*l).into()),
                headlines: vec![
                    h("compute", "Compute", scored(if i == 0 { 1000.0 } else { 900.0 })),
                    h("raster", "Raster", scored(2000.0)),
                    h(
                        "ray",
                        "Ray tracing",
                        if i == 0 { scored(500.0) } else { RunScore::NotScored(NotScored::NotSupported { parts: vec![] }) },
                    ),
                ],
            })
            .collect();
        let input = store::BenchRegressionInput {
            workload_id: "bench.gpu".into(),
            labels: Vec::new(),
            runs,
            notes: Vec::new(),
            mixed: None,
        };
        input.report(&RegressionParams::default())
    }

    #[test]
    fn a_benchmark_comparison_draws_its_headline_regression_and_never_a_not_available_text() {
        let mut v = CompareView::new();
        // A leftover stress regression error must not show for a benchmark.
        v.regression = Some(Err("stale".into()));
        v.result = Some(Ok(bench_report()));
        let draw = |v: &mut CompareView| crate::monitor::test_text::rendered_lines(1400.0, |ui| v.regression_ui(ui));
        assert_eq!(draw(&mut v), Vec::<String>::new());
        // Two configs: the section header (collapsed by default); one config: nothing; an error: always shown.
        v.bench_regression = Some(Ok(bench_regression_report(&["a", "b"])));
        assert_eq!(draw(&mut v), ["Peak before regression"]);
        v.bench_regression = Some(Ok(bench_regression_report(&["a"])));
        assert_eq!(draw(&mut v), Vec::<String>::new());
        v.bench_regression = Some(Err("boom".into()));
        assert_eq!(draw(&mut v), ["boom"]);
        // Any other workload keeps its own behaviour (here the stress error line) and never draws the benchmark one.
        v.bench_regression = Some(Ok(bench_regression_report(&["a", "b"])));
        v.result = Some(Ok(thermal_report()));
        assert_eq!(draw(&mut v), ["stale"]);
        assert!(v.regression().is_some() && v.bench_regression().is_some());
    }

    #[test]
    fn the_benchmark_thresholds_change_the_report_from_the_cached_input() {
        let mut v = CompareView::new();
        let runs = bench_regression_report(&["a", "b"]).runs;
        let input = store::BenchRegressionInput {
            workload_id: "bench.gpu".into(),
            labels: Vec::new(),
            runs,
            notes: Vec::new(),
            mixed: None,
        };
        v.bench_reg_input = Some(((vec![1, 2], false, false), Ok(input)));
        v.rebuild_regression();
        let compute = |v: &CompareView| {
            let Some(Ok(r)) = v.bench_regression() else { panic!("no benchmark regression") };
            store::headline_verdict_text(&r.headlines[0], 1)
        };
        assert_eq!(compute(&v), "regression");
        // The 10 % drop is below a 50 % threshold: the same cached input, no store.
        v.set_regression_params(RegressionParams { drop_pct: 50.0, clock_tol_pct: 1.0 });
        assert_eq!(compute(&v), "no significant change");
        assert!(v.regression().is_none());
    }

    /// Records a finished `bench.memory` run labelled `label`, every part at its reference throughput.
    fn record_bench_memory(db: &Path, label: &str) -> i64 {
        use engine::{PartSummary, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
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
        let id = rec
            .record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec,
                descriptor,
                resolved_params: json!({}),
                threads: 4,
                channels: Vec::new(),
                system: engine::SystemInfo { schema: 1, ..engine::SystemInfo::default() },
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        let repeats: Vec<RepeatSummary> = (0..3u32)
            .map(|i| {
                let parts: Vec<PartSummary> = def
                    .parts
                    .iter()
                    .map(|p| {
                        let (rid, version, variant) = p.reference;
                        let row = analysis::score::reference_variant(rid, version, variant).expect("a reference row");
                        let ops_per_sec = row.ops_per_sec * (1.0 + f64::from(i) * 0.001);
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
        rec.record(&RunEvent::Finished(RunSummary {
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
        id
    }

    #[test]
    fn recomputing_a_benchmark_comparison_builds_a_headline_regression_and_shows_no_refusal() {
        let db = std::env::temp_dir().join(format!("sb-gui-compare-{}.db", uuid::Uuid::new_v4()));
        let ids = vec![record_bench_memory(&db, "a"), record_bench_memory(&db, "b")];
        let mut v = CompareView::new();
        v.set_runs(ids);
        v.recompute(&db);
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.regression_ui(ui));
        let page = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.ui(ui, &db, &[]));
        let md = v.export_content(reportgen::Format::Markdown);
        let html = v.export_content(reportgen::Format::Html);
        for ext in ["", "-wal", "-shm"] {
            let mut p = db.clone().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
        let Some(Ok(r)) = &v.result else { panic!("the comparison failed: {:?}", v.result.as_ref().map(|_| ())) };
        assert!(analysis::bench::is_benchmark(&r.workload_id) && r.groups.len() == 2);
        // The regression is the benchmark one: per headline, in the benchmark's group order; the stress one stays empty.
        assert!(v.reg_input.is_none() && v.regression.is_none() && v.regression().is_none());
        assert!(v.bench_reg_input.is_some());
        let Some(Ok(b)) = v.bench_regression() else { panic!("no benchmark regression: {:?}", v.bench_regression()) };
        assert_eq!(b.workload_id, "bench.memory");
        assert_eq!(b.headlines.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["Bandwidth", "Latency"]);
        // Both labels hold the same scores: the second is no regression, whatever the headline.
        for h in &b.headlines {
            let verdicts: Vec<String> = (0..2).map(|i| store::headline_verdict_text(h, i)).collect();
            assert_eq!(verdicts, ["baseline", "no significant change"], "{}", h.name);
        }
        assert!(v.mixed_refusal.is_none() && v.export_result.is_none());
        assert_eq!(lines, ["Peak before regression"], "{lines:?}");
        // No "not available" text, and not the store's old refusal either, anywhere on the page.
        let refusal = "compare their headline scores with";
        assert!(!page.iter().any(|l| l.contains(refusal) || l.contains("not available")), "{page:?}");
        assert!(page.iter().any(|l| l == "Peak before regression"), "{page:?}");
        // The export carries the per-headline regression section.
        for (stem, content) in [md.expect("a Markdown export"), html.expect("an HTML export")] {
            assert!(!stem.is_empty());
            assert!(!content.contains(refusal), "the refusal text is in the report");
            assert!(!content.contains("not available for benchmarks"), "a refusal is in the report");
            assert!(content.contains("Peak before regression (headline scores)"), "no regression section in the report");
            assert!(!content.contains("clock-normalised"), "the stress section is in the report");
        }
    }

    #[test]
    fn a_benchmark_comparison_exports_its_per_headline_verdicts() {
        let mut v = CompareView::new();
        v.result = Some(Ok(bench_report()));
        // A leftover stress regression must not reach a benchmark export.
        v.regression = Some(Err("stale".into()));
        let (_, none) = v.export_content(reportgen::Format::Markdown).unwrap();
        assert!(!none.contains("Peak before regression") && !none.contains("stale"), "{none}");
        v.bench_regression = Some(Ok(bench_regression_report(&["a", "b"])));
        let (_, md) = v.export_content(reportgen::Format::Markdown).unwrap();
        assert!(md.contains("Peak before regression (headline scores)"), "{md}");
        assert!(md.contains("Compute") && md.contains("regression") && md.contains("skipped (not supported)"), "{md}");
        assert!(md.contains("b (peak)") || md.contains("a (peak)"), "{md}");
        v.bench_regression = Some(Err("boom".into()));
        let (_, md) = v.export_content(reportgen::Format::Markdown).unwrap();
        assert!(md.contains("Peak before regression (headline scores)") && md.contains("boom"), "{md}");
        // A stress comparison keeps its own section.
        v.bench_regression = None;
        v.result = Some(Ok(thermal_report()));
        let (_, md) = v.export_content(reportgen::Format::Markdown).unwrap();
        assert!(!md.contains("headline scores)"), "{md}");
    }

    /// Records a finished stress run `test.mock` labelled `label` with three repeats around `ops` ops/s.
    fn record_stress(db: &Path, label: &str, ops: f64) -> i64 {
        use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
        use serde_json::json;
        let mut store = Store::open(db).unwrap();
        let mut spec = RunSpec::new("test.mock", workload_api::Mode::Stress);
        spec.label = Some(label.into());
        let descriptor = workload_api::Descriptor {
            id: "test.mock".into(),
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
                system: engine::SystemInfo { schema: 1, ..engine::SystemInfo::default() },
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        let repeats: Vec<RepeatSummary> = (0..3u32)
            .map(|i| RepeatSummary {
                repeat: i,
                wall_ns: 1,
                busy_ns: 1,
                ops: 1,
                bytes: 0,
                ops_per_sec: ops + f64::from(i),
                iterations: 1,
                errors: 0,
                parts: Vec::new(),
                skipped_parts: Vec::new(),
            })
            .collect();
        rec.record(&RunEvent::Finished(RunSummary {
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
        id
    }

    #[test]
    fn a_stress_comparison_keeps_its_stress_regression_and_has_no_benchmark_one() {
        let db = std::env::temp_dir().join(format!("sb-gui-compare-{}.db", uuid::Uuid::new_v4()));
        let ids = vec![record_stress(&db, "a", 100.0), record_stress(&db, "b", 80.0)];
        let mut v = CompareView::new();
        v.set_runs(ids);
        v.recompute(&db);
        let page = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.regression_ui(ui));
        for ext in ["", "-wal", "-shm"] {
            let mut p = db.clone().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
        assert!(matches!(v.regression(), Some(Ok(r)) if r.progression.configs.len() == 2), "{:?}", v.regression());
        assert!(v.bench_regression().is_none() && v.bench_reg_input.is_none() && v.reg_input.is_some());
        assert_eq!(page, ["Peak before regression"], "{page:?}");
    }

    #[test]
    fn changing_params_clears_export_line() {
        let mut v = CompareView::new();
        v.export_result = Some(Ok(PathBuf::from("x.html")));
        v.set_regression_params(RegressionParams { drop_pct: 7.5, clock_tol_pct: 3.0 });
        assert!(v.export_result.is_none());
    }

    /// Frame times with the given median and fastest-1% values (a run is resolvable when p1 >= half the median).
    fn frame_times_of(p50_ms: f64, p1_ms: f64) -> store::FrameTimes {
        store::FrameTimes {
            iterations: 3,
            stats: analysis::frametime::FrameTimeStats {
                frames: 177,
                min_ms: p1_ms,
                max_ms: p50_ms * 2.0,
                mean_ms: p50_ms,
                p1_ms,
                p50_ms,
                p95_ms: p50_ms * 1.1,
                p99_ms: p50_ms * 1.2,
                avg_fps: 1000.0 / p50_ms,
                low_1pct_fps: 1000.0 / (p50_ms * 1.5),
                stutter_threshold_ms: p50_ms * 2.0,
                stutter_frames: 2,
                resolvable: p1_ms >= p50_ms * 0.5,
            },
            first_excluded: 3,
            first_median_ms: Some(p50_ms * 1.25),
            with_first: None,
        }
    }

    #[test]
    fn frame_cells_take_the_store_text() {
        let ok = frame_times_of(0.32, 0.3);
        assert!(ok.stats.resolvable);
        let kv = ok.key_values();
        let value = |k: &str| kv.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone()).unwrap();
        let want: Vec<String> = FRAME_SHOWN.iter().map(|k| value(k)).collect();
        assert_eq!(frame_cells(&ok), want);
        assert_eq!(frame_cells(&ok).len(), FRAME_SHOWN.len());
        let skewed = frame_times_of(0.32, 0.01);
        assert!(!skewed.stats.resolvable);
        assert_eq!(frame_cells(&skewed), ["not resolvable", "-", "-", "-"]);
    }

    /// Records a finished `gpu.raster` run labelled `label` whose 3 batches of 60 frames take `frame_ns` each.
    fn record_scene(db: &Path, label: &str, frame_ns: f64) -> i64 {
        use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
        use serde_json::json;
        let mut store = Store::open(db).unwrap();
        let mut spec = RunSpec::new("gpu.raster", workload_api::Mode::Stress);
        spec.label = Some(label.into());
        let descriptor = workload_api::Descriptor {
            id: "gpu.raster".into(),
            version: "1".into(),
            class: workload_api::WorkloadClass::Gpu,
            name: "raster".into(),
            description: "raster".into(),
            stresses: Vec::new(),
            params_schema: json!({"type": "object"}),
            default_params: json!({}),
            ops_unit: "frames".into(),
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
                system: engine::SystemInfo { schema: 1, ..engine::SystemInfo::default() },
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        for i in 0..3u64 {
            let mut ns = vec![frame_ns; 60];
            ns[0] = frame_ns * 1.25;
            rec.record(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: 0,
                index: i,
                t_start_ns: i * 1000,
                duration_ns: 1000,
                ops: 1,
                bytes: 0,
                extra: workload_api::frametime::encode(&ns),
                lp: None,
            }))
            .unwrap();
        }
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 3,
            errors: 0,
            repeats: vec![RepeatSummary {
                repeat: 0,
                wall_ns: 1,
                busy_ns: 1,
                ops: 1,
                bytes: 0,
                ops_per_sec: 1.0,
                iterations: 3,
                errors: 0,
                parts: Vec::new(),
                skipped_parts: Vec::new(),
            }],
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

    fn remove_db(db: &Path) {
        for ext in ["", "-wal", "-shm"] {
            let mut p = db.to_path_buf().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
    }

    /// A two-group report of workload `w` (so a CPU package line) whose runs 7 and 8 read 100 W and 90 W; the first
    /// group gets a second run (9) of 110 W when `pair` is set.
    fn power_report(pair: bool) -> CompareReport {
        use store::{PowerSubject, RunPower};
        let mut r = thermal_report();
        r.thermal.clear();
        let mut b = r.groups[0].clone();
        b.group.label = Some("b".into());
        b.group.name = "b".into();
        b.group.run_ids = vec![8];
        r.groups.push(b);
        if pair {
            r.groups[0].group.run_ids.push(9);
        }
        let reading = |w: f64| {
            vec![RunPower { subject: PowerSubject::CpuPackage, channel: Some("amd.package_power".into()), watts: Ok(w) }]
        };
        let mut map: std::collections::HashMap<i64, Vec<RunPower>> =
            [(7, reading(100.0)), (8, reading(90.0))].into();
        if pair {
            map.insert(9, reading(110.0));
        }
        store::compare::attach_power(&mut r, &map);
        r
    }

    #[test]
    fn power_cell_hover_names_why_a_cell_is_empty_the_runs_of_a_group_or_the_sensor() {
        let mut r = power_report(false);
        assert_eq!(power_cell_hover(&r, 0, 0), None);
        assert_eq!(power_cell_hover(&r, 0, 1).as_deref(), Some("amd.package_power"));
        assert_eq!(power_cell_hover(&r, 0, 3).as_deref(), Some(POWER_HOVER));
        // A group without a reading says why; the change next to it is still the change hover.
        r.groups[1].power[0].watts = Err(store::POWER_NO_SENSOR.into());
        assert_eq!(power_cell_hover(&r, 0, 2).as_deref(), Some(store::POWER_NO_SENSOR));
        assert_eq!(power_cell_hover(&r, 0, 3).as_deref(), Some(POWER_HOVER));
        // A group of several runs lists them.
        let r = power_report(true);
        assert_eq!(power_cell_hover(&r, 0, 1).as_deref(), Some("Run #7: 100 W, Run #9: 110 W"));
        assert_eq!(power_cell_hover(&r, 0, 2).as_deref(), Some("amd.package_power"));
        // No such line, no hover.
        assert_eq!(power_cell_hover(&r, 1, 1), None);
        assert_eq!(power_cell_hover(&thermal_report(), 0, 1), None);
    }

    #[test]
    fn a_stress_report_shows_its_power_table_and_a_benchmark_one_a_power_row() {
        let r = power_report(false);
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &r, &[]));
        let has = |t: &str| lines.iter().any(|l| l == t);
        assert!(has("Power") && has("CPU package") && has("100 W") && has("90.0 W") && has("-10.00%"), "{lines:?}");
        assert!(has("vs baseline (b)"), "{lines:?}");
        assert_eq!(lines.iter().filter(|l| *l == POWER_NOTE).count(), 1, "{lines:?}");
        // No power lines, no table and no note.
        let none = thermal_report();
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &none, &[]));
        assert!(!lines.iter().any(|l| l == "Power" || l == POWER_NOTE), "{lines:?}");
        // A benchmark carries it as the last row of its headline grid, with one note.
        let mut b = bench_report();
        store::compare::attach_power(
            &mut b,
            &[7, 8]
                .map(|id| {
                    let p = store::RunPower {
                        subject: store::PowerSubject::Gpu,
                        channel: Some("nvml.gpu0_power".into()),
                        watts: Ok(200.0 + id as f64),
                    };
                    (id, vec![p])
                })
                .into(),
        );
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| report_ui(ui, &b, &[]));
        let has = |t: &str| lines.iter().any(|l| l == t);
        assert!(has("Power (GPU)") && has("207 W") && has("208 W"), "{lines:?}");
        assert!(!has("Power"), "{lines:?}");
        assert_eq!(lines.iter().filter(|l| *l == POWER_NOTE).count(), 1, "{lines:?}");
    }

    #[test]
    fn the_power_cache_survives_a_baseline_change_and_is_cleared_by_set_runs() {
        let db = std::env::temp_dir().join(format!("sb-gui-compare-{}.db", uuid::Uuid::new_v4()));
        let ids = vec![record_stress(&db, "a", 100.0), record_stress(&db, "b", 80.0)];
        let mut v = CompareView::new();
        v.set_runs(ids.clone());
        v.recompute(&db);
        assert_eq!(v.power_cache.len(), 2, "{:?}", v.result);
        let Some(Ok(r)) = &v.result else { panic!("{:?}", v.result) };
        // The test runs have no power sensor: a line with a reason, not a missing line.
        assert_eq!(r.groups[0].power[0].watts, Err(store::POWER_NO_SENSOR.to_string()));
        // A different baseline, a label change and a filter change read nothing again.
        v.power_cache.get_mut(&ids[0]).unwrap()[0].watts = Ok(12.0);
        v.baseline_run = Some(ids[1]);
        v.recompute(&db);
        v.mark_stale();
        v.set_include_failed(true);
        v.recompute(&db);
        assert_eq!(v.power_cache.len(), 2);
        let Some(Ok(r)) = &v.result else { panic!("{:?}", v.result) };
        assert_eq!(r.groups.iter().find(|g| g.group.run_ids == [ids[0]]).unwrap().power[0].watts, Ok(12.0));
        v.set_runs(ids);
        assert!(v.power_cache.is_empty());
        remove_db(&db);
    }

    #[test]
    fn a_scene_comparison_shows_one_frame_time_row_per_run() {
        let db = std::env::temp_dir().join(format!("sb-gui-compare-{}.db", uuid::Uuid::new_v4()));
        let a = record_scene(&db, "fast", 320_000.0);
        let b = record_scene(&db, "slow", 640_000.0);
        let mut v = CompareView::new();
        v.set_runs(vec![a, b]);
        v.recompute(&db);
        assert_eq!(v.frame_rows.len(), 2, "{:?}", v.result);
        assert_eq!(v.frame_cache.len(), 2);
        let Some(Ok(r)) = &v.result else { panic!("{:?}", v.result) };
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| frame_times_ui(ui, r, &v.frame_rows));
        assert!(lines.iter().any(|l| l == "Frame times"), "{lines:?}");
        let store = Store::open(&db).unwrap();
        let mut medians = Vec::new();
        for id in [a, b] {
            let ft = store.frame_times(id).unwrap().expect("frame times");
            let median = ft.key_values().into_iter().find(|(k, _)| k == "Median").unwrap().1;
            assert!(lines.iter().any(|l| l == &format!("#{id}")), "#{id}: {lines:?}");
            assert!(lines.contains(&median), "{median}: {lines:?}");
            medians.push(median);
        }
        assert_ne!(medians[0], medians[1]);
        // A baseline change recomputes without re-reading: same cache, same rows.
        let before: Vec<_> = v.frame_rows.iter().map(|(g, id, f)| (*g, *id, f.key_values())).collect();
        v.baseline_run = Some(b);
        v.recompute(&db);
        assert_eq!(v.frame_cache.len(), 2);
        let after: Vec<_> = v.frame_rows.iter().map(|(g, id, f)| (*g, *id, f.key_values())).collect();
        assert_eq!(before, after);
        // A stress comparison has no frame times and no section.
        let s = vec![record_stress(&db, "a", 100.0), record_stress(&db, "b", 80.0)];
        v.set_runs(s);
        v.recompute(&db);
        assert!(v.frame_rows.is_empty());
        assert!(matches!(&v.result, Some(Ok(_))), "{:?}", v.result);
        let Some(Ok(r)) = &v.result else { panic!() };
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| frame_times_ui(ui, r, &v.frame_rows));
        remove_db(&db);
        assert!(!lines.iter().any(|l| l == "Frame times"), "{lines:?}");
    }

    /// Records a finished stress run without a label.
    fn record_unlabelled(db: &Path, ops: f64) -> i64 {
        let id = record_stress(db, "tmp", ops);
        Store::open(db).unwrap().set_labels(&[id], None).unwrap();
        id
    }

    fn group_names(v: &CompareView) -> Vec<String> {
        match v.result() {
            Some(Ok(r)) => r.groups.iter().map(|g| g.group.name.clone()).collect(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn unlabelled_runs_are_groups_named_by_run_number_and_any_group_can_be_the_baseline() {
        let db = std::env::temp_dir().join(format!("sb-gui-compare-{}.db", uuid::Uuid::new_v4()));
        let (a, b) = (record_unlabelled(&db, 100.0), record_unlabelled(&db, 80.0));
        let mut v = CompareView::new();
        v.set_runs(vec![a, b]);
        v.recompute(&db);
        assert_eq!(group_names(&v), [format!("#{a}"), format!("#{b}")]);
        let Some(Ok(r)) = v.result() else { panic!() };
        assert_eq!(r.baseline, 0);
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.ui(ui, &db, &[]));
        for name in [format!("#{a}"), format!("#{b}")] {
            assert!(lines.contains(&name), "{name} in {lines:?}");
        }
        assert!(!lines.iter().any(|l| l.contains("(unlabelled)")), "{lines:?}");
        // The default entry is shown under the first group's name; picking the second group makes it the baseline.
        let head = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.header(ui));
        assert!(head.contains(&format!("#{a}")) && !head.contains(&format!("#{b}")), "{head:?}");
        v.baseline_run = Some(b);
        v.stale = true;
        v.recompute(&db);
        let Some(Ok(r)) = v.result() else { panic!("{:?}", v.result()) };
        assert_eq!(r.baseline, 1);
        assert!(r.groups[1].vs_baseline.is_none() && r.groups[0].vs_baseline.is_some());
        let head = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.header(ui));
        assert!(head.contains(&format!("#{b}")) && !head.contains(&format!("#{a}")), "{head:?}");
        // A baseline run that is not compared falls back to the first group.
        v.baseline_run = Some(9999);
        v.recompute(&db);
        assert_eq!(v.baseline_run, None);
        assert!(matches!(v.result(), Some(Ok(r)) if r.baseline == 0), "{:?}", v.result());
        // A lone unlabelled run asks for a second one; a lone labelled group keeps the old note.
        v.set_runs(vec![a]);
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.ui(ui, &db, &[]));
        assert!(lines.iter().any(|l| l == "Tick at least two runs to compare."), "{lines:?}");
        assert!(!lines.iter().any(|l| l == "All runs share one label."), "{lines:?}");
        Store::open(&db).unwrap().set_labels(&[a], Some("x")).unwrap();
        v.mark_stale();
        let lines = crate::monitor::test_text::rendered_lines(1400.0, |ui| v.ui(ui, &db, &[]));
        assert!(lines.iter().any(|l| l == "All runs share one label."), "{lines:?}");
        assert!(!lines.iter().any(|l| l == "Tick at least two runs to compare."), "{lines:?}");
        remove_db(&db);
    }

    #[test]
    fn a_relabel_is_seen_by_the_comparison_and_the_cached_regression_input() {
        let db = std::env::temp_dir().join(format!("sb-gui-compare-{}.db", uuid::Uuid::new_v4()));
        let (a, b) = (record_stress(&db, "a", 100.0), record_stress(&db, "b", 80.0));
        let mut v = CompareView::new();
        v.set_runs(vec![a, b]);
        v.recompute(&db);
        let configs = |v: &CompareView| match v.regression() {
            Some(Ok(r)) => r.progression.configs.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
            other => panic!("{other:?}"),
        };
        let ab = || vec!["a".to_string(), "b".to_string()];
        assert_eq!((group_names(&v), configs(&v)), (ab(), ab()));
        Store::open(&db).unwrap().set_labels(&[a], Some("c")).unwrap();
        v.mark_stale();
        v.recompute(&db);
        let cb = || vec!["c".to_string(), "b".to_string()];
        assert_eq!((group_names(&v), configs(&v)), (cb(), cb()));
        // Both runs under one label are one group and one config.
        Store::open(&db).unwrap().set_labels(&[a, b], Some("same")).unwrap();
        v.mark_stale();
        v.recompute(&db);
        assert_eq!(group_names(&v), ["same"]);
        assert_eq!(configs(&v), ["same"]);
        remove_db(&db);
    }

    #[test]
    fn regression_notes_show_once() {
        let a = CompareNote::NoRunsForLabel("a".into());
        let b = CompareNote::Unfinished(7);
        assert_eq!(extra_regression_notes(std::slice::from_ref(&a), &[a.clone(), b.clone()]), [note_text(&b)]);
        assert!(extra_regression_notes(&[a], &[]).is_empty());
    }
}
