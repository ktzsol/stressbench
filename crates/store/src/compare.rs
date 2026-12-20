//! Comparison of stored runs: grouping by label, mean/CI per configuration and Welch tests against a baseline.
//! Shared by the CLI `compare` command and the GUI Compare view.

use crate::{
    POWER_NO_GPU, POWER_NO_SENSOR, POWER_READ_FAILED, PowerSubject, RunFilter, RunId, RunPower, RunRow, Store,
    StoreError, power_subjects,
};
use crate::score::{NotScored, RunScore, pooled_caveats, pooled_score, score_cell};
use analysis::units::{fmt_rate, fmt_value};
use analysis::{ConfigGroup, Welch, group_by_label, sample_stats, welch};
use engine::RunSpec;
use serde_json::{Value, json};
use std::collections::HashMap;

/// Start of the `StoreError::Compare` text raised when the selected runs span several workloads.
pub const MULTIPLE_WORKLOADS: &str = "runs span multiple workloads";
/// Start of the `StoreError::Compare` text raised when the requested baseline label is not among the groups.
pub const BASELINE_NOT_FOUND: &str = "baseline label '";
/// Start of the `StoreError::Compare` text raised when the requested baseline run is not among the compared runs.
pub const BASELINE_RUN_NOT_FOUND: &str = "baseline run ";

/// Unit text of a group or report whose runs disagree about their throughput unit.
pub const MIXED_UNITS: &str = "mixed units";

/// Compare table header (11 columns), same as the CLI text table.
pub const GROUP_COLUMNS: [&str; 11] =
    ["label", "runs", "n", "errors", "score", "mean", "95% CI", "CV", "min", "max", "vs baseline"];

/// Footnote explaining the `*` marker and the pooling of samples.
pub const CAVEAT: &str = "* in vs baseline = significant (p<0.05). CIs are optimistic for labels with several runs.";

/// Cells of group `i` in [`GROUP_COLUMNS`] order.
pub fn group_cells(r: &CompareReport, i: usize) -> Vec<String> {
    let g = &r.groups[i];
    let dash = || "-".to_string();
    let mixed = g.ops_unit == MIXED_UNITS;
    let rate = |v: f64| if mixed { MIXED_UNITS.to_string() } else { fmt_rate(v, &g.ops_unit) };
    let (n, mean, ci, cv, min, max) = match &g.group.stats {
        Some(st) if mixed => (st.n, rate(st.mean), dash(), dash(), rate(st.min), rate(st.max)),
        Some(st) => (
            st.n,
            rate(st.mean),
            if st.n >= 2 && st.mean != 0.0 { format!("±{:.1}%", st.ci95_half / st.mean.abs() * 100.0) } else { dash() },
            if st.n >= 2 { format!("{:.2}%", st.cv_pct) } else { dash() },
            rate(st.min),
            rate(st.max),
        ),
        None => (0, dash(), dash(), dash(), dash(), dash()),
    };
    let vs = if i == r.baseline {
        "baseline".to_string()
    } else if mixed && analysis::bench::is_benchmark(&r.workload_id) {
        // A benchmark's summed throughput means nothing: its headline scores are compared instead.
        "see headlines".to_string()
    } else if units_differ(&g.ops_unit, &r.groups[r.baseline].ops_unit) {
        "units differ".to_string()
    } else {
        match &g.vs_baseline {
            Some(w) => format!("{:+.2}%{}", w.diff_pct, if w.significant_95 { " *" } else { "" }),
            None => "n<2".to_string(),
        }
    };
    vec![
        g.group.name.clone(),
        g.group.run_ids.len().to_string(),
        n.to_string(),
        g.errors.to_string(),
        g.score.map_or_else(|| "—".to_string(), |v| score_cell(v, &g.score_caveats)),
        mean,
        ci,
        cv,
        min,
        max,
        vs,
    ]
}

/// The headline table of a benchmark comparison: header and rows. One row per headline; a "headline" column (the name,
/// followed by `outside_overall_suffix` for a headline that is not in the overall score of the group table), one column
/// per compared group (its pooled headline score, "not supported" or "—") and one "vs baseline (<label>)" column per
/// group other than the baseline ("+1.50% *" with the significance mark, "n<2" when a side has a single repeat, "—"
/// when a side has no score). The headline rows are followed by one "Power (<part>)" row per power line, with the
/// average W of each group and the change vs the baseline instead of a score (see [`power_cells`]). None for a
/// workload that is not a benchmark.
pub fn headline_table(r: &CompareReport) -> Option<(Vec<String>, Vec<Vec<String>>)> {
    let first = r.groups.first().filter(|g| !g.headlines.is_empty())?;
    let label = |i: usize| r.groups[i].group.name.clone();
    let others: Vec<usize> = (0..r.groups.len()).filter(|&i| i != r.baseline).collect();
    let mut header = vec!["headline".to_string()];
    header.extend((0..r.groups.len()).map(label));
    header.extend(others.iter().map(|&i| format!("vs baseline ({})", label(i))));
    let mut rows: Vec<Vec<String>> = (0..first.headlines.len())
        .map(|k| {
            let h = &first.headlines[k];
            let mut row = vec![format!("{}{}", h.name, crate::score::outside_overall_suffix(h.in_overall))];
            for g in &r.groups {
                row.push(match g.headlines.get(k) {
                    Some(h) if h.not_supported => crate::score::NOT_SUPPORTED.to_string(),
                    Some(HeadlineReport { score: Some(v), caveats, .. }) => score_cell(*v, caveats),
                    _ => "—".to_string(),
                });
            }
            let base_scored = r.groups[r.baseline].headlines.get(k).is_some_and(|h| h.score.is_some());
            for &i in &others {
                row.push(match r.groups[i].headlines.get(k) {
                    Some(h) if h.score.is_some() && base_scored => match &h.vs_baseline {
                        Some(w) => format!("{:+.2}%{}", w.diff_pct, if w.significant_95 { " *" } else { "" }),
                        None => "n<2".to_string(),
                    },
                    _ => "—".to_string(),
                });
            }
            row
        })
        .collect();
    for (k, p) in first.power.iter().enumerate() {
        rows.push(power_cells(r, k, &format!("Power ({})", p.subject.name())));
    }
    Some((header, rows))
}

/// Footnote of a table with power lines.
pub const POWER_NOTE: &str = "Power: average sensor reading (not wall power) of the loaded part during measured work; \
a negative change uses less power.";

/// Hover of a power line's change cell.
pub const POWER_HOVER: &str = "Change in average power vs the baseline; lower uses less power";

/// Cells of power line `k`: the row label, the average W of each group in group order ("—" when a group has no
/// reading), then the change vs the baseline ("-10.00%", "—" when either side has no reading) of each group other
/// than the baseline. There is no significance mark: a power reading has no repeats to test.
pub fn power_cells(r: &CompareReport, k: usize, label: &str) -> Vec<String> {
    let dash = || "—".to_string();
    let mut row = vec![label.to_string()];
    for g in &r.groups {
        row.push(match g.power.get(k).map(|p| &p.watts) {
            Some(Ok(w)) => fmt_value(*w, "W"),
            _ => dash(),
        });
    }
    for (i, g) in r.groups.iter().enumerate() {
        if i == r.baseline {
            continue;
        }
        row.push(match g.power.get(k).and_then(|p| p.vs_baseline_pct) {
            Some(pct) => format!("{pct:+.2}%"),
            None => dash(),
        });
    }
    row
}

/// The power table of a stress (non-benchmark) comparison: header ["power", group names..., "vs baseline (<name>)" per
/// group other than the baseline], one row per power line labelled with its subject. None for a benchmark (its power
/// rows are in [`headline_table`]) or when the report has no power lines.
pub fn power_table(r: &CompareReport) -> Option<(Vec<String>, Vec<Vec<String>>)> {
    if analysis::bench::is_benchmark(&r.workload_id) {
        return None;
    }
    let first = r.groups.first().filter(|g| !g.power.is_empty())?;
    let name = |i: usize| r.groups[i].group.name.clone();
    let mut header = vec!["power".to_string()];
    header.extend((0..r.groups.len()).map(name));
    header.extend((0..r.groups.len()).filter(|&i| i != r.baseline).map(|i| format!("vs baseline ({})", name(i))));
    let rows = first.power.iter().enumerate().map(|(k, p)| power_cells(r, k, p.subject.name())).collect();
    Some((header, rows))
}

/// Fills every group's `power` from per-run readings (`per_run` is the compare cache). A compared run missing from
/// the map (its read failed) counts as [`POWER_READ_FAILED`] for every subject; a group's W is the mean of its runs'.
pub fn attach_power(r: &mut CompareReport, per_run: &HashMap<RunId, Vec<RunPower>>) {
    let mut subjects: Vec<PowerSubject> = power_subjects(&r.workload_id).to_vec();
    if r.workload_id.starts_with("sys.") {
        // A composite run has a GPU line only when some compared run has a GPU role.
        let any_gpu = r
            .groups
            .iter()
            .flat_map(|g| &g.group.run_ids)
            .any(|id| per_run.get(id).is_some_and(|v| v.iter().any(|p| p.subject == PowerSubject::Gpu)));
        if !any_gpu {
            subjects.retain(|s| *s != PowerSubject::Gpu);
        }
    }
    let mut lines: Vec<Vec<GroupPower>> = Vec::with_capacity(r.groups.len());
    for g in &r.groups {
        let mut group_lines = Vec::with_capacity(subjects.len());
        for &subject in &subjects {
            let runs: Vec<(RunId, RunPower)> = g
                .group
                .run_ids
                .iter()
                .map(|&id| {
                    let reading = match per_run.get(&id) {
                        None => RunPower { subject, channel: None, watts: Err(POWER_READ_FAILED.to_string()) },
                        Some(v) => v.iter().find(|p| p.subject == subject).cloned().unwrap_or_else(|| {
                            let why = if subject == PowerSubject::Gpu { POWER_NO_GPU } else { POWER_NO_SENSOR };
                            RunPower { subject, channel: None, watts: Err(why.to_string()) }
                        }),
                    };
                    (id, reading)
                })
                .collect();
            let watts = match runs.iter().find_map(|(_, p)| p.watts.as_ref().err()) {
                Some(why) => Err(why.clone()),
                None if runs.is_empty() => Err(POWER_NO_SENSOR.to_string()),
                None => Ok(runs.iter().filter_map(|(_, p)| p.watts.as_ref().ok()).sum::<f64>() / runs.len() as f64),
            };
            group_lines.push(GroupPower { subject, runs, watts, vs_baseline_pct: None });
        }
        lines.push(group_lines);
    }
    let base = r.baseline;
    for gi in 0..lines.len() {
        if gi == base {
            continue;
        }
        for k in 0..subjects.len() {
            let b = lines[base][k].watts.as_ref().ok().copied();
            let g = lines[gi][k].watts.as_ref().ok().copied();
            lines[gi][k].vs_baseline_pct = match (g, b) {
                (Some(g), Some(b)) if b > 0.0 && b.is_finite() && g.is_finite() => Some((g - b) / b * 100.0),
                _ => None,
            };
        }
    }
    for (g, l) in r.groups.iter_mut().zip(lines) {
        g.power = l;
    }
}

/// The caveat shorts to explain for a compared group: those of its overall score, or, when it has none (a benchmark
/// with a part the hardware cannot run), those of its headline scores, which are the caveats of the run.
pub fn group_caveats(g: &GroupReport) -> Vec<String> {
    if !g.score_caveats.is_empty() {
        return g.score_caveats.clone();
    }
    let mut out: Vec<String> = Vec::new();
    for c in g.headlines.iter().flat_map(|h| &h.caveats) {
        if !out.contains(c) {
            out.push(c.clone());
        }
    }
    out
}

/// Whether two groups' throughput units cannot be compared (they differ, or either is mixed).
fn units_differ(a: &str, b: &str) -> bool {
    a != b || a == MIXED_UNITS
}

/// Thermal table header (11 columns).
pub const THERMAL_COLUMNS: [&str; 11] = [
    "label",
    "run",
    "subject",
    "baseline",
    "steady",
    "rise",
    "over ambient",
    "to steady",
    "°C/W",
    "vs baseline",
    "cooldown",
];

/// Footnote under the thermal table.
pub const THERMAL_COMPARE_NOTE: &str = "Thermal: compare runs with the same idle state, fans and room temperature; \
    °C/W needs --idle-before.";

/// Cells of thermal row `i` in [`THERMAL_COLUMNS`] order.
pub fn thermal_cells(r: &CompareReport, i: usize) -> Vec<String> {
    use crate::thermal::{dur, temp};
    use analysis::thermal::BaselineKind;
    let row = &r.thermal[i];
    let f = &row.subject.fit;
    let dash = || "-".to_string();
    let baseline = match f.baseline_kind {
        BaselineKind::Idle => format!("{} idle", temp(f.baseline_temp_c)),
        BaselineKind::LoadStart => format!("{} load start", temp(f.baseline_temp_c)),
    };
    let mut steady = temp(f.steady_temp_c);
    if let Some(p) = f.steady_power_w {
        steady.push_str(&format!(", {p:.0} W"));
    }
    if !f.steady {
        steady.push_str(" (not steady)");
    }
    vec![
        r.groups[row.group].group.name.clone(),
        row.run_id.to_string(),
        row.subject.label.clone(),
        baseline,
        steady,
        format!("{:+.1} °C", f.rise_c),
        f.over_ambient_c.map(|d| format!("{d:+.1} °C")).unwrap_or_else(dash),
        f.time_to_steady_s.map(dur).unwrap_or_else(dash),
        f.c_per_w.map(|c| format!("{c:.3}")).unwrap_or_else(dash),
        row.vs_baseline_pct.map(|p| format!("{p:+.1} %")).unwrap_or_else(dash),
        row.subject.cooldown_text().unwrap_or_else(dash),
    ]
}

/// What to compare.
#[derive(Debug, Clone, Default)]
pub struct CompareRequest {
    /// Non-empty: explicit selection (deduped, first wins); the filters below must then be empty.
    pub run_ids: Vec<RunId>,
    /// Only runs of this workload.
    pub workload_id: Option<String>,
    /// Only runs with one of these labels; also the group order.
    pub labels: Vec<String>,
    /// "stress" or "bench".
    pub mode: Option<String>,
    /// Label of the baseline group (exact match); `None` = the first group. Excludes `baseline_run`.
    pub baseline: Option<String>,
    /// Baseline group = the group that contains this run, labelled or not; `None` = the first group. Excludes
    /// `baseline`.
    pub baseline_run: Option<RunId>,
    /// Keep failed and cancelled runs.
    pub include_failed: bool,
    /// Compare runs even if their configurations differ.
    pub allow_mixed: bool,
}

/// Something worth telling the user about the selection.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub enum CompareNote {
    /// The run has no final status or was interrupted (it has no summary; never usable, even with `include_failed`).
    Unfinished(RunId),
    /// The run failed or was cancelled and `include_failed` is off.
    DroppedStatus {
        /// Dropped run.
        run_id: RunId,
        /// Its status.
        status: String,
    },
    /// A requested label matched no run.
    NoRunsForLabel(String),
    /// Runs in the selection saw different PCIe links under load (informational).
    LinkChanged(crate::link_health::LinkChange),
}

impl std::fmt::Display for CompareNote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unfinished(id) => write!(f, "run {id} dropped: unfinished"),
            Self::DroppedStatus { run_id, status } => write!(f, "run {run_id} dropped: status {status}"),
            Self::NoRunsForLabel(l) => write!(f, "no runs for label {l}"),
            Self::LinkChanged(c) => write!(f, "{c}"),
        }
    }
}

/// One compared configuration.
#[derive(Debug, Clone)]
pub struct GroupReport {
    /// Label, run ids, pooled samples and statistics.
    pub group: ConfigGroup,
    /// Mean ops/s of each run of the group that has repeats.
    pub run_means: Vec<(RunId, f64)>,
    /// Total verify errors of the group's runs.
    pub errors: i64,
    /// Welch test against the baseline group (None for the baseline itself or when a side has n < 2).
    pub vs_baseline: Option<Welch>,
    /// pooled_score of the group's runs (None when any run is not scored).
    pub score: Option<f64>,
    /// Caveat shorts of the pooled score (`pooled_caveats`); empty when score is None or no member has caveats.
    pub score_caveats: Vec<String>,
    /// Throughput unit of the group: the members' common stored unit, [`MIXED_UNITS`] when they disagree, else the
    /// report's common unit ("ops" when that is mixed or nothing stores one). Benchmark runs are always
    /// [`MIXED_UNITS`]: their summed ops/s adds different units.
    pub ops_unit: String,
    /// The group's benchmark headline scores, in the benchmark's group order; empty for any other workload.
    pub headlines: Vec<HeadlineReport>,
    /// Power lines, the same subjects in the same order for every group of the report; empty when the workload has
    /// none.
    pub power: Vec<GroupPower>,
}

/// One power line of a compared group.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupPower {
    /// What is measured.
    pub subject: PowerSubject,
    /// Each member run's reading, in `group.run_ids` order.
    pub runs: Vec<(RunId, RunPower)>,
    /// Mean of the members' W; Err(the first failing member's reason) when any member has none.
    pub watts: Result<f64, String>,
    /// (g - b) / b * 100 vs the baseline group's same subject; None for the baseline group, when either side is
    /// Err, or when b <= 0 / non-finite.
    pub vs_baseline_pct: Option<f64>,
}

/// One headline score of a benchmark across the runs of a group.
#[derive(Debug, Clone)]
pub struct HeadlineReport {
    /// Headline key (`analysis::bench::BenchGroup::key`).
    pub key: String,
    /// Display name.
    pub name: String,
    /// Whether the headline counts in the overall score (`analysis::bench::BenchGroup::in_overall`).
    pub in_overall: bool,
    /// `pooled_score` of the members' headline scores (None when any member has none, or it is not supported).
    pub score: Option<f64>,
    /// Caveat shorts of the pooled score (`pooled_caveats`); empty when score is None or no member has caveats.
    pub caveats: Vec<String>,
    /// Some member's headline is `NotScored::NotSupported`: the hardware cannot run a part of it.
    pub not_supported: bool,
    /// Welch test of the pooled per-repeat headline scores against the baseline group's (None for the baseline, when
    /// a side has fewer than two repeats or any member has no score, or the headline is not supported).
    pub vs_baseline: Option<Welch>,
}

/// Thermal fit of one compared run and subject.
#[derive(Debug, Clone)]
pub struct ThermalRow {
    /// Index into `CompareReport::groups`.
    pub group: usize,
    /// The run.
    pub run_id: RunId,
    /// The fit.
    pub subject: crate::ThermalSubject,
    /// Percent change of this row's °C/W vs the mean °C/W of the baseline group's rows of the same subject label
    /// (steady rows only); None for rows of the baseline group, rows without c_per_w or a steady fit, or when the
    /// baseline group has no steady c_per_w for that subject.
    pub vs_baseline_pct: Option<f64>,
}

/// Result of grouping and testing the selected runs.
#[derive(Debug, Clone)]
pub struct CompareReport {
    /// The one workload of all runs.
    pub workload_id: String,
    /// Index of the baseline group in `groups`.
    pub baseline: usize,
    /// Groups in display order.
    pub groups: Vec<GroupReport>,
    /// Dropped runs and unmatched labels.
    pub notes: Vec<CompareNote>,
    /// Some(description) only when `allow_mixed` was set and the configurations differ.
    pub mixed: Option<String>,
    /// Thermal fits of the compared runs (empty when no run has one).
    pub thermal: Vec<ThermalRow>,
    /// Common non-None `RunRow.ops_unit` of the compared runs, "ops" when none has one, [`MIXED_UNITS`] when they
    /// disagree. Per-group units are in [`GroupReport::ops_unit`].
    pub ops_unit: String,
}

/// The one unit of `units`: None when empty, [`MIXED_UNITS`] when they differ.
pub(crate) fn one_unit<'a>(units: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let mut unit: Option<&str> = None;
    for u in units {
        match unit {
            None => unit = Some(u),
            Some(prev) if prev != u => return Some(MIXED_UNITS.to_string()),
            Some(_) => {}
        }
    }
    unit.map(str::to_string)
}

/// The stored ops unit of a run for comparison: [`MIXED_UNITS`] for a benchmark (its summed ops/s adds the throughputs
/// of different units, whatever unit string is stored), else the stored unit.
fn run_unit(r: &RunRow) -> Option<&str> {
    if analysis::bench::is_benchmark(&r.workload_id) { Some(MIXED_UNITS) } else { r.ops_unit.as_deref() }
}

/// The one stored ops unit of `rows`: None when no row has one, [`MIXED_UNITS`] when known units differ.
fn known_ops_unit<'a>(rows: impl IntoIterator<Item = &'a RunRow>) -> Option<String> {
    one_unit(rows.into_iter().filter_map(run_unit))
}

/// Common ops unit of `rows`: their one stored unit, "ops" when none has one, [`MIXED_UNITS`] when they disagree.
pub(crate) fn common_ops_unit(rows: &[RunRow]) -> String {
    known_ops_unit(rows).unwrap_or_else(|| "ops".to_string())
}

/// Error of [`Store::compare`]; `notes` are the drop notes gathered before the failure (may be empty).
#[derive(Debug)]
pub struct CompareError {
    /// What went wrong.
    pub error: StoreError,
    /// Drop notes gathered before the failure.
    pub notes: Vec<CompareNote>,
}

impl std::fmt::Display for CompareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for CompareError {}

impl From<StoreError> for CompareError {
    fn from(error: StoreError) -> Self {
        Self { error, notes: Vec::new() }
    }
}

fn cmp_err<T>(s: impl Into<String>) -> Result<T, StoreError> {
    Err(StoreError::Compare(s.into()))
}

/// Configuration fields that must match for runs to be comparable.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConfigKey {
    mode: String,
    threads: Value,
    params: Value,
    pinning: Value,
    cores: Value,
    /// Effective page kind ("large" | "normal" | "mixed a/b"); `Null` = not applicable or unknown.
    pages: Value,
    /// Hypervisor present at run start (`system.cpu.hypervisor`, Bool); `Null` = unknown (run predates the field or has no system_json).
    hypervisor: Value,
    /// Stressed GPU identity for gpu.* workloads and the GPU role of sys.* runs; `Null` otherwise. Deliberately NOT
    /// wildcard-filled, unlike pages/hypervisor: there is no evidence which GPU an unresolved run used, so an unresolved
    /// run vs a resolved one IS mixed (the user passes allow_mixed); two unresolved runs with the same device param match.
    gpu: Value,
    /// Idle↔load schedule (`RunSpec.load_schedule`); `Null` = continuous load. Not wildcard-filled.
    load_schedule: Value,
    /// Workload descriptor version (`runs.workload_version`); a different version is a different configuration.
    pub(crate) workload_version: String,
}

impl ConfigKey {
    /// Equal in every field except the wildcard-filled `pages` and `hypervisor`.
    pub(crate) fn eq_ignoring_wildcards(&self, o: &Self) -> bool {
        self.workload_version == o.workload_version
            && self.mode == o.mode
            && self.threads == o.threads
            && self.params == o.params
            && self.pinning == o.pinning
            && self.cores == o.cores
            && self.gpu == o.gpu
            && self.load_schedule == o.load_schedule
    }

    fn diff(&self, o: &Self) -> Vec<&'static str> {
        let mut d = Vec::new();
        if self.workload_version != o.workload_version {
            d.push("workload version");
        }
        if self.mode != o.mode {
            d.push("mode");
        }
        if self.threads != o.threads {
            d.push("threads");
        }
        if self.pinning != o.pinning {
            d.push("pinning");
        }
        if self.cores != o.cores {
            d.push("cores");
        }
        if self.params != o.params {
            d.push("params");
        }
        if self.pages != o.pages {
            d.push("effective page kind");
        }
        if self.hypervisor != o.hypervisor {
            d.push("hypervisor");
        }
        if self.gpu != o.gpu {
            d.push("stressed GPU");
        }
        if self.load_schedule != o.load_schedule {
            d.push("load schedule");
        }
        d
    }
}

/// Identity string of the stressed GPU; `params` = the run's resolved params (for the unresolved fallback).
fn gpu_identity(gpu: Option<&crate::devices::StressedGpu>, params: &Value) -> Value {
    let device_param = || params.get("device").map_or("absent".to_string(), |d| d.to_string());
    let Some(g) = gpu else {
        return Value::String(format!("unresolved (device param {})", device_param()));
    };
    let name = g.name.trim();
    let name = if name.is_empty() { "unnamed GPU" } else { name };
    if let Some((dom, bus, dev, func)) = g.pci_bus_id.as_deref().and_then(crate::devices::parse_pci_bus_id) {
        return Value::String(format!("{name} @ {dom:04x}:{bus:02x}:{dev:02x}.{func:x}"));
    }
    let (api, index) = g.api_and_index();
    if g.name.trim().is_empty() && index == "?" {
        // Resolved but empty (no name, no PCI id, no index): not an identity, so treat it as unresolved.
        return Value::String(format!("unresolved (device param {})", device_param()));
    }
    if index != "?" {
        return Value::String(format!("{name} ({api} {index})"));
    }
    Value::String(format!("{name} (device param {})", device_param()))
}

/// True when the effective page kind must come from the samples: top-level params.pages == "auto", or a normalized sys
/// key whose params.roles[] has an entry with role "mem" and params.pages == "auto".
fn pages_auto(params: &Value) -> bool {
    let auto = |p: &Value| p.get("pages").and_then(Value::as_str) == Some("auto");
    auto(params)
        || params.get("roles").and_then(Value::as_array).is_some_and(|rs| {
            rs.iter().any(|r| r.get("role").and_then(Value::as_str) == Some("mem") && r.get("params").is_some_and(auto))
        })
}

/// Normalizes the key of a sys.* run: the role-resolved sub-params replace the raw user sub-params, and the identity
/// of the stressed GPU replaces the raw `gpu_device` selector. `roles` = None for a run without a roles description.
fn sys_key(key: &mut ConfigKey, roles: Option<&[crate::devices::RoleInfo]>, gpu: Option<&crate::devices::StressedGpu>) {
    let has_gpu = roles.map_or_else(
        || key.params.get("gpu_workload").and_then(Value::as_str).is_some_and(|w| w != "none"),
        |rs| rs.iter().any(|r| r.role == "gpu"),
    );
    if has_gpu {
        let device_src = match roles.and_then(|rs| rs.iter().find(|r| r.role == "gpu")) {
            Some(r) => r.params.clone(),
            None => json!({"device": key.params.get("gpu_device").cloned().unwrap_or(Value::Null)}),
        };
        key.gpu = gpu_identity(gpu, &device_src);
    }
    if let Some(m) = key.params.as_object_mut() {
        m.remove("gpu_device");
        if let Some(rs) = roles {
            for k in ["cpu_params", "mem_params", "gpu_params"] {
                m.remove(k);
            }
            let list = rs
                .iter()
                .map(|r| {
                    let mut p = r.params.clone();
                    if r.role == "gpu"
                        && let Some(po) = p.as_object_mut()
                    {
                        po.remove("device");
                    }
                    json!({"role": r.role, "workload": r.workload, "params": p})
                })
                .collect();
            m.insert("roles".into(), Value::Array(list));
        }
    }
}

fn config_key(spec_json: &str, resolved_params_json: &str, mode: &str, run_id: RunId) -> ConfigKey {
    match serde_json::from_str::<RunSpec>(spec_json) {
        Ok(spec) => ConfigKey {
            mode: mode.to_string(),
            threads: json!(spec.threads),
            params: serde_json::from_str(resolved_params_json).unwrap_or_else(|_| Value::String(resolved_params_json.to_string())),
            pinning: serde_json::to_value(spec.pinning).unwrap_or(Value::Null),
            cores: json!(spec.cores),
            pages: Value::Null,
            hypervisor: Value::Null,
            gpu: Value::Null,
            load_schedule: serde_json::to_value(&spec.load_schedule).unwrap_or(Value::Null),
            workload_version: String::new(),
        },
        Err(_) => ConfigKey {
            mode: mode.to_string(),
            threads: Value::Null,
            params: Value::String(format!("unparseable spec run {run_id}")),
            pinning: Value::Null,
            cores: Value::Null,
            pages: Value::Null,
            hypervisor: Value::Null,
            gpu: Value::Null,
            load_schedule: Value::Null,
            workload_version: String::new(),
        },
    }
}

/// Describes the differences if the runs do not share one configuration key.
fn mixed_description(keys: &[(RunId, ConfigKey)]) -> Option<String> {
    let mut distinct: Vec<(&ConfigKey, Vec<RunId>)> = Vec::new();
    for (id, k) in keys {
        match distinct.iter_mut().find(|(dk, _)| *dk == k) {
            Some((_, ids)) => ids.push(*id),
            None => distinct.push((k, vec![*id])),
        }
    }
    if distinct.len() < 2 {
        return None;
    }
    let ids = |v: &[RunId]| v.iter().map(RunId::to_string).collect::<Vec<_>>().join(",");
    // Lines are per distinct key, so a wildcard-filled run (see `load_rows`) is listed under its group's page kind and
    // hypervisor state. The hypervisor and gpu suffixes only appear when the keys actually disagree on them.
    let hv_differs = distinct.iter().any(|(k, _)| k.hypervisor != distinct[0].0.hypervisor);
    let gpu_differs = distinct.iter().any(|(k, _)| k.gpu != distinct[0].0.gpu);
    let version_differs = distinct.iter().any(|(k, _)| k.workload_version != distinct[0].0.workload_version);
    let suffix = |k: &ConfigKey| {
        let mut t = k.pages.as_str().map(|p| format!(" (pages: {p})")).unwrap_or_default();
        if hv_differs && let Some(on) = k.hypervisor.as_bool() {
            t.push_str(if on { " (hypervisor: on)" } else { " (hypervisor: off)" });
        }
        if gpu_differs && let Some(s) = k.gpu.as_str() {
            t.push_str(&format!(" (gpu: {s})"));
        }
        if version_differs {
            t.push_str(&format!(" (version: {})", k.workload_version));
        }
        t
    };
    let mut s = String::from("runs have differing configurations:");
    s.push_str(&format!("\n  runs {}: first configuration{}", ids(&distinct[0].1), suffix(distinct[0].0)));
    for (k, v) in &distinct[1..] {
        s.push_str(&format!("\n  runs {}: differs in {}{}", ids(v), k.diff(distinct[0].0).join(", "), suffix(k)));
    }
    Some(s)
}

/// Picks the candidate runs, sorted by id.
fn select(store: &Store, req: &CompareRequest) -> Result<Vec<RunRow>, StoreError> {
    let mut rows = if req.run_ids.is_empty() {
        let f = RunFilter {
            workload_id: req.workload_id.clone(),
            mode: req.mode.clone(),
            finished_only: true,
            ..RunFilter::default()
        };
        let mut rows = store.list_runs_filtered(&f)?;
        if !req.labels.is_empty() {
            rows.retain(|r| r.label.as_ref().is_some_and(|l| req.labels.contains(l)));
        }
        rows
    } else {
        if req.workload_id.is_some() || !req.labels.is_empty() || req.mode.is_some() {
            return cmp_err("pass either run ids or filters");
        }
        let mut ids: Vec<RunId> = Vec::new();
        for id in &req.run_ids {
            if !ids.contains(id) {
                ids.push(*id);
            }
        }
        store.get_runs(&ids)?
    };
    rows.sort_by_key(|r| r.id);
    Ok(rows)
}

/// Drops unfinished and interrupted runs (always) and, unless `include_failed`, failed/cancelled/aborted ones, with one
/// note per dropped run.
pub(crate) fn drop_unusable(rows: Vec<RunRow>, include_failed: bool) -> (Vec<RunRow>, Vec<CompareNote>) {
    let mut kept = Vec::new();
    let mut notes = Vec::new();
    for r in rows {
        match r.status.as_deref() {
            None | Some(crate::INTERRUPTED) => notes.push(CompareNote::Unfinished(r.id)),
            Some(s @ ("failed" | "cancelled" | "aborted")) if !include_failed => {
                notes.push(CompareNote::DroppedStatus { run_id: r.id, status: s.to_string() });
            }
            Some(_) => kept.push(r),
        }
    }
    (kept, notes)
}

fn single_workload(rows: &[RunRow]) -> Result<(), StoreError> {
    let mut ids: Vec<&str> = Vec::new();
    for r in rows {
        if !ids.contains(&r.workload_id.as_str()) {
            ids.push(&r.workload_id);
        }
    }
    if ids.len() > 1 {
        return cmp_err(format!("{MULTIPLE_WORKLOADS} ({}); pass --workload", ids.join(", ")));
    }
    Ok(())
}

type Built = (String, usize, Vec<GroupReport>, Vec<CompareNote>);

/// Groups `rows` (non-empty, one workload) by label (an unlabelled run is its own group), orders groups by `labels`,
/// picks the baseline (by label, or the group holding `baseline_run`) and tests the rest.
fn build_report(
    rows: &[RunRow],
    labels: &[String],
    baseline: Option<&str>,
    baseline_run: Option<RunId>,
) -> Result<Built, StoreError> {
    if baseline.is_some() && baseline_run.is_some() {
        return cmp_err("pass either a baseline label or a baseline run");
    }
    let input: Vec<(RunId, Option<String>, Vec<f64>)> =
        rows.iter().map(|r| (r.id, r.label.clone(), r.repeat_ops_per_sec.clone())).collect();
    let mut groups = group_by_label(&input);
    let mut notes = Vec::new();
    if !labels.is_empty() {
        for l in labels {
            if !groups.iter().any(|g| g.label.as_deref() == Some(l.as_str())) {
                notes.push(CompareNote::NoRunsForLabel(l.clone()));
            }
        }
        groups.sort_by_key(|g| g.label.as_ref().and_then(|l| labels.iter().position(|x| x == l)).unwrap_or(usize::MAX));
    }
    let base = match (baseline, baseline_run) {
        (Some(b), _) => match groups.iter().position(|g| g.label.as_deref() == Some(b)) {
            Some(i) => i,
            None => return cmp_err(format!("{BASELINE_NOT_FOUND}{b}' not found among the compared runs")),
        },
        (None, Some(r)) => match groups.iter().position(|g| g.run_ids.contains(&r)) {
            Some(i) => i,
            None => return cmp_err(format!("{BASELINE_RUN_NOT_FOUND}{r} not found among the compared runs")),
        },
        (None, None) => 0,
    };
    let base_stats = groups[base].stats;
    let report_unit = common_ops_unit(rows);
    // A group without any stored unit adopts the report's unit unless that is itself mixed.
    let fallback = if report_unit == MIXED_UNITS { "ops".to_string() } else { report_unit };
    let units: Vec<String> = groups
        .iter()
        .map(|g| known_ops_unit(rows.iter().filter(|r| g.run_ids.contains(&r.id))).unwrap_or_else(|| fallback.clone()))
        .collect();
    let members_of = |g: &ConfigGroup| -> Vec<&RunRow> { rows.iter().filter(|r| g.run_ids.contains(&r.id)).collect() };
    let mut headlines: Vec<Vec<HeadlineReport>> = groups
        .iter()
        .enumerate()
        .map(|(i, g)| headline_reports(&rows[0].workload_id, &members_of(g), &members_of(&groups[base]), i == base))
        .collect();
    let groups = groups
        .into_iter()
        .enumerate()
        .map(|(i, g)| {
            let members = members_of(&g);
            let run_means = members
                .iter()
                .filter(|r| !r.repeat_ops_per_sec.is_empty())
                .map(|r| (r.id, r.repeat_ops_per_sec.iter().sum::<f64>() / r.repeat_ops_per_sec.len() as f64))
                .collect();
            let errors = members.iter().filter_map(|r| r.errors).sum();
            let vs_baseline = match (i == base, &base_stats, &g.stats) {
                (false, Some(a), Some(b)) if !units_differ(&units[i], &units[base]) => welch(a, b),
                _ => None,
            };
            let score = pooled_score(members.iter().map(|r| &r.score));
            let score_caveats = if score.is_some() { pooled_caveats(members.iter().map(|r| &r.score)) } else { Vec::new() };
            let headlines = std::mem::take(&mut headlines[i]);
            GroupReport { group: g, run_means, errors, vs_baseline, score, score_caveats, ops_unit: units[i].clone(), headlines, power: Vec::new() }
        })
        .collect();
    Ok((rows[0].workload_id.clone(), base, groups, notes))
}

/// The headline of `key` of one run; a run that has none (another version, a malformed row) counts as no data.
fn run_headline<'a>(r: &'a RunRow, key: &str, none: &'a RunScore) -> &'a RunScore {
    r.headlines.iter().find(|h| h.key == key).map_or(none, |h| &h.score)
}

/// The pooled per-repeat scores of `scores`: None unless every member is scored.
fn pooled_repeats(scores: &[&RunScore]) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for s in scores {
        let RunScore::Scored { repeat_scores, .. } = s else { return None };
        out.extend_from_slice(repeat_scores);
    }
    (!out.is_empty()).then_some(out)
}

/// The headline reports of one group of runs of `workload_id` (empty unless it is a benchmark): per headline the
/// members' headline scores pooled like the overall score, and a Welch test of the pooled per-repeat scores against the
/// baseline group's (`base` = its members; `is_base` marks this very group).
fn headline_reports(workload_id: &str, members: &[&RunRow], base: &[&RunRow], is_base: bool) -> Vec<HeadlineReport> {
    let Some(def) = analysis::bench::bench_def(workload_id) else { return Vec::new() };
    let none = RunScore::NotScored(NotScored::NoData);
    def.groups
        .iter()
        .map(|g| {
            let mine: Vec<&RunScore> = members.iter().map(|r| run_headline(r, g.key, &none)).collect();
            let not_supported = mine.iter().any(|s| matches!(s, RunScore::NotScored(NotScored::NotSupported { .. })));
            let score = if not_supported { None } else { pooled_score(mine.iter().copied()) };
            let caveats = if score.is_some() { pooled_caveats(mine.iter().copied()) } else { Vec::new() };
            let vs_baseline = if is_base || not_supported {
                None
            } else {
                let theirs: Vec<&RunScore> = base.iter().map(|r| run_headline(r, g.key, &none)).collect();
                match (pooled_repeats(&theirs), pooled_repeats(&mine)) {
                    (Some(a), Some(b)) => sample_stats(&a).zip(sample_stats(&b)).and_then(|(a, b)| welch(&a, &b)),
                    _ => None,
                }
            };
            let (key, name) = (g.key.to_string(), g.name.to_string());
            HeadlineReport { key, name, in_overall: g.in_overall, score, caveats, not_supported, vs_baseline }
        })
        .collect()
}

/// Usable rows of a request plus what was learned while selecting them.
pub(crate) struct Loaded {
    pub rows: Vec<RunRow>,
    pub notes: Vec<CompareNote>,
    pub workload_id: String,
    pub mixed: Option<String>,
}

/// Fills the unknown page kind of auto-pages runs and the unknown hypervisor state from the first known value of
/// `keys`, so a run without evidence does not by itself count as a different configuration.
pub(crate) fn fill_wildcards(keys: &mut [(RunId, ConfigKey)]) {
    // A run without samples has no evidence of its page kind and must not by itself trigger MixedConfigs.
    let is_auto = |k: &ConfigKey| pages_auto(&k.params);
    if let Some(fill) = keys.iter().map(|(_, k)| &k.pages).find(|p| !p.is_null()).cloned() {
        for (_, k) in keys.iter_mut().filter(|(_, k)| is_auto(k) && k.pages.is_null()) {
            k.pages = fill.clone();
        }
    }
    // Likewise a run that predates the hypervisor field has no evidence and must not by itself trigger MixedConfigs.
    if let Some(fill) = keys.iter().map(|(_, k)| &k.hypervisor).find(|h| !h.is_null()).cloned() {
        for (_, k) in keys.iter_mut().filter(|(_, k)| k.hypervisor.is_null()) {
            k.hypervisor = fill.clone();
        }
    }
}

/// Compact one-line description of a configuration.
pub(crate) fn config_summary(k: &ConfigKey) -> String {
    let mut s = k.mode.clone();
    let mut part = |t: String| {
        s.push_str(" · ");
        s.push_str(&t);
    };
    if let Some(n) = k.threads.as_u64() {
        part(format!("threads {n}"));
    }
    if let Some(p) = k.pinning.as_str() {
        part(format!("pinning {p}"));
    }
    if k.cores.as_array().is_some_and(|c| !c.is_empty()) {
        part(format!("cores {}", k.cores));
    }
    match &k.params {
        Value::Object(m) if !m.is_empty() => {
            let mut items: Vec<(&String, &Value)> = m.iter().collect();
            items.sort_by(|a, b| a.0.cmp(b.0));
            let body: Vec<String> = items.iter().map(|(n, v)| format!("{n}: {v}")).collect();
            part(format!("params {{{}}}", body.join(", ")));
        }
        Value::Object(_) | Value::Null => {}
        other => part(format!("params {other}")),
    }
    if let Some(g) = k.gpu.as_str() {
        part(format!("gpu {g}"));
    }
    if let Some(ls) = k.load_schedule.as_object() {
        let idle: Vec<String> = ls
            .get("idle_ms")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_u64().map_or("?".to_string(), |ms| ms.to_string())).collect())
            .unwrap_or_default();
        let load = ls.get("load_ms").and_then(Value::as_u64).map_or("?".to_string(), |ms| ms.to_string());
        part(format!("load {load} ms / idle {} ms", idle.join(",")));
    }
    if let Some(p) = k.pages.as_str() {
        part(format!("pages {p}"));
    }
    if k.hypervisor.as_bool() == Some(true) {
        part("hypervisor".to_string());
    }
    s
}

impl Store {
    /// Configuration key of one run: spec, resolved params, effective page kind, hypervisor state and GPU identity.
    /// Wildcards are NOT filled; see [`fill_wildcards`].
    pub(crate) fn run_key(&self, r: &RunRow) -> Result<ConfigKey, StoreError> {
        let (spec, params) = self.run_config(r.id)?;
        let mut key = config_key(&spec, &params, &r.mode, r.id);
        key.workload_version = r.workload_version.clone();
        if r.workload_id.starts_with("sys.") {
            let dj = self.run_devices_json(r.id)?;
            let roles = crate::devices::roles_of_json(dj.as_deref());
            sys_key(&mut key, roles.as_deref(), crate::devices::stressed_gpu_json(dj.as_deref()).as_ref());
        }
        // "auto" records only the request, so the page kind actually obtained comes from the samples (for a sys run
        // that is its memory role's: only mem workloads emit large_pages).
        if pages_auto(&key.params) {
            key.pages = self.effective_page_kind(r)?.map_or(Value::Null, Value::String);
        }
        key.hypervisor = self.run_hypervisor(r.id)?.map_or(Value::Null, Value::Bool);
        if crate::devices::is_gpu_workload(&r.workload_id) {
            let dj = self.run_devices_json(r.id)?;
            let g = crate::devices::stressed_gpu_json(dj.as_deref());
            // Must run before the strip below: the unresolved identity reads params["device"].
            key.gpu = gpu_identity(g.as_ref(), &key.params);
            // The identity replaces the raw selector (-1 auto vs explicit 0 on the same GPU is not a difference).
            if let Some(m) = key.params.as_object_mut() {
                m.remove("device");
            }
        }
        Ok(key)
    }

    /// Selects, validates and config-checks the runs of `req` (shared by compare and regression).
    pub(crate) fn load_rows(&self, req: &CompareRequest) -> Result<Loaded, CompareError> {
        let rows = select(self, req)?;
        let (rows, notes) = drop_unusable(rows, req.include_failed);
        let fail = |error: StoreError, notes: &[CompareNote]| CompareError { error, notes: notes.to_vec() };
        if rows.is_empty() {
            return Err(fail(StoreError::Compare("no matching finished runs".into()), &notes));
        }
        single_workload(&rows).map_err(|e| fail(e, &notes))?;
        let mut keys = Vec::with_capacity(rows.len());
        for r in &rows {
            keys.push((r.id, self.run_key(r).map_err(|e| fail(e, &notes))?));
        }
        fill_wildcards(&mut keys);
        let mixed = mixed_description(&keys);
        if let Some(desc) = &mixed
            && !req.allow_mixed
        {
            return Err(fail(StoreError::MixedConfigs(desc.clone()), &notes));
        }
        let workload_id = rows[0].workload_id.clone();
        Ok(Loaded { rows, notes, workload_id, mixed })
    }

    /// Selects, validates, groups and tests runs as described by `req`.
    pub fn compare(&self, req: &CompareRequest) -> Result<CompareReport, CompareError> {
        self.compare_cached(req, &mut HashMap::new())
    }

    /// [`Store::compare`] with a caller-owned cache of [`Store::run_power`] results: a run is read only when it is not
    /// in `cache`. A failed read counts as [`POWER_READ_FAILED`] for that run and is not cached (the next call tries
    /// again); it never fails the comparison.
    pub fn compare_cached(
        &self,
        req: &CompareRequest,
        cache: &mut HashMap<RunId, Vec<RunPower>>,
    ) -> Result<CompareReport, CompareError> {
        let Loaded { rows, mut notes, mixed, .. } = self.load_rows(req)?;
        let (workload_id, baseline, groups, label_notes) =
            build_report(&rows, &req.labels, req.baseline.as_deref(), req.baseline_run)
                .map_err(|e| CompareError { error: e, notes: notes.clone() })?;
        notes.extend(label_notes);
        let mut ids: Vec<RunId> = groups.iter().flat_map(|g| g.group.run_ids.iter().copied()).collect();
        ids.sort_unstable();
        ids.dedup();
        if let Ok(Some(c)) = self.link_change(&ids) {
            notes.push(CompareNote::LinkChanged(c));
        }
        let thermal = self.thermal_rows(&groups, baseline);
        let ops_unit = common_ops_unit(&rows);
        for &id in &ids {
            if !cache.contains_key(&id)
                && let Ok(v) = self.run_power(id)
            {
                cache.insert(id, v);
            }
        }
        let mut report = CompareReport { workload_id, baseline, groups, notes, mixed, thermal, ops_unit };
        attach_power(&mut report, cache);
        Ok(report)
    }

    /// Soak-run thermal fits of the groups' runs with the delta of each steady °C/W vs the baseline group.
    fn thermal_rows(&self, groups: &[GroupReport], baseline: usize) -> Vec<ThermalRow> {
        use analysis::thermal::BaselineKind;
        let mut rows = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            for &id in &g.group.run_ids {
                let Ok(Some(subjects)) = self.thermal(id) else { continue };
                for subject in subjects {
                    if subject.fit.baseline_kind == BaselineKind::Idle || subject.fit.cooldown.is_some() {
                        rows.push(ThermalRow { group: gi, run_id: id, subject, vs_baseline_pct: None });
                    }
                }
            }
        }
        let base_of = |label: &str| {
            let v: Vec<f64> = rows
                .iter()
                .filter(|r| r.group == baseline && r.subject.label == label && r.subject.fit.steady)
                .filter_map(|r| r.subject.fit.c_per_w)
                .collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        };
        let pcts: Vec<Option<f64>> = rows
            .iter()
            .map(|r| {
                if r.group == baseline || !r.subject.fit.steady {
                    return None;
                }
                let c = r.subject.fit.c_per_w?;
                base_of(&r.subject.label).filter(|b| *b > 0.0).map(|b| (c / b - 1.0) * 100.0)
            })
            .collect();
        for (r, p) in rows.iter_mut().zip(pcts) {
            r.vs_baseline_pct = p;
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::{NotScored, RunScore};
    use workload_api::Mode;

    fn row(id: RunId, label: Option<&str>, samples: &[f64]) -> RunRow {
        RunRow {
            id,
            uuid: format!("u{id}"),
            workload_id: "w".into(),
            mode: "bench".into(),
            label: label.map(str::to_string),
            started_at: "2026-01-01T00:00:00+00:00".into(),
            status: Some("completed".into()),
            ops_per_sec_mean: None,
            repeat_ops_per_sec: samples.to_vec(),
            errors: Some(1),
            workload_version: "1.0.0".into(),
            score: RunScore::NotScored(NotScored::NoData),
            headlines: Vec::new(),
            ops_unit: None,
            ops_per_frame: None,
        }
    }

    fn scored_row(id: RunId, label: Option<&str>, samples: &[f64], unit: Option<&str>) -> RunRow {
        let mut r = row(id, label, samples);
        r.score = RunScore::Scored {
            score: 10_000.0,
            repeat_scores: vec![10_000.0; samples.len()],
            ci95_half: None,
            caveats: Vec::new(),
        };
        r.ops_unit = unit.map(str::to_string);
        r
    }

    #[test]
    fn group_caveats_prefer_the_overall_score_and_dedupe_the_headline_ones() {
        let (_, _, mut groups, _) = build_report(&[row(1, Some("x"), &[1.0, 2.0])], &[], None, None).unwrap();
        let g = &mut groups[0];
        assert!(group_caveats(g).is_empty());
        let headline = |caveats: &[&str]| HeadlineReport {
            key: "k".into(),
            name: "K".into(),
            in_overall: true,
            score: Some(1.0),
            caveats: caveats.iter().map(|c| c.to_string()).collect(),
            not_supported: false,
            vs_baseline: None,
        };
        g.headlines = vec![headline(&["errors"]), headline(&[]), headline(&["errors", "custom settings"])];
        assert_eq!(group_caveats(g), ["errors", "custom settings"]);
        g.score_caveats = vec!["unfinished".into()];
        assert_eq!(group_caveats(g), ["unfinished"]);
    }

    #[test]
    fn groups_baseline_and_flag_order() {
        let rows = vec![
            row(1, Some("x"), &[100.0, 101.0, 99.0]),
            row(2, Some("y"), &[110.0, 111.0, 109.0]),
            row(3, Some("x"), &[100.5, 99.5]),
        ];
        let (wl, base, groups, notes) = build_report(&rows, &[], None, None).unwrap();
        assert_eq!(wl, "w");
        assert_eq!(base, 0);
        assert!(notes.is_empty());
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].group.run_ids, vec![1, 3]);
        assert_eq!(groups[0].errors, 2);
        assert_eq!(groups[0].run_means.len(), 2);
        assert!(groups[0].vs_baseline.is_none());
        let w = groups[1].vs_baseline.unwrap();
        assert!(w.significant_95 && w.diff_pct > 9.0);

        let labels = vec!["y".to_string(), "x".to_string(), "z".to_string()];
        let (_, base, groups, notes) = build_report(&rows, &labels, Some("x"), None).unwrap();
        assert_eq!(groups[0].group.label.as_deref(), Some("y"));
        assert_eq!(base, 1);
        assert_eq!(notes, vec![CompareNote::NoRunsForLabel("z".into())]);
        assert!(groups[0].vs_baseline.is_some());
        assert!(matches!(build_report(&rows, &[], Some("nope"), None), Err(StoreError::Compare(m)) if m.starts_with(BASELINE_NOT_FOUND)));
    }

    #[test]
    fn single_sample_groups_have_no_test() {
        let rows = vec![row(1, Some("x"), &[100.0]), row(2, Some("y"), &[200.0])];
        let (_, _, groups, _) = build_report(&rows, &[], None, None).unwrap();
        assert!(groups[1].vs_baseline.is_none());
    }

    #[test]
    fn group_cells_format() {
        let rows = vec![row(1, Some("x"), &[100.0, 101.0, 99.0]), row(2, Some("y"), &[110.0, 111.0, 109.0]), row(3, None, &[5.0])];
        let (workload_id, baseline, groups, notes) = build_report(&rows, &[], None, None).unwrap();
        let r = CompareReport {
            workload_id,
            baseline,
            groups,
            notes,
            mixed: None,
            thermal: Vec::new(),
            ops_unit: "ops".into(),
        };
        let c0 = group_cells(&r, 0);
        assert_eq!(c0.len(), 11);
        assert_eq!(c0.len(), GROUP_COLUMNS.len());
        assert_eq!(&c0[..4], ["x", "1", "3", "1"]);
        assert_eq!(c0[4], "—");
        assert_eq!(c0[5], "100 ops/s");
        assert!(c0[6].starts_with('±') && c0[6].ends_with('%'));
        assert_eq!((c0[8].as_str(), c0[9].as_str()), ("99.0 ops/s", "101 ops/s"));
        assert_eq!(c0[10], "baseline");
        let c1 = group_cells(&r, 1);
        assert!(c1[10].starts_with('+') && c1[10].ends_with(" *"), "{c1:?}");
        let c2 = group_cells(&r, 2);
        assert_eq!((c2[0].as_str(), c2[6].as_str(), c2[7].as_str(), c2[10].as_str()), ("#3", "-", "-", "n<2"));
    }

    #[test]
    fn unlabelled_runs_are_their_own_groups() {
        let rows = vec![row(4, None, &[1.0, 2.0]), row(9, None, &[3.0, 4.0])];
        let (_, base, groups, _) = build_report(&rows, &[], None, None).unwrap();
        let names: Vec<&str> = groups.iter().map(|g| g.group.name.as_str()).collect();
        assert_eq!((names, base), (vec!["#4", "#9"], 0));
        assert_eq!(groups[1].group.run_ids, vec![9]);
        assert!(groups[1].vs_baseline.is_some());

        let rows = vec![row(1, Some("x"), &[1.0, 2.0]), row(2, Some("x"), &[2.0, 3.0]), row(7, None, &[3.0, 4.0])];
        let (_, _, groups, _) = build_report(&rows, &[], None, None).unwrap();
        let names: Vec<&str> = groups.iter().map(|g| g.group.name.as_str()).collect();
        assert_eq!(names, ["x", "#7"]);
        assert_eq!(groups[0].group.run_ids, vec![1, 2]);
    }

    #[test]
    fn baseline_run_picks_the_group_holding_it() {
        let rows = vec![row(1, Some("x"), &[1.0, 2.0]), row(2, Some("x"), &[2.0, 3.0]), row(7, None, &[3.0, 4.0])];
        let (_, base, groups, _) = build_report(&rows, &[], None, Some(7)).unwrap();
        assert_eq!((base, groups[base].group.name.as_str()), (1, "#7"));
        assert!(groups[0].vs_baseline.is_some() && groups[1].vs_baseline.is_none());
        let (_, base, _, _) = build_report(&rows, &[], None, Some(2)).unwrap();
        assert_eq!(base, 0);
        let msg = |r: Result<Built, StoreError>| match r {
            Err(StoreError::Compare(m)) => m,
            other => panic!("expected a compare error, got {:?}", other.map(|b| b.1)),
        };
        let missing = msg(build_report(&rows, &[], None, Some(999)));
        assert_eq!(missing, "baseline run 999 not found among the compared runs");
        assert!(missing.starts_with(BASELINE_RUN_NOT_FOUND));
        assert_eq!(
            msg(build_report(&rows, &[], Some("x"), Some(7))),
            "pass either a baseline label or a baseline run"
        );
    }

    #[test]
    fn a_caveated_member_keeps_the_group_score_and_marks_it() {
        let mut caveated = scored_row(2, Some("x"), &[1.0e9], Some("FLOP"));
        if let RunScore::Scored { caveats, .. } = &mut caveated.score {
            caveats.push(crate::score::Caveat::Errors);
        }
        let rows = vec![scored_row(1, Some("x"), &[1.0e9, 1.0e9], Some("FLOP")), caveated];
        let (workload_id, baseline, groups, notes) = build_report(&rows, &[], None, None).unwrap();
        assert_eq!(groups[0].score, Some(10_000.0));
        assert_eq!(groups[0].score_caveats, vec!["errors".to_string()]);
        let clean = build_report(&rows[..1], &[], None, None).unwrap().2;
        assert!(clean[0].score_caveats.is_empty());
        let r = CompareReport {
            workload_id,
            baseline,
            groups,
            notes,
            mixed: None,
            thermal: Vec::new(),
            ops_unit: common_ops_unit(&rows),
        };
        assert_eq!(group_cells(&r, 0)[4], "10,000 *");
    }

    #[test]
    fn group_score_cell_needs_every_run_scored() {
        let rows = vec![
            scored_row(1, Some("x"), &[1.0e9, 1.0e9], Some("FLOP")),
            scored_row(2, Some("x"), &[1.0e9], Some("FLOP")),
            scored_row(3, Some("y"), &[1.0e9, 1.0e9], Some("FLOP")),
            row(4, Some("y"), &[1.0e9]),
        ];
        let (workload_id, baseline, groups, notes) = build_report(&rows, &[], None, None).unwrap();
        assert_eq!(groups[0].score, Some(10_000.0));
        assert_eq!(groups[1].score, None);
        let r = CompareReport {
            workload_id,
            baseline,
            groups,
            notes,
            mixed: None,
            thermal: Vec::new(),
            ops_unit: common_ops_unit(&rows),
        };
        assert_eq!(r.ops_unit, "FLOP");
        assert_eq!(group_cells(&r, 0)[4], "10,000");
        assert_eq!(group_cells(&r, 1)[4], "—");
        assert_eq!(group_cells(&r, 0)[5], "1.00 GFLOP/s");
        assert_eq!(common_ops_unit(&[row(1, None, &[])]), "ops");
    }

    fn report_of(rows: &[RunRow]) -> CompareReport {
        let (workload_id, baseline, groups, notes) = build_report(rows, &[], None, None).unwrap();
        CompareReport {
            workload_id,
            baseline,
            groups,
            notes,
            mixed: None,
            thermal: Vec::new(),
            ops_unit: common_ops_unit(rows),
        }
    }

    #[test]
    fn common_ops_unit_rules() {
        let flop = |id| scored_row(id, None, &[1.0], Some("FLOP"));
        assert_eq!(common_ops_unit(&[flop(1), flop(2), row(3, None, &[1.0])]), "FLOP");
        assert_eq!(common_ops_unit(&[flop(1), scored_row(2, None, &[1.0], Some("IOP"))]), MIXED_UNITS);
        assert_eq!(common_ops_unit(&[]), "ops");
    }

    #[test]
    fn groups_with_different_units_show_their_own_units_and_no_test() {
        let rows = vec![
            scored_row(1, Some("a"), &[1.0e9, 1.1e9, 0.9e9], Some("FLOP")),
            scored_row(2, Some("b"), &[2.0e9, 2.1e9, 1.9e9], Some("IOP")),
        ];
        let r = report_of(&rows);
        assert_eq!(r.ops_unit, MIXED_UNITS);
        assert_eq!((r.groups[0].ops_unit.as_str(), r.groups[1].ops_unit.as_str()), ("FLOP", "IOP"));
        assert!(r.groups[1].vs_baseline.is_none());
        let (a, b) = (group_cells(&r, 0), group_cells(&r, 1));
        assert_eq!(a[5], "1.00 GFLOP/s");
        assert_eq!(b[5], "2.00 GIOP/s");
        assert_eq!((a[10].as_str(), b[10].as_str()), ("baseline", "units differ"));
    }

    #[test]
    fn a_group_without_a_unit_adopts_the_common_one() {
        let rows = vec![
            scored_row(1, Some("a"), &[1.0e9, 1.1e9, 0.9e9], Some("FLOP")),
            row(2, Some("b"), &[2.0e9, 2.1e9, 1.9e9]),
        ];
        let r = report_of(&rows);
        assert_eq!(r.groups[1].ops_unit, "FLOP");
        assert!(r.groups[1].vs_baseline.is_some());
        assert_eq!(group_cells(&r, 1)[5], "2.00 GFLOP/s");
    }

    #[test]
    fn a_group_mixing_units_shows_mixed_units() {
        let rows = vec![
            scored_row(1, Some("a"), &[1.0e9, 1.1e9], Some("FLOP")),
            scored_row(2, Some("a"), &[1.0e9, 1.1e9], Some("IOP")),
            scored_row(3, Some("b"), &[1.0e9, 1.1e9], Some("FLOP")),
        ];
        let r = report_of(&rows);
        assert_eq!(r.groups[0].ops_unit, MIXED_UNITS);
        let a = group_cells(&r, 0);
        assert_eq!((a[5].as_str(), a[8].as_str(), a[9].as_str()), (MIXED_UNITS, MIXED_UNITS, MIXED_UNITS));
        assert_eq!((a[6].as_str(), a[7].as_str(), a[10].as_str()), ("-", "-", "baseline"));
        assert_eq!(group_cells(&r, 1)[10], "units differ");
    }

    /// A `bench.gpu` run whose three headlines (compute, raster, ray) have these per-repeat scores; None = the hardware
    /// cannot run it.
    fn bench_row(id: RunId, label: &str, heads: [Option<&[f64]>; 3]) -> RunRow {
        use crate::score::Headline;
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        let mut r = row(id, Some(label), &[1.0e12, 1.1e12, 0.9e12]);
        r.workload_id = def.id.into();
        r.workload_version = def.version.into();
        r.ops_unit = Some("mixed".into());
        r.headlines = def
            .groups
            .iter()
            .zip(heads)
            .map(|(g, h)| {
                let score = match h {
                    Some(reps) => {
                        let score = reps.iter().sum::<f64>() / reps.len() as f64;
                        RunScore::Scored { score, repeat_scores: reps.to_vec(), ci95_half: None, caveats: Vec::new() }
                    }
                    None => RunScore::NotScored(NotScored::NotSupported { parts: vec![g.name.to_string()] }),
                };
                Headline { key: g.key.to_string(), name: g.name.to_string(), in_overall: g.in_overall, score }
            })
            .collect();
        r
    }

    #[test]
    fn benchmark_runs_mask_the_summed_throughput_and_compare_headlines_instead() {
        let a: [Option<&[f64]>; 3] = [Some(&[10_000.0, 10_100.0, 9_900.0]), Some(&[8_000.0, 8_050.0, 7_950.0]), None];
        let b: [Option<&[f64]>; 3] = [Some(&[11_000.0, 11_100.0, 10_900.0]), Some(&[8_000.0, 8_000.0, 8_000.0]), None];
        let rows = vec![bench_row(1, "a", a), bench_row(2, "b", b)];
        let r = report_of(&rows);
        // The summed ops/s is masked like mixed units, in the group and the report, and its Welch test is gone.
        assert_eq!(r.ops_unit, MIXED_UNITS);
        assert!(r.groups.iter().all(|g| g.ops_unit == MIXED_UNITS && g.vs_baseline.is_none()));
        let (c0, c1) = (group_cells(&r, 0), group_cells(&r, 1));
        assert_eq!((c0[5].as_str(), c0[6].as_str(), c0[10].as_str()), (MIXED_UNITS, "-", "baseline"));
        assert_eq!((c1[5].as_str(), c1[10].as_str()), (MIXED_UNITS, "see headlines"));
        // Overall score column: none, as no run has one.
        assert_eq!((c0[4].as_str(), c1[4].as_str()), ("—", "—"));
        // Headlines: one per group in table order, baseline without a test, the other tested against it.
        let keys: Vec<&str> = r.groups[0].headlines.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(keys, ["compute", "raster", "ray", "vram", "mixed"]);
        let (h0, h1) = (&r.groups[0].headlines, &r.groups[1].headlines);
        // The runs here carry no VRAM or 3D mixed headline (an older run): no score, not "not supported", outside the
        // overall.
        assert!(h0[3..].iter().all(|h| h.score.is_none() && !h.not_supported && !h.in_overall));
        assert!(h0[..3].iter().all(|h| h.in_overall));
        // The table names the headline outside the overall score as such; the others keep their plain name.
        let (_, table) = headline_table(&r).expect("a benchmark has a headline table");
        let names: Vec<&str> = table.iter().map(|row| row[0].as_str()).collect();
        assert_eq!(
            names,
            [
                "Compute",
                "Raster",
                "Ray tracing",
                "VRAM (not in the overall score)",
                "3D mixed (not in the overall score)"
            ]
        );
        assert!((h0[0].score.unwrap() - 10_000.0).abs() < 1e-9 && h0[0].vs_baseline.is_none());
        assert!((h1[0].score.unwrap() - 11_000.0).abs() < 1e-9);
        let w = h1[0].vs_baseline.expect("n=3 on both sides");
        assert!((w.diff_pct - 10.0).abs() < 1e-9 && w.significant_95);
        // Equal-ish raster: a test, not significant at +0 %.
        assert!(h1[1].vs_baseline.is_some_and(|w| !w.significant_95 || w.diff_pct.abs() < 1.0));
        // Not supported on every member: no score, no test.
        assert!(h0[2].not_supported && h0[2].score.is_none() && h1[2].not_supported && h1[2].vs_baseline.is_none());
        assert!(!h0[0].not_supported && h0[0].caveats.is_empty());
    }

    #[test]
    fn headlines_pool_the_runs_of_a_group_and_any_unsupported_member_marks_the_group() {
        let three: [Option<&[f64]>; 3] = [Some(&[10_000.0, 10_000.0]), Some(&[8_000.0, 8_000.0]), Some(&[6_000.0, 6_000.0])];
        let two: [Option<&[f64]>; 3] = [Some(&[12_000.0, 12_000.0]), Some(&[8_000.0, 8_000.0]), None];
        let mut caveated = bench_row(2, "a", three);
        if let RunScore::Scored { caveats, .. } = &mut caveated.headlines[0].score {
            caveats.push(crate::score::Caveat::Unfinished);
        }
        let rows = vec![bench_row(1, "a", three), caveated, bench_row(3, "b", two)];
        let r = report_of(&rows);
        let a = &r.groups[0].headlines;
        assert_eq!(a[0].score, Some(10_000.0));
        assert_eq!(a[0].caveats, vec!["incomplete".to_string()]);
        assert!(a[1].caveats.is_empty() && !a[2].not_supported);
        let b = &r.groups[1].headlines;
        assert!(b[2].not_supported && b[2].score.is_none());
        // The baseline has a score for ray but the other group does not support it: no test, flagged.
        assert!(b[2].vs_baseline.is_none());
        // Pooled repeat scores: baseline 4 samples, group b 2 -> a Welch test exists for compute.
        assert!(b[0].vs_baseline.is_some());
        // A non-benchmark workload has no headlines.
        let plain = report_of(&[row(1, Some("x"), &[1.0, 2.0])]);
        assert!(plain.groups[0].headlines.is_empty());
    }

    #[test]
    fn thermal_cells_format() {
        use analysis::thermal::{BaselineKind, CooldownFit, ThermalFit};
        let rows = vec![row(1, Some("x"), &[100.0]), row(2, Some("y"), &[110.0])];
        let (workload_id, baseline, groups, notes) = build_report(&rows, &[], None, None).unwrap();
        let fit = ThermalFit {
            baseline_kind: BaselineKind::Idle,
            baseline_temp_c: 40.0,
            baseline_power_w: Some(20.0),
            load_s: 600.0,
            peak_temp_c: 81.0,
            steady_window_s: 120.0,
            steady_temp_c: 80.0,
            steady_power_w: Some(120.0),
            rise_c: 40.0,
            slope_c_per_min: Some(0.0),
            steady: true,
            time_to_steady_s: Some(200.0),
            c_per_w: Some(0.4),
            cooldown: Some(CooldownFit { window_s: 120.0, end_temp_c: 41.0, recovered_s: Some(45.0) }),
            ambient_c: Some(22.0),
            over_ambient_c: Some(58.0),
        };
        let subject = |fit: ThermalFit| crate::ThermalSubject {
            label: "CPU package".into(),
            temp_channel: "t".into(),
            power_channel: Some("p".into()),
            fit,
        };
        let mut plain = fit.clone();
        plain.baseline_kind = BaselineKind::LoadStart;
        plain.steady = false;
        plain.steady_power_w = None;
        plain.time_to_steady_s = None;
        plain.c_per_w = None;
        plain.cooldown = None;
        plain.ambient_c = None;
        plain.over_ambient_c = None;
        let thermal = vec![
            ThermalRow { group: 1, run_id: 2, subject: subject(fit), vs_baseline_pct: Some(12.5) },
            ThermalRow { group: 0, run_id: 1, subject: subject(plain), vs_baseline_pct: None },
        ];
        let r = CompareReport { workload_id, baseline, groups, notes, mixed: None, thermal, ops_unit: "ops".into() };
        let c = thermal_cells(&r, 0);
        assert_eq!(c.len(), THERMAL_COLUMNS.len());
        assert_eq!(
            c,
            ["y", "2", "CPU package", "40.0 °C idle", "80.0 °C, 120 W", "+40.0 °C", "+58.0 °C", "3m20s", "0.400",
             "+12.5 %", "back within 2 °C of idle after 45 s"]
        );
        // Without an entered room temperature the "over ambient" cell is a dash.
        let c = thermal_cells(&r, 1);
        assert_eq!(
            c,
            ["x", "1", "CPU package", "40.0 °C load start", "80.0 °C (not steady)", "+40.0 °C", "-", "-", "-", "-", "-"]
        );
    }

    #[test]
    fn dropping_and_workload_check() {
        let mut failed = row(2, None, &[1.0]);
        failed.status = Some("failed".into());
        let mut open = row(3, None, &[]);
        open.status = None;
        let mut ce = row(4, None, &[1.0]);
        ce.status = Some("completed_with_errors".into());
        let (kept, notes) = drop_unusable(vec![row(1, None, &[1.0]), failed.clone(), open, ce], false);
        assert_eq!(kept.iter().map(|r| r.id).collect::<Vec<_>>(), vec![1, 4]);
        assert_eq!(
            notes,
            vec![CompareNote::DroppedStatus { run_id: 2, status: "failed".into() }, CompareNote::Unfinished(3)]
        );
        assert_eq!(notes[0].to_string(), "run 2 dropped: status failed");
        assert_eq!(notes[1].to_string(), "run 3 dropped: unfinished");
        assert_eq!(CompareNote::NoRunsForLabel("q".into()).to_string(), "no runs for label q");
        let (kept, _) = drop_unusable(vec![failed], true);
        assert_eq!(kept.len(), 1);
        let mut other = row(5, None, &[1.0]);
        other.workload_id = "v".into();
        assert!(single_workload(&[row(1, None, &[1.0]), other]).is_err());
    }

    #[test]
    fn aborted_runs_are_dropped_unless_include_failed() {
        let mut ab = row(5, None, &[1.0]);
        ab.status = Some("aborted".into());
        let (kept, notes) = drop_unusable(vec![ab.clone()], false);
        assert!(kept.is_empty());
        assert_eq!(notes, vec![CompareNote::DroppedStatus { run_id: 5, status: "aborted".into() }]);
        let (kept, notes) = drop_unusable(vec![ab], true);
        assert_eq!((kept.len(), notes.len()), (1, 0));
    }

    #[test]
    fn mixed_configs_are_detected() {
        let k = |threads: u32, p: Value| ConfigKey {
            mode: "bench".into(),
            threads: json!(threads),
            params: p,
            pinning: json!("none"),
            cores: json!([]),
            pages: Value::Null,
            hypervisor: Value::Null,
            gpu: Value::Null,
            load_schedule: Value::Null,
            workload_version: String::new(),
        };
        assert!(mixed_description(&[(1, k(2, json!({"a": 1}))), (2, k(2, json!({"a": 1})))]).is_none());
        let kp = |pages: Value| ConfigKey { pages, ..k(2, json!({"pages": "auto"})) };
        assert!(mixed_description(&[(1, kp(Value::Null)), (2, kp(Value::Null))]).is_none());
        let d = mixed_description(&[(1, kp(json!("large"))), (2, kp(json!("normal")))]).unwrap();
        assert!(d.contains("runs 1: first configuration (pages: large)"), "{d}");
        assert!(d.contains("runs 2: differs in effective page kind (pages: normal)"), "{d}");
        let d = mixed_description(&[(1, k(2, json!({"a": 1}))), (2, k(4, json!({"a": 1}))), (3, k(2, json!({"a": 2})))]).unwrap();
        assert!(d.contains("runs 2: differs in threads"));
        assert!(d.contains("runs 3: differs in params"));
    }

    #[test]
    fn hypervisor_differences_are_described() {
        let k = |hypervisor: Value, threads: u32| ConfigKey {
            mode: "bench".into(),
            threads: json!(threads),
            params: json!({}),
            pinning: json!("none"),
            cores: json!([]),
            pages: Value::Null,
            hypervisor,
            gpu: Value::Null,
            load_schedule: Value::Null,
            workload_version: String::new(),
        };
        let d = mixed_description(&[(1, k(json!(true), 2)), (2, k(json!(false), 2))]).unwrap();
        let lines: Vec<&str> = d.lines().collect();
        assert!(lines[1].contains("first configuration (hypervisor: on)"), "{d}");
        assert!(lines[2].contains("differs in hypervisor (hypervisor: off)"), "{d}");
        assert!(mixed_description(&[(1, k(Value::Null, 2)), (2, k(Value::Null, 2))]).is_none());
        let d = mixed_description(&[(1, k(json!(true), 2)), (2, k(json!(true), 4))]).unwrap();
        assert!(!d.contains("hypervisor"), "{d}");
    }

    fn sgpu(name: &str, pci: Option<&str>, api: Option<&str>, vk: Option<u32>, d3d: Option<u32>) -> crate::devices::StressedGpu {
        crate::devices::StressedGpu {
            name: name.into(),
            api: api.map(str::to_string),
            vulkan_index: vk,
            d3d12_index: d3d,
            pci_bus_id: pci.map(str::to_string),
            luid: None,
            telemetry_prefix: None,
            matched_by: None,
        }
    }

    #[test]
    fn gpu_identity_normalizes_pci_and_falls_back() {
        let none = json!({});
        let id = |g: &crate::devices::StressedGpu| gpu_identity(Some(g), &none);
        let a = id(&sgpu(" RTX 5080 ", Some("00000000:0A:00.0"), None, None, None));
        let b = id(&sgpu("RTX 5080", Some("0000:0a:00.0"), None, None, None));
        assert_eq!(a, b);
        assert_eq!(a, json!("RTX 5080 @ 0000:0a:00.0"));
        assert_ne!(a, id(&sgpu("RTX 4090", Some("0000:0a:00.0"), None, None, None)));
        assert_eq!(id(&sgpu("RTX 5080", None, None, Some(0), None)), json!("RTX 5080 (Vulkan 0)"));
        assert_eq!(id(&sgpu("RTX 5080", Some("garbage"), None, Some(0), None)), json!("RTX 5080 (Vulkan 0)"));
        assert_ne!(id(&sgpu("RTX 5080", None, None, Some(0), None)), id(&sgpu("RTX 5080", None, None, Some(1), None)));
        assert_eq!(id(&sgpu("RTX 5080", None, None, Some(0), None)), id(&sgpu("RTX 5080", None, None, Some(0), None)));
        assert_eq!(id(&sgpu("RTX 5080", None, Some("d3d12"), None, Some(1))), json!("RTX 5080 (D3D12 1)"));
        assert_eq!(
            gpu_identity(Some(&sgpu("RTX 5080", None, None, None, None)), &json!({"device": 2})),
            json!("RTX 5080 (device param 2)")
        );
        // kind gpu with an empty name, no PCI id and no index is as unresolved as no GPU at all.
        assert_eq!(
            gpu_identity(Some(&sgpu(" ", Some("garbage"), None, None, None)), &json!({"device": 3})),
            json!("unresolved (device param 3)")
        );
        assert_eq!(id(&sgpu("", None, None, Some(1), None)), json!("unnamed GPU (Vulkan 1)"));
        assert_eq!(gpu_identity(None, &json!({"device": -1})), json!("unresolved (device param -1)"));
        assert_eq!(gpu_identity(None, &json!({})), json!("unresolved (device param absent)"));
    }

    #[test]
    fn gpu_differences_are_described() {
        let k = |gpu: &str, threads: u32| ConfigKey {
            mode: "bench".into(),
            threads: json!(threads),
            params: json!({}),
            pinning: json!("none"),
            cores: json!([]),
            pages: Value::Null,
            hypervisor: Value::Null,
            gpu: json!(gpu),
            load_schedule: Value::Null,
            workload_version: String::new(),
        };
        let d = mixed_description(&[(1, k("A", 2)), (2, k("B", 2))]).unwrap();
        let lines: Vec<&str> = d.lines().collect();
        assert!(lines[1].contains("(gpu: A)"), "{d}");
        assert!(lines[2].contains("differs in stressed GPU (gpu: B)"), "{d}");
        let d = mixed_description(&[(1, k("A", 2)), (2, k("A", 4))]).unwrap();
        assert!(!d.contains("(gpu:"), "{d}");
    }

    #[test]
    fn load_schedule_is_part_of_the_key() {
        let plain = serde_json::to_value(RunSpec::new("w", Mode::Bench)).unwrap();
        assert!(plain.get("load_schedule").is_none());
        let mut sched = RunSpec::new("w", Mode::Bench);
        sched.load_schedule = Some(engine::LoadSchedule::default());
        let sched = serde_json::to_value(&sched).unwrap();
        let a = config_key(&plain.to_string(), "{}", "bench", 1);
        let b = config_key(&sched.to_string(), "{}", "bench", 2);
        assert_eq!(a.load_schedule, Value::Null);
        assert_eq!(b.load_schedule, json!({"load_ms": 250, "idle_ms": [2, 20, 200, 2000]}));
        assert_ne!(a, b);
        assert!(!a.eq_ignoring_wildcards(&b));
        assert!(a.diff(&b).contains(&"load schedule"));
        let c = config_key(&sched.to_string(), "{}", "bench", 3);
        assert!(b.eq_ignoring_wildcards(&c));
        assert!(b.diff(&c).is_empty());
        assert!(config_summary(&b).contains("load 250 ms / idle 2,20,200,2000 ms"), "{}", config_summary(&b));
        assert!(!config_summary(&a).contains("load"), "{}", config_summary(&a));
        let d = mixed_description(&[(1, a), (2, b)]).unwrap();
        assert!(d.contains("differs in load schedule"), "{d}");
    }

    #[test]
    fn workload_version_is_part_of_the_key() {
        let k = |v: &str| ConfigKey {
            mode: "bench".into(),
            threads: json!(2),
            params: json!({}),
            pinning: json!("none"),
            cores: json!([]),
            pages: Value::Null,
            hypervisor: Value::Null,
            gpu: Value::Null,
            load_schedule: Value::Null,
            workload_version: v.into(),
        };
        let (a, b) = (k("1.0.0"), k("1.1.0"));
        assert_ne!(a, b);
        assert!(!a.eq_ignoring_wildcards(&b));
        assert_eq!(b.diff(&a), vec!["workload version"]);
        assert!(a.eq_ignoring_wildcards(&k("1.0.0")));
        let d = mixed_description(&[(1, a), (2, b)]).unwrap();
        assert!(d.contains("runs 1: first configuration (version: 1.0.0)"), "{d}");
        assert!(d.contains("runs 2: differs in workload version (version: 1.1.0)"), "{d}");
        let same = mixed_description(&[(1, k("1.0.0")), (2, k("1.0.0"))]);
        assert!(same.is_none());
    }

    #[test]
    fn config_key_tolerates_old_specs_and_bad_json() {
        let full = serde_json::to_value(RunSpec::new("w", Mode::Bench)).unwrap();
        let mut old = full.clone();
        for k in ["pinning", "cores", "cycle_dwell"] {
            assert!(old.as_object_mut().unwrap().remove(k).is_some(), "{k} missing from serialized spec");
        }
        let a = config_key(&full.to_string(), "{}", "bench", 1);
        let b = config_key(&old.to_string(), "{}", "bench", 2);
        assert_eq!(a, b);
        let bad1 = config_key("not json", "{}", "bench", 3);
        let bad2 = config_key("not json", "{}", "bench", 4);
        assert_ne!(bad1, bad2);
        assert_ne!(bad1, a);
    }

    fn reading(subject: PowerSubject, watts: Result<f64, &str>) -> RunPower {
        RunPower { subject, channel: Some("c".into()), watts: watts.map_err(str::to_string) }
    }

    fn cpu(watts: Result<f64, &str>) -> Vec<RunPower> {
        vec![reading(PowerSubject::CpuPackage, watts)]
    }

    #[test]
    fn power_is_the_mean_of_a_groups_runs_and_the_change_vs_the_baseline() {
        let mut r = report_of(&[
            row(1, Some("a"), &[1.0]),
            row(2, Some("a"), &[1.0]),
            row(3, Some("b"), &[1.0]),
            row(4, Some("c"), &[1.0]),
        ]);
        let map: HashMap<RunId, Vec<RunPower>> =
            [(1, cpu(Ok(100.0))), (2, cpu(Ok(120.0))), (3, cpu(Ok(99.0))), (4, cpu(Err(POWER_NO_SENSOR)))].into();
        attach_power(&mut r, &map);
        let p = |i: usize| &r.groups[i].power[0];
        assert_eq!(p(0).watts, Ok(110.0));
        assert_eq!(p(0).runs.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(p(0).vs_baseline_pct, None);
        assert!((p(1).vs_baseline_pct.unwrap() + 10.0).abs() < 1e-9);
        assert_eq!((p(2).watts.clone(), p(2).vs_baseline_pct), (Err(POWER_NO_SENSOR.to_string()), None));
        assert_eq!(power_cells(&r, 0, "CPU"), ["CPU", "110 W", "99.0 W", "—", "-10.00%", "—"]);
        let (head, rows) = power_table(&r).unwrap();
        assert_eq!(head, ["power", "a", "b", "c", "vs baseline (b)", "vs baseline (c)"]);
        assert_eq!(rows[0][0], "CPU package");
    }

    #[test]
    fn power_edge_cases_never_give_a_made_up_change() {
        let mut r = report_of(&[row(1, Some("a"), &[1.0]), row(2, Some("b"), &[1.0])]);
        // A baseline of 0 W (or less) has no percentage; a run absent from the map is a failed read.
        attach_power(&mut r, &[(1, cpu(Ok(0.0))), (2, cpu(Ok(5.0)))].into());
        assert_eq!(r.groups[1].power[0].vs_baseline_pct, None);
        assert_eq!(power_cells(&r, 0, "x"), ["x", "0.0 W", "5.0 W", "—"]);
        attach_power(&mut r, &[(1, cpu(Ok(-3.0))), (2, cpu(Ok(5.0)))].into());
        assert_eq!(r.groups[1].power[0].vs_baseline_pct, None);
        attach_power(&mut r, &[(1, cpu(Ok(10.0)))].into());
        assert_eq!(r.groups[1].power[0].watts, Err(POWER_READ_FAILED.to_string()));
        assert_eq!(r.groups[1].power[0].runs[0].1.channel, None);
        assert_eq!(r.groups[1].power[0].vs_baseline_pct, None);
        // A run that lacks the subject: no sensor, or no GPU for the GPU line of a composite run.
        attach_power(&mut r, &[(1, cpu(Ok(10.0))), (2, Vec::new())].into());
        assert_eq!(r.groups[1].power[0].watts, Err(POWER_NO_SENSOR.to_string()));
        // One group: its W and no change column.
        let mut one = report_of(&[row(1, Some("a"), &[1.0])]);
        attach_power(&mut one, &[(1, cpu(Ok(42.0)))].into());
        assert_eq!(power_cells(&one, 0, "x"), ["x", "42.0 W"]);
    }

    #[test]
    fn a_composite_comparison_has_a_gpu_line_when_some_run_has_a_gpu_role() {
        let mut r = report_of(&[row(1, Some("a"), &[1.0]), row(2, Some("b"), &[1.0])]);
        r.workload_id = "sys.mix".into();
        let both = vec![reading(PowerSubject::CpuPackage, Ok(100.0)), reading(PowerSubject::Gpu, Ok(200.0))];
        attach_power(&mut r, &[(1, both), (2, cpu(Ok(90.0)))].into());
        let subjects = |r: &CompareReport| r.groups[0].power.iter().map(|p| p.subject).collect::<Vec<_>>();
        assert_eq!(subjects(&r), [PowerSubject::CpuPackage, PowerSubject::Gpu]);
        assert_eq!(r.groups[1].power[1].watts, Err(POWER_NO_GPU.to_string()));
        assert_eq!(power_cells(&r, 1, "GPU"), ["GPU", "200 W", "—", "—"]);
        // No run has a GPU role: only the CPU line.
        attach_power(&mut r, &[(1, cpu(Ok(100.0))), (2, cpu(Ok(90.0)))].into());
        assert_eq!(r.groups[0].power.len(), 1);
        // A storage report has no lines at all, and no table.
        r.workload_id = "storage.seq".into();
        attach_power(&mut r, &[(1, cpu(Ok(100.0))), (2, cpu(Ok(90.0)))].into());
        assert!(r.groups.iter().all(|g| g.power.is_empty()));
        assert!(power_table(&r).is_none());
    }
}
