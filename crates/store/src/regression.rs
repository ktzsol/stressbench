//! Clock-normalised regression detection: per-repeat reference clock extraction from stored telemetry and the
//! progression report over labelled configurations. Shared by the CLI `regress` command and the GUI Compare view.
//!
//! The reference clock is `{amd|intel}.core{N}_active_clock` of the cores the workload actually ran on. ALL knowledge
//! of which channel is "the clock" lives in [`ref_clock_channel_core`] and [`reference_clock`]; they are the swap point
//! for a future requested-clock (CPPC) channel. GPU runs (`gpu.*` workloads) bypass both: their reference clock is the
//! stressed GPU's NVML clock chosen by [`gpu_clock_suffix`] (`mem_clock` for gpu.vram, `graphics_clock` otherwise),
//! found via the run's `devices_json` ([`reference_clock_gpu`]).

use crate::compare::{CompareError, CompareNote, CompareRequest, Loaded};
use crate::{RunId, Store, StoreError, is_gpu_workload, stressed_gpu_json};
use analysis::{ConfigSeries, ConfigVerdict, Progression, RegressionKind, RegressionParams, Verdict, analyze_progression};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Minimum number of usable clock samples inside a repeat window.
pub const MIN_CLOCK_SAMPLES: usize = 2;

/// Why a repeat has no reference clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoClockReason {
    /// The repeat has no iteration rows.
    NoIterations,
    /// Every iteration of the repeat has lp NULL.
    Unpinned,
    /// `runs.system_json` is NULL, or none of the repeat's LPs is found in `topology.cores[].lps`.
    NoTopology,
    /// The run has no samples of its reference clock channel (`{amd|intel}.core*_active_clock` for CPU; the mapped NVML
    /// clock for GPU).
    NoClockChannel,
    /// Fewer than [`MIN_CLOCK_SAMPLES`] usable samples inside the repeat window.
    TooFewSamples,
    /// A GPU run whose stressed device could not be matched to an NVML telemetry device.
    GpuUnmapped,
}

/// Reference clock of one repeat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockStats {
    /// Mean of the per-tick clock values.
    pub mean_mhz: f64,
    /// Smallest per-tick value.
    pub min_mhz: f64,
    /// Largest per-tick value.
    pub max_mhz: f64,
    /// Number of usable ticks.
    pub samples: usize,
}

/// Throughput and reference clock of one repeat.
#[derive(Debug, Clone, PartialEq)]
pub struct RepeatPoint {
    /// Repeat index.
    pub repeat: u32,
    /// Ops/s from the run summary.
    pub ops_per_sec: f64,
    /// Reference clock, or why there is none.
    pub clock: Result<ClockStats, NoClockReason>,
    /// `ops_per_sec / mean_mhz`; Some iff `clock` is Ok and `mean_mhz > 0`.
    pub ops_per_mhz: Option<f64>,
}

/// Per-repeat points of one run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunPoints {
    /// The run.
    pub run_id: RunId,
    /// Its label.
    pub label: Option<String>,
    /// One point per repeat of the run summary, ascending.
    pub repeats: Vec<RepeatPoint>,
}

/// Everything loaded from the DB (the expensive part). Cheap to turn into a report for any params.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionInput {
    /// The one workload of all runs.
    pub workload_id: String,
    /// `req.labels` (progression order when non-empty).
    pub labels: Vec<String>,
    /// Runs in ascending id.
    pub runs: Vec<RunPoints>,
    /// Drop notes (and `NoRunsForLabel` once reported).
    pub notes: Vec<CompareNote>,
    /// Some(description) only when `allow_mixed` was set and the configurations differ.
    pub mixed: Option<String>,
}

/// Progression analysis of the selected runs.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionReport {
    /// The one workload of all runs.
    pub workload_id: String,
    /// Parameters the progression was computed with.
    pub params: RegressionParams,
    /// The analysis.
    pub progression: Progression,
    /// Every run used, ascending run id.
    pub runs: Vec<RunPoints>,
    /// Dropped runs and unmatched labels.
    pub notes: Vec<CompareNote>,
    /// Some(description) only when `allow_mixed` was set and the configurations differ.
    pub mixed: Option<String>,
}

impl RegressionInput {
    /// Pure: groups by label, builds the config series and runs the progression analysis. No I/O.
    pub fn report(&self, params: &RegressionParams) -> RegressionReport {
        let mut series: Vec<ConfigSeries> = Vec::new();
        for r in &self.runs {
            let i = match series.iter().position(|s| s.label == r.label) {
                Some(i) => i,
                None => {
                    series.push(ConfigSeries {
                        label: r.label.clone(),
                        run_ids: Vec::new(),
                        ops_per_sec: Vec::new(),
                        clock_mhz: Vec::new(),
                        ops_per_mhz: Vec::new(),
                    });
                    series.len() - 1
                }
            };
            let s = &mut series[i];
            s.run_ids.push(r.run_id);
            for p in &r.repeats {
                s.ops_per_sec.push(p.ops_per_sec);
                if let (Ok(c), Some(opm)) = (&p.clock, p.ops_per_mhz) {
                    s.clock_mhz.push(c.mean_mhz);
                    s.ops_per_mhz.push(opm);
                }
            }
        }
        let mut notes = self.notes.clone();
        if !self.labels.is_empty() {
            for l in &self.labels {
                if !series.iter().any(|s| s.label.as_deref() == Some(l.as_str())) {
                    notes.push(CompareNote::NoRunsForLabel(l.clone()));
                }
            }
            series.sort_by_key(|s| {
                s.label.as_ref().and_then(|l| self.labels.iter().position(|x| x == l)).unwrap_or(usize::MAX)
            });
        }
        RegressionReport {
            workload_id: self.workload_id.clone(),
            params: *params,
            progression: analyze_progression(&series, params),
            runs: self.runs.clone(),
            notes,
            mixed: self.mixed.clone(),
        }
    }
}

/// Core index N of an `{amd|intel}.core{N}_active_clock` channel id. Swap point (1/2) for a future
/// requested-clock channel.
fn ref_clock_channel_core(channel: &str) -> Option<u32> {
    let rest = channel.strip_prefix("amd.core").or_else(|| channel.strip_prefix("intel.core"))?;
    rest.strip_suffix("_active_clock")?.parse().ok()
}

/// One repeat as seen in the iteration rows.
struct RepeatWindow {
    start: i64,
    end: i64,
    pinned: bool,
    in_topology: bool,
    /// (start, end, core id) of every iteration pinned to a known LP.
    ivs: Vec<(i64, i64, u32)>,
}

impl RepeatWindow {
    fn new() -> Self {
        Self { start: i64::MAX, end: i64::MIN, pinned: false, in_topology: false, ivs: Vec::new() }
    }
}

/// Reference clock of one repeat. Swap point (2/2) for a future requested-clock channel.
///
/// Every telemetry tick covers the interval `(ticks[k-1], ticks[k]]`; its value is the mean of the active-clock of
/// the cores that ran an iteration during that interval (so core cycling is handled per tick). The channel measures
/// thread 0 of a core, so an SMT sibling is attributed to its core's clock (accepted caveat).
fn reference_clock(
    w: &RepeatWindow,
    ticks: &[i64],
    clocks: &HashMap<u32, BTreeMap<i64, f64>>,
) -> Result<ClockStats, NoClockReason> {
    if !w.pinned {
        return Err(NoClockReason::Unpinned);
    }
    if !w.in_topology {
        return Err(NoClockReason::NoTopology);
    }
    if clocks.is_empty() {
        return Err(NoClockReason::NoClockChannel);
    }
    // Usable ticks k: ticks[k-1] >= start && ticks[k] <= end.
    let lo = ticks.partition_point(|&t| t < w.start) + 1;
    let hi = ticks.partition_point(|&t| t <= w.end);
    if hi == 0 || lo > hi - 1 {
        return Err(NoClockReason::TooFewSamples);
    }
    let hi = hi - 1;
    let mut active: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); hi - lo + 1];
    for &(s, e, core) in &w.ivs {
        let first = ticks.partition_point(|&t| t <= s).max(lo);
        let last = ticks.partition_point(|&t| t < e).min(hi);
        if first <= last {
            for set in &mut active[first - lo..=last - lo] {
                set.insert(core);
            }
        }
    }
    let mut vals: Vec<f64> = Vec::new();
    for (j, cores) in active.iter().enumerate() {
        let t = ticks[lo + j];
        let (sum, n) = cores
            .iter()
            .filter_map(|c| clocks.get(c).and_then(|m| m.get(&t)))
            .fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
        if n > 0 {
            vals.push(sum / n as f64);
        }
    }
    if vals.len() < MIN_CLOCK_SAMPLES {
        return Err(NoClockReason::TooFewSamples);
    }
    Ok(ClockStats {
        mean_mhz: vals.iter().sum::<f64>() / vals.len() as f64,
        min_mhz: vals.iter().copied().fold(f64::INFINITY, f64::min),
        max_mhz: vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        samples: vals.len(),
    })
}

/// NVML channel suffix of the reference clock for a `gpu.*` workload: `"mem_clock"` for exactly `"gpu.vram"`,
/// `"graphics_clock"` for every other id (incl. plugin ids `gpu.<vendor>.<name>`).
pub fn gpu_clock_suffix(workload_id: &str) -> &'static str {
    if workload_id == "gpu.vram" { "mem_clock" } else { "graphics_clock" }
}

/// Human name of the reference clock for a workload id, for warnings: `"memory clock"` for `"gpu.vram"`,
/// `"graphics clock"` for other `gpu.*` ids, `"effective clock"` otherwise.
pub fn reference_clock_name(workload_id: &str) -> &'static str {
    if workload_id == "gpu.vram" {
        "memory clock"
    } else if is_gpu_workload(workload_id) {
        "graphics clock"
    } else {
        "effective clock"
    }
}

/// Reference clock of one repeat of a GPU run: the mapped NVML reference clock channel over the repeat's ticks.
/// `ch` is the channel id, or why the stressed GPU has none; `clock` holds that channel's samples by tick.
fn reference_clock_gpu(
    w: &RepeatWindow,
    ticks: &[i64],
    ch: &Result<String, NoClockReason>,
    clock: &BTreeMap<i64, f64>,
) -> Result<ClockStats, NoClockReason> {
    if let Err(e) = ch {
        return Err(*e);
    }
    if clock.is_empty() {
        return Err(NoClockReason::NoClockChannel);
    }
    // Usable ticks k: ticks[k-1] >= start && ticks[k] <= end (same window rule as `reference_clock`).
    let lo = ticks.partition_point(|&t| t < w.start) + 1;
    let hi = ticks.partition_point(|&t| t <= w.end);
    if hi == 0 || lo > hi - 1 {
        return Err(NoClockReason::TooFewSamples);
    }
    let hi = hi - 1;
    let vals: Vec<f64> = (lo..=hi).filter_map(|k| clock.get(&ticks[k]).copied()).collect();
    if vals.len() < MIN_CLOCK_SAMPLES {
        return Err(NoClockReason::TooFewSamples);
    }
    Ok(ClockStats {
        mean_mhz: vals.iter().sum::<f64>() / vals.len() as f64,
        min_mhz: vals.iter().copied().fold(f64::INFINITY, f64::min),
        max_mhz: vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        samples: vals.len(),
    })
}

/// Short text for a missing-clock reason.
pub fn reason_text(r: NoClockReason) -> &'static str {
    match r {
        NoClockReason::NoIterations => "no iterations",
        NoClockReason::Unpinned => "unpinned or recorded before LP tracking",
        NoClockReason::NoTopology => "no topology",
        NoClockReason::NoClockChannel => "no clock telemetry channel",
        NoClockReason::TooFewSamples => "too few samples",
        NoClockReason::GpuUnmapped => "GPU not matched to an NVML device",
    }
}

/// `run <id>: no reference clock in k/n repeats (<reason>)` when any repeat of the run lacks a clock.
/// The reason is that of the first repeat without a clock.
pub fn missing_clock_line(run: &RunPoints) -> Option<String> {
    let missing: Vec<NoClockReason> = run.repeats.iter().filter_map(|p| p.clock.err()).collect();
    let first = missing.first()?;
    Some(format!(
        "run {}: no reference clock in {}/{} repeats ({})",
        run.run_id,
        missing.len(),
        run.repeats.len(),
        reason_text(*first)
    ))
}

/// Verdict text shared by the CLI and the GUI.
pub fn verdict_text(c: &ConfigVerdict) -> String {
    match c.verdict {
        Verdict::Baseline => "baseline".into(),
        Verdict::InsufficientData => "insufficient data".into(),
        Verdict::Improved => "improved".into(),
        Verdict::NoSignificantChange => "no significant change".into(),
        Verdict::EfficiencyDrop => match c.ops_per_mhz_vs_peak {
            Some(w) if w.diff_pct.is_finite() => format!("efficiency drop (ops/MHz {:+.1} %)", w.diff_pct),
            _ => "efficiency drop".into(),
        },
        Verdict::Regression(RegressionKind::SameClock) => "REGRESSION (clock held or rose)".into(),
        Verdict::Regression(RegressionKind::ClockDrop) => "regression (clock dropped)".into(),
        Verdict::Regression(RegressionKind::ClockUnknown) => "regression (clock unknown)".into(),
    }
}

/// Column headers of the progression table (shared by the CLI and the GUI).
pub const COLUMNS: [&str; 8] = [
    "Config",
    "n",
    "ops/s mean ± CI95",
    "clock MHz mean (min–max) [k/n repeats]",
    "ops/MHz mean",
    "Δ ops/s vs peak %",
    "Δ clock %",
    "verdict",
];

/// Hint shown when a config has fewer than two repeats.
pub const FEW_REPEATS_HINT: &str =
    "hint: each config needs >= 2 repeats in total (bench mode defaults to 3; stress runs have 1) — add runs or --repeats";

/// True when any config lacks the >= 2 repeats the analysis needs.
pub fn needs_more_repeats(r: &RegressionReport) -> bool {
    r.progression.configs.iter().any(|c| c.ops.is_none_or(|o| o.n < 2))
}

/// Label or `(unlabelled)`.
pub fn label_text(l: &Option<String>) -> &str {
    l.as_deref().unwrap_or("(unlabelled)")
}

fn opt_fmt(v: Option<f64>, f: impl Fn(f64) -> String) -> String {
    v.filter(|x| x.is_finite()).map_or_else(|| "—".into(), f)
}

/// The cells of one table row after the label, in [`COLUMNS`] order (7 cells).
pub fn row_cells(c: &ConfigVerdict) -> Vec<String> {
    let n = c.ops.map_or(0, |o| o.n).to_string();
    let ops = match c.ops {
        Some(o) if o.n >= 2 && o.mean != 0.0 => format!("{:.4e} ±{:.1}%", o.mean, o.ci95_half / o.mean.abs() * 100.0),
        Some(o) => format!("{:.4e}", o.mean),
        None => "—".into(),
    };
    let (k, total) = c.clock_coverage;
    let clock = match c.clock {
        Some(s) => format!("{:.0} ({:.0}–{:.0}) [{k}/{total}]", s.mean, s.min, s.max),
        None => format!("— [{k}/{total}]"),
    };
    vec![
        n,
        ops,
        clock,
        opt_fmt(c.ops_per_mhz.map(|s| s.mean), |v| format!("{v:.4e}")),
        opt_fmt(c.vs_peak.map(|w| w.diff_pct), |v| format!("{v:+.2}")),
        opt_fmt(c.clock_delta_pct, |v| format!("{v:+.2}")),
        verdict_text(c),
    ]
}

/// The one-line summary under the table.
pub fn summary_line(r: &RegressionReport) -> String {
    let p = &r.progression;
    match (p.first_regression, p.peak_before_regression) {
        (Some(f), Some(pk)) => {
            let (peak, first) = (&p.configs[pk], &p.configs[f]);
            let ops = peak.ops.map_or_else(|| "—".to_string(), |o| format!("{:.4e}", o.mean));
            let mhz = opt_fmt(peak.clock.map(|c| c.mean), |v| format!("{v:.0}"));
            format!(
                "Peak before regression: {} ({ops} @ {mhz} MHz); first regression: {} — {}",
                label_text(&peak.label),
                label_text(&first.label),
                verdict_text(first)
            )
        }
        _ => match p.overall_peak {
            Some(i) => format!("No regression detected; peak: {}", label_text(&p.configs[i].label)),
            None => "No regression detected; no config has >= 2 repeats".into(),
        },
    }
}

impl NoClockReason {
    /// Stable snake_case key for JSON output.
    pub fn key(self) -> &'static str {
        match self {
            Self::NoIterations => "no_iterations",
            Self::Unpinned => "unpinned",
            Self::NoTopology => "no_topology",
            Self::NoClockChannel => "no_clock_channel",
            Self::TooFewSamples => "too_few_samples",
            Self::GpuUnmapped => "gpu_unmapped",
        }
    }
}

impl Store {
    /// Per-repeat ops/s and reference clock of one run (empty for an unfinished run).
    pub fn repeat_points(&self, id: RunId) -> Result<RunPoints, StoreError> {
        let detail = self.get_run(id)?;
        let label = detail.row.label.clone();
        let mut points = RunPoints { run_id: id, label, repeats: Vec::new() };
        let Some(summary) = self.summary(id)? else { return Ok(points) };
        if summary.repeats.is_empty() {
            return Ok(points);
        }
        // LP -> core id; every LP of a core (SMT siblings included) maps to it.
        let lp_core = crate::core_map::lp_core_map(crate::core_map::parse_system(detail.system_json.as_deref())?.as_ref());
        let gpu = is_gpu_workload(&detail.row.workload_id);
        let gpu_ch: Result<String, NoClockReason> = stressed_gpu_json(detail.devices_json.as_deref())
            .and_then(|g| g.telemetry_prefix)
            .map(|p| format!("{p}{}", gpu_clock_suffix(&detail.row.workload_id)))
            .ok_or(NoClockReason::GpuUnmapped);
        let mut ticks: Vec<i64> = Vec::new();
        let mut clocks: HashMap<u32, BTreeMap<i64, f64>> = HashMap::new();
        let mut gpu_clock: BTreeMap<i64, f64> = BTreeMap::new();
        self.for_each_telemetry::<StoreError>(id, |r| {
            if ticks.last() != Some(&r.t_ns) {
                ticks.push(r.t_ns);
            }
            if gpu {
                if gpu_ch.as_ref().is_ok_and(|c| *c == r.channel) && r.value.is_finite() {
                    gpu_clock.insert(r.t_ns, r.value);
                }
            } else if let Some(n) = ref_clock_channel_core(&r.channel)
                && r.value.is_finite()
            {
                clocks.entry(n).or_default().insert(r.t_ns, r.value);
            }
            Ok(())
        })?;
        let clock_for = |w: &RepeatWindow| {
            if gpu { reference_clock_gpu(w, &ticks, &gpu_ch, &gpu_clock) } else { reference_clock(w, &ticks, &clocks) }
        };
        let mut clock_of: HashMap<i64, Result<ClockStats, NoClockReason>> = HashMap::new();
        let mut cur: Option<(i64, RepeatWindow)> = None;
        self.for_each_iteration::<StoreError>(id, |it| {
            if cur.as_ref().is_some_and(|(r, _)| *r != it.repeat)
                && let Some((r, w)) = cur.take()
            {
                clock_of.insert(r, clock_for(&w));
            }
            let (_, w) = cur.get_or_insert_with(|| (it.repeat, RepeatWindow::new()));
            let end = it.t_start_ns.saturating_add(it.duration_ns.max(0));
            w.start = w.start.min(it.t_start_ns);
            w.end = w.end.max(end);
            if let (Some(g), Some(n)) = (it.lp_group, it.lp_number) {
                w.pinned = true;
                let core = u16::try_from(g).ok().zip(u8::try_from(n).ok()).and_then(|k| lp_core.get(&k).copied());
                if let Some(core) = core {
                    w.in_topology = true;
                    w.ivs.push((it.t_start_ns, end, core));
                }
            }
            Ok(())
        })?;
        if let Some((r, w)) = cur.take() {
            clock_of.insert(r, clock_for(&w));
        }
        for rs in &summary.repeats {
            let clock = clock_of.remove(&i64::from(rs.repeat)).unwrap_or(Err(NoClockReason::NoIterations));
            let ops_per_mhz = match &clock {
                Ok(c) if c.mean_mhz > 0.0 => Some(rs.ops_per_sec / c.mean_mhz),
                _ => None,
            };
            points.repeats.push(RepeatPoint { repeat: rs.repeat, ops_per_sec: rs.ops_per_sec, clock, ops_per_mhz });
        }
        points.repeats.sort_by_key(|p| p.repeat);
        Ok(points)
    }

    /// Selects runs like [`Store::compare`] (`req.baseline` is ignored) and loads their per-repeat points.
    pub fn regression_input(&self, req: &CompareRequest) -> Result<RegressionInput, CompareError> {
        let Loaded { rows, mut notes, workload_id, mixed } = self.load_rows(req)?;
        let mut runs = Vec::with_capacity(rows.len());
        for r in &rows {
            runs.push(self.repeat_points(r.id).map_err(|e| CompareError { error: e, notes: notes.clone() })?);
        }
        let ids: Vec<RunId> = runs.iter().map(|r| r.run_id).collect();
        if let Ok(Some(c)) = self.link_change(&ids) {
            notes.push(CompareNote::LinkChanged(c));
        }
        Ok(RegressionInput { workload_id, labels: req.labels.clone(), runs, notes, mixed })
    }

    /// `regression_input(req)?.report(params)`. Config order is `req.labels` if non-empty, else ascending by each
    /// label's smallest run id.
    pub fn regression(&self, req: &CompareRequest, params: &RegressionParams) -> Result<RegressionReport, CompareError> {
        Ok(self.regression_input(req)?.report(params))
    }
}
