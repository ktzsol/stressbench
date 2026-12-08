//! Clock-normalised regression detection: per-repeat reference clock extraction from stored telemetry and the
//! progression report over labelled configurations. Shared by the CLI `regress` command and the GUI Compare view.
//!
//! The reference clock is `{amd|intel}.core{N}_active_clock` of the cores the workload actually ran on. ALL knowledge
//! of which channel is "the clock" lives in [`ref_clock_channel_core`] and [`reference_clock`]; they are the swap point
//! for a future requested-clock (CPPC) channel. GPU runs (`gpu.*` workloads) bypass both: their reference clock is the
//! stressed GPU's NVML clock chosen by [`gpu_clock_suffix`] (`mem_clock` for gpu.vram, `graphics_clock` otherwise),
//! found via the run's `devices_json` ([`reference_clock_gpu`]).

use crate::compare::{CompareError, CompareNote, CompareRequest, Loaded};
use crate::core_map::{CoreMap, CoreMapScan};
use crate::{
    RepeatClock, RoleClocks, RunDetail, RunId, ScanIter, Store, StoreError, TelemetryRow, is_gpu_workload, roles_of_json,
    stressed_gpu_json,
};
use crate::score::{RunScore, pooled_caveats, pooled_score, score_cell};
use analysis::units::fmt_rate;
use analysis::{ConfigSeries, ConfigVerdict, Progression, RegressionKind, RegressionParams, Verdict, analyze_progression};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Minimum number of usable clock samples inside a repeat window.
pub const MIN_CLOCK_SAMPLES: usize = 2;

/// Why a repeat has no reference clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
    /// A composite (sys.*) run: its workers run different sub-workloads, so one reference clock is not meaningful.
    MixedWorkload,
}

/// Reference clock of one repeat.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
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
    /// First non-None `RunRow.ops_unit` of the runs, else "ops".
    pub ops_unit: String,
    /// Score of every run in `runs` (same run ids), for the per-config pooled score.
    pub run_scores: Vec<(RunId, RunScore)>,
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
    /// First non-None `RunRow.ops_unit` of the runs, else "ops".
    pub ops_unit: String,
    /// `pooled_score` per progression config, same order and length as `progression.configs`.
    pub config_scores: Vec<Option<f64>>,
    /// `pooled_caveats` per progression config, same order and length as `config_scores`; empty where the score is
    /// None.
    pub config_score_caveats: Vec<Vec<String>>,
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
        let progression = analyze_progression(&series, params);
        let (config_scores, config_score_caveats): (Vec<_>, Vec<_>) = progression
            .configs
            .iter()
            .map(|c| {
                let scores: Vec<&RunScore> = c
                    .run_ids
                    .iter()
                    .filter_map(|id| self.run_scores.iter().find(|(rid, _)| rid == id).map(|(_, s)| s))
                    .collect();
                if scores.len() != c.run_ids.len() {
                    return (None, Vec::new());
                }
                match pooled_score(scores.iter().copied()) {
                    Some(v) => (Some(v), pooled_caveats(scores)),
                    None => (None, Vec::new()),
                }
            })
            .unzip();
        RegressionReport {
            workload_id: self.workload_id.clone(),
            params: *params,
            progression,
            runs: self.runs.clone(),
            notes,
            mixed: self.mixed.clone(),
            ops_unit: self.ops_unit.clone(),
            config_scores,
            config_score_caveats,
        }
    }
}

/// Core index N of an `{amd|intel}.core{N}_active_clock` channel id. Swap point (1/2) for a future
/// requested-clock channel.
// Changing this output? Bump DERIVED_VERSION (lib.rs).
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
}

impl RepeatWindow {
    fn new() -> Self {
        Self { start: i64::MAX, end: i64::MIN, pinned: false, in_topology: false }
    }
}

/// Per-tick set of active cores for ONE repeat, as a dense bitset.
/// Bit b of tick k set <=> core `core_ids[b]` ran an iteration overlapping `(ticks[k-1], ticks[k]]`.
struct TickMask {
    /// Sorted, deduplicated values of `lp_core` (bit order == ascending core id).
    core_ids: Vec<u32>,
    words: usize,
    /// `ticks.len() * words`, all zero between repeats.
    bits: Vec<u64>,
    /// Inclusive tick range marked since the last clear (only that range is cleared).
    touched: Option<(usize, usize)>,
}

impl TickMask {
    fn new(core_ids: Vec<u32>, n_ticks: usize) -> Self {
        let words = core_ids.len().div_ceil(64).max(1);
        Self { core_ids, words, bits: vec![0; n_ticks * words], touched: None }
    }

    /// Marks `core` active on every tick whose interval overlaps the iteration `[s, e]`.
    ///
    /// No clamp to the repeat's usable tick range here: it is only known at repeat end, and the evaluation reads only
    /// ticks inside it. `[first, last] ∩ [lo, hi]` equals the former per-iteration `[first.max(lo), last.min(hi)]`.
    fn mark(&mut self, ticks: &[i64], s: i64, e: i64, core: u32) {
        if ticks.is_empty() {
            return;
        }
        let first = ticks.partition_point(|&t| t <= s);
        let last = ticks.partition_point(|&t| t < e).min(ticks.len() - 1);
        if first > last {
            return;
        }
        let Ok(b) = self.core_ids.binary_search(&core) else { return };
        let (word, bit) = (b / 64, 1u64 << (b % 64));
        for k in first..=last {
            self.bits[k * self.words + word] |= bit;
        }
        self.touched = Some(self.touched.map_or((first, last), |(f, l)| (f.min(first), l.max(last))));
    }

    fn clear(&mut self) {
        if let Some((f, l)) = self.touched.take() {
            self.bits[f * self.words..(l + 1) * self.words].fill(0);
        }
    }
}

/// Dense per-core active-clock series indexed by tick index; `f64::NAN` = no finite sample at that tick.
#[derive(Default)]
struct CoreClocks {
    any: bool,
    by_core: HashMap<u32, Vec<f64>>,
}

impl CoreClocks {
    /// `value` must be finite. Later samples at the same tick overwrite earlier ones.
    fn ingest(&mut self, tick_idx: usize, core: u32, value: f64) {
        self.any = true;
        let v = self.by_core.entry(core).or_default();
        if v.len() <= tick_idx {
            v.resize(tick_idx + 1, f64::NAN);
        }
        v[tick_idx] = value;
    }
}

/// Reference clock of one repeat. Swap point (2/2) for a future requested-clock channel.
///
/// Every telemetry tick covers the interval `(ticks[k-1], ticks[k]]`; its value is the mean of the active-clock of
/// the cores that ran an iteration during that interval (so core cycling is handled per tick). The channel measures
/// thread 0 of a core, so an SMT sibling is attributed to its core's clock (accepted caveat).
// Changing this output? Bump DERIVED_VERSION (lib.rs).
fn reference_clock(
    w: &RepeatWindow,
    ticks: &[i64],
    mask: &TickMask,
    clocks: &CoreClocks,
) -> Result<ClockStats, NoClockReason> {
    if !w.pinned {
        return Err(NoClockReason::Unpinned);
    }
    if !w.in_topology {
        return Err(NoClockReason::NoTopology);
    }
    if !clocks.any {
        return Err(NoClockReason::NoClockChannel);
    }
    // Usable ticks k: ticks[k-1] >= start && ticks[k] <= end.
    let lo = ticks.partition_point(|&t| t < w.start) + 1;
    let hi = ticks.partition_point(|&t| t <= w.end);
    if hi == 0 || lo > hi - 1 {
        return Err(NoClockReason::TooFewSamples);
    }
    let hi = hi - 1;
    let mut vals: Vec<f64> = Vec::new();
    for k in lo..=hi {
        let (mut sum, mut n) = (0.0, 0usize);
        // Words low to high, lowest bit first: ascending core id, the order the sums are folded in.
        for (wi, &word) in mask.bits[k * mask.words..(k + 1) * mask.words].iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                let b = wi * 64 + rest.trailing_zeros() as usize;
                rest &= rest - 1;
                let v = clocks.by_core.get(&mask.core_ids[b]).and_then(|c| c.get(k)).copied().unwrap_or(f64::NAN);
                if !v.is_nan() {
                    sum += v;
                    n += 1;
                }
            }
        }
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

/// The per-repeat streaming loop of [`Store::repeat_points`]: folds iteration rows (in `for_each_iteration` order)
/// into per-repeat windows and evaluates each repeat's reference clock as soon as the next repeat starts.
struct RepeatClockAcc<'a> {
    ticks: &'a [i64],
    clocks: &'a CoreClocks,
    gpu: bool,
    gpu_ch: &'a Result<String, NoClockReason>,
    gpu_clock: &'a BTreeMap<i64, f64>,
    mask: TickMask,
    cur: Option<(i64, RepeatWindow)>,
    clock_of: HashMap<i64, Result<ClockStats, NoClockReason>>,
}

impl<'a> RepeatClockAcc<'a> {
    fn new(
        ticks: &'a [i64],
        clocks: &'a CoreClocks,
        gpu: bool,
        gpu_ch: &'a Result<String, NoClockReason>,
        gpu_clock: &'a BTreeMap<i64, f64>,
        core_ids: Vec<u32>,
    ) -> Self {
        let mask = TickMask::new(core_ids, ticks.len());
        Self { ticks, clocks, gpu, gpu_ch, gpu_clock, mask, cur: None, clock_of: HashMap::new() }
    }

    fn flush(&mut self) {
        if let Some((r, w)) = self.cur.take() {
            let clock = if self.gpu {
                reference_clock_gpu(&w, self.ticks, self.gpu_ch, self.gpu_clock)
            } else {
                reference_clock(&w, self.ticks, &self.mask, self.clocks)
            };
            self.clock_of.insert(r, clock);
            self.mask.clear();
        }
    }

    /// One iteration row. `lp` = Some(core-or-None) when the row is pinned (Some(None) = pinned but LP not in the
    /// topology), None when unpinned.
    fn push(&mut self, repeat: i64, t_start_ns: i64, end_ns: i64, lp: Option<Option<u32>>) {
        if self.cur.as_ref().is_some_and(|(r, _)| *r != repeat) {
            self.flush();
        }
        let (_, w) = self.cur.get_or_insert_with(|| (repeat, RepeatWindow::new()));
        w.start = w.start.min(t_start_ns);
        w.end = w.end.max(end_ns);
        if let Some(core) = lp {
            w.pinned = true;
            if let Some(core) = core {
                w.in_topology = true;
                if !self.gpu {
                    self.mask.mark(self.ticks, t_start_ns, end_ns, core);
                }
            }
        }
    }

    fn finish(mut self) -> HashMap<i64, Result<ClockStats, NoClockReason>> {
        self.flush();
        self.clock_of
    }
}

/// Telemetry-side state of the repeat-clock scan: the setup and per-tick ingest of [`Store::scan_derived`].
struct RepeatClockScan {
    // LP -> core id; every LP of a core (SMT siblings included) maps to it.
    lp_core: HashMap<(u16, u8), u32>,
    gpu: bool,
    gpu_ch: Result<String, NoClockReason>,
    ticks: Vec<i64>,
    clocks: CoreClocks,
    gpu_clock: BTreeMap<i64, f64>,
}

impl RepeatClockScan {
    /// `workload_id` = the run's workload, or the sub-workload id of one role of a composite run.
    fn new(detail: &RunDetail, workload_id: &str) -> Result<Self, StoreError> {
        let lp_core = crate::core_map::lp_core_map(crate::core_map::parse_system(detail.system_json.as_deref())?.as_ref());
        let gpu = is_gpu_workload(workload_id);
        let gpu_ch: Result<String, NoClockReason> = stressed_gpu_json(detail.devices_json.as_deref())
            .and_then(|g| g.telemetry_prefix)
            .map(|p| format!("{p}{}", gpu_clock_suffix(workload_id)))
            .ok_or(NoClockReason::GpuUnmapped);
        Ok(Self { lp_core, gpu, gpu_ch, ticks: Vec::new(), clocks: CoreClocks::default(), gpu_clock: BTreeMap::new() })
    }

    fn on_telemetry(&mut self, r: &TelemetryRow) {
        if self.ticks.last() != Some(&r.t_ns) {
            self.ticks.push(r.t_ns);
        }
        if self.gpu {
            if self.gpu_ch.as_ref().is_ok_and(|c| *c == r.channel) && r.value.is_finite() {
                self.gpu_clock.insert(r.t_ns, r.value);
            }
        } else if let Some(n) = ref_clock_channel_core(&r.channel)
            && r.value.is_finite()
        {
            self.clocks.ingest(self.ticks.len() - 1, n, r.value);
        }
    }

    fn acc(&self) -> RepeatClockAcc<'_> {
        let mut core_ids: Vec<u32> = self.lp_core.values().copied().collect();
        core_ids.sort_unstable();
        core_ids.dedup();
        RepeatClockAcc::new(&self.ticks, &self.clocks, self.gpu, &self.gpu_ch, &self.gpu_clock, core_ids)
    }

    fn lp_of(&self, it: &ScanIter) -> Option<Option<u32>> {
        match (it.lp_group, it.lp_number) {
            (Some(g), Some(n)) => {
                Some(u16::try_from(g).ok().zip(u8::try_from(n).ok()).and_then(|k| self.lp_core.get(&k).copied()))
            }
            _ => None,
        }
    }
}

/// NVML channel suffix of the reference clock for a `gpu.*` workload: `"mem_clock"` for exactly `"gpu.vram"`,
/// `"graphics_clock"` for every other id (incl. plugin ids `gpu.<vendor>.<name>`).
// Changing this output? Bump DERIVED_VERSION (lib.rs).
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
        NoClockReason::MixedWorkload => "not applicable (mixed workload)",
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
pub const COLUMNS: [&str; 9] = [
    "Config",
    "n",
    "score",
    "throughput mean ± CI95",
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

/// The cells of the table row of config `i` after the label, in [`COLUMNS`] order (8 cells).
pub fn row_cells(r: &RegressionReport, i: usize) -> Vec<String> {
    let c = &r.progression.configs[i];
    let unit = r.ops_unit.as_str();
    let n = c.ops.map_or(0, |o| o.n).to_string();
    let caveats = r.config_score_caveats.get(i).map_or(&[][..], Vec::as_slice);
    let score = r.config_scores.get(i).copied().flatten().map_or_else(|| "—".to_string(), |v| score_cell(v, caveats));
    let ops = match c.ops {
        Some(o) if o.n >= 2 && o.mean != 0.0 => {
            format!("{} ±{:.1}%", fmt_rate(o.mean, unit), o.ci95_half / o.mean.abs() * 100.0)
        }
        Some(o) => fmt_rate(o.mean, unit),
        None => "—".into(),
    };
    let (k, total) = c.clock_coverage;
    let clock = match c.clock {
        Some(s) => format!("{:.0} ({:.0}–{:.0}) [{k}/{total}]", s.mean, s.min, s.max),
        None => format!("— [{k}/{total}]"),
    };
    vec![
        n,
        score,
        ops,
        clock,
        opt_fmt(c.ops_per_mhz.map(|s| s.mean), |v| format!("{}/MHz", fmt_rate(v, unit))),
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
            let ops = peak.ops.map_or_else(|| "—".to_string(), |o| fmt_rate(o.mean, &r.ops_unit));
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
            Self::MixedWorkload => "mixed_workload",
        }
    }
}

/// MixedWorkload for every repeat of `summary`.
fn mixed_clocks_of(summary: &engine::RunSummary) -> Vec<RepeatClock> {
    summary
        .repeats
        .iter()
        .map(|rs| RepeatClock { repeat: rs.repeat, clock: Err(NoClockReason::MixedWorkload) })
        .collect()
}

/// Output of one `scan_derived` pass.
pub(crate) struct DerivedScan {
    pub repeat_clocks: Vec<RepeatClock>,
    pub core_map: Option<CoreMap>,
    /// Some for a composite run with summary repeats and roles (possibly empty: no cpu./gpu. role); else None.
    pub role_clocks: Option<Vec<RoleClocks>>,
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
        let persisted = crate::parse_derived(detail.derived_json.as_deref()).map(|d| d.repeat_clocks).filter(|rc| {
            // Exactly one entry for every summary repeat; a missing or duplicate repeat makes it invalid.
            rc.len() == summary.repeats.len()
                && summary.repeats.iter().all(|rs| rc.iter().filter(|c| c.repeat == rs.repeat).count() == 1)
        });
        let clocks = match persisted {
            Some(rc) => rc,
            None => self.scan_repeat_clocks(id, &detail, &summary)?,
        };
        for rs in &summary.repeats {
            let clock = clocks.iter().find(|c| c.repeat == rs.repeat).map_or(Err(NoClockReason::NoIterations), |c| c.clock);
            let ops_per_mhz = match &clock {
                Ok(c) if c.mean_mhz > 0.0 => Some(rs.ops_per_sec / c.mean_mhz),
                _ => None,
            };
            points.repeats.push(RepeatPoint { repeat: rs.repeat, ops_per_sec: rs.ops_per_sec, clock, ops_per_mhz });
        }
        points.repeats.sort_by_key(|p| p.repeat);
        Ok(points)
    }

    /// Reference clock of every repeat of `summary`, in summary order, by scanning telemetry and iterations.
    /// A composite (sys.*) run answers MixedWorkload for every repeat without a scan: its per-role clocks live in
    /// [`RoleClocks`].
    // Changing this output? Bump DERIVED_VERSION (lib.rs).
    pub(crate) fn scan_repeat_clocks(
        &self,
        id: RunId,
        detail: &RunDetail,
        summary: &engine::RunSummary,
    ) -> Result<Vec<RepeatClock>, StoreError> {
        if summary.repeats.is_empty() {
            return Ok(Vec::new());
        }
        if detail.row.workload_id.starts_with("sys.") {
            return Ok(mixed_clocks_of(summary));
        }
        Ok(self.scan_derived(id, detail, Some(summary), false)?.repeat_clocks)
    }

    /// One telemetry pass and one iteration pass feeding the derived analyses. `summary` = Some(s) with non-empty
    /// `s.repeats` enables the repeat clocks (else the Vec is empty) and, for a composite run with roles, the per-role
    /// clocks; `want_core_map` = false skips the core map.
    // Changing this output? Bump DERIVED_VERSION (lib.rs).
    pub(crate) fn scan_derived(
        &self,
        id: RunId,
        detail: &RunDetail,
        summary: Option<&engine::RunSummary>,
        want_core_map: bool,
    ) -> Result<DerivedScan, StoreError> {
        // A composite run has no meaningful run-total reference clock: every repeat gets MixedWorkload and no
        // total scan is built. Its clock-applicable roles (cpu.* / gpu.* sub-workloads) get their own scans.
        let mixed = detail.row.workload_id.starts_with("sys.");
        let mixed_clocks: Vec<RepeatClock> = match summary {
            Some(s) if mixed => mixed_clocks_of(s),
            _ => Vec::new(),
        };
        let with_repeats = summary.is_some_and(|s| !s.repeats.is_empty());
        let mut rc = match summary {
            Some(s) if !s.repeats.is_empty() && !mixed => Some(RepeatClockScan::new(detail, &detail.row.workload_id)?),
            _ => None,
        };
        let roles = if mixed && with_repeats { roles_of_json(detail.devices_json.as_deref()) } else { None };
        let mut role_scans: Vec<(String, std::ops::Range<i64>, RepeatClockScan)> = Vec::new();
        for r in roles.iter().flatten().filter(|r| r.workload.starts_with("cpu.") || r.workload.starts_with("gpu.")) {
            let first = i64::from(r.first_worker);
            role_scans.push((r.role.clone(), first..first + i64::from(r.workers), RepeatClockScan::new(detail, &r.workload)?));
        }
        let mut cm = if want_core_map { CoreMapScan::new(id, detail)? } else { None };
        if rc.is_none() && cm.is_none() && role_scans.is_empty() {
            return Ok(DerivedScan {
                repeat_clocks: mixed_clocks,
                core_map: None,
                role_clocks: roles.map(|_| Vec::new()),
            });
        }
        self.for_each_telemetry::<StoreError>(id, |r| {
            if let Some(s) = rc.as_mut() {
                s.on_telemetry(&r);
            }
            for (_, _, s) in &mut role_scans {
                s.on_telemetry(&r);
            }
            if let Some(c) = cm.as_mut() {
                c.on_telemetry(&r);
            }
            Ok(())
        })?;
        if let Some(c) = cm.as_mut() {
            c.begin_iterations();
        }
        let mut acc = rc.as_ref().map(|s| s.acc());
        let mut role_accs: Vec<RepeatClockAcc> = role_scans.iter().map(|(_, _, s)| s.acc()).collect();
        self.for_each_iteration_scan::<StoreError>(id, |it| {
            let end = it.t_start_ns.saturating_add(it.duration_ns.max(0));
            if let (Some(s), Some(a)) = (rc.as_ref(), acc.as_mut()) {
                a.push(it.repeat, it.t_start_ns, end, s.lp_of(it));
            }
            for (i, (_, workers, s)) in role_scans.iter().enumerate() {
                if workers.contains(&it.worker) {
                    role_accs[i].push(it.repeat, it.t_start_ns, end, s.lp_of(it));
                }
            }
            if let Some(c) = cm.as_mut() {
                c.on_iteration(it);
            }
            Ok(())
        })?;
        let clocks_of = |mut clock_of: HashMap<i64, Result<ClockStats, NoClockReason>>, s: &engine::RunSummary| {
            s.repeats
                .iter()
                .map(|rs| RepeatClock {
                    repeat: rs.repeat,
                    clock: clock_of.remove(&i64::from(rs.repeat)).unwrap_or(Err(NoClockReason::NoIterations)),
                })
                .collect::<Vec<_>>()
        };
        let repeat_clocks = match (acc, summary) {
            (Some(a), Some(s)) => clocks_of(a.finish(), s),
            _ => mixed_clocks,
        };
        let role_clocks = match (roles, summary) {
            (Some(_), Some(s)) => Some(
                role_scans
                    .iter()
                    .zip(role_accs)
                    .map(|((role, _, _), a)| RoleClocks { role: role.clone(), repeat_clocks: clocks_of(a.finish(), s) })
                    .collect(),
            ),
            _ => None,
        };
        let core_map = match cm {
            Some(c) => c.finish(self)?,
            None => None,
        };
        Ok(DerivedScan { repeat_clocks, core_map, role_clocks })
    }

    /// Selects runs like [`Store::compare`] (`req.baseline` is ignored) and loads their per-repeat points.
    pub fn regression_input(&self, req: &CompareRequest) -> Result<RegressionInput, CompareError> {
        let Loaded { rows, mut notes, workload_id, mixed } = self.load_rows(req)?;
        let ops_unit = crate::compare::first_ops_unit(&rows);
        let run_scores: Vec<(RunId, RunScore)> = rows.iter().map(|r| (r.id, r.score.clone())).collect();
        let mut runs = Vec::with_capacity(rows.len());
        for r in &rows {
            runs.push(self.repeat_points(r.id).map_err(|e| CompareError { error: e, notes: notes.clone() })?);
        }
        let ids: Vec<RunId> = runs.iter().map(|r| r.run_id).collect();
        if let Ok(Some(c)) = self.link_change(&ids) {
            notes.push(CompareNote::LinkChanged(c));
        }
        Ok(RegressionInput { workload_id, labels: req.labels.clone(), runs, notes, mixed, ops_unit, run_scores })
    }

    /// `regression_input(req)?.report(params)`. Config order is `req.labels` if non-empty, else ascending by each
    /// label's smallest run id.
    pub fn regression(&self, req: &CompareRequest, params: &RegressionParams) -> Result<RegressionReport, CompareError> {
        Ok(self.regression_input(req)?.report(params))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    // ---- Oracle: the pre-M10a1 algorithm, pasted verbatim (ivs buffer, BTreeSet per tick, BTreeMap clocks). ----
    struct OldWindow {
        start: i64,
        end: i64,
        pinned: bool,
        in_topology: bool,
        ivs: Vec<(i64, i64, u32)>,
    }

    impl OldWindow {
        fn new() -> Self {
            Self { start: i64::MAX, end: i64::MIN, pinned: false, in_topology: false, ivs: Vec::new() }
        }
    }

    fn old_reference_clock(
        w: &OldWindow,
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

    struct Row {
        repeat: i64,
        start: i64,
        end: i64,
        lp: Option<Option<u32>>,
    }

    fn old_points(
        rows: &[Row],
        ticks: &[i64],
        clocks: &HashMap<u32, BTreeMap<i64, f64>>,
    ) -> HashMap<i64, Result<ClockStats, NoClockReason>> {
        let mut clock_of = HashMap::new();
        let mut cur: Option<(i64, OldWindow)> = None;
        for it in rows {
            if cur.as_ref().is_some_and(|(r, _)| *r != it.repeat)
                && let Some((r, w)) = cur.take()
            {
                clock_of.insert(r, old_reference_clock(&w, ticks, clocks));
            }
            let (_, w) = cur.get_or_insert_with(|| (it.repeat, OldWindow::new()));
            w.start = w.start.min(it.start);
            w.end = w.end.max(it.end);
            if let Some(core) = it.lp {
                w.pinned = true;
                if let Some(core) = core {
                    w.in_topology = true;
                    w.ivs.push((it.start, it.end, core));
                }
            }
        }
        if let Some((r, w)) = cur.take() {
            clock_of.insert(r, old_reference_clock(&w, ticks, clocks));
        }
        clock_of
    }

    /// Deterministic LCG (no dependencies).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }

        fn chance(&mut self, pct: u64) -> bool {
            self.below(100) < pct
        }
    }

    fn same(a: &Result<ClockStats, NoClockReason>, b: &Result<ClockStats, NoClockReason>) -> bool {
        match (a, b) {
            (Ok(x), Ok(y)) => {
                x.mean_mhz.to_bits() == y.mean_mhz.to_bits()
                    && x.min_mhz.to_bits() == y.min_mhz.to_bits()
                    && x.max_mhz.to_bits() == y.max_mhz.to_bits()
                    && x.samples == y.samples
            }
            (Err(x), Err(y)) => x == y,
            _ => false,
        }
    }

    /// Returns the number of repeats that produced a clock (to prove the cases are not all error paths).
    fn run_case(rng: &mut Rng, case: usize) -> usize {
        // Core id pool: sparse ids, or > 64 distinct cores (2 and 3 words).
        let pool: Vec<u32> = match case % 5 {
            0 => vec![0, 3, 63, 64, 130],
            1 => (0..70).map(|i| i * 2 + 1).collect(),
            2 => (0..130).map(|i| i * 3).collect(),
            3 => vec![5],
            _ => vec![0, 1, 2, 3],
        };
        let n_ticks = if rng.chance(5) { 0 } else { 2 + rng.below(60) as usize };
        let mut ticks: Vec<i64> = Vec::new();
        let mut t = rng.below(50) as i64;
        for _ in 0..n_ticks {
            ticks.push(t);
            t += if rng.chance(15) { 40 + rng.below(100) as i64 } else { 10 };
        }
        // Clocks: some cores without a channel, missing ticks, rare duplicate ingests at the same tick.
        let no_clock_run = rng.chance(5);
        let mut new_clocks = CoreClocks::default();
        let mut old_clocks: HashMap<u32, BTreeMap<i64, f64>> = HashMap::new();
        if !no_clock_run {
            for &c in &pool {
                if rng.chance(25) {
                    continue;
                }
                for (k, &tk) in ticks.iter().enumerate() {
                    if rng.chance(20) {
                        continue;
                    }
                    if rng.chance(10) {
                        new_clocks.ingest(k, c, 1.0);
                        old_clocks.entry(c).or_default().insert(tk, 1.0);
                    }
                    let v = 3000.0 + rng.below(2_000_000) as f64 / 997.0 + c as f64 * 0.37;
                    new_clocks.ingest(k, c, v);
                    old_clocks.entry(c).or_default().insert(tk, v);
                }
            }
        }
        // Iterations: 1-3 adjacent repeats; per repeat several workers, each running back-to-back iterations.
        let mut rows: Vec<Row> = Vec::new();
        let mut base = ticks.first().copied().unwrap_or(0) - rng.below(15) as i64;
        let mode = rng.below(10); // 0: all unpinned, 1: all pinned outside topology, else pinned
        for repeat in 0..=rng.below(3) as i64 {
            let len = 20 + rng.below(250) as i64;
            let end_of_repeat = base + len;
            for _worker in 0..1 + rng.below(4) {
                let mut at = base;
                while at < end_of_repeat {
                    let mut start = at;
                    if rng.chance(30) && !ticks.is_empty() {
                        // start exactly on a tick
                        let k = ticks.partition_point(|&x| x < at);
                        if let Some(&tk) = ticks.get(k).filter(|&&tk| tk < end_of_repeat) {
                            start = tk;
                        }
                    }
                    let dur = if rng.chance(15) { 0 } else { 1 + rng.below(35) as i64 };
                    let end = if rng.chance(20) { start + dur + 1 } else { start + dur };
                    let lp = match mode {
                        0 => None,
                        1 => Some(None),
                        _ if rng.chance(10) => None,
                        _ if rng.chance(5) => Some(None),
                        _ => Some(Some(pool[rng.below(pool.len() as u64) as usize])),
                    };
                    rows.push(Row { repeat, start, end, lp });
                    at = end.max(start + 1);
                }
            }
            base = end_of_repeat;
        }
        let old = old_points(&rows, &ticks, &old_clocks);

        let core_ids = {
            let mut v = pool.clone();
            v.sort_unstable();
            v.dedup();
            v
        };
        let gpu_ch: Result<String, NoClockReason> = Err(NoClockReason::GpuUnmapped);
        let gpu_clock = BTreeMap::new();
        let mut acc = RepeatClockAcc::new(&ticks, &new_clocks, false, &gpu_ch, &gpu_clock, core_ids);
        for r in &rows {
            acc.push(r.repeat, r.start, r.end, r.lp);
        }
        let new = acc.finish();
        assert_eq!(old.len(), new.len(), "case {case}");
        for (r, o) in &old {
            let n = new.get(r).unwrap_or_else(|| panic!("case {case}: repeat {r} missing"));
            assert!(same(o, n), "case {case} repeat {r}: old {o:?} new {n:?}");
        }
        old.values().filter(|v| v.is_ok()).count()
    }

    #[test]
    fn dense_mask_matches_the_old_algorithm_bitwise() {
        let mut rng = Rng(0x5eed_1234_abcd_ef01);
        let ok: usize = (0..1500).map(|case| run_case(&mut rng, case)).sum();
        assert!(ok > 500, "only {ok} cases with a clock");
    }

    #[test]
    fn tick_mask_clear_leaves_no_marks_behind() {
        let ticks: Vec<i64> = (0..10).map(|k| k * 10).collect();
        let mut m = TickMask::new(vec![2, 70, 200], ticks.len());
        m.mark(&ticks, 15, 45, 70);
        m.mark(&ticks, 0, 99, 200);
        assert!(m.bits.iter().any(|&w| w != 0));
        m.clear();
        assert!(m.bits.iter().all(|&w| w == 0));
        assert!(m.touched.is_none());
    }

    fn points_run(id: RunId, label: &str, ops: [f64; 3]) -> RunPoints {
        RunPoints {
            run_id: id,
            label: Some(label.into()),
            repeats: ops
                .iter()
                .enumerate()
                .map(|(i, o)| RepeatPoint {
                    repeat: i as u32,
                    ops_per_sec: *o,
                    clock: Err(NoClockReason::NoClockChannel),
                    ops_per_mhz: None,
                })
                .collect(),
        }
    }

    fn scored_at(v: f64) -> RunScore {
        RunScore::Scored { score: v, repeat_scores: vec![v; 3], ci95_half: None, caveats: Vec::new() }
    }

    #[test]
    fn rows_show_score_and_human_units() {
        let input = RegressionInput {
            workload_id: "w".into(),
            labels: Vec::new(),
            runs: vec![points_run(1, "a", [1.0e9, 1.1e9, 0.9e9]), points_run(2, "b", [0.8e9, 0.9e9, 0.7e9])],
            notes: Vec::new(),
            mixed: None,
            ops_unit: "FLOP".into(),
            run_scores: vec![(1, scored_at(10_000.0)), (2, RunScore::NotScored(crate::score::NotScored::NoData))],
        };
        let r = input.report(&RegressionParams::default());
        assert_eq!(r.config_scores, vec![Some(10_000.0), None]);
        assert_eq!(r.config_score_caveats.len(), r.config_scores.len());
        assert!(r.config_score_caveats.iter().all(Vec::is_empty));
        let a = row_cells(&r, 0);
        assert_eq!(a.len(), COLUMNS.len() - 1);
        assert_eq!(a[0], "3");
        assert_eq!(a[1], "10,000");
        assert!(a[2].starts_with("1.00 GFLOP/s ±") && a[2].ends_with('%'), "{a:?}");
        let b = row_cells(&r, 1);
        assert_eq!(b[1], "—");
        assert!(b[2].starts_with("800 MFLOP/s"), "{b:?}");
        assert!(!summary_line(&r).contains("e+"), "{}", summary_line(&r));
    }

    #[test]
    fn caveated_config_keeps_its_score_and_is_marked() {
        let marked = RunScore::Scored {
            score: 9_000.0,
            repeat_scores: vec![9_000.0; 3],
            ci95_half: None,
            caveats: vec![crate::score::Caveat::Errors],
        };
        let input = RegressionInput {
            workload_id: "w".into(),
            labels: Vec::new(),
            runs: vec![points_run(1, "a", [1.0e9, 1.1e9, 0.9e9]), points_run(2, "b", [0.8e9, 0.9e9, 0.7e9])],
            notes: Vec::new(),
            mixed: None,
            ops_unit: "FLOP".into(),
            run_scores: vec![(1, scored_at(10_000.0)), (2, marked)],
        };
        let r = input.report(&RegressionParams::default());
        assert_eq!(r.config_scores, vec![Some(10_000.0), Some(9_000.0)]);
        assert_eq!(r.config_score_caveats, vec![Vec::<String>::new(), vec!["errors".to_string()]]);
        assert_eq!(row_cells(&r, 0)[1], "10,000");
        assert_eq!(row_cells(&r, 1)[1], "9,000 *");
    }
}
