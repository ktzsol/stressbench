//! Longitudinal tracking: stored runs with one label are split into series by (workload, configuration, hardware
//! identity), plus one series per role of composite (sys.*) runs, ordered by start time and analysed for drift
//! across days.

use crate::compare::{CompareNote, ConfigKey, config_summary, drop_unusable, fill_wildcards};
use crate::score::{NotScored, RunScore};
use crate::{NoClockReason, RepeatPoint, RunFilter, RunId, RunRow, Store, StoreError};
use analysis::longitudinal::{
    LongParams, LongVerdict, Metric, Point, SeriesAnalysis, ThermalAnalysis, ThermalPoint, analyze, analyze_score,
    analyze_thermal,
};
use chrono::{DateTime, Utc};
use serde::Serialize;

/// Label `track` looks at when none is given.
pub const DEFAULT_TRACK_LABEL: &str = "baseline";

const MS_PER_DAY: f64 = 86_400_000.0;

/// What to track.
#[derive(Debug, Clone, Serialize)]
pub struct TrackRequest {
    /// Only runs with this label.
    pub label: String,
    /// Only runs of this workload.
    pub workload_id: Option<String>,
    /// "stress" or "bench".
    pub mode: Option<String>,
    /// Keep failed and cancelled runs.
    pub include_failed: bool,
    /// Keep only the newest N runs of each series; 0 = all.
    pub last: usize,
    /// A series is overdue when its newest run is older than this many days (newest series of a workload only).
    pub max_age_days: Option<f64>,
    /// The current time (injected so tests are deterministic).
    pub now: DateTime<Utc>,
}

/// Hardware identity of a run; a different identity starts a new series.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HardwareKey {
    /// "brand (fam X model Y step Z)", or "unknown".
    pub cpu: String,
    /// BIOS vendor, version and date.
    pub bios: Option<String>,
    /// Baseboard manufacturer and product.
    pub board: Option<String>,
    /// Sorted DIMM part numbers with speed, or the total memory when there is no DIMM list. Never serials.
    pub memory: Option<String>,
}

/// A headline score of a benchmark run (see `score::headlines`).
#[derive(Debug, Clone, Serialize)]
pub struct SeriesHeadline {
    /// Headline key.
    pub key: String,
    /// Display name.
    pub name: String,
    /// The score when Scored.
    pub score: Option<f64>,
    /// Caveat shorts of the score; empty when unscored or no caveats.
    pub caveats: Vec<String>,
    /// The hardware cannot run a part of the headline.
    pub not_supported: bool,
    /// Why this headline has no score in this run ("no data", "no reference (v2)", ...); None when scored or not
    /// supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_score: Option<String>,
}

impl SeriesHeadline {
    /// The compact cell form, see `score::Headline::compact`.
    pub fn compact(&self) -> String {
        crate::score::headline_compact(&self.name, self.score, &self.caveats, self.not_supported)
    }
}

/// The headline scores of a tracked run as one cell: the compact forms joined with " · "; `NOT_SUPPORTED` when the
/// slice is not empty and every headline is `not_supported`; "" for an empty slice. Same rule as
/// `score::headlines_cell`.
pub fn series_headlines_cell(headlines: &[SeriesHeadline]) -> String {
    if !headlines.is_empty() && headlines.iter().all(|h| h.not_supported) {
        return crate::score::NOT_SUPPORTED.to_string();
    }
    headlines.iter().map(SeriesHeadline::compact).collect::<Vec<_>>().join(" · ")
}

/// A run left out of a headline trend because that headline has no score in it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LeftOutRun {
    /// Run id.
    pub run_id: RunId,
    /// Why the run has no score for the headline ("no data", "not supported", ...).
    pub reason: String,
}

/// Trend of one headline score over a benchmark series.
#[derive(Debug, Clone, Serialize)]
pub struct HeadlineTrend {
    /// Headline key (`analysis::bench::BenchGroup::key`).
    pub key: String,
    /// Display name.
    pub name: String,
    /// Every run of the series has this headline "not supported": no metric points, no verdict.
    pub not_supported: bool,
    /// Trend of the headline score; `n` = runs that have a score.
    pub metric: Metric,
    /// The verdict on the trend; None only when `not_supported`.
    pub verdict: Option<LongVerdict>,
    /// Runs of the series left out of this trend, oldest first. Empty (and absent from JSON) when none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left_out: Vec<LeftOutRun>,
}

/// One run of a series.
#[derive(Debug, Clone, Serialize)]
pub struct SeriesRun {
    /// Run id.
    pub run_id: RunId,
    /// Start time as stored (RFC 3339).
    pub started_at: String,
    /// The analysed numbers.
    pub point: Point,
    /// The run's score value when Scored (`RunRow.score.value()`); None for role series and unscored runs.
    #[serde(default)]
    pub score: Option<f64>,
    /// Caveat shorts of the run's score; empty when unscored or no caveats.
    #[serde(default)]
    pub score_caveats: Vec<String>,
    /// The headline scores of a benchmark run, in group order; empty for any other run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub headlines: Vec<SeriesHeadline>,
}

/// °C/W series of one thermal subject ("CPU package", "GPU <name>") within a [`Series`].
#[derive(Debug, Clone, Serialize)]
pub struct ThermalSeries {
    /// Thermal subject label.
    pub subject: String,
    /// Runs with a usable steady-state fit, ascending start time.
    pub runs: Vec<ThermalPoint>,
    /// °C/W trend and verdicts.
    pub analysis: ThermalAnalysis,
    /// Runs of the enclosing series without a usable fit for this subject.
    pub excluded: usize,
}

/// Runs of one workload, configuration and hardware identity, or of one role of a composite run.
#[derive(Debug, Clone, Serialize)]
pub struct Series {
    /// Workload id.
    pub workload_id: String,
    /// One-line configuration summary.
    pub config: String,
    /// Hardware identity.
    pub hardware: HardwareKey,
    /// Runs, ascending start time.
    pub runs: Vec<SeriesRun>,
    /// Trends and verdicts.
    pub analysis: SeriesAnalysis,
    /// Days between the newest run and `now` (never negative).
    pub last_run_age_days: f64,
    /// The newest series of its workload has not been run for longer than `max_age_days`.
    pub overdue: bool,
    /// Why the clock is missing (all runs) or only partly present.
    pub clock_note: Option<String>,
    /// The series' runs saw different PCIe links under load (LinkChange text), else None.
    pub link_note: Option<String>,
    /// °C/W series per thermal subject; empty when no run has a usable steady idle-baseline fit.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub thermal: Vec<ThermalSeries>,
    /// Set on the per-role series of a composite (sys.*) run; None on whole-run series.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<SeriesRole>,
    /// Trend of each headline score of a benchmark series, in the benchmark's group order; empty for every other
    /// series.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub headline_trends: Vec<HeadlineTrend>,
}

/// The role of a composite (sys.*) run a [`Series`] follows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SeriesRole {
    /// "cpu" | "mem" | "gpu" (RoleThroughput.role).
    pub role: String,
    /// Sub-workload id (RoleThroughput.workload).
    pub workload: String,
    /// Unit of the role's ops (RoleThroughput.ops_unit); ops/s of this series are in this unit per second.
    pub ops_unit: String,
}

/// Result of [`Store::track`].
#[derive(Debug, Clone, Serialize)]
pub struct TrackReport {
    /// The tracked label.
    pub label: String,
    /// Series, ordered by workload, then whole-run before role series (cpu, gpu, mem), each newest run first.
    pub series: Vec<Series>,
    /// Dropped runs.
    pub notes: Vec<CompareNote>,
    /// Runs that could not be used, one line each.
    pub skipped: Vec<String>,
}

/// Hardware identity from the stored system info.
pub(crate) fn hardware_key(sys: Option<&engine::SystemInfo>) -> HardwareKey {
    let Some(s) = sys else { return HardwareKey { cpu: "unknown".into(), bios: None, board: None, memory: None } };
    let join = |parts: &[&Option<String>]| {
        let v: Vec<&str> = parts.iter().filter_map(|p| p.as_deref()).map(str::trim).filter(|p| !p.is_empty()).collect();
        if v.is_empty() { None } else { Some(v.join(" ")) }
    };
    let c = &s.cpu;
    let cpu = if c.brand.trim().is_empty() && c.family == 0 && c.model == 0 {
        "unknown".to_string()
    } else {
        format!("{} (fam {} model {} step {})", c.brand.trim(), c.family, c.model, c.stepping)
    };
    let f = &s.firmware;
    let mut dimms: Vec<String> = f
        .memory_devices
        .iter()
        .map(|d| {
            let part = d.part_number.as_deref().map(str::trim).filter(|p| !p.is_empty()).unwrap_or("?");
            match d.configured_speed_mts.or(d.speed_mts) {
                Some(mts) => format!("{part}@{mts}"),
                None => format!("{part}@?"),
            }
        })
        .collect();
    dimms.sort();
    let memory = if !dimms.is_empty() {
        Some(dimms.join(", "))
    } else if s.memory_total_bytes > 0 {
        Some(format!("{:.0} GiB", s.memory_total_bytes as f64 / (1u64 << 30) as f64))
    } else {
        None
    };
    HardwareKey {
        cpu,
        bios: join(&[&f.bios_vendor, &f.bios_version, &f.bios_date]),
        board: join(&[&f.board_manufacturer, &f.board_product]),
        memory,
    }
}

/// A usable run on its way into a series.
#[derive(Clone)]
struct Item {
    id: RunId,
    at: DateTime<Utc>,
    started_at: String,
    ops: f64,
    score: Option<f64>,
    score_caveats: Vec<String>,
    headlines: Vec<SeriesHeadline>,
    key: ConfigKey,
    hw: HardwareKey,
    role: Option<SeriesRole>,
}

/// Mean clock, mean ops/MHz and the first missing-clock reason over the repeats of one run (or role).
fn clock_of(repeats: &[RepeatPoint]) -> (Option<f64>, Option<f64>, Option<NoClockReason>) {
    let clocks: Vec<f64> = repeats.iter().filter_map(|r| r.clock.as_ref().ok().map(|c| c.mean_mhz)).collect();
    let effs: Vec<f64> = repeats.iter().filter_map(|r| r.ops_per_mhz).collect();
    (mean(&clocks), mean(&effs), repeats.iter().find_map(|r| r.clock.as_ref().err().copied()))
}

fn mean(v: &[f64]) -> Option<f64> {
    if v.is_empty() { None } else { Some(v.iter().sum::<f64>() / v.len() as f64) }
}

impl Store {
    /// Splits the finished runs of `req.label` into series and analyses each for drift across days.
    pub fn track(&self, req: &TrackRequest, p: &LongParams) -> Result<TrackReport, StoreError> {
        let f = RunFilter {
            label: Some(req.label.clone()),
            workload_id: req.workload_id.clone(),
            mode: req.mode.clone(),
            finished_only: true,
            limit: 0,
            ..RunFilter::default()
        };
        let (rows, notes) = drop_unusable(self.list_runs_filtered(&f)?, req.include_failed);
        let mut report = TrackReport { label: req.label.clone(), series: Vec::new(), notes, skipped: Vec::new() };

        // Workloads in order of first appearance, each with its usable items.
        let mut by_workload: Vec<(String, Vec<Item>)> = Vec::new();
        for r in &rows {
            let Ok(at) = DateTime::parse_from_rfc3339(&r.started_at) else {
                report.skipped.push(format!("run {}: unparseable started_at", r.id));
                continue;
            };
            let Some(ops) = r.ops_per_sec_mean else {
                report.skipped.push(format!("run {}: no throughput", r.id));
                continue;
            };
            let key = match self.run_key(r) {
                Ok(k) => k,
                Err(e) => {
                    report.skipped.push(format!("run {}: {e}", r.id));
                    continue;
                }
            };
            let hw = self.hardware_of(r)?;
            let item = Item {
                id: r.id,
                at: at.with_timezone(&Utc),
                started_at: r.started_at.clone(),
                ops,
                score: r.score.value(),
                score_caveats: r.score.caveats().iter().map(crate::score::Caveat::short).collect(),
                headlines: r
                    .headlines
                    .iter()
                    .map(|h| SeriesHeadline {
                        key: h.key.clone(),
                        name: h.name.clone(),
                        score: h.score.value(),
                        caveats: h.score.caveats().iter().map(crate::score::Caveat::short).collect(),
                        not_supported: matches!(h.score, RunScore::NotScored(NotScored::NotSupported { .. })),
                        no_score: match &h.score {
                            RunScore::NotScored(NotScored::NotSupported { .. }) | RunScore::Scored { .. } => None,
                            RunScore::NotScored(n) => Some(n.short()),
                        },
                    })
                    .collect(),
                key,
                hw,
                role: None,
            };
            match by_workload.iter_mut().find(|(w, _)| *w == r.workload_id) {
                Some((_, v)) => v.push(item),
                None => by_workload.push((r.workload_id.clone(), vec![item])),
            }
        }

        for (workload_id, items) in by_workload {
            let mut series: Vec<Vec<Item>> = Vec::new();
            for bucket in prebuckets(items) {
                series.extend(split_series(bucket));
            }
            let mut built: Vec<(Series, DateTime<Utc>)> = Vec::new();
            // Per-role series of composite runs; never part of the newest/overdue computation.
            let mut role_built: Vec<(Series, DateTime<Utc>)> = Vec::new();
            // Workload version of each built series, in step with `built` / `role_built`.
            let (mut versions, mut role_versions): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
            for mut s in series {
                s.sort_by_key(|i| (i.at, i.id));
                // Before the expensive per-run loading.
                if req.last > 0 && s.len() > req.last {
                    s.drain(..s.len() - req.last);
                }
                built.push(self.build_series(&workload_id, &s, req, p));
                versions.push(s[0].key.workload_version.clone());
                if workload_id.starts_with("sys.") {
                    let mut groups: Vec<(String, Vec<Item>)> = Vec::new();
                    for it in &s {
                        let tp = match self.role_throughput(it.id) {
                            Ok(Some(tp)) => tp,
                            Ok(None) => {
                                report.skipped.push(format!("run {}: no per-role throughput", it.id));
                                continue;
                            }
                            Err(e) => {
                                report.skipped.push(format!("run {}: role throughput: {e}", it.id));
                                continue;
                            }
                        };
                        for t in &tp {
                            let v: Vec<f64> = t.ops_per_sec().into_iter().filter(|o| o.is_finite()).collect();
                            let Some(ops) = mean(&v) else {
                                report.skipped.push(format!("run {}: role {}: no throughput", it.id, t.role));
                                continue;
                            };
                            let role =
                                SeriesRole { role: t.role.clone(), workload: t.workload.clone(), ops_unit: t.ops_unit.clone() };
                            let item = Item {
                                ops,
                                score: None,
                                score_caveats: Vec::new(),
                                headlines: Vec::new(),
                                role: Some(role),
                                ..it.clone()
                            };
                            match groups.iter_mut().find(|(r, _)| *r == t.role) {
                                Some((_, g)) => g.push(item),
                                None => groups.push((t.role.clone(), vec![item])),
                            }
                        }
                    }
                    for (_, g) in groups {
                        role_built.push(self.build_series(&workload_id, &g, req, p));
                        role_versions.push(g[0].key.workload_version.clone());
                    }
                }
            }
            tag_versions(&mut built, &versions);
            tag_versions(&mut role_built, &role_versions);
            // Only the newest series of a workload nags; older ones were orphaned by a hardware/config change.
            let mut newest = 0;
            for (i, (_, at)) in built.iter().enumerate() {
                if *at > built[newest].1 {
                    newest = i;
                }
            }
            if let Some(max) = req.max_age_days {
                let (s, _) = &mut built[newest];
                s.overdue = s.last_run_age_days > max;
            }
            built.sort_by_key(|b| std::cmp::Reverse(b.1));
            report.series.extend(built.into_iter().map(|(s, _)| s));
            role_built.sort_by_key(|b| std::cmp::Reverse(b.1));
            report.series.extend(role_built.into_iter().map(|(s, _)| s));
        }
        // Whole-run series (no role) precede their role series; the sort is stable.
        let role_name = |s: &Series| s.role.as_ref().map(|r| r.role.clone());
        report.series.sort_by(|a, b| a.workload_id.cmp(&b.workload_id).then_with(|| role_name(a).cmp(&role_name(b))));
        Ok(report)
    }

    fn hardware_of(&self, r: &RunRow) -> Result<HardwareKey, StoreError> {
        let detail = self.get_run(r.id)?;
        let sys = crate::core_map::parse_system(detail.system_json.as_deref()).ok().flatten();
        Ok(hardware_key(sys.as_ref()))
    }

    /// Loads clock and stretch of the (already trimmed) runs of one series and analyses it.
    fn build_series(
        &self,
        workload_id: &str,
        items: &[Item],
        req: &TrackRequest,
        p: &LongParams,
    ) -> (Series, DateTime<Utc>) {
        let first = items[0].at;
        let last = items[items.len() - 1].at;
        let role = items[0].role.clone();
        let cpu = crate::devices::in_family(workload_id, "cpu.");
        // A benchmark's summed ops/s adds different units: nothing derived from it (ops per MHz, the clock note that
        // only qualifies it) is reported.
        let bench = analysis::bench::is_benchmark(workload_id);
        let role_clock = role.as_ref().is_some_and(|r| crate::roles::clock_applicable(&r.workload));
        let mut runs = Vec::with_capacity(items.len());
        let mut first_reason = None;
        let mut with_clock = 0usize;
        // Per thermal subject in first-appearance order.
        let mut thermal: Vec<(String, Vec<ThermalPoint>)> = Vec::new();
        for it in items {
            let (mut clock_mhz, mut ops_per_mhz) = (None, None);
            let repeats: Option<Vec<RepeatPoint>> = match &role {
                None => self.repeat_points(it.id).ok().map(|rp| rp.repeats),
                Some(r) if role_clock => match self.role_points(it.id) {
                    Ok(Some(rps)) => rps.into_iter().find(|rp| rp.role == r.role).map(|rp| rp.points.repeats),
                    _ => None,
                },
                Some(_) => None,
            };
            if let Some(repeats) = repeats {
                let (c, e, reason) = clock_of(&repeats);
                clock_mhz = c;
                ops_per_mhz = e.filter(|_| !bench);
                if first_reason.is_none() {
                    first_reason = reason;
                }
            }
            if clock_mhz.is_some() {
                with_clock += 1;
            }
            let stretch_pct = if cpu && role.is_none() {
                match self.core_map(it.id) {
                    Ok(Some(m)) if m.has_req_clock => mean(&m.cores.iter().filter_map(|c| c.stretch_pct).collect::<Vec<_>>()),
                    _ => None,
                }
            } else {
                None
            };
            let days = (it.at - first).num_milliseconds() as f64 / MS_PER_DAY;
            // An error or no subjects both mean no thermal point for this run.
            let subjects = if role.is_some() { None } else { self.thermal(it.id).ok().flatten() };
            if let Some(subjects) = subjects {
                for sub in subjects {
                    let f = &sub.fit;
                    let Some(c_per_w) = f.c_per_w.filter(|c| c.is_finite()) else { continue };
                    if !f.steady || !f.steady_temp_c.is_finite() {
                        continue;
                    }
                    let point = ThermalPoint {
                        run_id: it.id,
                        days,
                        c_per_w,
                        steady_temp_c: f.steady_temp_c,
                        steady_power_w: f.steady_power_w,
                        time_to_steady_s: f.time_to_steady_s,
                    };
                    match thermal.iter_mut().find(|(l, _)| *l == sub.label) {
                        Some((_, v)) => v.push(point),
                        None => thermal.push((sub.label.clone(), vec![point])),
                    }
                }
            }
            runs.push(SeriesRun {
                run_id: it.id,
                started_at: it.started_at.clone(),
                point: Point { run_id: it.id, days, ops_per_sec: it.ops, clock_mhz, ops_per_mhz, stretch_pct },
                score: it.score,
                score_caveats: it.score_caveats.clone(),
                headlines: it.headlines.clone(),
            });
        }
        let points: Vec<Point> = runs.iter().map(|r| r.point.clone()).collect();
        let clock_note = if bench {
            None
        } else if let Some(r) = role.as_ref().filter(|_| !role_clock) {
            Some(format!("clock not applicable to the {} role", r.role))
        } else if with_clock == 0 {
            Some(match first_reason {
                Some(r) => format!("clock unknown: {}", crate::regression::reason_text(r)),
                None => "clock unknown".to_string(),
            })
        } else if with_clock < items.len() {
            Some(format!("clock present in {with_clock} of {} runs", items.len()))
        } else {
            None
        };
        let ids: Vec<RunId> = items.iter().map(|it| it.id).collect();
        let link_note = if role.as_ref().is_none_or(|r| r.role == "gpu") {
            self.link_change(&ids).ok().flatten().map(|c| c.to_string())
        } else {
            None
        };
        let age = ((req.now - last).num_milliseconds() as f64 / MS_PER_DAY).max(0.0);
        let thermal: Vec<ThermalSeries> = thermal
            .into_iter()
            .map(|(subject, runs)| ThermalSeries {
                subject,
                analysis: analyze_thermal(&runs, p),
                excluded: items.len().saturating_sub(runs.len()),
                runs,
            })
            .collect();
        // No trend or drift verdict from it either; the series carries the headline scores of its runs instead.
        let analysis = if bench {
            SeriesAnalysis { verdicts: Vec::new(), ..analyze(&[], p) }
        } else {
            analyze(&points, p)
        };
        let headline_trends = if bench { headline_trends(workload_id, &runs, p) } else { Vec::new() };
        let series = Series {
            workload_id: workload_id.to_string(),
            config: config_summary(&items[0].key),
            hardware: items[0].hw.clone(),
            analysis,
            runs,
            last_run_age_days: age,
            overdue: false,
            clock_note,
            link_note,
            thermal,
            role,
            headline_trends,
        };
        (series, last)
    }
}

/// The trend of every headline score of a benchmark series, in the benchmark's group order. A headline is
/// `not_supported` when the series has runs and every run reports it so; its trend then has no points and no verdict.
fn headline_trends(workload_id: &str, runs: &[SeriesRun], p: &LongParams) -> Vec<HeadlineTrend> {
    let Some(def) = analysis::bench::bench_def(workload_id) else { return Vec::new() };
    def.groups
        .iter()
        .map(|g| {
            fn of_run<'a>(r: &'a SeriesRun, key: &str) -> Option<&'a SeriesHeadline> {
                r.headlines.iter().find(|h| h.key == key)
            }
            let unsupported = |r: &SeriesRun| of_run(r, g.key).is_some_and(|h| h.not_supported);
            let not_supported = !runs.is_empty() && runs.iter().all(unsupported);
            let (key, name) = (g.key.to_string(), g.name.to_string());
            if not_supported {
                let metric = Metric { n: 0, trend: None, verdict: None };
                return HeadlineTrend { key, name, not_supported, metric, verdict: None, left_out: Vec::new() };
            }
            let mut points: Vec<(f64, f64)> = Vec::new();
            let mut left_out: Vec<LeftOutRun> = Vec::new();
            for r in runs {
                let h = of_run(r, g.key);
                match h.filter(|h| !h.not_supported).and_then(|h| h.score) {
                    Some(s) => points.push((r.point.days, s)),
                    None => {
                        let reason = match h {
                            Some(h) if h.not_supported => crate::score::NOT_SUPPORTED.to_string(),
                            Some(h) => h.no_score.clone().unwrap_or_else(|| "no data".to_string()),
                            None => "no data".to_string(),
                        };
                        left_out.push(LeftOutRun { run_id: r.run_id, reason });
                    }
                }
            }
            let (metric, verdict) = analyze_score(&points, p);
            HeadlineTrend { key, name, not_supported, metric, verdict: Some(verdict), left_out }
        })
        .collect()
}

/// A workload version change starts a new series; when series of one role differ in version, each one's config ends
/// with its version (last, because the GUI reads the first ` · ` token as the mode). `versions[i]` belongs to `built[i]`.
fn tag_versions(built: &mut [(Series, DateTime<Utc>)], versions: &[String]) {
    let role_name = |s: &Series| s.role.as_ref().map(|r| r.role.clone());
    let roles: Vec<Option<String>> = built.iter().map(|(s, _)| role_name(s)).collect();
    for i in 0..built.len() {
        if (0..built.len()).any(|j| roles[j] == roles[i] && versions[j] != versions[i]) {
            built[i].0.config.push_str(&format!(" \u{b7} version {}", versions[i]));
        }
    }
}

/// Splits one workload's runs into buckets that share hardware and every configuration field except the
/// wildcard-filled `pages`/`hypervisor`, then fills the wildcards inside each bucket only, so a null page kind or
/// hypervisor state is never filled from an unrelated run.
fn prebuckets(items: Vec<Item>) -> Vec<Vec<Item>> {
    let mut buckets: Vec<Vec<Item>> = Vec::new();
    for it in items {
        match buckets.iter_mut().find(|b| b[0].hw == it.hw && b[0].key.eq_ignoring_wildcards(&it.key)) {
            Some(b) => b.push(it),
            None => buckets.push(vec![it]),
        }
    }
    for b in &mut buckets {
        let mut keys: Vec<(RunId, ConfigKey)> = b.iter().map(|i| (i.id, i.key.clone())).collect();
        fill_wildcards(&mut keys);
        for (it, (_, k)) in b.iter_mut().zip(keys) {
            it.key = k;
        }
    }
    buckets
}

/// Splits a filled bucket by full configuration and hardware equality.
fn split_series(bucket: Vec<Item>) -> Vec<Vec<Item>> {
    let mut out: Vec<Vec<Item>> = Vec::new();
    for it in bucket {
        match out.iter_mut().find(|s| s[0].hw == it.hw && s[0].key == it.key) {
            Some(s) => s.push(it),
            None => out.push(vec![it]),
        }
    }
    out
}
