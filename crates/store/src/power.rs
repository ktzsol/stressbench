//! Average power of a stored run over its measured work: the power line of a comparison.
//!
//! Computed on read from the run's telemetry and iteration rows (nothing is persisted), so runs stored by an older
//! build get it without a rerun. Only the time the workload actually ran counts: idle-before, bench wait phases,
//! soak idle and cooldown and long load-schedule idles are left out.
use crate::{RunId, Store, StoreError, is_gpu_workload, stressed_gpu_json};
use rusqlite::params;
use std::collections::{HashMap, HashSet};

/// The part a power line measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerSubject {
    /// The CPU package (`*.package_power`).
    CpuPackage,
    /// The stressed GPU (`<prefix>power`).
    Gpu,
}

impl PowerSubject {
    /// Display name: "CPU package" or "GPU".
    pub fn name(self) -> &'static str {
        match self {
            Self::CpuPackage => "CPU package",
            Self::Gpu => "GPU",
        }
    }
}

/// Average power of one run and subject over its measured work.
#[derive(Debug, Clone, PartialEq)]
pub struct RunPower {
    /// What was measured.
    pub subject: PowerSubject,
    /// Telemetry channel read (None when no channel could be chosen).
    pub channel: Option<String>,
    /// Duration-weighted mean W, or why there is none (one of the reason constants below).
    pub watts: Result<f64, String>,
}

/// The run has no power channel for the subject.
pub const POWER_NO_SENSOR: &str = "no power sensor";
/// The stressed GPU could not be matched to a telemetry device.
pub const POWER_GPU_NOT_MATCHED: &str = "GPU not matched to a sensor";
/// The run has no GPU (a composite run without a GPU role).
pub const POWER_NO_GPU: &str = "no GPU in this run";
/// The run recorded no iteration with work.
pub const POWER_NO_WORK: &str = "no measured work";
/// Fewer than [`MIN_POWER_SAMPLES`] sensor intervals lie inside the measured work.
pub const POWER_TOO_FEW: &str = "too few power samples during measured work";
/// The stored telemetry or iterations could not be read.
pub const POWER_READ_FAILED: &str = "sensor data could not be read";

/// Gaps up to this long between the iterations of the measured work still count as work: 250 ms, because the engine
/// verifies after every iteration by default (EngineSpec verify_every = 1) and the verify time is not in the
/// iteration rows, so a single-worker run (GPU) has a verify gap after each row. Bench wait/idle phases, idle-before,
/// soak idle/cooldown and 2 s schedule idles are longer and stay excluded.
pub(crate) const WORK_GAP_NS: i64 = 250_000_000;
/// Usable sensor intervals needed for a reading.
pub(crate) const MIN_POWER_SAMPLES: usize = 2;

/// CPU package power channels, first present wins (same order as the thermal CPU pairs).
const CPU_POWER_CHANNELS: [&str; 3] = ["amd.package_power", "intel.package_power", "synthetic.package_power"];

/// Subjects a workload is compared by: none for storage (no sensor for the drive), the stressed GPU for GPU
/// workloads, CPU package and GPU for a composite (`sys.*`) workload, the CPU package for anything else.
pub fn power_subjects(workload_id: &str) -> &'static [PowerSubject] {
    if crate::devices::in_family(workload_id, "storage.") {
        &[]
    } else if is_gpu_workload(workload_id) {
        &[PowerSubject::Gpu]
    } else if workload_id.starts_with("sys.") {
        &[PowerSubject::CpuPackage, PowerSubject::Gpu]
    } else {
        &[PowerSubject::CpuPackage]
    }
}

/// Merges iteration intervals (ops > 0) into sorted, disjoint intervals; gaps of at most [`WORK_GAP_NS`] merge.
pub(crate) fn merge_work(mut intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    intervals.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in intervals {
        match out.last_mut() {
            Some(cur) if s <= cur.1.saturating_add(WORK_GAP_NS) => cur.1 = cur.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Duration-weighted mean of `samples` (t_ns ascending, W) over `work` (merged, sorted, disjoint [start, end] ns
/// intervals). Sample k (k >= 1) is usable when the whole interval [t(k-1), t(k)] lies inside one work interval (the
/// tick rule of the clock derivation); a non-finite value is dropped before. Err(POWER_TOO_FEW) when fewer than
/// [`MIN_POWER_SAMPLES`] intervals are usable.
pub(crate) fn average_over(samples: &[(i64, f64)], work: &[(i64, i64)]) -> Result<f64, String> {
    let finite: Vec<(i64, f64)> = samples.iter().copied().filter(|(_, v)| v.is_finite()).collect();
    let (mut sum, mut span, mut usable) = (0.0f64, 0.0f64, 0usize);
    for w in finite.windows(2) {
        let ((t0, _), (t1, v)) = (w[0], w[1]);
        if t1 <= t0 {
            continue;
        }
        // The last work interval that starts at or before t0 is the only one that can hold [t0, t1].
        let i = work.partition_point(|&(s, _)| s <= t0);
        if i == 0 || work[i - 1].1 < t1 {
            continue;
        }
        let dt = (t1 - t0) as f64;
        sum += v * dt;
        span += dt;
        usable += 1;
    }
    if usable < MIN_POWER_SAMPLES || span <= 0.0 {
        return Err(POWER_TOO_FEW.to_string());
    }
    Ok(sum / span)
}

/// Streaming form of the work-interval rule Compare's power lines use: feed it the iterations of a run (a live run's
/// events or a stored run's rows) and read the merged work intervals at any time.
#[derive(Debug, Default, Clone)]
pub struct WorkTracker {
    /// The open (start, end) of each (repeat, worker) stream.
    open: HashMap<(u32, u32), (i64, i64)>,
    /// Intervals of streams that moved on.
    closed: Vec<(i64, i64)>,
}

impl WorkTracker {
    /// An empty tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one iteration. Rows of one (repeat, worker) stream must arrive in index order; streams may interleave.
    /// An iteration without work (`ops <= 0`) is ignored; a gap of at most 250 ms to the stream's open interval
    /// extends it, a longer one starts a new interval.
    pub fn push(&mut self, repeat: u32, worker: u32, t_start_ns: i64, duration_ns: i64, ops: i64) {
        if ops <= 0 {
            return;
        }
        let (s, e) = (t_start_ns, t_start_ns.saturating_add(duration_ns.max(0)));
        match self.open.get_mut(&(repeat, worker)) {
            Some((start, end)) if s >= *start && s <= end.saturating_add(WORK_GAP_NS) => *end = (*end).max(e),
            Some(cur) => self.closed.push(std::mem::replace(cur, (s, e))),
            None => {
                self.open.insert((repeat, worker), (s, e));
            }
        }
    }

    /// All intervals, merged across streams. Does not consume: callable any time.
    pub fn work(&self) -> Vec<(i64, i64)> {
        merge_work(self.closed.iter().copied().chain(self.open.values().copied()).collect())
    }
}

/// `Err(POWER_NO_WORK)` when `work` is empty, else [`average_over`] of `samples` over it.
pub fn work_average(samples: &[(i64, f64)], work: &[(i64, i64)]) -> Result<f64, String> {
    if work.is_empty() {
        return Err(POWER_NO_WORK.to_string());
    }
    average_over(samples, work)
}

impl Store {
    /// The run's power lines, in [`power_subjects`] order; for `sys.*` the GPU entry is left out when the run has no
    /// GPU role. Scans the run's iterations: call once per run, off hot UI paths where possible (the GUI caches it).
    pub fn run_power(&self, id: RunId) -> Result<Vec<RunPower>, StoreError> {
        let d = self.get_run(id)?;
        let wid = d.row.workload_id.as_str();
        let composite = wid.starts_with("sys.");
        let channels = serde_json::from_str::<Vec<telemetry::ChannelDesc>>(&d.channels_json).ok();
        let have: HashSet<&str> = channels.iter().flatten().map(|c| c.id.as_str()).collect();
        let gpu = stressed_gpu_json(d.devices_json.as_deref());

        // (subject, channel to read, reason when there is none).
        let mut lines: Vec<(PowerSubject, Option<String>, Option<&'static str>)> = Vec::new();
        for &subject in power_subjects(wid) {
            let line = match subject {
                // A channel list that does not parse: nothing is known about any sensor.
                PowerSubject::CpuPackage if channels.is_none() => (subject, None, Some(POWER_NO_SENSOR)),
                PowerSubject::Gpu if channels.is_none() && !(composite && gpu.is_none()) => {
                    (subject, None, Some(POWER_NO_SENSOR))
                }
                PowerSubject::CpuPackage => match CPU_POWER_CHANNELS.iter().find(|c| have.contains(*c)) {
                    Some(c) => (subject, Some((*c).to_string()), None),
                    None => (subject, None, Some(POWER_NO_SENSOR)),
                },
                PowerSubject::Gpu => match gpu.as_ref() {
                    None if composite => continue,
                    None => (subject, None, Some(POWER_GPU_NOT_MATCHED)),
                    Some(g) => match g.telemetry_prefix.as_deref() {
                        None => (subject, None, Some(POWER_GPU_NOT_MATCHED)),
                        Some(prefix) => {
                            let channel = format!("{prefix}power");
                            let reason = (!have.contains(channel.as_str())).then_some(POWER_NO_SENSOR);
                            (subject, Some(channel), reason)
                        }
                    },
                },
            };
            lines.push(line);
        }

        let mut work: Option<Vec<(i64, i64)>> = None;
        if lines.iter().any(|(_, c, r)| c.is_some() && r.is_none()) {
            work = Some(self.work_intervals(id)?);
        }
        let mut out = Vec::with_capacity(lines.len());
        for (subject, channel, reason) in lines {
            let watts = match (&channel, reason, &work) {
                (_, Some(r), _) => Err(r.to_string()),
                (_, None, Some(w)) if w.is_empty() => Err(POWER_NO_WORK.to_string()),
                (Some(c), None, Some(w)) => average_over(&self.channel_samples(id, c)?, w),
                _ => Err(POWER_NO_SENSOR.to_string()),
            };
            out.push(RunPower { subject, channel, watts });
        }
        Ok(out)
    }

    /// Merged intervals of the iterations with work (ops > 0) of a run. Each (repeat, worker) stream is merged while
    /// it is read (its rows come in order), so a long run keeps one interval per real gap instead of one per row.
    /// Scans the run's iteration rows: call off the UI thread.
    pub fn work_intervals(&self, id: RunId) -> Result<Vec<(i64, i64)>, StoreError> {
        let mut tracker = WorkTracker::new();
        self.for_each_iteration_scan::<StoreError>(id, |it| {
            // The columns hold u32 values (see the insert); the saturation only guards a hand-edited database.
            let id32 = |v: i64| u32::try_from(v).unwrap_or(u32::MAX);
            tracker.push(id32(it.repeat), id32(it.worker), it.t_start_ns, it.duration_ns, it.ops);
            Ok(())
        })?;
        Ok(tracker.work())
    }

    /// One channel's samples in time order: (t_ns, value), rows with a NULL value left out.
    pub fn channel_samples(&self, id: RunId, channel: &str) -> Result<Vec<(i64, f64)>, StoreError> {
        let mut st = self
            .conn
            .prepare_cached("SELECT t_ns, value FROM telemetry WHERE run_id = ?1 AND channel = ?2 ORDER BY t_ns")?;
        let rows = st.query_map(params![id, channel], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<f64>>(1)?)))?;
        let mut samples = Vec::new();
        for r in rows {
            if let (t, Some(v)) = r? {
                samples.push((t, v));
            }
        }
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;

    #[test]
    fn subjects_follow_the_workload_family() {
        use PowerSubject::{CpuPackage, Gpu};
        assert_eq!(power_subjects("cpu.fp32"), [CpuPackage]);
        assert_eq!(power_subjects("bench.cpu"), [CpuPackage]);
        assert_eq!(power_subjects("mem.stream"), [CpuPackage]);
        assert_eq!(power_subjects("bench.memory"), [CpuPackage]);
        assert_eq!(power_subjects("some.plugin"), [CpuPackage]);
        assert_eq!(power_subjects("gpu.fp32"), [Gpu]);
        assert_eq!(power_subjects("bench.gpu"), [Gpu]);
        assert_eq!(power_subjects("sys.mixed"), [CpuPackage, Gpu]);
        assert!(power_subjects("storage.seq").is_empty());
        assert!(power_subjects("bench.storage").is_empty());
        assert_eq!(PowerSubject::CpuPackage.name(), "CPU package");
        assert_eq!(serde_json::to_value(PowerSubject::CpuPackage).unwrap(), "cpu_package");
        assert_eq!(serde_json::to_value(PowerSubject::Gpu).unwrap(), "gpu");
    }

    #[test]
    fn merge_work_joins_overlaps_and_gaps_up_to_250_ms() {
        assert_eq!(merge_work(Vec::new()), []);
        // Overlap and touching.
        assert_eq!(merge_work(vec![(0, 100), (50, 150), (150, 200)]), [(0, 200)]);
        // A gap of exactly 250 ms merges, 251 ms splits.
        assert_eq!(merge_work(vec![(0, 100 * MS), (350 * MS, 400 * MS)]), [(0, 400 * MS)]);
        assert_eq!(merge_work(vec![(0, 100 * MS), (351 * MS, 400 * MS)]), [(0, 100 * MS), (351 * MS, 400 * MS)]);
        // Unsorted input; a contained interval does not shorten the end.
        let unsorted = vec![(900 * MS, 950 * MS), (0, 500 * MS), (100 * MS, 200 * MS)];
        assert_eq!(merge_work(unsorted), [(0, 500 * MS), (900 * MS, 950 * MS)]);
    }

    #[test]
    fn average_over_weights_by_duration_and_uses_whole_intervals_only() {
        let work = [(1_000, 5_000)];
        // Intervals (1000,2000] 100 W, (2000,4000] 200 W: both inside the work.
        let s = [(1_000, 7.0), (2_000, 100.0), (4_000, 200.0)];
        let w = average_over(&s, &work).unwrap();
        assert!((w - (100.0 * 1_000.0 + 200.0 * 2_000.0) / 3_000.0).abs() < 1e-9, "{w}");
        // The interval that starts before the work (500 to 1000) and the one that ends after it are excluded.
        let s = [(500, 1.0), (1_000, 9_000.0), (2_000, 100.0), (4_000, 200.0), (6_000, 9_000.0)];
        let w = average_over(&s, &work).unwrap();
        assert!((w - (100.0 * 1_000.0 + 200.0 * 2_000.0) / 3_000.0).abs() < 1e-9, "{w}");
        // An interval straddling a gap between two work intervals is excluded.
        let s = [(1_000, 0.0), (2_000, 50.0), (3_000, 50.0), (4_000, 9_999.0), (5_000, 500.0)];
        let split = [(1_000, 3_000), (4_000, 5_000)];
        assert_eq!(average_over(&s, &split).unwrap(), (50.0 * 2_000.0 + 500.0 * 1_000.0) / 3_000.0);
        // The work boundary itself is inside (inclusive).
        assert_eq!(average_over(&[(1_000, 0.0), (2_000, 80.0), (5_000, 80.0)], &work).unwrap(), 80.0);
    }

    #[test]
    fn average_over_needs_two_usable_intervals_and_drops_non_finite_values() {
        let work = [(0, 10_000)];
        assert_eq!(average_over(&[], &work), Err(POWER_TOO_FEW.to_string()));
        assert_eq!(average_over(&[(1_000, 5.0)], &work), Err(POWER_TOO_FEW.to_string()));
        assert_eq!(average_over(&[(1_000, 5.0), (2_000, 5.0)], &work), Err(POWER_TOO_FEW.to_string()));
        assert_eq!(average_over(&[(1_000, 5.0), (2_000, 5.0), (3_000, 5.0)], &work), Ok(5.0));
        // No work at all.
        assert_eq!(average_over(&[(1_000, 5.0), (2_000, 5.0), (3_000, 5.0)], &[]), Err(POWER_TOO_FEW.to_string()));
        // A NaN sample is dropped: its neighbours become consecutive samples (an interval of 2000 at 7 W).
        let s = [(1_000, 5.0), (2_000, f64::NAN), (3_000, 7.0), (4_000, 7.0)];
        assert_eq!(average_over(&s, &work), Ok(7.0));
        let s = [(1_000, 5.0), (2_000, f64::INFINITY), (3_000, 7.0)];
        assert_eq!(average_over(&s, &work), Err(POWER_TOO_FEW.to_string()));
        // Duplicate timestamps carry no weight and never make a NaN.
        let s = [(1_000, 5.0), (1_000, 5.0), (1_000, 5.0)];
        assert_eq!(average_over(&s, &work), Err(POWER_TOO_FEW.to_string()));
    }
}
