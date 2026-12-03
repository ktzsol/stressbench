//! Run-level frame-time analysis of the M6 scene workloads: merges the per-iteration histograms (`ft_*` extras),
//! analyses them without the first frame of each batch, persisted in `runs.derived_json` when a run finishes and
//! rescanned on read otherwise.
use crate::{RunDetail, RunId, Store, StoreError, parse_derived, roles_of_json};
use analysis::frametime::{Bucket, FrameTimeParams, FrameTimeStats, analyze, percentile};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use workload_api::frametime::{FrameHist, HIST_PREFIX, bucket_bounds_ns, decode};

/// Caveat shown under the report section.
pub const FRAME_TIMES_NOTE: &str = "GPU render time of each frame from GPU timestamps on an offscreen target: not \
    display pacing or presentation. Percentiles come from log buckets (about ±4.5%). The first frame of each batch \
    follows the submit gap and is analysed separately.";
/// Line shown for a gpu.raster*/gpu.rt* run that has no histogram.
pub const FRAME_TIMES_UNAVAILABLE: &str = "Frame times: not available (no per-frame GPU timestamps for this run: \
    the batch was longer than 4096 frames, the device has no timestamp support, or the run predates frame timing).";

/// True for the M6 scenes: id is "gpu.raster", "gpu.rt" or starts with "gpu.raster." / "gpu.rt.".
pub fn is_scene_workload(workload_id: &str) -> bool {
    ["gpu.raster", "gpu.rt"]
        .iter()
        .any(|s| workload_id == *s || workload_id.strip_prefix(s).is_some_and(|r| r.starts_with('.')))
}

/// is_scene_workload(workload_id), or a sys.* run whose roles (crate::roles_of_json(devices_json)) include a role
/// with is_scene_workload(&role.workload) (the sys GPU role may be any gpu.* workload, incl. the scenes).
pub fn runs_scene(workload_id: &str, devices_json: Option<&str>) -> bool {
    is_scene_workload(workload_id)
        || (workload_id.starts_with("sys.")
            && roles_of_json(devices_json).is_some_and(|rs| rs.iter().any(|r| is_scene_workload(&r.workload))))
}

/// Run-level frame-time analysis. If this gains f64 fields, extend `derived_is_finite`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameTimes {
    /// Iterations (batches) that carried a valid histogram.
    pub iterations: u64,
    /// Stats without the first frame of each batch (all frames when first_excluded == 0).
    pub stats: FrameTimeStats,
    /// First frames removed from `stats` (0 = none removed).
    pub first_excluded: u64,
    /// Nearest-rank median of the first frames (rep of their buckets); None when no iteration had ft_first_ms.
    pub first_median_ms: Option<f64>,
    /// Stats over all frames incl. first frames; Some iff first_excluded > 0.
    pub with_first: Option<FrameTimeStats>,
}

/// Milliseconds with a precision that suits the magnitude.
fn ms(v: f64) -> String {
    if v >= 10.0 {
        format!("{v:.1} ms")
    } else if v >= 1.0 {
        format!("{v:.2} ms")
    } else if v >= 0.1 {
        format!("{v:.3} ms")
    } else {
        format!("{v:.4} ms")
    }
}

fn fps(v: f64) -> String {
    format!("{v:.0} fps")
}

fn batches(n: u64) -> &'static str {
    if n == 1 { "batch" } else { "batches" }
}

impl FrameTimes {
    /// One line: median / p95 / p99, average fps, 1% low and stutter frames, or the "not resolvable" explanation.
    pub fn summary_line(&self) -> String {
        let s = &self.stats;
        let head = format!(
            "Frame times (GPU render, {} frames in {} {})",
            s.frames,
            self.iterations,
            batches(self.iterations)
        );
        if !s.resolvable {
            return format!(
                "{head}: not resolvable (fastest 1% {} is under half the median {}: per-frame timestamps are skewed \
                 on this backend); the batch throughput is still valid",
                ms(s.p1_ms),
                ms(s.p50_ms)
            );
        }
        let mut line = format!(
            "{head}: median {}, p95 {}, p99 {}; avg {}, 1% low {}; {} stutter frames (> {} = {}× median)",
            ms(s.p50_ms),
            ms(s.p95_ms),
            ms(s.p99_ms),
            fps(s.avg_fps),
            fps(s.low_1pct_fps),
            s.stutter_frames,
            ms(s.stutter_threshold_ms),
            FrameTimeParams::default().stutter_factor
        );
        if self.first_excluded > 0 {
            line.push_str("; first frame of each batch excluded");
            if let Some(m) = self.first_median_ms {
                line.push_str(&format!(" (median {})", ms(m)));
            }
        }
        line
    }

    /// Label / value rows for the report.
    pub fn key_values(&self) -> Vec<(String, String)> {
        let s = &self.stats;
        let kv = |k: &str, v: String| (k.to_string(), v);
        let frames = kv("Frames", format!("{} in {} {}", s.frames, self.iterations, batches(self.iterations)));
        let extremes = kv("Min / max", format!("{} / {}", ms(s.min_ms), ms(s.max_ms)));
        if !s.resolvable {
            return vec![
                frames,
                kv(
                    "Status",
                    format!(
                        "not resolvable: fastest 1% {} is under half the median {}; per-frame timestamps are skewed \
                         on this backend",
                        ms(s.p1_ms),
                        ms(s.p50_ms)
                    ),
                ),
                extremes,
            ];
        }
        let first = if self.first_excluded == 0 {
            "-".to_string()
        } else {
            match self.first_median_ms {
                Some(m) => format!("excluded: {} frames, median {}", self.first_excluded, ms(m)),
                None => format!("excluded: {} frames", self.first_excluded),
            }
        };
        let mut v = vec![
            frames,
            kv("Median", ms(s.p50_ms)),
            kv("p95", ms(s.p95_ms)),
            kv("p99", ms(s.p99_ms)),
            extremes,
            kv("Average", format!("{} ({})", ms(s.mean_ms), fps(s.avg_fps))),
            kv("1% low", format!("{} (mean of the slowest 1%)", fps(s.low_1pct_fps))),
            kv(
                "Stutter",
                format!(
                    "{} frames over {} ({}× median)",
                    s.stutter_frames,
                    ms(s.stutter_threshold_ms),
                    FrameTimeParams::default().stutter_factor
                ),
            ),
            kv("First frame", first),
        ];
        if let Some(w) = &self.with_first {
            v.push(kv("Including first frames", format!("p99 {}, 1% low {}", ms(w.p99_ms), fps(w.low_1pct_fps))));
        }
        v
    }
}

fn to_buckets(h: &BTreeMap<u32, u64>) -> Vec<Bucket> {
    h.iter()
        .map(|(&i, &count)| {
            let (lo, hi) = bucket_bounds_ns(i);
            Bucket { lo_ms: lo / 1e6, hi_ms: hi / 1e6, count }
        })
        .collect()
}

impl Store {
    /// Frame-time analysis of a run; Ok(None) when the run has no histogram.
    /// Served from derived_json when parse_derived succeeds (its `frame_times` as-is), else scanned.
    pub fn frame_times(&self, id: RunId) -> Result<Option<FrameTimes>, StoreError> {
        let detail = self.get_run(id)?;
        if let Some(d) = parse_derived(detail.derived_json.as_deref()) {
            return Ok(d.frame_times);
        }
        self.scan_frame_times(id, &detail)
    }

    // Changing this output? Bump DERIVED_VERSION (lib.rs).
    pub(crate) fn scan_frame_times(&self, id: RunId, detail: &RunDetail) -> Result<Option<FrameTimes>, StoreError> {
        if !runs_scene(&detail.row.workload_id, detail.devices_json.as_deref()) {
            return Ok(None);
        }
        let mut st = self.conn.prepare(
            "SELECT extra_json FROM iterations WHERE run_id = ?1 AND extra_json IS NOT NULL AND instr(extra_json, ?2) > 0",
        )?;
        let rows = st.query_map(params![id, HIST_PREFIX], |r| r.get::<_, String>(0))?;
        let mut hist = FrameHist::default();
        let mut iterations = 0u64;
        for row in rows {
            let Ok(metrics) = serde_json::from_str::<Vec<workload_api::Metric>>(&row?) else { continue };
            let Some(h) = decode(&metrics) else { continue };
            hist.merge(&h);
            iterations += 1;
        }
        if iterations == 0 {
            return Ok(None);
        }

        // Steady histogram: every bucket minus the first frames that landed in it.
        let mut steady: BTreeMap<u32, u64> = BTreeMap::new();
        let mut first_excluded = 0u64;
        for (&i, &n) in &hist.buckets {
            let removed = hist.first.get(&i).copied().unwrap_or(0).min(n);
            first_excluded += removed;
            if n > removed {
                steady.insert(i, n - removed);
            }
        }
        let full = to_buckets(&hist.buckets);
        let (steady_buckets, first_excluded, min_ms, max_ms) = if steady.is_empty() {
            (full.clone(), 0, hist.min_ms, hist.max_ms)
        } else {
            let b = to_buckets(&steady);
            let lo = hist.min_ms.max(b.first().map_or(0.0, |x| x.lo_ms));
            let hi = hist.max_ms.min(b.last().map_or(f64::INFINITY, |x| x.hi_ms));
            if lo > hi { (b, first_excluded, hist.min_ms, hist.max_ms) } else { (b, first_excluded, lo, hi) }
        };

        let params = FrameTimeParams::default();
        let Some(stats) = analyze(&steady_buckets, min_ms, max_ms, &params) else { return Ok(None) };
        let with_first = if first_excluded > 0 { analyze(&full, hist.min_ms, hist.max_ms, &params) } else { None };
        let first_median_ms = percentile(&to_buckets(&hist.first), hist.min_ms, hist.max_ms, 1, 2);
        Ok(Some(FrameTimes { iterations, stats, first_excluded, first_median_ms, with_first }))
    }
}
