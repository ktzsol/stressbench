//! Within-run repeat drift: throughput trend across the repeats of ONE run, classified against the per-repeat
//! reference clock (see `regression`). Pure; recomputed on read, nothing is persisted.

use crate::regression::{missing_clock_line, reason_text, reference_clock_name};
use crate::{RunPoints, is_gpu_workload};
use analysis::drift::{DriftParams, DriftVerdict, Trend, classify, trend};
use engine::{RunStatus, RunSummary};

/// Why throughput fell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftKind {
    /// The effective clock fell by more than `clock_tol_pct` over the usable repeats.
    ClockDriven,
    /// The effective clock total change is `>= -clock_tol_pct`.
    SameClock,
    /// No clock for every usable repeat, points not loaded, or the class has no reference clock.
    ClockUnknown,
}

/// Drift analysis of one run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunDrift {
    /// 0-based repeat indexes used, ascending.
    pub usable: Vec<u32>,
    /// 0-based repeat indexes dropped.
    pub excluded: Vec<u32>,
    /// None when fewer than the minimum number of points are usable.
    pub throughput: Option<(Trend, DriftVerdict)>,
    /// Fit of `ClockStats.mean_mhz` over the usable repeats (all must have a clock).
    pub clock: Option<Trend>,
    /// Fit of ops/MHz over the usable repeats (all must have a value).
    pub efficiency: Option<Trend>,
    /// Why `clock` is None when points were given.
    pub clock_note: Option<String>,
    /// `points` was Some.
    pub points_loaded: bool,
    /// The workload id starts with `cpu.` or `gpu.` (the only classes with a reference clock).
    pub clock_applicable: bool,
    /// The workload id starts with `gpu.`.
    pub gpu: bool,
    /// Name of the reference clock used in warnings (`reference_clock_name(workload_id)`).
    pub clock_name: &'static str,
    /// Workload id up to the first `.` (for the "no reference clock" text).
    pub workload_class: String,
    /// Some only when the throughput verdict is Down.
    pub kind: Option<DriftKind>,
}

/// True when a stored-run caller should load `Store::repeat_points` to classify the drop.
pub fn needs_points(d: &RunDrift) -> bool {
    matches!(d.throughput, Some((_, DriftVerdict::Down))) && d.clock_applicable
}

/// Drift of one run. `points` = `Store::repeat_points` for stored runs, None for live/unstored runs.
pub fn run_drift(workload_id: &str, summary: &RunSummary, points: Option<&RunPoints>, params: &DriftParams) -> RunDrift {
    let mut cands: Vec<&engine::RepeatSummary> = summary.repeats.iter().collect();
    cands.sort_by_key(|r| r.repeat);
    let partial_last = !matches!(summary.status, RunStatus::Completed | RunStatus::CompletedWithErrors);
    let last = cands.len().saturating_sub(1);
    let mut usable = Vec::new();
    let mut excluded = Vec::new();
    let mut ops: Vec<(u32, f64)> = Vec::new();
    for (i, r) in cands.iter().enumerate() {
        let bad = r.errors > 0 || !(r.ops_per_sec.is_finite() && r.ops_per_sec > 0.0) || (partial_last && i == last);
        if bad {
            excluded.push(r.repeat);
        } else {
            usable.push(r.repeat);
            ops.push((r.repeat, r.ops_per_sec));
        }
    }
    let clock_applicable = workload_id.starts_with("cpu.") || workload_id.starts_with("gpu.");
    let gpu = is_gpu_workload(workload_id);
    let xy = |v: &[(u32, f64)]| v.iter().map(|(r, y)| (*r as f64, *y)).collect::<Vec<_>>();
    let throughput = trend(&xy(&ops), params).map(|t| (t, classify(&t, params)));

    let mut clock = None;
    let mut efficiency = None;
    let mut clock_note = None;
    let points_loaded = points.is_some();
    if let (Some(p), true) = (points, clock_applicable) {
        let pts: Vec<Option<&crate::RepeatPoint>> =
            usable.iter().map(|u| p.repeats.iter().find(|rp| rp.repeat == *u)).collect();
        let mhz: Option<Vec<(u32, f64)>> = usable
            .iter()
            .zip(&pts)
            .map(|(u, rp)| match rp.and_then(|rp| rp.clock.ok()) {
                Some(c) if c.mean_mhz.is_finite() && c.mean_mhz > 0.0 => Some((*u, c.mean_mhz)),
                _ => None,
            })
            .collect();
        match mhz {
            Some(v) => clock = trend(&xy(&v), params),
            None => {
                clock_note = Some(
                    missing_clock_line(p)
                        .or_else(|| {
                            pts.iter().flatten().find_map(|rp| rp.clock.err()).map(|e| reason_text(e).to_string())
                        })
                        .unwrap_or_else(|| "clock missing on some repeats".to_string()),
                );
            }
        }
        let eff: Option<Vec<(u32, f64)>> = usable
            .iter()
            .zip(&pts)
            .map(|(u, rp)| match rp.and_then(|rp| rp.ops_per_mhz) {
                Some(v) if v.is_finite() && v > 0.0 => Some((*u, v)),
                _ => None,
            })
            .collect();
        if let Some(v) = eff {
            efficiency = trend(&xy(&v), params);
        }
    }
    let kind = match throughput {
        Some((_, DriftVerdict::Down)) => Some(if !clock_applicable {
            DriftKind::ClockUnknown
        } else {
            match clock {
                Some(c) if c.total_pct >= -params.clock_tol_pct => DriftKind::SameClock,
                Some(_) => DriftKind::ClockDriven,
                None => DriftKind::ClockUnknown,
            }
        }),
        _ => None,
    };
    let workload_class = workload_id.split('.').next().unwrap_or(workload_id).to_string();
    RunDrift {
        usable,
        excluded,
        throughput,
        clock,
        efficiency,
        clock_note,
        points_loaded,
        clock_applicable,
        gpu,
        clock_name: reference_clock_name(workload_id),
        workload_class,
        kind,
    }
}

fn excluded_suffix(d: &RunDrift) -> String {
    if d.excluded.is_empty() {
        return String::new();
    }
    let v: Vec<String> = d.excluded.iter().map(|r| (r + 1).to_string()).collect();
    format!(" (excluded repeats: {})", v.join(", "))
}

/// Warning sentence when a confirmed drop was found.
pub fn drift_warning(d: &RunDrift) -> Option<String> {
    let kind = d.kind?;
    let (tr, _) = d.throughput?;
    let x = tr.total_pct.abs();
    let n = d.usable.len();
    let k = d.clock_name;
    let eff = d.efficiency.map(|e| format!("ops/MHz {:+.1}%", e.total_pct));
    let mut s = match (kind, d.clock) {
        (DriftKind::ClockDriven, Some(c)) => {
            let tail = match &eff {
                Some(e) => format!("throttling or clock stretching; {e}"),
                None => "throttling or clock stretching".to_string(),
            };
            format!("Throughput fell {x:.1}% across {n} repeats, tracking a {:.1}% drop in {k} ({tail})", c.total_pct.abs())
        }
        (DriftKind::SameClock, _) => {
            let mid = match &eff {
                Some(e) => format!(" ({e})"),
                None => String::new(),
            };
            format!("Throughput fell {x:.1}% across {n} repeats at a steady {k}{mid}: not explained by the clock")
        }
        _ => {
            let why = if !d.clock_applicable {
                format!("no reference clock for {} workloads", d.workload_class)
            } else if d.points_loaded {
                format!("clock not available: {}", d.clock_note.as_deref().unwrap_or("unknown"))
            } else {
                "clock not checked".to_string()
            };
            format!("Throughput fell {x:.1}% across {n} repeats ({why})")
        }
    };
    s.push_str(&excluded_suffix(d));
    Some(s)
}

/// Neutral line when there is no warning; None when a warning exists or the run has fewer than 2 repeats.
pub fn drift_summary(d: &RunDrift, total_repeats: usize) -> Option<String> {
    if total_repeats < 2 || drift_warning(d).is_some() {
        return None;
    }
    let n = d.usable.len();
    let mut s = match d.throughput {
        None => "Drift: needs ≥3 usable repeats".to_string(),
        Some((t, v)) => {
            let x = t.total_pct.abs();
            match v {
                DriftVerdict::DownUnconfirmed => {
                    format!("Throughput fell {x:.1}% across {n} repeats; not confirmed with {n} repeats (run more repeats)")
                }
                DriftVerdict::Up => format!("Throughput rose {x:.1}% across {n} repeats (warm-up?)"),
                DriftVerdict::UpUnconfirmed => format!("Throughput rose {x:.1}% across {n} repeats (not significant)"),
                DriftVerdict::Stable => {
                    format!("No drift across {n} repeats ({:+.1}%/repeat)", t.slope_pct_per_step)
                }
                DriftVerdict::Down => return None,
            }
        }
    };
    s.push_str(&excluded_suffix(d));
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ClockStats, NoClockReason, RepeatPoint};
    use engine::RepeatSummary;

    const HEAT: [f64; 5] = [100.0, 97.0, 96.0, 95.7, 95.6];
    const STEADY: [f64; 5] = [100.0, 100.5, 99.5, 100.0, 100.2];

    fn rep(i: u32, ops: f64, errors: u64) -> RepeatSummary {
        RepeatSummary { repeat: i, wall_ns: 1, busy_ns: 1, ops: 1, bytes: 0, ops_per_sec: ops, iterations: 1, errors }
    }

    fn summary_with(status: RunStatus, ys: &[f64]) -> RunSummary {
        RunSummary {
            status,
            wall_ns: 1,
            iterations: 1,
            errors: 0,
            repeats: ys.iter().enumerate().map(|(i, y)| rep(i as u32, *y, 0)).collect(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    fn summary(ys: &[f64]) -> RunSummary {
        summary_with(RunStatus::Completed, ys)
    }

    fn point(i: u32, ops: f64, mhz: Option<f64>) -> RepeatPoint {
        let clock = match mhz {
            Some(m) => Ok(ClockStats { mean_mhz: m, min_mhz: m, max_mhz: m, samples: 5 }),
            None => Err(NoClockReason::TooFewSamples),
        };
        RepeatPoint { repeat: i, ops_per_sec: ops, clock, ops_per_mhz: mhz.map(|m| ops / m) }
    }

    fn points(ys: &[f64], mhz: &[Option<f64>]) -> RunPoints {
        RunPoints {
            run_id: 1,
            label: None,
            repeats: ys.iter().zip(mhz).enumerate().map(|(i, (y, m))| point(i as u32, *y, *m)).collect(),
        }
    }

    fn dflt() -> DriftParams {
        DriftParams::default()
    }

    #[test]
    fn steady_has_summary_only() {
        let d = run_drift("cpu.int.alu", &summary(&STEADY), None, &dflt());
        assert!(drift_warning(&d).is_none());
        assert!(drift_summary(&d, 5).unwrap().starts_with("No drift across 5 repeats"));
        assert!(!needs_points(&d));
    }

    #[test]
    fn clock_driven() {
        let s = summary(&HEAT);
        let mhz = [4500.0, 4440.0, 4400.0, 4380.0, 4365.0].map(Some);
        let p = points(&HEAT, &mhz);
        let d = run_drift("cpu.int.alu", &s, Some(&p), &dflt());
        assert_eq!(d.kind, Some(DriftKind::ClockDriven));
        let w = drift_warning(&d).unwrap();
        assert!(w.contains("tracking a") && w.contains("drop in effective clock"), "{w}");
        assert!(w.contains("ops/MHz"), "{w}");
        assert!(drift_summary(&d, 5).is_none());
    }

    #[test]
    fn same_clock() {
        let s = summary(&HEAT);
        let mhz = [4500.0, 4510.0, 4495.0, 4505.0, 4500.0].map(Some);
        let p = points(&HEAT, &mhz);
        let d = run_drift("cpu.int.alu", &s, Some(&p), &dflt());
        assert_eq!(d.kind, Some(DriftKind::SameClock));
        let w = drift_warning(&d).unwrap();
        assert!(w.contains("at a steady effective clock (ops/MHz") && w.ends_with("not explained by the clock"), "{w}");
    }

    #[test]
    fn same_clock_without_efficiency_omits_ops_per_mhz() {
        let s = summary(&HEAT);
        let mhz = [4500.0; 5].map(Some);
        let mut p = points(&HEAT, &mhz);
        for r in &mut p.repeats {
            r.ops_per_mhz = None;
        }
        let d = run_drift("cpu.int.alu", &s, Some(&p), &dflt());
        let w = drift_warning(&d).unwrap();
        assert!(!w.contains("(ops/MHz") && w.contains("steady effective clock: not explained"), "{w}");
    }

    #[test]
    fn gpu_text_says_graphics_clock() {
        let s = summary(&HEAT);
        let p = points(&HEAT, &[Some(1800.0); 5]);
        let d = run_drift("gpu.compute", &s, Some(&p), &dflt());
        assert!(drift_warning(&d).unwrap().contains("steady graphics clock"));
    }

    #[test]
    fn gpu_vram_text_says_memory_clock() {
        let s = summary(&HEAT);
        let p = points(&HEAT, &[Some(14000.0); 5]);
        let d = run_drift("gpu.vram", &s, Some(&p), &dflt());
        assert!(drift_warning(&d).unwrap().contains("steady memory clock"));
    }

    #[test]
    fn points_none_is_clock_not_checked() {
        let d = run_drift("cpu.int.alu", &summary(&HEAT), None, &dflt());
        assert_eq!(d.kind, Some(DriftKind::ClockUnknown));
        assert!(needs_points(&d));
        assert!(drift_warning(&d).unwrap().ends_with("(clock not checked)"));
    }

    #[test]
    fn missing_clock_on_one_repeat() {
        let mut mhz = [Some(4500.0); 5];
        mhz[2] = None;
        let p = points(&HEAT, &mhz);
        let d = run_drift("cpu.int.alu", &summary(&HEAT), Some(&p), &dflt());
        assert_eq!(d.kind, Some(DriftKind::ClockUnknown));
        let w = drift_warning(&d).unwrap();
        assert!(w.contains("clock not available: run 1: no reference clock in 1/5 repeats"), "{w}");
    }

    #[test]
    fn errored_repeat_is_excluded_and_listed_one_based() {
        let mut s = summary(&[100.0, 50.0, 97.0, 96.0, 95.7, 95.6]);
        s.repeats[1].errors = 2;
        let d = run_drift("cpu.int.alu", &s, None, &dflt());
        assert_eq!(d.excluded, vec![1]);
        assert_eq!(d.usable.len(), 5);
        assert!(drift_warning(&d).unwrap().ends_with(" (excluded repeats: 2)"));
    }

    #[test]
    fn cancelled_drops_last_repeat() {
        let s = summary_with(RunStatus::Cancelled, &[100.0, 97.0, 96.0, 95.7, 10.0]);
        let d = run_drift("cpu.int.alu", &s, None, &dflt());
        assert_eq!(d.excluded, vec![4]);
        assert_eq!(d.usable, vec![0, 1, 2, 3]);
        assert!(drift_warning(&d).unwrap().contains("(excluded repeats: 5)"));
    }

    #[test]
    fn unconfirmed_drop_has_summary_not_warning() {
        let d = run_drift("cpu.int.alu", &summary(&[100.0, 95.0, 96.0]), None, &dflt());
        assert!(drift_warning(&d).is_none());
        assert!(drift_summary(&d, 3).unwrap().contains("not confirmed with 3 repeats"));
    }

    #[test]
    fn too_few_repeats() {
        let d = run_drift("cpu.int.alu", &summary(&[100.0, 90.0]), None, &dflt());
        assert_eq!(drift_summary(&d, 2).as_deref(), Some("Drift: needs ≥3 usable repeats"));
        let d = run_drift("cpu.int.alu", &summary(&[100.0]), None, &dflt());
        assert!(drift_summary(&d, 1).is_none());
    }

    #[test]
    fn summary_is_none_whenever_warning_is_some() {
        let d = run_drift("cpu.int.alu", &summary(&HEAT), None, &dflt());
        assert!(drift_warning(&d).is_some());
        assert!(drift_summary(&d, 5).is_none());
    }

    #[test]
    fn storage_has_no_reference_clock() {
        let p = points(&HEAT, &[Some(4500.0); 5]);
        let d = run_drift("storage.seq", &summary(&HEAT), Some(&p), &dflt());
        assert_eq!(d.kind, Some(DriftKind::ClockUnknown));
        assert!(!needs_points(&d));
        assert!(drift_warning(&d).unwrap().contains("(no reference clock for storage workloads)"));
    }
}
