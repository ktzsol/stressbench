//! Within-run repeat drift: throughput trend across the repeats of ONE run, classified against the per-repeat
//! reference clock (see `regression`). Pure; recomputed on read, nothing is persisted.

use crate::regression::{missing_clock_line, reason_text, reference_clock_name};
use crate::{RolePoints, RoleThroughput, RunPoints, is_gpu_workload};
use analysis::drift::{DriftParams, DriftVerdict, Trend, classify, trend};
use engine::{RunStatus, RunSummary};
use std::collections::HashMap;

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

/// (usable, excluded, (repeat, ops)) of a run; a repeat with run-level errors, a non-finite / non-positive value
/// or (for a partial run) the last repeat is excluded.
fn usable_series(
    summary: &RunSummary,
    ops_of: impl Fn(&engine::RepeatSummary) -> f64,
) -> (Vec<u32>, Vec<u32>, Vec<(u32, f64)>) {
    let mut cands: Vec<&engine::RepeatSummary> = summary.repeats.iter().collect();
    cands.sort_by_key(|r| r.repeat);
    let partial_last = !matches!(summary.status, RunStatus::Completed | RunStatus::CompletedWithErrors);
    let last = cands.len().saturating_sub(1);
    let mut usable = Vec::new();
    let mut excluded = Vec::new();
    let mut ops: Vec<(u32, f64)> = Vec::new();
    for (i, r) in cands.iter().enumerate() {
        let y = ops_of(r);
        let bad = r.errors > 0 || !(y.is_finite() && y > 0.0) || (partial_last && i == last);
        if bad {
            excluded.push(r.repeat);
        } else {
            usable.push(r.repeat);
            ops.push((r.repeat, y));
        }
    }
    (usable, excluded, ops)
}

/// Clock and ops/MHz fits over the `usable` repeats of `p`, and why the clock fit is missing: (clock, efficiency,
/// clock_note).
fn clock_fits(usable: &[u32], p: &RunPoints, params: &DriftParams) -> (Option<Trend>, Option<Trend>, Option<String>) {
    let xy = |v: &[(u32, f64)]| v.iter().map(|(r, y)| (*r as f64, *y)).collect::<Vec<_>>();
    let (mut clock, mut efficiency, mut clock_note) = (None, None, None);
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
                    .or_else(|| pts.iter().flatten().find_map(|rp| rp.clock.err()).map(|e| reason_text(e).to_string()))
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
    (clock, efficiency, clock_note)
}

/// Why throughput fell: Some only for a Down verdict.
fn kind_of(
    throughput: Option<(Trend, DriftVerdict)>,
    clock_applicable: bool,
    clock: Option<Trend>,
    params: &DriftParams,
) -> Option<DriftKind> {
    match throughput {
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
    }
}

/// Drift of one run. `points` = `Store::repeat_points` for stored runs, None for live/unstored runs.
pub fn run_drift(workload_id: &str, summary: &RunSummary, points: Option<&RunPoints>, params: &DriftParams) -> RunDrift {
    let (usable, excluded, ops) = usable_series(summary, |r| r.ops_per_sec);
    let clock_applicable = crate::roles::clock_applicable(workload_id);
    let gpu = is_gpu_workload(workload_id);
    let xy = |v: &[(u32, f64)]| v.iter().map(|(r, y)| (*r as f64, *y)).collect::<Vec<_>>();
    let throughput = trend(&xy(&ops), params).map(|t| (t, classify(&t, params)));

    let (mut clock, mut efficiency, mut clock_note) = (None, None, None);
    let points_loaded = points.is_some();
    if let (Some(p), true) = (points, clock_applicable) {
        (clock, efficiency, clock_note) = clock_fits(&usable, p, params);
    }
    let kind = kind_of(throughput, clock_applicable, clock, params);
    // A benchmark is of its family's class ("cpu" for `bench.cpu`).
    let workload_class = analysis::bench::family_prefix(workload_id).trim_end_matches('.').to_string();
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
    warning_text(d)
}

fn warning_text(d: &RunDrift) -> Option<String> {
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
            let why = if !d.clock_applicable && d.workload_class == "sys" {
                "mixed-unit total; see per-role drift".to_string()
            } else if !d.clock_applicable {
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
                    format!("Throughput fell {x:.1}% across {n} repeats (not significant; run more repeats)")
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

/// Drift of one role of a composite (sys.*) run; cpu./gpu. roles are classified with their reference clock when
/// their points are given.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleDrift {
    /// "gpu" | "mem" | "cpu" (RoleThroughput.role).
    pub role: String,
    /// Sub-workload id (RoleThroughput.workload).
    pub workload: String,
    pub drift: RunDrift,
}

/// One RoleDrift per role, in `roles` order. `points` = `Store::role_points` (None = not loaded: a cpu./gpu. role's
/// drop then reads "clock not checked"); never loads anything itself.
pub fn role_drifts(
    summary: &RunSummary,
    roles: &[RoleThroughput],
    points: Option<&[RolePoints]>,
    params: &DriftParams,
) -> Vec<RoleDrift> {
    roles
        .iter()
        .map(|role| {
            let lookup: HashMap<u32, f64> = role.repeats.iter().map(|r| (r.repeat, r.ops_per_sec)).collect();
            let (usable, excluded, ops) =
                usable_series(summary, |r| lookup.get(&r.repeat).copied().unwrap_or(f64::NAN));
            let xy = ops.iter().map(|(r, y)| (*r as f64, *y)).collect::<Vec<_>>();
            let throughput = trend(&xy, params).map(|t| (t, classify(&t, params)));
            let clock_applicable = crate::roles::clock_applicable(&role.workload);
            let rp = points.and_then(|ps| ps.iter().find(|p| p.role == role.role));
            let points_loaded = rp.is_some();
            let (mut clock, mut efficiency, mut clock_note) = (None, None, None);
            if clock_applicable && let Some(rp) = rp {
                (clock, efficiency, clock_note) = clock_fits(&usable, &rp.points, params);
            }
            let kind = kind_of(throughput, clock_applicable, clock, params);
            let workload_class = role.workload.split('.').next().unwrap_or(&role.workload).to_string();
            RoleDrift {
                role: role.role.clone(),
                workload: role.workload.clone(),
                drift: RunDrift {
                    usable,
                    excluded,
                    throughput,
                    clock,
                    efficiency,
                    clock_note,
                    points_loaded,
                    clock_applicable,
                    gpu: is_gpu_workload(&role.workload),
                    clock_name: reference_clock_name(&role.workload),
                    workload_class,
                    kind,
                },
            }
        })
        .collect()
}

/// True when any role's confirmed drop should be classified with `Store::role_points`.
pub fn role_needs_points(ds: &[RoleDrift]) -> bool {
    ds.iter().any(|d| needs_points(&d.drift))
}

/// "<role> role (<workload>): " + the warning sentence; None when no confirmed drop.
pub fn role_drift_warning(d: &RoleDrift) -> Option<String> {
    warning_text(&d.drift).map(|w| format!("{} role ({}): {w}", d.role, d.workload))
}

/// "<role> role (<workload>): " + the neutral line; None per drift_summary's rules.
pub fn role_drift_summary(d: &RoleDrift, total_repeats: usize) -> Option<String> {
    d.drift.throughput?;
    drift_summary(&d.drift, total_repeats).map(|s| format!("{} role ({}): {s}", d.role, d.workload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ClockStats, NoClockReason, RepeatPoint};
    use engine::RepeatSummary;

    const HEAT: [f64; 5] = [100.0, 97.0, 96.0, 95.7, 95.6];
    const STEADY: [f64; 5] = [100.0, 100.5, 99.5, 100.0, 100.2];

    fn rep(i: u32, ops: f64, errors: u64) -> RepeatSummary {
        RepeatSummary {
            repeat: i,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: ops,
            iterations: 1,
            errors,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        }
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
        assert!(drift_summary(&d, 3).unwrap().contains("across 3 repeats (not significant; run more repeats)"));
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
        let d = run_drift("storage.throughput", &summary(&HEAT), Some(&p), &dflt());
        assert_eq!(d.kind, Some(DriftKind::ClockUnknown));
        assert!(!needs_points(&d));
        assert!(drift_warning(&d).unwrap().contains("(no reference clock for storage workloads)"));
    }

    fn role(name: &str, workload: &str, ys: &[f64]) -> crate::RoleThroughput {
        crate::RoleThroughput {
            role: name.to_string(),
            workload: workload.to_string(),
            first_worker: 0,
            workers: 1,
            ops_unit: "ops".to_string(),
            repeats: ys
                .iter()
                .enumerate()
                .map(|(i, y)| crate::RoleRepeat { repeat: i as u32, ops_per_sec: *y, ops: 1, iterations: 1 })
                .collect(),
        }
    }

    #[test]
    fn role_drift_flags_falling_role_only() {
        let s = summary(&STEADY);
        let roles = [role("cpu", "cpu.heat", &HEAT), role("mem", "mem.stability", &STEADY)];
        let ds = role_drifts(&s, &roles, None, &dflt());
        assert_eq!(ds.len(), 2);
        let w = role_drift_warning(&ds[0]).unwrap();
        assert!(w.starts_with("cpu role (cpu.heat): Throughput fell"), "{w}");
        assert!(w.ends_with("(clock not checked)"), "{w}");
        assert!(role_drift_warning(&ds[1]).is_none());
        let l = role_drift_summary(&ds[1], 5).unwrap();
        assert!(l.starts_with("mem role (mem.stability): No drift"), "{l}");
    }

    #[test]
    fn role_drift_mem_drop_has_no_clock_text() {
        let s = summary(&STEADY);
        let ds = role_drifts(&s, &[role("mem", "mem.stability", &HEAT)], None, &dflt());
        let w = role_drift_warning(&ds[0]).unwrap();
        assert!(w.contains("no reference clock for mem workloads") && !w.contains("per-role clock"), "{w}");
    }

    #[test]
    fn role_drift_summary_silent_below_three_usable() {
        let s = summary(&[100.0, 90.0]);
        let roles = [role("cpu", "cpu.heat", &[100.0, 90.0]), role("mem", "mem.stability", &[100.0, 90.0])];
        for d in role_drifts(&s, &roles, None, &dflt()) {
            assert!(role_drift_summary(&d, 2).is_none());
        }
    }

    #[test]
    fn role_drift_excludes_run_error_repeat_and_partial_last() {
        let mut s = summary_with(RunStatus::Cancelled, &HEAT);
        s.repeats[1].errors = 1;
        let ds = role_drifts(&s, &[role("cpu", "cpu.heat", &HEAT)], None, &dflt());
        assert_eq!(ds[0].drift.excluded, vec![1, 4]);
        assert_eq!(ds[0].drift.usable, vec![0, 2, 3]);
    }

    #[test]
    fn role_drift_missing_role_entry_is_excluded() {
        let s = summary(&HEAT);
        let mut r = role("cpu", "cpu.heat", &HEAT);
        r.repeats.retain(|x| x.repeat != 2);
        let ds = role_drifts(&s, &[r], None, &dflt());
        assert_eq!(ds[0].drift.excluded, vec![2]);
        assert_eq!(ds[0].drift.usable.len(), 4);
    }

    #[test]
    fn a_benchmark_drifts_like_its_family() {
        for (id, clock, gpu, class) in [
            ("bench.cpu", true, false, "cpu"),
            ("bench.gpu", true, true, "gpu"),
            ("bench.memory", false, false, "mem"),
            ("bench.storage", false, false, "storage"),
        ] {
            let d = run_drift(id, &summary(&HEAT), None, &dflt());
            assert_eq!((d.clock_applicable, d.gpu, d.workload_class.as_str()), (clock, gpu, class), "{id}");
        }
    }

    #[test]
    fn sys_total_warning_points_to_roles() {
        let d = run_drift("sys.power", &summary(&HEAT), None, &dflt());
        let w = drift_warning(&d).unwrap();
        assert!(w.contains("mixed-unit total; see per-role drift") && !w.contains("no reference clock"), "{w}");
    }

    fn role_pts(name: &str, workload: &str, ys: &[f64], mhz: &[f64]) -> RolePoints {
        RolePoints {
            role: name.to_string(),
            workload: workload.to_string(),
            points: points(ys, &mhz.iter().copied().map(Some).collect::<Vec<_>>()),
        }
    }

    #[test]
    fn role_drift_cpu_steady_clock_is_same_clock() {
        let s = summary(&STEADY);
        let roles = [role("cpu", "cpu.heat", &HEAT)];
        let rp = [role_pts("cpu", "cpu.heat", &HEAT, &[4500.0; 5])];
        let ds = role_drifts(&s, &roles, Some(&rp), &dflt());
        assert_eq!(ds[0].drift.kind, Some(DriftKind::SameClock));
        assert!(ds[0].drift.points_loaded);
        let w = role_drift_warning(&ds[0]).unwrap();
        assert!(w.starts_with("cpu role (cpu.heat): ") && w.contains("steady effective clock"), "{w}");
    }

    #[test]
    fn role_drift_cpu_falling_clock_is_clock_driven() {
        let s = summary(&STEADY);
        let roles = [role("cpu", "cpu.heat", &HEAT)];
        let rp = [role_pts("cpu", "cpu.heat", &HEAT, &[4500.0, 4440.0, 4400.0, 4380.0, 4365.0])];
        let ds = role_drifts(&s, &roles, Some(&rp), &dflt());
        assert_eq!(ds[0].drift.kind, Some(DriftKind::ClockDriven));
        assert!(role_drift_warning(&ds[0]).unwrap().contains("drop in effective clock"));
    }

    #[test]
    fn role_drift_gpu_role_says_graphics_clock() {
        let s = summary(&STEADY);
        let roles = [role("gpu", "gpu.power", &HEAT)];
        let rp = [role_pts("gpu", "gpu.power", &HEAT, &[1800.0; 5])];
        let ds = role_drifts(&s, &roles, Some(&rp), &dflt());
        assert!(ds[0].drift.gpu);
        assert!(role_drift_warning(&ds[0]).unwrap().contains("steady graphics clock"));
    }

    #[test]
    fn role_needs_points_only_for_down_clock_roles() {
        let s = summary(&STEADY);
        let down = |name: &str, wl: &str| role_drifts(&s, &[role(name, wl, &HEAT)], None, &dflt());
        assert!(role_needs_points(&down("cpu", "cpu.heat")));
        assert!(role_needs_points(&down("gpu", "gpu.power")));
        assert!(!role_needs_points(&down("mem", "mem.stability")));
        assert!(!role_needs_points(&role_drifts(&s, &[role("cpu", "cpu.heat", &STEADY)], None, &dflt())));
    }
}
