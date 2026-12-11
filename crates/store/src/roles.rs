//! Per-role throughput of composite (sys.*) runs: each role's workers in the role's own unit, computed from the stored
//! iterations with the engine's formula and persisted in `derived_json` when the run finishes.

use crate::devices::{in_family, roles_of_json};
use crate::{NoClockReason, RepeatPoint, RunDetail, RunId, RunPoints, Store, StoreError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Throughput of one role per summary repeat. f64 fields are covered by `derived_is_finite`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleRepeat {
    /// Repeat index.
    pub repeat: u32,
    /// Sum over the role's workers of ops / busy seconds (the engine's per-repeat formula).
    pub ops_per_sec: f64,
    /// Ops of the role's workers in the repeat.
    pub ops: u64,
    /// Iterations of the role's workers in the repeat.
    pub iterations: u64,
}

/// Throughput of one role of a composite run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleThroughput {
    /// "gpu" | "mem" | "cpu".
    pub role: String,
    /// Sub-workload id.
    pub workload: String,
    /// First worker index running this role.
    pub first_worker: u32,
    /// Number of workers running this role.
    pub workers: u32,
    /// Unit of the role's ops.
    pub ops_unit: String,
    /// Exactly one entry per `summary.repeats` element, in summary order.
    pub repeats: Vec<RoleRepeat>,
}

impl RoleThroughput {
    /// The repeats' `ops_per_sec` in order.
    pub fn ops_per_sec(&self) -> Vec<f64> {
        self.repeats.iter().map(|r| r.ops_per_sec).collect()
    }
}

/// Per-repeat ops/s and reference clock of one clock-applicable role (cpu.* / gpu.* sub-workload) of a composite run.
#[derive(Debug, Clone, PartialEq)]
pub struct RolePoints {
    /// "cpu" | "gpu".
    pub role: String,
    /// Sub-workload id.
    pub workload: String,
    /// run_id/label of the run; repeats carry the ROLE's ops_per_sec, the role clock and role ops/MHz.
    pub points: RunPoints,
}

pub(crate) fn clock_applicable(workload: &str) -> bool {
    in_family(workload, "cpu.") || in_family(workload, "gpu.")
}

impl Store {
    /// Per-role throughput of a composite run. Ok(None) when the run has no roles (non-sys run, or devices_json
    /// without a valid roles[]) or no summary yet. Served from derived_json (roles Some and every role has exactly one
    /// entry per summary repeat), else scanned.
    pub fn role_throughput(&self, id: RunId) -> Result<Option<Vec<RoleThroughput>>, StoreError> {
        let detail = self.get_run(id)?;
        let Some(roles) = roles_of_json(detail.devices_json.as_deref()) else { return Ok(None) };
        let Some(summary) = self.summary(id)? else { return Ok(None) };
        if let Some(r) = crate::parse_derived(detail.derived_json.as_deref()).and_then(|d| d.roles)
            && r.len() == roles.len()
            && r.iter().all(|t| {
                t.repeats.len() == summary.repeats.len()
                    && t.repeats.iter().zip(&summary.repeats).all(|(a, b)| a.repeat == b.repeat)
            })
        {
            return Ok(Some(r));
        }
        self.scan_role_throughput(id, &detail, &summary)
    }

    /// One iteration pass (for_each_iteration_scan). Ok(None) iff roles_of_json(detail.devices_json) is None.
    // Changing this output? Bump DERIVED_VERSION (lib.rs).
    pub(crate) fn scan_role_throughput(
        &self,
        id: RunId,
        detail: &RunDetail,
        summary: &engine::RunSummary,
    ) -> Result<Option<Vec<RoleThroughput>>, StoreError> {
        let Some(roles) = roles_of_json(detail.devices_json.as_deref()) else { return Ok(None) };
        // (repeat, worker) -> (ops, busy ns, iterations)
        let mut acc: HashMap<(i64, i64), (u128, u128, u64)> = HashMap::new();
        self.for_each_iteration_scan::<StoreError>(id, |it| {
            let e = acc.entry((it.repeat, it.worker)).or_insert((0, 0, 0));
            e.0 += u128::from(it.ops.max(0).unsigned_abs());
            e.1 += u128::from(it.duration_ns.max(0).unsigned_abs());
            e.2 += 1;
            Ok(())
        })?;
        let out = roles
            .iter()
            .map(|role| {
                let first = i64::from(role.first_worker);
                let end = first + i64::from(role.workers);
                let repeats = summary
                    .repeats
                    .iter()
                    .map(|rs| {
                        let mut ops_per_sec = 0.0;
                        let (mut ops, mut iterations) = (0u128, 0u64);
                        for w in first..end {
                            let Some(&(o, dur, n)) = acc.get(&(i64::from(rs.repeat), w)) else { continue };
                            if dur > 0 {
                                ops_per_sec += o as f64 / (dur as f64 / 1e9);
                            }
                            ops += o;
                            iterations += n;
                        }
                        RoleRepeat {
                            repeat: rs.repeat,
                            ops_per_sec,
                            ops: u64::try_from(ops).unwrap_or(u64::MAX),
                            iterations,
                        }
                    })
                    .collect();
                RoleThroughput {
                    role: role.role.clone(),
                    workload: role.workload.clone(),
                    first_worker: role.first_worker,
                    workers: role.workers,
                    ops_unit: role.ops_unit.clone(),
                    repeats,
                }
            })
            .collect();
        Ok(Some(out))
    }

    /// Per-repeat throughput and reference clock of the clock-applicable roles (cpu.* / gpu.* sub-workloads) of a
    /// composite run, in roles order (may be empty). Ok(None) when the run has no roles, no summary or no summary
    /// repeats. Clocks are served from derived_json when it holds a valid entry per applicable role, else scanned.
    pub fn role_points(&self, id: RunId) -> Result<Option<Vec<RolePoints>>, StoreError> {
        let detail = self.get_run(id)?;
        if roles_of_json(detail.devices_json.as_deref()).is_none() {
            return Ok(None);
        }
        let Some(summary) = self.summary(id)? else { return Ok(None) };
        if summary.repeats.is_empty() {
            return Ok(None);
        }
        let Some(tp) = self.role_throughput(id)? else { return Ok(None) };
        let applicable: Vec<&RoleThroughput> = tp.iter().filter(|t| clock_applicable(&t.workload)).collect();
        let persisted = crate::parse_derived(detail.derived_json.as_deref()).and_then(|d| d.role_clocks).filter(|rc| {
            // Exactly one entry per applicable role, each with exactly one clock per summary repeat.
            applicable.iter().all(|t| {
                let mut entries = rc.iter().filter(|c| c.role == t.role);
                entries.next().is_some_and(|c| {
                    entries.next().is_none()
                        && c.repeat_clocks.len() == summary.repeats.len()
                        && summary
                            .repeats
                            .iter()
                            .all(|rs| c.repeat_clocks.iter().filter(|k| k.repeat == rs.repeat).count() == 1)
                })
            })
        });
        let role_clocks = match persisted {
            Some(rc) => rc,
            None => self.scan_derived(id, &detail, Some(&summary), false)?.role_clocks.unwrap_or_default(),
        };
        let out = applicable
            .into_iter()
            .map(|t| {
                let clocks = role_clocks.iter().find(|c| c.role == t.role);
                let mut repeats: Vec<RepeatPoint> = t
                    .repeats
                    .iter()
                    .map(|rr| {
                        let clock = clocks
                            .and_then(|c| c.repeat_clocks.iter().find(|k| k.repeat == rr.repeat))
                            .map_or(Err(NoClockReason::NoIterations), |k| k.clock);
                        let ops_per_mhz = match &clock {
                            Ok(c) if c.mean_mhz > 0.0 => Some(rr.ops_per_sec / c.mean_mhz),
                            _ => None,
                        };
                        RepeatPoint { repeat: rr.repeat, ops_per_sec: rr.ops_per_sec, clock, ops_per_mhz }
                    })
                    .collect();
                repeats.sort_by_key(|p| p.repeat);
                RolePoints {
                    role: t.role.clone(),
                    workload: t.workload.clone(),
                    points: RunPoints { run_id: id, label: detail.row.label.clone(), repeats },
                }
            })
            .collect();
        Ok(Some(out))
    }
}
