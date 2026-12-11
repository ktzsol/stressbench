//! Per-core quality map of one pinned `cpu.*` run, computed on read from the stored iterations, telemetry and events.
use crate::devices::roles_of_json;
use crate::{RunDetail, RunId, ScanIter, Store, StoreError, TelemetryRow};
use engine::RunEvent;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use telemetry::hwerr::HwComponent;

/// Minimum covered telemetry ticks before a per-core channel mean (and stretch) is reported.
pub const MIN_CORE_SAMPLES: u32 = 3;
/// A telemetry interval counts for a core when that core's thread-0 iterations cover at least this fraction of it.
pub const CORE_TICK_COVER: f64 = 0.9;
/// Stretch at or above this percentage marks a core `Stretched` (heuristic; tune after live data).
pub const STRETCH_FLAG_PCT: f64 = 1.0;

/// Mean/min/max of one per-core channel over the covered ticks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelStats {
    /// Mean.
    pub mean: f64,
    /// Minimum.
    pub min: f64,
    /// Maximum.
    pub max: f64,
    /// Number of covered ticks that carried a value.
    pub samples: u32,
}

/// Overall judgement of one core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoreVerdict {
    /// Verify, workload or hardware errors attributed to the core.
    Errors,
    /// The run was interrupted while this core was loaded.
    Suspect,
    /// Active clock below the requested clock by at least [`STRETCH_FLAG_PCT`].
    Stretched,
    /// Tested without findings.
    Clean,
    /// No iterations ran on the core.
    NotTested,
}

/// Quality figures of one topology core.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreQuality {
    /// `platform::Core::id`.
    pub core: u32,
    /// Cache-domain id (CCD/CCX proxy).
    pub l3: Option<u32>,
    /// Iterations on any LP of this core.
    pub iterations: u64,
    /// Sum of the iteration durations.
    pub busy_ns: u64,
    /// Operations performed.
    pub ops: u64,
    /// Operations per busy second; None when `busy_ns == 0`.
    pub ops_per_sec: Option<f64>,
    /// Sum of `VerifyFailed.errors` with an LP on this core.
    pub verify_errors: u64,
    /// Count of those `VerifyFailed` events.
    pub verify_failures: u64,
    /// Count of `WorkloadError` events with an LP on this core.
    pub workload_errors: u64,
    /// Counted core hardware errors with an LP on this core.
    pub hw_errors: u64,
    /// `{amd|intel}.core{N}_active_clock` over covered ticks.
    pub active_clock: Option<ChannelStats>,
    /// `amd.core{N}_req_clock` over covered ticks (AMD only; Intel's `_ratio_clock` is not a requested clock).
    pub req_clock: Option<ChannelStats>,
    /// `(1 - active/requested) * 100` over covered ticks carrying both; None when not computable.
    pub stretch_pct: Option<f64>,
    /// `{amd|intel}.core{N}_vid` (V).
    pub vid: Option<ChannelStats>,
    /// `{amd|intel}.core{N}_power` (W).
    pub power: Option<ChannelStats>,
    /// The run was interrupted while this core was loaded.
    pub suspect: bool,
}

impl CoreQuality {
    /// True when any iteration ran on the core.
    pub fn tested(&self) -> bool {
        self.iterations > 0
    }

    /// Errors (any verify/workload/hw error) > Suspect > NotTested (no iterations) > Stretched > Clean.
    pub fn verdict(&self) -> CoreVerdict {
        if self.verify_errors > 0 || self.verify_failures > 0 || self.workload_errors > 0 || self.hw_errors > 0 {
            CoreVerdict::Errors
        } else if self.suspect {
            CoreVerdict::Suspect
        } else if !self.tested() {
            CoreVerdict::NotTested
        } else if self.stretch_pct.is_some_and(|s| s >= STRETCH_FLAG_PCT) {
            CoreVerdict::Stretched
        } else {
            CoreVerdict::Clean
        }
    }
}

/// Errors that could not be attributed to a core.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Unattributed {
    /// Verify errors without a core.
    pub verify_errors: u64,
    /// Workload errors without a core.
    pub workload_errors: u64,
    /// Counted hardware errors that are not core errors with a known LP (memory, uncore, unknown LP).
    pub hw_errors: u64,
}

/// Per-core quality map of one run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreMap {
    /// Run id.
    pub run_id: RunId,
    /// Workload id.
    pub workload_id: String,
    /// `pinning` of the stored spec (e.g. "core_cycle"), None if absent.
    pub pinning: Option<String>,
    /// The run status is `interrupted`.
    pub interrupted: bool,
    /// Every topology core, ascending id.
    pub cores: Vec<CoreQuality>,
    /// Errors without a core.
    pub unattributed: Unattributed,
    /// Suspect cores of an interrupted core-cycle run (empty, 1 or 2): the core loaded last and, when its dwell had
    /// completed, the next core in the cycle. Every listed core has `suspect = true`.
    pub suspect_cores: Vec<u32>,
    /// Any `amd.core*_req_clock` telemetry row exists in the run.
    pub has_req_clock: bool,
    /// Error events whose stored JSON could not be read (not counted).
    pub skipped_events: u64,
}

/// Verdict label used by the CLI and the report.
pub fn core_verdict_text(v: CoreVerdict) -> &'static str {
    match v {
        CoreVerdict::Errors => "errors",
        CoreVerdict::Suspect => "suspect",
        CoreVerdict::Stretched => "stretched",
        CoreVerdict::Clean => "clean",
        CoreVerdict::NotTested => "not tested",
    }
}

/// Warning text for the suspect cores; None when empty.
pub fn core_suspect_text(cores: &[u32]) -> Option<String> {
    match cores {
        [] => None,
        [a] => Some(format!("suspect core {a}: the run was interrupted while this core was loaded")),
        [a, b, ..] => {
            Some(format!("suspect core {a} or {b}: the run stopped at a core switch (core {a} had completed its dwell)"))
        }
    }
}

/// Parses the stored system JSON. None → no system; bad JSON → Err.
pub(crate) fn parse_system(system_json: Option<&str>) -> Result<Option<engine::SystemInfo>, StoreError> {
    match system_json {
        Some(j) => Ok(Some(serde_json::from_str(j)?)),
        None => Ok(None),
    }
}

/// LP → core id; every LP of a core (SMT siblings included) maps to it.
pub(crate) fn lp_core_map(sys: Option<&engine::SystemInfo>) -> HashMap<(u16, u8), u32> {
    let mut m = HashMap::new();
    if let Some(sys) = sys {
        for c in &sys.topology.cores {
            for lp in &c.lps {
                m.insert((lp.group, lp.number), c.id);
            }
        }
    }
    m
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Active,
    Req,
    Vid,
    Power,
}

/// `{amd|intel}.core{N}_{active_clock|req_clock|vid|power}` → (N, kind).
fn core_channel(id: &str) -> Option<(u32, Kind)> {
    let rest = id.strip_prefix("amd.core").or_else(|| id.strip_prefix("intel.core"))?;
    let (n, suffix) = rest.split_once('_')?;
    let kind = match suffix {
        "active_clock" => Kind::Active,
        "req_clock" => Kind::Req,
        "vid" => Kind::Vid,
        "power" => Kind::Power,
        _ => return None,
    };
    Some((n.parse().ok()?, kind))
}

fn stats(vals: Option<&BTreeMap<i64, f64>>, covered: &[i64]) -> Option<ChannelStats> {
    let vals = vals?;
    let xs: Vec<f64> = covered.iter().filter_map(|t| vals.get(t).copied()).collect();
    let n = u32::try_from(xs.len()).ok()?;
    if n < MIN_CORE_SAMPLES {
        return None;
    }
    let sum: f64 = xs.iter().sum();
    let min = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some(ChannelStats { mean: sum / f64::from(n), min, max, samples: n })
}

/// `(1 - mean(active)/mean(req)) * 100` over covered ticks where both are present.
fn stretch(active: Option<&BTreeMap<i64, f64>>, req: Option<&BTreeMap<i64, f64>>, covered: &[i64]) -> Option<f64> {
    let (a, r) = (active?, req?);
    let pairs: Vec<(f64, f64)> = covered.iter().filter_map(|t| Some((*a.get(t)?, *r.get(t)?))).collect();
    if pairs.len() < MIN_CORE_SAMPLES as usize {
        return None;
    }
    let n = pairs.len() as f64;
    let ma = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let mr = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    (mr > 0.0).then(|| (1.0 - ma / mr) * 100.0)
}

/// Core order of a `core_cycle` run: spec "cores", else (engine `select_cores`) topology order of cores with LPs.
fn cycle_order(spec: &serde_json::Value, sys: &engine::SystemInfo) -> Vec<u32> {
    let mut order: Vec<u32> = spec["cores"]
        .as_array()
        .map(|v| v.iter().filter_map(|c| c.as_u64().and_then(|c| u32::try_from(c).ok())).collect())
        .unwrap_or_default();
    if order.is_empty() {
        order = sys.topology.cores.iter().filter(|c| !c.lps.is_empty()).map(|c| c.id).collect();
    }
    order
}

/// First core of the cycle: the stored initial affinity (`[cycle[0]]`) when it maps to a core, else the order's first.
fn first_cycle_core(affinity_json: Option<&str>, lp_core: &HashMap<(u16, u8), u32>, order: &[u32]) -> Option<u32> {
    affinity_json
        .and_then(|j| serde_json::from_str::<Vec<platform::LogicalProcessor>>(j).ok())
        .and_then(|v| v.first().and_then(|lp| lp_core.get(&(lp.group, lp.number)).copied()))
        .or_else(|| order.first().copied())
}

impl Store {
    /// Per-core quality map of a stored pinned `cpu.*` run, or of the CPU role's workers of a pinned `sys.*` run.
    /// `Ok(None)` when the run is neither (a sys run needs a `cpu.*` CPU role), has no system topology, or no
    /// iteration carries an LP that maps to a topology core (unpinned run). Interrupted `core_cycle` runs are excluded
    /// from that last case: they always get a map (possibly with no tested core and only a suspect first core).
    ///
    /// Served from `runs.derived_json` when a finished run stored it; otherwise scanned live.
    pub fn core_map(&self, id: RunId) -> Result<Option<CoreMap>, StoreError> {
        let detail = self.get_run(id)?;
        if let Some(d) = crate::parse_derived(detail.derived_json.as_deref()) {
            // The stored run_id is stale after a bundle import, which renumbers runs.
            return Ok(d.core_map.map(|mut m| {
                m.run_id = id;
                m
            }));
        }
        self.scan_core_map(id)
    }

    // Changing this output? Bump DERIVED_VERSION (lib.rs).
    pub(crate) fn scan_core_map(&self, id: RunId) -> Result<Option<CoreMap>, StoreError> {
        let detail = self.get_run(id)?;
        Ok(self.scan_derived(id, &detail, None, true)?.core_map)
    }
}

/// Current same-LP segment per (repeat, worker): (core, seg_start, seg_end, lp).
type Seg = (u32, i64, i64, (u16, u8));
/// (repeat, worker, lp, end) of the previous row.
type LpKey = Option<(i64, i64)>;

/// Streaming state of the core-map scan, fed by `Store::scan_derived`: telemetry rows, then iteration rows, then
/// `finish` (events, suspects).
pub(crate) struct CoreMapScan {
    id: RunId,
    /// Workers whose iterations feed the map: None = all (`cpu.*`); a sys run's CPU role's range.
    workers: Option<std::ops::Range<i64>>,
    workload_id: String,
    affinity_json: Option<String>,
    sys: engine::SystemInfo,
    spec: serde_json::Value,
    pinning: Option<String>,
    interrupted: bool,
    cycle_interrupted: bool,
    lp_core: HashMap<(u16, u8), u32>,
    cores: Vec<CoreQuality>,
    idx_of: HashMap<u32, usize>,
    thread0: HashMap<(u16, u8), u32>,
    ticks: Vec<i64>,
    vals: HashMap<(u32, Kind), BTreeMap<i64, f64>>,
    has_req_clock: bool,
    cover: Vec<Vec<(u32, i64)>>,
    any_mapped: bool,
    segs: HashMap<(i64, i64), Seg>,
    prev: Option<(i64, i64, LpKey, i64)>,
    /// The longest gap between one worker's consecutive iterations (same repeat, worker, lp) that still counts as busy:
    /// half the shortest scheduled idle, so verify/bookkeeping gaps inside a load window are still bridged but a
    /// scheduled idle (and a worker parked waiting for the others before an idle, when that wait is longer) is not.
    /// Accepted trade-off: on a scheduled run, a workload whose verify gaps reach the threshold (1 ms at the default
    /// 2 ms shortest idle) loses those ticks when the gaps exceed 10% of a tick.
    bridge_max_ns: i64,
}

impl CoreMapScan {
    /// `Ok(None)` when the run has no core map (not `cpu.*` or a sys run with a CPU role, no topology, unpinned).
    pub(crate) fn new(id: RunId, detail: &RunDetail) -> Result<Option<Self>, StoreError> {
        let workers = if crate::devices::in_family(&detail.row.workload_id, "cpu.") {
            None
        } else if detail.row.workload_id.starts_with("sys.") {
            let roles = roles_of_json(detail.devices_json.as_deref());
            match roles.iter().flatten().find(|r| r.role == "cpu" && r.workload.starts_with("cpu.")) {
                Some(r) => Some(i64::from(r.first_worker)..i64::from(r.first_worker) + i64::from(r.workers)),
                None => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        let Some(sys) = parse_system(detail.system_json.as_deref())? else { return Ok(None) };
        let spec: serde_json::Value = serde_json::from_str(&detail.spec_json).unwrap_or_default();
        let bridge_max_ns = if spec["load_schedule"].is_null() {
            i64::MAX
        } else {
            let idle_ms = spec["load_schedule"]["idle_ms"].as_array();
            let min_idle_ms = idle_ms.and_then(|a| a.iter().filter_map(|v| v.as_u64()).min());
            min_idle_ms.map_or(0, |m| i64::try_from(m.saturating_mul(1_000_000) / 2).unwrap_or(i64::MAX))
        };
        let pinning = spec["pinning"].as_str().map(str::to_owned);
        if pinning.as_deref() == Some("none") {
            return Ok(None);
        }
        let interrupted = detail.row.status.as_deref() == Some(crate::INTERRUPTED);
        let cycle_interrupted = interrupted && pinning.as_deref() == Some("core_cycle");
        let lp_core = lp_core_map(Some(&sys));
        let mut topo: Vec<&platform::Core> = sys.topology.cores.iter().collect();
        topo.sort_by_key(|c| c.id);
        let cores: Vec<CoreQuality> = topo
            .iter()
            .map(|c| CoreQuality {
                core: c.id,
                l3: c.l3,
                iterations: 0,
                busy_ns: 0,
                ops: 0,
                ops_per_sec: None,
                verify_errors: 0,
                verify_failures: 0,
                workload_errors: 0,
                hw_errors: 0,
                active_clock: None,
                req_clock: None,
                stretch_pct: None,
                vid: None,
                power: None,
                suspect: false,
            })
            .collect();
        let idx_of: HashMap<u32, usize> = cores.iter().enumerate().map(|(i, c)| (c.core, i)).collect();
        let thread0: HashMap<(u16, u8), u32> =
            topo.iter().filter_map(|c| c.lps.first().map(|lp| ((lp.group, lp.number), c.id))).collect();
        drop(topo);
        Ok(Some(Self {
            id,
            workers,
            workload_id: detail.row.workload_id.clone(),
            affinity_json: detail.affinity_json.clone(),
            sys,
            spec,
            pinning,
            interrupted,
            cycle_interrupted,
            lp_core,
            cores,
            idx_of,
            thread0,
            ticks: Vec::new(),
            vals: HashMap::new(),
            has_req_clock: false,
            cover: Vec::new(),
            any_mapped: false,
            segs: HashMap::new(),
            prev: None,
            bridge_max_ns,
        }))
    }

    /// Telemetry pass row.
    pub(crate) fn on_telemetry(&mut self, r: &TelemetryRow) {
        if self.ticks.last() != Some(&r.t_ns) {
            self.ticks.push(r.t_ns);
        }
        if let Some((n, kind)) = core_channel(&r.channel) {
            self.has_req_clock |= kind == Kind::Req;
            if r.value.is_finite() {
                self.vals.entry((n, kind)).or_default().insert(r.t_ns, r.value);
            }
        }
    }

    /// Call after the telemetry pass, before the first iteration row.
    pub(crate) fn begin_iterations(&mut self) {
        self.cover = vec![Vec::new(); self.ticks.len()];
    }

    /// Iteration pass row.
    pub(crate) fn on_iteration(&mut self, it: &ScanIter) {
        if self.workers.as_ref().is_some_and(|w| !w.contains(&it.worker)) {
            return;
        }
        let end = it.t_start_ns.saturating_add(it.duration_ns.max(0));
        let lp_key = it.lp_group.zip(it.lp_number);
        let span_start = match self.prev {
            Some((r, w, l, pe))
                if r == it.repeat && w == it.worker && l == lp_key && {
                    let gap = it.t_start_ns.saturating_sub(pe);
                    gap <= 0 || gap < self.bridge_max_ns
                } =>
            {
                pe.min(it.t_start_ns)
            }
            _ => it.t_start_ns,
        };
        self.prev = Some((it.repeat, it.worker, lp_key, end));
        let Some(key) = lp_key.and_then(|(g, n)| Some((u16::try_from(g).ok()?, u8::try_from(n).ok()?))) else {
            return;
        };
        let Some(&core) = self.lp_core.get(&key) else { return };
        self.any_mapped = true;
        if let Some(&i) = self.idx_of.get(&core) {
            let c = &mut self.cores[i];
            c.iterations += 1;
            c.busy_ns += it.duration_ns.max(0) as u64;
            c.ops += it.ops.max(0) as u64;
        }
        match self.segs.get_mut(&(it.repeat, it.worker)) {
            Some(seg) if seg.3 == key => seg.2 = seg.2.max(end),
            _ => {
                self.segs.insert((it.repeat, it.worker), (core, it.t_start_ns, end, key));
            }
        }
        if self.thread0.contains_key(&key) && !self.ticks.is_empty() {
            let ticks = &self.ticks;
            let first = ticks.partition_point(|t| *t <= span_start).max(1);
            for k in first..ticks.len() {
                let lo = ticks[k - 1];
                if lo >= end {
                    break;
                }
                let overlap = end.min(ticks[k]) - span_start.max(lo);
                if overlap > 0 {
                    match self.cover[k].iter_mut().find(|e| e.0 == core) {
                        Some(e) => e.1 += overlap,
                        None => self.cover[k].push((core, overlap)),
                    }
                }
            }
        }
    }

    /// Channel stats, events and suspect cores; builds the map.
    pub(crate) fn finish(self, store: &Store) -> Result<Option<CoreMap>, StoreError> {
        let Self {
            id,
            workers,
            workload_id,
            affinity_json,
            sys,
            spec,
            pinning,
            interrupted,
            cycle_interrupted,
            lp_core,
            mut cores,
            idx_of,
            thread0: _,
            ticks,
            vals,
            has_req_clock,
            cover,
            any_mapped,
            segs,
            prev: _,
            bridge_max_ns: _,
        } = self;
        if !any_mapped && !cycle_interrupted {
            return Ok(None);
        }

        // The requested clock is a point sample at tick time, so on an idle<->load run it is often taken mid-idle and
        // would understate the stretch against the tick-averaged active clock: no stretch for scheduled runs.
        let scheduled = !spec["load_schedule"].is_null();
        // Channel stats over covered ticks.
        for c in &mut cores {
            let covered: Vec<i64> = (1..ticks.len())
                .filter(|&k| {
                    let len = (ticks[k] - ticks[k - 1]) as f64;
                    cover[k].iter().any(|e| e.0 == c.core && e.1 as f64 >= CORE_TICK_COVER * len)
                })
                .map(|k| ticks[k])
                .collect();
            let get = |kind| vals.get(&(c.core, kind));
            c.active_clock = stats(get(Kind::Active), &covered);
            c.req_clock = stats(get(Kind::Req), &covered);
            c.vid = stats(get(Kind::Vid), &covered);
            c.power = stats(get(Kind::Power), &covered);
            c.stretch_pct = if scheduled { None } else { stretch(get(Kind::Active), get(Kind::Req), &covered) };
            c.ops_per_sec = (c.busy_ns > 0).then(|| c.ops as f64 / (c.busy_ns as f64 / 1e9));
        }

        // Events pass.
        let mut unattributed = Unattributed::default();
        let mut skipped_events = 0u64;
        let core_of = |lp: Option<platform::LogicalProcessor>| {
            lp.and_then(|l| lp_core.get(&(l.group, l.number)).and_then(|c| idx_of.get(c)).copied())
        };
        let mut last_repeat_started: Option<u32> = None;
        for ev in store.events(id)? {
            if ev.kind == "repeat_started" {
                if let Ok(RunEvent::RepeatStarted { repeat, .. }) = serde_json::from_str::<RunEvent>(&ev.detail_json) {
                    last_repeat_started = last_repeat_started.max(Some(repeat));
                }
                continue;
            }
            if !matches!(ev.kind.as_str(), "verify_failed" | "workload_error" | "hardware_error") {
                continue;
            }
            let Ok(parsed) = serde_json::from_str::<RunEvent>(&ev.detail_json) else {
                skipped_events += 1;
                continue;
            };
            match (ev.kind.as_str(), parsed) {
                // A worker outside the CPU role (memory / GPU role) belongs to no core of the map.
                ("verify_failed", RunEvent::VerifyFailed { worker, lp, .. })
                | ("workload_error", RunEvent::WorkloadError { worker, lp, .. })
                    if lp.is_some() && workers.as_ref().is_some_and(|w| !w.contains(&i64::from(worker))) => {}
                ("verify_failed", RunEvent::VerifyFailed { errors, lp, .. }) => match core_of(lp) {
                    Some(i) => {
                        cores[i].verify_errors += errors;
                        cores[i].verify_failures += 1;
                    }
                    None => unattributed.verify_errors += errors,
                },
                ("workload_error", RunEvent::WorkloadError { lp, .. }) => match core_of(lp) {
                    Some(i) => cores[i].workload_errors += 1,
                    None => unattributed.workload_errors += 1,
                },
                ("hardware_error", RunEvent::HardwareError { error, .. }) => {
                    if !error.counts() {
                        continue;
                    }
                    let i = (error.component == HwComponent::ProcessorCore).then(|| core_of(error.lp)).flatten();
                    match i {
                        Some(i) => cores[i].hw_errors += 1,
                        None => unattributed.hw_errors += 1,
                    }
                }
                _ => skipped_events += 1,
            }
        }

        // Suspect cores: the engine re-pins before the first iteration on a new core is stored, so a crash right
        // after a switch leaves the previous core as the last stored one. Every repeat restarts the cycle at its
        // first core, so a crash after a new repeat started but before any of its iterations were stored blames
        // that first core, not the tail of the previous repeat.
        let mut suspect_cores: Vec<u32> = Vec::new();
        if cycle_interrupted {
            let order = cycle_order(&spec, &sys);
            let first = first_cycle_core(affinity_json.as_deref(), &lp_core, &order);
            let last = segs.iter().max_by_key(|(_, s)| s.2);
            match last {
                None => suspect_cores.extend(first),
                Some((&(last_repeat, _), _)) if last_repeat_started.is_some_and(|r| i64::from(r) > last_repeat) => {
                    suspect_cores.extend(first)
                }
                Some((_, &(a, seg_start, seg_end, _))) => {
                    suspect_cores.push(a);
                    let dwell_ms = spec["cycle_dwell"].as_u64().filter(|&d| d > 0).unwrap_or(30_000);
                    let dwell_ns = i64::try_from(dwell_ms.saturating_mul(1_000_000)).unwrap_or(i64::MAX);
                    let slack = (dwell_ns / 10).max(500_000_000);
                    if seg_end - seg_start >= dwell_ns - slack
                        && let Some(pos) = order.iter().position(|&c| c == a)
                    {
                        let b = order[(pos + 1) % order.len()];
                        if b != a {
                            suspect_cores.push(b);
                        }
                    }
                }
            }
            for c in &suspect_cores {
                if let Some(&i) = idx_of.get(c) {
                    cores[i].suspect = true;
                }
            }
        }

        Ok(Some(CoreMap {
            run_id: id,
            workload_id,
            pinning,
            interrupted,
            cores,
            unattributed,
            suspect_cores,
            has_req_clock,
            skipped_events,
        }))
    }
}
