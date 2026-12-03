//! Live-run model: folds the engine's event stream into bounded series, counters and a log.
use crate::ring::RingSeries;
use engine::{RunEvent, RunSummary};
use std::collections::{BTreeMap, HashMap, VecDeque};
use telemetry::ChannelDesc;
use workload_api::WorkloadClass;

/// Retention of every series, in seconds.
pub const RETENTION_SECS: f64 = 7200.0;
/// Maximum number of log lines kept.
pub const LOG_CAP: usize = 500;

/// One telemetry channel and its samples.
pub struct Series {
    /// Channel description.
    pub desc: ChannelDesc,
    /// Samples (t seconds, value).
    pub ring: RingSeries,
}

/// Whether the run is still going.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)] // Finished is set once per run; boxing would change every consumer.
pub enum LiveStatus {
    /// Events are still arriving.
    Running,
    /// The `Finished` event was applied.
    Finished(RunSummary),
}

/// Persistence state of the run.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum StoreStatus {
    /// Not storing.
    #[default]
    Off,
    /// Store open, `Started` not yet recorded.
    Pending,
    /// Run row id.
    Stored(i64),
    /// Recording failed; `id` is the row if one was created.
    Failed {
        /// Run row id, if any.
        id: Option<i64>,
        /// Error text.
        error: String,
    },
}

/// State of the current (or last) run as seen by the GUI.
pub struct LiveRun {
    /// Workload display name.
    pub workload_name: String,
    /// Workload id of the run (for drift classification).
    pub workload_id: String,
    /// Unit of `ops`.
    pub ops_unit: String,
    /// Telemetry series, in `Started.channels` order.
    pub series: Vec<Series>,
    /// (t seconds, ops per second), one point per full 1 s bucket.
    pub throughput: RingSeries,
    /// Completed iterations.
    pub iterations: u64,
    /// Verify failures and workload errors.
    pub errors: u64,
    /// Hardware errors that count (matches `RunSummary.hw_errors`).
    pub hw_errors: u64,
    /// Every hardware-error detection, counted or not.
    pub hw_detections: u64,
    /// Source/store status lines from the controller; survive `Started`.
    pub notes: Vec<String>,
    /// Persistence state; survives `Started`.
    pub store: StoreStatus,
    /// A large-page note was already logged (set by the controller; survives `Started`).
    pub lp_noted: bool,
    /// Event log, oldest first, capped at [`LOG_CAP`].
    pub log: VecDeque<String>,
    /// Run status.
    pub status: LiveStatus,
    /// Memory workload with `pages` auto: a large-page fallback is worth reporting.
    mem_auto_pages: bool,
    index: HashMap<String, usize>,
    pending: BTreeMap<u64, u64>,
    /// Per-worker watermark: latest iteration end in ns.
    workers: Vec<u64>,
    max_end_ns: u64,
    max_iter_ns: u64,
    last_flushed: Option<u64>,
    late_dropped: u64,
}

/// Milliseconds for the log: "250 ms", "2 s", "1.5 s".
fn ms(v: u64) -> String {
    if v < 1000 {
        format!("{v} ms")
    } else if v.is_multiple_of(1000) {
        format!("{} s", v / 1000)
    } else {
        format!("{} s", v as f64 / 1000.0)
    }
}

impl Default for LiveRun {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveRun {
    /// Empty run, status `Running`.
    pub fn new() -> Self {
        Self {
            workload_name: String::new(),
            workload_id: String::new(),
            ops_unit: String::new(),
            series: Vec::new(),
            throughput: RingSeries::new(RETENTION_SECS as usize),
            iterations: 0,
            errors: 0,
            hw_errors: 0,
            hw_detections: 0,
            notes: Vec::new(),
            store: StoreStatus::Off,
            lp_noted: false,
            mem_auto_pages: false,
            log: VecDeque::new(),
            status: LiveStatus::Running,
            index: HashMap::new(),
            pending: BTreeMap::new(),
            workers: Vec::new(),
            max_end_ns: 0,
            max_iter_ns: 0,
            last_flushed: None,
            late_dropped: 0,
        }
    }

    fn push_log(&mut self, line: String) {
        self.log.push_back(line);
        while self.log.len() > LOG_CAP {
            self.log.pop_front();
        }
    }

    /// Flushes pending buckets b with `b + 1 < limit`.
    fn flush_below(&mut self, limit: u64) {
        while let Some((&b, &ops)) = self.pending.first_key_value() {
            if b.saturating_add(1) >= limit {
                break;
            }
            self.pending.remove(&b);
            self.throughput.push((b + 1) as f64, ops as f64);
            self.last_flushed = Some(b);
        }
    }

    /// Flushes pending buckets that no worker can still contribute to. Each worker's iterations are
    /// sequential, so nothing can land before the slowest active worker's watermark.
    fn flush_safe(&mut self) {
        let stall_ns = 10_000_000_000u64.max(self.max_iter_ns.saturating_mul(2));
        let max_end = self.max_end_ns;
        let safe = self
            .workers
            .iter()
            .copied()
            .filter(|wm| wm.saturating_add(stall_ns) >= max_end)
            .min()
            .unwrap_or(max_end);
        while let Some((&b, &ops)) = self.pending.first_key_value() {
            if b.saturating_add(1).saturating_mul(1_000_000_000) > safe {
                break;
            }
            self.pending.remove(&b);
            self.throughput.push((b + 1) as f64, ops as f64);
            self.last_flushed = Some(b);
        }
    }

    /// Iterations that had any share dropped as late.
    pub fn late_dropped(&self) -> u64 {
        self.late_dropped
    }

    /// Applies one engine event.
    pub fn apply(&mut self, ev: &RunEvent) {
        match ev {
            RunEvent::Started {
                spec,
                descriptor,
                channels,
                threads,
                affinity,
                cycle,
                resolved_params,
                ..
            } => {
                let notes = std::mem::take(&mut self.notes);
                let store = std::mem::take(&mut self.store);
                let lp_noted = self.lp_noted;
                *self = Self::new();
                self.notes = notes;
                self.store = store;
                self.lp_noted = lp_noted;
                self.mem_auto_pages = descriptor.class == WorkloadClass::Memory
                    && resolved_params.get("pages").is_none_or(|p| p.as_str() == Some("auto"));
                self.workers = vec![0; *threads as usize];
                self.workload_name = descriptor.name.clone();
                self.workload_id = spec.workload_id.clone();
                // Mixed units (a composite run) are summed, so show plain ops.
                self.ops_unit = if descriptor.ops_unit == "mixed" { "ops".to_string() } else { descriptor.ops_unit.clone() };
                let secs = spec.telemetry_interval.as_secs_f64().max(1e-3);
                let cap = ((RETENTION_SECS / secs).ceil() as usize).clamp(1_000, 36_000);
                for (i, c) in channels.iter().enumerate() {
                    self.index.insert(c.id.clone(), i);
                    self.series.push(Series {
                        desc: c.clone(),
                        ring: RingSeries::new(cap),
                    });
                }
                self.push_log(format!("started {}", descriptor.name));
                for n in self.notes.clone() {
                    self.push_log(n);
                }
                if !affinity.is_empty() {
                    let mut line = format!("pinned {} workers:", affinity.len());
                    for lp in affinity.iter().take(16) {
                        line.push_str(&format!(" {}:{}", lp.group, lp.number));
                    }
                    if affinity.len() > 16 {
                        line.push_str(" …");
                    }
                    self.push_log(line);
                }
                if !cycle.is_empty() {
                    self.push_log(format!(
                        "core cycle: {} cores, dwell {:.1} s",
                        cycle.len(),
                        spec.cycle_dwell.as_secs_f64()
                    ));
                }
                if let Some(ls) = &spec.load_schedule {
                    let idles: Vec<String> = ls.idle_ms.iter().map(|v| ms(*v)).collect();
                    self.push_log(format!(
                        "load schedule: load {}, then all workers idle {} in turn",
                        ms(ls.load_ms),
                        idles.join(", ")
                    ));
                    self.push_log("live ops/s includes the idle time and reads below the summary figure".into());
                }
                if let Some(s) = &spec.soak {
                    let mut parts = Vec::new();
                    if s.idle_before_ms > 0 {
                        parts.push(format!("idle baseline {}", ms(s.idle_before_ms)));
                    }
                    if s.cooldown_ms > 0 {
                        parts.push(format!("cooldown {}", ms(s.cooldown_ms)));
                    }
                    self.push_log(format!("soak: {}", parts.join(", ")));
                    if channels.is_empty() {
                        self.push_log("warning: no telemetry channels; the soak phases record nothing".into());
                    }
                }
            }
            RunEvent::SoakPhase { phase, planned_ms, .. } => {
                let line = match phase {
                    engine::SoakPhase::IdleBaseline => format!("idle baseline {} (telemetry only)…", ms(*planned_ms)),
                    engine::SoakPhase::Load => "load…".to_string(),
                    engine::SoakPhase::Cooldown => format!("cooldown {} (telemetry only)…", ms(*planned_ms)),
                };
                self.push_log(line);
            }
            RunEvent::TelemetryDevices { .. } | RunEvent::WorkloadInfo { .. } => {}
            RunEvent::Telemetry { t_ns, readings } => {
                let t = *t_ns as f64 / 1e9;
                for r in readings {
                    if let Some(&i) = self.index.get(&r.channel) {
                        self.series[i].ring.push(t, r.value);
                    }
                }
            }
            RunEvent::Iteration(rec) => {
                if self.mem_auto_pages
                    && !self.lp_noted
                    && rec.extra.iter().any(|m| m.name == "large_pages" && m.value == 0.0)
                {
                    self.push_log(workloads_mem::fallback_note().to_string());
                    self.lp_noted = true;
                }
                self.iterations += 1;
                const NS: u64 = 1_000_000_000;
                let start = rec.t_start_ns;
                let end = start.saturating_add(rec.duration_ns);
                let (b0, b1) = (start / NS, end / NS);
                let mut shares: Vec<(u64, u64)> = Vec::new();
                let mut late = false;
                if rec.duration_ns == 0 || b0 == b1 {
                    // Fast path: no split, no allocation.
                    if self.last_flushed.is_some_and(|lf| b1 <= lf) {
                        late = true;
                    } else {
                        *self.pending.entry(b1).or_insert(0) += rec.ops;
                    }
                } else {
                    for b in b0..=b1 {
                        let lo = start.max(b * NS);
                        let hi = end.min(b.saturating_add(1).saturating_mul(NS));
                        let overlap = hi.saturating_sub(lo);
                        if overlap == 0 {
                            continue;
                        }
                        let share = (rec.ops as u128 * overlap as u128 / rec.duration_ns as u128) as u64;
                        shares.push((b, share));
                    }
                    let sum: u64 = shares.iter().map(|s| s.1).sum();
                    if let Some(last) = shares.last_mut() {
                        last.1 += rec.ops - sum;
                    }
                }
                for (b, share) in shares {
                    if self.last_flushed.is_some_and(|lf| b <= lf) {
                        late = true;
                    } else {
                        *self.pending.entry(b).or_insert(0) += share;
                    }
                }
                if late {
                    self.late_dropped += 1;
                }
                let w = rec.worker as usize;
                if w >= self.workers.len() {
                    self.workers.resize(w + 1, 0);
                }
                self.workers[w] = self.workers[w].max(end);
                self.max_end_ns = self.max_end_ns.max(end);
                self.max_iter_ns = self.max_iter_ns.max(rec.duration_ns);
                self.flush_safe();
            }
            RunEvent::VerifyFailed {
                worker,
                index,
                errors,
                detail,
                ..
            } => {
                self.errors += errors;
                self.push_log(format!(
                    "verify failed: worker {worker} iter {index}: {detail}"
                ));
            }
            RunEvent::WorkloadError { worker, error, .. } => {
                self.errors += 1;
                self.push_log(format!("workload error: worker {worker}: {error}"));
            }
            RunEvent::HardwareError { error, .. } => {
                self.hw_detections += 1;
                let counts = error.counts();
                if counts {
                    self.hw_errors += 1;
                }
                let mut line = format!(
                    "hardware error: {:?} {:?} {:?}",
                    error.origin, error.severity, error.component
                );
                if let Some(lp) = error.lp {
                    line.push_str(&format!(" lp {}:{}", lp.group, lp.number));
                }
                if let Some(b) = error.bank {
                    line.push_str(&format!(" bank {b}"));
                }
                if error.preexisting {
                    line.push_str(" [pre-existing]");
                } else if !counts {
                    line.push_str(" [not counted]");
                }
                line.push_str(&format!(": {}", error.detail));
                self.push_log(line);
            }
            RunEvent::AbortLimit { abort, .. } => {
                self.push_log(format!("abort: {}", abort.detail));
            }
            RunEvent::RepeatStarted { repeat, .. } => {
                self.push_log(format!("repeat {repeat} started"))
            }
            RunEvent::RepeatFinished(r) => {
                let line = format!(
                    "repeat {}: {:.2} {}/s",
                    r.repeat, r.ops_per_sec, self.ops_unit
                );
                self.push_log(line);
            }
            RunEvent::Finished(summary) => {
                if let Some(&top) = self.pending.keys().next_back() {
                    self.flush_below(top + 1);
                }
                let mut line = format!("finished: {:?}", summary.status);
                if let Some(f) = &summary.failure {
                    line.push_str(&format!(" ({f})"));
                }
                if let Some(a) = &summary.abort {
                    line.push_str(&format!(" ({})", a.detail));
                }
                self.status = LiveStatus::Finished(summary.clone());
                self.push_log(line);
            }
        }
    }

    /// Latest timestamp over all series and throughput.
    pub fn latest_t(&self) -> Option<f64> {
        self.series
            .iter()
            .filter_map(|s| s.ring.last_t())
            .chain(self.throughput.last_t())
            .reduce(f64::max)
    }

    /// Earliest timestamp over all series and throughput.
    pub fn earliest_t(&self) -> Option<f64> {
        self.series
            .iter()
            .filter_map(|s| s.ring.first_t())
            .chain(self.throughput.first_t())
            .reduce(f64::min)
    }

    /// Last throughput value.
    pub fn current_ops_per_sec(&self) -> Option<f64> {
        let n = self.throughput.len();
        n.checked_sub(1)
            .and_then(|i| self.throughput.get(i))
            .map(|p| p[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::{IterationRecord, RunSpec, RunStatus};
    use telemetry::{ChannelKind, Reading};
    use workload_api::{Mode, WorkloadClass};

    fn started(channels: &[&str]) -> RunEvent {
        started_n(channels, 1)
    }

    fn started_n(channels: &[&str], threads: u32) -> RunEvent {
        let spec = RunSpec::new("x", Mode::Stress);
        RunEvent::Started {
            run_id: uuid::Uuid::nil(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: workload_api::Descriptor {
                id: "x".into(),
                version: "1".into(),
                class: WorkloadClass::Cpu,
                name: "X".into(),
                description: String::new(),
                params_schema: serde_json::json!({}),
                default_params: serde_json::json!({}),
                ops_unit: "op".into(),
                requirements: Default::default(),
                contract_version: workload_api::CONTRACT_VERSION,
            },
            resolved_params: serde_json::json!({}),
            threads,
            channels: channels
                .iter()
                .map(|c| ChannelDesc {
                    id: (*c).into(),
                    name: (*c).into(),
                    unit: "u".into(),
                    kind: ChannelKind::Other,
                })
                .collect(),
            system: Default::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        }
    }

    fn tele(t_ns: u64, ids: &[&str]) -> RunEvent {
        RunEvent::Telemetry {
            t_ns,
            readings: ids
                .iter()
                .map(|c| Reading {
                    channel: (*c).into(),
                    value: 1.0,
                })
                .collect(),
        }
    }

    /// Iteration ending in second `sec` (end = sec + 0.5 s).
    fn iter_ev(sec: u64, ops: u64) -> RunEvent {
        iter_at(0, sec * 1_000_000_000, 500_000_000, ops)
    }

    /// Iteration of `worker` from `start_ns` lasting `dur_ns`.
    fn iter_at(worker: u32, start_ns: u64, dur_ns: u64, ops: u64) -> RunEvent {
        RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker,
            index: 0,
            t_start_ns: start_ns,
            duration_ns: dur_ns,
            ops,
            bytes: 0,
            extra: Vec::new(),
            lp: None,
        })
    }

    fn summary() -> RunSummary {
        RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 0,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    fn points(l: &LiveRun) -> Vec<[f64; 2]> {
        (0..l.throughput.len())
            .map(|i| l.throughput.get(i).unwrap())
            .collect()
    }

    #[test]
    fn telemetry_per_channel_and_unknown_ignored() {
        let mut l = LiveRun::new();
        l.apply(&started(&["a", "b"]));
        for i in 0..3 {
            l.apply(&tele(i * 500_000_000, &["a", "b", "zzz"]));
        }
        assert_eq!(l.series.len(), 2);
        assert!(l.series.iter().all(|s| s.ring.len() == 3));
        assert_eq!(l.latest_t(), Some(1.0));
        assert_eq!(l.earliest_t(), Some(0.0));
    }

    #[test]
    fn throughput_buckets_flush_at_watermark() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        for (s, o) in [(0, 10), (0, 5), (1, 7)] {
            l.apply(&iter_ev(s, o));
        }
        assert_eq!(points(&l), vec![[1.0, 15.0]]); // watermark 1.5 s
        l.apply(&iter_ev(2, 1));
        assert_eq!(points(&l), vec![[1.0, 15.0], [2.0, 7.0]]); // watermark 2.5 s
        l.apply(&iter_ev(3, 1));
        assert_eq!(points(&l), vec![[1.0, 15.0], [2.0, 7.0], [3.0, 1.0]]);
        assert_eq!(l.current_ops_per_sec(), Some(1.0));
        assert_eq!(l.iterations, 5);
    }

    #[test]
    fn late_iteration_is_summed_before_flush() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&iter_ev(1, 7));
        l.apply(&iter_ev(1, 3)); // same bucket, bucket 1 not yet flushed (watermark 1.5 s)
        l.apply(&iter_ev(2, 1));
        assert_eq!(points(&l), vec![[2.0, 10.0]]);
        assert_eq!(l.late_dropped(), 0);
        l.apply(&iter_ev(1, 3)); // bucket 1 already flushed: dropped
        assert_eq!(points(&l), vec![[2.0, 10.0]]);
        assert_eq!(l.late_dropped(), 1);
    }

    #[test]
    fn finished_flushes_all_but_highest() {
        let mut l = LiveRun::new();
        l.apply(&started_n(&[], 2)); // worker 1 never reports, so nothing flushes early
        for (s, o) in [(0, 1), (1, 2), (2, 3)] {
            l.apply(&iter_ev(s, o));
        }
        assert!(points(&l).is_empty());
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(points(&l), vec![[1.0, 1.0], [2.0, 2.0]]);
        assert!(matches!(l.status, LiveStatus::Finished(_)));
    }

    #[test]
    fn long_iteration_is_split_across_buckets() {
        const S: u64 = 1_000_000_000;
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&iter_at(0, S / 2, 3 * S, 3000)); // 0.5 -> 3.5 s
        assert_eq!(points(&l), vec![[1.0, 500.0], [2.0, 1000.0], [3.0, 1000.0]]);
        l.apply(&iter_at(0, 7 * S / 2, 27 * S / 10, 2700)); // 3.5 -> 6.2 s
        assert_eq!(
            points(&l),
            vec![[1.0, 500.0], [2.0, 1000.0], [3.0, 1000.0], [4.0, 1000.0], [5.0, 1000.0], [6.0, 1000.0]]
        );
        assert_eq!(l.pending.get(&6), Some(&200));
    }

    #[test]
    fn watermark_waits_for_slowest_worker() {
        const S: u64 = 1_000_000_000;
        let mut l = LiveRun::new();
        l.apply(&started_n(&[], 2));
        l.apply(&iter_at(0, S / 2, S, 1000)); // 0.5 -> 1.5 s
        l.apply(&iter_at(0, 3 * S / 2, S, 1000)); // 1.5 -> 2.5 s
        l.apply(&iter_at(0, 5 * S / 2, S, 1000)); // 2.5 -> 3.5 s
        assert!(points(&l).is_empty());
        l.apply(&iter_at(1, 2 * S, S / 5, 4)); // ends 2.2 s
        assert_eq!(points(&l), vec![[1.0, 500.0], [2.0, 1000.0]]);
    }

    #[test]
    fn stalled_worker_is_excluded() {
        let mut l = LiveRun::new();
        l.apply(&started_n(&[], 2)); // worker 1 never reports
        for k in 0..20u64 {
            l.apply(&iter_at(0, k * 500_000_000, 500_000_000, 1)); // ends up to 10.0 s
        }
        assert!(points(&l).is_empty());
        for k in 20..24u64 {
            l.apply(&iter_at(0, k * 500_000_000, 500_000_000, 1)); // ends up to 12.0 s
        }
        assert!(points(&l).len() >= 2);
        assert!(points(&l).iter().all(|p| p[1] == 2.0));
    }

    #[test]
    fn split_remainder_is_exact() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&iter_at(0, 500_000_000, 2_000_000_000, 10)); // 0.5 -> 2.5 s over 3 buckets
        let flushed: f64 = points(&l).iter().map(|p| p[1]).sum();
        let pending: u64 = l.pending.values().sum();
        assert_eq!(flushed as u64 + pending, 10);
    }

    #[test]
    fn zero_duration_iteration_goes_to_start_bucket() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&iter_at(0, 2_300_000_000, 0, 7));
        assert_eq!(l.pending.get(&2), Some(&7));
        assert!(points(&l).is_empty());
    }

    #[test]
    fn log_is_capped_and_errors_summed() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        for i in 0..600 {
            l.apply(&RunEvent::VerifyFailed {
                repeat: 0,
                worker: 0,
                index: i,
                t_ns: 0,
                errors: 2,
                detail: "d".into(),
                lp: None,
            });
        }
        assert_eq!(l.log.len(), LOG_CAP);
        assert_eq!(l.errors, 1200);
    }

    fn hw(preexisting: bool) -> RunEvent {
        use telemetry::hwerr::{HwComponent, HwError, HwErrorOrigin, HwSeverity};
        RunEvent::HardwareError {
            t_ns: 0,
            error: HwError {
                origin: HwErrorOrigin::Mca,
                severity: HwSeverity::Corrected,
                component: HwComponent::ProcessorCore,
                event_id: None,
                record_id: None,
                time_created: None,
                apic_id: None,
                lp: Some(platform::LogicalProcessor { group: 0, number: 3 }),
                bank: Some(5),
                mci_status: None,
                mci_addr: None,
                mci_misc: None,
                error_type: None,
                mca_ipid: None,
                mci_synd: None,
                entry_id: None,
                preexisting,
                detail: "d".into(),
            },
        }
    }

    #[test]
    fn hw_errors_count_only_counted_detections() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&hw(false));
        l.apply(&hw(true));
        assert_eq!(l.hw_errors, 1);
        assert_eq!(l.hw_detections, 2);
        let log: Vec<&String> = l.log.iter().filter(|s| s.starts_with("hardware error:")).collect();
        assert_eq!(log.len(), 2);
        assert!(log[0].contains("lp 0:3") && log[0].contains("bank 5") && !log[0].contains('['));
        assert!(log[1].contains("[pre-existing]"));
    }

    #[test]
    fn notes_and_store_survive_started() {
        let mut l = LiveRun::new();
        l.notes = vec!["telemetry: off".into()];
        l.store = StoreStatus::Pending;
        l.apply(&started(&[]));
        assert_eq!(l.notes, vec!["telemetry: off".to_string()]);
        assert_eq!(l.store, StoreStatus::Pending);
        assert!(l.log.iter().any(|s| s == "telemetry: off"));
    }

    #[test]
    fn load_schedule_is_logged_on_started() {
        let mut ev = started(&[]);
        if let RunEvent::Started { spec, .. } = &mut ev {
            spec.load_schedule = Some(engine::LoadSchedule::from_parts(None, &[]));
        }
        let mut l = LiveRun::new();
        l.apply(&ev);
        let line = "load schedule: load 250 ms, then all workers idle 2 ms, 20 ms, 200 ms, 2 s in turn";
        assert!(l.log.iter().any(|s| s == line));
        assert!(l.log.iter().any(|s| s == "live ops/s includes the idle time and reads below the summary figure"));
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        assert!(!l.log.iter().any(|s| s.starts_with("load schedule")));
    }

    fn mem_started() -> RunEvent {
        let mut ev = started(&[]);
        if let RunEvent::Started { descriptor, resolved_params, .. } = &mut ev {
            descriptor.class = WorkloadClass::Memory;
            *resolved_params = serde_json::json!({ "pages": "auto" });
        }
        ev
    }

    fn lp_iter(value: f64) -> RunEvent {
        let mut ev = iter_ev(0, 1);
        if let RunEvent::Iteration(rec) = &mut ev {
            rec.extra.push(workload_api::Metric { name: "large_pages".into(), unit: "bool".into(), value });
        }
        ev
    }

    fn fallback_lines(l: &LiveRun) -> usize {
        l.log.iter().filter(|s| s.as_str() == workloads_mem::fallback_note()).count()
    }

    #[test]
    fn large_page_fallback_logged_once() {
        let mut l = LiveRun::new();
        l.apply(&mem_started());
        l.apply(&lp_iter(1.0));
        assert_eq!(fallback_lines(&l), 0);
        l.apply(&lp_iter(0.0));
        l.apply(&lp_iter(0.0));
        assert_eq!(fallback_lines(&l), 1);
        assert!(l.lp_noted);

        let mut l = LiveRun::new();
        l.lp_noted = true;
        l.apply(&mem_started());
        l.apply(&lp_iter(0.0));
        assert_eq!(fallback_lines(&l), 0);
    }

    #[test]
    fn second_started_resets() {
        let mut l = LiveRun::new();
        l.apply(&started(&["a"]));
        l.apply(&tele(0, &["a"]));
        l.apply(&iter_ev(0, 1));
        l.apply(&started(&["a", "b"]));
        assert_eq!(l.iterations, 0);
        assert_eq!(l.series.len(), 2);
        assert!(l.series[0].ring.is_empty());
        assert_eq!(l.log.len(), 1);
    }
}
