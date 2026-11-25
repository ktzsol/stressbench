//! Live-run model: folds the engine's event stream into bounded series, counters and a log.
use crate::ring::RingSeries;
use engine::{RunEvent, RunSummary};
use std::collections::{BTreeMap, HashMap, VecDeque};
use telemetry::ChannelDesc;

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
pub enum LiveStatus {
    /// Events are still arriving.
    Running,
    /// The `Finished` event was applied.
    Finished(RunSummary),
}

/// State of the current (or last) run as seen by the GUI.
pub struct LiveRun {
    /// Workload display name.
    pub workload_name: String,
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
    /// Hardware errors.
    pub hw_errors: u64,
    /// Event log, oldest first, capped at [`LOG_CAP`].
    pub log: VecDeque<String>,
    /// Run status.
    pub status: LiveStatus,
    index: HashMap<String, usize>,
    pending: BTreeMap<u64, u64>,
    max_bucket_seen: Option<u64>,
    last_flushed: Option<u64>,
    late_dropped: u64,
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
            ops_unit: String::new(),
            series: Vec::new(),
            throughput: RingSeries::new(RETENTION_SECS as usize),
            iterations: 0,
            errors: 0,
            hw_errors: 0,
            log: VecDeque::new(),
            status: LiveStatus::Running,
            index: HashMap::new(),
            pending: BTreeMap::new(),
            max_bucket_seen: None,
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

    /// Applies one engine event.
    pub fn apply(&mut self, ev: &RunEvent) {
        match ev {
            RunEvent::Started {
                spec,
                descriptor,
                channels,
                ..
            } => {
                *self = Self::new();
                self.workload_name = descriptor.name.clone();
                self.ops_unit = descriptor.ops_unit.clone();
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
            }
            RunEvent::Telemetry { t_ns, readings } => {
                let t = *t_ns as f64 / 1e9;
                for r in readings {
                    if let Some(&i) = self.index.get(&r.channel) {
                        self.series[i].ring.push(t, r.value);
                    }
                }
            }
            RunEvent::Iteration(rec) => {
                self.iterations += 1;
                let b = rec.t_start_ns.saturating_add(rec.duration_ns) / 1_000_000_000;
                if self.last_flushed.is_some_and(|lf| b <= lf) {
                    self.late_dropped += 1;
                } else {
                    *self.pending.entry(b).or_insert(0) += rec.ops;
                }
                let max = self.max_bucket_seen.map_or(b, |m| m.max(b));
                self.max_bucket_seen = Some(max);
                self.flush_below(max);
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
                self.hw_errors += 1;
                self.push_log(format!("hardware error: {error:?}"));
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
            threads: 1,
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
        RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker: 0,
            index: 0,
            t_start_ns: sec * 1_000_000_000,
            duration_ns: 500_000_000,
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
            hw_sources: Vec::new(),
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
    fn throughput_buckets_flush_with_one_second_lateness() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        for (s, o) in [(0, 10), (0, 5), (1, 7), (2, 1)] {
            l.apply(&iter_ev(s, o));
        }
        assert_eq!(points(&l), vec![[1.0, 15.0]]);
        l.apply(&iter_ev(3, 1));
        assert_eq!(points(&l), vec![[1.0, 15.0], [2.0, 7.0]]);
        assert_eq!(l.current_ops_per_sec(), Some(7.0));
        assert_eq!(l.iterations, 5);
    }

    #[test]
    fn late_iteration_is_summed_before_flush() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&iter_ev(1, 7));
        l.apply(&iter_ev(2, 1));
        l.apply(&iter_ev(1, 3)); // late, bucket 1 not yet flushed (needs max > 2)
        l.apply(&iter_ev(3, 1));
        assert_eq!(points(&l), vec![[2.0, 10.0]]);
    }

    #[test]
    fn finished_flushes_all_but_highest() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        for (s, o) in [(0, 1), (1, 2), (2, 3)] {
            l.apply(&iter_ev(s, o));
        }
        assert_eq!(points(&l), vec![[1.0, 1.0]]);
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(points(&l), vec![[1.0, 1.0], [2.0, 2.0]]);
        assert!(matches!(l.status, LiveStatus::Finished(_)));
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
