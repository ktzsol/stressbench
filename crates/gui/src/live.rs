//! Live-run model: folds the engine's event stream into bounded series, counters and a log.
use crate::figures::{self, FigureKind};
use crate::ring::RingSeries;
use analysis::units::fmt_rate;
use engine::{RunEvent, RunSummary};
use std::collections::{BTreeMap, HashMap, VecDeque};
use telemetry::ChannelDesc;
use workload_api::WorkloadClass;

/// Retention of every series, in seconds.
pub const RETENTION_SECS: f64 = 7200.0;
/// Maximum number of log lines kept.
pub const LOG_CAP: usize = 500;

/// Running statistics of a stream of values over the whole run (not limited to the ring's retention).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LiveStats {
    /// Latest value.
    pub last: f64,
    /// Smallest value; meaningful only when `n > 0`.
    pub min: f64,
    /// Largest value; meaningful only when `n > 0`.
    pub max: f64,
    /// Sum of all values.
    pub sum: f64,
    /// Number of values.
    pub n: u64,
}

impl LiveStats {
    /// Adds a value; non-finite values are ignored.
    pub fn push(&mut self, v: f64) {
        if !v.is_finite() {
            return;
        }
        if self.n == 0 {
            self.min = v;
            self.max = v;
        } else {
            self.min = self.min.min(v);
            self.max = self.max.max(v);
        }
        self.last = v;
        self.sum += v;
        self.n += 1;
    }

    /// Mean of the values, `None` when empty.
    pub fn avg(&self) -> Option<f64> {
        (self.n > 0).then(|| self.sum / self.n as f64)
    }

    /// Latest value, `None` when empty.
    pub fn last(&self) -> Option<f64> {
        (self.n > 0).then_some(self.last)
    }

    /// Smallest value, `None` when empty.
    pub fn min(&self) -> Option<f64> {
        (self.n > 0).then_some(self.min)
    }

    /// Largest value, `None` when empty.
    pub fn max(&self) -> Option<f64> {
        (self.n > 0).then_some(self.max)
    }
}

/// One telemetry channel and its samples.
pub struct Series {
    /// Channel description.
    pub desc: ChannelDesc,
    /// Samples (t seconds, value).
    pub ring: RingSeries,
    /// Running statistics over the whole run.
    pub stats: LiveStats,
}

/// Per-event lowest, mean and highest value of a chart group with many series.
pub struct GroupAgg {
    /// Id of the `monitor::ChartGroup` this aggregates.
    pub group_id: String,
    /// Lowest reading per telemetry event.
    pub min: RingSeries,
    /// Mean reading per telemetry event.
    pub avg: RingSeries,
    /// Highest reading per telemetry event.
    pub max: RingSeries,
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

/// The run status as a word for the user.
pub(crate) fn status_word(s: engine::RunStatus) -> &'static str {
    match s {
        engine::RunStatus::Completed => "Completed",
        engine::RunStatus::CompletedWithErrors => "Completed with errors",
        engine::RunStatus::Cancelled => "Cancelled",
        engine::RunStatus::Aborted => "Aborted",
        engine::RunStatus::Failed => "Failed",
    }
}

/// A completed run with no errors whose hardware-error detection ran (`hw_sources` non-empty) and found nothing.
pub(crate) fn clean_pass(s: &RunSummary) -> bool {
    s.status == engine::RunStatus::Completed
        && s.errors == 0
        && !s.hw_sources.is_empty()
        && s.hw_errors == 0
        && s.hw_memory_errors == 0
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
    /// Class of the running workload; None before `Started`.
    pub(crate) workload_class: Option<workload_api::WorkloadClass>,
    /// Unit of `ops`.
    pub ops_unit: String,
    /// Telemetry series, in `Started.channels` order.
    pub series: Vec<Series>,
    /// (t seconds, ops per second), one point per full 1 s bucket.
    pub throughput: RingSeries,
    /// Running statistics of the throughput points.
    pub throughput_stats: LiveStats,
    /// Aggregate rings of the chart groups with more than `monitor::AGG_THRESHOLD` series.
    pub aggs: Vec<GroupAgg>,
    /// Workload version from the descriptor (reference lookup for the score).
    pub workload_version: String,
    /// Spec of the run, for the score and the planned duration.
    pub spec: Option<engine::RunSpec>,
    /// Resolved workload parameters, for the score.
    pub resolved_params: serde_json::Value,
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
    /// Repeat in progress, in engine numbering (0-based); `None` before the first `RepeatStarted`. Reset by `Started`.
    pub current_repeat: Option<u32>,
    /// Soak phase in progress ("idle baseline", "cooldown"); `None` during the load. Reset by `Started`.
    pub(crate) phase: Option<&'static str>,
    /// The soak phase in progress as (phase start in run seconds, planned seconds, when it was applied); `None`
    /// during the load. Lets the progress advance while no telemetry arrives. Reset by `Started`.
    pub(crate) phase_clock: Option<(f64, f64, std::time::Instant)>,
    /// Run time of the soak's load phase start (0.0 before it): the progress never reads less once the load runs.
    /// Reset by `Started`.
    pub(crate) phase_floor: f64,
    /// Event log, oldest first, capped at [`LOG_CAP`].
    pub log: VecDeque<String>,
    /// Run status.
    pub status: LiveStatus,
    /// Memory workload with `pages` auto: a large-page fallback is worth reporting.
    mem_auto_pages: bool,
    index: HashMap<String, usize>,
    /// Series index -> index into `aggs`.
    agg_of: Vec<Option<usize>>,
    pending: BTreeMap<u64, u64>,
    /// Per-worker watermark: latest iteration end in ns.
    workers: Vec<u64>,
    max_end_ns: u64,
    max_iter_ns: u64,
    last_flushed: Option<u64>,
    late_dropped: u64,
    /// Recent workload-error lines, to fold the same message from other workers into one line.
    error_lines: Vec<ErrorLine>,
    /// The latest `TelemetryDevices` list as the store keeps it (`devices_json` "telemetry").
    telemetry_devices: Option<serde_json::Value>,
    /// The first `WorkloadInfo` of the run: the only one the store keeps.
    workload_info: Option<serde_json::Value>,
    /// Channel prefix of the telemetry device the stressed GPU was matched to (e.g. "nvml.gpu0_").
    telemetry_prefix: Option<String>,
    /// The merged intervals of the iterations with work, the window the average figures cover.
    work: store::WorkTracker,
    /// Samples (t_ns, value) the average figures need: raw per channel id, the CPU clock tick-combined under
    /// `figures::CPU_CLOCK_KEY`.
    fig_samples: HashMap<String, Vec<(i64, f64)>>,
    /// Per series: its position among the CPU clock source channels.
    fig_clock_pos: Vec<Option<usize>>,
    /// Per series: its raw samples go to `fig_samples`.
    fig_raw: Vec<bool>,
    /// Number of CPU clock source channels (0 = the workload's set has no CPU clock or the run has none).
    fig_clock_n: usize,
    /// The drive temperature the storage workloads report as the `result.nvme_temp_c` extra.
    drive_temp: LiveStats,
    /// The sensor figures' final values, set by `Finished` (empty before).
    final_values: Vec<(FigureKind, Option<f64>)>,
}

/// A workload failure as one short plain sentence, without the error kind ("Resource: ") a `WlError` prints. The
/// memory-budget rejections become "Not enough memory: needs 8.0 GiB, limit 6.0 GiB": the one of cpu.memory
/// ("Not enough memory: this run needs 8.0 GiB, 2.0 GiB more than the 6.0 GiB it may use (75% of RAM).") and the one of
/// the mem.* workloads ("4 workers x 2048 MiB = 8192 MiB exceeds 75% of physical memory (8192 MiB); lower size_mib or
/// threads"). A leading "[role id] " tag (sys.power marks the sub-workload that failed) is kept in front of the
/// sentence. Any other message is shown as the workload wrote it. Display only: the error itself is stored and
/// exported unchanged.
pub fn failure_label(e: &workload_api::WlError) -> String {
    let m = e.message.as_str();
    let (tag, body) = match m.strip_prefix('[').and_then(|r| r.find("] ")) {
        Some(i) => m.split_at(i + 3),
        None => ("", m),
    };
    match memory_budget_short(body).or_else(|| mem_budget_short(body)) {
        Some(short) => format!("{tag}{short}"),
        None => m.to_string(),
    }
}

fn memory_budget_short(m: &str) -> Option<String> {
    let rest = m.strip_prefix("Not enough memory: this run needs ")?;
    let (need, rest) = rest.split_once(", ")?;
    let (_, rest) = rest.split_once(" more than the ")?;
    let (limit, _) = rest.split_once(" it may use")?;
    Some(format!("Not enough memory: needs {need}, limit {limit}"))
}

fn mem_budget_short(m: &str) -> Option<String> {
    let (workers, rest) = m.split_once(" workers x ")?;
    workers.parse::<u32>().ok()?;
    let (_, rest) = rest.split_once(" MiB = ")?;
    let (need, rest) = rest.split_once(" MiB exceeds 75% of physical memory (")?;
    let (total, _) = rest.split_once(" MiB);")?;
    let (need, total): (u64, u64) = (need.parse().ok()?, total.parse().ok()?);
    let mib = |v: u64| if v >= 1024 { format!("{:.1} GiB", v as f64 / 1024.0) } else { format!("{v} MiB") };
    Some(format!("Not enough memory: needs {}, limit {}", mib(need), mib(total / 4 * 3)))
}

/// A workload-error log line that several workers may have produced.
struct ErrorLine {
    /// The message without the worker.
    message: String,
    /// Workers counted in `line`.
    workers: Vec<u32>,
    /// The line as currently in the log.
    line: String,
}

/// Most distinct error messages whose lines can still absorb a repeat from another worker.
const ERROR_LINES: usize = 16;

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

/// A nanosecond count or op count as the store holds it: saturating at `i64::MAX`.
fn clamp_ns(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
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
            workload_class: None,
            ops_unit: String::new(),
            series: Vec::new(),
            throughput: RingSeries::new(RETENTION_SECS as usize),
            throughput_stats: LiveStats::default(),
            aggs: Vec::new(),
            workload_version: String::new(),
            spec: None,
            resolved_params: serde_json::Value::Null,
            iterations: 0,
            errors: 0,
            hw_errors: 0,
            hw_detections: 0,
            notes: Vec::new(),
            store: StoreStatus::Off,
            lp_noted: false,
            current_repeat: None,
            phase: None,
            phase_clock: None,
            phase_floor: 0.0,
            mem_auto_pages: false,
            log: VecDeque::new(),
            status: LiveStatus::Running,
            index: HashMap::new(),
            agg_of: Vec::new(),
            pending: BTreeMap::new(),
            workers: Vec::new(),
            max_end_ns: 0,
            max_iter_ns: 0,
            last_flushed: None,
            late_dropped: 0,
            error_lines: Vec::new(),
            telemetry_devices: None,
            workload_info: None,
            telemetry_prefix: None,
            work: store::WorkTracker::new(),
            fig_samples: HashMap::new(),
            fig_clock_pos: Vec::new(),
            fig_raw: Vec::new(),
            fig_clock_n: 0,
            drive_temp: LiveStats::default(),
            final_values: Vec::new(),
        }
    }

    /// Logs a workload error. The same message from several workers (every thread of a run that fails in `prepare`
    /// reports it) shares one line, "workload error: <message> (\u{d7}n)"; a worker's first report names the worker.
    fn log_workload_error(&mut self, worker: u32, error: &workload_api::WlError) {
        let message = failure_label(error);
        if let Some(i) = self.error_lines.iter().position(|e| e.message == message) {
            if self.error_lines[i].workers.contains(&worker) {
                // The same worker again (a later repeat): a line of its own.
                self.error_lines.remove(i);
            } else {
                let e = &mut self.error_lines[i];
                e.workers.push(worker);
                let line = format!("workload error: {message} (\u{d7}{})", e.workers.len());
                let old = std::mem::replace(&mut e.line, line.clone());
                // The old line may have scrolled out of the log; then the repeat starts a new line.
                if let Some(slot) = self.log.iter_mut().rev().find(|l| **l == old) {
                    *slot = line;
                    return;
                }
                self.error_lines.remove(i);
            }
        }
        let line = format!("workload error: worker {worker}: {message}");
        if self.error_lines.len() >= ERROR_LINES {
            self.error_lines.remove(0);
        }
        self.error_lines.push(ErrorLine { message, workers: vec![worker], line: line.clone() });
        self.push_log(line);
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
            self.throughput_stats.push(ops as f64);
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
            self.throughput_stats.push(ops as f64);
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
                self.workload_class = Some(descriptor.class);
                self.workload_version = descriptor.version.clone();
                self.spec = Some(spec.clone());
                self.resolved_params = resolved_params.clone();
                // Mixed units (a composite run) are summed, so show plain ops.
                self.ops_unit = if descriptor.ops_unit == "mixed" {
                    "ops".to_string()
                } else {
                    descriptor.ops_unit_for(resolved_params)
                };
                let secs = spec.telemetry_interval.as_secs_f64().max(1e-3);
                let cap = ((RETENTION_SECS / secs).ceil() as usize).clamp(1_000, 36_000);
                for (i, c) in channels.iter().enumerate() {
                    self.index.insert(c.id.clone(), i);
                    self.series.push(Series {
                        desc: c.clone(),
                        ring: RingSeries::new(cap),
                        stats: LiveStats::default(),
                    });
                }
                self.aggs.clear();
                self.agg_of.clear();
                self.throughput_stats = LiveStats::default();
                self.agg_of = vec![None; channels.len()];
                self.tap_figure_channels(&spec.workload_id);
                let descs: Vec<&ChannelDesc> = channels.iter().collect();
                for g in crate::monitor::chart_groups(&descs).into_iter().filter(|g| g.graph) {
                    let measured = &g.measured;
                    if measured.len() > crate::monitor::AGG_THRESHOLD {
                        for &i in measured {
                            self.agg_of[i] = Some(self.aggs.len());
                        }
                        self.aggs.push(GroupAgg {
                            group_id: g.id,
                            min: RingSeries::new(cap),
                            avg: RingSeries::new(cap),
                            max: RingSeries::new(cap),
                        });
                    }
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
                    self.push_log("live throughput includes idle time and reads below the result".into());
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
            RunEvent::SoakPhase { t_ns, phase, planned_ms } => {
                self.phase = match phase {
                    engine::SoakPhase::IdleBaseline => Some("idle baseline"),
                    engine::SoakPhase::Load => None,
                    engine::SoakPhase::Cooldown => Some("cooldown"),
                };
                let t = *t_ns as f64 / 1e9;
                self.phase_clock = match phase {
                    engine::SoakPhase::Load => None,
                    _ => Some((t, *planned_ms as f64 / 1000.0, std::time::Instant::now())),
                };
                if matches!(phase, engine::SoakPhase::Load) {
                    self.phase_floor = t;
                }
                let line = match phase {
                    engine::SoakPhase::IdleBaseline => format!("idle baseline {} (telemetry only)…", ms(*planned_ms)),
                    engine::SoakPhase::Load => "load…".to_string(),
                    engine::SoakPhase::Cooldown => format!("cooldown {} (telemetry only)…", ms(*planned_ms)),
                };
                self.push_log(line);
            }
            RunEvent::TelemetryDevices { devices, .. } => {
                self.telemetry_devices = Some(serde_json::to_value(devices).unwrap_or(serde_json::Value::Null));
                self.resolve_stressed_gpu();
            }
            RunEvent::WorkloadInfo { info, .. } => {
                // Only the first worker's description counts, as in the store.
                if self.workload_info.is_none() {
                    self.workload_info = Some(info.clone());
                    self.resolve_stressed_gpu();
                }
            }
            RunEvent::Telemetry { t_ns, readings } => {
                let t = *t_ns as f64 / 1e9;
                // Per-agg (min, max, sum, count) over this event's finite readings.
                let mut acc = vec![(f64::INFINITY, f64::NEG_INFINITY, 0.0, 0u32); self.aggs.len()];
                let t_ns_i64 = clamp_ns(*t_ns);
                let mut clock_tick: Vec<Option<f64>> = vec![None; self.fig_clock_n];
                for r in readings {
                    if let Some(&i) = self.index.get(&r.channel) {
                        self.series[i].ring.push(t, r.value);
                        self.series[i].stats.push(r.value);
                        if let Some(pos) = self.fig_clock_pos[i] {
                            clock_tick[pos] = Some(r.value);
                        }
                        if self.fig_raw[i] && r.value.is_finite() {
                            self.fig_samples.entry(r.channel.clone()).or_default().push((t_ns_i64, r.value));
                        }
                        if let (Some(a), true) = (self.agg_of[i], r.value.is_finite()) {
                            let e = &mut acc[a];
                            e.0 = e.0.min(r.value);
                            e.1 = e.1.max(r.value);
                            e.2 += r.value;
                            e.3 += 1;
                        }
                    }
                }
                for (agg, (lo, hi, sum, n)) in self.aggs.iter_mut().zip(acc) {
                    if n > 0 {
                        agg.min.push(t, lo);
                        agg.avg.push(t, sum / n as f64);
                        agg.max.push(t, hi);
                    }
                }
                if let Some(v) = figures::combine_tick(&clock_tick, figures::Combine::Mean) {
                    self.fig_samples.entry(figures::CPU_CLOCK_KEY.to_string()).or_default().push((t_ns_i64, v));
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
                self.work.push(
                    rec.repeat,
                    rec.worker,
                    clamp_ns(rec.t_start_ns),
                    clamp_ns(rec.duration_ns),
                    clamp_ns(rec.ops),
                );
                for m in rec.extra.iter().filter(|m| m.name == figures::DRIVE_TEMP_METRIC) {
                    self.drive_temp.push(m.value);
                }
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
                self.log_workload_error(*worker, error);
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
                self.current_repeat = Some(*repeat);
                self.push_log(format!("repeat {} started", repeat + 1))
            }
            RunEvent::RepeatFinished(r) => {
                // A benchmark's summed rate adds different units: its log says only that the repeat is done.
                let line = if analysis::bench::is_benchmark(&self.workload_id) {
                    format!("repeat {} finished", r.repeat + 1)
                } else {
                    format!("repeat {}: {}", r.repeat + 1, self.rate_text(r.ops_per_sec))
                };
                self.push_log(line);
            }
            RunEvent::Finished(summary) => {
                if let Some(&top) = self.pending.keys().next_back() {
                    self.flush_below(top + 1);
                }
                self.final_values = self.compute_final_values();
                let mut line = format!("finished: {}", status_word(summary.status).to_lowercase());
                if let Some(f) = &summary.failure {
                    line.push_str(&format!(" ({})", failure_label(f)));
                }
                if let Some(a) = &summary.abort {
                    line.push_str(&format!(" ({})", a.detail));
                }
                self.status = LiveStatus::Finished(summary.clone());
                self.push_log(line);
            }
        }
    }

    /// Decides which series feed the average figures of the workload (`Started`): the CPU clock source channels
    /// (kept tick-combined) and the raw channels `figures::sample_channels` names.
    fn tap_figure_channels(&mut self, workload_id: &str) {
        self.fig_clock_pos = vec![None; self.series.len()];
        self.fig_raw = vec![false; self.series.len()];
        let ids: Vec<&str> = self.series.iter().map(|s| s.desc.id.as_str()).collect();
        let set = figures::figure_set(workload_id);
        if set.contains(&FigureKind::CpuClock) {
            if let Some(src) = figures::source(FigureKind::CpuClock, &ids, None) {
                self.fig_clock_n = src.channels.len();
                for (pos, c) in src.channels.iter().enumerate() {
                    if let Some(&i) = self.index.get(c) {
                        self.fig_clock_pos[i] = Some(pos);
                    }
                }
            }
        }
        for c in figures::sample_channels(set, &ids) {
            if let Some(&i) = self.index.get(&c) {
                self.fig_raw[i] = true;
            }
        }
    }

    /// Matches the stressed GPU to its telemetry device the way the store does when it reads `devices_json`.
    fn resolve_stressed_gpu(&mut self) {
        let Some(info) = &self.workload_info else { return };
        let devices = self.telemetry_devices.clone().unwrap_or_else(|| serde_json::json!([]));
        let value = serde_json::json!({"telemetry": devices, "workload": info});
        self.telemetry_prefix = store::stressed_gpu(&value).and_then(|g| g.telemetry_prefix);
    }

    /// The sensor figures at the end of the run: peaks for the temperatures, the average over the measured work for
    /// the rest (the same rule, samples and window as `figures::stored_values` of the stored run).
    fn compute_final_values(&self) -> Vec<(FigureKind, Option<f64>)> {
        let ids = self.channel_ids();
        let prefix = figures::gpu_prefix(self.telemetry_prefix.as_deref(), &ids);
        let work = self.work.work();
        let average = |series: Vec<Vec<(i64, f64)>>, c: figures::Combine| {
            store::work_average(&figures::combine_series(&series, c), &work).ok()
        };
        figures::figure_set(&self.workload_id)
            .iter()
            .copied()
            .filter(|k| !matches!(k, FigureKind::Throughput | FigureKind::Fps))
            .map(|kind| {
                let src = figures::source(kind, &ids, prefix.as_deref());
                let value = match (kind, src) {
                    (FigureKind::DriveTemp, _) => self.drive_temp.max(),
                    (_, None) => None,
                    (FigureKind::CpuTemp | FigureKind::GpuTemp, Some(s)) => {
                        self.series_by_id(&s.channels[0]).and_then(|x| x.stats.max())
                    }
                    (FigureKind::CpuClock, Some(s)) => {
                        let ticks = self.fig_samples.get(figures::CPU_CLOCK_KEY).cloned().unwrap_or_default();
                        average(vec![ticks], s.combine)
                    }
                    (_, Some(s)) => {
                        let series = s.channels.iter().map(|c| self.fig_samples.get(c).cloned().unwrap_or_default());
                        average(series.collect(), s.combine)
                    }
                };
                (kind, value.filter(|v| v.is_finite()))
            })
            .collect()
    }

    /// Ids of the telemetry channels, in `Started.channels` order.
    pub(crate) fn channel_ids(&self) -> Vec<&str> {
        self.series.iter().map(|s| s.desc.id.as_str()).collect()
    }

    /// The series of a telemetry channel id.
    pub(crate) fn series_by_id(&self, id: &str) -> Option<&Series> {
        self.index.get(id).and_then(|&i| self.series.get(i))
    }

    /// Channel prefix of the telemetry device the stressed GPU was matched to (e.g. "nvml.gpu0_"); `None` until the
    /// run reported its devices and its GPU, or when it has no match.
    #[allow(dead_code)] // used by the run view (headline-units A2)
    pub(crate) fn stressed_gpu_prefix(&self) -> Option<&str> {
        self.telemetry_prefix.as_deref()
    }

    /// Statistics of the drive temperature the storage workloads report (the `result.nvme_temp_c` extra).
    #[allow(dead_code)] // used by the run view (headline-units A2)
    pub(crate) fn drive_temp(&self) -> &LiveStats {
        &self.drive_temp
    }

    /// The final value of a sensor figure, set when the run finished; `None` before that, for a kind the workload's
    /// set does not hold and for a sensor that is missing.
    #[allow(dead_code)] // used by the run view (headline-units A2)
    pub(crate) fn final_figure_value(&self, kind: FigureKind) -> Option<f64> {
        self.final_values.iter().find(|(k, _)| *k == kind).and_then(|(_, v)| *v)
    }

    /// Latest timestamp over all series and throughput.
    pub fn latest_t(&self) -> Option<f64> {
        self.series
            .iter()
            .filter_map(|s| s.ring.last_t())
            .chain(self.throughput.last_t())
            .reduce(f64::max)
    }

    /// Run seconds elapsed for the progress display: the latest timestamp, or, in a soak idle baseline or cooldown
    /// (where no telemetry may arrive), the phase start plus the wall time since it began (capped at the phase's
    /// planned length), and never less than the start of the load. `None` before any of them is known.
    pub fn progress_elapsed(&self) -> Option<f64> {
        let clock = self.phase_clock.map(|(t, planned, at)| t + at.elapsed().as_secs_f64().min(planned));
        let floor = (self.phase_floor > 0.0).then_some(self.phase_floor);
        [self.latest_t(), clock, floor].into_iter().flatten().reduce(f64::max)
    }

    /// Earliest timestamp over all series and throughput.
    pub fn earliest_t(&self) -> Option<f64> {
        self.series
            .iter()
            .filter_map(|s| s.ring.first_t())
            .chain(self.throughput.first_t())
            .reduce(f64::min)
    }

    /// Score of the finished run, computed like the history view does; `None` while running.
    pub fn score(&self) -> Option<store::score::RunScore> {
        let LiveStatus::Finished(summary) = &self.status else { return None };
        Some(store::score::evaluate(
            &self.workload_id,
            &self.workload_version,
            self.spec.as_ref(),
            Some(&self.resolved_params),
            Some(summary),
        ))
    }

    /// Headline scores of the finished benchmark run; empty while running and for any other workload.
    pub fn headlines(&self) -> Vec<store::score::Headline> {
        let LiveStatus::Finished(summary) = &self.status else { return Vec::new() };
        store::score::headlines(
            &self.workload_id,
            &self.workload_version,
            self.spec.as_ref(),
            Some(&self.resolved_params),
            Some(summary),
        )
    }

    /// Per-part results of the finished benchmark run; None while running and for any other workload.
    pub fn part_scores(&self) -> Option<Vec<store::score::PartScore>> {
        let LiveStatus::Finished(summary) = &self.status else { return None };
        store::score::part_scores(&self.workload_id, &self.workload_version, Some(summary))
    }

    /// Planned run length in seconds (duration x repeats, plus a soak's idle baseline and cooldown); `None` for
    /// iteration-bounded or unbounded runs. A benchmark's stored duration is a cap per part, so its plan is the
    /// nominal length (parts x part length x repeats).
    pub fn planned_secs(&self) -> Option<f64> {
        let spec = self.spec.as_ref()?;
        if let Some(def) = analysis::bench::bench_def(&spec.workload_id) {
            return Some(crate::bench_view::nominal_secs(def) as f64);
        }
        let d = spec.duration.as_secs_f64();
        // A soak adds its idle baseline and cooldown once, outside duration x repeats.
        let soak = spec.soak.map_or(0.0, |s| (s.idle_before_ms + s.cooldown_ms) as f64 / 1000.0);
        (spec.max_iterations.is_none() && d > 0.0).then(|| d * f64::from(spec.repeats.max(1)) + soak)
    }

    /// Last throughput value.
    pub fn current_ops_per_sec(&self) -> Option<f64> {
        let n = self.throughput.len();
        n.checked_sub(1)
            .and_then(|i| self.throughput.get(i))
            .map(|p| p[1])
    }

    /// Derived wall-clock FPS of a scene workload (`gpu.raster`, `gpu.ray`) at `ops_per_sec`; `None` otherwise.
    pub fn fps(&self, ops_per_sec: f64) -> Option<f64> {
        analysis::fps::derived_fps(&self.workload_id, Some(&self.resolved_params), ops_per_sec)
    }

    /// `ops_per_sec` as a rate in the run's unit, followed by the derived FPS of a scene run.
    pub fn rate_text(&self, ops_per_sec: f64) -> String {
        analysis::fps::with_fps(fmt_rate(ops_per_sec, &self.ops_unit), self.fps(ops_per_sec))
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

    /// `started` with every channel in `unit`.
    fn started_unit(channels: &[&str], unit: &str) -> RunEvent {
        let mut ev = started(channels);
        if let RunEvent::Started { channels, .. } = &mut ev {
            for c in channels.iter_mut() {
                c.unit = unit.into();
            }
        }
        ev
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
                stresses: Vec::new(),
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
        assert!(l.log.iter().any(|s| s == "live throughput includes idle time and reads below the result"));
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

    #[test]
    fn current_repeat_follows_repeat_started_and_resets() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        assert_eq!(l.current_repeat, None);
        l.apply(&RunEvent::RepeatStarted { repeat: 0, t_ns: 0 });
        assert_eq!(l.current_repeat, Some(0));
        l.apply(&RunEvent::RepeatStarted { repeat: 2, t_ns: 0 });
        assert_eq!(l.current_repeat, Some(2));
        assert!(l.log.iter().any(|s| s == "repeat 3 started"));
        l.apply(&started(&[]));
        assert_eq!(l.current_repeat, None);
    }

    #[test]
    fn soak_phase_is_tracked_and_reset_by_started() {
        let ev = |phase| RunEvent::SoakPhase { t_ns: 0, phase, planned_ms: 1000 };
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        assert_eq!(l.phase, None);
        l.apply(&ev(engine::SoakPhase::IdleBaseline));
        assert_eq!(l.phase, Some("idle baseline"));
        l.apply(&ev(engine::SoakPhase::Load));
        assert_eq!(l.phase, None);
        l.apply(&ev(engine::SoakPhase::Cooldown));
        assert_eq!(l.phase, Some("cooldown"));
        l.apply(&started(&[]));
        assert_eq!(l.phase, None);
        assert!(l.phase_clock.is_none());
        assert_eq!(l.phase_floor, 0.0);
        assert!(l.log.iter().all(|s| !s.starts_with("cooldown")));
    }

    #[test]
    fn soak_progress_never_goes_backwards_at_load() {
        let ev = |t_ns, phase| RunEvent::SoakPhase { t_ns, phase, planned_ms: 30_000 };
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        assert_eq!(l.progress_elapsed(), None);
        l.apply(&ev(0, engine::SoakPhase::IdleBaseline));
        assert!(l.progress_elapsed().is_some_and(|t| (0.0..30.0).contains(&t)));
        // The load starts at 30 s with no telemetry or iteration yet: the elapsed time stays at that point.
        l.apply(&ev(30_000_000_000, engine::SoakPhase::Load));
        assert!(l.phase_clock.is_none());
        assert!(l.progress_elapsed().unwrap() >= 30.0);
    }

    #[test]
    fn clean_pass_needs_a_clean_completed_run_with_hw_detection() {
        let mut s = summary();
        s.hw_sources = vec!["whea".to_string()];
        assert!(clean_pass(&s));
        let mut t = s.clone();
        t.hw_sources.clear();
        assert!(!clean_pass(&t), "detection did not run");
        let mut t = s.clone();
        t.errors = 1;
        assert!(!clean_pass(&t));
        let mut t = s.clone();
        t.hw_errors = 1;
        assert!(!clean_pass(&t));
        let mut t = s.clone();
        t.hw_memory_errors = 1;
        assert!(!clean_pass(&t));
        for st in [RunStatus::CompletedWithErrors, RunStatus::Cancelled, RunStatus::Aborted, RunStatus::Failed] {
            let mut t = s.clone();
            t.status = st;
            assert!(!clean_pass(&t), "{st:?}");
        }
    }

    #[test]
    fn status_words_are_the_header_words() {
        let words: Vec<&str> = [
            RunStatus::Completed,
            RunStatus::CompletedWithErrors,
            RunStatus::Cancelled,
            RunStatus::Aborted,
            RunStatus::Failed,
        ]
        .into_iter()
        .map(status_word)
        .collect();
        assert_eq!(words, ["Completed", "Completed with errors", "Cancelled", "Aborted", "Failed"]);
    }

    #[test]
    fn finished_log_line_uses_plain_words() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        let mut s = summary();
        s.status = RunStatus::CompletedWithErrors;
        l.apply(&RunEvent::Finished(s));
        assert_eq!(l.log.back().map(String::as_str), Some("finished: completed with errors"));
        let mut s = summary();
        s.status = RunStatus::Failed;
        s.failure = Some(workload_api::WlError::new(workload_api::ErrorKind::Resource, "boom"));
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&RunEvent::Finished(s));
        assert_eq!(l.log.back().map(String::as_str), Some("finished: failed (boom)"));
    }

    const BUDGET: &str =
        "Not enough memory: this run needs 8.0 GiB, 2.0 GiB more than the 6.0 GiB it may use (75% of RAM).";

    fn wl_error(worker: u32, kind: workload_api::ErrorKind, message: &str) -> RunEvent {
        RunEvent::WorkloadError {
            repeat: 0,
            worker,
            t_ns: 0,
            error: workload_api::WlError::new(kind, message),
            lp: None,
        }
    }

    #[test]
    fn failure_label_is_one_short_sentence() {
        use workload_api::{ErrorKind, WlError};
        let e = WlError::new(ErrorKind::Resource, BUDGET);
        assert_eq!(failure_label(&e), "Not enough memory: needs 8.0 GiB, limit 6.0 GiB");
        let e = WlError::new(
            ErrorKind::Resource,
            "Not enough memory: this run needs 768 MiB, 168 MiB more than the 600 MiB it may use (75% of RAM).",
        );
        assert_eq!(failure_label(&e), "Not enough memory: needs 768 MiB, limit 600 MiB");
        // Any other message is the workload's own words, without the kind prefix.
        let e = WlError::new(ErrorKind::Resource, "buffer allocation failed: out of memory");
        assert_eq!(failure_label(&e), "buffer allocation failed: out of memory");
        let e = WlError::new(ErrorKind::Internal, "coordinator panicked: x");
        assert_eq!(failure_label(&e), "coordinator panicked: x");
        let e = WlError::new(
            ErrorKind::Resource,
            "4 workers x 2048 MiB = 8192 MiB exceeds 75% of physical memory (8192 MiB); lower size_mib or threads",
        );
        assert_eq!(failure_label(&e), "Not enough memory: needs 8.0 GiB, limit 6.0 GiB");
        let e = WlError::new(
            ErrorKind::Resource,
            "3 workers x 256 MiB = 768 MiB exceeds 75% of physical memory (1000 MiB); lower size_mib or threads",
        );
        assert_eq!(failure_label(&e), "Not enough memory: needs 768 MiB, limit 750 MiB");
        // sys.power tags the failing role; the tag stays in front of the short sentence.
        let tagged = |m: &str| failure_label(&WlError::new(ErrorKind::Resource, m));
        assert_eq!(
            tagged(
                "[memory cpu.memory] Not enough memory: this run needs 8.0 GiB, 2.0 GiB more than the 6.0 GiB it may \
                 use (75% of RAM)."
            ),
            "[memory cpu.memory] Not enough memory: needs 8.0 GiB, limit 6.0 GiB"
        );
        assert_eq!(
            tagged(
                "[memory mem.pattern] 4 workers x 2048 MiB = 8192 MiB exceeds 75% of physical memory (8192 MiB); lower \
                 size_mib or threads"
            ),
            "[memory mem.pattern] Not enough memory: needs 8.0 GiB, limit 6.0 GiB"
        );
        assert_eq!(tagged("[cpu cpu.t] boom"), "[cpu cpu.t] boom");
        let mid = "x 3 workers x 2 MiB = 6 MiB exceeds 75% of physical memory (4 MiB); y";
        assert_eq!(tagged(mid), mid);
        // A message that only starts like a budget one is left alone.
        let e = WlError::new(ErrorKind::Resource, "3 workers x big");
        assert_eq!(failure_label(&e), "3 workers x big");
        let e = WlError::new(ErrorKind::Resource, "Not enough memory: this run needs lots");
        assert_eq!(failure_label(&e), "Not enough memory: this run needs lots");
    }

    #[test]
    fn one_message_from_several_workers_is_one_log_line() {
        use workload_api::ErrorKind::{self, Resource};
        let mut l = LiveRun::new();
        l.apply(&started_n(&[], 4));
        let lines =
            |l: &LiveRun| l.log.iter().filter(|s| s.starts_with("workload error:")).cloned().collect::<Vec<_>>();
        l.apply(&wl_error(0, Resource, BUDGET));
        assert_eq!(lines(&l), ["workload error: worker 0: Not enough memory: needs 8.0 GiB, limit 6.0 GiB"]);
        for w in 1..4 {
            l.apply(&wl_error(w, Resource, BUDGET));
        }
        assert_eq!(lines(&l), ["workload error: Not enough memory: needs 8.0 GiB, limit 6.0 GiB (\u{d7}4)"]);
        // Every report still counts as an error.
        assert_eq!(l.errors, 4);
        // A different message gets its own line, also between repeats of the first.
        l.apply(&wl_error(0, ErrorKind::Internal, "other"));
        l.apply(&wl_error(1, Resource, BUDGET));
        assert_eq!(lines(&l).len(), 3, "{:?}", lines(&l));
        assert_eq!(lines(&l)[1], "workload error: worker 0: other");
    }

    #[test]
    fn one_worker_repeating_a_message_keeps_every_line() {
        use workload_api::ErrorKind::Config;
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        for _ in 0..3 {
            l.apply(&wl_error(0, Config, "bad"));
        }
        let n = l.log.iter().filter(|s| s.as_str() == "workload error: worker 0: bad").count();
        assert_eq!(n, 3);
    }

    #[test]
    fn late_drops_are_counted_but_not_logged() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&iter_ev(1, 7));
        l.apply(&iter_ev(2, 1));
        l.apply(&iter_ev(1, 3)); // bucket 1 already flushed: dropped
        assert_eq!(l.late_dropped(), 1);
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(l.log.back().map(String::as_str), Some("finished: completed"));
        assert!(!l.log.iter().any(|s| s.starts_with("chart dropped")));
    }

    #[test]
    fn repeat_log_uses_the_rate_formatter() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        let r = engine::RepeatSummary {
            repeat: 1,
            wall_ns: 1_000_000_000,
            busy_ns: 1_000_000_000,
            ops: 1_234_567,
            bytes: 0,
            ops_per_sec: 1_234_567.0,
            iterations: 3,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        };
        l.apply(&RunEvent::RepeatFinished(r));
        assert_eq!(l.log.back().map(String::as_str), Some("repeat 2: 1.23 M op/s"));
    }

    /// A `RepeatFinished` event of `ops_per_sec` for repeat index 0.
    fn repeat_finished(ops_per_sec: f64) -> RunEvent {
        RunEvent::RepeatFinished(engine::RepeatSummary {
            repeat: 0,
            wall_ns: 1_000_000_000,
            busy_ns: 1_000_000_000,
            ops: ops_per_sec as u64,
            bytes: 0,
            ops_per_sec,
            iterations: 3,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        })
    }

    #[test]
    fn a_benchmark_repeat_log_line_has_no_rate_and_the_other_workloads_keep_theirs() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        l.apply(&repeat_finished(123_456_789.0));
        let rate = l.rate_text(123_456_789.0);
        assert_eq!(l.log.back().cloned(), Some(format!("repeat 1: {rate}")));
        let mut b = LiveRun::new();
        b.apply(&started(&[]));
        b.workload_id = "bench.cpu".into();
        b.apply(&repeat_finished(123_456_789.0));
        assert_eq!(b.log.back().map(String::as_str), Some("repeat 1 finished"));
        assert!(!b.log.iter().any(|line| line.contains(&rate)), "{:?}", b.log);
    }

    #[test]
    fn repeat_log_shows_the_derived_fps_of_a_scene_run() {
        let mut l = LiveRun::new();
        let mut ev = started(&[]);
        if let RunEvent::Started { spec, resolved_params, .. } = &mut ev {
            spec.workload_id = "gpu.raster".into();
            *resolved_params = serde_json::json!({ "api": "vulkan", "width": 100, "height": 10 });
        }
        l.apply(&ev);
        l.apply(&repeat_finished(2.0e6));
        let line = l.log.back().cloned().unwrap_or_default();
        assert!(line.contains("2000 FPS (wall clock)"), "{line}");
        assert_eq!(l.fps(2.0e6), Some(2000.0));
        assert!(l.rate_text(2.0e6).starts_with(&fmt_rate(2.0e6, &l.ops_unit)));
    }

    #[test]
    fn repeat_log_has_no_fps_for_other_workloads() {
        let mut l = LiveRun::new();
        let mut ev = started(&[]);
        if let RunEvent::Started { spec, resolved_params, .. } = &mut ev {
            spec.workload_id = "cpu.heat".into();
            *resolved_params = serde_json::json!({ "width": 100, "height": 10 });
        }
        l.apply(&ev);
        l.apply(&repeat_finished(2.0e6));
        let line = l.log.back().cloned().unwrap_or_default();
        assert!(!line.contains("FPS"), "{line}");
        assert_eq!(l.fps(2.0e6), None);
    }

    #[test]
    fn live_stats_push_and_ignore_non_finite() {
        let mut s = LiveStats::default();
        assert_eq!((s.avg(), s.last(), s.min(), s.max()), (None, None, None, None));
        for v in [3.0, f64::NAN, -1.0, f64::INFINITY, 7.0] {
            s.push(v);
        }
        assert_eq!(s.n, 3);
        assert_eq!(s.last(), Some(7.0));
        assert_eq!(s.min(), Some(-1.0));
        assert_eq!(s.max(), Some(7.0));
        assert_eq!(s.avg(), Some(3.0));
    }

    #[test]
    fn throughput_stats_follow_flushed_points() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        for (s, o) in [(0, 10), (1, 7), (2, 1), (3, 1)] {
            l.apply(&iter_ev(s, o));
        }
        assert_eq!(l.throughput_stats.n as usize, l.throughput.len());
        assert_eq!(l.throughput_stats.max(), Some(10.0));
        assert_eq!(l.throughput_stats.last(), l.current_ops_per_sec());
    }

    #[test]
    fn many_series_of_one_group_get_one_agg() {
        let ids: Vec<String> = (0..8).map(|i| format!("p.core{i}_a")).collect();
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        let mut l = LiveRun::new();
        // Unit "A" with kind Other is graphable.
        l.apply(&started_unit(&refs, "A"));
        assert_eq!(l.aggs.len(), 1);
        for k in 0..3u64 {
            let readings = ids
                .iter()
                .enumerate()
                .map(|(i, c)| Reading { channel: c.clone(), value: (i as u64 + k * 10) as f64 })
                .collect();
            l.apply(&RunEvent::Telemetry { t_ns: k * 1_000_000_000, readings });
        }
        let a = &l.aggs[0];
        assert_eq!((a.min.len(), a.avg.len(), a.max.len()), (3, 3, 3));
        assert_eq!(a.min.get(2), Some([2.0, 20.0]));
        assert_eq!(a.avg.get(2), Some([2.0, 23.5]));
        assert_eq!(a.max.get(2), Some([2.0, 27.0]));
        assert_eq!(l.series[7].stats.max(), Some(27.0));
        // Groups at or below the threshold are not aggregated.
        let mut l = LiveRun::new();
        l.apply(&started_unit(&["p.core0_a", "p.core1_a"], "A"));
        assert!(l.aggs.is_empty());
    }

    #[test]
    fn non_graph_groups_get_no_agg() {
        let ids: Vec<String> = (0..8).map(|i| format!("p.core{i}_a")).collect();
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        let mut l = LiveRun::new();
        // Unit "u" with kind Other is table-only.
        l.apply(&started(&refs));
        assert!(l.aggs.is_empty());
    }

    #[test]
    fn planned_secs_needs_a_duration_bound_run() {
        let mut l = LiveRun::new();
        assert_eq!(l.planned_secs(), None);
        l.apply(&started(&[]));
        let mut spec = RunSpec::new("x", Mode::Stress);
        spec.duration = std::time::Duration::from_secs(20);
        spec.repeats = 3;
        spec.max_iterations = None;
        l.spec = Some(spec.clone());
        assert_eq!(l.planned_secs(), Some(60.0));
        spec.max_iterations = Some(10);
        l.spec = Some(spec.clone());
        assert_eq!(l.planned_secs(), None);
        spec.max_iterations = None;
        // A soak adds its idle baseline and cooldown once to duration x repeats.
        spec.duration = std::time::Duration::from_secs(60);
        spec.repeats = 1;
        spec.soak = Some(engine::Soak { idle_before_ms: 30_000, cooldown_ms: 30_000 });
        l.spec = Some(spec.clone());
        assert_eq!(l.planned_secs(), Some(120.0));
        spec.max_iterations = Some(10);
        l.spec = Some(spec.clone());
        assert_eq!(l.planned_secs(), None);
        spec.max_iterations = None;
        spec.soak = None;
        spec.duration = std::time::Duration::ZERO;
        l.spec = Some(spec);
        assert_eq!(l.planned_secs(), None);
    }

    #[test]
    fn a_benchmark_plans_its_nominal_length_not_the_part_caps() {
        let mut l = LiveRun::new();
        for (id, nominal) in [("bench.cpu", 240.0), ("bench.gpu", 300.0)] {
            let def = analysis::bench::bench_def(id).unwrap();
            let mut spec = crate::bench_view::bench_spec(def, &Default::default(), 1, "");
            // The stored duration is a cap per part and would triple the plan.
            assert!(spec.duration.as_secs_f64() * f64::from(spec.repeats) > nominal);
            l.spec = Some(spec.clone());
            assert_eq!(l.planned_secs(), Some(nominal), "{id}");
            spec.max_iterations = Some(1);
            l.spec = Some(spec);
            assert_eq!(l.planned_secs(), Some(nominal), "{id}: the cap does not apply to a benchmark");
        }
    }

    #[test]
    fn headlines_and_parts_only_when_finished_and_only_for_a_benchmark() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        assert!(l.headlines().is_empty() && l.part_scores().is_none());
        l.apply(&RunEvent::Finished(summary()));
        assert!(l.headlines().is_empty(), "not a benchmark");
        assert!(l.part_scores().is_none());
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        l.workload_id = def.id.to_string();
        l.workload_version = def.version.to_string();
        assert_eq!(l.headlines().len(), def.groups.len());
        assert_eq!(l.part_scores(), Some(Vec::new()), "no repeat has a part result");
        let mut running = LiveRun::new();
        running.workload_id = def.id.to_string();
        running.workload_version = def.version.to_string();
        assert!(running.headlines().is_empty() && running.part_scores().is_none());
    }

    #[test]
    fn score_only_when_finished() {
        let mut l = LiveRun::new();
        l.apply(&started(&[]));
        assert!(l.score().is_none());
        l.apply(&RunEvent::Finished(summary()));
        assert!(matches!(l.score(), Some(store::score::RunScore::NotScored(_))));
        assert_eq!(l.workload_version, "1");
    }
    // ---- headline figures ----

    /// `started` for the workload `id`.
    fn started_as(id: &str, channels: &[&str]) -> RunEvent {
        let mut ev = started(channels);
        if let RunEvent::Started { spec, descriptor, .. } = &mut ev {
            spec.workload_id = id.into();
            descriptor.id = id.into();
        }
        ev
    }

    fn tele_vals(t_ns: u64, values: &[(&str, f64)]) -> RunEvent {
        RunEvent::Telemetry {
            t_ns,
            readings: values.iter().map(|(c, v)| Reading { channel: (*c).into(), value: *v }).collect(),
        }
    }

    /// `n` iterations of 100 ms back to back from `from_ms` (worker 0, one op each).
    fn work_rows(l: &mut LiveRun, from_ms: u64, n: u64) {
        for i in 0..n {
            l.apply(&iter_at(0, (from_ms + i * 100) * 1_000_000, 100_000_000, 1));
        }
    }

    fn figure_values(l: &LiveRun) -> Vec<(FigureKind, Option<String>)> {
        figures::live_figures(l).into_iter().map(|f| (f.kind, f.value)).collect()
    }

    fn captions(l: &LiveRun) -> Vec<String> {
        figures::live_figures(l).into_iter().map(|f| f.caption).collect()
    }

    fn w(v: f64) -> Option<String> {
        Some(analysis::units::fmt_value(v, "W"))
    }

    /// A `sys.power` run: work from 1 s to 3 s, readings every 500 ms to 4 s, CPU and GPU power high only while the
    /// work runs (the 1.0 s reading still belongs to the interval before the work).
    fn sys_power_run(channels: &[&str], with_gpu: bool) -> LiveRun {
        let mut l = LiveRun::new();
        l.apply(&started_as("sys.power", channels));
        work_rows(&mut l, 1_000, 20);
        let cpu = [10.0, 10.0, 10.0, 100.0, 100.0, 120.0, 120.0, 10.0, 10.0];
        let gpu = [20.0, 20.0, 20.0, 200.0, 200.0, 220.0, 220.0, 20.0, 20.0];
        for k in 0..9usize {
            let mut v = vec![("synthetic.package_power", cpu[k])];
            if with_gpu {
                v.push(("nvml.gpu0_power", gpu[k]));
            }
            l.apply(&tele_vals(k as u64 * 500_000_000, &v));
        }
        l
    }

    #[test]
    fn sys_power_figures_now_and_averaged_over_the_work() {
        let mut l = sys_power_run(&["synthetic.package_power", "nvml.gpu0_power"], true);
        // Running: the latest readings, CPU + GPU is their sum.
        assert_eq!(
            figure_values(&l),
            [(FigureKind::CpuGpuPower, w(30.0)), (FigureKind::CpuPower, w(10.0)), (FigureKind::GpuPower, w(20.0))]
        );
        assert_eq!(captions(&l), ["CPU + GPU power (now)", "CPU package power (now)", "GPU power (now)"]);
        assert_eq!(l.final_figure_value(FigureKind::CpuPower), None);
        l.apply(&RunEvent::Finished(summary()));
        // Finished: the averages over the work only (readings 1.5 to 3.0 s), the readings outside it do not count.
        assert_eq!(captions(&l), ["CPU + GPU power (avg)", "CPU package power (avg)", "GPU power (avg)"]);
        assert_eq!(
            figure_values(&l),
            [(FigureKind::CpuGpuPower, w(320.0)), (FigureKind::CpuPower, w(110.0)), (FigureKind::GpuPower, w(210.0))]
        );
        assert_eq!(l.final_figure_value(FigureKind::GpuPower), Some(210.0));
        assert_eq!(l.final_figure_value(FigureKind::Throughput), None);
        // Another run resets everything.
        l.apply(&started_as("sys.power", &["synthetic.package_power"]));
        assert_eq!(l.final_figure_value(FigureKind::CpuPower), None);
        assert!(matches!(l.status, LiveStatus::Running));
    }

    #[test]
    fn a_run_without_nvml_channels_has_no_gpu_figures_never_zero() {
        let mut l = sys_power_run(&["synthetic.package_power"], false);
        let none = |l: &LiveRun| {
            let f = figure_values(l);
            assert_eq!(f[0], (FigureKind::CpuGpuPower, None), "{f:?}");
            assert_eq!(f[2], (FigureKind::GpuPower, None), "{f:?}");
            assert!(f[1].1.is_some(), "{f:?}");
        };
        none(&l);
        l.apply(&RunEvent::Finished(summary()));
        none(&l);
        assert_eq!(figure_values(&l)[1], (FigureKind::CpuPower, w(110.0)));
        assert_eq!(l.final_figure_value(FigureKind::GpuPower), None);
    }

    fn two_gpu_events() -> [RunEvent; 2] {
        let device = |i: u32, pci: &str| telemetry::TelemetryDevice {
            provider: "nvml".into(),
            channel_prefix: format!("nvml.gpu{i}_"),
            name: "RTX".into(),
            pci_bus_id: Some(pci.into()),
            ..Default::default()
        };
        [
            RunEvent::TelemetryDevices {
                t_ns: 0,
                devices: vec![device(0, "00000000:01:00.0"), device(1, "00000000:0A:00.0")],
            },
            RunEvent::WorkloadInfo {
                repeat: 0,
                worker: 0,
                t_ns: 1,
                info: serde_json::json!({
                    "kind": "gpu", "name": "RTX", "vulkan_index": 1, "pci_bus_id": "00000000:0A:00.0", "luid": null
                }),
            },
        ]
    }

    const TWO_GPUS: [&str; 6] = [
        "nvml.gpu0_power",
        "nvml.gpu1_power",
        "nvml.gpu0_temp",
        "nvml.gpu1_temp",
        "nvml.gpu0_graphics_clock",
        "nvml.gpu1_graphics_clock",
    ];

    fn two_gpu_run(events: &[RunEvent]) -> LiveRun {
        let mut l = LiveRun::new();
        l.apply(&started_as("gpu.compute", &TWO_GPUS));
        for e in events {
            l.apply(e);
        }
        work_rows(&mut l, 1_000, 20);
        for k in 0..9u64 {
            l.apply(&tele_vals(
                k * 500_000_000,
                &[
                    ("nvml.gpu0_power", 50.0),
                    ("nvml.gpu1_power", 200.0),
                    ("nvml.gpu0_temp", 40.0),
                    ("nvml.gpu1_temp", 60.0 + k as f64),
                    ("nvml.gpu0_graphics_clock", 1000.0),
                    ("nvml.gpu1_graphics_clock", 2000.0),
                ],
            ));
        }
        l
    }

    fn gpu_figures(l: &LiveRun) -> Vec<Option<String>> {
        figure_values(l).into_iter().filter(|(k, _)| *k != FigureKind::Throughput).map(|(_, v)| v).collect()
    }

    #[test]
    fn the_stressed_gpu_decides_which_nvml_channels_the_figures_read() {
        let [devices, info] = two_gpu_events();
        let mut l = two_gpu_run(&[devices.clone(), info.clone()]);
        assert_eq!(l.stressed_gpu_prefix(), Some("nvml.gpu1_"));
        let fmt = |v: f64, u: &str| Some(analysis::units::fmt_value(v, u));
        // gpu.compute: GpuClock, VramClock (no channel), GpuTemp, GpuPower.
        assert_eq!(gpu_figures(&l), [fmt(2000.0, "MHz"), None, fmt(68.0, "C"), fmt(200.0, "W")]);
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(gpu_figures(&l), [fmt(2000.0, "MHz"), None, fmt(68.0, "C"), fmt(200.0, "W")]);
        // The same sequence the other way round, and a second WorkloadInfo that does not count.
        let other = RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 1,
            t_ns: 2,
            info: serde_json::json!({"kind": "gpu", "name": "RTX", "pci_bus_id": "00000000:01:00.0"}),
        };
        let l = two_gpu_run(&[info.clone(), devices.clone(), other]);
        assert_eq!(l.stressed_gpu_prefix(), Some("nvml.gpu1_"));
        // Without the events two GPUs cannot be told apart: nothing is guessed.
        let mut l = two_gpu_run(&[]);
        assert_eq!(l.stressed_gpu_prefix(), None);
        assert_eq!(gpu_figures(&l), [None, None, None, None]);
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(gpu_figures(&l), [None, None, None, None]);
        // A single GPU needs no events.
        let mut one = LiveRun::new();
        one.apply(&started_as("gpu.compute", &["nvml.gpu0_power", "nvml.gpu0_temp"]));
        one.apply(&tele_vals(0, &[("nvml.gpu0_power", 77.0), ("nvml.gpu0_temp", 55.0)]));
        assert_eq!(gpu_figures(&one), [None, None, Some(analysis::units::fmt_value(55.0, "C")), w(77.0)]);
    }

    fn storage_iter(sec: u64, temp: Option<f64>) -> RunEvent {
        RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker: 0,
            index: sec,
            t_start_ns: sec * 1_000_000_000,
            duration_ns: 500_000_000,
            ops: 100,
            bytes: 0,
            extra: temp
                .map(|v| workload_api::Metric { name: "result.nvme_temp_c".into(), unit: "C".into(), value: v })
                .into_iter()
                .collect(),
            lp: None,
        })
    }

    #[test]
    fn a_storage_run_reports_the_drive_temperature_from_the_iteration_extras() {
        let mut l = LiveRun::new();
        l.apply(&started_as("storage.throughput", &[]));
        for (sec, t) in [(0, 40.0), (1, 45.0), (2, 43.0), (3, 42.5)] {
            l.apply(&storage_iter(sec, Some(t)));
        }
        let c = analysis::units::fmt_value(42.5, "C");
        assert_eq!(l.drive_temp().last(), Some(42.5));
        let f = figure_values(&l);
        assert_eq!(f.iter().map(|(k, _)| *k).collect::<Vec<_>>(), [FigureKind::Throughput, FigureKind::DriveTemp]);
        assert!(f[0].1.is_some(), "{f:?}");
        assert_eq!(f[1].1.as_deref(), Some(c.as_str()));
        assert_eq!(captions(&l)[1], "Drive temperature (now)");
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(captions(&l)[1], "Drive temperature (peak)");
        assert_eq!(figure_values(&l)[1].1, Some(analysis::units::fmt_value(45.0, "C")));
        // The extra is the only source: another metric, or none, leaves the figure missing.
        let mut l = LiveRun::new();
        l.apply(&started_as("storage.sustained", &[]));
        l.apply(&storage_iter(0, None));
        l.apply(&iter_at(0, 1_000_000_000, 500_000_000, 1));
        assert_eq!(figure_values(&l)[1], (FigureKind::DriveTemp, None));
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(figure_values(&l)[1], (FigureKind::DriveTemp, None));
        assert_eq!(l.final_figure_value(FigureKind::DriveTemp), None);
    }

    #[test]
    fn a_cpu_clock_run_has_no_throughput_and_averages_the_cores_per_tick() {
        let mut l = LiveRun::new();
        l.apply(&started_as("cpu.clock", &["synthetic.core0_clock", "synthetic.core1_clock", "synthetic.package_temp"]));
        work_rows(&mut l, 1_000, 20);
        for k in 0..9u64 {
            let inside = (3..=6).contains(&k);
            let (a, b) = if inside { (3000.0, 4000.0 + k as f64) } else { (500.0, 600.0) };
            l.apply(&tele_vals(
                k * 500_000_000,
                &[("synthetic.core0_clock", a), ("synthetic.core1_clock", b), ("synthetic.package_temp", 50.0 + k as f64)],
            ));
        }
        let f = figure_values(&l);
        assert_eq!(f.iter().map(|(k, _)| *k).collect::<Vec<_>>(), [FigureKind::CpuClock, FigureKind::CpuTemp, FigureKind::CpuPower]);
        // Now: the mean of the cores' latest readings; no CPU power channel: missing.
        assert_eq!(f[0].1, Some(analysis::units::fmt_value(550.0, "MHz")));
        assert_eq!(f[2].1, None);
        l.apply(&RunEvent::Finished(summary()));
        // Ticks 3 to 6 (1.5 s to 3.0 s) are inside the work: core 1 reads 4003 to 4006.
        let avg = l.final_figure_value(FigureKind::CpuClock).unwrap();
        let ticks: Vec<f64> = (3..=6).map(|k| (3000.0 + 4000.0 + k as f64) / 2.0).collect();
        assert!((avg - ticks.iter().sum::<f64>() / 4.0).abs() < 1e-9, "{avg}");
        assert_eq!(l.final_figure_value(FigureKind::CpuTemp), Some(58.0));
        assert_eq!(captions(&l), ["CPU active clock (avg)", "CPU temperature (peak)", "CPU package power (avg)"]);
    }

    #[test]
    fn a_plugin_run_has_exactly_one_throughput_figure_in_its_unit() {
        let mut l = LiveRun::new();
        l.apply(&started_as("cpu.acme.demo", &["synthetic.package_power"]));
        assert_eq!(figure_values(&l), [(FigureKind::Throughput, None)]);
        for (s, o) in [(0, 10), (0, 5), (1, 7)] {
            l.apply(&iter_ev(s, o));
        }
        let current = l.current_ops_per_sec().expect("a throughput point");
        assert_eq!(figure_values(&l), [(FigureKind::Throughput, Some(fmt_rate(current, "op")))]);
        assert_eq!(captions(&l), ["Throughput (now)"]);
        // Finished without a usable repeat rate: nothing to show.
        l.apply(&RunEvent::Finished(summary()));
        assert_eq!(captions(&l), ["Throughput (mean)"]);
        assert_eq!(figure_values(&l), [(FigureKind::Throughput, None)]);
        let mut done = summary();
        done.repeats = vec![engine::RepeatSummary {
            repeat: 0,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: 2.0e6,
            iterations: 1,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        }];
        l.apply(&RunEvent::Finished(done));
        assert_eq!(figure_values(&l), [(FigureKind::Throughput, Some(fmt_rate(2.0e6, "op")))]);
    }

    #[test]
    fn a_gpu_scene_run_adds_fps_to_the_throughput() {
        let mut l = LiveRun::new();
        let mut ev = started_as("gpu.mixed", &[]);
        if let RunEvent::Started { resolved_params, .. } = &mut ev {
            *resolved_params = serde_json::json!({"width": 10, "height": 10});
        }
        l.apply(&ev);
        for (s, o) in [(0, 1000), (1, 1000), (2, 1)] {
            l.apply(&iter_ev(s, o));
        }
        let current = l.current_ops_per_sec().expect("a point");
        let f = figure_values(&l);
        assert_eq!(f[0].0, FigureKind::Throughput);
        assert_eq!(f[1], (FigureKind::Fps, Some(analysis::fps::fmt_fps_compact(current / 100.0))));
    }
}
