//! Stressbench engine: registry, run specification, typed event stream and runner.
//!
//! The event contract defined here is frozen once M0b lands; afterwards changes are additive only
//! (every new field must carry `#[serde(default)]`).
#![forbid(unsafe_code)]

mod abort;
pub mod panic_log;
mod registry;
mod run;

pub use abort::{unsatisfied_limits, AbortInfo, AbortKind, AbortLimits, ChannelLimit, UnsatisfiedLimit};
pub use registry::Registry;
pub use platform::{LogicalProcessor, SystemInfo, Topology};
pub use run::{Engine, RunHandle};

use serde::{Deserialize, Serialize};
use std::time::Duration;
use telemetry::{ChannelDesc, Reading};
use workload_api::{Descriptor, Metric, Mode, WlError};

/// Errors returned synchronously by the engine.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// No workload with that id.
    #[error("unknown workload {0}")]
    UnknownWorkload(String),
    /// A workload with that id is already registered.
    #[error("duplicate workload id {0}")]
    DuplicateId(String),
    /// The descriptor is invalid.
    #[error("bad descriptor for {id}: {reason}")]
    BadDescriptor {
        /// Workload id.
        id: String,
        /// Why it is bad.
        reason: String,
    },
    /// Params do not validate.
    #[error("invalid params: {0}")]
    InvalidParams(String),
    /// The run spec is invalid.
    #[error("invalid run spec: {0}")]
    InvalidSpec(String),
    /// A thread could not be spawned.
    #[error("failed to spawn thread: {0}")]
    Spawn(#[from] std::io::Error),
}

/// Serde helper: `Duration` as whole milliseconds (u64).
pub mod serde_ms {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;

    /// Serialize as milliseconds (saturating).
    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }

    /// Deserialize from milliseconds.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        Ok(Duration::from_millis(u64::deserialize(d)?))
    }
}

/// Serde helper: `Option<Duration>` as optional whole milliseconds (u64).
pub mod serde_opt_ms {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;

    /// Serialize as optional milliseconds (saturating).
    pub fn serialize<S: Serializer>(d: &Option<Duration>, s: S) -> Result<S::Ok, S::Error> {
        match d {
            Some(d) => s.serialize_some(&u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
            None => s.serialize_none(),
        }
    }

    /// Deserialize from optional milliseconds.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
        Ok(Option::<u64>::deserialize(d)?.map(Duration::from_millis))
    }
}

/// Thread pinning policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pinning {
    /// No pinning.
    #[default]
    None,
    /// One worker per core first (first LP of each core), then SMT siblings.
    PhysicalFirst,
    /// Pin to the cores in `RunSpec::cores`: first LP of each selected core, then their SMT siblings.
    Cores,
    /// One worker that moves through `RunSpec::cores` (or all cores) in order, `cycle_dwell` per core.
    CoreCycle,
}

fn default_cycle_dwell() -> Duration {
    Duration::from_secs(30)
}

/// Full specification of a run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSpec {
    /// Workload id.
    pub workload_id: String,
    /// User param overrides, shallow-merged over the defaults.
    pub params: serde_json::Value,
    /// Stress or bench.
    pub mode: Mode,
    /// Worker threads; 0 = available parallelism.
    pub threads: u32,
    /// Duration per repeat (milliseconds when serialized).
    #[serde(with = "serde_ms")]
    pub duration: Duration,
    /// Per worker per repeat iteration cap.
    pub max_iterations: Option<u64>,
    /// Repeats; stress forces 1.
    pub repeats: u32,
    /// Verify after every Nth iteration; 0 is invalid.
    pub verify_every: u32,
    /// Cancel the run on first verify failure or workload error. With `error_stop_fails` the run ends Failed.
    pub stop_on_error: bool,
    /// When `stop_on_error` stops the run, record the stopping error as the run's failure, so the run ends Failed
    /// ("Stopped on error: ..."). Set by the GUI Bench page's "Stop on error" checkbox; the CLI and suites never set
    /// it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub error_stop_fails: bool,
    /// User configuration label.
    pub label: Option<String>,
    /// Run seed.
    pub seed: u64,
    /// Telemetry sampling interval (milliseconds when serialized); minimum 50 ms.
    #[serde(with = "serde_ms")]
    pub telemetry_interval: Duration,
    /// Thread pinning policy.
    #[serde(default)]
    pub pinning: Pinning,
    /// Topology core ids (`platform::Core::id`) used by `Cores`/`CoreCycle`, in the order given.
    /// Empty = all cores in topology order. Must be empty for `None`/`PhysicalFirst`.
    #[serde(default)]
    pub cores: Vec<u32>,
    /// Time per core in `CoreCycle` (milliseconds when serialized). Default 30 s, minimum 100 ms.
    #[serde(default = "default_cycle_dwell", with = "serde_ms")]
    pub cycle_dwell: Duration,
    /// Abort limits (all off by default).
    #[serde(default)]
    pub abort: AbortLimits,
    /// Idle↔load schedule; `None` = continuous load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_schedule: Option<LoadSchedule>,
    /// Idle baseline / cooldown around the load; `None` = neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soak: Option<Soak>,
    /// Room temperature entered by the user, °C (thermal analysis reports the steady temperature over it); None = not
    /// entered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_c: Option<f64>,
    /// True when `threads` was resolved from 0 (automatic) by `Engine::start`; set by the engine, any caller value is
    /// overwritten.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub threads_auto: bool,
}

/// Lowest accepted room temperature, °C.
pub const AMBIENT_MIN_C: f64 = -30.0;
/// Highest accepted room temperature, °C.
pub const AMBIENT_MAX_C: f64 = 60.0;

/// True iff `c` is finite and within `AMBIENT_MIN_C..=AMBIENT_MAX_C`.
pub fn ambient_ok(c: f64) -> bool {
    c.is_finite() && (AMBIENT_MIN_C..=AMBIENT_MAX_C).contains(&c)
}

/// Soak phases around the load: an idle baseline before the first repeat and a cooldown after the last.
/// Telemetry and hardware-error polling run through both; no worker exists during them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Soak {
    /// Idle before the first repeat, milliseconds (0 = none).
    #[serde(default)]
    pub idle_before_ms: u64,
    /// Idle after the last repeat, milliseconds (0 = none).
    #[serde(default)]
    pub cooldown_ms: u64,
}

impl Soak {
    /// Longest phase accepted by validation (1 h).
    pub const MAX_MS: u64 = 3_600_000;

    /// `None` parts → 0; durations truncated to whole ms (saturating).
    pub fn from_parts(idle_before: Option<Duration>, cooldown: Option<Duration>) -> Self {
        let ms = |d: Option<Duration>| d.map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        Self { idle_before_ms: ms(idle_before), cooldown_ms: ms(cooldown) }
    }

    /// Total extra wall time of the phases.
    pub fn total(&self) -> Duration {
        Duration::from_millis(self.idle_before_ms.saturating_add(self.cooldown_ms))
    }
}

/// Which soak phase starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoakPhase {
    /// Idle before the first repeat.
    IdleBaseline,
    /// The repeats start.
    Load,
    /// Idle after the last repeat.
    Cooldown,
}

/// Idle↔load schedule: `load_ms` of back-to-back iterations, then all workers idle together for `idle_ms[k % len]`
/// (cycle k), then the next load window starts for all of them at once.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadSchedule {
    /// Load window per cycle, milliseconds.
    pub load_ms: u64,
    /// Idle lengths cycled after each load window, milliseconds.
    pub idle_ms: Vec<u64>,
}

impl LoadSchedule {
    /// Default load window, milliseconds.
    pub const DEFAULT_LOAD_MS: u64 = 250;
    /// Default idle lengths, milliseconds.
    pub const DEFAULT_IDLE_MS: [u64; 4] = [2, 20, 200, 2000];

    /// Defaults for missing parts (load `None` → 250 ms; idle empty → `DEFAULT_IDLE_MS`); durations are truncated to
    /// whole milliseconds (validation rejects 0).
    pub fn from_parts(load: Option<Duration>, idle: &[Duration]) -> Self {
        let ms = |d: &Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        Self {
            load_ms: load.as_ref().map_or(Self::DEFAULT_LOAD_MS, ms),
            idle_ms: if idle.is_empty() { Self::DEFAULT_IDLE_MS.to_vec() } else { idle.iter().map(ms).collect() },
        }
    }
}

impl Default for LoadSchedule {
    fn default() -> Self {
        Self { load_ms: Self::DEFAULT_LOAD_MS, idle_ms: Self::DEFAULT_IDLE_MS.to_vec() }
    }
}

/// Extra metric on the first successful iteration after an engine idle; value = measured idle of that worker, ms.
pub const IDLE_BEFORE_METRIC: &str = "idle_before";

impl RunSpec {
    /// Spec with the default settings for `mode`.
    pub fn new(workload_id: impl Into<String>, mode: Mode) -> Self {
        Self {
            workload_id: workload_id.into(),
            params: serde_json::Value::Object(serde_json::Map::new()),
            mode,
            threads: 0,
            duration: Duration::from_secs(60),
            max_iterations: None,
            repeats: if mode == Mode::Bench { 3 } else { 1 },
            verify_every: 1,
            stop_on_error: mode == Mode::Stress,
            error_stop_fails: false,
            label: None,
            seed: 0x5EED,
            telemetry_interval: Duration::from_millis(500),
            pinning: Pinning::None,
            cores: Vec::new(),
            cycle_dwell: default_cycle_dwell(),
            abort: AbortLimits::default(),
            load_schedule: None,
            soak: None,
            ambient_c: None,
            threads_auto: false,
        }
    }
}

/// Timing and counts of one iteration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterationRecord {
    /// Repeat index.
    pub repeat: u32,
    /// Worker index.
    pub worker: u32,
    /// Iteration index within the worker and repeat.
    pub index: u64,
    /// Nanoseconds since run start.
    pub t_start_ns: u64,
    /// Duration of `run_iteration` only.
    pub duration_ns: u64,
    /// Operations performed.
    pub ops: u64,
    /// Bytes processed.
    pub bytes: u64,
    /// Extra metrics.
    pub extra: Vec<Metric>,
    /// Logical processor the iteration ran on; None when unpinned.
    #[serde(default)]
    pub lp: Option<platform::LogicalProcessor>,
}

/// Final status of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    /// Finished without errors.
    Completed,
    /// Finished, but verify failures were seen.
    CompletedWithErrors,
    /// Cancelled by the user.
    Cancelled,
    /// A workload error or prepare failure occurred.
    Failed,
    /// Stopped automatically by an abort limit (see `RunSummary::abort`).
    Aborted,
}

/// Summary of one repeat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepeatSummary {
    /// Repeat index.
    pub repeat: u32,
    /// Coordinator wall time: gate release to all workers joined (includes verify/teardown).
    pub wall_ns: u64,
    /// Sum over workers of the timed `run_iteration` durations.
    pub busy_ns: u64,
    /// Total operations.
    pub ops: u64,
    /// Total bytes.
    pub bytes: u64,
    /// Sum over workers of ops / busy seconds; workers with zero busy time contribute 0.
    pub ops_per_sec: f64,
    /// Completed iterations.
    pub iterations: u64,
    /// Verify errors.
    pub errors: u64,
    /// Per-part results of a workload that attributes its iterations to parts (see `Workload::part`), in order of
    /// first appearance; empty (and not serialized) for every other workload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<PartSummary>,
    /// Labels of the parts a composite workload skipped because the hardware does not support them (see
    /// `Workload::skipped_parts`), union over workers in order of first appearance; empty (and not serialized) otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_parts: Vec<String>,
}

/// One part of a repeat of a composite workload (`Workload::part`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartSummary {
    /// The part's label.
    pub part: String,
    /// Sum over workers of the ops of iterations attributed to this part.
    pub ops: u64,
    /// Sum over workers of the timed duration of those iterations.
    pub busy_ns: u64,
    /// Sum over workers of part ops / part busy seconds (workers with zero busy time contribute 0).
    pub ops_per_sec: f64,
}

/// Summary of a whole run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    /// Final status.
    pub status: RunStatus,
    /// Wall time since run start.
    pub wall_ns: u64,
    /// Total iterations.
    pub iterations: u64,
    /// Total verify errors.
    pub errors: u64,
    /// Per-repeat summaries.
    pub repeats: Vec<RepeatSummary>,
    /// First workload error, if any.
    pub failure: Option<WlError>,
    /// Number of hardware error detections with `counts() == true`.
    #[serde(default)]
    pub hw_errors: u64,
    /// Counted hardware detections whose component is Memory (a subset of `hw_errors`; one fault seen by both WHEA and
    /// MCA counts twice).
    #[serde(default)]
    pub hw_memory_errors: u64,
    /// Names of the hardware error sources monitored during the run, in order.
    #[serde(default)]
    pub hw_sources: Vec<String>,
    /// Why the run was aborted; Some exactly when `status` is `Aborted`.
    #[serde(default)]
    pub abort: Option<AbortInfo>,
    /// Workers detached because they stayed stuck in `run_iteration` after the run stopped; their teardown never ran.
    #[serde(default)]
    pub abandoned_workers: u32,
}

/// Typed event stream of a run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)] // Started is sent once; boxing would change the frozen contract.
pub enum RunEvent {
    /// First event of every run.
    Started {
        /// Run id.
        run_id: uuid::Uuid,
        /// Wall-clock start.
        started_at: chrono::DateTime<chrono::Utc>,
        /// Normalised spec.
        spec: RunSpec,
        /// Workload descriptor.
        descriptor: Descriptor,
        /// Defaults merged with user params.
        resolved_params: serde_json::Value,
        /// Resolved thread count.
        threads: u32,
        /// Telemetry channels.
        channels: Vec<ChannelDesc>,
        /// System information captured at run start.
        #[serde(default)]
        system: platform::SystemInfo,
        /// Logical processor of each worker; empty when not pinned.
        #[serde(default)]
        affinity: Vec<platform::LogicalProcessor>,
        /// Core-cycle order (first LP of each core); empty unless pinning is CoreCycle.
        #[serde(default)]
        cycle: Vec<platform::LogicalProcessor>,
    },
    /// Devices the telemetry providers read (sent right after Started, only when non-empty).
    TelemetryDevices {
        /// Nanoseconds since run start.
        t_ns: u64,
        /// The devices.
        devices: Vec<telemetry::TelemetryDevice>,
    },
    /// `Workload::describe()` of one worker after its prepare (only when Some).
    WorkloadInfo {
        /// Repeat index.
        repeat: u32,
        /// Worker index.
        worker: u32,
        /// Nanoseconds since run start.
        t_ns: u64,
        /// The workload's description.
        info: serde_json::Value,
    },
    /// A repeat began.
    RepeatStarted {
        /// Repeat index.
        repeat: u32,
        /// Nanoseconds since run start.
        t_ns: u64,
    },
    /// One completed iteration.
    Iteration(IterationRecord),
    /// Verify reported faults.
    VerifyFailed {
        /// Repeat index.
        repeat: u32,
        /// Worker index.
        worker: u32,
        /// Index of the last completed iteration.
        index: u64,
        /// Nanoseconds since run start.
        t_ns: u64,
        /// Fault count.
        errors: u64,
        /// Detail text.
        detail: String,
        /// Logical processor the worker was pinned to; None when unpinned or not worker-specific.
        #[serde(default)]
        lp: Option<platform::LogicalProcessor>,
    },
    /// A workload returned an error or panicked.
    WorkloadError {
        /// Repeat index.
        repeat: u32,
        /// Worker index.
        worker: u32,
        /// Nanoseconds since run start.
        t_ns: u64,
        /// The error.
        error: WlError,
        /// Logical processor the worker was pinned to; None when unpinned or not worker-specific.
        #[serde(default)]
        lp: Option<platform::LogicalProcessor>,
    },
    /// One telemetry sample.
    Telemetry {
        /// Nanoseconds since run start.
        t_ns: u64,
        /// Readings.
        readings: Vec<Reading>,
    },
    /// A hardware error was detected (WHEA event or MCA bank).
    HardwareError {
        /// Nanoseconds since run start.
        t_ns: u64,
        /// The detection.
        error: telemetry::hwerr::HwError,
    },
    /// An abort limit tripped; the run is stopping (sent at most once, before Finished).
    AbortLimit {
        /// Nanoseconds since run start.
        t_ns: u64,
        /// Why the run is aborting.
        abort: AbortInfo,
    },
    /// A soak phase began (only for runs with `RunSpec::soak`).
    SoakPhase {
        /// Nanoseconds since run start.
        t_ns: u64,
        /// The phase.
        phase: SoakPhase,
        /// Planned length, milliseconds (0 for `Load`, whose length is the repeats').
        planned_ms: u64,
    },
    /// A repeat finished.
    RepeatFinished(RepeatSummary),
    /// Always the last event, exactly once.
    Finished(RunSummary),
}
