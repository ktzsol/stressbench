//! Suite definitions: named sequences of workload steps stored as JSON files (built-in presets plus user files),
//! with structural validation, a dry-run check against an engine and the mapping of each step to a `RunSpec`.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Largest suite file that is read.
const MAX_FILE_BYTES: u64 = 1024 * 1024;
/// Maximum number of steps in one suite.
pub const MAX_STEPS: usize = 256;

/// Suite errors.
#[derive(Debug, thiserror::Error)]
pub enum SuiteError {
    /// The text is not valid suite JSON. `path` is `<builtin:NAME>` or the file path.
    #[error("{path}: {msg}")]
    Parse {
        /// Origin of the text.
        path: String,
        /// What is wrong (serde message with line and column).
        msg: String,
    },
    /// The suite parsed but violates a structural rule.
    #[error("invalid suite '{name}': {msg}")]
    Invalid {
        /// Suite name as written.
        name: String,
        /// What is wrong.
        msg: String,
    },
    /// No suite with that name.
    #[error("no suite named '{0}'")]
    NotFound(String),
    /// A file could not be read.
    #[error("{0}")]
    Io(String),
}

/// What to do with the remaining steps when a step fails.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnFailure {
    /// Stop the suite at the first failed step.
    #[default]
    Stop,
    /// Run the remaining steps anyway.
    Continue,
}

fn stress() -> workload_api::Mode {
    workload_api::Mode::Stress
}

fn sixty_s() -> Duration {
    Duration::from_secs(60)
}

fn empty_obj() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

fn one() -> u32 {
    1
}

/// Serde helper: `Duration` as a humantime string such as `"3m"`.
mod hdur {
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;
    use std::time::Duration;

    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(&humantime::format_duration(*d))
    }

    struct DurVisitor;

    impl Visitor<'_> for DurVisitor {
        type Value = Duration;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a duration string such as \"60s\" or \"3m\"")
        }

        fn visit_str<E: de::Error>(self, v: &str) -> Result<Duration, E> {
            humantime::parse_duration(v).map_err(|e| E::custom(format!("invalid duration '{v}': {e}")))
        }

        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Duration, E> {
            Err(E::custom(format!("duration must be a string such as \"60s\", not the number {v}")))
        }

        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Duration, E> {
            Err(E::custom(format!("duration must be a string such as \"60s\", not the number {v}")))
        }

        fn visit_f64<E: de::Error>(self, v: f64) -> Result<Duration, E> {
            Err(E::custom(format!("duration must be a string such as \"60s\", not the number {v}")))
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        d.deserialize_any(DurVisitor)
    }
}

/// Serde helper: `Option<Duration>` as an optional humantime string.
mod opt_hdur {
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;
    use std::time::Duration;

    pub fn serialize<S: Serializer>(d: &Option<Duration>, s: S) -> Result<S::Ok, S::Error> {
        match d {
            Some(d) => super::hdur::serialize(d, s),
            None => s.serialize_none(),
        }
    }

    struct OptVisitor;

    impl<'de> Visitor<'de> for OptVisitor {
        type Value = Option<Duration>;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a duration string such as \"60s\" or \"3m\"")
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
            super::hdur::deserialize(d).map(Some)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
        d.deserialize_option(OptVisitor)
    }
}

/// Serde helper: `Vec<Duration>` as a list of humantime strings.
mod vec_hdur {
    use serde::ser::SerializeSeq;
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;

    pub fn serialize<S: Serializer>(v: &[Duration], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(v.len()))?;
        for d in v {
            seq.serialize_element(&humantime::format_duration(*d).to_string())?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Duration>, D::Error> {
        Vec::<String>::deserialize(d)?
            .iter()
            .map(|v| {
                humantime::parse_duration(v).map_err(|e| serde::de::Error::custom(format!("invalid duration '{v}': {e}")))
            })
            .collect()
    }
}

/// One suite file. JSON; unknown fields are rejected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuiteDef {
    /// Suite name: `^[a-z0-9][a-z0-9-]{0,63}$`.
    pub name: String,
    /// One-line description.
    #[serde(default)]
    pub description: String,
    /// Configuration label applied to every run of the suite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// What to do when a step fails.
    #[serde(default)]
    pub on_failure: OnFailure,
    /// Abort limits applied to every step (a step's own limits win).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abort: Option<AbortDef>,
    /// The steps, 1 to 256.
    pub steps: Vec<StepDef>,
}

/// One step of a suite: one engine run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepDef {
    /// Display title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Workload id.
    pub workload: String,
    /// `"stress"` or `"bench"`.
    #[serde(default = "stress")]
    pub mode: workload_api::Mode,
    /// Duration per repeat, a humantime string such as `"3m"`.
    #[serde(default = "sixty_s", with = "hdur")]
    pub duration: Duration,
    /// Per worker per repeat iteration cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u64>,
    /// Repeats (bench only; stress always runs once).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeats: Option<u32>,
    /// Worker threads; 0 = automatic.
    #[serde(default)]
    pub threads: u32,
    /// Workload parameter overrides (a JSON object).
    #[serde(default = "empty_obj")]
    pub params: serde_json::Value,
    /// Thread pinning policy.
    #[serde(default)]
    pub pin: engine::Pinning,
    /// Topology core ids for `cores` / `core_cycle` pinning.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cores: Vec<u32>,
    /// Time per core for `core_cycle` pinning.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_hdur")]
    pub dwell: Option<Duration>,
    /// Idle↔load transition schedule with the default load window and idle lengths. `load` and `idle` also enable it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub transitions: bool,
    /// Load window per cycle of the transition schedule (default 250 ms).
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_hdur")]
    pub load: Option<Duration>,
    /// Idle lengths cycled after each load window (default 2 ms, 20 ms, 200 ms, 2 s), humantime strings.
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "vec_hdur")]
    pub idle: Vec<Duration>,
    /// Idle before the step's load with telemetry recording (humantime). Enables the soak phases.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_hdur")]
    pub idle_before: Option<Duration>,
    /// Idle after the step's load with telemetry recording (humantime). Enables the soak phases.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_hdur")]
    pub cooldown: Option<Duration>,
    /// Verify after every Nth iteration.
    #[serde(default = "one")]
    pub verify_every: u32,
    /// Cancel the step on the first verify failure or workload error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_on_error: Option<bool>,
    /// Run seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Telemetry sampling interval, at least 50 ms.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_hdur")]
    pub telemetry_interval: Option<Duration>,
    /// Abort limits of this step, merged over the suite's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abort: Option<AbortDef>,
    /// An optional step is skipped when its workload or device is unavailable; errors from a step that actually ran
    /// always count.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
}

impl StepDef {
    /// Whether the step asks for an idle↔load schedule.
    fn schedule_enabled(&self) -> bool {
        self.transitions || self.load.is_some() || !self.idle.is_empty()
    }
}

/// Abort limits as written in a suite file; each field that is set overrides the same field of the suite level.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AbortDef {
    /// Temperature ceiling in degrees C.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_c: Option<f64>,
    /// Measured power ceiling in W.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_w: Option<f64>,
    /// Ceilings for named telemetry channels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channels: Vec<engine::ChannelLimit>,
    /// Abort after this many hardware error detections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hw_errors: Option<u64>,
    /// Watchdog for one stuck iteration, at least 1 s.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_hdur")]
    pub stall: Option<Duration>,
    /// Consecutive samples over a ceiling needed to trip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sustain: Option<u32>,
    /// Drop limits of this object whose telemetry or hardware error source is missing on this machine (with a
    /// warning) instead of refusing to run.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub best_effort: bool,
}

/// Where a suite came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// Embedded in the program.
    Builtin,
    /// A user file.
    File(PathBuf),
}

/// A suite together with its origin.
#[derive(Debug, Clone)]
pub struct Loaded {
    /// The definition.
    pub def: SuiteDef,
    /// Where it was loaded from.
    pub source: Source,
}

/// Per-step validation result.
#[derive(Debug, Clone, PartialEq)]
pub enum StepCheck {
    /// The step is valid.
    Ok,
    /// An optional step whose workload is not installed; it would be skipped.
    Skipped(String),
    /// The step is invalid.
    Invalid(String),
}

/// Merged abort limits of one step plus which of them are best-effort.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveAbort {
    /// The merged limits.
    pub limits: engine::AbortLimits,
    /// The set limits that came from a best_effort `AbortDef` (only Temp/Power/Channel/HwErrors can appear).
    pub best_effort: Vec<engine::UnsatisfiedLimit>,
}

impl EffectiveAbort {
    /// Drop unsatisfied best-effort limits (one warning each), error on any unsatisfied strict one. `channels` and
    /// `has_hw` describe the telemetry and hardware error sources of this machine.
    pub fn resolve(
        &self,
        channels: &[telemetry::ChannelDesc],
        has_hw: bool,
    ) -> Result<(engine::AbortLimits, Vec<String>), String> {
        let u = engine::unsatisfied_limits(&self.limits, channels, has_hw);
        let strict: Vec<String> = u.iter().filter(|x| !self.best_effort.contains(x)).map(|x| x.to_string()).collect();
        if !strict.is_empty() {
            return Err(strict.join("; "));
        }
        Ok((self.limits.without(&u), u.iter().map(|x| format!("best-effort {x}; limit dropped")).collect()))
    }
}

/// Outcome of one suite step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum StepOutcome {
    /// The step finished without errors.
    Completed,
    /// The step finished, but verify failures were seen.
    CompletedWithErrors,
    /// A workload error or prepare failure occurred.
    Failed,
    /// An abort limit stopped the step.
    Aborted,
    /// The user cancelled the step.
    Cancelled,
    /// Optional step whose workload/device is unavailable (message).
    Skipped(String),
    /// Not started because the suite stopped earlier.
    NotRun,
    /// Engine refused to start the step (error message).
    StartFailed(String),
}

/// Map the final run summary of `step` to its outcome. A failed optional step is `Skipped` only when the workload
/// reported the device or feature unsupported before its first iteration; a mid-run error always counts as failed.
pub fn classify(step: &StepDef, summary: &engine::RunSummary) -> StepOutcome {
    match summary.status {
        engine::RunStatus::Completed => StepOutcome::Completed,
        engine::RunStatus::CompletedWithErrors => StepOutcome::CompletedWithErrors,
        engine::RunStatus::Cancelled => StepOutcome::Cancelled,
        engine::RunStatus::Aborted => StepOutcome::Aborted,
        engine::RunStatus::Failed => match &summary.failure {
            Some(f) if step.optional && f.kind == workload_api::ErrorKind::Unsupported && summary.iterations == 0 => {
                StepOutcome::Skipped(f.message.clone())
            }
            _ => StepOutcome::Failed,
        },
    }
}

/// Overall status of a suite: the most severe step outcome (Aborted, then Failed or StartFailed, then Cancelled,
/// then CompletedWithErrors); Completed, Skipped and NotRun count as `Completed`, as does an empty slice.
pub fn rollup(outcomes: &[StepOutcome]) -> engine::RunStatus {
    let severity = |o: &StepOutcome| match o {
        StepOutcome::Aborted => 4,
        StepOutcome::Failed | StepOutcome::StartFailed(_) => 3,
        StepOutcome::Cancelled => 2,
        StepOutcome::CompletedWithErrors => 1,
        StepOutcome::Completed | StepOutcome::Skipped(_) | StepOutcome::NotRun => 0,
    };
    match outcomes.iter().map(severity).max().unwrap_or(0) {
        4 => engine::RunStatus::Aborted,
        3 => engine::RunStatus::Failed,
        2 => engine::RunStatus::Cancelled,
        1 => engine::RunStatus::CompletedWithErrors,
        _ => engine::RunStatus::Completed,
    }
}

/// Stable snake_case text of a run/suite status ("completed", "completed_with_errors", "cancelled", "failed",
/// "aborted").
pub fn status_text(s: engine::RunStatus) -> &'static str {
    match s {
        engine::RunStatus::Completed => "completed",
        engine::RunStatus::CompletedWithErrors => "completed_with_errors",
        engine::RunStatus::Cancelled => "cancelled",
        engine::RunStatus::Failed => "failed",
        engine::RunStatus::Aborted => "aborted",
    }
}

/// Text of a step outcome ("completed", ..., "skipped: <why>", "not_run", "start_failed: <why>").
pub fn outcome_text(o: &StepOutcome) -> String {
    match o {
        StepOutcome::Completed => "completed".to_string(),
        StepOutcome::CompletedWithErrors => "completed_with_errors".to_string(),
        StepOutcome::Failed => "failed".to_string(),
        StepOutcome::Aborted => "aborted".to_string(),
        StepOutcome::Cancelled => "cancelled".to_string(),
        StepOutcome::Skipped(m) => format!("skipped: {m}"),
        StepOutcome::NotRun => "not_run".to_string(),
        StepOutcome::StartFailed(m) => format!("start_failed: {m}"),
    }
}

/// One step of a suite run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    /// 1-based step number.
    pub step: u32,
    /// Workload id of the step.
    pub workload: String,
    /// Store run id, when the step was started and recorded.
    pub run_id: Option<i64>,
    /// How the step ended.
    pub outcome: StepOutcome,
}

/// Result of a whole suite run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteSummary {
    /// Rolled-up status of the suite.
    pub status: engine::RunStatus,
    /// One record per step, in order.
    pub steps: Vec<StepRecord>,
    /// Wall time of the whole suite in seconds.
    pub wall_s: f64,
}

/// Result of running one step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRun {
    /// How the step ended.
    pub outcome: StepOutcome,
    /// Store run id, when the step was started and recorded.
    pub run_id: Option<i64>,
}

/// Sequencing only (no engine, no store): pushes exactly one record per step into `out`, in order. `run_step(i)` runs
/// step `i` (0-based); it is called only for steps that are not skipped, not cancelled and not after a stop.
pub fn drive_steps(
    def: &SuiteDef,
    checks: &[StepCheck],
    cancelled: &dyn Fn() -> bool,
    out: &mut Vec<StepRecord>,
    mut run_step: impl FnMut(usize) -> StepRun,
) {
    let mut stop = false;
    for (i, step) in def.steps.iter().enumerate() {
        let mut push = |run_id: Option<i64>, outcome: StepOutcome| {
            out.push(StepRecord {
                step: u32::try_from(i + 1).unwrap_or(u32::MAX),
                workload: step.workload.clone(),
                run_id,
                outcome,
            });
        };
        if stop {
            push(None, StepOutcome::NotRun);
            continue;
        }
        match checks.get(i) {
            Some(StepCheck::Skipped(m)) => {
                push(None, StepOutcome::Skipped(m.clone()));
                continue;
            }
            Some(StepCheck::Invalid(m)) => {
                // Not reachable after the pre-flight; never run an invalid step.
                let outcome = StepOutcome::StartFailed(m.clone());
                stop = !def.continue_after(&outcome);
                push(None, outcome);
                continue;
            }
            _ => {}
        }
        if cancelled() {
            push(None, StepOutcome::Cancelled);
            stop = true;
            continue;
        }
        let r = run_step(i);
        stop = !def.continue_after(&r.outcome);
        push(r.run_id, r.outcome);
    }
}

/// Why the sources of a step differ from the pre-flight ones (None when they match). Channel ids are only compared
/// when `compare_channels` (synthetic telemetry ids depend on the thread count).
pub fn source_diff(
    pre_ids: &[String],
    pre_hw: bool,
    ids: &[String],
    hw: bool,
    compare_channels: bool,
) -> Option<String> {
    let mut parts = Vec::new();
    if compare_channels {
        let missing = pre_ids.iter().filter(|i| !ids.contains(i)).count();
        let added = ids.iter().filter(|i| !pre_ids.contains(i)).count();
        if missing > 0 {
            parts.push(format!("{missing} telemetry channel(s) missing"));
        }
        if added > 0 {
            parts.push(format!("{added} telemetry channel(s) added"));
        }
    }
    if pre_hw != hw {
        parts.push(format!("hardware error sources {}", if pre_hw { "on -> off" } else { "off -> on" }));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// Sorted channel ids of `providers`.
pub fn channel_ids(providers: &[Box<dyn telemetry::TelemetryProvider>]) -> Vec<String> {
    let mut ids: Vec<String> = providers.iter().flat_map(|p| p.channels()).map(|c| c.id).collect();
    ids.sort();
    ids
}

fn name_ok(name: &str) -> bool {
    let mut chars = name.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
    first_ok && name.len() <= 64 && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

impl AbortDef {
    fn check(&self, what: &str) -> Result<(), String> {
        if self.stall.is_some_and(|d| d.is_zero()) {
            return Err(format!("{what}: stall must be greater than 0"));
        }
        Ok(())
    }
}

impl SuiteDef {
    /// [`title`] of this suite's name.
    pub fn title(&self) -> &str {
        title(&self.name)
    }

    /// Parse and run the structural checks. `origin` names the text in `SuiteError::Parse` (`<builtin:NAME>` or a
    /// file path).
    pub fn from_json(text: &str, origin: &str) -> Result<SuiteDef, SuiteError> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let def: SuiteDef = serde_json::from_str(text)
            .map_err(|e| SuiteError::Parse { path: origin.to_string(), msg: e.to_string() })?;
        def.check_structure()?;
        Ok(def)
    }

    fn check_structure(&self) -> Result<(), SuiteError> {
        let invalid = |msg: String| SuiteError::Invalid { name: self.name.clone(), msg };
        if !name_ok(&self.name) {
            return Err(invalid("name must match ^[a-z0-9][a-z0-9-]{0,63}$".into()));
        }
        if self.steps.is_empty() || self.steps.len() > MAX_STEPS {
            return Err(invalid(format!("a suite needs 1 to {MAX_STEPS} steps, found {}", self.steps.len())));
        }
        if let Some(a) = &self.abort {
            a.check("abort").map_err(invalid)?;
        }
        for (i, s) in self.steps.iter().enumerate() {
            let at = format!("step {} ({})", i + 1, s.workload);
            if !s.params.is_object() {
                return Err(invalid(format!("{at}: params must be a JSON object")));
            }
            if s.duration.is_zero() && s.iterations.is_none() {
                return Err(invalid(format!("{at}: duration is 0 and iterations is not set")));
            }
            if s.dwell.is_some_and(|d| d.is_zero()) {
                return Err(invalid(format!("{at}: dwell must be greater than 0")));
            }
            if s.schedule_enabled() {
                if s.load.is_some_and(|d| d.is_zero()) {
                    return Err(invalid(format!("{at}: load must be greater than 0")));
                }
                if s.idle.iter().any(|d| d.is_zero()) {
                    return Err(invalid(format!("{at}: idle durations must be greater than 0")));
                }
            }
            if s.telemetry_interval.is_some_and(|d| d.is_zero()) {
                return Err(invalid(format!("{at}: telemetry_interval must be greater than 0")));
            }
            if let Some(a) = &s.abort {
                a.check(&format!("{at}: abort")).map_err(invalid)?;
            }
        }
        Ok(())
    }

    /// Pretty JSON that round-trips through [`SuiteDef::from_json`] to an equal definition.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|e| format!("{{\"error\": \"{e}\"}}"))
    }

    /// Abort limits of step `i`: the suite-level limits overridden field by field by the step's. A step channel
    /// replaces a suite channel with the same id, otherwise it is appended.
    pub fn effective_abort(&self, i: usize) -> engine::AbortLimits {
        self.effective_abort_detail(i, None).limits
    }

    /// Like [`SuiteDef::effective_abort`], with `overlay` (CLI `--abort-*` limits) merged last, plus which of the set
    /// limits came from a `best_effort` object (the object that set a field decides).
    pub fn effective_abort_detail(&self, i: usize, overlay: Option<&AbortDef>) -> EffectiveAbort {
        use engine::UnsatisfiedLimit as U;
        let mut out = engine::AbortLimits::default();
        let (mut temp_be, mut power_be, mut hw_be) = (false, false, false);
        let mut channel_be: Vec<(String, bool)> = Vec::new();
        let step = self.steps.get(i).and_then(|s| s.abort.as_ref());
        for def in self.abort.iter().chain(step).chain(overlay) {
            if def.temp_c.is_some() {
                out.temp_c = def.temp_c;
                temp_be = def.best_effort;
            }
            if def.power_w.is_some() {
                out.power_w = def.power_w;
                power_be = def.best_effort;
            }
            if def.hw_errors.is_some() {
                out.hw_errors = def.hw_errors;
                hw_be = def.best_effort;
            }
            if def.stall.is_some() {
                out.stall = def.stall;
            }
            if let Some(n) = def.sustain {
                out.sustain = n;
            }
            for c in &def.channels {
                match out.channels.iter_mut().find(|e| e.channel == c.channel) {
                    Some(e) => e.max = c.max,
                    None => out.channels.push(c.clone()),
                }
                match channel_be.iter_mut().find(|e| e.0 == c.channel) {
                    Some(e) => e.1 = def.best_effort,
                    None => channel_be.push((c.channel.clone(), def.best_effort)),
                }
            }
        }
        let mut best_effort = Vec::new();
        if out.temp_c.is_some() && temp_be {
            best_effort.push(U::Temp);
        }
        if out.power_w.is_some() && power_be {
            best_effort.push(U::Power);
        }
        for c in &out.channels {
            if channel_be.iter().any(|e| e.0 == c.channel && e.1) {
                best_effort.push(U::Channel(c.channel.clone()));
            }
        }
        if out.hw_errors.is_some() && hw_be {
            best_effort.push(U::HwErrors);
        }
        EffectiveAbort { limits: out, best_effort }
    }

    /// The `RunSpec` of step `i`. `label_override` beats the suite's own label. Panics if `i` is out of range.
    pub fn run_spec(&self, i: usize, label_override: Option<&str>) -> engine::RunSpec {
        let step = &self.steps[i];
        let mut spec = engine::RunSpec::new(step.workload.clone(), step.mode);
        spec.params = step.params.clone();
        spec.threads = step.threads;
        spec.duration = step.duration;
        spec.max_iterations = step.iterations;
        if let Some(r) = step.repeats {
            spec.repeats = r;
        }
        spec.verify_every = step.verify_every;
        if let Some(b) = step.stop_on_error {
            spec.stop_on_error = b;
        }
        if let Some(s) = step.seed {
            spec.seed = s;
        }
        if let Some(t) = step.telemetry_interval {
            spec.telemetry_interval = t;
        }
        spec.pinning = step.pin;
        spec.cores = step.cores.clone();
        if let Some(d) = step.dwell {
            spec.cycle_dwell = d;
        }
        if step.schedule_enabled() {
            spec.load_schedule = Some(engine::LoadSchedule::from_parts(step.load, &step.idle));
        }
        if step.idle_before.is_some() || step.cooldown.is_some() {
            spec.soak = Some(engine::Soak::from_parts(step.idle_before, step.cooldown));
        }
        spec.label = label_override.map(String::from).or_else(|| self.label.clone());
        spec.abort = self.effective_abort(i);
        spec
    }

    /// One check per step, in order: the engine's dry-run validation of the step's `RunSpec`. An unknown workload on
    /// an `optional` step is `Skipped`; any other error is `Invalid`.
    pub fn validate(&self, engine: &engine::Engine) -> Vec<StepCheck> {
        self.check_steps(|spec| engine.validate(spec), |i| self.run_spec(i, None))
    }

    /// Like [`SuiteDef::validate`], but with the engine's pre-flight (which also checks pinning, core ids and thread
    /// counts against this machine's topology) and `overlay` (CLI `--abort-*` limits, strict) merged over the abort
    /// limits of each step.
    pub fn preflight(&self, engine: &engine::Engine, overlay: Option<&AbortDef>) -> Vec<StepCheck> {
        self.check_steps(
            |spec| engine.preflight(spec),
            |i| {
                let mut spec = self.run_spec(i, None);
                spec.abort = self.effective_abort_detail(i, overlay).limits;
                spec
            },
        )
    }

    fn check_steps(
        &self,
        check: impl Fn(&engine::RunSpec) -> Result<workload_api::Descriptor, engine::EngineError>,
        spec_of: impl Fn(usize) -> engine::RunSpec,
    ) -> Vec<StepCheck> {
        (0..self.steps.len())
            .map(|i| {
                let id = &self.steps[i].workload;
                // A benchmark has fixed settings: a step would give it a mode, duration, threads and pinning.
                if analysis::bench::is_benchmark(id) {
                    return StepCheck::Invalid(format!(
                        "{id} is a benchmark with fixed settings and cannot be a suite step"
                    ));
                }
                match check(&spec_of(i)) {
                    Ok(_) => StepCheck::Ok,
                    Err(engine::EngineError::UnknownWorkload(id)) if self.steps[i].optional => {
                        StepCheck::Skipped(format!("workload {id} is not available"))
                    }
                    Err(e) => StepCheck::Invalid(e.to_string()),
                }
            })
            .collect()
    }

    /// Whether the suite goes on after a step ended with `outcome`: always after `Completed` or `Skipped`, never
    /// after `Aborted`, `Cancelled` or `NotRun`; after `Failed`, `StartFailed` and `CompletedWithErrors` only when
    /// `on_failure` is `continue`.
    pub fn continue_after(&self, outcome: &StepOutcome) -> bool {
        match outcome {
            StepOutcome::Completed | StepOutcome::Skipped(_) => true,
            StepOutcome::Aborted | StepOutcome::Cancelled | StepOutcome::NotRun => false,
            StepOutcome::Failed | StepOutcome::StartFailed(_) | StepOutcome::CompletedWithErrors => {
                self.on_failure == OnFailure::Continue
            }
        }
    }

    /// Estimated total run time: the sum over steps of duration times effective repeats (stress 1, bench 3 unless
    /// set) plus the step's idle baseline and cooldown, once each. The flag is true when some step is bounded by
    /// iterations only (duration 0), making the estimate a lower bound.
    pub fn estimated(&self) -> (Duration, bool) {
        let mut total = Duration::ZERO;
        let mut lower_bound = false;
        for s in &self.steps {
            let repeats = match s.mode {
                workload_api::Mode::Stress => 1,
                workload_api::Mode::Bench => s.repeats.unwrap_or(3),
            };
            total = total.saturating_add(s.duration.saturating_mul(repeats));
            // The soak phases wrap the step once, not each repeat.
            total = total.saturating_add(s.idle_before.unwrap_or_default()).saturating_add(s.cooldown.unwrap_or_default());
            lower_bound |= s.duration.is_zero();
        }
        (total, lower_bound)
    }
}

/// (id, title, JSON). The title is what a user reads in the apps; `baseline` has none (CLI only): its title is its id.
const PRESETS: [(&str, Option<&str>, &str); 5] = [
    ("quick-check", Some("Quick"), include_str!("../presets/quick-check.json")),
    ("overnight-soak", Some("Overnight"), include_str!("../presets/overnight-soak.json")),
    ("baseline", None, include_str!("../presets/baseline.json")),
    ("transition-check", Some("Transitions"), include_str!("../presets/transition-check.json")),
    ("thermal-soak", Some("Thermal"), include_str!("../presets/thermal-soak.json")),
];

/// The built-in presets in the order quick-check, overnight-soak, baseline, transition-check, thermal-soak. Panics
/// only if an embedded preset fails to parse (guarded by a test).
pub fn builtin() -> Vec<SuiteDef> {
    PRESETS
        .iter()
        .map(|(name, _, text)| {
            SuiteDef::from_json(text, &format!("<builtin:{name}>")).unwrap_or_else(|e| panic!("built-in suite {name}: {e}"))
        })
        .collect()
}

/// The name a user reads for suite `name`: a built-in's title, else `name` itself (user suites, unknown names).
pub fn title(name: &str) -> &str {
    PRESETS.iter().find(|(id, _, _)| *id == name).and_then(|(_, title, _)| *title).unwrap_or(name)
}

/// `%LOCALAPPDATA%\Stressbench\suites` (`None` if `LOCALAPPDATA` is unset).
pub fn user_dir() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Stressbench").join("suites"))
}

/// Read and parse one suite file (a file over 1 MiB is rejected).
pub fn load_file(path: &Path) -> Result<SuiteDef, SuiteError> {
    let shown = path.display().to_string();
    let io = |e: std::io::Error| SuiteError::Io(format!("{shown}: {e}"));
    let meta = std::fs::metadata(path).map_err(io)?;
    if meta.len() > MAX_FILE_BYTES {
        return Err(SuiteError::Io(format!("{shown}: file is larger than 1 MiB")));
    }
    let text = std::fs::read_to_string(path).map_err(io)?;
    SuiteDef::from_json(&text, &shown)
}

fn describe(source: &Source) -> String {
    match source {
        Source::Builtin => "built-in".to_string(),
        Source::File(p) => p.display().to_string(),
    }
}

/// Built-ins first, then every `*.json` in `dir` (if given and present; not recursive; sorted by file name).
/// Returns the suites and one notice per problem: an unreadable or unparsable file, or a user suite whose name is
/// already taken by a built-in or an earlier file (both are skipped).
pub fn load_all(dir: Option<&Path>) -> (Vec<Loaded>, Vec<String>) {
    let mut loaded: Vec<Loaded> =
        builtin().into_iter().map(|def| Loaded { def, source: Source::Builtin }).collect();
    let mut notices = Vec::new();
    let Some(dir) = dir else {
        return (loaded, notices);
    };
    let Ok(rd) = std::fs::read_dir(dir) else {
        return (loaded, notices);
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
        .collect();
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    for path in files {
        match load_file(&path) {
            Ok(def) => {
                if let Some(other) = loaded.iter().find(|l| l.def.name == def.name) {
                    notices.push(format!(
                        "{}: suite name '{}' already defined by {}",
                        path.display(),
                        def.name,
                        describe(&other.source)
                    ));
                } else {
                    loaded.push(Loaded { def, source: Source::File(path) });
                }
            }
            Err(e @ (SuiteError::Parse { .. } | SuiteError::Io(_))) => notices.push(e.to_string()),
            Err(e) => notices.push(format!("{}: {e}", path.display())),
        }
    }
    (loaded, notices)
}

/// Look a suite up by name among the [`load_all`] results.
pub fn find(name: &str, dir: Option<&Path>) -> Result<Loaded, SuiteError> {
    load_all(dir).0.into_iter().find(|l| l.def.name == name).ok_or_else(|| SuiteError::NotFound(name.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_text_is_snake_case() {
        assert_eq!(status_text(engine::RunStatus::Completed), "completed");
        assert_eq!(status_text(engine::RunStatus::CompletedWithErrors), "completed_with_errors");
        assert_eq!(status_text(engine::RunStatus::Cancelled), "cancelled");
        assert_eq!(status_text(engine::RunStatus::Failed), "failed");
        assert_eq!(status_text(engine::RunStatus::Aborted), "aborted");
    }

    #[test]
    fn outcome_text_spot_checks() {
        assert_eq!(outcome_text(&StepOutcome::Completed), "completed");
        assert_eq!(outcome_text(&StepOutcome::Skipped("x".into())), "skipped: x");
        assert_eq!(outcome_text(&StepOutcome::NotRun), "not_run");
        assert_eq!(outcome_text(&StepOutcome::StartFailed("boom".into())), "start_failed: boom");
    }
}
