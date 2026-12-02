//! Suite definitions: named sequences of workload steps stored as JSON files (built-in presets plus user files),
//! with structural validation, a dry-run check against an engine and the mapping of each step to a `RunSpec`.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Largest suite file that is read.
const MAX_FILE_BYTES: u64 = 1024 * 1024;
/// Maximum number of steps in one suite.
const MAX_STEPS: usize = 256;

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
        let mut out = engine::AbortLimits::default();
        let step = self.steps.get(i).and_then(|s| s.abort.as_ref());
        for def in self.abort.iter().chain(step) {
            if def.temp_c.is_some() {
                out.temp_c = def.temp_c;
            }
            if def.power_w.is_some() {
                out.power_w = def.power_w;
            }
            if def.hw_errors.is_some() {
                out.hw_errors = def.hw_errors;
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
            }
        }
        out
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
        spec.label = label_override.map(String::from).or_else(|| self.label.clone());
        spec.abort = self.effective_abort(i);
        spec
    }

    /// One check per step, in order: the engine's dry-run validation of the step's `RunSpec`. An unknown workload on
    /// an `optional` step is `Skipped`; any other error is `Invalid`.
    pub fn validate(&self, engine: &engine::Engine) -> Vec<StepCheck> {
        (0..self.steps.len())
            .map(|i| match engine.validate(&self.run_spec(i, None)) {
                Ok(_) => StepCheck::Ok,
                Err(engine::EngineError::UnknownWorkload(id)) if self.steps[i].optional => {
                    StepCheck::Skipped(format!("workload {id} is not available"))
                }
                Err(e) => StepCheck::Invalid(e.to_string()),
            })
            .collect()
    }

    /// Estimated total run time: the sum over steps of duration times effective repeats (stress 1, bench 3 unless
    /// set). The flag is true when some step is bounded by iterations only (duration 0), making the estimate a lower
    /// bound.
    pub fn estimated(&self) -> (Duration, bool) {
        let mut total = Duration::ZERO;
        let mut lower_bound = false;
        for s in &self.steps {
            let repeats = match s.mode {
                workload_api::Mode::Stress => 1,
                workload_api::Mode::Bench => s.repeats.unwrap_or(3),
            };
            total = total.saturating_add(s.duration.saturating_mul(repeats));
            lower_bound |= s.duration.is_zero();
        }
        (total, lower_bound)
    }
}

const PRESETS: [(&str, &str); 3] = [
    ("quick-check", include_str!("../presets/quick-check.json")),
    ("overnight-soak", include_str!("../presets/overnight-soak.json")),
    ("baseline", include_str!("../presets/baseline.json")),
];

/// The built-in presets in the order quick-check, overnight-soak, baseline. Panics only if an embedded preset fails
/// to parse (guarded by a test).
pub fn builtin() -> Vec<SuiteDef> {
    PRESETS
        .iter()
        .map(|(name, text)| {
            SuiteDef::from_json(text, &format!("<builtin:{name}>")).unwrap_or_else(|e| panic!("built-in suite {name}: {e}"))
        })
        .collect()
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
