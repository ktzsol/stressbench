//! Persisted GUI settings (JSON next to the run database).
use crate::controller::default_db_path;
use std::path::{Path, PathBuf};

/// Dashboard time window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowChoice {
    /// Last minute.
    Min1,
    /// Last 5 minutes.
    Min5,
    /// Last 15 minutes.
    Min15,
    /// Whole run.
    All,
}

impl WindowChoice {
    /// Window length in seconds; `None` = unbounded.
    pub fn secs(self) -> Option<f64> {
        match self {
            Self::Min1 => Some(60.0),
            Self::Min5 => Some(300.0),
            Self::Min15 => Some(900.0),
            Self::All => None,
        }
    }
}

/// What the Stress page starts: a single workload run or a suite.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunKind {
    /// One workload run (the setup form).
    #[default]
    Workload,
    /// A suite of steps run unattended.
    Suite,
}

/// Settings persisted between launches. `label` is deliberately not stored: it names the hardware
/// configuration and a stale one would silently mis-file runs.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GuiSettings {
    /// File format version.
    pub version: u32,
    /// Selected workload id.
    pub workload_id: Option<String>,
    /// Run duration in seconds.
    pub duration_secs: u64,
    /// Core-cycle dwell in seconds.
    pub cycle_dwell_secs: f64,
    /// Whether runs are stored.
    pub store_enabled: bool,
    /// Dashboard window.
    pub window: WindowChoice,
    /// Abort limits.
    pub abort: AbortSettings,
    /// Abort limits added on top of a suite's own (suite mode of the Stress page).
    pub suite_abort: AbortSettings,
    /// Days after which the newest baseline series of a workload counts as overdue (Track tab and nav reminder); 0 = off.
    pub track_reminder_days: f64,
    /// Stress page mode: single workload or suite.
    pub run_kind: RunKind,
    /// Name of the selected suite (restored by name; a missing one selects the first).
    pub suite_name: Option<String>,
    /// Load window, milliseconds.
    pub load_ms: u64,
    /// Idle lengths cycled after each load window, milliseconds.
    pub idle_ms: Vec<u64>,
    /// Soak idle baseline before the load, seconds (0..=3600).
    pub idle_before_secs: u64,
    /// Soak cooldown after the load, seconds (0..=3600).
    pub cooldown_secs: u64,
    /// Workload ids (gpu.raster, gpu.ray) whose "Show window" is ticked; sorted, no duplicates. Unknown ids are
    /// ignored.
    pub show_window: Vec<String>,
    /// Sensor types hidden on the run view's Graphs and Table pages (keys of `monitor::sensor_key`); sorted, no
    /// duplicates. A list, not a map: `merge_fields` only loads keys the default object has.
    pub hidden_sensors: Vec<String>,
    /// Bench page "Stop on error" checkbox; default on.
    pub bench_stop_on_error: bool,
    /// Hardware part whose "Cycle" entry was selected on the Stress page ("cpu", "memory", "gpu" or "storage"); None
    /// when a single workload was selected. An unknown key is ignored on restore.
    pub stress_cycle_part: Option<String>,
    /// Cycles of the Stress page's Cycle (1..=99).
    pub stress_cycle_count: u32,
    /// Seconds each workload of the Stress page's Cycle runs per cycle (1..=86400).
    pub stress_cycle_secs: u64,
}

/// Parses a comma-separated list of idle lengths in milliseconds ("2, 20, 200, 2000"); 1 to 16 entries of
/// 1..=600000. Whitespace around entries is ignored; an empty entry, non-integer or out-of-range value is an error.
pub fn parse_idle_ms(text: &str) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for entry in text.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            let msg = if text.trim().is_empty() {
                "Idle list: 1 to 16 values"
            } else {
                "Idle list: empty entry (extra comma)"
            };
            return Err(msg.into());
        }
        let v: u64 = entry.parse().map_err(|_| format!("Idle list: '{entry}' is not a whole number of ms"))?;
        if !(1..=600_000).contains(&v) {
            return Err(format!("Idle list: {v} ms is outside 1 to 600000 ms"));
        }
        out.push(v);
    }
    if out.len() > 16 {
        return Err("Idle list: 1 to 16 values".into());
    }
    Ok(out)
}

/// Inverse for display: "2, 20, 200, 2000".
pub fn idle_ms_text(idle: &[u64]) -> String {
    idle.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")
}

/// User-set abort limits as edited in the setup form (temperature and power). Everything else is CLI-only.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AbortSettings {
    /// Temperature limit enabled.
    pub temp_on: bool,
    /// Temperature limit in °C.
    pub temp_c: f64,
    /// Power limit enabled.
    pub power_on: bool,
    /// Power limit in watts.
    pub power_w: f64,
}

impl Default for AbortSettings {
    fn default() -> Self {
        Self {
            temp_on: false,
            temp_c: 95.0,
            power_on: false,
            power_w: 250.0,
        }
    }
}

impl AbortSettings {
    /// A non-finite value goes back to its default; everything is then clamped to the UI ranges.
    pub fn sanitized(mut self) -> Self {
        let d = Self::default();
        let fix = |v: f64, def: f64, lo: f64, hi: f64| if v.is_finite() { v.clamp(lo, hi) } else { def };
        self.temp_c = fix(self.temp_c, d.temp_c, 1.0, 150.0);
        self.power_w = fix(self.power_w, d.power_w, 1.0, 5000.0);
        self
    }

    /// Engine limits for the enabled rows. Never panics; all rows off equals `AbortLimits::default()`.
    pub fn to_limits(&self) -> engine::AbortLimits {
        let a = self.clone().sanitized();
        engine::AbortLimits {
            temp_c: a.temp_on.then_some(a.temp_c),
            power_w: a.power_on.then_some(a.power_w),
            channels: Vec::new(),
            hw_errors: None,
            stall: None,
            sustain: 1,
        }
    }

    /// Strict suite overlay for the enabled rows (like `suite run --abort-*`); `None` when no row is enabled.
    /// Values are sanitized first; the sustain, stall and hardware-error limits are never set here (CLI-only), so the
    /// suite's own are kept.
    pub fn to_overlay(&self) -> Option<suite::AbortDef> {
        let a = self.clone().sanitized();
        if a.enabled_count() == 0 {
            return None;
        }
        Some(suite::AbortDef {
            temp_c: a.temp_on.then_some(a.temp_c),
            power_w: a.power_on.then_some(a.power_w),
            channels: Vec::new(),
            hw_errors: None,
            stall: None,
            sustain: None,
            best_effort: false,
        })
    }

    /// Number of enabled limits.
    pub fn enabled_count(&self) -> usize {
        [self.temp_on, self.power_on].iter().filter(|b| **b).count()
    }
}

impl Default for GuiSettings {
    fn default() -> Self {
        Self {
            version: 1,
            workload_id: None,
            duration_secs: 60,
            cycle_dwell_secs: 30.0,
            store_enabled: true,
            window: WindowChoice::Min1,
            abort: AbortSettings::default(),
            suite_abort: AbortSettings::default(),
            track_reminder_days: 7.0,
            run_kind: RunKind::Workload,
            suite_name: None,
            load_ms: engine::LoadSchedule::DEFAULT_LOAD_MS,
            idle_ms: engine::LoadSchedule::DEFAULT_IDLE_MS.to_vec(),
            idle_before_secs: 120,
            cooldown_secs: 300,
            show_window: Vec::new(),
            hidden_sensors: Vec::new(),
            bench_stop_on_error: true,
            stress_cycle_part: None,
            stress_cycle_count: crate::cycle::DEFAULT_COUNT,
            stress_cycle_secs: crate::cycle::DEFAULT_WORKLOAD_SECS,
        }
    }
}

/// Longest accepted hidden-sensor key, in bytes.
const MAX_SENSOR_KEY_LEN: usize = 96;
/// Most hidden-sensor keys kept.
const MAX_HIDDEN_SENSORS: usize = 256;

impl GuiSettings {
    /// Clamps values to the UI ranges.
    pub fn sanitized(mut self) -> Self {
        self.duration_secs = self.duration_secs.clamp(1, 86_400);
        self.cycle_dwell_secs = if self.cycle_dwell_secs.is_nan() {
            30.0
        } else {
            self.cycle_dwell_secs.clamp(0.1, 3600.0)
        };
        self.abort = self.abort.sanitized();
        self.suite_abort = self.suite_abort.sanitized();
        self.track_reminder_days = if self.track_reminder_days.is_finite() {
            self.track_reminder_days.clamp(0.0, 365.0)
        } else {
            7.0
        };
        self.load_ms = self.load_ms.clamp(10, 600_000);
        self.idle_ms.retain(|v| (1..=600_000).contains(v));
        self.idle_ms.truncate(16);
        if self.idle_ms.is_empty() {
            self.idle_ms = engine::LoadSchedule::DEFAULT_IDLE_MS.to_vec();
        }
        self.idle_before_secs = self.idle_before_secs.min(3600);
        self.cooldown_secs = self.cooldown_secs.min(3600);
        self.show_window.sort();
        self.show_window.dedup();
        // Keys of sensors this machine does not have stay (a GPU choice survives a CPU run).
        self.hidden_sensors.retain(|k| !k.is_empty() && k.len() <= MAX_SENSOR_KEY_LEN);
        self.hidden_sensors.sort();
        self.hidden_sensors.dedup();
        self.hidden_sensors.truncate(MAX_HIDDEN_SENSORS);
        self.stress_cycle_count = self.stress_cycle_count.clamp(1, crate::cycle::MAX_COUNT);
        self.stress_cycle_secs = self.stress_cycle_secs.clamp(1, 86_400);
        self
    }
}

/// Settings load/save failure.
#[derive(Debug)]
pub enum SettingsError {
    /// Filesystem error.
    Io(std::io::Error),
    /// Malformed JSON.
    Parse(serde_json::Error),
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Parse(e) => write!(f, "invalid settings file: {e}"),
        }
    }
}

impl std::error::Error for SettingsError {}

/// Default settings file: next to the run database.
pub fn settings_path() -> PathBuf {
    default_db_path().with_file_name("gui-settings.json")
}

/// A settings file read field by field: a field that cannot be read keeps its default, the others are kept.
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    /// The settings (not yet sanitized).
    pub settings: GuiSettings,
    /// Dotted paths of the fields that were unreadable and fell back to their default, e.g. `abort.temp_c`, in key
    /// order (the parsed JSON object keeps no file order).
    pub dropped: Vec<String>,
}

/// Missing file gives `Ok(None)`; a file that is unreadable or not a JSON object as a whole gives `Err`. An
/// unreadable single field does not: it is listed in `Loaded::dropped` and keeps its default.
pub fn load(path: &Path) -> Result<Option<Loaded>, SettingsError> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(SettingsError::Io(e)),
    };
    let value: serde_json::Value = serde_json::from_str(&text).map_err(SettingsError::Parse)?;
    let serde_json::Value::Object(file) = &value else {
        // Not an object: let serde word the error.
        return match serde_json::from_value::<GuiSettings>(value) {
            Err(e) => Err(SettingsError::Parse(e)),
            Ok(_) => Err(SettingsError::Parse(<serde_json::Error as serde::de::Error>::custom(
                "settings must be a JSON object",
            ))),
        };
    };
    let mut base = serde_json::to_value(GuiSettings::default()).map_err(SettingsError::Parse)?;
    let mut dropped = Vec::new();
    merge_fields(&mut base, &mut Vec::new(), file, &mut dropped);
    let settings = serde_json::from_value(base).map_err(SettingsError::Parse)?;
    Ok(Some(Loaded { settings, dropped }))
}

/// The value of `root` at `path` (keys of nested objects).
fn value_at<'a>(root: &'a mut serde_json::Value, path: &[String]) -> Option<&'a mut serde_json::Value> {
    path.iter().try_fold(root, |v, key| v.get_mut(key.as_str()))
}

/// Takes the fields of `file` (the object at `path`) into `root`, one leaf at a time, keeping a leaf only if the whole
/// settings still deserialize. Unknown keys are ignored; the rejected ones are pushed to `dropped`.
fn merge_fields(
    root: &mut serde_json::Value,
    path: &mut Vec<String>,
    file: &serde_json::Map<String, serde_json::Value>,
    dropped: &mut Vec<String>,
) {
    for (key, new) in file {
        path.push(key.clone());
        match value_at(root, path).map(|v| v.is_object()) {
            None => {}
            Some(true) if new.is_object() => {
                if let serde_json::Value::Object(inner) = new {
                    merge_fields(root, path, inner, dropped);
                }
            }
            Some(_) => {
                let mut candidate = root.clone();
                if let Some(slot) = value_at(&mut candidate, path) {
                    *slot = new.clone();
                }
                if serde_json::from_value::<GuiSettings>(candidate.clone()).is_ok() {
                    *root = candidate;
                } else {
                    dropped.push(path.join("."));
                }
            }
        }
        path.pop();
    }
}

/// Writes `<path>.tmp` (flushed to disk) then renames it over `path`.
pub fn save(path: &Path, s: &GuiSettings) -> Result<(), SettingsError> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(SettingsError::Io)?;
    }
    let text = serde_json::to_string_pretty(s).map_err(SettingsError::Parse)?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let mut file = std::fs::File::create(&tmp).map_err(SettingsError::Io)?;
    file.write_all(text.as_bytes()).map_err(SettingsError::Io)?;
    file.sync_all().map_err(SettingsError::Io)?;
    drop(file);
    std::fs::rename(&tmp, path).map_err(SettingsError::Io)
}

/// Renames the settings file to `<path>.bad` (replacing an older copy) and returns that path.
pub fn set_aside(path: &Path) -> std::io::Result<PathBuf> {
    let mut bad = path.as_os_str().to_owned();
    bad.push(".bad");
    let bad = PathBuf::from(bad);
    std::fs::rename(path, &bad)?;
    Ok(bad)
}

/// What the app starts with: the settings, a message for the nav bar, and whether to write the file back.
#[derive(Debug, Clone, PartialEq)]
pub struct Startup {
    /// The settings to apply (not yet sanitized).
    pub settings: GuiSettings,
    /// Nav-bar message: first line short, the rest on hover.
    pub warning: Option<String>,
    /// False when the file is unreadable and could not be kept aside: nothing may be written over it.
    pub save: bool,
}

/// Loads the settings for startup. An unreadable file is kept as `<path>.bad` before anything is saved over it.
pub fn load_for_startup(path: &Path) -> Startup {
    match load(path) {
        Ok(Some(l)) if l.dropped.is_empty() => Startup { settings: l.settings, warning: None, save: true },
        Ok(Some(l)) => {
            let warning = format!(
                "Some settings were unreadable; defaults used for them\n{}: {}",
                path.display(),
                l.dropped.join(", ")
            );
            Startup { settings: l.settings, warning: Some(warning), save: true }
        }
        Ok(None) => Startup { settings: GuiSettings::default(), warning: None, save: true },
        Err(e) => {
            let (warning, save) = match set_aside(path) {
                Ok(bad) => {
                    let name = bad.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    (format!("Settings file unreadable; kept as {name}\n{}: {e}", path.display()), true)
                }
                Err(io) => (
                    format!(
                        "Settings file unreadable; changes will not be saved\n{}: {e}\nCould not keep a copy: {io}",
                        path.display()
                    ),
                    false,
                ),
            };
            Startup { settings: GuiSettings::default(), warning: Some(warning), save }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("sb-settings-{}", uuid::Uuid::new_v4()))
    }

    /// The settings of a file that loads without dropping anything.
    fn loaded(path: &Path) -> GuiSettings {
        let l = load(path).unwrap().unwrap();
        assert!(l.dropped.is_empty(), "{:?}", l.dropped);
        l.settings
    }

    /// Writes `text` as the settings file in a fresh directory and loads it.
    fn load_text(text: &str) -> (PathBuf, Result<Option<Loaded>, SettingsError>) {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gui-settings.json");
        std::fs::write(&path, text).unwrap();
        let r = load(&path);
        (dir, r)
    }

    #[test]
    fn parse_idle_list() {
        assert_eq!(parse_idle_ms("2, 20,200 ,2000"), Ok(vec![2, 20, 200, 2000]));
        for bad in ["", "2,,3", "0", "600001", "1.5"] {
            assert!(parse_idle_ms(bad).is_err(), "{bad:?}");
        }
        let many = vec!["1"; 17].join(",");
        assert_eq!(parse_idle_ms(&many), Err("Idle list: 1 to 16 values".into()));
        assert_eq!(parse_idle_ms("1.5"), Err("Idle list: '1.5' is not a whole number of ms".into()));
        assert_eq!(parse_idle_ms("0"), Err("Idle list: 0 ms is outside 1 to 600000 ms".into()));
        assert_eq!(parse_idle_ms("2,,3"), Err("Idle list: empty entry (extra comma)".into()));
        assert_eq!(parse_idle_ms(" "), Err("Idle list: 1 to 16 values".into()));
        assert_eq!(idle_ms_text(&[2, 20]), "2, 20");
    }

    #[test]
    fn old_settings_get_schedule_defaults_and_sanitize() {
        let s: GuiSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(s.load_ms, 250);
        assert_eq!(s.idle_ms, vec![2, 20, 200, 2000]);
        let s = GuiSettings { load_ms: 5, idle_ms: vec![0, 7, 600_001], ..GuiSettings::default() }.sanitized();
        assert_eq!((s.load_ms, s.idle_ms), (10, vec![7]));
        let s = GuiSettings { idle_ms: vec![0], ..GuiSettings::default() }.sanitized();
        assert_eq!(s.idle_ms, vec![2, 20, 200, 2000]);
    }

    #[test]
    fn soak_values_default_round_trip_and_clamp() {
        let s: GuiSettings = serde_json::from_str("{}").unwrap();
        assert_eq!((s.idle_before_secs, s.cooldown_secs), (120, 300));
        let dir = temp_dir();
        let path = dir.join("gui-settings.json");
        let s = GuiSettings { idle_before_secs: 45, cooldown_secs: 0, ..GuiSettings::default() };
        save(&path, &s).unwrap();
        assert_eq!(loaded(&path), s);
        let _ = std::fs::remove_dir_all(&dir);
        let s = GuiSettings { idle_before_secs: 99_999, cooldown_secs: 99_999, ..GuiSettings::default() }.sanitized();
        assert_eq!((s.idle_before_secs, s.cooldown_secs), (3600, 3600));
    }

    #[test]
    fn round_trip() {
        let dir = temp_dir();
        let path = dir.join("gui-settings.json");
        let s = GuiSettings {
            workload_id: Some("w".into()),
            duration_secs: 120,
            abort: AbortSettings {
                temp_on: true,
                temp_c: 88.5,
                power_on: true,
                power_w: 180.0,
            },
            ..GuiSettings::default()
        };
        save(&path, &s).unwrap();
        assert_eq!(loaded(&path), s);
        assert!(!dir.join("gui-settings.json.tmp").exists());
        save(&path, &GuiSettings::default()).unwrap();
        assert_eq!(loaded(&path), GuiSettings::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn show_window_round_trips_sorts_and_loads_from_old_files() {
        let dir = temp_dir();
        let path = dir.join("gui-settings.json");
        let s = GuiSettings { show_window: vec!["gpu.ray".into()], ..GuiSettings::default() };
        save(&path, &s).unwrap();
        assert_eq!(loaded(&path).show_window, ["gpu.ray"]);
        assert_eq!(loaded(&path), s);
        let _ = std::fs::remove_dir_all(&dir);
        let messy = GuiSettings { show_window: vec!["gpu.ray".into(), "gpu.raster".into(), "gpu.ray".into()], ..s };
        assert_eq!(messy.sanitized().show_window, ["gpu.raster", "gpu.ray"]);
        // An old file has no such key.
        let (dir, r) = load_text(r#"{"version":1,"duration_secs":60}"#);
        let l = r.unwrap().unwrap();
        assert!(l.settings.show_window.is_empty() && l.dropped.is_empty(), "{l:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bad_show_window_drops_only_that_field() {
        let bad = [
            r#"{"show_window": ["gpu.raster", 7], "duration_secs": 70}"#,
            r#"{"show_window": 5, "duration_secs": 70}"#,
        ];
        for text in bad {
            let (dir, r) = load_text(text);
            let l = r.unwrap().unwrap();
            assert_eq!(l.settings.duration_secs, 70, "{text}");
            assert!(l.settings.show_window.is_empty(), "{text}");
            assert_eq!(l.dropped, vec!["show_window".to_string()], "{text}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn hidden_sensors_round_trip_are_cleaned_and_load_from_old_files() {
        let dir = temp_dir();
        let path = dir.join("gui-settings.json");
        let s = GuiSettings { hidden_sensors: vec!["cpu/ClockMhz/MHz/active_clock".into()], ..GuiSettings::default() };
        save(&path, &s).unwrap();
        assert_eq!(loaded(&path).hidden_sensors, ["cpu/ClockMhz/MHz/active_clock"]);
        assert_eq!(loaded(&path), s);
        let _ = std::fs::remove_dir_all(&dir);
        // Sorted, no duplicates, no empty or overlong key; keys of sensors the machine lacks stay.
        let long = "x".repeat(97);
        let ok = "y".repeat(96);
        let messy = GuiSettings {
            hidden_sensors: vec![
                "gpu/PowerW/W/power".into(),
                String::new(),
                "cpu/ClockMhz/MHz/active_clock".into(),
                long,
                "gpu/PowerW/W/power".into(),
                ok.clone(),
            ],
            ..GuiSettings::default()
        };
        assert_eq!(
            messy.sanitized().hidden_sensors,
            ["cpu/ClockMhz/MHz/active_clock".to_string(), "gpu/PowerW/W/power".to_string(), ok]
        );
        let keys = (0..300).map(|i| format!("k{i:03}")).collect();
        let kept = GuiSettings { hidden_sensors: keys, ..GuiSettings::default() }.sanitized().hidden_sensors;
        assert_eq!((kept.len(), kept[0].as_str(), kept[255].as_str()), (256, "k000", "k255"));
        // An old file has no such key.
        let (dir, r) = load_text(r#"{"version":1,"duration_secs":60}"#);
        let l = r.unwrap().unwrap();
        assert!(l.settings.hidden_sensors.is_empty() && l.dropped.is_empty(), "{l:?}");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(GuiSettings::default().hidden_sensors.is_empty());
    }

    #[test]
    fn a_bad_hidden_sensors_drops_only_that_field() {
        let bad = [
            r#"{"hidden_sensors": ["gpu/PowerW/W/power", 7], "duration_secs": 70}"#,
            r#"{"hidden_sensors": 5, "duration_secs": 70}"#,
        ];
        for text in bad {
            let (dir, r) = load_text(text);
            let l = r.unwrap().unwrap();
            assert_eq!(l.settings.duration_secs, 70, "{text}");
            assert!(l.settings.hidden_sensors.is_empty(), "{text}");
            assert_eq!(l.dropped, vec!["hidden_sensors".to_string()], "{text}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn missing_is_none() {
        assert!(load(&temp_dir().join("nope.json")).unwrap().is_none());
    }

    #[test]
    fn empty_object_is_defaults() {
        let s: GuiSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(s, GuiSettings::default());
    }

    #[test]
    fn sanitize_clamps() {
        let s: GuiSettings =
            serde_json::from_str(r#"{"repeats": 0, "duration_secs": 0, "threads": 999, "cycle_dwell_secs": -1}"#)
                .unwrap();
        let s = s.sanitized();
        assert_eq!((s.duration_secs, s.cycle_dwell_secs), (1, 0.1));
        let n = GuiSettings {
            cycle_dwell_secs: f64::NAN,
            ..GuiSettings::default()
        }
        .sanitized();
        assert_eq!(n.cycle_dwell_secs, 30.0);
    }

    #[test]
    fn missing_abort_is_default() {
        let s: GuiSettings = serde_json::from_str(r#"{"repeats":5}"#).unwrap();
        assert_eq!(s.abort, AbortSettings::default());
    }

    #[test]
    fn abort_sanitize_clamps() {
        let a = AbortSettings {
            temp_c: f64::NAN,
            power_w: 1e9,
            ..AbortSettings::default()
        }
        .sanitized();
        assert_eq!((a.temp_c, a.power_w), (95.0, 5000.0));
        let g = GuiSettings {
            abort: AbortSettings { power_w: f64::INFINITY, ..AbortSettings::default() },
            ..GuiSettings::default()
        }
        .sanitized();
        assert_eq!(g.abort.power_w, 250.0);
    }

    #[test]
    fn abort_to_limits() {
        assert_eq!(AbortSettings::default().to_limits(), engine::AbortLimits::default());
        let on = AbortSettings { temp_on: true, ..AbortSettings::default() }.to_limits();
        assert_eq!(on.temp_c, Some(95.0));
        assert_eq!((on.stall, on.hw_errors, on.power_w, on.sustain), (None, None, None, 1));
    }

    #[test]
    fn suite_overlay_from_rows() {
        assert_eq!(AbortSettings::default().to_overlay(), None);
        let t = AbortSettings { temp_on: true, temp_c: 90.0, ..AbortSettings::default() }.to_overlay().unwrap();
        assert_eq!((t.temp_c, t.sustain), (Some(90.0), None));
        assert_eq!((t.power_w, t.hw_errors, t.stall), (None, None, None));
        assert!(t.channels.is_empty());
        assert!(!t.best_effort);
        let p = AbortSettings { power_on: true, ..AbortSettings::default() }.to_overlay().unwrap();
        assert_eq!((p.power_w, p.sustain), (Some(250.0), None));
        let n = AbortSettings { temp_on: true, temp_c: f64::NAN, ..AbortSettings::default() }.to_overlay().unwrap();
        assert_eq!(n.temp_c, Some(95.0));
    }

    #[test]
    fn suite_abort_round_trip_and_missing() {
        let s = GuiSettings {
            suite_abort: AbortSettings { temp_on: true, ..AbortSettings::default() },
            ..GuiSettings::default()
        };
        let back: GuiSettings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
        let old: GuiSettings = serde_json::from_str(r#"{"repeats":5}"#).unwrap();
        assert_eq!(old.suite_abort, AbortSettings::default());
    }

    #[test]
    fn garbage_is_parse_error() {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("g.json");
        std::fs::write(&path, "not json {").unwrap();
        assert!(matches!(load(&path), Err(SettingsError::Parse(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_fields_ignored() {
        let s: GuiSettings = serde_json::from_str(r#"{"foo":1,"label":"x","duration_secs":5}"#).unwrap();
        assert_eq!(s.duration_secs, 5);
    }

    #[test]
    fn an_old_theme_key_is_ignored_silently() {
        for theme in ["light", "system", "dark"] {
            let dir = temp_dir();
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("gui-settings.json");
            std::fs::write(&path, format!(r#"{{"theme":"{theme}","duration_secs":90,"store_enabled":false}}"#)).unwrap();
            let st = load_for_startup(&path);
            assert!(st.warning.is_none() && st.save, "{theme}: {:?}", st.warning);
            assert_eq!(st.settings.duration_secs, 90);
            assert!(!st.settings.store_enabled);
            save(&path, &st.settings).unwrap();
            assert!(!std::fs::read_to_string(&path).unwrap().contains("theme"));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn old_mode_and_repeats_keys_load_and_are_dropped_on_save() {
        let s: GuiSettings = serde_json::from_str(r#"{"mode":"bench","repeats":7,"duration_secs":90}"#).unwrap();
        assert_eq!(s.duration_secs, 90);
        let saved = serde_json::to_value(&s).unwrap();
        assert!(saved.get("mode").is_none() && saved.get("repeats").is_none(), "{saved}");
        let dir = temp_dir();
        let path = dir.join("old.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, r#"{"mode":"bench","repeats":7}"#).unwrap();
        let loaded = load(&path).unwrap().unwrap();
        assert!(loaded.dropped.is_empty(), "{:?}", loaded.dropped);
        save(&path, &loaded.settings).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("\"mode\"") && !text.contains("\"repeats\""), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn defaults_match_app() {
        let d = GuiSettings::default();
        assert_eq!(d.version, 1);
        assert_eq!(d.workload_id, None);
        assert_eq!(d.duration_secs, 60);
        assert_eq!(d.cycle_dwell_secs, 30.0);
        assert!(d.store_enabled);
        assert_eq!(d.window, WindowChoice::Min1);
        assert_eq!(d.abort, AbortSettings::default());
        assert_eq!(d.abort.enabled_count(), 0);
        assert_eq!(d.track_reminder_days, 7.0);
        assert_eq!((d.stress_cycle_part.as_deref(), d.stress_cycle_count, d.stress_cycle_secs), (None, 1, 900));
    }

    #[test]
    fn cycle_settings_are_sanitized_and_round_trip() {
        let s = GuiSettings { stress_cycle_count: 0, stress_cycle_secs: 0, ..GuiSettings::default() }.sanitized();
        assert_eq!((s.stress_cycle_count, s.stress_cycle_secs), (1, 1));
        let s = GuiSettings { stress_cycle_count: 1000, stress_cycle_secs: 1_000_000, ..GuiSettings::default() }
            .sanitized();
        assert_eq!((s.stress_cycle_count, s.stress_cycle_secs), (99, 86_400));
        let s = GuiSettings { stress_cycle_count: 7, stress_cycle_secs: 120, ..GuiSettings::default() }.sanitized();
        assert_eq!((s.stress_cycle_count, s.stress_cycle_secs), (7, 120));
    }

    #[test]
    fn cycle_settings_load_from_a_file_and_default_when_absent() {
        let (dir, r) = load_text(
            r#"{"stress_cycle_part": "gpu", "stress_cycle_count": 3, "stress_cycle_secs": 600, "duration_secs": 70}"#,
        );
        let l = r.unwrap().unwrap();
        assert!(l.dropped.is_empty(), "{:?}", l.dropped);
        let s = l.settings;
        assert_eq!((s.stress_cycle_part.as_deref(), s.stress_cycle_count, s.stress_cycle_secs), (Some("gpu"), 3, 600));
        let _ = std::fs::remove_dir_all(&dir);
        // A file written before the Cycle existed keeps the defaults and drops nothing.
        let (dir, r) = load_text(r#"{"workload_id": "mem.latency", "duration_secs": 70}"#);
        let l = r.unwrap().unwrap();
        assert!(l.dropped.is_empty(), "{:?}", l.dropped);
        let s = l.settings;
        assert_eq!((s.stress_cycle_part, s.stress_cycle_count, s.stress_cycle_secs), (None, 1, 900));
        assert_eq!(s.workload_id.as_deref(), Some("mem.latency"));
        let _ = std::fs::remove_dir_all(&dir);
        // An unreadable field falls back to its own default only.
        let (dir, r) = load_text(r#"{"stress_cycle_count": "many", "stress_cycle_secs": 60}"#);
        let l = r.unwrap().unwrap();
        assert_eq!(l.dropped, vec!["stress_cycle_count".to_string()]);
        assert_eq!((l.settings.stress_cycle_count, l.settings.stress_cycle_secs), (1, 60));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bench_stop_on_error_defaults_on_and_reads_false() {
        assert!(GuiSettings::default().bench_stop_on_error);
        let (dir, r) = load_text(r#"{"version":1,"duration_secs":60}"#);
        let l = r.unwrap().unwrap();
        assert!(l.settings.bench_stop_on_error && l.dropped.is_empty(), "{l:?}");
        let _ = std::fs::remove_dir_all(&dir);
        let (dir, r) = load_text(r#"{"bench_stop_on_error": false}"#);
        let l = r.unwrap().unwrap();
        assert!(!l.settings.bench_stop_on_error && l.dropped.is_empty(), "{l:?}");
        let _ = std::fs::remove_dir_all(&dir);
        let (dir, r) = load_text(r#"{"bench_stop_on_error": "no", "duration_secs": 70}"#);
        let l = r.unwrap().unwrap();
        assert!(l.settings.bench_stop_on_error);
        assert_eq!(l.settings.duration_secs, 70);
        assert_eq!(l.dropped, vec!["bench_stop_on_error".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bench_stop_on_error_off_round_trips() {
        let dir = temp_dir();
        let path = dir.join("gui-settings.json");
        let s = GuiSettings { bench_stop_on_error: false, ..GuiSettings::default() };
        save(&path, &s).unwrap();
        assert!(!loaded(&path).bench_stop_on_error);
        assert_eq!(loaded(&path), s);
        assert!(std::fs::read_to_string(&path).unwrap().contains("\"bench_stop_on_error\": false"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn old_file_without_reminder_days_gets_default() {
        let s: GuiSettings = serde_json::from_str(r#"{"version":1,"repeats":5}"#).unwrap();
        assert_eq!(s.track_reminder_days, 7.0);
    }

    #[test]
    fn reminder_days_sanitized() {
        let fix = |v: f64| GuiSettings { track_reminder_days: v, ..GuiSettings::default() }.sanitized().track_reminder_days;
        assert_eq!(fix(f64::NAN), 7.0);
        assert_eq!(fix(-3.0), 0.0);
        assert_eq!(fix(1000.0), 365.0);
    }

    #[test]
    fn wrong_typed_field_keeps_the_others() {
        let (dir, r) = load_text(r#"{"workload_id":"w","duration_secs":"60","store_enabled":false}"#);
        let l = r.unwrap().unwrap();
        assert_eq!(l.settings.workload_id.as_deref(), Some("w"));
        assert_eq!(l.settings.duration_secs, GuiSettings::default().duration_secs);
        assert!(!l.settings.store_enabled);
        assert_eq!(l.dropped, vec!["duration_secs".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_enum_variant_is_dropped_alone() {
        let (dir, r) = load_text(r#"{"window":"min_99","duration_secs":120}"#);
        let l = r.unwrap().unwrap();
        assert_eq!(l.settings.window, WindowChoice::Min1);
        assert_eq!(l.settings.duration_secs, 120);
        assert_eq!(l.dropped, vec!["window".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nested_bad_field_keeps_its_siblings() {
        let (dir, r) = load_text(r#"{"abort":{"temp_on":true,"temp_c":"hot"}}"#);
        let l = r.unwrap().unwrap();
        assert!(l.settings.abort.temp_on);
        assert_eq!(l.settings.abort.temp_c, 95.0);
        assert_eq!(l.dropped, vec!["abort.temp_c".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn top_level_array_is_parse_error() {
        for text in ["[]", "[1,2]", "42", "null"] {
            let (dir, r) = load_text(text);
            assert!(matches!(r, Err(SettingsError::Parse(_))), "{text}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn null_option_field_is_fine() {
        let (dir, r) = load_text(r#"{"suite_name":null,"workload_id":null}"#);
        let l = r.unwrap().unwrap();
        assert!(l.dropped.is_empty(), "{:?}", l.dropped);
        assert_eq!(l.settings, GuiSettings::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_aside_renames_and_replaces_an_old_copy() {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gui-settings.json");
        std::fs::write(dir.join("gui-settings.json.bad"), "old").unwrap();
        std::fs::write(&path, "new").unwrap();
        let bad = set_aside(&path).unwrap();
        assert_eq!(bad, dir.join("gui-settings.json.bad"));
        assert!(!path.exists());
        assert_eq!(std::fs::read_to_string(&bad).unwrap(), "new");
        assert!(set_aside(&path).is_err(), "nothing left to set aside");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_for_startup_keeps_an_unreadable_file_aside() {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gui-settings.json");
        std::fs::write(&path, b"not json {").unwrap();
        let st = load_for_startup(&path);
        let warning = st.warning.expect("a warning");
        let first = warning.lines().next().unwrap();
        assert!(first.starts_with("Settings file unreadable; kept as"), "{warning}");
        assert!(first.chars().count() <= 60, "{first}");
        assert!(!path.exists());
        assert_eq!(std::fs::read(dir.join("gui-settings.json.bad")).unwrap(), b"not json {");
        assert!(st.save);
        assert_eq!(st.settings, GuiSettings::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_for_startup_reports_dropped_fields() {
        let dir = temp_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gui-settings.json");
        std::fs::write(&path, r#"{"duration_secs":"x","abort":{"power_w":[]},"theme":"light"}"#).unwrap();
        let st = load_for_startup(&path);
        let warning = st.warning.expect("a warning");
        assert!(warning.starts_with("Some settings were unreadable; defaults used for them\n"), "{warning}");
        assert!(warning.ends_with("abort.power_w, duration_secs"), "{warning}");
        assert!(path.exists() && st.save);
        let missing = load_for_startup(&dir.join("none.json"));
        assert!(missing.warning.is_none() && missing.save);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
