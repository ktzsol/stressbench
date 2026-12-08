//! Persisted GUI settings (JSON next to the run database).
use crate::controller::{HwErrorsChoice, TelemetryChoice, default_db_path};
use crate::theme::ThemeChoice;
use std::path::{Path, PathBuf};
use workload_api::Mode;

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

/// What the Run tab starts: a single workload run or a suite.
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
    /// Theme preference.
    pub theme: ThemeChoice,
    /// Selected workload id.
    pub workload_id: Option<String>,
    /// Run mode.
    pub mode: Mode,
    /// Run duration in seconds.
    pub duration_secs: u64,
    /// Worker threads (0 = auto).
    pub threads: u32,
    /// Bench repeats.
    pub repeats: u32,
    /// Core-cycle dwell in seconds.
    pub cycle_dwell_secs: f64,
    /// Telemetry source.
    pub telemetry: TelemetryChoice,
    /// Hardware-error sources.
    pub hw_errors: HwErrorsChoice,
    /// Module directory; `None` = the startup default.
    pub module_dir: Option<String>,
    /// Whether runs are stored.
    pub store_enabled: bool,
    /// Dashboard window.
    pub window: WindowChoice,
    /// Abort limits.
    pub abort: AbortSettings,
    /// Abort limits added on top of a suite's own (Suite mode of the Run tab).
    pub suite_abort: AbortSettings,
    /// Days after which the newest baseline series of a workload counts as overdue (Track tab and nav reminder); 0 = off.
    pub track_reminder_days: f64,
    /// Run tab mode: single workload or suite.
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

/// User-set abort limits as edited in the setup form. Per-channel limits are CLI-only.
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
    /// Hardware-error count limit enabled.
    pub hw_on: bool,
    /// Counted hardware errors that stop the run.
    pub hw_errors: u64,
    /// Stall watchdog enabled.
    pub stall_on: bool,
    /// Stall watchdog limit in seconds.
    pub stall_secs: f64,
    /// Consecutive samples over a temperature/power limit.
    pub sustain: u32,
}

impl Default for AbortSettings {
    fn default() -> Self {
        Self {
            temp_on: false,
            temp_c: 95.0,
            power_on: false,
            power_w: 250.0,
            hw_on: false,
            hw_errors: 1,
            stall_on: false,
            stall_secs: 60.0,
            sustain: 1,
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
        self.stall_secs = fix(self.stall_secs, d.stall_secs, 1.0, 86_400.0);
        self.hw_errors = self.hw_errors.clamp(1, 100_000);
        self.sustain = self.sustain.clamp(1, 100);
        self
    }

    /// Engine limits for the enabled rows. Never panics; all rows off equals `AbortLimits::default()`.
    pub fn to_limits(&self) -> engine::AbortLimits {
        let a = self.clone().sanitized();
        engine::AbortLimits {
            temp_c: a.temp_on.then_some(a.temp_c),
            power_w: a.power_on.then_some(a.power_w),
            channels: Vec::new(),
            hw_errors: a.hw_on.then_some(a.hw_errors),
            stall: a.stall_on.then(|| std::time::Duration::from_secs_f64(a.stall_secs)),
            sustain: if a.temp_on || a.power_on { a.sustain } else { 1 },
        }
    }

    /// Strict suite overlay for the enabled rows (like `suite run --abort-*`); `None` when no row is enabled.
    /// Values are sanitized first; `sustain` is only set when a temperature/power row is on and it is > 1
    /// (an overlay sustain replaces the suite's own, so the form's default of 1 means "keep the suite's").
    pub fn to_overlay(&self) -> Option<suite::AbortDef> {
        let a = self.clone().sanitized();
        if a.enabled_count() == 0 {
            return None;
        }
        Some(suite::AbortDef {
            temp_c: a.temp_on.then_some(a.temp_c),
            power_w: a.power_on.then_some(a.power_w),
            channels: Vec::new(),
            hw_errors: a.hw_on.then_some(a.hw_errors),
            stall: a.stall_on.then(|| std::time::Duration::from_secs_f64(a.stall_secs)),
            sustain: ((a.temp_on || a.power_on) && a.sustain > 1).then_some(a.sustain),
            best_effort: false,
        })
    }

    /// Number of enabled limits.
    pub fn enabled_count(&self) -> usize {
        [self.temp_on, self.power_on, self.hw_on, self.stall_on].iter().filter(|b| **b).count()
    }
}

impl Default for GuiSettings {
    fn default() -> Self {
        Self {
            version: 1,
            theme: ThemeChoice::System,
            workload_id: None,
            mode: Mode::Stress,
            duration_secs: 60,
            threads: 0,
            repeats: 3,
            cycle_dwell_secs: 30.0,
            telemetry: TelemetryChoice::Auto,
            hw_errors: HwErrorsChoice::Auto,
            module_dir: None,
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
        }
    }
}

impl GuiSettings {
    /// Clamps values to the UI ranges. `max_threads` is an upper bound only.
    pub fn sanitized(mut self, max_threads: u32) -> Self {
        self.duration_secs = self.duration_secs.clamp(1, 86_400);
        self.repeats = self.repeats.clamp(1, 100);
        self.threads = self.threads.min(max_threads);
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

/// Missing file gives `Ok(None)`; unreadable or corrupt gives `Err`.
pub fn load(path: &Path) -> Result<Option<GuiSettings>, SettingsError> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(SettingsError::Io(e)),
    };
    serde_json::from_str(&text).map(Some).map_err(SettingsError::Parse)
}

/// Writes `<path>.tmp` then renames it over `path`.
pub fn save(path: &Path, s: &GuiSettings) -> Result<(), SettingsError> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(SettingsError::Io)?;
    }
    let text = serde_json::to_string_pretty(s).map_err(SettingsError::Parse)?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, text).map_err(SettingsError::Io)?;
    std::fs::rename(&tmp, path).map_err(SettingsError::Io)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("sb-settings-{}", uuid::Uuid::new_v4()))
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
        let s = GuiSettings { load_ms: 5, idle_ms: vec![0, 7, 600_001], ..GuiSettings::default() }.sanitized(8);
        assert_eq!((s.load_ms, s.idle_ms), (10, vec![7]));
        let s = GuiSettings { idle_ms: vec![0], ..GuiSettings::default() }.sanitized(8);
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
        assert_eq!(load(&path).unwrap(), Some(s));
        let _ = std::fs::remove_dir_all(&dir);
        let s = GuiSettings { idle_before_secs: 99_999, cooldown_secs: 99_999, ..GuiSettings::default() }.sanitized(8);
        assert_eq!((s.idle_before_secs, s.cooldown_secs), (3600, 3600));
    }

    #[test]
    fn round_trip() {
        let dir = temp_dir();
        let path = dir.join("gui-settings.json");
        let s = GuiSettings {
            theme: ThemeChoice::Light,
            workload_id: Some("w".into()),
            repeats: 7,
            abort: AbortSettings {
                temp_on: true,
                temp_c: 88.5,
                hw_on: true,
                hw_errors: 4,
                stall_on: true,
                stall_secs: 12.0,
                sustain: 3,
                ..AbortSettings::default()
            },
            ..GuiSettings::default()
        };
        save(&path, &s).unwrap();
        assert_eq!(load(&path).unwrap(), Some(s));
        assert!(!dir.join("gui-settings.json.tmp").exists());
        save(&path, &GuiSettings::default()).unwrap();
        assert_eq!(load(&path).unwrap(), Some(GuiSettings::default()));
        let _ = std::fs::remove_dir_all(&dir);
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
        let s = s.sanitized(16);
        assert_eq!((s.duration_secs, s.repeats, s.threads, s.cycle_dwell_secs), (1, 1, 16, 0.1));
        let n = GuiSettings {
            cycle_dwell_secs: f64::NAN,
            ..GuiSettings::default()
        }
        .sanitized(4);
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
            stall_secs: 0.2,
            sustain: 0,
            power_w: 1e9,
            hw_errors: 0,
            ..AbortSettings::default()
        }
        .sanitized();
        assert_eq!((a.temp_c, a.stall_secs, a.sustain, a.power_w, a.hw_errors), (95.0, 1.0, 1, 5000.0, 1));
        let g = GuiSettings {
            abort: AbortSettings { power_w: f64::INFINITY, ..AbortSettings::default() },
            ..GuiSettings::default()
        }
        .sanitized(4);
        assert_eq!(g.abort.power_w, 250.0);
    }

    #[test]
    fn abort_to_limits() {
        let off = AbortSettings { sustain: 7, ..AbortSettings::default() };
        assert_eq!(off.to_limits(), engine::AbortLimits::default());
        let on = AbortSettings { temp_on: true, stall_on: true, ..AbortSettings::default() }.to_limits();
        assert_eq!(on.temp_c, Some(95.0));
        assert_eq!(on.stall, Some(std::time::Duration::from_secs(60)));
        assert_eq!(on.hw_errors, None);
        assert_eq!(on.power_w, None);
    }

    #[test]
    fn suite_overlay_from_rows() {
        assert_eq!(AbortSettings::default().to_overlay(), None);
        let t = AbortSettings { temp_on: true, temp_c: 90.0, sustain: 3, ..AbortSettings::default() }
            .to_overlay()
            .unwrap();
        assert_eq!((t.temp_c, t.sustain), (Some(90.0), Some(3)));
        assert_eq!((t.power_w, t.hw_errors, t.stall), (None, None, None));
        assert!(t.channels.is_empty());
        assert!(!t.best_effort);
        let s = AbortSettings { stall_on: true, stall_secs: 30.0, sustain: 5, ..AbortSettings::default() }
            .to_overlay()
            .unwrap();
        assert_eq!(s.stall, Some(std::time::Duration::from_secs(30)));
        assert_eq!(s.sustain, None);
        let p = AbortSettings { power_on: true, sustain: 1, ..AbortSettings::default() }.to_overlay().unwrap();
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
        let s: GuiSettings = serde_json::from_str(r#"{"foo":1,"label":"x","repeats":5}"#).unwrap();
        assert_eq!(s.repeats, 5);
    }

    #[test]
    fn defaults_match_app() {
        let d = GuiSettings::default();
        assert_eq!(d.version, 1);
        assert_eq!(d.theme, ThemeChoice::System);
        assert_eq!(d.workload_id, None);
        assert_eq!(d.mode, Mode::Stress);
        assert_eq!((d.duration_secs, d.threads, d.repeats), (60, 0, 3));
        assert_eq!(d.cycle_dwell_secs, 30.0);
        assert_eq!(d.telemetry, TelemetryChoice::Auto);
        assert_eq!(d.hw_errors, HwErrorsChoice::Auto);
        assert_eq!(d.module_dir, None);
        assert!(d.store_enabled);
        assert_eq!(d.window, WindowChoice::Min1);
        assert_eq!(d.abort, AbortSettings::default());
        assert_eq!(d.abort.enabled_count(), 0);
        assert_eq!(d.track_reminder_days, 7.0);
    }

    #[test]
    fn old_file_without_reminder_days_gets_default() {
        let s: GuiSettings = serde_json::from_str(r#"{"version":1,"repeats":5}"#).unwrap();
        assert_eq!(s.track_reminder_days, 7.0);
    }

    #[test]
    fn reminder_days_sanitized() {
        let fix = |v: f64| GuiSettings { track_reminder_days: v, ..GuiSettings::default() }.sanitized(8).track_reminder_days;
        assert_eq!(fix(f64::NAN), 7.0);
        assert_eq!(fix(-3.0), 0.0);
        assert_eq!(fix(1000.0), 365.0);
    }
}
