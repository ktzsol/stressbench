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
    fn round_trip() {
        let dir = temp_dir();
        let path = dir.join("gui-settings.json");
        let s = GuiSettings {
            theme: ThemeChoice::Light,
            workload_id: Some("w".into()),
            repeats: 7,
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
    }
}
