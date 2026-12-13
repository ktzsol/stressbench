//! Thermal analysis of the stressed CPU package / GPU: computed from stored telemetry and the soak / repeat markers,
//! persisted in `runs.derived_json` when a run finishes, rescanned on read otherwise.
use crate::{RunDetail, RunId, Store, StoreError, is_gpu_workload, parse_derived, stressed_gpu_json};
use analysis::thermal::{BaselineKind, ThermalFit, ThermalParams, ThermalWindows, analyze};
use engine::{RunEvent, SoakPhase};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Caveat shown under the report section.
pub const THERMAL_NOTE: &str = "Sensor readings, not wall power (AMD Tctl may include an offset). °C/W needs an \
    idle baseline (--idle-before) and a rise of at least 5 W.";

/// CPU package (temperature, power) channel pairs, first present wins.
const CPU_PAIRS: [(&str, &str); 3] = [
    ("amd.tctl", "amd.package_power"),
    ("intel.package_temp", "intel.package_power"),
    ("synthetic.package_temp", "synthetic.package_power"),
];

/// One analysed subject (CPU package or the stressed GPU).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalSubject {
    /// "CPU package" or "GPU <name>" ("GPU" when the name is blank).
    pub label: String,
    /// Temperature channel id, e.g. "amd.tctl", "nvml.gpu0_temp".
    pub temp_channel: String,
    /// Paired power channel id when the run has it.
    pub power_channel: Option<String>,
    /// The analysis.
    pub fit: ThermalFit,
}

/// Seconds as "45 s" (under two minutes) or "3m05s".
pub(crate) fn dur(s: f64) -> String {
    if s < 120.0 {
        format!("{s:.0} s")
    } else {
        let total = s.round() as u64;
        format!("{}m{:02}s", total / 60, total % 60)
    }
}

pub(crate) fn temp(c: f64) -> String {
    format!("{c:.1} °C")
}

impl ThermalSubject {
    /// Plain display form of a channel's human name: "Tctl" -> "CPU temperature"; firmware/register tags
    /// (" (thread 0)", " (HW P-state)", " (SMU)", " (Tccd)", " (PERF_STATUS)", " (raw bits)", " (VID)") dropped; the
    /// same phrase replacements as the GUI's `monitor::plain_name` (a copy of it: the GUI should switch to this one,
    /// GUI follow-up). Only for showing.
    pub fn plain_channel_name(name: &str) -> String {
        if name == "Tctl" {
            return "CPU temperature".to_string();
        }
        let mut s = name.to_string();
        for tag in [" (thread 0)", " (HW P-state)", " (SMU)", " (Tccd)", " (PERF_STATUS)", " (raw bits)", " (VID)"] {
            s = s.replace(tag, "");
        }
        // Longer phrases first: "memory-controller utilisation" before "utilisation". "requested voltage" and
        // "voltage" stay as they are.
        for (from, to) in [
            ("current ratio clock", "ratio clock"),
            ("PPT limit", "Power limit"),
            ("TDC current", "Sustained current"),
            ("TDC limit", "Sustained current limit"),
            ("EDC current", "Peak current"),
            ("EDC limit", "Peak current limit"),
            ("Cores (PP0) power", "Cores power"),
            ("memory-controller utilisation", "memory controller usage"),
            ("utilisation", "usage"),
            ("NVML sample time", "GPU sample time"),
        ] {
            s = s.replace(from, to);
        }
        s
    }

    /// A display copy whose `temp_channel` / `power_channel` hold plain sensor names looked up in the run's
    /// `channels_json` (`ChannelDesc.id` -> `plain_channel_name(ChannelDesc.name)`); an id not found, or `None` /
    /// unparsable json, keeps the raw id. Never stored or serialised.
    pub fn named(&self, channels_json: Option<&str>) -> ThermalSubject {
        let channels: Vec<telemetry::ChannelDesc> =
            channels_json.and_then(|j| serde_json::from_str(j).ok()).unwrap_or_default();
        let plain = |id: &str| {
            channels.iter().find(|c| c.id == id).map_or_else(|| id.to_string(), |c| Self::plain_channel_name(&c.name))
        };
        ThermalSubject {
            label: self.label.clone(),
            temp_channel: plain(&self.temp_channel),
            power_channel: self.power_channel.as_deref().map(plain),
            fit: self.fit.clone(),
        }
    }

    /// "(slope +0.01 °C/min over the last 2m00s)" body, or None without a slope.
    fn slope_text(&self) -> Option<String> {
        let f = &self.fit;
        f.slope_c_per_min.map(|s| format!("slope {s:+.2} °C/min over the last {}", dur(f.steady_window_s)))
    }

    /// "steady after 3m20s", "NOT steady (slope ...)" or "steadiness unknown (too few samples)".
    fn steadiness_text(&self) -> String {
        let f = &self.fit;
        let slope = self.slope_text().map(|s| format!(" ({s})")).unwrap_or_default();
        match (f.slope_c_per_min, f.steady) {
            (None, _) => "steadiness unknown (too few samples)".to_string(),
            (Some(_), true) => match f.time_to_steady_s {
                Some(t) => format!("steady after {}", dur(t)),
                None => "steady".to_string(),
            },
            (Some(_), false) => format!("NOT steady{slope}"),
        }
    }

    /// "back within 2 °C of idle after 45 s" or "ended at 41.2 °C after 2m00s"; None without a cooldown.
    pub(crate) fn cooldown_text(&self) -> Option<String> {
        let c = self.fit.cooldown.as_ref()?;
        Some(match c.recovered_s {
            Some(r) => {
                format!("back within {:.0} °C of idle after {}", ThermalParams::default().recover_band_c, dur(r))
            }
            None => format!("ended at {} after {}", temp(c.end_temp_c), dur(c.window_s)),
        })
    }

    fn baseline_text(&self) -> String {
        let f = &self.fit;
        match f.baseline_kind {
            BaselineKind::Idle => format!("idle {}", temp(f.baseline_temp_c)),
            BaselineKind::LoadStart => format!("load start {} (probably warm)", temp(f.baseline_temp_c)),
        }
    }

    /// One line: baseline, steady state, rise, peak, steadiness, thermal resistance and cooldown.
    pub fn summary_line(&self) -> String {
        let f = &self.fit;
        let mut s = format!(
            "Thermal ({}, {}): {} → steady {} ({:+.1} °C), peak {}; {}",
            self.label,
            self.temp_channel,
            self.baseline_text(),
            temp(f.steady_temp_c),
            f.rise_c,
            temp(f.peak_temp_c),
            self.steadiness_text()
        );
        if let (Some(c), Some(p)) = (f.c_per_w, f.steady_power_w) {
            s.push_str(&format!("; {c:.3} °C/W at {p:.0} W"));
        }
        if let (Some(d), Some(a)) = (f.over_ambient_c, f.ambient_c) {
            s.push_str(&format!("; {d:+.1} °C over ambient {}", temp(a)));
        }
        if let Some(c) = self.cooldown_text() {
            s.push_str(&format!("; cooldown {c}"));
        }
        s
    }

    /// Label / value rows for the report.
    pub fn key_values(&self) -> Vec<(String, String)> {
        let f = &self.fit;
        let kv = |k: &str, v: String| (k.to_string(), v);
        let sensor = match &self.power_channel {
            Some(p) => format!("{} / {p}", self.temp_channel),
            None => self.temp_channel.clone(),
        };
        let mut baseline = match f.baseline_kind {
            BaselineKind::Idle => format!("{} (idle)", temp(f.baseline_temp_c)),
            BaselineKind::LoadStart => format!("{} (load start, probably warm)", temp(f.baseline_temp_c)),
        };
        if let Some(bp) = f.baseline_power_w {
            baseline.push_str(&format!(", {bp:.0} W"));
        }
        let mut steady = temp(f.steady_temp_c);
        if let Some(sp) = f.steady_power_w {
            steady.push_str(&format!(", {sp:.0} W"));
        }
        steady.push_str(&format!(" over the last {}", dur(f.steady_window_s)));
        let slope = self.slope_text().map(|s| format!(" ({s})")).unwrap_or_default();
        let steadiness = match (f.slope_c_per_min, f.steady) {
            (None, _) => "unknown".to_string(),
            (Some(_), true) => format!("steady{slope}"),
            (Some(_), false) => format!("NOT steady{slope}"),
        };
        let mut rows = vec![
            kv("Sensor", sensor),
            kv("Baseline", baseline),
            kv("Steady", steady),
            kv("Rise", format!("{:+.1} °C", f.rise_c)),
        ];
        if let (Some(d), Some(a)) = (f.over_ambient_c, f.ambient_c) {
            rows.push(kv("Over ambient", format!("{d:+.1} °C (room {}, entered)", temp(a))));
        }
        rows.extend([
            kv("Peak", temp(f.peak_temp_c)),
            kv("Steadiness", steadiness),
            kv("Time to steady", f.time_to_steady_s.map_or_else(|| "-".to_string(), dur)),
            kv("Thermal resistance", f.c_per_w.map_or_else(|| "-".to_string(), |c| format!("{c:.3} °C/W"))),
            kv("Cooldown", self.cooldown_text().unwrap_or_else(|| "-".to_string())),
        ]);
        rows
    }

    /// Some(text) iff the temperature was still changing at the end of a load long enough to settle (short runs are
    /// expected to still be heating: no warning, the summary line still says "NOT steady").
    ///
    /// Also warns when an Idle baseline is more than 1 °C below the room temperature the user entered (the entry or the
    /// sensor is off). Both warnings, when they apply, are joined with a space.
    pub fn warning(&self) -> Option<String> {
        let f = &self.fit;
        let long_unsteady = !f.steady && f.load_s >= ThermalParams::default().steady_min_s;
        let steadiness = f.slope_c_per_min.filter(|_| long_unsteady).map(|slope| {
            format!(
                "{}: temperature still changing at the end of the load ({slope:+.2} °C/min); run longer.",
                self.label
            )
        });
        let ambient = match f.ambient_c {
            Some(a) if f.baseline_kind == BaselineKind::Idle && f.baseline_temp_c < a - 1.0 => Some(format!(
                "{}: idle baseline {} is below the entered room temperature {}; check the entry.",
                self.label,
                temp(f.baseline_temp_c),
                temp(a)
            )),
            _ => None,
        };
        match (steadiness, ambient) {
            (Some(s), Some(a)) => Some(format!("{s} {a}")),
            (s, a) => s.or(a),
        }
    }
}

impl Store {
    /// Thermal subjects of a run; Ok(None) when the run has no summary or no subject yields a fit.
    /// Served from derived_json when parse_derived succeeds (its `thermal` as-is), else scanned.
    pub fn thermal(&self, id: RunId) -> Result<Option<Vec<ThermalSubject>>, StoreError> {
        let detail = self.get_run(id)?;
        if let Some(d) = parse_derived(detail.derived_json.as_deref()) {
            return Ok(d.thermal);
        }
        let Some(summary) = self.summary(id)? else { return Ok(None) };
        self.scan_thermal(id, &detail, &summary)
    }

    // Changing this output? Bump DERIVED_VERSION (lib.rs).
    pub(crate) fn scan_thermal(
        &self,
        id: RunId,
        detail: &RunDetail,
        summary: &engine::RunSummary,
    ) -> Result<Option<Vec<ThermalSubject>>, StoreError> {
        let Ok(channels) = serde_json::from_str::<Vec<telemetry::ChannelDesc>>(&detail.channels_json) else {
            return Ok(None);
        };
        let have: HashSet<&str> = channels.iter().map(|c| c.id.as_str()).collect();

        // Subjects: (label, temperature channel, power channel).
        let wid = detail.row.workload_id.as_str();
        let composite = wid.starts_with("sys.");
        let mut subjects: Vec<(String, String, Option<String>)> = Vec::new();
        if (crate::devices::in_family(wid, "cpu.") || composite)
            && let Some((t, p)) = CPU_PAIRS.iter().find(|(t, _)| have.contains(t))
        {
            subjects.push(("CPU package".into(), (*t).into(), have.contains(p).then(|| (*p).to_string())));
        }
        if (is_gpu_workload(wid) || composite)
            && let Some(g) = stressed_gpu_json(detail.devices_json.as_deref())
            && let Some(prefix) = g.telemetry_prefix.as_deref()
        {
            let t = format!("{prefix}temp");
            let p = format!("{prefix}power");
            if have.contains(t.as_str()) {
                let name = g.name.trim();
                let label = if name.is_empty() { "GPU".to_string() } else { format!("GPU {name}") };
                subjects.push((label, t, have.contains(p.as_str()).then_some(p)));
            }
        }

        if subjects.is_empty() {
            return Ok(None);
        }

        // Phase and repeat markers.
        let (mut idle_t, mut load_t, mut cool_t, mut first_rep) = (None, None, None, None);
        for ev in self.events(id)? {
            if ev.kind != "soak_phase" && ev.kind != "repeat_started" {
                continue;
            }
            match serde_json::from_str::<RunEvent>(&ev.detail_json) {
                Ok(RunEvent::SoakPhase { phase: SoakPhase::IdleBaseline, .. }) => idle_t = idle_t.or(Some(ev.t_ns)),
                Ok(RunEvent::SoakPhase { phase: SoakPhase::Load, .. }) => load_t = load_t.or(Some(ev.t_ns)),
                Ok(RunEvent::SoakPhase { phase: SoakPhase::Cooldown, .. }) => cool_t = cool_t.or(Some(ev.t_ns)),
                Ok(RunEvent::RepeatStarted { .. }) => first_rep = first_rep.or(Some(ev.t_ns)),
                _ => {}
            }
        }
        // RunSummary.wall_ns is taken after the cooldown, so it bounds every sample.
        let run_end = i64::try_from(summary.wall_ns).unwrap_or(i64::MAX).saturating_add(1);

        let windows = match (idle_t, load_t) {
            // A soak run stopped during the idle phase: no load to analyse.
            (Some(_), None) => return Ok(None),
            (_, Some(load)) => ThermalWindows {
                idle: idle_t.map(|i| (i, load)),
                load: (load, cool_t.unwrap_or(run_end)),
                cooldown: cool_t.map(|c| (c, run_end)),
            },
            (None, None) => ThermalWindows { idle: None, load: (first_rep.unwrap_or(0), run_end), cooldown: None },
        };
        if windows.load.1 <= windows.load.0 {
            return Ok(None);
        }

        let mut st = self
            .conn
            .prepare("SELECT t_ns, value FROM telemetry WHERE run_id = ?1 AND channel = ?2 ORDER BY t_ns")?;
        let mut samples = |channel: &str| -> Result<Vec<(i64, f64)>, StoreError> {
            let rows = st.query_map(params![id, channel], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<f64>>(1)?)))?;
            let mut out = Vec::new();
            for r in rows {
                if let (t, Some(v)) = r? {
                    out.push((t, v));
                }
            }
            Ok(out)
        };
        let params_default = ThermalParams::default();
        // The room temperature the user entered; read from the raw JSON so an unparsable spec never fails the scan.
        let ambient_c = serde_json::from_str::<serde_json::Value>(&detail.spec_json)
            .ok()
            .and_then(|v| v.get("ambient_c").and_then(serde_json::Value::as_f64));
        let mut out = Vec::new();
        for (label, temp_channel, power_channel) in subjects {
            let temps = samples(&temp_channel)?;
            let power = match &power_channel {
                Some(p) => samples(p)?,
                None => Vec::new(),
            };
            if let Some(fit) = analyze(&temps, &power, &windows, &params_default).map(|f| f.with_ambient(ambient_c)) {
                out.push(ThermalSubject { label, temp_channel, power_channel, fit });
            }
        }
        Ok((!out.is_empty()).then_some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use analysis::thermal::CooldownFit;

    fn fit() -> ThermalFit {
        ThermalFit {
            baseline_kind: BaselineKind::Idle,
            baseline_temp_c: 40.0,
            baseline_power_w: Some(20.0),
            load_s: 600.0,
            peak_temp_c: 81.2,
            steady_window_s: 120.0,
            steady_temp_c: 80.0,
            steady_power_w: Some(120.0),
            rise_c: 40.0,
            slope_c_per_min: Some(0.05),
            steady: true,
            time_to_steady_s: Some(245.0),
            c_per_w: Some(0.4),
            cooldown: Some(CooldownFit { window_s: 120.0, end_temp_c: 40.5, recovered_s: Some(45.0) }),
            ambient_c: None,
            over_ambient_c: None,
        }
    }

    fn subject(fit: ThermalFit) -> ThermalSubject {
        ThermalSubject {
            label: "CPU package".into(),
            temp_channel: "amd.tctl".into(),
            power_channel: Some("amd.package_power".into()),
            fit,
        }
    }

    #[test]
    fn dur_formats() {
        assert_eq!(dur(45.4), "45 s");
        assert_eq!(dur(119.4), "119 s");
        assert_eq!(dur(120.0), "2m00s");
        assert_eq!(dur(245.0), "4m05s");
    }

    #[test]
    fn summary_line_idle_steady() {
        let s = subject(fit()).summary_line();
        assert_eq!(
            s,
            "Thermal (CPU package, amd.tctl): idle 40.0 °C → steady 80.0 °C (+40.0 °C), peak 81.2 °C; steady after 4m05s; \
             0.400 °C/W at 120 W; cooldown back within 2 °C of idle after 45 s"
        );
    }

    #[test]
    fn summary_line_load_start_not_steady() {
        let mut f = fit();
        f.baseline_kind = BaselineKind::LoadStart;
        f.baseline_power_w = None;
        f.steady = false;
        f.slope_c_per_min = Some(1.5);
        f.time_to_steady_s = None;
        f.c_per_w = None;
        f.cooldown = Some(CooldownFit { window_s: 120.0, end_temp_c: 55.0, recovered_s: None });
        let s = subject(f).summary_line();
        assert!(s.contains("load start 40.0 °C (probably warm) → steady"), "{s}");
        assert!(s.contains("NOT steady (slope +1.50 °C/min over the last 2m00s)"), "{s}");
        assert!(s.ends_with("cooldown ended at 55.0 °C after 2m00s"), "{s}");
        assert!(!s.contains("°C/W"), "{s}");
    }

    #[test]
    fn key_values_rows() {
        let kv = subject(fit()).key_values();
        let get = |k: &str| kv.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str()).unwrap();
        assert_eq!(kv.len(), 9);
        assert_eq!(get("Sensor"), "amd.tctl / amd.package_power");
        assert_eq!(get("Baseline"), "40.0 °C (idle), 20 W");
        assert_eq!(get("Steady"), "80.0 °C, 120 W over the last 2m00s");
        assert_eq!(get("Time to steady"), "4m05s");
        assert_eq!(get("Thermal resistance"), "0.400 °C/W");
        let mut f = fit();
        f.slope_c_per_min = None;
        f.steady = false;
        f.c_per_w = None;
        f.cooldown = None;
        f.time_to_steady_s = None;
        let kv = subject(f).key_values();
        let get = |k: &str| kv.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str()).unwrap();
        assert_eq!(get("Steadiness"), "unknown");
        assert_eq!(get("Thermal resistance"), "-");
        assert_eq!(get("Cooldown"), "-");
    }

    #[test]
    fn plain_channel_name_drops_tags_and_uses_plain_words() {
        assert_eq!(ThermalSubject::plain_channel_name("Tctl"), "CPU temperature");
        assert_eq!(ThermalSubject::plain_channel_name("Package power (SMU)"), "Package power");
        assert_eq!(ThermalSubject::plain_channel_name("PPT limit"), "Power limit");
        let mem = ThermalSubject::plain_channel_name("GPU0 memory-controller utilisation");
        assert_eq!(mem, "GPU0 memory controller usage");
        assert_eq!(ThermalSubject::plain_channel_name("Temperature"), "Temperature");
    }

    #[test]
    fn named_maps_known_ids_and_keeps_unknown_ones() {
        let channels = r#"[
            {"id": "amd.tctl", "name": "Tctl", "unit": "C", "kind": "temperature_c"},
            {"id": "amd.package_power", "name": "Package power (SMU)", "unit": "W", "kind": "power_w"}
        ]"#;
        let s = subject(fit());
        let n = s.named(Some(channels));
        assert_eq!((n.temp_channel.as_str(), n.power_channel.as_deref()), ("CPU temperature", Some("Package power")));
        assert_eq!((n.label.as_str(), &n.fit), ("CPU package", &s.fit));
        assert!(n.key_values().iter().any(|(k, v)| k == "Sensor" && v == "CPU temperature / Package power"));
        assert!(n.summary_line().starts_with("Thermal (CPU package, CPU temperature): "), "{}", n.summary_line());
        // An id the run does not list keeps its raw form; so do missing and unparsable channels.
        let one = r#"[{"id": "amd.tctl", "name": "Tctl", "unit": "C", "kind": "temperature_c"}]"#;
        let n = s.named(Some(one));
        let ids = (n.temp_channel.as_str(), n.power_channel.as_deref());
        assert_eq!(ids, ("CPU temperature", Some("amd.package_power")));
        assert_eq!(s.named(None), s);
        assert_eq!(s.named(Some("not json")), s);
    }

    #[test]
    fn ambient_rows_summary_and_combined_warning() {
        let plain = subject(fit());
        assert!(!plain.summary_line().contains("ambient"));
        assert_eq!(plain.key_values().len(), 9);
        let mut f = fit().with_ambient(Some(22.0));
        let s = subject(f.clone());
        assert!(s.summary_line().contains("0.400 °C/W at 120 W; +58.0 °C over ambient 22.0 °C; cooldown"), "{}", s.summary_line());
        let kv = s.key_values();
        assert_eq!(kv.len(), 10);
        assert_eq!(kv[4], ("Over ambient".to_string(), "+58.0 °C (room 22.0 °C, entered)".to_string()));
        assert_eq!(kv[3].0, "Rise");
        assert_eq!(s.warning(), None);
        // An idle baseline more than 1 °C below the entered room temperature is suspicious; both warnings are joined.
        f = fit().with_ambient(Some(45.0));
        let w = subject(f.clone()).warning().expect("ambient warning");
        assert_eq!(w, "CPU package: idle baseline 40.0 °C is below the entered room temperature 45.0 °C; check the entry.");
        f.steady = false;
        f.slope_c_per_min = Some(1.25);
        f.load_s = 300.0;
        let both = subject(f.clone()).warning().expect("both");
        assert!(both.starts_with("CPU package: temperature still changing") && both.ends_with("check the entry."), "{both}");
        assert!(both.contains("run longer. CPU package: idle baseline"), "{both}");
        // A load-start baseline says nothing about the room.
        f.baseline_kind = BaselineKind::LoadStart;
        assert!(!subject(f).warning().expect("steadiness only").contains("room temperature"));
    }

    #[test]
    fn warning_only_for_long_not_steady_loads() {
        let mut f = fit();
        f.steady = false;
        f.slope_c_per_min = Some(1.25);
        f.load_s = 300.0;
        let w = subject(f.clone()).warning().expect("warning");
        assert_eq!(
            w,
            "CPU package: temperature still changing at the end of the load (+1.25 °C/min); run longer."
        );
        f.load_s = 20.0;
        assert_eq!(subject(f.clone()).warning(), None);
        f.load_s = 300.0;
        f.steady = true;
        assert_eq!(subject(f.clone()).warning(), None);
        f.steady = false;
        f.slope_c_per_min = None;
        assert_eq!(subject(f).warning(), None);
    }
}
