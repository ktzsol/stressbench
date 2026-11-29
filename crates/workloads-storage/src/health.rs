//! NVMe health monitoring for the drive(s) backing the test volume: a baseline at open, throttled per-iteration
//! temperature / error-counter metrics, and a verify check that fails when the media error count rises.
use platform::nvme::NvmeHealth;
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{Metric, VerifyOutcome};

pub(crate) type QueryFn = Box<dyn FnMut(u32) -> Result<NvmeHealth, String> + Send>;

struct Monitored {
    index: u32,
    model: String,
    firmware: String,
    baseline: NvmeHealth,
    /// media_errors as of the last verify (starts at the baseline).
    checked_media_errors: u64,
}

pub(crate) struct HealthMon {
    drives: Vec<Monitored>,
    notes: Vec<String>,
    query: QueryFn,
    min_interval: Duration,
    last_sample: Option<Instant>,
    cached: Vec<Metric>,
}

fn metric(name: &str, unit: &str, value: f64) -> Metric {
    Metric { name: name.to_string(), unit: unit.to_string(), value }
}

impl HealthMon {
    pub const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

    /// Production: map volume to disks to NVMe drives; never fails (problems become notes).
    pub fn start(volume_root: &str) -> HealthMon {
        let mut drives = Vec::new();
        let mut notes = Vec::new();
        match platform::nvme::disks_for_volume(volume_root) {
            Err(e) => notes.push(format!("volume to disk mapping failed: {e}")),
            Ok(disks) => {
                for i in disks {
                    let info = match platform::nvme::drive_info(i) {
                        Ok(info) => info,
                        Err(e) => {
                            notes.push(format!("PhysicalDrive{i}: {e}"));
                            continue;
                        }
                    };
                    if !info.is_nvme() {
                        notes.push(format!("PhysicalDrive{i}: not NVMe (bus type {}), not monitored", info.bus_type));
                        continue;
                    }
                    match platform::nvme::query_health(i) {
                        Ok(h) => drives.push((i, info.model, info.firmware, h)),
                        Err(e) => notes.push(format!("PhysicalDrive{i} ({}): health unavailable: {e}", info.model)),
                    }
                }
            }
        }
        let query: QueryFn = Box::new(|i| platform::nvme::query_health(i).map_err(|e| e.to_string()));
        HealthMon::with_drives(drives, notes, query, Self::SAMPLE_INTERVAL)
    }

    /// Test/inner constructor. `drives` = (disk index, model, firmware, baseline).
    pub fn with_drives(
        drives: Vec<(u32, String, String, NvmeHealth)>,
        notes: Vec<String>,
        query: QueryFn,
        min_interval: Duration,
    ) -> HealthMon {
        let drives = drives
            .into_iter()
            .map(|(index, model, firmware, baseline)| Monitored {
                index,
                model,
                firmware,
                checked_media_errors: baseline.media_errors,
                baseline,
            })
            .collect();
        HealthMon { drives, notes, query, min_interval, last_sample: None, cached: Vec::new() }
    }

    /// describe() fragment (baseline only).
    pub fn describe(&self) -> Value {
        let drives: Vec<Value> = self
            .drives
            .iter()
            .map(|d| {
                json!({
                    "disk": d.index,
                    "model": d.model,
                    "firmware": d.firmware,
                    "temp_c": d.baseline.composite_temp_c,
                    "percentage_used": d.baseline.percentage_used,
                    "available_spare_pct": d.baseline.available_spare_pct,
                    "critical_warning": d.baseline.critical_warning,
                    "media_errors": d.baseline.media_errors,
                    "error_log_entries": d.baseline.error_log_entries,
                    "power_on_hours": d.baseline.power_on_hours,
                })
            })
            .collect();
        json!({ "drives": drives, "notes": self.notes })
    }

    /// Per-iteration metrics (throttled; may be empty).
    pub fn sample(&mut self) -> Vec<Metric> {
        if self.drives.is_empty() {
            return Vec::new();
        }
        if let Some(t) = self.last_sample
            && t.elapsed() < self.min_interval
        {
            return self.cached.clone();
        }
        self.last_sample = Some(Instant::now());
        let mut temp: Option<f64> = None;
        let (mut media, mut log, mut warn) = (0u64, 0u64, 0u8);
        let mut answered = false;
        for d in &self.drives {
            let Ok(h) = (self.query)(d.index) else { continue };
            answered = true;
            if let Some(t) = h.composite_temp_c {
                temp = Some(temp.map_or(t, |m| m.max(t)));
            }
            media += h.media_errors.saturating_sub(d.baseline.media_errors);
            log += h.error_log_entries.saturating_sub(d.baseline.error_log_entries);
            warn |= h.critical_warning;
        }
        self.cached = if answered {
            let mut v = Vec::new();
            if let Some(t) = temp {
                v.push(metric("nvme_temp_c", "C", t));
            }
            v.push(metric("nvme_media_errors_delta", "", media as f64));
            v.push(metric("nvme_error_log_delta", "", log as f64));
            v.push(metric("nvme_critical_warning", "", f64::from(warn)));
            v
        } else {
            Vec::new()
        };
        self.cached.clone()
    }

    /// Fresh query (never throttled): Fail when any drive's media_errors rose since the last check; then resets.
    pub fn check(&mut self) -> VerifyOutcome {
        let mut errors = 0u64;
        let mut details = Vec::new();
        for d in &mut self.drives {
            let Ok(h) = (self.query)(d.index) else { continue };
            if h.media_errors > d.checked_media_errors {
                errors += h.media_errors - d.checked_media_errors;
                details.push(format!(
                    "NVMe media/data integrity errors on PhysicalDrive{} ({}) rose {} -> {}",
                    d.index, d.model, d.checked_media_errors, h.media_errors
                ));
            }
            d.checked_media_errors = h.media_errors;
        }
        if errors > 0 { VerifyOutcome::Fail { errors, detail: details.join("; ") } } else { VerifyOutcome::Pass }
    }
}

/// Combine the data-integrity outcome with the hardware health outcome.
pub(crate) fn merge(a: VerifyOutcome, b: VerifyOutcome) -> VerifyOutcome {
    match (a, b) {
        (VerifyOutcome::Pass, o) | (o, VerifyOutcome::Pass) => o,
        (VerifyOutcome::Fail { errors: ea, detail: da }, VerifyOutcome::Fail { errors: eb, detail: db }) => {
            VerifyOutcome::Fail { errors: ea.saturating_add(eb), detail: format!("{da}; {db}") }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn h(temp: Option<f64>, media: u64, log: u64) -> NvmeHealth {
        NvmeHealth {
            critical_warning: 0,
            composite_temp_c: temp,
            available_spare_pct: 100,
            available_spare_threshold_pct: 10,
            percentage_used: 1,
            data_units_read: 0,
            data_units_written: 0,
            host_read_commands: 0,
            host_write_commands: 0,
            controller_busy_minutes: 0,
            power_cycles: 0,
            power_on_hours: 10,
            unsafe_shutdowns: 0,
            media_errors: media,
            error_log_entries: log,
            warning_temp_minutes: 0,
            critical_temp_minutes: 0,
            sensor_temps_c: [None; 8],
        }
    }

    type Shared = Arc<Mutex<Vec<Result<NvmeHealth, String>>>>;

    /// Query fake: answers from `shared[index]`, counting calls.
    fn fake(shared: &Shared, calls: &Arc<Mutex<u32>>) -> QueryFn {
        let (s, c) = (shared.clone(), calls.clone());
        Box::new(move |i| {
            *c.lock().unwrap() += 1;
            s.lock().unwrap()[i as usize].clone()
        })
    }

    fn mon(baselines: Vec<NvmeHealth>, interval: Duration) -> (HealthMon, Shared, Arc<Mutex<u32>>) {
        let shared: Shared = Arc::new(Mutex::new(baselines.iter().cloned().map(Ok).collect()));
        let calls = Arc::new(Mutex::new(0));
        let drives =
            baselines.into_iter().enumerate().map(|(i, b)| (i as u32, format!("M{i}"), "fw".to_string(), b)).collect();
        (HealthMon::with_drives(drives, vec![], fake(&shared, &calls), interval), shared, calls)
    }

    fn val(v: &[Metric], name: &str) -> Option<f64> {
        v.iter().find(|m| m.name == name).map(|m| m.value)
    }

    #[test]
    fn no_drives() {
        let calls = Arc::new(Mutex::new(0u32));
        let c = calls.clone();
        let mut m = HealthMon::with_drives(
            vec![],
            vec!["note".into()],
            Box::new(move |_| {
                *c.lock().unwrap() += 1;
                Err("x".into())
            }),
            Duration::ZERO,
        );
        assert!(m.sample().is_empty());
        assert_eq!(m.check(), VerifyOutcome::Pass);
        assert_eq!(*calls.lock().unwrap(), 0);
        let d = m.describe();
        assert_eq!(d["drives"], json!([]));
        assert_eq!(d["notes"], json!(["note"]));
    }

    #[test]
    fn media_errors_fail_and_reset() {
        let (mut m, shared, _) = mon(vec![h(None, 0, 0), h(Some(40.0), 5, 0)], Duration::ZERO);
        shared.lock().unwrap()[1] = Ok(h(Some(40.0), 7, 0));
        match m.check() {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 2);
                assert!(detail.contains("PhysicalDrive1"), "{detail}");
                assert!(detail.contains("5 -> 7"), "{detail}");
            }
            o => panic!("{o:?}"),
        }
        assert_eq!(m.check(), VerifyOutcome::Pass);
        shared.lock().unwrap()[1] = Ok(h(Some(40.0), 8, 0));
        assert!(matches!(m.check(), VerifyOutcome::Fail { errors: 1, .. }));
    }

    #[test]
    fn error_log_is_metric_only() {
        let (mut m, shared, _) = mon(vec![h(Some(30.0), 0, 0)], Duration::ZERO);
        shared.lock().unwrap()[0] = Ok(h(Some(30.0), 0, 4));
        assert_eq!(m.check(), VerifyOutcome::Pass);
        assert_eq!(val(&m.sample(), "nvme_error_log_delta"), Some(4.0));
    }

    #[test]
    fn sample_is_throttled() {
        let (mut m, _, calls) = mon(vec![h(Some(41.5), 0, 0)], Duration::from_secs(3600));
        let a = m.sample();
        assert_eq!(val(&a, "nvme_temp_c"), Some(41.5));
        assert_eq!(*calls.lock().unwrap(), 1);
        let b = m.sample();
        assert_eq!(*calls.lock().unwrap(), 1);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(x, y)| x.name == y.name && x.value == y.value));
    }

    #[test]
    fn multi_drive_sampling() {
        let (mut m, shared, _) = mon(vec![h(Some(40.0), 0, 0), h(Some(55.0), 0, 0)], Duration::ZERO);
        assert_eq!(val(&m.sample(), "nvme_temp_c"), Some(55.0));
        shared.lock().unwrap()[1] = Err("gone".into());
        assert_eq!(val(&m.sample(), "nvme_temp_c"), Some(40.0));
        shared.lock().unwrap()[0] = Err("gone".into());
        assert!(m.sample().is_empty());
    }

    #[test]
    fn check_ignores_query_errors() {
        let (mut m, shared, _) = mon(vec![h(Some(40.0), 0, 0)], Duration::ZERO);
        shared.lock().unwrap()[0] = Err("gone".into());
        assert_eq!(m.check(), VerifyOutcome::Pass);
    }

    #[test]
    fn merge_cases() {
        let f = |e: u64, d: &str| VerifyOutcome::Fail { errors: e, detail: d.into() };
        assert_eq!(merge(VerifyOutcome::Pass, VerifyOutcome::Pass), VerifyOutcome::Pass);
        assert_eq!(merge(f(1, "a"), VerifyOutcome::Pass), f(1, "a"));
        assert_eq!(merge(VerifyOutcome::Pass, f(2, "b")), f(2, "b"));
        assert_eq!(merge(f(1, "a"), f(2, "b")), f(3, "a; b"));
    }
}
