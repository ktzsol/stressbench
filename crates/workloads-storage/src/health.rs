//! NVMe health monitoring for the drive(s) backing the test volume: a baseline at open, throttled per-iteration
//! temperature / error-counter metrics, and a verify check that fails when the media error count rises.
use platform::nvme::NvmeHealth;
use platform::pcie::{PcieLink, gen_of};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};
use workload_api::{Metric, VerifyOutcome};

pub(crate) type QueryFn = Box<dyn FnMut(u32) -> Result<NvmeHealth, String> + Send>;

/// Per disk index: the shared media_errors watermark of every live monitor of this registry and how many live
/// monitors watch that disk. The entry is created by the first registrant with ITS baseline media_errors as the
/// watermark; it is removed when its last monitor drops (so the next run re-baselines).
#[derive(Default)]
pub(crate) struct ReportedEntry {
    pub watermark: u64,
    pub live: u32,
}

/// Registry shared by the monitors of one run so a drive-wide media-error rise is reported once, not once per worker.
pub(crate) type Reported = Arc<Mutex<HashMap<u32, ReportedEntry>>>;

/// The registry every production monitor of this process registers in.
pub(crate) fn process_reported() -> Reported {
    static REPORTED: OnceLock<Reported> = OnceLock::new();
    REPORTED.get_or_init(Reported::default).clone()
}

fn lock_reported(r: &Reported) -> MutexGuard<'_, HashMap<u32, ReportedEntry>> {
    r.lock().unwrap_or_else(|e| e.into_inner())
}

fn register(r: &Reported, drives: &[Monitored]) {
    if drives.is_empty() {
        return;
    }
    let mut map = lock_reported(r);
    for d in drives {
        map.entry(d.index).or_insert(ReportedEntry { watermark: d.baseline.media_errors, live: 0 }).live += 1;
    }
}

fn unregister(r: &Reported, drives: &[Monitored]) {
    if drives.is_empty() {
        return;
    }
    let mut map = lock_reported(r);
    for d in drives {
        if let Some(e) = map.get_mut(&d.index) {
            e.live = e.live.saturating_sub(1);
            if e.live == 0 {
                map.remove(&d.index);
            }
        }
    }
}

/// PCIe link of a drive's controller (PnP): current and device-max generation / width; None = unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct LinkState {
    cur_gen: Option<u32>,
    cur_width: Option<u32>,
    max_gen: Option<u32>,
    max_width: Option<u32>,
}

impl From<PcieLink> for LinkState {
    fn from(l: PcieLink) -> Self {
        LinkState {
            cur_gen: l.cur_speed.and_then(gen_of),
            cur_width: l.cur_width,
            max_gen: l.max_speed.and_then(gen_of),
            max_width: l.max_width,
        }
    }
}

/// Link of the controller with this PCI instance id; None when nothing is known.
pub(crate) type LinkFn = Box<dyn FnMut(&str) -> Option<LinkState> + Send>;

struct Monitored {
    index: u32,
    model: String,
    firmware: String,
    baseline: NvmeHealth,
    /// PCI instance id of the storage controller (never put into describe/metrics).
    controller: Option<String>,
    /// Link as of open.
    link_open: Option<LinkState>,
}

pub(crate) struct HealthMon {
    drives: Vec<Monitored>,
    notes: Vec<String>,
    query: QueryFn,
    link_query: Option<LinkFn>,
    min_interval: Duration,
    last_sample: Option<Instant>,
    cached: Vec<Metric>,
    reported: Reported,
}

impl Drop for HealthMon {
    fn drop(&mut self) {
        unregister(&self.reported, &self.drives);
    }
}

fn metric(name: &str, unit: &str, value: f64) -> Metric {
    Metric { name: name.to_string(), unit: unit.to_string(), value }
}

impl HealthMon {
    pub const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

    /// Production: map volume to disks to NVMe drives; never fails (problems become notes).
    pub fn start(volume_root: &str) -> HealthMon {
        let mut drives = Vec::new();
        let mut links: Vec<(Option<String>, Option<LinkState>)> = Vec::new();
        let mut notes = Vec::new();
        let mut link_fn: LinkFn = Box::new(|id| {
            let l = LinkState::from(platform::pcie::link_for_instance(id).ok()?);
            (l != LinkState::default()).then_some(l)
        });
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
                        Ok(h) => {
                            let controller = platform::pcie::pci_controller_for_disk(i).ok().flatten();
                            let link_open = controller.as_deref().and_then(&mut link_fn);
                            if controller.is_none() || link_open.is_none() {
                                notes.push(format!("PhysicalDrive{i}: PCIe link unavailable"));
                            }
                            links.push((controller, link_open));
                            drives.push((i, info.model, info.firmware, h));
                        }
                        Err(e) => notes.push(format!("PhysicalDrive{i} ({}): health unavailable: {e}", info.model)),
                    }
                }
            }
        }
        let query: QueryFn = Box::new(|i| platform::nvme::query_health(i).map_err(|e| e.to_string()));
        HealthMon::with_drives(drives, notes, query, Self::SAMPLE_INTERVAL)
            .with_links(links, link_fn)
            .with_reported(process_reported())
    }

    /// Move this monitor's registrations to `reported`, the registry shared with the other workers of the run.
    pub(crate) fn with_reported(mut self, reported: Reported) -> Self {
        unregister(&self.reported, &self.drives);
        register(&reported, &self.drives);
        self.reported = reported;
        self
    }

    /// Attach per-drive (controller, link at open) in drive order and the live link query.
    pub(crate) fn with_links(mut self, links: Vec<(Option<String>, Option<LinkState>)>, query: LinkFn) -> Self {
        for (d, (controller, link_open)) in self.drives.iter_mut().zip(links) {
            d.controller = controller;
            d.link_open = link_open;
        }
        self.link_query = Some(query);
        self
    }

    /// Test/inner constructor. `drives` = (disk index, model, firmware, baseline). Registers in a fresh private
    /// registry; `with_reported` moves that to a shared one.
    pub fn with_drives(
        drives: Vec<(u32, String, String, NvmeHealth)>,
        notes: Vec<String>,
        query: QueryFn,
        min_interval: Duration,
    ) -> HealthMon {
        let drives: Vec<Monitored> = drives
            .into_iter()
            .map(|(index, model, firmware, baseline)| Monitored {
                index,
                model,
                firmware,
                baseline,
                controller: None,
                link_open: None,
            })
            .collect();
        let reported = Reported::default();
        register(&reported, &drives);
        HealthMon {
            drives,
            notes,
            query,
            link_query: None,
            min_interval,
            last_sample: None,
            cached: Vec::new(),
            reported,
        }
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
                    "pcie": d.link_open.map(|l| json!({
                        "cur_gen": l.cur_gen,
                        "cur_width": l.cur_width,
                        "max_gen": l.max_gen,
                        "max_width": l.max_width,
                    })),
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
        // Worst link of a spanned volume: the minimum loaded generation / width over the drives that answered.
        let (mut min_gen, mut min_width): (Option<u32>, Option<u32>) = (None, None);
        // Each answering drive's own loaded link (disk, gen, width), for the per-drive extras.
        let mut per_drive: Vec<(u32, Option<u32>, Option<u32>)> = Vec::new();
        if let Some(q) = self.link_query.as_mut() {
            for d in &self.drives {
                let Some(l) = d.controller.as_deref().and_then(&mut *q) else { continue };
                per_drive.push((d.index, l.cur_gen, l.cur_width));
                min_gen = l.cur_gen.map_or(min_gen, |g| Some(min_gen.map_or(g, |m| m.min(g))));
                min_width = l.cur_width.map_or(min_width, |w| Some(min_width.map_or(w, |m| m.min(w))));
            }
        }
        self.cached = if answered {
            let mut v = Vec::new();
            if let Some(t) = temp {
                v.push(metric("result.nvme_temp_c", "C", t));
            }
            v.push(metric("result.nvme_media_errors_delta", "", media as f64));
            v.push(metric("result.nvme_error_log_delta", "", log as f64));
            v.push(metric("result.nvme_critical_warning", "", f64::from(warn)));
            v
        } else {
            Vec::new()
        };
        if let Some(g) = min_gen {
            self.cached.push(metric("pcie_gen", "", f64::from(g)));
        }
        if let Some(w) = min_width {
            self.cached.push(metric("pcie_width", "lanes", f64::from(w)));
        }
        // A spanned volume also gets each drive's own link, so a degraded drive is not hidden behind the minimum.
        // One monitored drive is fully described by pcie_gen / pcie_width.
        if self.drives.len() >= 2 {
            for (disk, cur_gen, cur_width) in per_drive {
                if let Some(g) = cur_gen {
                    self.cached.push(metric(&format!("pcie_gen_d{disk}"), "", f64::from(g)));
                }
                if let Some(w) = cur_width {
                    self.cached.push(metric(&format!("pcie_width_d{disk}"), "lanes", f64::from(w)));
                }
            }
        }
        self.cached.clone()
    }

    /// Fresh query (never throttled): Fail when any drive's media_errors rose above the registry's shared watermark,
    /// which then moves up, so a drive-wide rise is reported once across all monitors of the run.
    pub fn check(&mut self) -> VerifyOutcome {
        let mut errors = 0u64;
        let mut details = Vec::new();
        for d in &self.drives {
            let Ok(h) = (self.query)(d.index) else { continue };
            let mut map = lock_reported(&self.reported);
            let Some(entry) = map.get_mut(&d.index) else { continue };
            if h.media_errors > entry.watermark {
                errors += h.media_errors - entry.watermark;
                details.push(format!(
                    "NVMe media/data integrity errors on PhysicalDrive{} ({}) rose {} -> {}",
                    d.index, d.model, entry.watermark, h.media_errors
                ));
                entry.watermark = h.media_errors;
            }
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
        assert_eq!(val(&m.sample(), "result.nvme_error_log_delta"), Some(4.0));
    }

    #[test]
    fn sample_is_throttled() {
        let (mut m, _, calls) = mon(vec![h(Some(41.5), 0, 0)], Duration::from_secs(3600));
        let a = m.sample();
        assert_eq!(val(&a, "result.nvme_temp_c"), Some(41.5));
        assert_eq!(*calls.lock().unwrap(), 1);
        let b = m.sample();
        assert_eq!(*calls.lock().unwrap(), 1);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(x, y)| x.name == y.name && x.value == y.value));
    }

    #[test]
    fn multi_drive_sampling() {
        let (mut m, shared, _) = mon(vec![h(Some(40.0), 0, 0), h(Some(55.0), 0, 0)], Duration::ZERO);
        assert_eq!(val(&m.sample(), "result.nvme_temp_c"), Some(55.0));
        shared.lock().unwrap()[1] = Err("gone".into());
        assert_eq!(val(&m.sample(), "result.nvme_temp_c"), Some(40.0));
        shared.lock().unwrap()[0] = Err("gone".into());
        assert!(m.sample().is_empty());
    }

    #[test]
    fn check_ignores_query_errors() {
        let (mut m, shared, _) = mon(vec![h(Some(40.0), 0, 0)], Duration::ZERO);
        shared.lock().unwrap()[0] = Err("gone".into());
        assert_eq!(m.check(), VerifyOutcome::Pass);
    }

    fn link(g: u32, w: u32) -> LinkState {
        LinkState { cur_gen: Some(g), cur_width: Some(w), max_gen: Some(4), max_width: Some(4) }
    }

    /// Link fake answering from a queue (None once empty), counting calls.
    fn link_fake(answers: Vec<Option<LinkState>>, calls: &Arc<Mutex<u32>>) -> LinkFn {
        let (c, mut q) = (calls.clone(), answers.into_iter());
        Box::new(move |_| {
            *c.lock().unwrap() += 1;
            q.next().flatten()
        })
    }

    fn two_ctrl() -> Vec<(Option<String>, Option<LinkState>)> {
        vec![(Some("PCI\\A".into()), Some(link(4, 4))), (Some("PCI\\B".into()), None)]
    }

    #[test]
    fn pcie_takes_min_over_drives_and_is_throttled() {
        let (m, _, _) = mon(vec![h(Some(40.0), 0, 0), h(Some(40.0), 0, 0)], Duration::from_secs(3600));
        let lc = Arc::new(Mutex::new(0u32));
        let mut m = m.with_links(two_ctrl(), link_fake(vec![Some(link(4, 4)), Some(link(3, 4))], &lc));
        let a = m.sample();
        assert_eq!(val(&a, "pcie_gen"), Some(3.0));
        assert_eq!(val(&a, "pcie_width"), Some(4.0));
        assert_eq!(a.iter().find(|x| x.name == "pcie_width").unwrap().unit, "lanes");
        assert_eq!(*lc.lock().unwrap(), 2);
        let b = m.sample();
        assert_eq!(*lc.lock().unwrap(), 2);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(x, y)| x.name == y.name && x.value == y.value));
    }

    fn ctrls(n: usize) -> Vec<(Option<String>, Option<LinkState>)> {
        (0..n).map(|i| (Some(format!("PCI\\{i}")), None)).collect()
    }

    #[test]
    fn pcie_per_drive_extras_follow_the_aggregate_and_are_throttled() {
        let (m, _, _) = mon(vec![h(Some(40.0), 0, 0), h(Some(40.0), 0, 0)], Duration::from_secs(3600));
        let lc = Arc::new(Mutex::new(0u32));
        let mut m = m.with_links(ctrls(2), link_fake(vec![Some(link(4, 4)), Some(link(3, 4))], &lc));
        let a = m.sample();
        assert_eq!((val(&a, "pcie_gen"), val(&a, "pcie_width")), (Some(3.0), Some(4.0)));
        assert_eq!((val(&a, "pcie_gen_d0"), val(&a, "pcie_gen_d1")), (Some(4.0), Some(3.0)));
        assert_eq!((val(&a, "pcie_width_d0"), val(&a, "pcie_width_d1")), (Some(4.0), Some(4.0)));
        assert_eq!(a.iter().find(|x| x.name == "pcie_width_d1").unwrap().unit, "lanes");
        let names: Vec<&str> = a.iter().map(|x| x.name.as_str()).collect();
        let pos = |n: &str| names.iter().position(|x| *x == n).unwrap();
        assert!(pos("pcie_width") < pos("pcie_gen_d0") && pos("pcie_gen_d0") < pos("pcie_gen_d1"), "{names:?}");
        let b = m.sample();
        assert_eq!(*lc.lock().unwrap(), 2);
        assert_eq!(a.len(), b.len());
    }

    #[test]
    fn pcie_per_drive_extras_skip_a_drive_whose_query_returned_none() {
        let (m, _, _) = mon(vec![h(Some(40.0), 0, 0), h(Some(40.0), 0, 0)], Duration::ZERO);
        let lc = Arc::new(Mutex::new(0u32));
        let mut m = m.with_links(ctrls(2), link_fake(vec![None, Some(link(3, 2))], &lc));
        let a = m.sample();
        assert_eq!((val(&a, "pcie_gen_d0"), val(&a, "pcie_width_d0")), (None, None));
        assert_eq!((val(&a, "pcie_gen_d1"), val(&a, "pcie_width_d1")), (Some(3.0), Some(2.0)));
        assert_eq!((val(&a, "pcie_gen"), val(&a, "pcie_width")), (Some(3.0), Some(2.0)));
    }

    #[test]
    fn pcie_single_drive_emits_no_per_drive_extras() {
        let (m, _, _) = mon(vec![h(Some(40.0), 0, 0)], Duration::ZERO);
        let lc = Arc::new(Mutex::new(0u32));
        let mut m = m.with_links(ctrls(1), link_fake(vec![Some(link(4, 4))], &lc));
        let a = m.sample();
        assert_eq!(val(&a, "pcie_gen"), Some(4.0));
        assert!(a.iter().all(|x| !x.name.contains("_d0")), "{:?}", a.iter().map(|x| &x.name).collect::<Vec<_>>());
    }

    #[test]
    fn pcie_unknown_leaves_nvme_metrics() {
        let (m, _, _) = mon(vec![h(Some(40.0), 0, 0)], Duration::ZERO);
        let lc = Arc::new(Mutex::new(0u32));
        let mut m = m.with_links(vec![(Some("PCI\\A".into()), None)], link_fake(vec![], &lc));
        let a = m.sample();
        assert_eq!(val(&a, "pcie_gen"), None);
        assert_eq!(val(&a, "pcie_width"), None);
        assert_eq!(val(&a, "result.nvme_temp_c"), Some(40.0));
    }

    #[test]
    fn pcie_emitted_even_when_health_query_fails() {
        let (m, shared, _) = mon(vec![h(Some(40.0), 0, 0)], Duration::ZERO);
        shared.lock().unwrap()[0] = Err("gone".into());
        let lc = Arc::new(Mutex::new(0u32));
        let mut m = m.with_links(vec![(Some("PCI\\A".into()), None)], link_fake(vec![Some(link(2, 1))], &lc));
        let a = m.sample();
        assert_eq!(val(&a, "result.nvme_temp_c"), None);
        assert_eq!(val(&a, "pcie_gen"), Some(2.0));
        assert_eq!(val(&a, "pcie_width"), Some(1.0));
    }

    #[test]
    fn describe_has_pcie_object_or_null() {
        let (m, _, _) = mon(vec![h(None, 0, 0), h(None, 0, 0)], Duration::ZERO);
        let lc = Arc::new(Mutex::new(0u32));
        let m = m.with_links(two_ctrl(), link_fake(vec![], &lc));
        let d = m.describe();
        assert_eq!(d["drives"][0]["pcie"], json!({"cur_gen": 4, "cur_width": 4, "max_gen": 4, "max_width": 4}));
        assert_eq!(d["drives"][1]["pcie"], Value::Null);
        assert!(!d.to_string().contains("PCI\\\\"));
    }

    fn new_registry() -> Reported {
        Reported::default()
    }

    /// A one-drive (disk 0) monitor with `baseline` media errors, registered in `reg`, plus its query answer.
    fn shared_mon(reg: &Reported, baseline: u64) -> (HealthMon, Shared) {
        let (m, shared, _) = mon(vec![h(Some(40.0), baseline, 0)], Duration::ZERO);
        (m.with_reported(reg.clone()), shared)
    }

    fn set_media(shared: &Shared, media: u64) {
        shared.lock().unwrap()[0] = Ok(h(Some(40.0), media, 0));
    }

    fn errors_of(o: VerifyOutcome) -> u64 {
        match o {
            VerifyOutcome::Fail { errors, .. } => errors,
            VerifyOutcome::Pass => 0,
        }
    }

    #[test]
    fn shared_registry_counts_a_rise_once() {
        let reg = new_registry();
        let ((mut a, sa), (mut b, sb)) = (shared_mon(&reg, 5), shared_mon(&reg, 5));
        set_media(&sa, 7);
        set_media(&sb, 7);
        assert!(matches!(a.check(), VerifyOutcome::Fail { errors: 2, .. }));
        assert_eq!(b.check(), VerifyOutcome::Pass);
        set_media(&sa, 8);
        set_media(&sb, 8);
        assert!(matches!(b.check(), VerifyOutcome::Fail { errors: 1, .. }));
        assert_eq!(a.check(), VerifyOutcome::Pass);
    }

    #[test]
    fn staggered_baselines_count_the_rise_once_in_any_order() {
        for b_first in [true, false] {
            let reg = new_registry();
            // A baselines at 5 and registers first; its prefill raises the drive to 6; B baselines at 6.
            let ((mut a, sa), (mut b, sb)) = (shared_mon(&reg, 5), shared_mon(&reg, 6));
            set_media(&sa, 6);
            set_media(&sb, 6);
            let total = if b_first {
                let e = errors_of(b.check());
                e + errors_of(a.check())
            } else {
                let e = errors_of(a.check());
                e + errors_of(b.check())
            };
            assert_eq!(total, 1, "b_first={b_first}");
        }
    }

    #[test]
    fn registry_rebaselines_after_the_last_monitor_drops() {
        let reg = new_registry();
        let ((a, _), (b, _)) = (shared_mon(&reg, 5), shared_mon(&reg, 5));
        assert_eq!(reg.lock().unwrap().get(&0).map(|e| e.live), Some(2));
        drop(a);
        assert_eq!(reg.lock().unwrap().get(&0).map(|e| e.live), Some(1));
        drop(b);
        assert!(reg.lock().unwrap().is_empty());
        let (mut c, sc) = shared_mon(&reg, 2);
        set_media(&sc, 3);
        assert!(matches!(c.check(), VerifyOutcome::Fail { errors: 1, .. }));
    }

    #[test]
    fn with_drives_registers_privately_and_moves_on_with_reported() {
        let (m, _, _) = mon(vec![h(None, 0, 0)], Duration::ZERO);
        let reg = new_registry();
        let m = m.with_reported(reg.clone());
        assert_eq!(reg.lock().unwrap().get(&0).map(|e| e.live), Some(1));
        drop(m);
        assert!(reg.lock().unwrap().is_empty());
        let (m, _, _) = mon(vec![], Duration::ZERO);
        let m = m.with_reported(reg.clone());
        assert!(reg.lock().unwrap().is_empty());
        drop(m);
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
