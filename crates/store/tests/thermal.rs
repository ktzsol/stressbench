//! Thermal analysis: windows from the soak / repeat markers, subjects by workload, persisted == scanned.
use engine::{RunEvent, RunSpec, RunStatus, RunSummary, Soak, SoakPhase};
use serde_json::{Value, json};
use std::path::PathBuf;
use store::Store;
use telemetry::{ChannelDesc, ChannelKind, Reading};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

const S: u64 = 1_000_000_000;

fn descriptor(id: &str) -> Descriptor {
    Descriptor {
        id: id.into(),
        version: "1".into(),
        class: WorkloadClass::Cpu,
        name: "mock".into(),
        description: "mock".into(),
        stresses: Vec::new(),
        params_schema: json!({"type": "object"}),
        default_params: json!({}),
        ops_unit: "ops".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

fn chan(id: &str, kind: ChannelKind) -> ChannelDesc {
    ChannelDesc { id: id.into(), name: id.into(), unit: "x".into(), kind }
}

fn cpu_channels() -> Vec<ChannelDesc> {
    vec![
        chan("synthetic.package_temp", ChannelKind::TemperatureC),
        chan("synthetic.package_power", ChannelKind::PowerW),
    ]
}

/// One telemetry tick at `t_s` seconds with CPU package temperature and power.
fn tick(t_s: u64, temp: f64, power: f64) -> RunEvent {
    RunEvent::Telemetry {
        t_ns: t_s * S,
        readings: vec![
            Reading { channel: "synthetic.package_temp".into(), value: temp },
            Reading { channel: "synthetic.package_power".into(), value: power },
        ],
    }
}

fn phase(t_s: u64, phase: SoakPhase) -> RunEvent {
    RunEvent::SoakPhase { t_ns: t_s * S, phase, planned_ms: 0 }
}

/// Idle 0..60 s @ 40 °C / 20 W, load 60..660 s rising to 80 °C / 120 W, cooldown 660..780 s decaying to 40 °C.
fn soak_events() -> Vec<RunEvent> {
    let mut ev = vec![phase(0, SoakPhase::IdleBaseline)];
    ev.extend((0..60).map(|t| tick(t, 40.0, 20.0)));
    ev.push(phase(60, SoakPhase::Load));
    ev.push(RunEvent::RepeatStarted { repeat: 0, t_ns: 60 * S });
    ev.extend((60..660).map(|t| tick(t, 80.0 - 40.0 * (-((t - 60) as f64) / 60.0).exp(), 120.0)));
    ev.push(phase(660, SoakPhase::Cooldown));
    ev.extend((660..780).map(|t| tick(t, 40.0 + 40.0 * (-((t - 660) as f64) / 15.0).exp(), 20.0)));
    ev
}

/// A plain run: repeat 0 starts at 5 s, load samples rise 50 -> 70 °C.
fn plain_events() -> Vec<RunEvent> {
    let mut ev: Vec<RunEvent> = (0..5).map(|t| tick(t, 30.0, 10.0)).collect();
    ev.push(RunEvent::RepeatStarted { repeat: 0, t_ns: 5 * S });
    ev.extend((5..305).map(|t| tick(t, 50.0 + 20.0 * (1.0 - (-((t - 5) as f64) / 40.0).exp()), 90.0)));
    ev
}

fn started(workload_id: &str, channels: Vec<ChannelDesc>, soak: bool) -> RunEvent {
    started_with(workload_id, channels, soak, None)
}

/// Like [`started`], with the room temperature the user entered (`ambient_c`).
fn started_with(workload_id: &str, channels: Vec<ChannelDesc>, soak: bool, ambient_c: Option<f64>) -> RunEvent {
    let mut spec = RunSpec::new(workload_id, Mode::Bench);
    spec.label = Some("th".into());
    spec.ambient_c = ambient_c;
    if soak {
        spec.soak = Some(Soak { idle_before_ms: 60_000, cooldown_ms: 120_000 });
    }
    RunEvent::Started {
        run_id: uuid::Uuid::new_v4(),
        started_at: chrono::Utc::now(),
        spec,
        descriptor: descriptor(workload_id),
        resolved_params: json!({}),
        threads: 1,
        channels,
        system: engine::SystemInfo::default(),
        affinity: Vec::new(),
        cycle: Vec::new(),
    }
}

fn finished(wall_s: u64) -> RunEvent {
    RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: wall_s * S,
        iterations: 1,
        errors: 0,
        repeats: Vec::new(),
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    })
}

/// A temp-file store plus a raw second connection to tamper with rows.
struct Db {
    path: PathBuf,
    store: Store,
}

impl Db {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("stressbench-thermal-{}.db", uuid::Uuid::new_v4()));
        let store = Store::open(&path).unwrap();
        Db { path, store }
    }

    fn raw(&self) -> rusqlite::Connection {
        rusqlite::Connection::open(&self.path).unwrap()
    }

    fn set_derived(&self, id: i64, json: Option<&str>) {
        self.raw().execute("UPDATE runs SET derived_json = ?1 WHERE id = ?2", rusqlite::params![json, id]).unwrap();
    }

    fn derived(&self, id: i64) -> Option<String> {
        self.store.get_run(id).unwrap().derived_json
    }

    fn derived_value(&self, id: i64) -> Value {
        serde_json::from_str(&self.derived(id).expect("derived_json")).unwrap()
    }

    fn record(&mut self, started: RunEvent, events: Vec<RunEvent>, wall_s: u64) -> i64 {
        let mut rec = self.store.recorder();
        let id = rec.record(&started).expect("started").expect("id");
        for ev in &events {
            rec.record(ev).expect("event");
        }
        rec.record(&finished(wall_s)).expect("finished");
        rec.finish().expect("finish");
        id
    }
}

impl Drop for Db {
    fn drop(&mut self) {
        for suffix in ["", "-wal", "-shm"] {
            let mut p = self.path.clone().into_os_string();
            p.push(suffix);
            let _ = std::fs::remove_file(p);
        }
    }
}

#[test]
fn soak_run_has_idle_baseline_resistance_and_cooldown() {
    let mut db = Db::new();
    let id = db.record(started("cpu.mock", cpu_channels(), true), soak_events(), 780);
    let ts = db.store.thermal(id).unwrap().expect("thermal");
    assert_eq!(ts.len(), 1);
    let t = &ts[0];
    assert_eq!(t.label, "CPU package");
    assert_eq!(t.temp_channel, "synthetic.package_temp");
    assert_eq!(t.power_channel.as_deref(), Some("synthetic.package_power"));
    assert_eq!(t.fit.baseline_kind, analysis::thermal::BaselineKind::Idle);
    assert!((t.fit.baseline_temp_c - 40.0).abs() < 1e-9);
    assert!((t.fit.steady_temp_c - 80.0).abs() < 0.5, "{:?}", t.fit);
    assert!(t.fit.steady, "{:?}", t.fit);
    assert!(t.fit.c_per_w.is_some_and(|c| (c - 0.4).abs() < 0.02), "{:?}", t.fit);
    assert!(t.fit.cooldown.as_ref().is_some_and(|c| c.recovered_s.is_some()), "{:?}", t.fit);

    // Persisted at the current version and equal to a fresh scan.
    let d = db.derived_value(id);
    assert_eq!(d["v"], json!(6));
    assert!(d.get("thermal").is_some());
    db.set_derived(id, None);
    assert!(db.derived(id).is_none());
    assert_eq!(db.store.thermal(id).unwrap().expect("scanned"), ts);
}

#[test]
fn plain_run_falls_back_to_load_start() {
    let mut db = Db::new();
    let id = db.record(started("cpu.mock", cpu_channels(), false), plain_events(), 305);
    let ts = db.store.thermal(id).unwrap().expect("thermal");
    let f = &ts[0].fit;
    assert_eq!(f.baseline_kind, analysis::thermal::BaselineKind::LoadStart);
    // The pre-repeat samples at 30 °C are not part of the load.
    assert!(f.baseline_temp_c > 49.0, "{f:?}");
    assert!(f.c_per_w.is_none() && f.cooldown.is_none(), "{f:?}");
}

#[test]
fn memory_runs_have_no_thermal_subject() {
    let mut db = Db::new();
    let id = db.record(started("mem.mock", cpu_channels(), false), plain_events(), 305);
    assert_eq!(db.store.thermal(id).unwrap(), None);
    assert!(db.derived_value(id).get("thermal").is_none());
}

#[test]
fn gpu_run_uses_the_stressed_gpu_temp_and_power_channels() {
    let mut db = Db::new();
    let tele = |i: u32, pci: &str| telemetry::TelemetryDevice {
        provider: "nvml".into(),
        channel_prefix: format!("nvml.gpu{i}_"),
        name: "RTX".into(),
        pci_bus_id: Some(pci.into()),
        ..Default::default()
    };
    let channels = vec![
        chan("nvml.gpu0_temp", ChannelKind::TemperatureC),
        chan("nvml.gpu1_temp", ChannelKind::TemperatureC),
        chan("nvml.gpu1_power", ChannelKind::PowerW),
        chan("nvml.gpu1_power_limit", ChannelKind::PowerW),
    ];
    let mut ev = vec![
        RunEvent::TelemetryDevices { t_ns: 0, devices: vec![tele(0, "00000000:01:00.0"), tele(1, "00000000:0A:00.0")] },
        RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:0A:00.0", "luid": null}),
        },
        RunEvent::RepeatStarted { repeat: 0, t_ns: 0 },
    ];
    ev.extend((0..300u64).map(|t| RunEvent::Telemetry {
        t_ns: t * S,
        readings: vec![
            Reading { channel: "nvml.gpu0_temp".into(), value: 33.0 },
            Reading { channel: "nvml.gpu1_temp".into(), value: 60.0 + (t.min(100) as f64) / 5.0 },
            Reading { channel: "nvml.gpu1_power".into(), value: 200.0 },
            Reading { channel: "nvml.gpu1_power_limit".into(), value: 300.0 },
        ],
    }));
    let id = db.record(started("gpu.fp32", channels, false), ev, 300);
    let ts = db.store.thermal(id).unwrap().expect("thermal");
    assert_eq!(ts.len(), 1);
    assert_eq!(ts[0].label, "GPU RTX");
    assert_eq!(ts[0].temp_channel, "nvml.gpu1_temp");
    assert_eq!(ts[0].power_channel.as_deref(), Some("nvml.gpu1_power"));
    assert!((ts[0].fit.steady_temp_c - 80.0).abs() < 1e-9, "{:?}", ts[0].fit);
    assert_eq!(ts[0].fit.steady_power_w, Some(200.0));
}

#[test]
fn old_version_derived_json_is_rescanned() {
    let mut db = Db::new();
    let id = db.record(started("cpu.mock", cpu_channels(), true), soak_events(), 780);
    let want = db.store.thermal(id).unwrap().expect("thermal");
    db.set_derived(id, Some(r#"{"v":4,"repeat_clocks":[],"core_map":null,"roles":null,"role_clocks":null}"#));
    assert_eq!(db.store.thermal(id).unwrap().expect("rescanned"), want);
}

#[test]
fn soak_stopped_during_idle_has_no_thermal() {
    let mut db = Db::new();
    let mut ev = vec![phase(0, SoakPhase::IdleBaseline)];
    ev.extend((0..30).map(|t| tick(t, 40.0, 20.0)));
    let id = db.record(started("cpu.mock", cpu_channels(), true), ev, 30);
    assert_eq!(db.store.thermal(id).unwrap(), None);
    db.set_derived(id, None);
    assert_eq!(db.store.thermal(id).unwrap(), None);
}

/// Soak events with the load settling towards `steady_c`, `load_s` seconds of load and a cooldown back to 40 °C.
fn soak_events_at(steady_c: f64, load_s: u64) -> Vec<RunEvent> {
    let end = 60 + load_s;
    let mut ev = vec![phase(0, SoakPhase::IdleBaseline)];
    ev.extend((0..60).map(|t| tick(t, 40.0, 20.0)));
    ev.push(phase(60, SoakPhase::Load));
    ev.push(RunEvent::RepeatStarted { repeat: 0, t_ns: 60 * S });
    ev.extend((60..end).map(|t| tick(t, steady_c - (steady_c - 40.0) * (-((t - 60) as f64) / 60.0).exp(), 120.0)));
    ev.push(phase(end, SoakPhase::Cooldown));
    ev.extend((end..end + 120).map(|t| tick(t, 40.0 + (steady_c - 40.0) * (-((t - end) as f64) / 15.0).exp(), 20.0)));
    ev
}

fn started_labeled(label: &str, soak: bool) -> RunEvent {
    started_labeled_ambient(label, soak, None)
}

fn started_labeled_ambient(label: &str, soak: bool, ambient_c: Option<f64>) -> RunEvent {
    let RunEvent::Started { run_id, started_at, mut spec, descriptor, resolved_params, threads, channels, system, affinity, cycle } =
        started_with("cpu.mock", cpu_channels(), soak, ambient_c)
    else {
        unreachable!()
    };
    spec.label = Some(label.into());
    RunEvent::Started { run_id, started_at, spec, descriptor, resolved_params, threads, channels, system, affinity, cycle }
}

fn compare_labels(db: &Db, labels: &[&str]) -> store::compare::CompareReport {
    let req = store::compare::CompareRequest {
        labels: labels.iter().map(|l| l.to_string()).collect(),
        workload_id: Some("cpu.mock".into()),
        ..Default::default()
    };
    db.store.compare(&req).unwrap_or_else(|e| panic!("{:?}", e.error))
}

#[test]
fn compare_thermal_rows_with_delta_vs_baseline() {
    let mut db = Db::new();
    db.record(started_labeled("a", true), soak_events_at(70.0, 600), 780);
    db.record(started_labeled("b", true), soak_events_at(80.0, 600), 780);
    let r = compare_labels(&db, &["a", "b"]);
    assert_eq!(r.thermal.len(), 2, "{:?}", r.thermal);
    assert_eq!((r.thermal[0].group, r.thermal[1].group), (0, 1));
    assert!(r.thermal.iter().all(|t| t.subject.label == "CPU package"));
    assert!(r.thermal[0].vs_baseline_pct.is_none());
    let pct = r.thermal[1].vs_baseline_pct.expect("delta");
    assert!((pct - 33.3).abs() < 1.0, "{pct}");
}

#[test]
fn compare_plain_runs_have_no_thermal_rows() {
    let mut db = Db::new();
    let a = db.record(started_labeled("a", false), plain_events(), 305);
    let b = db.record(started_labeled("b", false), plain_events(), 305);
    for id in [a, b] {
        assert!(db.store.thermal(id).unwrap().is_some_and(|t| !t.is_empty()), "plain run has a LoadStart fit");
    }
    assert!(compare_labels(&db, &["a", "b"]).thermal.is_empty());
}

#[test]
fn compare_not_steady_row_has_no_delta() {
    let mut db = Db::new();
    db.record(started_labeled("a", true), soak_events_at(70.0, 600), 780);
    db.record(started_labeled("b", true), soak_events_at(80.0, 90), 270);
    let r = compare_labels(&db, &["a", "b"]);
    let b = r.thermal.iter().find(|t| t.group == 1).expect("row for b");
    assert!(!b.subject.fit.steady, "{:?}", b.subject.fit);
    assert!(b.vs_baseline_pct.is_none());
}

fn soak_with_ambient(db: &mut Db, ambient_c: Option<f64>) -> i64 {
    db.record(started_with("cpu.mock", cpu_channels(), true, ambient_c), soak_events(), 780)
}

#[test]
fn thermal_ambient_adds_over_ambient_and_survives_persistence() {
    let mut db = Db::new();
    let id = soak_with_ambient(&mut db, Some(22.0));
    let ts = db.store.thermal(id).unwrap().expect("thermal");
    let f = &ts[0].fit;
    assert_eq!(f.ambient_c, Some(22.0));
    assert!(f.over_ambient_c.is_some_and(|d| (d - (f.steady_temp_c - 22.0)).abs() < 1e-9), "{f:?}");
    assert!(ts[0].summary_line().contains("over ambient 22.0 °C"), "{}", ts[0].summary_line());
    assert!(ts[0].key_values().iter().any(|(k, v)| k == "Over ambient" && v.ends_with("(room 22.0 °C, entered)")));
    assert_eq!(ts[0].warning(), None);

    // The v6 payload written at finish carries the new keys; a fresh scan gives the same subjects.
    let d = db.derived_value(id);
    assert_eq!(d["v"], json!(6));
    assert_eq!(d["thermal"][0]["fit"]["ambient_c"], json!(22.0));
    assert!(d["thermal"][0]["fit"]["over_ambient_c"].is_number());
    db.set_derived(id, None);
    assert_eq!(db.store.thermal(id).unwrap().expect("scanned"), ts);
}

#[test]
fn thermal_without_ambient_has_no_over_ambient() {
    let mut db = Db::new();
    let id = soak_with_ambient(&mut db, None);
    let ts = db.store.thermal(id).unwrap().expect("thermal");
    assert!(ts[0].fit.ambient_c.is_none() && ts[0].fit.over_ambient_c.is_none(), "{:?}", ts[0].fit);
    assert!(!ts[0].summary_line().contains("over ambient"));
    assert!(ts[0].key_values().iter().all(|(k, _)| k != "Over ambient"));
    let d = db.derived_value(id);
    assert!(d["thermal"][0]["fit"].get("ambient_c").is_none() && d["thermal"][0]["fit"].get("over_ambient_c").is_none());
}

#[test]
fn thermal_ambient_above_the_idle_baseline_warns() {
    let mut db = Db::new();
    // Idle baseline is 40 °C: a 45 °C room is implausible, 41 °C is within the 1 °C tolerance.
    let warns = soak_with_ambient(&mut db, Some(45.0));
    let w = db.store.thermal(warns).unwrap().expect("thermal")[0].warning().expect("warning");
    assert!(w.contains("below the entered room temperature"), "{w}");
    assert!(w.contains("40.0 °C") && w.contains("45.0 °C"), "{w}");
    let quiet = soak_with_ambient(&mut db, Some(41.0));
    assert_eq!(db.store.thermal(quiet).unwrap().expect("thermal")[0].warning(), None);
}

#[test]
fn compare_ambient_does_not_split_groups() {
    let mut db = Db::new();
    db.record(started_labeled_ambient("a", true, Some(20.0)), soak_events_at(70.0, 600), 780);
    db.record(started_labeled_ambient("a", true, Some(28.0)), soak_events_at(70.0, 600), 780);
    let r = compare_labels(&db, &["a"]);
    assert_eq!(r.groups.len(), 1, "{:?}", r.groups);
    assert!(r.mixed.is_none(), "{:?}", r.mixed);
    assert!(r.thermal.len() == 2 && r.thermal.iter().all(|t| t.group == 0), "{:?}", r.thermal);
    let amb: Vec<Option<f64>> = r.thermal.iter().map(|t| t.subject.fit.ambient_c).collect();
    assert!(amb.contains(&Some(20.0)) && amb.contains(&Some(28.0)), "{amb:?}");
}
