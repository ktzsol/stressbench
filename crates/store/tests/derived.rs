//! `runs.derived_json`: persisted per-run analysis results (repeat clocks, core map) and their fallbacks.
use engine::{IterationRecord, LogicalProcessor, Pinning, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use store::{BundleOptions, CoreMap, NoClockReason, RunPoints, Store};
use telemetry::Reading;
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

const MS: u64 = 1_000_000;

fn descriptor() -> Descriptor {
    Descriptor {
        id: "cpu.mock".into(),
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

/// Core 0 = LPs 0,1; core 1 = LPs 2,3; core 2 = LPs 4,5.
fn system() -> engine::SystemInfo {
    let core = |id: u32, a: u8| json!({"id": id, "lps": [{"group": 0, "number": a}, {"group": 0, "number": a + 1}]});
    serde_json::from_value(json!({"topology": {"cores": [core(0, 0), core(1, 2), core(2, 4)]}})).expect("system")
}

fn lp(n: u8) -> Option<LogicalProcessor> {
    Some(LogicalProcessor { group: 0, number: n })
}

/// 10 ms iterations of one worker from `from_ms` to `to_ms`.
fn its(repeat: u32, worker: u32, from_ms: u64, to_ms: u64, lp: Option<LogicalProcessor>) -> Vec<RunEvent> {
    (from_ms..to_ms)
        .step_by(10)
        .map(|t| {
            RunEvent::Iteration(IterationRecord {
                repeat,
                worker,
                index: t / 10,
                t_start_ns: t * MS,
                duration_ns: 10 * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp,
            })
        })
        .collect()
}

/// Telemetry every 100 ms from 0 to `to_ms` inclusive with the given constant channel values.
fn ticks(to_ms: u64, chans: &[(&str, f64)]) -> Vec<RunEvent> {
    (0..=to_ms / 100)
        .map(|k| RunEvent::Telemetry {
            t_ns: k * 100 * MS,
            readings: chans.iter().map(|(c, v)| Reading { channel: (*c).into(), value: *v }).collect(),
        })
        .collect()
}

fn started(workload_id: &str, system: engine::SystemInfo) -> RunEvent {
    let mut spec = RunSpec::new(workload_id, Mode::Bench);
    spec.label = Some("d".into());
    spec.pinning = Pinning::CoreCycle;
    RunEvent::Started {
        run_id: uuid::Uuid::new_v4(),
        started_at: chrono::Utc::now(),
        spec,
        descriptor: Descriptor { id: workload_id.into(), ..descriptor() },
        resolved_params: json!({}),
        threads: 2,
        channels: Vec::new(),
        system,
        affinity: Vec::new(),
        cycle: Vec::new(),
    }
}

fn finished(ops: &[f64]) -> RunEvent {
    let repeats = ops
        .iter()
        .enumerate()
        .map(|(i, o)| RepeatSummary {
            repeat: i as u32,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: *o,
            iterations: 1,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        })
        .collect();
    RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 1,
        iterations: 1,
        errors: 0,
        repeats,
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    })
}

fn record(store: &mut Store, system: engine::SystemInfo, events: Vec<RunEvent>, ops: &[f64]) -> i64 {
    record_as(store, "cpu.mock", system, events, ops)
}

fn record_as(store: &mut Store, workload_id: &str, system: engine::SystemInfo, events: Vec<RunEvent>, ops: &[f64]) -> i64 {
    let mut rec = store.recorder();
    let id = rec.record(&started(workload_id, system)).expect("started").expect("id");
    for ev in &events {
        rec.record(ev).expect("event");
    }
    rec.record(&finished(ops)).expect("finished");
    rec.finish().expect("finish");
    id
}

const CLOCKS: [(&str, f64); 7] = [
    ("amd.core0_active_clock", 4000.0),
    ("amd.core1_active_clock", 4200.0),
    ("amd.core2_active_clock", 1000.0),
    ("amd.core0_req_clock", 4100.0),
    ("amd.core1_req_clock", 4200.0),
    ("amd.core0_vid", 1.1),
    ("amd.core0_power", 12.5),
];

/// Two pinned 700 ms repeats on cores 0 and 1 with per-core clock telemetry.
fn two_repeat_events() -> Vec<RunEvent> {
    let mut ev = ticks(2000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, lp(0)));
    ev.extend(its(1, 0, 1100, 1800, lp(2)));
    ev
}

/// A temp-file store plus a raw second connection to tamper with rows.
struct Db {
    path: PathBuf,
    store: Store,
}

impl Db {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("stressbench-derived-{}.db", uuid::Uuid::new_v4()));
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

fn cm_value(m: &Option<CoreMap>) -> Value {
    serde_json::to_value(m).unwrap()
}

/// Result of both analyses on the current state of the run.
fn analyses(store: &Store, id: i64) -> (RunPoints, Option<CoreMap>) {
    (store.repeat_points(id).unwrap(), store.core_map(id).unwrap())
}

#[test]
fn t1_persisted_equals_scan() {
    let mut db = Db::new();
    let id = record(&mut db.store, system(), two_repeat_events(), &[100.0, 101.0]);
    assert_eq!(db.derived_value(id)["v"], json!(6));
    let (p1, m1) = analyses(&db.store, id);
    db.set_derived(id, None);
    assert!(db.derived(id).is_none());
    let (p2, m2) = analyses(&db.store, id);
    assert_eq!(p1, p2);
    assert!(m1.is_some() && m2.is_some());
    assert_eq!(cm_value(&m1), cm_value(&m2));
    assert!(p1.repeats.iter().all(|r| r.clock.is_ok()));
}

#[test]
fn t2_tampered_versions_fall_back() {
    let mut db = Db::new();
    let id = record(&mut db.store, system(), two_repeat_events(), &[100.0, 101.0]);
    db.set_derived(id, None);
    let (p_scan, m_scan) = analyses(&db.store, id);
    for bad in [r#"{"v":999,"repeat_clocks":[],"core_map":null}"#, "not json"] {
        db.set_derived(id, Some(bad));
        let (p, m) = analyses(&db.store, id);
        assert_eq!(p, p_scan, "{bad}");
        assert_eq!(cm_value(&m), cm_value(&m_scan), "{bad}");
    }
}

#[test]
fn t3_incomplete_repeat_clocks_fall_back() {
    let mut db = Db::new();
    let id = record(&mut db.store, system(), two_repeat_events(), &[100.0, 101.0]);
    let mut v = db.derived_value(id);
    v["repeat_clocks"].as_array_mut().unwrap().remove(1);
    db.set_derived(id, Some(&v.to_string()));
    let from_bad = db.store.repeat_points(id).unwrap();
    db.set_derived(id, None);
    let scan = db.store.repeat_points(id).unwrap();
    assert_eq!(from_bad, scan);
    assert!(from_bad.repeats[1].clock.is_ok());
}

#[test]
fn t4_persisted_path_is_used() {
    let mut db = Db::new();
    let id = record(&mut db.store, system(), two_repeat_events(), &[100.0, 101.0]);
    let mut v = db.derived_value(id);
    v["repeat_clocks"][0]["clock"]["Ok"]["mean_mhz"] = json!(1234.5);
    db.set_derived(id, Some(&v.to_string()));
    let p = db.store.repeat_points(id).unwrap();
    let r = &p.repeats[0];
    assert_eq!(r.clock.unwrap().mean_mhz, 1234.5);
    assert_eq!(r.ops_per_mhz, Some(r.ops_per_sec / 1234.5));
}

#[test]
fn t5_gpu_run_persists_clocks_without_core_map() {
    let tele = |i: u32, pci: &str| telemetry::TelemetryDevice {
        provider: "nvml".into(),
        channel_prefix: format!("nvml.gpu{i}_"),
        name: "RTX".into(),
        pci_bus_id: Some(pci.into()),
        ..Default::default()
    };
    let mut ev = vec![
        RunEvent::TelemetryDevices { t_ns: 0, devices: vec![tele(0, "00000000:01:00.0"), tele(1, "00000000:0A:00.0")] },
        RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:0A:00.0", "luid": null}),
        },
    ];
    ev.extend(ticks(1000, &[("nvml.gpu0_graphics_clock", 1000.0), ("nvml.gpu1_graphics_clock", 2500.0)]));
    ev.extend(its(0, 0, 100, 800, None));
    let mut db = Db::new();
    let id = record_as(&mut db.store, "gpu.fp32", engine::SystemInfo::default(), ev, &[5000.0]);
    let v = db.derived_value(id);
    assert_eq!(v["repeat_clocks"].as_array().unwrap().len(), 1);
    assert!(v["core_map"].is_null());
    let p1 = db.store.repeat_points(id).unwrap();
    assert_eq!(p1.repeats[0].clock.unwrap().mean_mhz, 2500.0);
    assert!(db.store.core_map(id).unwrap().is_none());
    db.set_derived(id, None);
    assert_eq!(p1, db.store.repeat_points(id).unwrap());
}

#[test]
fn t6_interrupted_run_has_no_derived() {
    let mut db = Db::new();
    let id = {
        let mut rec = db.store.recorder();
        let id = rec.record(&started("cpu.mock", system())).unwrap().unwrap();
        for ev in two_repeat_events() {
            rec.record(&ev).unwrap();
        }
        id
    };
    let d = db.store.get_run(id).unwrap();
    assert_eq!(d.row.status.as_deref(), Some("interrupted"));
    assert!(d.derived_json.is_none());
}

fn temp_bundle() -> PathBuf {
    std::env::temp_dir().join(format!("stressbench-derived-{}.sbrun", uuid::Uuid::new_v4()))
}

#[test]
fn t7_bundle_keeps_derived_and_renumbers_core_map() {
    let mut a = Store::open_in_memory().unwrap();
    let _first = record(&mut a, system(), two_repeat_events(), &[1.0, 2.0]);
    let second = record(&mut a, system(), two_repeat_events(), &[100.0, 101.0]);
    assert_eq!(second, 2);
    let want = a.get_run(second).unwrap().derived_json.expect("derived_json");
    let bundle = temp_bundle();
    a.export_bundle(&[second], &bundle, BundleOptions::default()).unwrap();
    let mut b = Store::open_in_memory().unwrap();
    let out = b.import_bundle(&bundle).unwrap();
    let _ = std::fs::remove_file(&bundle);
    let new = out.imported[0].1;
    assert_ne!(new, second);
    assert_eq!(b.get_run(new).unwrap().derived_json.as_deref(), Some(want.as_str()));
    assert_eq!(b.core_map(new).unwrap().expect("core map").run_id, new);
    assert_eq!(b.repeat_points(new).unwrap().run_id, new);
}

#[test]
fn t8_unpinned_repeat_round_trips() {
    let mut db = Db::new();
    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, None));
    let id = record(&mut db.store, system(), ev, &[1.0]);
    assert_eq!(db.derived_value(id)["repeat_clocks"][0]["clock"], json!({"Err": "Unpinned"}));
    let p1 = db.store.repeat_points(id).unwrap();
    assert_eq!(p1.repeats[0].clock, Err(NoClockReason::Unpinned));
    db.set_derived(id, None);
    assert_eq!(p1, db.store.repeat_points(id).unwrap());
}

#[test]
fn t9_run_counts() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = vec![RunEvent::RepeatStarted { repeat: 0, t_ns: 0 }];
    ev.extend(ticks(1000, &CLOCKS[..2]));
    ev.extend(its(0, 0, 100, 800, lp(0)));
    let id = record(&mut store, system(), ev, &[1.0]);
    let c = store.run_counts(id).unwrap();
    assert_eq!((c.iterations, c.telemetry, c.events), (70, 22, 1));
    assert!(matches!(store.run_counts(999), Ok(c) if c.iterations == 0));
}

/// Golden `derived_json` strings. The literals were captured from the pre-M10a3c code (two separate scans) and pin
/// the fused scan to byte-identical output.
#[test]
fn t10_derived_json_golden() {
    let mut db = Db::new();
    let cpu = record(&mut db.store, system(), two_repeat_events(), &[100.0, 101.0]);
    let tele = |i: u32, pci: &str| telemetry::TelemetryDevice {
        provider: "nvml".into(),
        channel_prefix: format!("nvml.gpu{i}_"),
        name: "RTX".into(),
        pci_bus_id: Some(pci.into()),
        ..Default::default()
    };
    let mut ev = vec![
        RunEvent::TelemetryDevices { t_ns: 0, devices: vec![tele(0, "00000000:01:00.0"), tele(1, "00000000:0A:00.0")] },
        RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:0A:00.0", "luid": null}),
        },
    ];
    ev.extend(ticks(1000, &[("nvml.gpu0_graphics_clock", 1000.0), ("nvml.gpu1_graphics_clock", 2500.0)]));
    ev.extend(its(0, 0, 100, 800, None));
    let gpu = record_as(&mut db.store, "gpu.fp32", engine::SystemInfo::default(), ev, &[5000.0]);
    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, None));
    let unpinned = record(&mut db.store, system(), ev, &[1.0]);
    let want_cpu = r#"{"v":6,"repeat_clocks":[{"repeat":0,"clock":{"Ok":{"mean_mhz":4000.0,"min_mhz":4000.0,"max_mhz":4000.0,"samples":7}}},{"repeat":1,"clock":{"Ok":{"mean_mhz":4200.0,"min_mhz":4200.0,"max_mhz":4200.0,"samples":7}}}],"core_map":{"run_id":1,"workload_id":"cpu.mock","pinning":"core_cycle","interrupted":false,"cores":[{"core":0,"l3":null,"iterations":70,"busy_ns":700000000,"ops":70,"ops_per_sec":100.0,"verify_errors":0,"verify_failures":0,"workload_errors":0,"hw_errors":0,"active_clock":{"mean":4000.0,"min":4000.0,"max":4000.0,"samples":7},"req_clock":{"mean":4100.0,"min":4100.0,"max":4100.0,"samples":7},"stretch_pct":2.4390243902439046,"vid":{"mean":1.0999999999999999,"min":1.1,"max":1.1,"samples":7},"power":{"mean":12.5,"min":12.5,"max":12.5,"samples":7},"suspect":false},{"core":1,"l3":null,"iterations":70,"busy_ns":700000000,"ops":70,"ops_per_sec":100.0,"verify_errors":0,"verify_failures":0,"workload_errors":0,"hw_errors":0,"active_clock":{"mean":4200.0,"min":4200.0,"max":4200.0,"samples":7},"req_clock":{"mean":4200.0,"min":4200.0,"max":4200.0,"samples":7},"stretch_pct":0.0,"vid":null,"power":null,"suspect":false},{"core":2,"l3":null,"iterations":0,"busy_ns":0,"ops":0,"ops_per_sec":null,"verify_errors":0,"verify_failures":0,"workload_errors":0,"hw_errors":0,"active_clock":null,"req_clock":null,"stretch_pct":null,"vid":null,"power":null,"suspect":false}],"unattributed":{"verify_errors":0,"workload_errors":0,"hw_errors":0},"suspect_cores":[],"has_req_clock":true,"skipped_events":0},"roles":null,"role_clocks":null}"#;
    let want_gpu = r#"{"v":6,"repeat_clocks":[{"repeat":0,"clock":{"Ok":{"mean_mhz":2500.0,"min_mhz":2500.0,"max_mhz":2500.0,"samples":7}}}],"core_map":null,"roles":null,"role_clocks":null}"#;
    let want_unpinned = r#"{"v":6,"repeat_clocks":[{"repeat":0,"clock":{"Err":"Unpinned"}}],"core_map":null,"roles":null,"role_clocks":null}"#;
    assert_eq!(db.derived(cpu).as_deref(), Some(want_cpu));
    assert_eq!(db.derived(gpu).as_deref(), Some(want_gpu));
    assert_eq!(db.derived(unpinned).as_deref(), Some(want_unpinned));
}

#[test]
#[ignore = "timing: ~1M iteration rows, 57,600 ticks x 83 channels; run with --release --nocapture"]
fn finished_persist_time_with_many_iterations() {
    let cores: Vec<Value> = (0..16u32)
        .map(|c| json!({"id": c, "lps": [{"group": 0, "number": c as u8 * 2}, {"group": 0, "number": c as u8 * 2 + 1}]}))
        .collect();
    let system: engine::SystemInfo = serde_json::from_value(json!({"topology": {"cores": cores}})).expect("system");
    let mut names: Vec<String> = Vec::new();
    for suffix in ["active_clock", "req_clock", "vid", "power"] {
        names.extend((0..16).map(|c| format!("amd.core{c}_{suffix}")));
    }
    names.extend((0..19).map(|i| format!("misc.channel{i}")));
    assert_eq!(names.len(), 83);

    let db_path = std::env::temp_dir().join(format!("stressbench-derived-big-{}.db", uuid::Uuid::new_v4()));
    let mut store = Store::open(&db_path).unwrap();
    let t0 = std::time::Instant::now();
    let mut rec = store.recorder();
    let id = rec.record(&started("cpu.mock", system)).unwrap().unwrap();
    for k in 0..57_600u64 {
        let readings = names
            .iter()
            .enumerate()
            .map(|(c, n)| Reading { channel: n.clone(), value: 1000.0 + (c as u64 * 7 + k % 13) as f64 })
            .collect();
        rec.record(&RunEvent::Telemetry { t_ns: k * 1000 * MS, readings }).unwrap();
    }
    for i in 0..62_500u64 {
        for w in 0..16u32 {
            rec.record(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: w,
                index: i,
                t_start_ns: i * 920 * MS,
                duration_ns: 800 * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: lp(w as u8 * 2),
            }))
            .unwrap();
        }
    }
    eprintln!("recording (excluding Finished) took {:?}", t0.elapsed());
    let t = std::time::Instant::now();
    rec.record(&finished(&[1.0])).unwrap();
    let persist = t.elapsed();
    rec.finish().unwrap();
    eprintln!(
        "Finished record() (persist) took {persist:?}; linear extrapolation to 45M iteration rows: {:?}",
        persist.mul_f64(45_000_000.0 / 1_000_000.0)
    );
    assert!(store.get_run(id).unwrap().derived_json.is_some());

    let time = |what: &str, f: &dyn Fn()| {
        let t = std::time::Instant::now();
        f();
        eprintln!("{what} took {:?}", t.elapsed());
    };
    time("repeat_points (persisted)", &|| assert!(store.repeat_points(id).unwrap().repeats[0].clock.is_ok()));
    time("core_map (persisted)", &|| assert!(store.core_map(id).unwrap().is_some()));
    time("link_health (persisted)", &|| assert!(store.link_health(id).unwrap().is_none()));
    let raw = rusqlite::Connection::open(&db_path).unwrap();
    raw.execute("UPDATE runs SET derived_json = NULL", []).unwrap();
    time("repeat_points (NULL scan)", &|| assert!(store.repeat_points(id).unwrap().repeats[0].clock.is_ok()));
    time("core_map (NULL scan)", &|| assert!(store.core_map(id).unwrap().is_some()));
    time("link_health (NULL derived)", &|| assert!(store.link_health(id).unwrap().is_none()));
    drop(raw);
    drop(store);
    cleanup(&db_path);
}

fn cleanup(path: &Path) {
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.to_path_buf().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}
