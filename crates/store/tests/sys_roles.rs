//! Composite (sys.*) runs: role parsing, per-role throughput (persisted and scanned), stressed GPU of a composite
//! workload, no clock, and the compare configuration key.
use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use std::path::PathBuf;
use store::compare::{CompareError, CompareRequest};
use store::{NoClockReason, Store, StoreError, roles_of, roles_of_json, stressed_gpu};
use workload_api::{CONTRACT_VERSION, Descriptor, Metric, Mode, Requirements, WorkloadClass};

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
        ops_unit: "mixed".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

fn role(name: &str, workload: &str, first: u64, workers: u64, unit: &str, params: Value) -> Value {
    json!({
        "role": name, "workload": workload, "version": "1", "first_worker": first, "workers": workers,
        "ops_unit": unit, "params": params
    })
}

/// WorkloadInfo of worker 0 of a composite run: {"roles": [..], "info": <worker 0's sub-workload description>}.
fn info_event(roles: Vec<Value>, info: Value) -> RunEvent {
    RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 1, info: json!({"roles": roles, "info": info}) }
}

fn iter(repeat: u32, worker: u32, index: u64, ops: u64, duration_ns: u64, large: Option<f64>) -> RunEvent {
    let extra = large.map(|v| Metric { name: "large_pages".into(), unit: "bool".into(), value: v }).into_iter().collect();
    RunEvent::Iteration(IterationRecord {
        repeat,
        worker,
        index,
        t_start_ns: index * 1000,
        duration_ns,
        ops,
        bytes: 0,
        extra,
        lp: None,
    })
}

fn finished(ops_per_sec: &[f64]) -> RunEvent {
    let repeats = ops_per_sec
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

fn record_as(
    store: &mut Store,
    workload_id: &str,
    label: &str,
    resolved_params: Value,
    events: Vec<RunEvent>,
    ops_per_sec: &[f64],
) -> i64 {
    record_at(store, workload_id, label, resolved_params, events, ops_per_sec, chrono::Utc::now())
}

fn record_at(
    store: &mut Store,
    workload_id: &str,
    label: &str,
    resolved_params: Value,
    events: Vec<RunEvent>,
    ops_per_sec: &[f64],
    started_at: chrono::DateTime<chrono::Utc>,
) -> i64 {
    let mut spec = RunSpec::new(workload_id, Mode::Bench);
    spec.label = Some(label.into());
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at,
            spec,
            descriptor: descriptor(workload_id),
            resolved_params,
            threads: 3,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for ev in &events {
        rec.record(ev).expect("event");
    }
    rec.record(&finished(ops_per_sec)).expect("finished");
    rec.finish().expect("finish");
    id
}

/// A temp-file store plus a raw second connection to tamper with rows.
struct Db {
    path: PathBuf,
    store: Store,
}

impl Db {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("stressbench-sysroles-{}.db", uuid::Uuid::new_v4()));
        let store = Store::open(&path).unwrap();
        Db { path, store }
    }

    fn set_derived(&self, id: i64, json: Option<&str>) {
        let conn = rusqlite::Connection::open(&self.path).unwrap();
        conn.execute("UPDATE runs SET derived_json = ?1 WHERE id = ?2", rusqlite::params![json, id]).unwrap();
    }

    fn derived(&self, id: i64) -> Option<String> {
        self.store.get_run(id).unwrap().derived_json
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

// ---- a. roles_of ----

#[test]
fn roles_of_parses_valid_and_rejects_malformed() {
    let two = json!({"workload": {"roles": [
        role("mem", "mem.stream", 0, 1, "B", json!({"size_mib": 64})),
        role("cpu", "cpu.fp64", 1, 2, "ops", json!({}))
    ], "info": null}});
    let rs = roles_of(&two).expect("two roles");
    assert_eq!(rs.len(), 2);
    assert_eq!((rs[0].role.as_str(), rs[0].workload.as_str(), rs[0].first_worker, rs[0].workers), ("mem", "mem.stream", 0, 1));
    assert_eq!(rs[0].ops_unit, "B");
    assert_eq!(rs[0].params, json!({"size_mib": 64}));
    assert_eq!((rs[1].role.as_str(), rs[1].first_worker, rs[1].workers), ("cpu", 1, 2));
    assert_eq!(roles_of_json(Some(&two.to_string())), Some(rs));

    // missing params -> Null
    let no_params = json!({"workload": {"roles": [{"role": "cpu", "workload": "c", "first_worker": 0, "workers": 1, "ops_unit": "ops"}]}});
    assert_eq!(roles_of(&no_params).expect("roles")[0].params, Value::Null);

    assert!(roles_of(&json!({"workload": {"kind": "cpu"}})).is_none());
    assert!(roles_of(&json!({"workload": {"roles": []}})).is_none());
    assert!(roles_of(&json!({"workload": {"roles": "x"}})).is_none());
    let bad = json!({"workload": {"roles": [
        role("mem", "mem.stream", 0, 1, "B", json!({})),
        {"role": "cpu", "workload": "c", "first_worker": "1", "workers": 2, "ops_unit": "ops"}
    ]}});
    assert!(roles_of(&bad).is_none());
    let too_big = json!({"workload": {"roles": [role("cpu", "c", 4_294_967_296u64, 1, "ops", json!({}))]}});
    assert!(roles_of(&too_big).is_none());
    assert!(roles_of_json(None).is_none());
    assert!(roles_of_json(Some("not json")).is_none());
}

// ---- b. stressed_gpu on composite devices ----

#[test]
fn stressed_gpu_of_composite_workload() {
    let gpu_info = json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:01:00.0", "luid": null});
    let with_gpu = json!({"workload": {"roles": [
        role("gpu", "gpu.fp32", 0, 1, "op", json!({"device": 0})),
        role("cpu", "cpu.fp64", 1, 1, "ops", json!({}))
    ], "info": gpu_info}});
    let g = stressed_gpu(&with_gpu).expect("gpu role");
    assert_eq!(g.name, "RTX");
    assert_eq!(g.pci_bus_id.as_deref(), Some("00000000:01:00.0"));

    // No gpu role: worker 0's info is a CPU/memory description, not a GPU.
    let no_gpu = json!({"workload": {"roles": [role("cpu", "cpu.fp64", 0, 1, "ops", json!({}))], "info": gpu_info}});
    assert!(stressed_gpu(&no_gpu).is_none());

    // Roles but malformed -> none.
    let malformed = json!({"workload": {"roles": [{"role": "gpu"}], "info": gpu_info}});
    assert!(stressed_gpu(&malformed).is_none());

    // A plain gpu.* devices object is unchanged.
    assert_eq!(stressed_gpu(&json!({"workload": gpu_info})).expect("plain gpu").name, "RTX");
    assert!(stressed_gpu(&json!({"workload": {"kind": "cpu"}})).is_none());
}

// ---- c. role_throughput ----

fn sys_events() -> Vec<RunEvent> {
    sys_events_with(500_000_000, json!({}))
}

/// `sys_events` with a configurable mem iteration duration (repeat 0; repeat 1 uses 2/5 of it) and cpu role params.
fn sys_events_with(mem_ns: u64, cpu_params: Value) -> Vec<RunEvent> {
    let mut ev = vec![info_event(
        vec![
            role("mem", "mem.stream", 0, 1, "B", json!({})),
            role("cpu", "cpu.fp64", 1, 2, "ops", cpu_params),
        ],
        Value::Null,
    )];
    // repeat 0: mem = 2000 ops in 1 s; cpu worker 1 = 30 ops in 0.3 s (100/s), worker 2 = 5 ops in 0.05 s (100/s)
    ev.push(iter(0, 0, 0, 1000, mem_ns, None));
    ev.push(iter(0, 0, 1, 1000, mem_ns, None));
    for i in 0..3 {
        ev.push(iter(0, 1, i, 10, 100_000_000, None));
    }
    ev.push(iter(0, 2, 0, 5, 50_000_000, None));
    // repeat 1: mem = 600 ops in 0.2 s; cpu worker 1 = 8 ops in 0.04 s; worker 2 idle
    ev.push(iter(1, 0, 0, 600, mem_ns * 2 / 5, None));
    ev.push(iter(1, 1, 0, 4, 20_000_000, None));
    ev.push(iter(1, 1, 1, 4, 20_000_000, None));
    ev
}

fn assert_expected_roles(rt: &[store::RoleThroughput]) {
    assert_eq!(rt.len(), 2);
    let (mem, cpu) = (&rt[0], &rt[1]);
    assert_eq!((mem.role.as_str(), mem.workload.as_str(), mem.first_worker, mem.workers), ("mem", "mem.stream", 0, 1));
    assert_eq!(mem.ops_unit, "B");
    assert_eq!((cpu.role.as_str(), cpu.first_worker, cpu.workers, cpu.ops_unit.as_str()), ("cpu", 1, 2, "ops"));
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-6 * b.max(1.0);
    assert_eq!(mem.repeats.len(), 2);
    assert_eq!(cpu.repeats.len(), 2);
    assert!(near(mem.repeats[0].ops_per_sec, 2000.0), "{:?}", mem.repeats[0]);
    assert_eq!((mem.repeats[0].repeat, mem.repeats[0].ops, mem.repeats[0].iterations), (0, 2000, 2));
    assert!(near(mem.repeats[1].ops_per_sec, 3000.0), "{:?}", mem.repeats[1]);
    assert_eq!((mem.repeats[1].repeat, mem.repeats[1].ops, mem.repeats[1].iterations), (1, 600, 1));
    assert!(near(cpu.repeats[0].ops_per_sec, 200.0), "{:?}", cpu.repeats[0]);
    assert_eq!((cpu.repeats[0].ops, cpu.repeats[0].iterations), (35, 4));
    assert!(near(cpu.repeats[1].ops_per_sec, 200.0), "{:?}", cpu.repeats[1]);
    assert_eq!((cpu.repeats[1].ops, cpu.repeats[1].iterations), (8, 2));
    assert_eq!(mem.ops_per_sec().len(), 2);
}

#[test]
fn role_throughput_is_persisted_and_equals_scan() {
    let mut db = Db::new();
    let id = record_as(&mut db.store, "sys.power", "a", json!({}), sys_events(), &[2200.0, 3200.0]);
    let persisted = db.store.role_throughput(id).unwrap().expect("roles");
    assert_expected_roles(&persisted);

    // The stored derived_json holds the current version and the role split.
    let d: Value = serde_json::from_str(&db.derived(id).expect("derived_json")).unwrap();
    assert_eq!(d["v"], json!(6));
    assert_eq!(d["roles"].as_array().expect("roles array").len(), 2);

    // A fresh scan equals the persisted value.
    db.set_derived(id, None);
    assert_eq!(db.store.role_throughput(id).unwrap().expect("scanned"), persisted);
    assert!(db.derived(id).is_none());

    // A v1-shaped derived_json (no roles) is ignored and rescanned.
    db.set_derived(id, Some(r#"{"v":1,"repeat_clocks":[],"core_map":null}"#));
    assert_eq!(db.store.role_throughput(id).unwrap().expect("v1"), persisted);

    // A valid persisted value is served as stored (not rescanned).
    let mut tampered: Value = serde_json::from_str(
        &serde_json::to_string(&json!({"v": 6, "repeat_clocks": [], "core_map": null, "roles": persisted})).unwrap(),
    )
    .unwrap();
    tampered["roles"][0]["repeats"][0]["ops_per_sec"] = json!(12345.0);
    db.set_derived(id, Some(&tampered.to_string()));
    let served = db.store.role_throughput(id).unwrap().expect("served");
    assert_eq!(served[0].repeats[0].ops_per_sec, 12345.0);

    // A persisted value that does not cover every summary repeat is rescanned.
    tampered["roles"][1]["repeats"] = json!([]);
    db.set_derived(id, Some(&tampered.to_string()));
    assert_eq!(db.store.role_throughput(id).unwrap().expect("incomplete"), persisted);
}

#[test]
fn role_throughput_none_without_roles() {
    let mut store = Store::open_in_memory().unwrap();
    let plain = record_as(&mut store, "cpu.mock", "p", json!({}), vec![iter(0, 0, 0, 1, 1000, None)], &[1.0]);
    assert!(store.role_throughput(plain).unwrap().is_none());
    // A sys run whose devices_json has no roles[] (e.g. recorded before WorkloadInfo) has none either.
    let bare = record_as(&mut store, "sys.power", "b", json!({}), vec![iter(0, 0, 0, 1, 1000, None)], &[1.0]);
    assert!(store.role_throughput(bare).unwrap().is_none());
    assert!(matches!(store.role_throughput(999), Err(StoreError::NotFound(999))));
}

// ---- d. no clock ----

#[test]
fn sys_run_has_no_clock() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_as(&mut store, "sys.power", "a", json!({}), sys_events(), &[2200.0, 3200.0]);
    let p = store.repeat_points(id).unwrap();
    assert_eq!(p.repeats.len(), 2);
    for r in &p.repeats {
        assert_eq!(r.clock, Err(NoClockReason::MixedWorkload));
        assert!(r.ops_per_mhz.is_none());
    }
    assert_eq!(NoClockReason::MixedWorkload.key(), "mixed_workload");
    assert_eq!(store::reason_text(NoClockReason::MixedWorkload), "not applicable (mixed workload)");
}

// ---- e. compare configuration key ----

fn by_labels() -> CompareRequest {
    CompareRequest { labels: vec!["a".into(), "b".into()], ..CompareRequest::default() }
}

fn mixed_desc(e: CompareError) -> String {
    match e.error {
        StoreError::MixedConfigs(d) => d,
        other => panic!("expected MixedConfigs, got {other:?}"),
    }
}

fn top_params(cpu_params: Value, gpu_device: i64) -> Value {
    json!({
        "cpu_workload": "cpu.fp64", "cpu_params": cpu_params, "mem_workload": "mem.stream", "mem_threads": 1,
        "mem_params": {}, "gpu_workload": "none", "gpu_device": gpu_device, "gpu_params": {}
    })
}

#[test]
fn compare_uses_resolved_role_params() {
    let mut store = Store::open_in_memory().unwrap();
    let roles = || {
        vec![
            role("mem", "mem.stream", 0, 1, "B", json!({"size_mib": 64})),
            role("cpu", "cpu.fp64", 1, 2, "ops", json!({"width": 4})),
        ]
    };
    let ev = || vec![info_event(roles(), Value::Null), iter(0, 0, 0, 1, 1000, None)];
    // Raw user cpu_params differ ({} vs the explicit default) but the resolved role params are equal.
    record_as(&mut store, "sys.power", "a", top_params(json!({}), -1), ev(), &[10.0]);
    record_as(&mut store, "sys.power", "b", top_params(json!({"width": 4}), -1), ev(), &[11.0]);
    assert!(store.compare(&by_labels()).expect("compare").mixed.is_none());

    // A different resolved role param is a different configuration.
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.power", "a", top_params(json!({}), -1), ev(), &[10.0]);
    let other = vec![
        info_event(
            vec![
                role("mem", "mem.stream", 0, 1, "B", json!({"size_mib": 64})),
                role("cpu", "cpu.fp64", 1, 2, "ops", json!({"width": 8})),
            ],
            Value::Null,
        ),
        iter(0, 0, 0, 1, 1000, None),
    ];
    record_as(&mut store, "sys.power", "b", top_params(json!({}), -1), other, &[11.0]);
    let d = mixed_desc(store.compare(&by_labels()).expect_err("mixed"));
    assert!(d.contains("params"), "{d}");
}

fn gpu_run_events(device: i64, pci: &str) -> Vec<RunEvent> {
    let info = json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": pci, "luid": null});
    vec![
        info_event(
            vec![
                role("gpu", "gpu.fp32", 0, 1, "op", json!({"device": device})),
                role("cpu", "cpu.fp64", 1, 1, "ops", json!({})),
            ],
            info,
        ),
        iter(0, 0, 0, 1, 1000, None),
    ]
}

fn gpu_top_params(gpu_device: i64) -> Value {
    let mut p = top_params(json!({}), gpu_device);
    p["gpu_workload"] = json!("gpu.fp32");
    p
}

#[test]
fn compare_uses_stressed_gpu_identity() {
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.power", "a", gpu_top_params(-1), gpu_run_events(-1, "00000000:01:00.0"), &[10.0]);
    record_as(&mut store, "sys.power", "b", gpu_top_params(0), gpu_run_events(0, "00000000:01:00.0"), &[11.0]);
    assert!(store.compare(&by_labels()).expect("same gpu").mixed.is_none());

    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.power", "a", gpu_top_params(0), gpu_run_events(0, "00000000:01:00.0"), &[10.0]);
    record_as(&mut store, "sys.power", "b", gpu_top_params(0), gpu_run_events(0, "00000000:0A:00.0"), &[11.0]);
    let d = mixed_desc(store.compare(&by_labels()).expect_err("different gpu"));
    assert!(d.contains("stressed GPU"), "{d}");
    assert!(d.contains("RTX @ 0000:0a:00.0"), "{d}");
}

fn mem_pages_events(large: Option<f64>) -> Vec<RunEvent> {
    vec![
        info_event(
            vec![
                role("mem", "mem.stream", 0, 1, "B", json!({"pages": "auto"})),
                role("cpu", "cpu.fp64", 1, 1, "ops", json!({})),
            ],
            Value::Null,
        ),
        iter(0, 0, 0, 1, 1000, large),
        iter(0, 1, 0, 1, 1000, None),
    ]
}

#[test]
fn compare_uses_memory_role_page_kind() {
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.power", "a", top_params(json!({}), -1), mem_pages_events(Some(1.0)), &[10.0]);
    record_as(&mut store, "sys.power", "b", top_params(json!({}), -1), mem_pages_events(Some(0.0)), &[11.0]);
    let d = mixed_desc(store.compare(&by_labels()).expect_err("page kinds differ"));
    assert!(d.contains("effective page kind"), "{d}");

    // A run without large_pages samples is wildcard-filled from the other one.
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.power", "a", top_params(json!({}), -1), mem_pages_events(Some(1.0)), &[10.0]);
    record_as(&mut store, "sys.power", "b", top_params(json!({}), -1), mem_pages_events(None), &[11.0]);
    assert!(store.compare(&by_labels()).expect("wildcard").mixed.is_none());
}

// ---- f. per-role clocks, role_points, sys core map (M10c2b2) ----

const MS: u64 = 1_000_000;

/// Core 0 = LPs 0,1; core 1 = LPs 2,3; core 2 = LPs 4,5.
fn topo() -> engine::SystemInfo {
    let core = |id: u32, a: u8| json!({"id": id, "lps": [{"group": 0, "number": a}, {"group": 0, "number": a + 1}]});
    serde_json::from_value(json!({"topology": {"cores": [core(0, 0), core(1, 2), core(2, 4)]}})).expect("system")
}

fn lp(n: u8) -> Option<engine::LogicalProcessor> {
    Some(engine::LogicalProcessor { group: 0, number: n })
}

/// 10 ms iterations of one worker from `from_ms` to `to_ms`.
fn its(repeat: u32, worker: u32, from_ms: u64, to_ms: u64, lp: Option<engine::LogicalProcessor>) -> Vec<RunEvent> {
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
            readings: chans.iter().map(|(c, v)| telemetry::Reading { channel: (*c).into(), value: *v }).collect(),
        })
        .collect()
}

fn record_pinned(
    store: &mut Store,
    system: engine::SystemInfo,
    pinning: engine::Pinning,
    events: Vec<RunEvent>,
    ops_per_sec: &[f64],
) -> i64 {
    record_pinned_as(store, "a", system, pinning, events, ops_per_sec)
}

fn record_pinned_as(
    store: &mut Store,
    label: &str,
    system: engine::SystemInfo,
    pinning: engine::Pinning,
    events: Vec<RunEvent>,
    ops_per_sec: &[f64],
) -> i64 {
    let mut spec = RunSpec::new("sys.power", Mode::Bench);
    spec.label = Some(label.into());
    spec.pinning = pinning;
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor("sys.power"),
            resolved_params: json!({}),
            threads: 3,
            channels: Vec::new(),
            system,
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for ev in &events {
        rec.record(ev).expect("event");
    }
    rec.record(&finished(ops_per_sec)).expect("finished");
    rec.finish().expect("finish");
    id
}

/// mem worker 0 on core 0, cpu workers 1..=n on cores 1..=n; two pinned 700 ms repeats; no clock telemetry yet.
fn pinned_sys_events(cpu_workers: u64) -> Vec<RunEvent> {
    let mut ev = vec![info_event(
        vec![
            role("mem", "mem.stream", 0, 1, "B", json!({})),
            role("cpu", "cpu.fp64", 1, cpu_workers, "ops", json!({})),
        ],
        Value::Null,
    )];
    for (repeat, from) in [(0u32, 100u64), (1, 1100)] {
        ev.extend(its(repeat, 0, from, from + 700, lp(0)));
        for w in 1..=cpu_workers {
            ev.extend(its(repeat, w as u32, from, from + 700, lp(2 * w as u8)));
        }
    }
    ev
}

fn ok_mean(c: &Result<store::ClockStats, NoClockReason>) -> f64 {
    c.as_ref().expect("clock").mean_mhz
}

#[test]
fn cpu_role_clock_uses_cpu_workers_only() {
    let mut db = Db::new();
    let mut ev = ticks(2000, &[("amd.core0_active_clock", 2000.0), ("amd.core1_active_clock", 4000.0)]);
    ev.extend(pinned_sys_events(1));
    let id = record_pinned(&mut db.store, topo(), engine::Pinning::PhysicalFirst, ev, &[10.0, 11.0]);
    let rp = db.store.role_points(id).unwrap().expect("role points");
    assert_eq!(rp.len(), 1, "{rp:?}");
    assert_eq!((rp[0].role.as_str(), rp[0].workload.as_str()), ("cpu", "cpu.fp64"));
    assert_eq!(rp[0].points.run_id, id);
    assert_eq!(rp[0].points.repeats.len(), 2);
    for r in &rp[0].points.repeats {
        assert_eq!(ok_mean(&r.clock), 4000.0);
        assert!(r.ops_per_mhz.is_some_and(|v| v > 0.0));
    }
}

fn gpu_run_with_clock_events() -> Vec<RunEvent> {
    let tele = telemetry::TelemetryDevice {
        provider: "nvml".into(),
        channel_prefix: "nvml.gpu0_".into(),
        name: "RTX".into(),
        pci_bus_id: Some("00000000:01:00.0".into()),
        ..Default::default()
    };
    let info = json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:01:00.0", "luid": null});
    let mut ev = vec![
        RunEvent::TelemetryDevices { t_ns: 0, devices: vec![tele] },
        info_event(
            vec![
                role("gpu", "gpu.fp32", 0, 1, "op", json!({"device": 0})),
                role("cpu", "cpu.fp64", 1, 1, "ops", json!({})),
            ],
            info,
        ),
    ];
    ev.extend(ticks(2000, &[("nvml.gpu0_graphics_clock", 1800.0)]));
    for (repeat, from) in [(0u32, 100u64), (1, 1100)] {
        ev.extend(its(repeat, 0, from, from + 700, None));
        ev.extend(its(repeat, 1, from, from + 700, None));
    }
    ev
}

#[test]
fn gpu_role_clock_without_pinning() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_pinned(&mut store, engine::SystemInfo::default(), engine::Pinning::None, gpu_run_with_clock_events(), &[1.0, 2.0]);
    let rp = store.role_points(id).unwrap().expect("role points");
    assert_eq!(rp.len(), 2);
    let (gpu, cpu) = (&rp[0], &rp[1]);
    assert_eq!((gpu.role.as_str(), cpu.role.as_str()), ("gpu", "cpu"));
    for r in &gpu.points.repeats {
        assert_eq!(ok_mean(&r.clock), 1800.0);
    }
    for r in &cpu.points.repeats {
        assert_eq!(r.clock.as_ref().err(), Some(&NoClockReason::Unpinned));
        assert!(r.ops_per_mhz.is_none());
    }
}

#[test]
fn role_clocks_persisted_match_scan() {
    let mut db = Db::new();
    let id = record_pinned(&mut db.store, engine::SystemInfo::default(), engine::Pinning::None, gpu_run_with_clock_events(), &[1.0, 2.0]);
    let persisted = db.store.role_points(id).unwrap().expect("persisted");
    let d: Value = serde_json::from_str(&db.derived(id).expect("derived_json")).unwrap();
    assert_eq!(d["v"], json!(6));
    assert_eq!(d["role_clocks"].as_array().expect("role_clocks").len(), 2);

    db.set_derived(id, None);
    assert_eq!(db.store.role_points(id).unwrap().expect("scanned"), persisted);

    // A valid current-version value is served as stored.
    let ok = |m: f64| json!({"Ok": {"mean_mhz": m, "min_mhz": m, "max_mhz": m, "samples": 5}});
    let clocks = |m: f64| json!([{"repeat": 0, "clock": ok(m)}, {"repeat": 1, "clock": ok(m)}]);
    let mut stored = json!({
        "v": 6, "repeat_clocks": [], "core_map": null, "roles": null,
        "role_clocks": [{"role": "gpu", "repeat_clocks": clocks(1.0)}, {"role": "cpu", "repeat_clocks": clocks(2.0)}]
    });
    db.set_derived(id, Some(&stored.to_string()));
    let served = db.store.role_points(id).unwrap().expect("served");
    assert_eq!(ok_mean(&served[0].points.repeats[0].clock), 1.0);
    assert_eq!(ok_mean(&served[1].points.repeats[1].clock), 2.0);

    // An incomplete role entry is rescanned.
    stored["role_clocks"][1]["repeat_clocks"] = json!([]);
    db.set_derived(id, Some(&stored.to_string()));
    assert_eq!(db.store.role_points(id).unwrap().expect("incomplete"), persisted);

    // A v2 value (even with role_clocks) is ignored.
    stored["v"] = json!(2);
    stored["role_clocks"][1]["repeat_clocks"] = clocks(2.0);
    db.set_derived(id, Some(&stored.to_string()));
    assert_eq!(db.store.role_points(id).unwrap().expect("v2"), persisted);
}

#[test]
fn role_points_none_without_roles_or_repeats() {
    let mut store = Store::open_in_memory().unwrap();
    let plain = record_as(&mut store, "cpu.mock", "p", json!({}), vec![iter(0, 0, 0, 1, 1000, None)], &[1.0]);
    assert!(store.role_points(plain).unwrap().is_none());
    let bare = record_as(&mut store, "sys.power", "b", json!({}), vec![iter(0, 0, 0, 1, 1000, None)], &[1.0]);
    assert!(store.role_points(bare).unwrap().is_none());
    // A sys run with only a memory role: roles, no clock-applicable role -> Some(empty).
    let ev = vec![info_event(vec![role("mem", "mem.stream", 0, 1, "B", json!({}))], Value::Null), iter(0, 0, 0, 1, 1000, None)];
    let mem = record_as(&mut store, "sys.power", "m", json!({}), ev, &[1.0]);
    assert_eq!(store.role_points(mem).unwrap(), Some(Vec::new()));
}

fn vf(worker: u32, lp: Option<engine::LogicalProcessor>) -> RunEvent {
    RunEvent::VerifyFailed { repeat: 0, worker, index: 1, t_ns: 400 * MS, errors: 3, detail: "bad".into(), lp }
}

#[test]
fn sys_core_map_cpu_role_only() {
    let mut db = Db::new();
    let mut ev = ticks(2000, &[("amd.core1_active_clock", 4000.0)]);
    ev.extend(pinned_sys_events(2));
    ev.push(vf(0, lp(0)));
    ev.push(vf(1, lp(2)));
    let id = record_pinned(&mut db.store, topo(), engine::Pinning::PhysicalFirst, ev, &[10.0, 11.0]);
    let m = db.store.core_map(id).unwrap().expect("core map");
    assert_eq!(m.workload_id, "sys.power");
    let core = |n: u32| m.cores.iter().find(|c| c.core == n).expect("core");
    assert_eq!((core(0).iterations, core(0).verify_failures, core(0).verify_errors), (0, 0, 0));
    assert!(core(1).iterations > 0 && core(2).iterations > 0);
    assert_eq!((core(1).verify_failures, core(1).verify_errors), (1, 3));
    assert_eq!(m.unattributed.verify_errors, 0);

    // The summary-less scan path equals the persisted map.
    let persisted = serde_json::to_value(&m).unwrap();
    db.set_derived(id, None);
    let scanned = db.store.core_map(id).unwrap().expect("scanned core map");
    assert_eq!(serde_json::to_value(&scanned).unwrap(), persisted);
}

#[test]
fn sys_without_cpu_role_or_pinning_has_no_core_map() {
    let mut store = Store::open_in_memory().unwrap();
    // A role named cpu whose sub-workload is not cpu.* (and no other cpu role), pinned.
    let mut ev = vec![info_event(
        vec![role("mem", "mem.stream", 0, 1, "B", json!({})), role("cpu", "mem.other", 1, 1, "B", json!({}))],
        Value::Null,
    )];
    ev.extend(its(0, 0, 100, 800, lp(0)));
    ev.extend(its(0, 1, 100, 800, lp(2)));
    let id = record_pinned(&mut store, topo(), engine::Pinning::PhysicalFirst, ev, &[1.0]);
    assert!(store.core_map(id).unwrap().is_none());

    // A cpu role but unpinned.
    let mut ev = pinned_sys_events(1);
    for e in &mut ev {
        if let RunEvent::Iteration(r) = e {
            r.lp = None;
        }
    }
    let id = record_pinned(&mut store, topo(), engine::Pinning::None, ev, &[1.0, 2.0]);
    assert!(store.core_map(id).unwrap().is_none());
}

#[test]
fn sys_repeat_points_stay_mixed() {
    let mut db = Db::new();
    let id = record_pinned(&mut db.store, engine::SystemInfo::default(), engine::Pinning::None, gpu_run_with_clock_events(), &[1.0, 2.0]);
    for _ in 0..2 {
        let p = db.store.repeat_points(id).unwrap();
        assert_eq!(p.repeats.len(), 2);
        assert!(p.repeats.iter().all(|r| r.clock == Err(NoClockReason::MixedWorkload)));
        db.set_derived(id, None);
    }
}

#[test]
fn unpinned_cpu_role_drop_text() {
    use analysis::drift::DriftParams;
    use store::drift::{role_drift_warning, role_drifts, role_needs_points};
    let heat = [100.0, 97.0, 96.0, 95.7, 95.6];
    let mut ev = vec![info_event(
        vec![
            role("mem", "mem.stream", 0, 1, "B", json!({})),
            role("cpu", "cpu.fp64", 1, 1, "ops", json!({})),
        ],
        Value::Null,
    )];
    for (r, ops) in heat.iter().enumerate() {
        let r = r as u32;
        ev.push(iter(r, 0, 0, 100, 1_000_000_000, None));
        ev.push(iter(r, 1, 0, (*ops) as u64 * 10, 1_000_000_000, None));
    }
    let mut store = Store::open_in_memory().unwrap();
    let id = record_as(&mut store, "sys.power", "a", json!({}), ev, &[200.0; 5]);
    let summary = store.summary(id).unwrap().expect("summary");
    let tp = store.role_throughput(id).unwrap().expect("roles");
    let ds = role_drifts(&summary, &tp, None, &DriftParams::default());
    assert!(role_needs_points(&ds));
    let w = role_drift_warning(&ds[1]).expect("warning");
    assert!(w.ends_with("(clock not checked)"), "{w}");
    let rp = store.role_points(id).unwrap().expect("role points");
    let ds = role_drifts(&summary, &tp, Some(&rp), &DriftParams::default());
    let w = role_drift_warning(&ds[1]).expect("warning");
    assert!(w.contains("clock not available: run ") && w.contains("(unpinned"), "{w}");
    assert!(role_drift_warning(&ds[0]).is_none());
}

// ---- g. per-role longitudinal track (M11g) ----

use chrono::{DateTime, Duration, TimeZone, Utc};
use store::{DEFAULT_TRACK_LABEL, TrackReport, TrackRequest};

fn day0() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 1, 1, 12, 0, 0).unwrap()
}

fn track_req(now_day: i64, last: usize, max_age_days: Option<f64>) -> TrackRequest {
    TrackRequest {
        label: DEFAULT_TRACK_LABEL.into(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last,
        max_age_days,
        now: day0() + Duration::days(now_day),
    }
}

fn track(store: &Store, r: &TrackRequest) -> TrackReport {
    store.track(r, &analysis::longitudinal::LongParams::default()).expect("track")
}

fn sys_at(store: &mut Store, day: i64, ev: Vec<RunEvent>, ops: f64) -> i64 {
    record_at(store, "sys.power", "baseline", json!({}), ev, &[ops, ops], day0() + Duration::days(day))
}

fn role_of(s: &store::Series) -> Option<&str> {
    s.role.as_ref().map(|r| r.role.as_str())
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn track_adds_one_series_per_role() {
    let mut store = Store::open_in_memory().unwrap();
    let a = sys_at(&mut store, 0, sys_events(), 2200.0);
    let b = sys_at(&mut store, 1, sys_events(), 2400.0);
    let r = track(&store, &track_req(2, 0, Some(0.0)));
    assert_eq!(r.series.len(), 3, "{:?}", r.skipped);
    let roles: Vec<Option<&str>> = r.series.iter().map(role_of).collect();
    assert_eq!(roles, vec![None, Some("cpu"), Some("mem")]);
    for s in &r.series {
        assert_eq!(s.workload_id, "sys.power");
        assert_eq!(s.runs.len(), 2);
    }
    let whole = &r.series[0];
    for (run, ops) in whole.runs.iter().zip([2200.0, 2400.0]) {
        assert_eq!(run.point.ops_per_sec, ops);
    }
    assert!(whole.overdue);
    for s in &r.series[1..] {
        assert!(!s.overdue);
        assert!(s.thermal.is_empty());
        assert!(s.runs.iter().all(|run| run.point.stretch_pct.is_none()));
        let ro = s.role.as_ref().unwrap();
        for (run, id) in s.runs.iter().zip([a, b]) {
            let tp = store.role_throughput(id).unwrap().expect("roles");
            let t = tp.iter().find(|t| t.role == ro.role).expect("role");
            assert_eq!(run.run_id, id);
            assert_eq!(run.point.ops_per_sec, mean(&t.ops_per_sec()));
        }
    }
    let mem = &r.series[2];
    assert!(mem.runs.iter().all(|run| run.point.clock_mhz.is_none()));
    assert_eq!(mem.clock_note.as_deref(), Some("clock not applicable to the mem role"));
    let j = serde_json::to_value(&r).unwrap();
    assert!(j["series"][0].get("role").is_none());
    assert_eq!(j["series"][2]["role"], json!({"role": "mem", "workload": "mem.stream", "ops_unit": "B"}));
}

#[test]
fn track_falling_mem_role_is_clock_unknown_drop() {
    let mut store = Store::open_in_memory().unwrap();
    for (day, ns) in [(0, 500_000_000u64), (2, 600_000_000), (4, 700_000_000)] {
        sys_at(&mut store, day, sys_events_with(ns, json!({})), 2200.0);
    }
    let r = track(&store, &track_req(5, 0, None));
    let mem = r.series.iter().find(|s| role_of(s) == Some("mem")).expect("mem series");
    assert!(mem.analysis.verdicts.contains(&analysis::longitudinal::LongVerdict::ClockUnknownDrop), "{:?}", mem.analysis.verdicts);
    assert_eq!(mem.clock_note.as_deref(), Some("clock not applicable to the mem role"));
}

#[test]
fn track_role_series_split_with_run_config() {
    let mut store = Store::open_in_memory().unwrap();
    let old = sys_at(&mut store, 0, sys_events_with(500_000_000, json!({"width": 4})), 2200.0);
    let new = sys_at(&mut store, 1, sys_events_with(500_000_000, json!({"width": 8})), 2200.0);
    let r = track(&store, &track_req(2, 0, None));
    let count = |role: Option<&str>| r.series.iter().filter(|s| role_of(s) == role).count();
    assert_eq!((count(None), count(Some("cpu")), count(Some("mem"))), (2, 2, 2));
    for role in [None, Some("cpu"), Some("mem")] {
        let ids: Vec<i64> = r.series.iter().filter(|s| role_of(s) == role).map(|s| s.runs[0].run_id).collect();
        assert_eq!(ids, vec![new, old], "role {role:?}");
    }
}

#[test]
fn track_gpu_role_series_has_clock() {
    let mut store = Store::open_in_memory().unwrap();
    record_pinned_as(
        &mut store,
        "baseline",
        engine::SystemInfo::default(),
        engine::Pinning::None,
        gpu_run_with_clock_events(),
        &[1.0, 2.0],
    );
    let r = track(&store, &track_req(1, 0, None));
    let gpu = r.series.iter().find(|s| role_of(s) == Some("gpu")).expect("gpu series");
    assert!(gpu.runs[0].point.clock_mhz.is_some(), "{:?}", gpu.runs[0].point);
}

#[test]
fn track_cpu_role_series_has_clock() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(2000, &[("amd.core0_active_clock", 2000.0), ("amd.core1_active_clock", 4000.0)]);
    ev.extend(pinned_sys_events(1));
    record_pinned_as(&mut store, "baseline", topo(), engine::Pinning::PhysicalFirst, ev, &[10.0, 11.0]);
    let r = track(&store, &track_req(1, 0, None));
    let cpu = r.series.iter().find(|s| role_of(s) == Some("cpu")).expect("cpu series");
    let p = &cpu.runs[0].point;
    assert_eq!(p.clock_mhz, Some(4000.0));
    assert!(p.ops_per_mhz.is_some_and(|v| v > 0.0));
}

#[test]
fn track_last_limits_role_loading() {
    let mut store = Store::open_in_memory().unwrap();
    sys_at(&mut store, 0, sys_events(), 2200.0);
    sys_at(&mut store, 1, sys_events(), 2200.0);
    let newest = sys_at(&mut store, 2, sys_events(), 2200.0);
    let r = track(&store, &track_req(3, 1, None));
    assert_eq!(r.series.len(), 3);
    for s in &r.series {
        assert_eq!(s.runs.iter().map(|x| x.run_id).collect::<Vec<_>>(), vec![newest]);
    }
}

#[test]
fn track_non_sys_run_has_no_role_series() {
    let mut store = Store::open_in_memory().unwrap();
    record_at(
        &mut store,
        "cpu.mock",
        "baseline",
        json!({}),
        vec![iter(0, 0, 0, 1, 1000, None)],
        &[1.0],
        day0(),
    );
    let r = track(&store, &track_req(1, 0, None));
    assert_eq!(r.series.len(), 1);
    assert!(r.series[0].role.is_none());
    assert!(r.skipped.iter().all(|s| !s.contains("per-role")), "{:?}", r.skipped);
}
