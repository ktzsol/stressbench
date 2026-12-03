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
    let mut spec = RunSpec::new(workload_id, Mode::Bench);
    spec.label = Some(label.into());
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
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
    let mut ev = vec![info_event(
        vec![
            role("mem", "mem.stream", 0, 1, "B", json!({})),
            role("cpu", "cpu.fp64", 1, 2, "ops", json!({})),
        ],
        Value::Null,
    )];
    // repeat 0: mem = 2000 ops in 1 s; cpu worker 1 = 30 ops in 0.3 s (100/s), worker 2 = 5 ops in 0.05 s (100/s)
    ev.push(iter(0, 0, 0, 1000, 500_000_000, None));
    ev.push(iter(0, 0, 1, 1000, 500_000_000, None));
    for i in 0..3 {
        ev.push(iter(0, 1, i, 10, 100_000_000, None));
    }
    ev.push(iter(0, 2, 0, 5, 50_000_000, None));
    // repeat 1: mem = 600 ops in 0.2 s; cpu worker 1 = 8 ops in 0.04 s; worker 2 idle
    ev.push(iter(1, 0, 0, 600, 200_000_000, None));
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
    let id = record_as(&mut db.store, "sys.combined", "a", json!({}), sys_events(), &[2200.0, 3200.0]);
    let persisted = db.store.role_throughput(id).unwrap().expect("roles");
    assert_expected_roles(&persisted);

    // The stored derived_json holds v == 2 and the role split.
    let d: Value = serde_json::from_str(&db.derived(id).expect("derived_json")).unwrap();
    assert_eq!(d["v"], json!(2));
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
        &serde_json::to_string(&json!({"v": 2, "repeat_clocks": [], "core_map": null, "roles": persisted})).unwrap(),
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
    let bare = record_as(&mut store, "sys.combined", "b", json!({}), vec![iter(0, 0, 0, 1, 1000, None)], &[1.0]);
    assert!(store.role_throughput(bare).unwrap().is_none());
    assert!(matches!(store.role_throughput(999), Err(StoreError::NotFound(999))));
}

// ---- d. no clock ----

#[test]
fn sys_run_has_no_clock() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_as(&mut store, "sys.combined", "a", json!({}), sys_events(), &[2200.0, 3200.0]);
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
    record_as(&mut store, "sys.combined", "a", top_params(json!({}), -1), ev(), &[10.0]);
    record_as(&mut store, "sys.combined", "b", top_params(json!({"width": 4}), -1), ev(), &[11.0]);
    assert!(store.compare(&by_labels()).expect("compare").mixed.is_none());

    // A different resolved role param is a different configuration.
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.combined", "a", top_params(json!({}), -1), ev(), &[10.0]);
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
    record_as(&mut store, "sys.combined", "b", top_params(json!({}), -1), other, &[11.0]);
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
    record_as(&mut store, "sys.combined", "a", gpu_top_params(-1), gpu_run_events(-1, "00000000:01:00.0"), &[10.0]);
    record_as(&mut store, "sys.combined", "b", gpu_top_params(0), gpu_run_events(0, "00000000:01:00.0"), &[11.0]);
    assert!(store.compare(&by_labels()).expect("same gpu").mixed.is_none());

    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.combined", "a", gpu_top_params(0), gpu_run_events(0, "00000000:01:00.0"), &[10.0]);
    record_as(&mut store, "sys.combined", "b", gpu_top_params(0), gpu_run_events(0, "00000000:0A:00.0"), &[11.0]);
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
    record_as(&mut store, "sys.combined", "a", top_params(json!({}), -1), mem_pages_events(Some(1.0)), &[10.0]);
    record_as(&mut store, "sys.combined", "b", top_params(json!({}), -1), mem_pages_events(Some(0.0)), &[11.0]);
    let d = mixed_desc(store.compare(&by_labels()).expect_err("page kinds differ"));
    assert!(d.contains("effective page kind"), "{d}");

    // A run without large_pages samples is wildcard-filled from the other one.
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "sys.combined", "a", top_params(json!({}), -1), mem_pages_events(Some(1.0)), &[10.0]);
    record_as(&mut store, "sys.combined", "b", top_params(json!({}), -1), mem_pages_events(None), &[11.0]);
    assert!(store.compare(&by_labels()).expect("wildcard").mixed.is_none());
}
