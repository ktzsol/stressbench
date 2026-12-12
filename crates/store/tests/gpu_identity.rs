//! The stressed GPU is part of the run configuration for gpu.* workloads (compare and regression share `load_rows`).
use analysis::RegressionParams;
use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use store::compare::{CompareError, CompareRequest};
use store::{Store, StoreError};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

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

/// Records a finished run with the given resolved params and events; returns its id.
fn record_as(
    store: &mut Store,
    workload_id: &str,
    label: &str,
    resolved_params: Value,
    events: Vec<RunEvent>,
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
            threads: 2,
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
    let repeats = vec![RepeatSummary {
        repeat: 0,
        wall_ns: 1,
        busy_ns: 1,
        ops: 1,
        bytes: 0,
        ops_per_sec: 1000.0,
        iterations: 1,
        errors: 0,
        parts: Vec::new(),
        skipped_parts: Vec::new(),
    }];
    rec.record(&RunEvent::Finished(RunSummary {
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
    }))
    .expect("finished");
    rec.finish().expect("finish");
    id
}

fn gpu_devices_events(workload_pci: Option<&str>, vulkan_index: u32) -> Vec<RunEvent> {
    let tele = |i: u32, pci: &str| telemetry::TelemetryDevice {
        provider: "nvml".into(),
        channel_prefix: format!("nvml.gpu{i}_"),
        name: "RTX".into(),
        pci_bus_id: Some(pci.into()),
        ..Default::default()
    };
    vec![
        RunEvent::TelemetryDevices { t_ns: 0, devices: vec![tele(0, "00000000:01:00.0"), tele(1, "00000000:0A:00.0")] },
        RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: json!({
                "kind": "gpu", "name": "RTX", "vulkan_index": vulkan_index, "pci_bus_id": workload_pci, "luid": null
            }),
        },
    ]
}

fn by_labels() -> CompareRequest {
    CompareRequest { labels: vec!["a".into(), "b".into()], ..CompareRequest::default() }
}

fn mixed_desc(e: CompareError) -> String {
    match e.error {
        StoreError::MixedConfigs(d) => d,
        other => panic!("expected MixedConfigs, got {other:?}"),
    }
}

#[test]
fn same_gpu_with_different_selector_is_not_mixed() {
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "gpu.fp32", "a", json!({"device": -1}), gpu_devices_events(Some("00000000:01:00.0"), 0));
    record_as(&mut store, "gpu.fp32", "b", json!({"device": 0}), gpu_devices_events(Some("00000000:01:00.0"), 0));
    let r = store.compare(&by_labels()).expect("compare");
    assert!(r.mixed.is_none());
}

#[test]
fn different_gpu_is_mixed_in_compare_and_regression() {
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "gpu.fp32", "a", json!({"device": 0}), gpu_devices_events(Some("00000000:01:00.0"), 0));
    record_as(&mut store, "gpu.fp32", "b", json!({"device": 0}), gpu_devices_events(Some("00000000:0A:00.0"), 1));
    let d = mixed_desc(store.compare(&by_labels()).expect_err("mixed"));
    assert!(d.contains("stressed GPU"), "{d}");
    assert!(d.contains("RTX @ 0000:0a:00.0"), "{d}");
    let req = CompareRequest { allow_mixed: true, ..by_labels() };
    assert!(store.compare(&req).expect("allow mixed").mixed.is_some());
    // regression shares load_rows
    let d = mixed_desc(store.regression(&by_labels(), &RegressionParams::default()).expect_err("mixed"));
    assert!(d.contains("stressed GPU"), "{d}");
}

#[test]
fn resolved_vs_unresolved_differs_only_in_gpu() {
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "gpu.fp32", "a", json!({"device": -1}), gpu_devices_events(Some("00000000:01:00.0"), 0));
    record_as(&mut store, "gpu.fp32", "b", json!({"device": -1}), Vec::new());
    let d = mixed_desc(store.compare(&by_labels()).expect_err("mixed"));
    assert!(d.contains("stressed GPU"), "{d}");
    assert!(!d.contains("params"), "{d}");
}

#[test]
fn non_gpu_device_param_still_differs_in_params() {
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "test.mock", "a", json!({"device": 1}), Vec::new());
    record_as(&mut store, "test.mock", "b", json!({"device": 2}), Vec::new());
    let d = mixed_desc(store.compare(&by_labels()).expect_err("mixed"));
    assert!(d.contains("params"), "{d}");
    assert!(!d.contains("stressed GPU"), "{d}");
}

#[test]
fn same_name_without_pci_is_told_apart_by_index() {
    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "gpu.fp32", "a", json!({"device": 0}), gpu_devices_events(None, 0));
    record_as(&mut store, "gpu.fp32", "b", json!({"device": 1}), gpu_devices_events(None, 1));
    let d = mixed_desc(store.compare(&by_labels()).expect_err("mixed"));
    assert!(d.contains("stressed GPU"), "{d}");

    let mut store = Store::open_in_memory().unwrap();
    record_as(&mut store, "gpu.fp32", "a", json!({"device": -1}), gpu_devices_events(None, 0));
    record_as(&mut store, "gpu.fp32", "b", json!({"device": 0}), gpu_devices_events(None, 0));
    assert!(store.compare(&by_labels()).expect("same index").mixed.is_none());
}

/// The `bench.gpu` composite describes itself as {"parts": [...], "info": <the GPU>}.
fn bench_gpu_events(name: &str, d3d12_index: u32) -> Vec<RunEvent> {
    let tele = telemetry::TelemetryDevice {
        provider: "nvml".into(),
        channel_prefix: "nvml.gpu0_".into(),
        name: name.into(),
        pci_bus_id: Some("00000000:01:00.0".into()),
        ..Default::default()
    };
    vec![
        RunEvent::TelemetryDevices { t_ns: 0, devices: vec![tele] },
        RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: json!({
                "parts": [{"key": "compute", "workload": "gpu.compute", "version": "0.3.0", "params": {"device": -1}}],
                "info": {"kind": "gpu", "api": "d3d12", "name": name, "d3d12_index": d3d12_index},
            }),
        },
    ]
}

#[test]
fn bench_gpu_records_its_gpu_and_strips_the_device_selector_like_a_gpu_workload() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record_as(&mut store, "bench.gpu", "a", json!({"device": -1}), bench_gpu_events("RTX", 0));
    record_as(&mut store, "bench.gpu", "b", json!({"device": 0}), bench_gpu_events("RTX", 0));
    // The same GPU under a different selector is not a difference; the GPU is identified, not "unresolved".
    let r = store.compare(&by_labels()).expect("compare");
    assert!(r.mixed.is_none());
    let detail = store.get_run(a).unwrap();
    let g = store::stressed_gpu_json(detail.devices_json.as_deref()).expect("bench.gpu has a stressed GPU");
    assert_eq!((g.name.as_str(), g.api.as_deref(), g.d3d12_index), ("RTX", Some("d3d12"), Some(0)));
    assert_eq!(g.telemetry_prefix.as_deref(), Some("nvml.gpu0_"));
    assert!(store::is_gpu_workload("bench.gpu") && !store::is_gpu_workload("bench.cpu"));
    // Another GPU is a difference.
    record_as(&mut store, "bench.gpu", "c", json!({"device": 0}), bench_gpu_events("Other", 1));
    let req = CompareRequest { labels: vec!["a".into(), "c".into()], ..CompareRequest::default() };
    let d = mixed_desc(store.compare(&req).expect_err("mixed"));
    assert!(d.contains("stressed GPU"), "{d}");
}

/// What `workloads_gpu::device_info` returns and a D3D12 `gpu.*` workload's `describe()` reports for the same device.
fn d3d12_describe(index: u32, pci: &str) -> Value {
    json!({
        "kind": "gpu", "api": "d3d12", "name": "RTX 5080", "vendor_id": 4318, "device_id": 11_267,
        "umd_version": "32.0.15.7270", "d3d12_index": index, "pci_bus_id": pci, "luid": "8d3c010000000000",
    })
}

fn identity_events(info: Value) -> Vec<RunEvent> {
    vec![RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 1, info }]
}

#[test]
fn bench_gpu_and_a_raster_run_on_the_same_device_have_the_same_gpu_identity() {
    let mut store = Store::open_in_memory().unwrap();
    let device = d3d12_describe(1, "00000000:0A:00.0");
    // gpu.raster reports the description itself; bench.gpu wraps the same description as {"parts", "info"}.
    let raster = record_as(&mut store, "gpu.raster", "r", json!({"device": 1}), identity_events(device.clone()));
    let bench = record_as(
        &mut store,
        "bench.gpu",
        "b",
        json!({"device": 1}),
        identity_events(json!({"parts": [{"key": "raster", "workload": "gpu.raster", "version": "0.2.0", "params": {}}], "info": device})),
    );
    let gpu_of = |id| store::stressed_gpu_json(store.get_run(id).unwrap().devices_json.as_deref()).expect("a stressed GPU");
    let (r, b) = (gpu_of(raster), gpu_of(bench));
    assert_eq!(r, b, "the stressed GPU of both runs");
    assert_eq!((b.name.as_str(), b.api.as_deref(), b.d3d12_index), ("RTX 5080", Some("d3d12"), Some(1)));
    assert_eq!(b.pci_bus_id.as_deref(), Some("00000000:0A:00.0"));
    // Same identity in the compare ConfigKey: a gpu.raster run on that GPU is not "mixed" with another run of the same
    // GPU under another selector, and another GPU is.
    record_as(&mut store, "gpu.raster", "r2", json!({"device": -1}), identity_events(device));
    let req = CompareRequest { labels: vec!["r".into(), "r2".into()], ..CompareRequest::default() };
    assert!(store.compare(&req).expect("same GPU").mixed.is_none());
    let other = d3d12_describe(0, "00000000:01:00.0");
    record_as(&mut store, "bench.gpu", "b2", json!({"device": 0}), identity_events(json!({"parts": [], "info": other})));
    let req = CompareRequest { labels: vec!["b".into(), "b2".into()], ..CompareRequest::default() };
    let d = mixed_desc(store.compare(&req).expect_err("another GPU"));
    assert!(d.contains("stressed GPU") && d.contains("RTX 5080 @ 0000:0a:00.0"), "{d}");
}
