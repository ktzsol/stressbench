//! PCIe link health is recomputed on read from devices_json, telemetry and iteration extras.
use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use store::link_health::{LinkSubject, LinkVerdict, NotRecordedReason, assess, link_target};
use store::compare::{CompareNote, CompareRequest};
use store::{DEFAULT_TRACK_LABEL, Store, StoreError, TrackRequest};
use telemetry::{PcieCaps, Reading, TelemetryDevice};
use workload_api::{CONTRACT_VERSION, Descriptor, Metric, Mode, Requirements, WorkloadClass};

const MS: u64 = 1_000_000;
const PCI: &str = "00000000:01:00.0";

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

fn record_as(store: &mut Store, workload_id: &str, events: Vec<RunEvent>, finish: bool) -> i64 {
    record_labelled(store, workload_id, None, events, finish)
}

fn record_labelled(store: &mut Store, workload_id: &str, label: Option<&str>, events: Vec<RunEvent>, finish: bool) -> i64 {
    let mut spec = RunSpec::new(workload_id, Mode::Bench);
    spec.label = label.map(Into::into);
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor(workload_id),
            resolved_params: json!({}),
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
    if finish {
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 1,
            errors: 0,
            repeats: vec![RepeatSummary {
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
            }],
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .expect("finished");
    }
    rec.finish().expect("finish");
    id
}

fn caps(slot: (u32, u32), device: (u32, u32)) -> PcieCaps {
    PcieCaps {
        max_gen: Some(slot.0),
        max_width: Some(slot.1),
        device_max_gen: Some(device.0),
        device_max_width: Some(device.1),
    }
}

fn tele_dev(pcie: Option<PcieCaps>) -> RunEvent {
    RunEvent::TelemetryDevices {
        t_ns: 0,
        devices: vec![TelemetryDevice {
            provider: "nvml".into(),
            channel_prefix: "nvml.gpu0_".into(),
            name: "RTX".into(),
            pci_bus_id: Some(PCI.into()),
            pcie,
        }],
    }
}

fn gpu_info(pci: Option<&str>) -> RunEvent {
    RunEvent::WorkloadInfo {
        repeat: 0,
        worker: 0,
        t_ns: 1,
        info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": pci, "luid": null}),
    }
}

fn gpu_events(pcie: Option<PcieCaps>, pci: Option<&str>) -> Vec<RunEvent> {
    vec![tele_dev(pcie), gpu_info(pci)]
}

fn tick(k: u64, chans: &[(&str, f64)]) -> RunEvent {
    RunEvent::Telemetry {
        t_ns: k * 100 * MS,
        readings: chans.iter().map(|(c, v)| Reading { channel: (*c).into(), value: *v }).collect(),
    }
}

fn link_ticks(gens: &[f64], width: f64) -> Vec<RunEvent> {
    gens.iter()
        .enumerate()
        .map(|(k, g)| tick(k as u64, &[("nvml.gpu0_pcie_gen", *g), ("nvml.gpu0_pcie_width", width)]))
        .collect()
}

fn iteration(index: u64, extras: &[(&str, f64)]) -> RunEvent {
    RunEvent::Iteration(IterationRecord {
        repeat: 0,
        worker: 0,
        index,
        t_start_ns: index * 1000,
        duration_ns: 1000,
        ops: 1,
        bytes: 0,
        extra: extras.iter().map(|(n, v)| Metric { name: (*n).into(), unit: "x".into(), value: *v }).collect(),
        lp: None,
    })
}

fn storage_info(drives: Value) -> RunEvent {
    RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 1, info: json!({"kind": "storage", "nvme": {"drives": drives}}) }
}

#[test]
fn gpu_at_capability_uses_max_not_first_sample() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[1.0, 5.0, 5.0], 16.0));
    let id = record_as(&mut store, "gpu.fp32", ev, true);
    let h = store.link_health(id).unwrap().expect("some");
    assert_eq!(h.verdict, LinkVerdict::AtCapability);
    assert_eq!((h.loaded_gen, h.loaded_width), (Some(5), Some(16)));
    assert_eq!(
        h.summary_line(),
        "PCIe link (RTX): Gen5 x16 under load · slot max Gen5 x16 · device max Gen5 x16"
    );
    assert_eq!(h.warning(), None);
}

#[test]
fn gpu_below_slot_warns() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[1.0, 3.0], 16.0));
    let id = record_as(&mut store, "gpu.fp32", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::BelowCapability);
    assert!(h.warning().unwrap().starts_with("PCIe link ran below the slot's capability"));
}

#[test]
fn gpu_slot_limited_is_a_note() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((4, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[1.0, 4.0], 16.0));
    let id = record_as(&mut store, "gpu.fp32", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::AtCapability);
    assert!(h.slot_limited);
    assert_eq!(h.notes(), ["the slot/host limits this GPU to Gen4 x16 (the GPU supports Gen5 x16)"]);
}

#[test]
fn gpu_without_telemetry_rows_is_not_recorded() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_as(&mut store, "gpu.fp32", gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI)), true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::NotRecorded);
    assert_eq!(h.warning(), None);
    assert!(h.summary_line().contains("not recorded under load"));
}

#[test]
fn gpu_unmatched_to_telemetry_is_not_recorded() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some("00000000:0A:00.0"));
    ev.extend(link_ticks(&[5.0], 16.0));
    let id = record_as(&mut store, "gpu.fp32", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::NotRecorded);
}

#[test]
fn storage_is_judged_only_on_storage() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = vec![
        tele_dev(Some(caps((5, 16), (5, 16)))),
        storage_info(json!([
            {"pcie": {"max_gen": 4, "max_width": 4}},
            {"pcie": {"max_gen": 3, "max_width": 4}},
            {"pcie": null}
        ])),
    ];
    ev.push(iteration(0, &[("pcie_gen", 4.0), ("pcie_width", 4.0)]));
    ev.push(iteration(1, &[("pcie_gen", 3.0), ("pcie_width", 4.0)]));
    let id = record_as(&mut store, "storage.throughput", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.subject, LinkSubject::Storage { drives: 3 });
    assert_eq!((h.caps.slot_max_gen, h.caps.slot_max_width), (None, None));
    assert_eq!((h.caps.device_max_gen, h.caps.device_max_width), (Some(3), Some(4)));
    assert_eq!(h.verdict, LinkVerdict::AtCapability);
}

#[test]
fn storage_below_capability() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = vec![
        storage_info(json!([{"pcie": {"max_gen": 4, "max_width": 4}}])),
        iteration(0, &[("pcie_gen", 3.0), ("pcie_width", 4.0)]),
    ];
    let id = record_as(&mut store, "storage.throughput", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::BelowCapability);
    assert!(h.warning().unwrap().contains("(the slot may be the limit)"));
}

#[test]
fn gpu_pcie_throughput_percent_of_theoretical() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[1.0, 5.0], 16.0));
    ev.push(iteration(0, &[("result.h2d_gbs", 50.0), ("result.bidir_gbs", 52.0)]));
    ev.push(iteration(1, &[("result.h2d_gbs", 52.0), ("result.bidir_gbs", 52.0)]));
    let id = record_as(&mut store, "gpu.pcie", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.throughput.len(), 2);
    let h2d = &h.throughput[0];
    assert_eq!(h2d.name, "h2d");
    assert!((h2d.gbs - 51.0).abs() < 1e-9);
    assert!((h2d.pct.unwrap() - 80.93).abs() < 0.01);
    let bidir = &h.throughput[1];
    assert_eq!(bidir.name, "bidir");
    assert!((bidir.theoretical_gbs.unwrap() - 63.02).abs() < 0.01);
    assert!((bidir.pct.unwrap() - 82.52).abs() < 0.01);
    assert!(h.throughput_lines()[0].starts_with("h2d mean 51.00 GB/s = 81% of Gen5 x16"));
}

#[test]
fn cpu_run_has_no_link_health() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_as(&mut store, "cpu.int", Vec::new(), true);
    assert_eq!(store.link_health(id).unwrap(), None);
    let id = record_as(
        &mut store,
        "cpu.int",
        vec![RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 1, info: json!({"kind": "cpu"}) }],
        true,
    );
    assert_eq!(store.link_health(id).unwrap(), None);
}

fn sys_role(name: &str, workload: &str, first: u64, workers: u64) -> Value {
    json!({
        "role": name, "workload": workload, "version": "1", "first_worker": first, "workers": workers,
        "ops_unit": "ops", "params": {}
    })
}

fn sys_info(roles: Vec<Value>, info: Option<Value>) -> RunEvent {
    let mut w = json!({"roles": roles});
    if let Some(i) = info {
        w["info"] = i;
    }
    RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 1, info: w }
}

#[test]
fn sys_with_gpu_role_gets_link_health() {
    let mut store = Store::open_in_memory().unwrap();
    let gpu = json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": PCI, "luid": null});
    let roles = vec![sys_role("gpu", "gpu.power", 0, 1), sys_role("cpu", "cpu.heat", 1, 2)];
    let mut ev = vec![tele_dev(Some(caps((5, 16), (5, 16)))), sys_info(roles, Some(gpu))];
    ev.extend(link_ticks(&[1.0, 5.0, 5.0], 16.0));
    let id = record_as(&mut store, "sys.power", ev, true);
    let h = store.link_health(id).unwrap().expect("some");
    assert_eq!(h.verdict, LinkVerdict::AtCapability);
    assert_eq!((h.loaded_gen, h.loaded_width), (Some(5), Some(16)));
}

#[test]
fn sys_without_gpu_role_has_no_link_health() {
    let mut store = Store::open_in_memory().unwrap();
    let roles = vec![sys_role("cpu", "cpu.heat", 0, 1), sys_role("mem", "mem.stability", 1, 1)];
    let mut ev = vec![tele_dev(Some(caps((5, 16), (5, 16)))), sys_info(roles, None)];
    ev.extend(link_ticks(&[5.0, 5.0], 16.0));
    let id = record_as(&mut store, "sys.power", ev, true);
    assert_eq!(store.link_health(id).unwrap(), None);
}

#[test]
fn storage_without_nvme_drives_has_none() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_as(&mut store, "storage.throughput", vec![storage_info(json!([]))], true);
    assert_eq!(store.link_health(id).unwrap(), None);
}

#[test]
fn interrupted_gpu_run_still_has_link_health() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[5.0], 16.0));
    let id = record_as(&mut store, "gpu.fp32", ev, false);
    let h = store.link_health(id).unwrap().expect("some");
    assert_eq!(h.verdict, LinkVerdict::AtCapability);
}

#[test]
fn missing_run_is_not_found() {
    let store = Store::open_in_memory().unwrap();
    assert!(matches!(store.link_health(999), Err(StoreError::NotFound(_))));
}

fn gpu_run(store: &mut Store, workload: &str, label: &str, pcie_gen: Option<f64>) -> i64 {
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    if let Some(g) = pcie_gen {
        ev.extend(link_ticks(&[g], 16.0));
    }
    record_labelled(store, workload, Some(label), ev, true)
}

fn cmp_req(a: i64, b: i64) -> CompareRequest {
    CompareRequest {
        run_ids: vec![a, b],
        workload_id: None,
        labels: Vec::new(),
        mode: None,
        baseline: None,
        baseline_run: None,
        include_failed: false,
        allow_mixed: true,
    }
}

fn link_notes(notes: &[CompareNote]) -> Vec<&store::link_health::LinkChange> {
    notes
        .iter()
        .filter_map(|n| match n {
            CompareNote::LinkChanged(c) => Some(c),
            _ => None,
        })
        .collect()
}

#[test]
fn compare_notes_a_link_change() {
    let mut store = Store::open_in_memory().unwrap();
    let a = gpu_run(&mut store, "gpu.fp32", "A", Some(5.0));
    let b = gpu_run(&mut store, "gpu.fp32", "B", Some(4.0));
    let r = store.compare(&cmp_req(a, b)).expect("compare");
    let n = link_notes(&r.notes);
    assert_eq!(n.len(), 1, "{:?}", r.notes);
    assert_eq!(n[0].links, vec![("Gen5 x16".to_string(), vec![a]), ("Gen4 x16".to_string(), vec![b])]);
}

#[test]
fn compare_without_a_change_has_no_note() {
    let mut store = Store::open_in_memory().unwrap();
    let a = gpu_run(&mut store, "gpu.fp32", "A", Some(5.0));
    let b = gpu_run(&mut store, "gpu.fp32", "B", Some(5.0));
    assert!(link_notes(&store.compare(&cmp_req(a, b)).expect("compare").notes).is_empty());
    let c = gpu_run(&mut store, "gpu.fp32", "B", None);
    assert!(link_notes(&store.compare(&cmp_req(a, c)).expect("compare").notes).is_empty());
}

#[test]
fn regression_notes_a_link_change() {
    let mut store = Store::open_in_memory().unwrap();
    let a = gpu_run(&mut store, "gpu.fp32", "A", Some(5.0));
    let b = gpu_run(&mut store, "gpu.fp32", "B", Some(4.0));
    let r = store.regression(&cmp_req(a, b), &Default::default()).expect("regression");
    assert_eq!(link_notes(&r.notes).len(), 1, "{:?}", r.notes);
}

#[test]
fn track_notes_a_link_change() {
    let mut store = Store::open_in_memory().unwrap();
    gpu_run(&mut store, "gpu.fp32", DEFAULT_TRACK_LABEL, Some(5.0));
    gpu_run(&mut store, "gpu.fp32", DEFAULT_TRACK_LABEL, Some(4.0));
    let r = track(&store);
    assert_eq!(r.series.len(), 1);
    let note = r.series[0].link_note.as_deref().expect("note");
    assert!(note.starts_with("PCIe link under load differs between runs"), "{note}");
    let mut store = Store::open_in_memory().unwrap();
    gpu_run(&mut store, "gpu.fp32", DEFAULT_TRACK_LABEL, Some(5.0));
    gpu_run(&mut store, "gpu.fp32", DEFAULT_TRACK_LABEL, Some(5.0));
    let r = track(&store);
    assert_eq!(r.series.len(), 1);
    assert_eq!(r.series[0].link_note, None);
}

fn track(store: &Store) -> store::TrackReport {
    let req = TrackRequest {
        label: DEFAULT_TRACK_LABEL.into(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last: 0,
        max_age_days: None,
        now: chrono::Utc::now() + chrono::Duration::days(1),
    };
    store.track(&req, &analysis::longitudinal::LongParams::default()).expect("track")
}

#[test]
fn cpu_compare_has_no_link_note() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record_labelled(&mut store, "cpu.int", Some("A"), Vec::new(), true);
    let b = record_labelled(&mut store, "cpu.int", Some("B"), Vec::new(), true);
    assert!(link_notes(&store.compare(&cmp_req(a, b)).expect("compare").notes).is_empty());
}

// Partial per-iteration extras: a metric that only some iterations carry is aggregated over the iterations that have it.

#[test]
fn gpu_pcie_throughput_means_only_the_iterations_that_carry_the_metric() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[5.0], 16.0));
    ev.push(iteration(0, &[("result.h2d_gbs", 40.0), ("result.bidir_gbs", 50.0)]));
    ev.push(iteration(1, &[]));
    ev.push(iteration(2, &[("result.h2d_gbs", 60.0)]));
    ev.push(iteration(3, &[("other", 1.0)]));
    ev.push(iteration(4, &[("result.bidir_gbs", 54.0)]));
    let id = record_as(&mut store, "gpu.pcie", ev, true);
    let h = store.link_health(id).unwrap().expect("some");
    let gbs = |name: &str| h.throughput.iter().find(|t| t.name == name).map(|t| t.gbs);
    assert_eq!(h.throughput.len(), 2, "{:?}", h.throughput);
    assert!((gbs("h2d").unwrap() - 50.0).abs() < 1e-9, "{:?}", h.throughput);
    assert!((gbs("bidir").unwrap() - 52.0).abs() < 1e-9, "{:?}", h.throughput);
    // d2h is in no iteration: no row, no panic.
    assert_eq!(gbs("d2h"), None);
}

#[test]
fn storage_loaded_link_is_the_max_over_the_iterations_that_carry_it() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = vec![
        storage_info(json!([{"pcie": {"max_gen": 4, "max_width": 4}}])),
        iteration(0, &[("pcie_gen", 3.0)]),
        iteration(1, &[]),
        iteration(2, &[("pcie_gen", 4.0), ("other", 9.0)]),
        iteration(3, &[("pcie_width", 2.0)]),
        iteration(4, &[("pcie_width", 4.0)]),
        iteration(5, &[("pcie_gen", 2.0)]),
    ];
    let id = record_as(&mut store, "storage.throughput", ev, true);
    let h = store.link_health(id).unwrap().expect("some");
    assert_eq!((h.loaded_gen, h.loaded_width), (Some(4), Some(4)));
    assert_eq!(h.verdict, LinkVerdict::AtCapability);
}

/// A storage run whose link extras sit in `gen_at` / `width_at` iterations only (`n` iterations in all); every other
/// iteration carries nothing the link code reads.
fn storage_run(store: &mut Store, label: &str, link: (f64, f64), gen_at: &[u64], width_at: &[u64], n: u64) -> i64 {
    let mut ev = vec![storage_info(json!([{"pcie": {"max_gen": 4, "max_width": 4}}]))];
    for i in 0..n {
        let mut extras: Vec<(&str, f64)> = Vec::new();
        if gen_at.contains(&i) {
            extras.push(("pcie_gen", link.0));
        }
        if width_at.contains(&i) {
            extras.push(("pcie_width", link.1));
        }
        if extras.is_empty() {
            extras.push(("nvme_temp_c", 40.0 + i as f64));
        }
        ev.push(iteration(i, &extras));
    }
    record_labelled(store, "storage.throughput", Some(label), ev, true)
}

#[test]
fn storage_link_change_with_partial_extras_equals_the_same_runs_with_full_extras() {
    // (link of run A, link of run B, a change is expected)
    for (a_link, b_link, changed) in [((4.0, 4.0), (3.0, 4.0), true), ((4.0, 4.0), (4.0, 4.0), false)] {
        let mut store = Store::open_in_memory().unwrap();
        let every: Vec<u64> = (0..6).collect();
        let (pa, pb) = (
            storage_run(&mut store, "A", a_link, &[1, 4], &[0, 5], 6),
            storage_run(&mut store, "B", b_link, &[3], &[2, 4], 6),
        );
        let (fa, fb) = (
            storage_run(&mut store, "A", a_link, &every, &every, 6),
            storage_run(&mut store, "B", b_link, &every, &every, 6),
        );
        let partial = store.link_change(&[pa, pb]).unwrap();
        let full = store.link_change(&[fa, fb]).unwrap();
        let texts = |c: &Option<store::link_health::LinkChange>| {
            c.as_ref().map(|c| c.links.iter().map(|(t, ids)| (t.clone(), ids.len())).collect::<Vec<_>>())
        };
        assert_eq!(texts(&partial), texts(&full), "{partial:?} vs {full:?}");
        assert_eq!(partial.is_some(), changed, "{partial:?}");
        if changed {
            assert_eq!(partial.unwrap().links, vec![("Gen4 x4".to_string(), vec![pa]), ("Gen3 x4".to_string(), vec![pb])]);
        }
    }
}

#[test]
fn storage_link_change_ignores_a_run_that_has_only_one_of_gen_and_width() {
    let mut store = Store::open_in_memory().unwrap();
    let a = storage_run(&mut store, "A", (4.0, 4.0), &[0], &[1], 3);
    // Gen only, no width anywhere: a partial link is never a change.
    let b = storage_run(&mut store, "B", (3.0, 4.0), &[0, 2], &[], 3);
    assert_eq!(store.link_change(&[a, b]).unwrap(), None);
}

// Why a link was not recorded, and per-drive judgement of a spanned storage volume.

#[test]
fn not_recorded_reason_gpu_without_any_sensor_devices() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_as(&mut store, "gpu.fp32", vec![gpu_info(Some(PCI))], true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::NotRecorded);
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::NoSensorData));
    assert!(
        h.summary_line().contains("not recorded under load (no GPU sensor data: NVML unavailable or sensors off)"),
        "{}",
        h.summary_line()
    );
    // An empty device list says the same.
    let id = record_as(
        &mut store,
        "gpu.fp32",
        vec![RunEvent::TelemetryDevices { t_ns: 0, devices: Vec::new() }, gpu_info(Some(PCI))],
        true,
    );
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::NoSensorData));
}

#[test]
fn not_recorded_reason_gpu_with_no_matching_sensor() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = gpu_events(Some(caps((5, 16), (5, 16))), Some("00000000:0A:00.0"));
    let id = record_as(&mut store, "gpu.fp32", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::NoMatchingSensor));
    assert!(h.summary_line().contains("not recorded under load (no NVML sensor matched this GPU)"), "{}", h.summary_line());
}

#[test]
fn not_recorded_reason_gpu_matched_without_link_rows_is_no_samples() {
    let mut store = Store::open_in_memory().unwrap();
    // The Recorder always writes the "pcie" key (null when the driver knew nothing), so both are NoSamples.
    for pcie in [Some(caps((5, 16), (5, 16))), None] {
        let id = record_as(&mut store, "gpu.fp32", gpu_events(pcie, Some(PCI)), true);
        let h = store.link_health(id).unwrap().unwrap();
        assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::NoSamples));
        assert!(h.summary_line().contains("not recorded under load (no usable link reading under load)"));
    }
    // Rows that `norm` rejects (0) are no usable reading either.
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[0.0], 0.0));
    let id = record_as(&mut store, "gpu.fp32", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::NoSamples));
}

#[test]
fn not_recorded_reason_gpu_entry_without_a_pcie_key_predates_link_capture() {
    let telemetry = |entry: Value| json!({"telemetry": [entry], "workload": {"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": PCI, "luid": null}});
    let entry = json!({"provider": "nvml", "channel_prefix": "nvml.gpu0_", "name": "RTX", "pci_bus_id": PCI});
    let t = link_target(&telemetry(entry.clone())).expect("gpu target");
    assert_eq!(t.not_recorded, NotRecordedReason::BeforeLinkCapture);
    let h = assess(&t, None, None, &[]);
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::BeforeLinkCapture));
    assert!(h.summary_line().contains("(recorded before Stressbench captured the PCIe link)"));
    // The key present as null is not "before link capture".
    let mut with_null = entry;
    with_null["pcie"] = Value::Null;
    assert_eq!(link_target(&telemetry(with_null)).unwrap().not_recorded, NotRecordedReason::NoSamples);
}

#[test]
fn not_recorded_reason_storage_old_run_and_unreadable_link() {
    let mut store = Store::open_in_memory().unwrap();
    let old = vec![storage_info(json!([{"disk": 1, "model": "A"}, {"disk": 2, "model": "B"}]))];
    let id = record_as(&mut store, "storage.throughput", old, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::NotRecorded);
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::BeforeLinkCapture));
    assert!(h.summary_line().contains("(recorded before Stressbench captured the PCIe link)"));
    let unreadable = vec![storage_info(json!([{"disk": 1, "pcie": null}, {"disk": 2, "pcie": null}]))];
    let id = record_as(&mut store, "storage.throughput", unreadable, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::LinkUnreadable));
    assert!(h.summary_line().contains("(the drive's PCIe link could not be read)"));
    // A readable link whose iterations carry no link extras: capture was set up, nothing arrived.
    let none = vec![storage_info(json!([{"disk": 1, "pcie": {"max_gen": 4, "max_width": 4}}])), iteration(0, &[])];
    let id = record_as(&mut store, "storage.throughput", none, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::NoSamples));
}

#[test]
fn a_recorded_link_has_no_reason_or_drives_in_its_json() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_events(Some(caps((5, 16), (5, 16))), Some(PCI));
    ev.extend(link_ticks(&[5.0], 16.0));
    let id = record_as(&mut store, "gpu.fp32", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.not_recorded_reason, None);
    let v = serde_json::to_value(&h).unwrap();
    assert!(v.get("not_recorded_reason").is_none() && v.get("drives").is_none(), "{v}");
    // A not-recorded one names the reason as a PascalCase string, like the verdict.
    let id = record_as(&mut store, "gpu.fp32", vec![gpu_info(Some(PCI))], true);
    let v = serde_json::to_value(store.link_health(id).unwrap().unwrap()).unwrap();
    assert_eq!(v["verdict"], "NotRecorded");
    assert_eq!(v["not_recorded_reason"], "NoSensorData");
    assert!(v.get("drives").is_none());
}

/// Disk 1 can do Gen4 x4, disk 2 only Gen3 x4.
fn two_drives() -> RunEvent {
    storage_info(json!([
        {"disk": 1, "model": "Fast", "pcie": {"max_gen": 4, "max_width": 4}},
        {"disk": 2, "model": "Slow", "pcie": {"max_gen": 3, "max_width": 4}}
    ]))
}

#[test]
fn a_degraded_drive_is_not_hidden_behind_the_lowest_maximum() {
    let mut store = Store::open_in_memory().unwrap();
    let both = [
        ("pcie_gen", 3.0),
        ("pcie_width", 4.0),
        ("pcie_gen_d1", 3.0),
        ("pcie_width_d1", 4.0),
        ("pcie_gen_d2", 3.0),
        ("pcie_width_d2", 4.0),
    ];
    let id = record_as(&mut store, "storage.throughput", vec![two_drives(), iteration(0, &both)], true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::BelowCapability);
    assert_eq!(h.drives.len(), 2);
    assert_eq!(h.drives[0].verdict, LinkVerdict::BelowCapability);
    assert_eq!(h.drives[1].verdict, LinkVerdict::AtCapability);
    assert_eq!((h.drives[0].disk, h.drives[0].model.as_str()), (Some(1), "Fast"));
    assert_eq!((h.drives[0].loaded_gen, h.drives[0].loaded_width), (Some(3), Some(4)));
    let w = h.warning().unwrap();
    assert!(w.contains("PhysicalDrive1 (") && w.contains("Gen3 x4 vs Gen4 x4"), "{w}");
    assert!(!w.contains("PhysicalDrive2"), "{w}");
    // The caps stay the lowest maximum and the summary line is unchanged.
    assert_eq!((h.caps.device_max_gen, h.caps.device_max_width), (Some(3), Some(4)));
    assert_eq!(h.summary_line(), "PCIe link (2 NVMe drives): Gen3 x4 under load · drive max Gen3 x4");
    let v = serde_json::to_value(&h).unwrap();
    assert_eq!(v["drives"][0]["verdict"], "BelowCapability");
    assert_eq!(v["drives"][0]["loaded_gen"], 3);
    assert!(v.get("not_recorded_reason").is_none());
}

#[test]
fn an_older_two_drive_run_with_only_aggregate_extras_keeps_todays_verdict() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = vec![two_drives(), iteration(0, &[("pcie_gen", 3.0), ("pcie_width", 4.0)])];
    let id = record_as(&mut store, "storage.throughput", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::AtCapability);
    assert!(h.drives.is_empty());
    assert_eq!(h.warning(), None);
    let v = serde_json::to_value(&h).unwrap();
    assert!(v.get("drives").is_none());
}

#[test]
fn per_drive_extras_in_some_iterations_only_take_the_max_of_the_present_values() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = vec![
        two_drives(),
        iteration(0, &[("pcie_gen_d1", 2.0), ("pcie_gen", 2.0)]),
        iteration(1, &[("nvme_temp_c", 40.0)]),
        iteration(2, &[("pcie_gen_d1", 3.0), ("pcie_width_d2", 4.0)]),
        iteration(3, &[("pcie_gen_d2", 3.0), ("pcie_width_d1", 2.0), ("pcie_width", 4.0)]),
        // Not disk numbers: ignored, and `_` must not act as a wildcard.
        iteration(4, &[("pcie_gen_dx", 9.0), ("pcie_gen_d", 9.0), ("pcieXgenXd1", 9.0), ("pcie_gen_d1x", 9.0)]),
    ];
    let id = record_as(&mut store, "storage.throughput", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.drives.len(), 2);
    assert_eq!((h.drives[0].loaded_gen, h.drives[0].loaded_width), (Some(3), Some(2)));
    assert_eq!((h.drives[1].loaded_gen, h.drives[1].loaded_width), (Some(3), Some(4)));
    assert_eq!(h.drives[0].verdict, LinkVerdict::BelowCapability);
    assert_eq!(h.drives[1].verdict, LinkVerdict::AtCapability);
    assert_eq!(h.verdict, LinkVerdict::BelowCapability);
}

#[test]
fn a_single_drive_with_per_drive_extras_warns_with_todays_text() {
    let mut store = Store::open_in_memory().unwrap();
    let one = storage_info(json!([{"disk": 1, "model": "Fast", "pcie": {"max_gen": 4, "max_width": 4}}]));
    let ev = vec![
        one,
        iteration(0, &[("pcie_gen", 3.0), ("pcie_width", 4.0), ("pcie_gen_d1", 3.0), ("pcie_width_d1", 4.0)]),
    ];
    let id = record_as(&mut store, "storage.throughput", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::BelowCapability);
    assert_eq!(
        h.warning().unwrap(),
        "NVMe link ran below the drive's capability under load: Gen3 x4 vs Gen4 x4 (the slot may be the limit)."
    );
}

#[test]
fn per_drive_mode_with_an_unknown_maximum_is_capability_unknown() {
    let mut store = Store::open_in_memory().unwrap();
    // Disk 1 reports no maximum but has readings; disk 2 (Gen3 x4) has no per-drive readings. The aggregate (Gen2 x2)
    // would be Below the lowest maximum under the old cross-drive check.
    let drives = storage_info(json!([
        {"disk": 1, "model": "U", "pcie": {"max_gen": null, "max_width": null}},
        {"disk": 2, "model": "V", "pcie": {"max_gen": 3, "max_width": 4}}
    ]));
    let ev = vec![
        drives,
        iteration(0, &[("pcie_gen", 2.0), ("pcie_width", 2.0), ("pcie_gen_d1", 4.0), ("pcie_width_d1", 4.0)]),
    ];
    let id = record_as(&mut store, "storage.throughput", ev, true);
    let h = store.link_health(id).unwrap().unwrap();
    assert_eq!(h.verdict, LinkVerdict::CapabilityUnknown);
    assert_eq!(h.drives[0].verdict, LinkVerdict::CapabilityUnknown);
    assert_eq!(h.drives[1].verdict, LinkVerdict::NotRecorded);
    assert_eq!(h.warning(), None);
}

#[test]
fn link_change_does_not_need_the_per_drive_extras() {
    let mut store = Store::open_in_memory().unwrap();
    let run = |store: &mut Store, g: f64| {
        let extras = [("pcie_gen", g), ("pcie_width", 4.0), ("pcie_gen_d1", g), ("pcie_gen_d2", g)];
        record_as(store, "storage.throughput", vec![two_drives(), iteration(0, &extras)], true)
    };
    let (a, b) = (run(&mut store, 4.0), run(&mut store, 3.0));
    let c = store.link_change(&[a, b]).unwrap().expect("change");
    assert_eq!(c.links, vec![("Gen4 x4".to_string(), vec![a]), ("Gen3 x4".to_string(), vec![b])]);
}
