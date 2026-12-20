//! Average power of compared runs: subjects by workload, the work window, missing readings, computed on read.
use chrono::Utc;
use engine::{IterationRecord, PartSummary, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use store::compare::{CompareReport, CompareRequest, headline_table, power_table};
use store::{POWER_GPU_NOT_MATCHED, POWER_NO_GPU, POWER_NO_SENSOR, POWER_TOO_FEW, PowerSubject, Store};
use telemetry::{ChannelDesc, ChannelKind, Reading};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

const MS: u64 = 1_000_000;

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

fn chan(id: &str) -> ChannelDesc {
    ChannelDesc { id: id.into(), name: id.into(), unit: "W".into(), kind: ChannelKind::PowerW }
}

fn cpu_channels() -> Vec<ChannelDesc> {
    vec![chan("synthetic.package_power")]
}

/// `count` iterations of `dur_ms` that start every `period_ms` from `start_ms` (ops 1, worker 0, repeat 0).
fn rows(start_ms: u64, count: u64, period_ms: u64, dur_ms: u64, first_index: u64) -> Vec<RunEvent> {
    (0..count)
        .map(|i| {
            RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: 0,
                index: first_index + i,
                t_start_ns: (start_ms + i * period_ms) * MS,
                duration_ns: dur_ms * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: None,
            })
        })
        .collect()
}

/// A row without work (ops 0): a wait or idle phase of a benchmark.
fn wait_row(start_ms: u64, dur_ms: u64, index: u64) -> RunEvent {
    RunEvent::Iteration(IterationRecord {
        repeat: 0,
        worker: 0,
        index,
        t_start_ns: start_ms * MS,
        duration_ns: dur_ms * MS,
        ops: 0,
        bytes: 0,
        extra: Vec::new(),
        lp: None,
    })
}

/// 500 ms telemetry ticks up to `until_ms`. A channel reads `hi` when the whole tick interval lies in one of the
/// `work` intervals (ms) and `lo` otherwise: the average over the work is exactly `hi`, and any idle or straddling
/// interval that counted would pull it towards `lo`.
fn ticks(channels: &[(&str, f64, f64)], work: &[(u64, u64)], until_ms: u64) -> Vec<RunEvent> {
    let inside = |a: u64, b: u64| work.iter().any(|&(s, e)| a >= s && b <= e);
    (0..=until_ms / 500)
        .map(|k| {
            let t = k * 500;
            let readings = channels
                .iter()
                .map(|(c, hi, lo)| Reading {
                    channel: (*c).into(),
                    value: if k > 0 && inside(t - 500, t) { *hi } else { *lo },
                })
                .collect();
            RunEvent::Telemetry { t_ns: t * MS, readings }
        })
        .collect()
}

fn started(workload_id: &str, label: &str, channels: Vec<ChannelDesc>) -> RunEvent {
    started_as(Mode::Stress, workload_id, label, channels)
}

fn started_as(mode: Mode, workload_id: &str, label: &str, channels: Vec<ChannelDesc>) -> RunEvent {
    let mut spec = RunSpec::new(workload_id, mode);
    spec.label = Some(label.into());
    RunEvent::Started {
        run_id: uuid::Uuid::new_v4(),
        started_at: Utc::now(),
        spec,
        descriptor: descriptor(workload_id),
        resolved_params: json!({}),
        threads: 1,
        channels,
        system: SystemInfo::default(),
        affinity: Vec::new(),
        cycle: Vec::new(),
    }
}

fn finished(repeats: Vec<RepeatSummary>) -> RunEvent {
    RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 30_000 * MS,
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

fn record(store: &mut Store, started: RunEvent, events: Vec<RunEvent>) -> i64 {
    record_with(store, started, events, Vec::new())
}

fn record_with(store: &mut Store, started: RunEvent, events: Vec<RunEvent>, repeats: Vec<RepeatSummary>) -> i64 {
    let mut rec = store.recorder();
    let id = rec.record(&started).expect("started").expect("id");
    for ev in &events {
        rec.record(ev).expect("event");
    }
    rec.record(&finished(repeats)).expect("finished");
    rec.finish().expect("finish");
    id
}

/// A stress run of `workload_id` with the given channel and a 10 s block of back-to-back work from 1 s (30 W idle
/// before and after, `watts` during the work).
fn plain_run(store: &mut Store, workload_id: &str, label: &str, channels: Vec<ChannelDesc>, watts: f64) -> i64 {
    let mut ev = rows(1_000, 100, 100, 100, 0);
    ev.extend(ticks(&[("synthetic.package_power", watts, 30.0)], &[(1_000, 11_000)], 12_000));
    record(store, started(workload_id, label, channels), ev)
}

fn compare_labels(store: &Store, workload: &str, labels: &[&str]) -> CompareReport {
    let req = CompareRequest {
        labels: labels.iter().map(|l| l.to_string()).collect(),
        workload_id: Some(workload.into()),
        ..Default::default()
    };
    store.compare(&req).unwrap_or_else(|e| panic!("{:?}", e.error))
}

fn watts_of(r: &CompareReport, group: usize, k: usize) -> Result<f64, String> {
    r.groups[group].power[k].watts.clone()
}

// ---- the work window ----

#[test]
fn verify_gaps_between_iterations_count_as_work_and_a_long_idle_does_not() {
    let mut store = Store::open_in_memory().unwrap();
    // 71 rows of 100 ms every 140 ms (a 40 ms verify gap) from 1 s: work until 10.9 s; a 2 s idle (ticks at 30 W);
    // 71 more rows from 12.9 s until 22.8 s.
    let mut ev = rows(1_000, 71, 140, 100, 0);
    ev.extend(rows(12_900, 71, 140, 100, 71));
    ev.extend(ticks(&[("synthetic.package_power", 100.0, 30.0)], &[(1_000, 10_900), (12_900, 22_800)], 23_500));
    let id = record(&mut store, started("cpu.mock", "a", cpu_channels()), ev);
    let p = store.run_power(id).unwrap();
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].subject, PowerSubject::CpuPackage);
    assert_eq!(p[0].channel.as_deref(), Some("synthetic.package_power"));
    let w = p[0].watts.clone().expect("a reading");
    assert!((w - 100.0).abs() < 1e-9, "{w}");
}

#[test]
fn gaps_longer_than_the_window_leave_too_few_samples() {
    let mut store = Store::open_in_memory().unwrap();
    // 100 ms rows every 400 ms: a 300 ms gap everywhere, so no 500 ms tick interval lies inside a work interval.
    let mut ev = rows(0, 50, 400, 100, 0);
    ev.extend(ticks(&[("synthetic.package_power", 100.0, 100.0)], &[(0, 20_000)], 20_000));
    let id = record(&mut store, started("cpu.mock", "a", cpu_channels()), ev);
    let p = store.run_power(id).unwrap();
    assert_eq!(p[0].watts, Err(POWER_TOO_FEW.to_string()));
}

#[test]
fn a_run_without_iterations_has_no_measured_work() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = ticks(&[("synthetic.package_power", 100.0, 100.0)], &[(0, 5_000)], 5_000);
    let id = record(&mut store, started("cpu.mock", "a", cpu_channels()), ev);
    assert_eq!(store.run_power(id).unwrap()[0].watts, Err(store::POWER_NO_WORK.to_string()));
}

// ---- a: the delta ----

#[test]
fn compare_reports_the_power_change_vs_the_baseline_without_the_idle_samples() {
    let mut store = Store::open_in_memory().unwrap();
    let (stock, uv) = (
        plain_run(&mut store, "cpu.mock", "stock", cpu_channels(), 100.0),
        plain_run(&mut store, "cpu.mock", "uv", cpu_channels(), 90.0),
    );
    let r = compare_labels(&store, "cpu.mock", &["stock", "uv"]);
    assert_eq!(r.groups[0].power.len(), 1);
    assert_eq!(watts_of(&r, 0, 0), Ok(100.0));
    assert!((watts_of(&r, 1, 0).unwrap() - 90.0).abs() < 1e-9);
    assert_eq!(r.groups[0].power[0].vs_baseline_pct, None);
    let pct = r.groups[1].power[0].vs_baseline_pct.expect("a change");
    assert!((pct + 10.0).abs() < 1e-9, "{pct}");
    assert_eq!(r.groups[1].power[0].runs.len(), 1);
    assert_eq!(r.groups[1].power[0].runs[0].0, uv);
    assert_ne!(stock, uv);
    let (head, rows) = power_table(&r).expect("a stress power table");
    assert_eq!(head, ["power", "stock", "uv", "vs baseline (uv)"]);
    assert_eq!(rows, [["CPU package", "100 W", "90.0 W", "-10.00%"]]);
    // A stress report has no headline table.
    assert!(headline_table(&r).is_none());
}

#[test]
fn one_group_shows_its_power_without_a_change_column() {
    let mut store = Store::open_in_memory().unwrap();
    plain_run(&mut store, "cpu.mock", "solo", cpu_channels(), 55.0);
    let r = compare_labels(&store, "cpu.mock", &["solo"]);
    let (head, rows) = power_table(&r).expect("a power table");
    assert_eq!(head, ["power", "solo"]);
    assert_eq!(rows, [["CPU package", "55.0 W"]]);
}

#[test]
fn the_power_of_a_group_of_runs_is_the_mean_of_its_runs() {
    let mut store = Store::open_in_memory().unwrap();
    plain_run(&mut store, "cpu.mock", "x", cpu_channels(), 100.0);
    plain_run(&mut store, "cpu.mock", "x", cpu_channels(), 110.0);
    plain_run(&mut store, "cpu.mock", "y", cpu_channels(), 105.0);
    let r = compare_labels(&store, "cpu.mock", &["x", "y"]);
    assert!((watts_of(&r, 0, 0).unwrap() - 105.0).abs() < 1e-9);
    assert_eq!(r.groups[0].power[0].runs.len(), 2);
    assert!(r.groups[1].power[0].vs_baseline_pct.unwrap().abs() < 1e-9);
}

// ---- b: the GPU channel ----

fn gpu_devices(stressed_pci: &str) -> Vec<RunEvent> {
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
            info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": stressed_pci, "luid": null}),
        },
    ]
}

fn gpu_channels() -> Vec<ChannelDesc> {
    ["nvml.gpu0_power", "nvml.gpu1_power", "nvml.gpu1_power_limit", "amd.package_power"].map(chan).to_vec()
}

#[test]
fn a_gpu_run_reads_the_power_channel_of_the_stressed_gpu_only() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_devices("00000000:0A:00.0");
    ev.extend(rows(1_000, 100, 100, 100, 0));
    let channels = [
        ("nvml.gpu0_power", 50.0, 10.0),
        ("nvml.gpu1_power", 200.0, 20.0),
        ("nvml.gpu1_power_limit", 300.0, 300.0),
        ("amd.package_power", 77.0, 7.0),
    ];
    ev.extend(ticks(&channels, &[(1_000, 11_000)], 12_000));
    let id = record(&mut store, started("gpu.mock", "g", gpu_channels()), ev);
    let p = store.run_power(id).unwrap();
    assert_eq!(p.len(), 1, "{p:?}");
    assert_eq!(p[0].subject, PowerSubject::Gpu);
    assert_eq!(p[0].channel.as_deref(), Some("nvml.gpu1_power"));
    assert!((p[0].watts.clone().unwrap() - 200.0).abs() < 1e-9, "{p:?}");
}

#[test]
fn a_gpu_that_matches_no_sensor_says_so() {
    let mut store = Store::open_in_memory().unwrap();
    // A valid PCI address that no telemetry device has: the stressed GPU has no sensor.
    let mut ev = gpu_devices("00000000:3F:00.0");
    ev.extend(rows(1_000, 100, 100, 100, 0));
    ev.extend(ticks(&[("nvml.gpu1_power", 200.0, 20.0)], &[(1_000, 11_000)], 12_000));
    let id = record(&mut store, started("gpu.mock", "g", gpu_channels()), ev);
    let p = store.run_power(id).unwrap();
    assert_eq!((p[0].channel.clone(), p[0].watts.clone()), (None, Err(POWER_GPU_NOT_MATCHED.to_string())));
    // No devices at all: the same.
    let id = record(&mut store, started("gpu.mock", "h", gpu_channels()), rows(1_000, 100, 100, 100, 0));
    assert_eq!(store.run_power(id).unwrap()[0].watts, Err(POWER_GPU_NOT_MATCHED.to_string()));
}

#[test]
fn a_matched_gpu_without_a_power_channel_has_no_sensor() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_devices("00000000:0A:00.0");
    ev.extend(rows(1_000, 100, 100, 100, 0));
    let id = record(&mut store, started("gpu.mock", "g", vec![chan("nvml.gpu1_power_limit")]), ev);
    let p = store.run_power(id).unwrap();
    assert_eq!(p[0].channel.as_deref(), Some("nvml.gpu1_power"));
    assert_eq!(p[0].watts, Err(POWER_NO_SENSOR.to_string()));
}

#[test]
fn an_unreadable_channel_list_means_no_sensor_for_every_subject() {
    let db = TempDb(std::env::temp_dir().join(format!("stressbench-power-{}.db", uuid::Uuid::new_v4())));
    let mut store = Store::open(&db.0).unwrap();
    let mut ev = sys_roles(true);
    ev.extend(rows(1_000, 100, 100, 100, 0));
    let id = record(&mut store, started("sys.mock", "s", sys_channels()), ev);
    let raw = rusqlite::Connection::open(&db.0).unwrap();
    raw.execute("UPDATE runs SET channels_json = 'not json' WHERE id = ?1", [id]).unwrap();
    let p = store.run_power(id).unwrap();
    assert_eq!(p.iter().map(|x| x.subject).collect::<Vec<_>>(), [PowerSubject::CpuPackage, PowerSubject::Gpu]);
    assert!(p.iter().all(|x| x.watts == Err(POWER_NO_SENSOR.to_string()) && x.channel.is_none()), "{p:?}");
}

// ---- c: a missing reading ----

#[test]
fn a_missing_reading_on_either_side_is_a_dash_and_no_change() {
    let mut store = Store::open_in_memory().unwrap();
    plain_run(&mut store, "cpu.mock", "none", Vec::new(), 100.0);
    plain_run(&mut store, "cpu.mock", "some", cpu_channels(), 90.0);
    for labels in [["none", "some"], ["some", "none"]] {
        let r = compare_labels(&store, "cpu.mock", &labels);
        let none = labels.iter().position(|l| *l == "none").unwrap();
        let some = 1 - none;
        assert_eq!(watts_of(&r, none, 0), Err(POWER_NO_SENSOR.to_string()), "{labels:?}");
        assert!(watts_of(&r, some, 0).is_ok());
        assert!(r.groups.iter().all(|g| g.power[0].vs_baseline_pct.is_none()), "{labels:?}");
        let (_, rows) = power_table(&r).unwrap();
        assert_eq!(rows[0].iter().filter(|c| *c == "—").count(), 2, "{rows:?}");
        assert_eq!(rows[0].last().unwrap(), "—");
    }
}

#[test]
fn a_group_with_one_unreadable_run_has_no_reading() {
    let mut store = Store::open_in_memory().unwrap();
    plain_run(&mut store, "cpu.mock", "x", cpu_channels(), 100.0);
    plain_run(&mut store, "cpu.mock", "x", Vec::new(), 100.0);
    plain_run(&mut store, "cpu.mock", "y", cpu_channels(), 90.0);
    let r = compare_labels(&store, "cpu.mock", &["x", "y"]);
    assert_eq!(watts_of(&r, 0, 0), Err(POWER_NO_SENSOR.to_string()));
    assert!(r.groups[0].power[0].runs[0].1.watts.is_ok());
    assert!(r.groups[1].power[0].vs_baseline_pct.is_none());
}

// ---- d: a benchmark ----

fn bench_repeat(i: u32) -> RepeatSummary {
    let def = analysis::bench::bench_def("bench.cpu").unwrap();
    let parts: Vec<PartSummary> = def
        .parts
        .iter()
        .map(|p| {
            let (id, version, variant) = p.reference;
            let row = analysis::score::reference_variant(id, version, variant).expect("a reference row");
            PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec: row.ops_per_sec }
        })
        .collect();
    let sum: f64 = parts.iter().map(|p| p.ops_per_sec).sum();
    RepeatSummary {
        repeat: i,
        wall_ns: 1,
        busy_ns: 1,
        ops: 1,
        bytes: 0,
        ops_per_sec: sum,
        iterations: 1,
        errors: 0,
        parts,
        skipped_parts: Vec::new(),
    }
}

/// A `bench.cpu` run: work 1 to 5 s, a 2 s wait phase (an ops-0 row), work 7 to 11 s; `watts` during the work and 40 W
/// otherwise.
fn bench_run(store: &mut Store, label: &str, watts: f64) -> i64 {
    let mut ev = rows(1_000, 40, 100, 100, 0);
    ev.push(wait_row(5_000, 2_000, 40));
    ev.extend(rows(7_000, 40, 100, 100, 41));
    ev.extend(ticks(&[("synthetic.package_power", watts, 40.0)], &[(1_000, 5_000), (7_000, 11_000)], 12_000));
    let st = started_as(Mode::Bench, "bench.cpu", label, cpu_channels());
    record_with(store, st, ev, (0..3).map(bench_repeat).collect())
}

#[test]
fn a_benchmark_shows_its_power_as_a_headline_row_and_skips_the_wait_phases() {
    let mut store = Store::open_in_memory().unwrap();
    bench_run(&mut store, "a", 100.0);
    bench_run(&mut store, "b", 80.0);
    let r = compare_labels(&store, "bench.cpu", &["a", "b"]);
    assert!((watts_of(&r, 0, 0).unwrap() - 100.0).abs() < 1e-9, "{:?}", r.groups[0].power);
    assert!((watts_of(&r, 1, 0).unwrap() - 80.0).abs() < 1e-9);
    let (head, rows) = headline_table(&r).expect("a headline table");
    assert_eq!(head[0], "headline");
    let row = rows.iter().find(|row| row[0].starts_with("Power (")).expect("a power row");
    assert_eq!(row, &["Power (CPU package)", "100 W", "80.0 W", "-20.00%"]);
    assert_eq!(row.len(), head.len());
    assert!(power_table(&r).is_none());
}

// ---- e: a composite run ----

fn sys_roles(with_gpu: bool) -> Vec<RunEvent> {
    let role = |name: &str, workload: &str, first: u64| {
        json!({
            "role": name, "workload": workload, "version": "1", "first_worker": first, "workers": 1,
            "ops_unit": "ops", "params": {}
        })
    };
    let (roles, info) = if with_gpu {
        (
            vec![role("gpu", "gpu.fp32", 0), role("cpu", "cpu.fp64", 1)],
            json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:0A:00.0", "luid": null}),
        )
    } else {
        (vec![role("cpu", "cpu.fp64", 0)], json!({"kind": "cpu"}))
    };
    let mut ev = gpu_devices("00000000:0A:00.0");
    ev.pop();
    ev.push(RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 1, info: json!({"roles": roles, "info": info}) });
    ev
}

fn sys_channels() -> Vec<ChannelDesc> {
    vec![chan("synthetic.package_power"), chan("nvml.gpu1_power")]
}

fn sys_run(store: &mut Store, label: &str, with_gpu: bool) -> i64 {
    let mut ev = sys_roles(with_gpu);
    ev.extend(rows(1_000, 100, 100, 100, 0));
    ev.extend(ticks(
        &[("synthetic.package_power", 100.0, 30.0), ("nvml.gpu1_power", 200.0, 20.0)],
        &[(1_000, 11_000)],
        12_000,
    ));
    record(store, started("sys.mock", label, sys_channels()), ev)
}

#[test]
fn a_composite_run_has_a_cpu_line_and_a_gpu_line_only_with_a_gpu_role() {
    let mut store = Store::open_in_memory().unwrap();
    let with = sys_run(&mut store, "gpu", true);
    let without = sys_run(&mut store, "nogpu", false);
    let p = store.run_power(with).unwrap();
    assert_eq!(p.iter().map(|x| x.subject).collect::<Vec<_>>(), [PowerSubject::CpuPackage, PowerSubject::Gpu]);
    assert_eq!(p[0].watts, Ok(100.0));
    assert!((p[1].watts.clone().unwrap() - 200.0).abs() < 1e-9);
    let p = store.run_power(without).unwrap();
    assert_eq!(p.iter().map(|x| x.subject).collect::<Vec<_>>(), [PowerSubject::CpuPackage]);
    // Compared on their own, the GPU-less run has one line; the other two.
    assert_eq!(compare_labels(&store, "sys.mock", &["nogpu"]).groups[0].power.len(), 1);
    assert_eq!(compare_labels(&store, "sys.mock", &["gpu"]).groups[0].power.len(), 2);
}

#[test]
fn a_comparison_of_runs_with_and_without_a_gpu_marks_the_one_without() {
    let mut store = Store::open_in_memory().unwrap();
    sys_run(&mut store, "gpu", true);
    sys_run(&mut store, "nogpu", false);
    let req = CompareRequest {
        labels: vec!["gpu".into(), "nogpu".into()],
        workload_id: Some("sys.mock".into()),
        allow_mixed: true,
        ..Default::default()
    };
    let r = store.compare(&req).unwrap_or_else(|e| panic!("{:?}", e.error));
    assert_eq!(r.groups[0].power.len(), 2);
    assert_eq!(r.groups[1].power[0].subject, PowerSubject::CpuPackage);
    assert!(r.groups[1].power[0].watts.is_ok());
    assert_eq!(r.groups[1].power[1].watts, Err(POWER_NO_GPU.to_string()));
    assert_eq!(r.groups[1].power[1].vs_baseline_pct, None);
    let (_, rows) = power_table(&r).unwrap();
    assert_eq!(rows[1], ["GPU", "200 W", "—", "—"]);
}

// ---- f: storage ----

#[test]
fn storage_runs_have_no_power_line() {
    let mut store = Store::open_in_memory().unwrap();
    plain_run(&mut store, "storage.mock", "a", cpu_channels(), 100.0);
    plain_run(&mut store, "storage.mock", "b", cpu_channels(), 90.0);
    assert!(store.run_power(1).unwrap().is_empty());
    let r = compare_labels(&store, "storage.mock", &["a", "b"]);
    assert!(r.groups.iter().all(|g| g.power.is_empty()));
    assert!(power_table(&r).is_none());
}

// ---- g: runs stored before this feature ----

struct TempDb(PathBuf);

impl Drop for TempDb {
    fn drop(&mut self) {
        for suffix in ["", "-wal", "-shm"] {
            let mut p = self.0.clone().into_os_string();
            p.push(suffix);
            let _ = std::fs::remove_file(PathBuf::from(p));
        }
    }
}

#[test]
fn a_run_stored_without_a_power_value_gets_one_on_read() {
    let db = TempDb(std::env::temp_dir().join(format!("stressbench-power-{}.db", uuid::Uuid::new_v4())));
    let ids: Vec<i64> = {
        let mut store = Store::open(&db.0).unwrap();
        vec![
            plain_run(&mut store, "cpu.mock", "stock", cpu_channels(), 100.0),
            plain_run(&mut store, "cpu.mock", "uv", cpu_channels(), 80.0),
        ]
    };
    let store = Store::open(&db.0).unwrap();
    for id in ids {
        let derived = store.get_run(id).unwrap().derived_json.expect("persisted derived_json");
        let v: Value = serde_json::from_str(&derived).unwrap();
        assert!(v.get("power").is_none(), "{derived}");
    }
    let r = compare_labels(&store, "cpu.mock", &["stock", "uv"]);
    assert_eq!(watts_of(&r, 0, 0), Ok(100.0));
    assert!((r.groups[1].power[0].vs_baseline_pct.unwrap() + 20.0).abs() < 1e-9);
}

// ---- h: the cache ----

#[test]
fn a_cached_compare_reads_each_run_once_and_flips_the_sign_with_the_baseline() {
    let mut store = Store::open_in_memory().unwrap();
    let a = plain_run(&mut store, "cpu.mock", "a", cpu_channels(), 100.0);
    let b = plain_run(&mut store, "cpu.mock", "b", cpu_channels(), 80.0);
    let req = |baseline: &str| CompareRequest {
        labels: vec!["a".into(), "b".into()],
        workload_id: Some("cpu.mock".into()),
        baseline: Some(baseline.into()),
        ..Default::default()
    };
    let mut cache = HashMap::new();
    let r1 = store.compare_cached(&req("a"), &mut cache).unwrap_or_else(|e| panic!("{:?}", e.error));
    assert_eq!(cache.len(), 2);
    assert!(cache.contains_key(&a) && cache.contains_key(&b));
    let pct_b = r1.groups[1].power[0].vs_baseline_pct.unwrap();
    assert!((pct_b + 20.0).abs() < 1e-9);
    // Another baseline with the untouched cache: the same W, the opposite direction (100 W vs 80 W is +25 %).
    let r0 = store.compare_cached(&req("b"), &mut cache).unwrap_or_else(|e| panic!("{:?}", e.error));
    assert_eq!(cache.len(), 2);
    assert_eq!((watts_of(&r0, 0, 0), watts_of(&r0, 1, 0)), (watts_of(&r1, 0, 0), watts_of(&r1, 1, 0)));
    assert!((r0.groups[0].power[0].vs_baseline_pct.unwrap() - 25.0).abs() < 1e-9);
    assert_eq!(r0.groups[1].power[0].vs_baseline_pct, None);
    // A reading placed in the cache is used as it is: nothing is read again.
    cache.get_mut(&b).unwrap()[0].watts = Ok(50.0);
    let r2 = store.compare_cached(&req("b"), &mut cache).unwrap_or_else(|e| panic!("{:?}", e.error));
    assert_eq!(cache.len(), 2);
    assert_eq!(r2.baseline, 1);
    assert_eq!(watts_of(&r2, 1, 0), Ok(50.0));
    assert_eq!(watts_of(&r2, 0, 0), Ok(100.0));
    assert!((r2.groups[0].power[0].vs_baseline_pct.unwrap() - 100.0).abs() < 1e-9);
    assert_eq!(r2.groups[1].power[0].vs_baseline_pct, None);
}

#[test]
fn a_compared_run_missing_from_the_cache_reads_as_failed_when_attached_by_hand() {
    let mut store = Store::open_in_memory().unwrap();
    plain_run(&mut store, "cpu.mock", "a", cpu_channels(), 100.0);
    plain_run(&mut store, "cpu.mock", "b", cpu_channels(), 80.0);
    let mut r = compare_labels(&store, "cpu.mock", &["a", "b"]);
    let only_a: HashMap<i64, Vec<store::RunPower>> = [(1, store.run_power(1).unwrap())].into();
    store::compare::attach_power(&mut r, &only_a);
    assert_eq!(watts_of(&r, 1, 0), Err(store::POWER_READ_FAILED.to_string()));
    assert_eq!(r.groups[1].power[0].vs_baseline_pct, None);
}

// ---- i: the streaming work tracker, channel samples and iteration metrics (headline figures) ----

fn row_of(repeat: u32, worker: u32, index: u64, start_ms: u64, dur_ms: u64, ops: u64, extra: &[(&str, f64)]) -> RunEvent {
    RunEvent::Iteration(IterationRecord {
        repeat,
        worker,
        index,
        t_start_ns: start_ms * MS,
        duration_ns: dur_ms * MS,
        ops,
        bytes: 0,
        extra: extra
            .iter()
            .map(|(n, v)| workload_api::Metric { name: (*n).into(), unit: "x".into(), value: *v })
            .collect(),
        lp: None,
    })
}

/// Rows of two workers (interleaved in time, in index order per worker): worker 0 works 1 000 to 1 300 ms and 3 000
/// to 3 200 ms (a gap well over 250 ms), worker 1 works 1 100 to 1 600 ms and has an ops-0 row at 5 000 ms.
fn two_worker_rows() -> Vec<RunEvent> {
    vec![
        row_of(0, 0, 0, 1_000, 100, 1, &[]),
        row_of(0, 0, 1, 1_150, 100, 1, &[]),
        row_of(0, 0, 2, 1_250, 50, 1, &[]),
        row_of(0, 0, 3, 3_000, 100, 1, &[]),
        row_of(0, 0, 4, 3_100, 100, 1, &[]),
        row_of(0, 1, 0, 1_100, 200, 1, &[]),
        row_of(0, 1, 1, 1_400, 200, 1, &[]),
        row_of(0, 1, 2, 5_000, 1_000, 0, &[]),
    ]
}

#[test]
fn work_tracker_gives_the_intervals_of_work_intervals() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record(&mut store, started("cpu.mock", "w", cpu_channels()), two_worker_rows());
    let from_store = store.work_intervals(id).unwrap();
    // Worker 0: [1000, 1300] and [3000, 3200]; worker 1: [1100, 1300] and [1400, 1600] (gap 100 ms merges); the
    // ops-0 row adds nothing.
    assert_eq!(from_store, [(1_000 * MS as i64, 1_600 * MS as i64), (3_000 * MS as i64, 3_200 * MS as i64)]);
    // The same rows pushed one by one, streams interleaved in arrival order.
    let mut t = store::WorkTracker::new();
    let push = |t: &mut store::WorkTracker, repeat, worker, start: i64, dur: i64, ops| {
        t.push(repeat, worker, start * MS as i64, dur * MS as i64, ops)
    };
    push(&mut t, 0, 0, 1_000, 100, 1);
    push(&mut t, 0, 1, 1_100, 200, 1);
    // work() does not consume: an intermediate read changes nothing.
    assert_eq!(t.work(), [(1_000 * MS as i64, 1_300 * MS as i64)]);
    push(&mut t, 0, 0, 1_150, 100, 1);
    push(&mut t, 0, 0, 1_250, 50, 1);
    push(&mut t, 0, 1, 1_400, 200, 1);
    push(&mut t, 0, 0, 3_000, 100, 1);
    push(&mut t, 0, 1, 5_000, 1_000, 0);
    push(&mut t, 0, 0, 3_100, 100, 1);
    assert_eq!(t.work(), from_store);
    // A negative duration counts as zero.
    let mut t = store::WorkTracker::new();
    t.push(0, 0, 100, -50, 1);
    assert_eq!(t.work(), [(100, 100)]);
}

#[test]
fn channel_samples_are_in_time_order_per_channel() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = vec![
        RunEvent::Telemetry { t_ns: 2_000 * MS, readings: vec![Reading { channel: "c".into(), value: 2.0 }] },
        RunEvent::Telemetry { t_ns: 500 * MS, readings: vec![Reading { channel: "c".into(), value: 0.5 }] },
        RunEvent::Telemetry {
            t_ns: 1_500 * MS,
            readings: vec![Reading { channel: "c".into(), value: 1.5 }, Reading { channel: "other".into(), value: 9.0 }],
        },
    ];
    let id = record(&mut store, started("cpu.mock", "s", vec![chan("c"), chan("other")]), ev);
    assert_eq!(
        store.channel_samples(id, "c").unwrap(),
        [(500 * MS as i64, 0.5), (1_500 * MS as i64, 1.5), (2_000 * MS as i64, 2.0)]
    );
    assert_eq!(store.channel_samples(id, "other").unwrap(), [(1_500 * MS as i64, 9.0)]);
    assert!(store.channel_samples(id, "absent").unwrap().is_empty());
}

#[test]
fn work_average_without_work_is_no_measured_work() {
    let samples = [(1_000, 5.0), (2_000, 5.0), (3_000, 5.0)];
    assert_eq!(store::work_average(&samples, &[]), Err(store::POWER_NO_WORK.to_string()));
    assert_eq!(store::work_average(&samples, &[(0, 10_000)]), Ok(5.0));
    assert_eq!(store::work_average(&samples[..1], &[(0, 10_000)]), Err(POWER_TOO_FEW.to_string()));
}

#[test]
fn iteration_metric_max_covers_all_repeats_and_workers() {
    let mut store = Store::open_in_memory().unwrap();
    let ev = vec![
        row_of(0, 0, 0, 0, 100, 1, &[("result.nvme_temp_c", 41.0), ("nvme_temp_c", 99.0)]),
        row_of(0, 1, 0, 0, 100, 1, &[("result.nvme_temp_c", 44.5)]),
        row_of(0, 0, 1, 100, 100, 1, &[("result.nvme_temp_c", 43.0), ("result.other", 500.0)]),
        row_of(1, 0, 0, 200, 100, 1, &[("result.nvme_temp_c", 47.0)]),
        row_of(1, 1, 0, 200, 100, 1, &[("result.nvme_temp_c", f64::NAN)]),
        row_of(1, 1, 1, 300, 100, 1, &[]),
    ];
    let id = record(&mut store, started("storage.mock", "m", Vec::new()), ev);
    assert_eq!(store.iteration_metric_max(id, "result.nvme_temp_c").unwrap(), Some(47.0));
    // The name is matched exactly: the unprefixed metric and a prefix of the name do not count.
    assert_eq!(store.iteration_metric_max(id, "nvme_temp_c").unwrap(), Some(99.0));
    assert_eq!(store.iteration_metric_max(id, "result.nvme").unwrap(), None);
    assert_eq!(store.iteration_metric_max(id, "result.other").unwrap(), Some(500.0));
    assert_eq!(store.iteration_metric_max(id, "result.absent").unwrap(), None);
    // A run whose iterations carry no extras at all.
    let plain = record(&mut store, started("storage.mock", "p", Vec::new()), rows(0, 3, 100, 100, 0));
    assert_eq!(store.iteration_metric_max(plain, "result.nvme_temp_c").unwrap(), None);
}
