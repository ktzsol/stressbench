use analysis::{RegressionKind, RegressionParams, Verdict};
use engine::{IterationRecord, LogicalProcessor, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::json;
use store::compare::{CompareNote, CompareRequest};
use store::{NoClockReason, RunPoints, Store};
use telemetry::Reading;
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

const MS: u64 = 1_000_000;

fn descriptor() -> Descriptor {
    Descriptor {
        id: "test.mock".into(),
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

/// Records a finished run with the given system, events and per-repeat ops/s; returns its id.
fn record(store: &mut Store, label: &str, system: engine::SystemInfo, events: Vec<RunEvent>, ops: &[f64]) -> i64 {
    record_as(store, "test.mock", label, system, events, ops)
}

fn record_as(
    store: &mut Store,
    workload_id: &str,
    label: &str,
    system: engine::SystemInfo,
    events: Vec<RunEvent>,
    ops: &[f64],
) -> i64 {
    let mut spec = RunSpec::new(workload_id, Mode::Bench);
    spec.label = Some(label.into());
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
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
        })
        .expect("started")
        .expect("id");
    for ev in &events {
        rec.record(ev).expect("event");
    }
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

const CLOCKS: [(&str, f64); 4] = [
    ("amd.core0_active_clock", 4000.0),
    ("amd.core1_active_clock", 4200.0),
    ("amd.core2_active_clock", 1000.0),
    ("other", 5.0),
];

fn points(store: &Store, id: i64) -> RunPoints {
    store.repeat_points(id).expect("points")
}

#[test]
fn clock_is_mean_of_active_cores_only() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, lp(0)));
    ev.extend(its(0, 1, 100, 800, lp(2)));
    let id = record(&mut store, "x", system(), ev, &[8200.0]);
    let p = points(&store, id);
    let r = &p.repeats[0];
    let c = r.clock.expect("clock");
    assert_eq!(c.mean_mhz, 4100.0);
    assert!(c.samples >= 4);
    assert_eq!((c.min_mhz, c.max_mhz), (4100.0, 4100.0));
    assert_eq!(r.ops_per_mhz, Some(8200.0 / 4100.0));
}

#[test]
fn core_cycling_averages_each_tick_over_its_active_core() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 450, lp(0)));
    ev.extend(its(0, 0, 450, 800, lp(2)));
    let id = record(&mut store, "x", system(), ev, &[100.0]);
    let c = points(&store, id).repeats[0].clock.expect("clock");
    assert!(c.mean_mhz > 4000.0 && c.mean_mhz < 4200.0, "{}", c.mean_mhz);
    assert_eq!((c.min_mhz, c.max_mhz), (4000.0, 4200.0));
}

#[test]
fn missing_clock_reasons() {
    let mut store = Store::open_in_memory().unwrap();
    let reason = |store: &Store, id: i64| points(store, id).repeats[0].clock.unwrap_err();

    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, None));
    let id = record(&mut store, "u", system(), ev, &[1.0]);
    assert_eq!(reason(&store, id), NoClockReason::Unpinned);

    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, lp(0)));
    let id = record(&mut store, "t", engine::SystemInfo::default(), ev, &[1.0]);
    assert_eq!(reason(&store, id), NoClockReason::NoTopology);
    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, lp(60)));
    let id = record(&mut store, "t2", system(), ev, &[1.0]);
    assert_eq!(reason(&store, id), NoClockReason::NoTopology);

    let mut ev = ticks(1000, &[("other", 1.0)]);
    ev.extend(its(0, 0, 100, 800, lp(0)));
    let id = record(&mut store, "c", system(), ev, &[1.0]);
    assert_eq!(reason(&store, id), NoClockReason::NoClockChannel);

    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 150, lp(0)));
    let id = record(&mut store, "s", system(), ev, &[1.0]);
    assert_eq!(reason(&store, id), NoClockReason::TooFewSamples);

    // repeat 1 is in the summary but has no iterations
    let mut ev = ticks(1000, &CLOCKS);
    ev.extend(its(0, 0, 100, 800, lp(0)));
    let id = record(&mut store, "n", system(), ev, &[1.0, 2.0]);
    let p = points(&store, id);
    assert!(p.repeats[0].clock.is_ok());
    assert_eq!(p.repeats[1].clock, Err(NoClockReason::NoIterations));
    assert_eq!(p.repeats[1].ops_per_mhz, None);
    assert_eq!(
        store::missing_clock_line(&p).unwrap(),
        format!("run {id}: no reference clock in 1/2 repeats (no iterations)")
    );
}

/// A run with two 700 ms repeats on core 0 (constant `mhz`) and the given ops/s per repeat.
fn two_repeat_run(store: &mut Store, label: &str, mhz: f64, ops: [f64; 2]) -> i64 {
    let mut ev = ticks(2000, &[("amd.core0_active_clock", mhz)]);
    ev.extend(its(0, 0, 100, 800, lp(0)));
    ev.extend(its(1, 0, 1100, 1800, lp(1)));
    record(store, label, system(), ev, &ops)
}

#[test]
fn regression_orders_configs_by_labels_or_first_run() {
    let mut store = Store::open_in_memory().unwrap();
    let a = two_repeat_run(&mut store, "a", 4000.0, [100.0, 101.0]);
    let b = two_repeat_run(&mut store, "b", 3000.0, [90.0, 91.0]);
    let params = RegressionParams::default();
    let req = CompareRequest { run_ids: vec![b, a], ..CompareRequest::default() };
    let r = store.regression(&req, &params).unwrap();
    let labels: Vec<_> = r.progression.configs.iter().map(|c| c.label.clone().unwrap()).collect();
    assert_eq!(labels, ["a", "b"]);
    assert_eq!(r.runs.iter().map(|p| p.run_id).collect::<Vec<_>>(), vec![a, b]);
    assert_eq!(r.progression.configs[0].verdict, Verdict::Baseline);
    assert_eq!(r.progression.configs[0].clock_coverage, (2, 2));
    assert_eq!(r.progression.configs[0].clock.unwrap().mean, 4000.0);
    assert_eq!(r.progression.first_regression, Some(1));
    assert_eq!(r.progression.peak_before_regression, Some(0));
    assert!((r.progression.configs[1].clock_delta_pct.unwrap() + 25.0).abs() < 1e-9);

    let req = CompareRequest {
        workload_id: Some("test.mock".into()),
        labels: vec!["b".into(), "a".into(), "zz".into()],
        ..CompareRequest::default()
    };
    let input = store.regression_input(&req).unwrap();
    let r = input.report(&params);
    let labels: Vec<_> = r.progression.configs.iter().map(|c| c.label.clone().unwrap()).collect();
    assert_eq!(labels, ["b", "a"]);
    assert_eq!(r.notes, vec![CompareNote::NoRunsForLabel("zz".into())]);
    // a different parameter set re-uses the loaded input
    let strict = input.report(&RegressionParams { drop_pct: 50.0, clock_tol_pct: 1.0 });
    assert_eq!(strict.params.drop_pct, 50.0);
    assert_eq!(strict.progression.first_regression, None);

    // empty selection keeps compare's error
    let none = CompareRequest { workload_id: Some("nope".into()), ..Default::default() };
    assert!(store.regression(&none, &params).is_err());
}

#[test]
fn unlabelled_runs_are_separate_configs_named_by_run_number() {
    let mut store = Store::open_in_memory().unwrap();
    let a = two_repeat_run(&mut store, "tmp", 4000.0, [100.0, 101.0]);
    let b = two_repeat_run(&mut store, "tmp", 4000.0, [90.0, 91.0]);
    let c = two_repeat_run(&mut store, "kept", 4000.0, [95.0, 96.0]);
    let d = two_repeat_run(&mut store, "kept", 4000.0, [95.0, 96.0]);
    store.set_labels(&[a, b], None).unwrap();
    let req = CompareRequest { run_ids: vec![a, b, c, d], ..CompareRequest::default() };
    let r = store.regression(&req, &RegressionParams::default()).unwrap();
    let names: Vec<_> = r.progression.configs.iter().map(|c| c.name.clone()).collect();
    assert_eq!(names, [format!("#{a}"), format!("#{b}"), "kept".to_string()]);
    assert_eq!(r.progression.configs[0].label, None);
    assert_eq!(r.progression.configs[2].run_ids, vec![c, d]);
    assert!(store::summary_line(&r).contains(&format!("#{a}")), "{}", store::summary_line(&r));
}

#[test]
fn any_regression_input_of_stress_runs_is_the_stress_regression_input() {
    let mut store = Store::open_in_memory().unwrap();
    two_repeat_run(&mut store, "a", 4000.0, [100.0, 101.0]);
    two_repeat_run(&mut store, "b", 3000.0, [90.0, 91.0]);
    let req = CompareRequest { labels: vec!["b".into(), "a".into(), "zz".into()], ..CompareRequest::default() };
    let params = RegressionParams::default();
    let want = store.regression_input(&req).unwrap();
    match store.any_regression_input(&req).unwrap() {
        store::AnyRegressionInput::Stress(got) => {
            assert_eq!(got, want);
            assert_eq!(got.report(&params), want.report(&params));
        }
        other => panic!("{other:?}"),
    }
    // The same errors as before for a selection that finds no run.
    let none = CompareRequest { workload_id: Some("nope".into()), ..Default::default() };
    assert!(store.any_regression_input(&none).is_err());
}

fn gpu_devices_events(workload_pci: Option<&str>) -> Vec<RunEvent> {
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
            info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": workload_pci, "luid": null}),
        },
    ]
}

#[test]
fn gpu_run_uses_mapped_nvml_graphics_clock() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_devices_events(Some("00000000:0A:00.0"));
    ev.extend(ticks(1000, &[("nvml.gpu0_graphics_clock", 1000.0), ("nvml.gpu1_graphics_clock", 2500.0)]));
    ev.extend(its(0, 0, 100, 800, None));
    let id = record_as(&mut store, "gpu.fp32", "g", engine::SystemInfo::default(), ev, &[5000.0]);
    let c = points(&store, id).repeats[0].clone();
    assert_eq!(c.clock.expect("clock").mean_mhz, 2500.0);
    assert_eq!(c.ops_per_mhz, Some(5000.0 / 2500.0));
    let detail = store.get_run(id).unwrap();
    assert!(detail.devices_json.unwrap().contains("nvml.gpu1_"));
}

#[test]
fn gpu_run_without_devices_is_unmapped() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(1000, &[("nvml.gpu0_graphics_clock", 1000.0)]);
    ev.extend(its(0, 0, 100, 400, None));
    ev.extend(its(1, 0, 500, 800, None));
    let id = record_as(&mut store, "gpu.fp32", "g", engine::SystemInfo::default(), ev, &[5000.0, 5000.0]);
    let p = points(&store, id);
    assert!(p.repeats.iter().all(|r| r.clock == Err(NoClockReason::GpuUnmapped) && r.ops_per_mhz.is_none()));
    assert_eq!(NoClockReason::GpuUnmapped.key(), "gpu_unmapped");
}

#[test]
fn gpu_vram_run_uses_mapped_nvml_memory_clock() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_devices_events(Some("00000000:0A:00.0"));
    ev.extend(ticks(
        1000,
        &[("nvml.gpu1_graphics_clock", 2500.0), ("nvml.gpu1_mem_clock", 14000.0), ("nvml.gpu0_mem_clock", 9000.0)],
    ));
    ev.extend(its(0, 0, 100, 800, None));
    let id = record_as(&mut store, "gpu.vram", "g", engine::SystemInfo::default(), ev, &[7000.0]);
    let c = points(&store, id).repeats[0].clone();
    assert_eq!(c.clock.expect("clock").mean_mhz, 14000.0);
    assert_eq!(c.ops_per_mhz, Some(7000.0 / 14000.0));
}

#[test]
fn gpu_vram_without_mem_clock_has_no_clock_channel() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_devices_events(Some("00000000:0A:00.0"));
    ev.extend(ticks(1000, &[("nvml.gpu1_graphics_clock", 2500.0)]));
    ev.extend(its(0, 0, 100, 800, None));
    let id = record_as(&mut store, "gpu.vram", "g", engine::SystemInfo::default(), ev, &[7000.0]);
    let c = points(&store, id).repeats[0].clone();
    assert_eq!(c.clock, Err(NoClockReason::NoClockChannel));
    assert!(c.ops_per_mhz.is_none());
}

fn gpu_vram_two_repeat_run(store: &mut Store, label: &str, mem_mhz: f64, ops: [f64; 2]) -> i64 {
    let mut ev = gpu_devices_events(Some("00000000:0A:00.0"));
    ev.extend(ticks(2000, &[("nvml.gpu1_mem_clock", mem_mhz)]));
    ev.extend(its(0, 0, 100, 800, None));
    ev.extend(its(1, 0, 1100, 1800, None));
    record_as(store, "gpu.vram", label, engine::SystemInfo::default(), ev, &ops)
}

#[test]
fn gpu_vram_same_clock_regression() {
    let mut store = Store::open_in_memory().unwrap();
    let a = gpu_vram_two_repeat_run(&mut store, "a", 14000.0, [100.0, 101.0]);
    let b = gpu_vram_two_repeat_run(&mut store, "b", 14000.0, [90.0, 91.0]);
    let req = CompareRequest { run_ids: vec![a, b], ..Default::default() };
    let r = store.regression(&req, &RegressionParams::default()).unwrap();
    let cfgs = &r.progression.configs;
    assert_eq!(cfgs[1].verdict, Verdict::Regression(RegressionKind::SameClock));
    assert_eq!(r.progression.first_regression, Some(1));
    assert_eq!(cfgs[0].clock_coverage, (2, 2));
    assert_eq!(cfgs[1].clock_coverage, (2, 2));
    assert!(cfgs[1].clock_delta_pct.unwrap().abs() < 1e-9);
}

#[test]
fn gpu_vram_clock_drop_regression() {
    let mut store = Store::open_in_memory().unwrap();
    let a = gpu_vram_two_repeat_run(&mut store, "a", 14000.0, [100.0, 101.0]);
    let b = gpu_vram_two_repeat_run(&mut store, "b", 10000.0, [90.0, 91.0]);
    let req = CompareRequest { run_ids: vec![a, b], ..Default::default() };
    let r = store.regression(&req, &RegressionParams::default()).unwrap();
    assert_eq!(r.progression.configs[1].verdict, Verdict::Regression(RegressionKind::ClockDrop));
}

#[test]
fn only_first_workload_info_is_stored() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = gpu_devices_events(Some("00000000:0A:00.0"));
    ev.push(RunEvent::WorkloadInfo { repeat: 0, worker: 1, t_ns: 2, info: json!({"kind": "gpu", "name": "SECOND"}) });
    let id = record_as(&mut store, "gpu.fp32", "g", engine::SystemInfo::default(), ev, &[1.0]);
    let j = store.get_run(id).unwrap().devices_json.unwrap();
    assert!(j.contains("\"RTX\"") && !j.contains("SECOND"), "{j}");
}

#[test]
fn intel_active_clock_is_the_reference_clock() {
    let mut store = Store::open_in_memory().unwrap();
    let mut ev = ticks(1000, &[("intel.core0_active_clock", 4000.0), ("intel.core1_active_clock", 4200.0)]);
    ev.extend(its(0, 0, 100, 800, lp(0)));
    ev.extend(its(0, 1, 100, 800, lp(2)));
    let id = record(&mut store, "x", system(), ev, &[8200.0]);
    let p = points(&store, id);
    let c = p.repeats[0].clock.expect("clock");
    assert_eq!(c.mean_mhz, 4100.0);
}

#[test]
#[ignore = "timing: ~1M iteration rows, 7200 ticks x 16 clock channels"]
fn repeat_points_time_with_many_iterations() {
    let mut store = Store::open_in_memory().unwrap();
    let cores: Vec<serde_json::Value> = (0..16u32)
        .map(|c| json!({"id": c, "lps": [{"group": 0, "number": c as u8 * 2}, {"group": 0, "number": c as u8 * 2 + 1}]}))
        .collect();
    let system: engine::SystemInfo =
        serde_json::from_value(json!({"topology": {"cores": cores}})).expect("system");
    let names: Vec<String> = (0..16).map(|c| format!("amd.core{c}_active_clock")).collect();
    let mut ev: Vec<RunEvent> = (0..7200u64)
        .map(|k| RunEvent::Telemetry {
            t_ns: k * 1000 * MS,
            readings: names
                .iter()
                .enumerate()
                .map(|(c, n)| Reading { channel: n.clone(), value: 4000.0 + (c as u64 * 7 + k % 13) as f64 })
                .collect(),
        })
        .collect();
    for i in 0..62_500u64 {
        for w in 0..16u32 {
            ev.push(RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: w,
                index: i,
                t_start_ns: i * 115 * MS,
                duration_ns: 100 * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: lp(w as u8 * 2),
            }));
        }
    }
    let id = record(&mut store, "big", system, ev, &[1.0]);
    let t = std::time::Instant::now();
    let p = points(&store, id);
    eprintln!("repeat_points over 1M iteration rows / 7200 ticks took {:?}", t.elapsed());
    assert!(p.repeats[0].clock.is_ok());
}

/// Two ADJACENT repeats (repeat 1 starts where repeat 0 ends) on non-contiguous core ids; every tick of each repeat
/// has its own hand-computed active-core mean.
#[test]
fn adjacent_repeats_on_non_contiguous_cores_match_hand_computed_clocks() {
    let mut store = Store::open_in_memory().unwrap();
    // Cores 0 (LPs 0,1) and 7 (LP 14,15) with a core 3 (LP 6) that never runs.
    let core = |id: u32, a: u8| json!({"id": id, "lps": [{"group": 0, "number": a}, {"group": 0, "number": a + 1}]});
    let system: engine::SystemInfo =
        serde_json::from_value(json!({"topology": {"cores": [core(0, 0), core(3, 6), core(7, 14)]}})).expect("system");
    let chans = [
        ("amd.core0_active_clock", 4000.0),
        ("amd.core3_active_clock", 100.0),
        ("amd.core7_active_clock", 5000.0),
    ];
    let mut ev = ticks(1000, &chans);
    // Repeat 0 on core 0 over 0-400 ms, repeat 1 on core 7 over 400-800 ms.
    ev.extend(its(0, 0, 0, 400, lp(0)));
    ev.extend(its(1, 0, 400, 800, lp(14)));
    let id = record(&mut store, "adj", system, ev, &[1.0, 2.0]);
    let p = points(&store, id);
    // Ticks every 100 ms: repeat 0 covers ticks at 100..=400 ms (4 values of 4000), repeat 1 at 500..=800 ms.
    let c0 = p.repeats[0].clock.expect("repeat 0 clock");
    let c1 = p.repeats[1].clock.expect("repeat 1 clock");
    assert_eq!((c0.mean_mhz, c0.min_mhz, c0.max_mhz, c0.samples), (4000.0, 4000.0, 4000.0, 4));
    assert_eq!((c1.mean_mhz, c1.min_mhz, c1.max_mhz, c1.samples), (5000.0, 5000.0, 5000.0, 4));
}
