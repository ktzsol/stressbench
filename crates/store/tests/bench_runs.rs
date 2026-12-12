//! Benchmark (`bench.*`) runs through the store: headline scores on the run row, "not supported" parts, a refused
//! regression and a track series that carries headlines instead of an ops/s trend.
use analysis::longitudinal::LongParams;
use chrono::{Duration, TimeZone, Utc};
use engine::{PartSummary, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use serde_json::json;
use store::compare::CompareRequest;
use store::score::{NotScored, RunScore};
use store::{Store, StoreError, TrackRequest};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

fn descriptor(id: &str, version: &str) -> Descriptor {
    Descriptor {
        id: id.into(),
        version: version.into(),
        class: WorkloadClass::Memory,
        name: "bench".into(),
        description: "bench".into(),
        stresses: Vec::new(),
        params_schema: json!({"type": "object"}),
        default_params: json!({}),
        ops_unit: "mixed".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

/// How far above or below `factor` each part of bench.memory runs: a different one per part, so that the headlines
/// (Bandwidth 2 x, Latency 0.5 x the factor) and the overall score (1 x) differ and a wrong formula shows.
fn part_mult(key: &str) -> f64 {
    match key {
        "read" => 1.0,
        "write" => 2.0,
        "copy" => 4.0,
        "latency" => 0.5,
        other => panic!("unexpected part {other}"),
    }
}

/// One repeat of bench.memory: every part at `factor` times its own multiplier (`part_mult`) times its reference
/// throughput, `skip` not measured but listed.
fn repeat(i: u32, factor: f64, skip: &[&str]) -> RepeatSummary {
    let def = analysis::bench::bench_def("bench.memory").unwrap();
    let parts: Vec<PartSummary> = def
        .parts
        .iter()
        .filter(|p| !skip.contains(&p.key))
        .map(|p| {
            let (id, version, variant) = p.reference;
            let row = analysis::score::reference_variant(id, version, variant).expect("a reference row");
            let ops_per_sec = row.ops_per_sec * factor * part_mult(p.key);
            PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec }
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
        skipped_parts: skip.iter().map(|k| k.to_string()).collect(),
    }
}

/// Records a finished bench.memory run `day` days after 2026-01-01 with three repeats at `factor` x the reference.
fn record(store: &mut Store, label: &str, day: i64, factor: f64, skip: &[&str]) -> i64 {
    let mut spec = RunSpec::new("bench.memory", Mode::Bench);
    spec.label = Some(label.into());
    let at = Utc.with_ymd_and_hms(2026, 1, 1, 12, 0, 0).unwrap() + Duration::days(day);
    let mut w = store.recorder();
    let id = w
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: at,
            spec,
            descriptor: descriptor("bench.memory", "1.0.0"),
            resolved_params: json!({}),
            threads: 4,
            channels: Vec::new(),
            system: SystemInfo { schema: 1, ..SystemInfo::default() },
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    let repeats: Vec<RepeatSummary> = (0..3).map(|i| repeat(i, factor + f64::from(i) * 0.001, skip)).collect();
    w.record(&RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 1,
        iterations: 3,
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
    w.finish().expect("finish");
    id
}

fn row(store: &Store, id: i64) -> store::RunRow {
    store.list_runs(0).expect("list").into_iter().find(|r| r.id == id).expect("the run")
}

#[test]
fn a_run_row_carries_the_headlines_and_a_skipped_part_blocks_only_its_own_headline_and_the_overall() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record(&mut store, "a", 0, 1.0, &[]);
    let full = row(&store, id);
    assert_eq!(full.headlines.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["Bandwidth", "Latency"]);
    // Repeats run at 1.000, 1.001 and 1.002 x: the mean factor is 1.001. Per repeat Bandwidth is the geometric mean of
    // 1 x, 2 x and 4 x (2 x), Latency is 0.5 x, and the overall score is the geometric mean of those two (1 x). A
    // geometric mean over the four parts (1.414 x) or an arithmetic mean of the headlines (1.25 x) would not match.
    let near = |v: f64, want: f64| (v - want).abs() < 1.0;
    let (bandwidth, latency) = (full.headlines[0].score.value().unwrap(), full.headlines[1].score.value().unwrap());
    assert!(near(bandwidth, 20_020.0) && near(latency, 5_005.0), "{:?}", full.headlines);
    assert!(near(full.score.value().unwrap(), 10_010.0), "{:?}", full.score);
    let id = record(&mut store, "b", 1, 1.0, &["latency"]);
    let skipped = row(&store, id);
    assert!(skipped.headlines[0].score.value().is_some() && skipped.headlines[0].score.caveats().is_empty());
    assert_eq!(skipped.headlines[1].score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["Latency".into()] }));
    assert_eq!(skipped.score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["Latency".into()] }));
    assert_eq!(skipped.headlines[1].compact(), "Latency n/s");
    // Every run recorded here is a bench.memory run and carries its two headlines.
    let all = store.list_runs(0).unwrap();
    assert!(all.iter().all(|r| r.workload_id == "bench.memory" && r.headlines.len() == 2));
}

#[test]
fn compare_pools_the_headlines_and_masks_the_summed_throughput() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "base", 0, 1.0, &[]);
    record(&mut store, "base", 1, 1.0, &[]);
    record(&mut store, "new", 2, 1.1, &[]);
    let req = CompareRequest { labels: vec!["base".into(), "new".into()], ..CompareRequest::default() };
    let r = store.compare(&req).expect("compare");
    assert_eq!(r.ops_unit, store::compare::MIXED_UNITS);
    let cells = store::compare::group_cells(&r, 1);
    assert_eq!((cells[5].as_str(), cells[10].as_str()), (store::compare::MIXED_UNITS, "see headlines"));
    let (base, new) = (&r.groups[0].headlines, &r.groups[1].headlines);
    assert_eq!(base.len(), 2);
    assert!(base.iter().all(|h| h.vs_baseline.is_none() && h.score.is_some()));
    for h in new {
        let w = h.vs_baseline.expect("six pooled repeats against three");
        assert!((w.diff_pct - 10.0).abs() < 0.5 && w.significant_95, "{}: {w:?}", h.key);
    }
    // One run without the latency part on the hardware: that headline is flagged, the other still compares.
    record(&mut store, "new", 3, 1.1, &["latency"]);
    let r = store.compare(&req).expect("compare");
    let new = &r.groups[1].headlines;
    assert!(!new[0].not_supported && new[0].vs_baseline.is_some());
    assert!(new[1].not_supported && new[1].score.is_none() && new[1].vs_baseline.is_none());
}

#[test]
fn a_tracked_run_reads_not_supported_when_every_headline_is_and_n_s_when_only_some_are() {
    let sh = |name: &str, score: Option<f64>, not_supported: bool| store::SeriesHeadline {
        key: name.to_lowercase(),
        name: name.into(),
        score,
        caveats: Vec::new(),
        not_supported,
    };
    assert_eq!(store::series_headlines_cell(&[]), "");
    let all = [sh("Bandwidth", None, true), sh("Latency", None, true)];
    assert_eq!(store::series_headlines_cell(&all), "not supported");
    assert_eq!(store::series_headlines_cell(&all), store::score::NOT_SUPPORTED);
    let some = [sh("Bandwidth", Some(10_020.0), false), sh("Latency", None, true)];
    assert_eq!(store::series_headlines_cell(&some), "Bandwidth 10,020 · Latency n/s");
    // The same rule as the cell of a stored run.
    let mut store = Store::open_in_memory().unwrap();
    let id = record(&mut store, "a", 0, 1.0, &["read", "write", "copy", "latency"]);
    let r = row(&store, id);
    assert_eq!(store::score::headlines_cell(&r.headlines), "not supported");
}

#[test]
fn regression_refuses_benchmark_runs() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "a", 0, 1.0, &[]);
    record(&mut store, "b", 1, 1.0, &[]);
    for req in [
        CompareRequest { labels: vec!["a".into(), "b".into()], ..CompareRequest::default() },
        CompareRequest { workload_id: Some("bench.memory".into()), ..CompareRequest::default() },
    ] {
        let e = store.regression(&req, &analysis::RegressionParams::default()).expect_err("refused");
        match e.error {
            StoreError::Compare(m) => {
                assert_eq!(m, store::NOT_FOR_BENCHMARKS);
                assert!(m.contains("not available for benchmarks") && m.contains("stressbench compare"), "{m}");
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn track_carries_headlines_and_draws_no_ops_trend_from_summed_throughput() {
    let mut store = Store::open_in_memory().unwrap();
    for (day, f) in [(0, 1.0), (10, 0.9), (20, 0.7), (30, 0.5)] {
        record(&mut store, "baseline", day, f, &[]);
    }
    let now = Utc.with_ymd_and_hms(2026, 2, 15, 12, 0, 0).unwrap();
    let req = TrackRequest {
        label: "baseline".into(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last: 0,
        max_age_days: None,
        now,
    };
    let report = store.track(&req, &LongParams::default()).expect("track");
    assert_eq!(report.series.len(), 1);
    let s = &report.series[0];
    assert_eq!(s.runs.len(), 4);
    // A steep decline in the summed ops/s gives no verdict and no trend.
    assert!(s.analysis.verdicts.is_empty(), "{:?}", s.analysis.verdicts);
    assert!(s.analysis.ops.trend.is_none() && s.analysis.ops.n == 0);
    let last = s.runs.last().unwrap();
    assert_eq!(last.headlines.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["Bandwidth", "Latency"]);
    // The last run is at 0.5 x the reference: Bandwidth 2 x that, Latency 0.5 x that.
    let scores: Vec<f64> = last.headlines.iter().map(|h| h.score.unwrap()).collect();
    assert!((scores[0] - 10_020.0).abs() < 1.0 && (scores[1] - 2_505.0).abs() < 1.0, "{scores:?}");
    assert!(last.headlines[0].compact().starts_with("Bandwidth 10,0"), "{}", last.headlines[0].compact());
    // Nothing derived from the summed ops/s is reported: no clock note (see the clock test below for ops per MHz).
    assert_eq!(s.clock_note, None);
}

const MS: u64 = 1_000_000;

/// A finished core-cycle run of `bench.memory` on day `day` with core 0 pinned for 700 ms, constant telemetry of a
/// 4000 MHz core clock and `ops` summed ops/s: a run that has clock data (a pinned `cpu.*` run would get ops per MHz).
fn record_with_clock(store: &mut Store, day: i64, ops: f64) -> i64 {
    let mut spec = RunSpec::new("bench.memory", Mode::Bench);
    spec.label = Some("baseline".into());
    spec.pinning = engine::Pinning::CoreCycle;
    let core = json!({"id": 0, "lps": [{"group": 0, "number": 0}, {"group": 0, "number": 1}]});
    let system: SystemInfo =
        serde_json::from_value(json!({"cpu": {"brand": "CPU A"}, "topology": {"cores": [core]}})).expect("system");
    let at = Utc.with_ymd_and_hms(2026, 1, 1, 12, 0, 0).unwrap() + Duration::days(day);
    let mut w = store.recorder();
    let id = w
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: at,
            spec,
            descriptor: descriptor("bench.memory", "1.0.0"),
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system,
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    for k in 0..=10u64 {
        let readings = vec![telemetry::Reading { channel: "amd.core0_active_clock".into(), value: 4000.0 }];
        w.record(&RunEvent::Telemetry { t_ns: k * 100 * MS, readings }).expect("telemetry");
    }
    for t in (100..800u64).step_by(10) {
        w.record(&RunEvent::Iteration(engine::IterationRecord {
            repeat: 0,
            worker: 0,
            index: t / 10,
            t_start_ns: t * MS,
            duration_ns: 10 * MS,
            ops: 1,
            bytes: 0,
            extra: Vec::new(),
            lp: Some(engine::LogicalProcessor { group: 0, number: 0 }),
        }))
        .expect("iteration");
    }
    let mut rep = repeat(0, 1.0, &[]);
    rep.ops_per_sec = ops;
    w.record(&RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 1,
        iterations: 1,
        errors: 0,
        repeats: vec![rep],
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    }))
    .expect("finished");
    w.finish().expect("finish");
    id
}

#[test]
fn a_benchmark_series_with_clock_data_reports_no_ops_per_mhz_and_no_clock_note() {
    let mut store = Store::open_in_memory().unwrap();
    let ids: Vec<i64> = (0..5).map(|d| record_with_clock(&mut store, d * 3, 100.0 - d as f64)).collect();
    // The fixture does have clock data: the store derives a clock and an ops-per-MHz for each repeat of the run.
    let points = store.repeat_points(ids[0]).unwrap();
    assert!(points.repeats[0].clock.is_ok() && points.repeats[0].ops_per_mhz.is_some(), "{points:?}");
    let now = Utc.with_ymd_and_hms(2026, 2, 1, 12, 0, 0).unwrap();
    let req = TrackRequest {
        label: "baseline".into(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last: 0,
        max_age_days: None,
        now,
    };
    let report = store.track(&req, &LongParams::default()).expect("track");
    let s = &report.series[0];
    assert_eq!(s.runs.len(), 5);
    // The clock is a fact of the run; ops per MHz is built from the summed rate and is absent for a benchmark.
    assert!(s.runs.iter().all(|r| r.point.clock_mhz == Some(4000.0)), "{:?}", s.runs);
    assert!(s.runs.iter().all(|r| r.point.ops_per_mhz.is_none()), "{:?}", s.runs);
    assert!(s.analysis.ops_per_mhz.trend.is_none() && s.analysis.ops_per_mhz.n == 0);
    assert_eq!(s.clock_note, None);
}
