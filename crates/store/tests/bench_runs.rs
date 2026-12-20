//! Benchmark (`bench.*`) runs through the store: headline scores on the run row, "not supported" parts, one regression
//! verdict per headline score (never for the summed throughput or the overall score) and a track series that carries
//! headlines and their trends instead of an ops/s trend.
use analysis::longitudinal::{LongParams, LongVerdict};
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
    repeat_by("bench.memory", i, &|_| factor, skip)
}

/// Like `repeat` for benchmark `bench_id`, with a factor of its own for each part (by key). Only bench.memory parts
/// have a multiplier of their own (`part_mult`); every other benchmark runs its parts at exactly the factor.
fn repeat_by(bench_id: &str, i: u32, factor_of: &dyn Fn(&str) -> f64, skip: &[&str]) -> RepeatSummary {
    let def = analysis::bench::bench_def(bench_id).unwrap();
    let parts: Vec<PartSummary> = def
        .parts
        .iter()
        .filter(|p| !skip.contains(&p.key))
        .map(|p| {
            let (id, version, variant) = p.reference;
            let row = analysis::score::reference_variant(id, version, variant).expect("a reference row");
            let mult = if bench_id == "bench.memory" { part_mult(p.key) } else { 1.0 };
            let ops_per_sec = row.ops_per_sec * factor_of(p.key) * mult;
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
    record_by(store, "bench.memory", label, day, &|_| factor, skip, 0)
}

/// Like `record` for benchmark `bench_id`, with a factor of its own for each part (by key) and `hw_errors` hardware
/// errors on the run (a caveat of every score).
fn record_by(
    store: &mut Store,
    bench_id: &str,
    label: &str,
    day: i64,
    factor_of: &dyn Fn(&str) -> f64,
    skip: &[&str],
    hw_errors: u64,
) -> i64 {
    let repeats: Vec<RepeatSummary> =
        (0..3).map(|i| repeat_by(bench_id, i, &|key| factor_of(key) + f64::from(i) * 0.001, skip)).collect();
    record_repeats(store, bench_id, label, day, RunStatus::Completed, repeats, hw_errors)
}

/// Records a run of `bench_id` that ended `status` with exactly these `repeats`.
fn record_repeats(
    store: &mut Store,
    bench_id: &str,
    label: &str,
    day: i64,
    status: RunStatus,
    repeats: Vec<RepeatSummary>,
    hw_errors: u64,
) -> i64 {
    let mut spec = RunSpec::new(bench_id, Mode::Bench);
    spec.label = Some(label.into());
    let at = Utc.with_ymd_and_hms(2026, 1, 1, 12, 0, 0).unwrap() + Duration::days(day);
    let mut w = store.recorder();
    let id = w
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: at,
            spec,
            descriptor: descriptor(bench_id, "1.0.0"),
            resolved_params: json!({}),
            threads: 4,
            channels: Vec::new(),
            system: SystemInfo { schema: 1, ..SystemInfo::default() },
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    w.record(&RunEvent::Finished(RunSummary {
        status,
        wall_ns: 1,
        iterations: 3,
        errors: 0,
        repeats,
        failure: None,
        hw_errors,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    }))
    .expect("finished");
    w.finish().expect("finish");
    id
}

/// Records a bench.memory run `day` days after 2026-01-01 whose three repeats lack the latency part without listing it
/// as skipped (a run that never got there): the Latency headline has no data, Bandwidth is scored.
fn record_without_latency_data(store: &mut Store, label: &str, day: i64, status: RunStatus) -> i64 {
    let repeats: Vec<RepeatSummary> = (0..3)
        .map(|i| RepeatSummary { skipped_parts: Vec::new(), ..repeat_by("bench.memory", i, &|_| 1.0, &["latency"]) })
        .collect();
    record_repeats(store, "bench.memory", label, day, status, repeats, 0)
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
        no_score: None,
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

/// Bandwidth and Latency factors: the headline of the part under test moves, the other stays put.
fn bandwidth_only(f: f64) -> impl Fn(&str) -> f64 {
    move |key| if key == "latency" { 1.0 } else { f }
}

fn bench_input(store: &Store, labels: &[&str]) -> store::BenchRegressionInput {
    let req = CompareRequest { labels: labels.iter().map(|l| l.to_string()).collect(), ..CompareRequest::default() };
    match store.any_regression_input(&req).expect("input") {
        store::AnyRegressionInput::Bench(b) => b,
        other => panic!("{other:?}"),
    }
}

fn verdicts(h: &store::HeadlineRegression) -> Vec<String> {
    (0..h.configs.len()).map(|i| store::headline_verdict_text(h, i)).collect()
}

#[test]
fn any_regression_input_gives_each_headline_its_own_verdict_and_none_for_the_overall_score() {
    let mut store = Store::open_in_memory().unwrap();
    record_by(&mut store, "bench.memory", "before", 0, &bandwidth_only(1.0), &[], 0);
    record_by(&mut store, "bench.memory", "after", 1, &bandwidth_only(0.95), &[], 0);
    let input = bench_input(&store, &["before", "after"]);
    assert_eq!(input.workload_id, "bench.memory");
    assert_eq!(input.runs.iter().map(|r| r.label.as_deref().unwrap()).collect::<Vec<_>>(), ["before", "after"]);
    let r = input.report(&analysis::RegressionParams::default());
    // One headline each, in the benchmark's group order, and nothing for the overall score.
    assert_eq!(r.headlines.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["Bandwidth", "Latency"]);
    let (bandwidth, latency) = (&r.headlines[0], &r.headlines[1]);
    assert_eq!(verdicts(bandwidth), ["baseline", "regression"]);
    assert_eq!(verdicts(latency), ["baseline", "no significant change"]);
    assert_eq!((bandwidth.progression.first_regression, bandwidth.progression.peak_before_regression), (Some(1), Some(0)));
    assert_eq!(latency.progression.first_regression, None);
    assert_eq!(store::headline_row_cells(bandwidth, 1)[3], "regression");
    assert!(r.notes.is_empty() && r.mixed.is_none());
    // The pooled score is the mean of the three repeats (factor 1.0, 1.001, 1.002): Bandwidth is 2 x the reference.
    let score = bandwidth.configs[0].score.expect("a score");
    assert!((score - 20_020.0).abs() < 1.0, "{score}");
    assert!(!store::bench_needs_more_repeats(&r));
    // The stress path still refuses a benchmark: the internal guard behind `regression_input`.
    let req = CompareRequest { labels: vec!["before".into(), "after".into()], ..CompareRequest::default() };
    let e = store.regression(&req, &analysis::RegressionParams::default()).expect_err("refused");
    assert!(matches!(e.error, StoreError::Compare(ref m) if m == store::NOT_FOR_BENCHMARKS), "{:?}", e.error);
}

#[test]
fn unlabelled_bench_runs_are_separate_configs_named_by_run_number() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record_by(&mut store, "bench.memory", "tmp", 0, &bandwidth_only(1.0), &[], 0);
    let b = record_by(&mut store, "bench.memory", "tmp", 1, &bandwidth_only(0.95), &[], 0);
    store.set_labels(&[a, b], None).unwrap();
    let r = bench_input(&store, &[]).report(&analysis::RegressionParams::default());
    for h in &r.headlines {
        let names: Vec<_> = h.progression.configs.iter().map(|c| c.name.clone()).collect();
        assert_eq!(names, [format!("#{a}"), format!("#{b}")], "{}", h.name);
        assert!(h.progression.configs.iter().all(|c| c.label.is_none() && c.run_ids.len() == 1));
    }
    assert!(store::headline_summary_line(&r.headlines[0]).contains(&format!("#{a}")));
}

#[test]
fn a_config_whose_run_skipped_a_part_is_skipped_in_that_headline_only() {
    let mut store = Store::open_in_memory().unwrap();
    record(&mut store, "full", 0, 1.0, &[]);
    record(&mut store, "no latency", 1, 1.0, &["latency"]);
    record(&mut store, "full again", 2, 1.0, &[]);
    let r = bench_input(&store, &["full", "no latency", "full again"]).report(&analysis::RegressionParams::default());
    let (bandwidth, latency) = (&r.headlines[0], &r.headlines[1]);
    assert_eq!(verdicts(bandwidth), ["baseline", "no significant change", "no significant change"]);
    assert_eq!(verdicts(latency), ["baseline", "skipped (not supported)", "no significant change"]);
    assert!(latency.configs[1].not_supported && latency.configs[1].score.is_none());
    assert_eq!(latency.progression.first_regression, None);
    // First: the skipped config leaves the next one as the baseline.
    let r = bench_input(&store, &["no latency", "full", "full again"]).report(&analysis::RegressionParams::default());
    assert_eq!(verdicts(&r.headlines[1]), ["skipped (not supported)", "baseline", "no significant change"]);
    assert_eq!(store::headline_summary_line(&r.headlines[1]), "No regression detected; peak: full");
}

/// Single-thread and Multi-thread factors of bench.cpu.
fn single_and_multi(single: f64, multi: f64) -> impl Fn(&str) -> f64 {
    move |key| if key == "single" { single } else { multi }
}

#[test]
fn a_cpu_benchmark_regresses_in_single_thread_only_and_has_no_verdict_for_the_overall_score() {
    let mut store = Store::open_in_memory().unwrap();
    record_by(&mut store, "bench.cpu", "before", 0, &single_and_multi(1.0, 1.0), &[], 0);
    record_by(&mut store, "bench.cpu", "after", 1, &single_and_multi(0.95, 1.0), &[], 0);
    let input = bench_input(&store, &["before", "after"]);
    assert_eq!(input.workload_id, "bench.cpu");
    let r = input.report(&analysis::RegressionParams::default());
    // Two headlines (the groups of bench.cpu) and nothing for the overall score.
    assert_eq!(r.headlines.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["Single-thread", "Multi-thread"]);
    assert_eq!(verdicts(&r.headlines[0]), ["baseline", "regression"]);
    assert_eq!(verdicts(&r.headlines[1]), ["baseline", "no significant change"]);
    assert_eq!(r.headlines[0].progression.first_regression, Some(1));
    assert_eq!(r.headlines[1].progression.first_regression, None);
    assert_eq!(
        store::headline_summary_line(&r.headlines[0]),
        "Peak before regression: before (10,010); first regression: after — regression"
    );
}

#[test]
fn a_gpu_config_that_skipped_the_ray_part_is_skipped_in_ray_tracing_and_nowhere_else() {
    let mut store = Store::open_in_memory().unwrap();
    record_by(&mut store, "bench.gpu", "full", 0, &|_| 1.0, &[], 0);
    record_by(&mut store, "bench.gpu", "no ray", 1, &|_| 1.0, &["ray"], 0);
    record_by(&mut store, "bench.gpu", "full again", 2, &|_| 1.0, &[], 0);
    let r = bench_input(&store, &["full", "no ray", "full again"]).report(&analysis::RegressionParams::default());
    assert_eq!(
        r.headlines.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(),
        ["Compute", "Raster", "Ray tracing", "VRAM", "3D mixed"]
    );
    let quiet = ["baseline", "no significant change", "no significant change"];
    assert_eq!(verdicts(&r.headlines[0]), quiet);
    assert_eq!(verdicts(&r.headlines[1]), quiet);
    assert_eq!(verdicts(&r.headlines[3]), quiet);
    assert_eq!(verdicts(&r.headlines[4]), quiet);
    let ray = &r.headlines[2];
    assert_eq!(verdicts(ray), ["baseline", "skipped (not supported)", "no significant change"]);
    assert!(ray.configs[1].not_supported && ray.configs[1].score.is_none());
    assert_eq!(ray.progression.first_regression, None);
    assert_eq!(store::headline_row_cells(ray, 1)[3], "skipped (not supported)");
}

/// Per-part factors of a bench.gpu run: every headline differs, so a wrong formula shows.
fn gpu_factor(key: &str) -> f64 {
    match key {
        "compute" => 1.0,
        "raster" => 2.0,
        "ray" => 4.0,
        "vram" => 3.0,
        "mixed" => 5.0,
        other => panic!("unexpected part {other}"),
    }
}

/// The overall score of a bench.gpu run recorded with `gpu_factor` through `record_by` (repeat `i` at `gpu_factor +
/// i x 0.001`): per repeat the geometric mean of the three counted headlines (the VRAM and 3D mixed ones are not in
/// it), then the mean over the three repeats, against reference scores of 10,000.
fn expected_gpu_overall() -> f64 {
    let per_repeat = |i: f64| {
        let f = |key: &str| gpu_factor(key) + i * 0.001;
        (f("compute") * f("raster") * f("ray")).cbrt() * 10_000.0
    };
    (0..3).map(|i| per_repeat(f64::from(i))).sum::<f64>() / 3.0
}

/// Records a bench.gpu run `day` days after 2026-01-01 whose repeats lack the `missing` parts and list no skipped
/// part: the shape of a run stored by a build before those headlines existed.
fn record_gpu_without_data(store: &mut Store, label: &str, day: i64, missing: &[&str]) -> i64 {
    let repeats: Vec<RepeatSummary> = (0..3)
        .map(|i| RepeatSummary {
            skipped_parts: Vec::new(),
            ..repeat_by("bench.gpu", i, &|key| gpu_factor(key) + f64::from(i) * 0.001, missing)
        })
        .collect();
    record_repeats(store, "bench.gpu", label, day, RunStatus::Completed, repeats, 0)
}

/// A bench.gpu run of the 0.3.0 shape: compute, raster and ray only, before the VRAM and 3D mixed headlines existed.
fn record_gpu_0_3_0_run(store: &mut Store, label: &str, day: i64) -> i64 {
    record_gpu_without_data(store, label, day, &["vram", "mixed"])
}

#[test]
fn an_older_gpu_run_without_the_vram_part_keeps_its_overall_score() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_gpu_0_3_0_run(&mut store, "old", 0);
    let r = row(&store, id);
    assert_eq!(
        r.headlines.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        ["compute", "raster", "ray", "vram", "mixed"]
    );
    let vram = &r.headlines[3];
    assert!(!vram.in_overall && r.headlines[..3].iter().all(|h| h.in_overall));
    assert_eq!(vram.score, RunScore::NotScored(NotScored::NoData));
    assert_eq!(vram.compact(), "VRAM —");
    let scores: Vec<f64> = r.headlines[..3].iter().map(|h| h.score.value().expect("scored")).collect();
    assert!((scores[0] - 10_010.0).abs() < 1.0 && (scores[1] - 20_010.0).abs() < 1.0 && (scores[2] - 40_010.0).abs() < 1.0);
    // The overall score is scored, and the geometric mean of the three counted headlines alone.
    let overall = r.score.value().unwrap_or_else(|| panic!("{:?}", r.score));
    assert!((overall - expected_gpu_overall()).abs() < 1e-6, "{overall} vs {}", expected_gpu_overall());
    assert!(r.score.caveats().is_empty(), "{:?}", r.score.caveats());
    // The cell and the part list: no VRAM part is listed.
    assert_eq!(
        store::score::headlines_cell(&r.headlines),
        "Compute 10,010 · Raster 20,010 · Ray tracing 40,010 · VRAM — · 3D mixed —"
    );
}

#[test]
fn a_gpu_run_that_skipped_the_vram_part_keeps_its_overall_score() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_by(&mut store, "bench.gpu", "no vram", 0, &gpu_factor, &["vram"], 0);
    let r = row(&store, id);
    let vram = &r.headlines[3];
    assert_eq!(vram.score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["VRAM bandwidth".into()] }));
    assert_eq!(vram.score.note().as_deref(), Some(store::score::NOT_SUPPORTED));
    assert_eq!(vram.compact(), "VRAM n/s");
    assert!(r.headlines[..3].iter().all(|h| h.score.value().is_some()));
    let overall = r.score.value().unwrap_or_else(|| panic!("{:?}", r.score));
    assert!((overall - expected_gpu_overall()).abs() < 1e-6, "{overall}");
    // The same value as the run that never had the part.
    let old_id = record_gpu_0_3_0_run(&mut store, "old", 1);
    let older = row(&store, old_id);
    assert_eq!(older.score.value(), r.score.value());
    // A run that skipped a counted part has no overall score, and names only that part.
    let id = record_by(&mut store, "bench.gpu", "no ray", 2, &gpu_factor, &["ray", "vram"], 0);
    assert_eq!(row(&store, id).score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["Ray tracing".into()] }));
}

#[test]
fn a_gpu_run_stores_the_vram_headline_outside_the_overall() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_by(&mut store, "bench.gpu", "new", 0, &gpu_factor, &[], 0);
    let r = row(&store, id);
    assert_eq!(r.headlines.len(), 5);
    let vram = &r.headlines[3];
    assert_eq!((vram.key.as_str(), vram.name.as_str(), vram.in_overall), ("vram", "VRAM", false));
    let v = vram.score.value().expect("VRAM scored");
    assert!((v - 30_010.0).abs() < 1.0, "{v}");
    assert_eq!(vram.compact(), "VRAM 30,010");
    // The overall score is that of the same factors without the VRAM part, bit for bit.
    let old_id = record_gpu_0_3_0_run(&mut store, "old", 1);
    let older = row(&store, old_id);
    assert_eq!(r.score.value(), older.score.value());
    assert!((r.score.value().unwrap() - expected_gpu_overall()).abs() < 1e-6);
    // The part list carries the VRAM part.
    let parts = store::score::part_scores_json("bench.gpu", "1.0.0", row_summary_json(&store, id).as_deref()).unwrap();
    assert_eq!(parts.iter().map(|p| p.key.as_str()).collect::<Vec<_>>(), ["compute", "raster", "ray", "vram", "mixed"]);
}

/// The stored summary column of a run.
fn row_summary_json(store: &Store, id: i64) -> Option<String> {
    store.get_run(id).expect("run").summary_json
}

#[test]
fn compare_of_an_older_and_a_new_gpu_run_needs_no_allow_mixed_and_leaves_vram_empty_on_the_old_side() {
    let mut store = Store::open_in_memory().unwrap();
    record_gpu_0_3_0_run(&mut store, "old", 0);
    record_by(&mut store, "bench.gpu", "new", 1, &gpu_factor, &[], 0);
    let req = CompareRequest { labels: vec!["old".into(), "new".into()], allow_mixed: false, ..CompareRequest::default() };
    let r = store.compare(&req).expect("an older and a new run compare without allow_mixed");
    assert_eq!(r.groups.len(), 2);
    let (old, new) = (&r.groups[0], &r.groups[1]);
    assert!(old.score.is_some() && new.score.is_some());
    assert!((old.score.unwrap() - new.score.unwrap()).abs() < 1e-9, "{:?} {:?}", old.score, new.score);
    let keys: Vec<&str> = old.headlines.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(keys, ["compute", "raster", "ray", "vram", "mixed"]);
    let (v_old, v_new) = (&old.headlines[3], &new.headlines[3]);
    assert!(v_old.score.is_none() && !v_old.not_supported && !v_old.in_overall);
    assert!(v_new.score.is_some() && !v_new.not_supported && !v_new.in_overall);
    assert!(old.headlines[..3].iter().chain(&new.headlines[..3]).all(|h| h.in_overall && h.score.is_some()));
}

/// The per-part factors of `gpu_factor`, except that the 3D mixed part runs at `mixed` x its reference.
fn gpu_factor_with_mixed(mixed: f64) -> impl Fn(&str) -> f64 {
    move |key| if key == "mixed" { mixed } else { gpu_factor(key) }
}

#[test]
fn an_older_gpu_run_without_the_mixed_part_keeps_its_overall_score() {
    let mut store = Store::open_in_memory().unwrap();
    // The build before the 3D mixed part: compute, raster, ray and vram, nothing skipped.
    let id = record_gpu_without_data(&mut store, "four parts", 0, &["mixed"]);
    let r = row(&store, id);
    assert_eq!(r.headlines.len(), 5);
    let mixed = &r.headlines[4];
    assert_eq!((mixed.key.as_str(), mixed.name.as_str(), mixed.in_overall), ("mixed", "3D mixed", false));
    assert_eq!(mixed.score, RunScore::NotScored(NotScored::NoData));
    assert_eq!(mixed.compact(), "3D mixed —");
    assert!(r.headlines[..4].iter().all(|h| h.score.value().is_some()), "{:?}", r.headlines);
    assert!((r.headlines[3].score.value().unwrap() - 30_010.0).abs() < 1.0);
    let overall = r.score.value().unwrap_or_else(|| panic!("{:?}", r.score));
    assert!((overall - expected_gpu_overall()).abs() < 1e-6, "{overall} vs {}", expected_gpu_overall());
    assert!(r.score.caveats().is_empty(), "{:?}", r.score.caveats());
}

#[test]
fn a_0_3_0_gpu_run_without_vram_and_mixed_keeps_its_overall_score() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_gpu_0_3_0_run(&mut store, "0.3.0", 0);
    let r = row(&store, id);
    assert_eq!(r.headlines.len(), 5);
    assert_eq!((r.headlines[3].compact().as_str(), r.headlines[4].compact().as_str()), ("VRAM —", "3D mixed —"));
    assert!(r.headlines[3..].iter().all(|h| !h.in_overall && h.score == RunScore::NotScored(NotScored::NoData)));
    assert!(r.headlines[..3].iter().all(|h| h.in_overall && h.score.value().is_some()));
    let overall = r.score.value().unwrap_or_else(|| panic!("{:?}", r.score));
    assert!((overall - expected_gpu_overall()).abs() < 1e-6, "{overall} vs {}", expected_gpu_overall());
}

#[test]
fn a_gpu_run_that_skipped_the_mixed_part_keeps_its_overall_score() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_by(&mut store, "bench.gpu", "no mixed", 0, &gpu_factor, &["mixed"], 0);
    let r = row(&store, id);
    let mixed = &r.headlines[4];
    assert_eq!(mixed.score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["3D mixed".into()] }));
    assert_eq!(mixed.score.note().as_deref(), Some(store::score::NOT_SUPPORTED));
    assert_eq!(mixed.compact(), "3D mixed n/s");
    // VRAM ran and is scored; so are the three counted headlines, and so is the overall score.
    assert!(r.headlines[..4].iter().all(|h| h.score.value().is_some()), "{:?}", r.headlines);
    let overall = r.score.value().unwrap_or_else(|| panic!("{:?}", r.score));
    assert!((overall - expected_gpu_overall()).abs() < 1e-6, "{overall}");
    // Skipping both extra parts changes nothing either.
    let id = record_by(&mut store, "bench.gpu", "neither", 1, &gpu_factor, &["vram", "mixed"], 0);
    assert_eq!(row(&store, id).score.value(), r.score.value());
}

#[test]
fn a_gpu_run_stores_the_mixed_headline_outside_the_overall() {
    let mut store = Store::open_in_memory().unwrap();
    let id = record_by(&mut store, "bench.gpu", "new", 0, &gpu_factor, &[], 0);
    let r = row(&store, id);
    assert_eq!(r.headlines.len(), 5);
    let mixed = &r.headlines[4];
    assert_eq!((mixed.key.as_str(), mixed.name.as_str(), mixed.in_overall), ("mixed", "3D mixed", false));
    let v = mixed.score.value().expect("3D mixed scored");
    assert!((v - 50_010.0).abs() < 1.0, "{v}");
    assert_eq!(mixed.compact(), "3D mixed 50,010");
    assert!(r.headlines[..3].iter().all(|h| h.in_overall) && !r.headlines[3].in_overall);
    // The overall score equals that of the run without the part, bit for bit, and does not follow the mixed factor.
    let old_id = record_gpu_without_data(&mut store, "four parts", 1, &["mixed"]);
    let older = row(&store, old_id);
    assert_eq!(r.score.value(), older.score.value());
    let other_id = record_by(&mut store, "bench.gpu", "other", 2, &gpu_factor_with_mixed(0.25), &[], 0);
    let other = row(&store, other_id);
    assert!((other.headlines[4].score.value().unwrap() - 2_510.0).abs() < 1.0, "{:?}", other.headlines[4]);
    assert_eq!(other.score.value(), r.score.value());
    assert!((r.score.value().unwrap() - expected_gpu_overall()).abs() < 1e-6);
}

#[test]
fn compare_of_an_older_and_a_new_gpu_run_leaves_3d_mixed_empty_on_the_old_side() {
    let mut store = Store::open_in_memory().unwrap();
    record_gpu_without_data(&mut store, "four parts", 0, &["mixed"]);
    record_by(&mut store, "bench.gpu", "five parts", 1, &gpu_factor, &[], 0);
    let req = CompareRequest {
        labels: vec!["four parts".into(), "five parts".into()],
        allow_mixed: false,
        ..CompareRequest::default()
    };
    let r = store.compare(&req).expect("a four-part and a five-part run compare without allow_mixed");
    assert_eq!(r.groups.len(), 2);
    let (old, new) = (&r.groups[0], &r.groups[1]);
    assert!(old.score.is_some() && new.score.is_some());
    assert!((old.score.unwrap() - new.score.unwrap()).abs() < 1e-9, "{:?} {:?}", old.score, new.score);
    let keys: Vec<&str> = old.headlines.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(keys, ["compute", "raster", "ray", "vram", "mixed"]);
    let (m_old, m_new) = (&old.headlines[4], &new.headlines[4]);
    assert!(m_old.score.is_none() && !m_old.not_supported && !m_old.in_overall);
    assert!(m_new.score.is_some() && !m_new.not_supported && !m_new.in_overall);
    // VRAM exists on both sides.
    assert!(old.headlines[3].score.is_some() && new.headlines[3].score.is_some());
}

#[test]
fn a_caveated_benchmark_run_keeps_its_star_and_still_gets_a_headline_verdict() {
    let mut store = Store::open_in_memory().unwrap();
    record_by(&mut store, "bench.memory", "clean", 0, &bandwidth_only(1.0), &[], 0);
    record_by(&mut store, "bench.memory", "errors", 1, &bandwidth_only(0.9), &[], 1);
    let r = bench_input(&store, &["clean", "errors"]).report(&analysis::RegressionParams::default());
    let bandwidth = &r.headlines[0];
    assert_eq!(bandwidth.configs[1].score_caveats, ["errors"]);
    let cells = store::headline_row_cells(bandwidth, 1);
    assert_eq!(cells[1], "18,020 * ±0.3%", "{cells:?}");
    assert_eq!(cells[3], "regression", "{cells:?}");
    assert_eq!(
        store::headline_summary_line(bandwidth),
        "Peak before regression: clean (20,020); first regression: errors — regression"
    );
}

#[test]
fn track_carries_headlines_and_their_trends_but_draws_no_ops_trend_from_summed_throughput() {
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
    // Each headline has its own trend and verdict: both fall steeply here.
    assert_eq!(s.headline_trends.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["Bandwidth", "Latency"]);
    for t in &s.headline_trends {
        assert!(!t.not_supported && t.metric.n == 4 && t.metric.trend.is_some(), "{t:?}");
        assert_eq!(t.verdict, Some(LongVerdict::ScoreFalling), "{t:?}");
    }
}

fn track_req(max_age_days: Option<f64>, now: chrono::DateTime<Utc>) -> TrackRequest {
    TrackRequest {
        label: "baseline".into(),
        workload_id: None,
        mode: None,
        include_failed: false,
        last: 0,
        max_age_days,
        now,
    }
}

#[test]
fn each_headline_of_a_benchmark_series_is_trended_on_its_own() {
    let mut store = Store::open_in_memory().unwrap();
    // Bandwidth falls 5 % per 10 days, Latency wobbles around a constant (a small non-zero spread, no trend).
    for (day, bw, lat) in [(0, 1.0, 1.0), (10, 0.95, 1.002), (20, 0.9, 0.998), (30, 0.85, 1.001)] {
        let f = move |key: &str| if key == "latency" { lat } else { bw };
        record_by(&mut store, "bench.memory", "baseline", day, &f, &[], 0);
    }
    let now = Utc.with_ymd_and_hms(2026, 2, 15, 12, 0, 0).unwrap();
    let report = store.track(&track_req(None, now), &LongParams::default()).expect("track");
    let s = &report.series[0];
    let (bandwidth, latency) = (&s.headline_trends[0], &s.headline_trends[1]);
    assert_eq!((bandwidth.key.as_str(), bandwidth.name.as_str()), ("bandwidth", "Bandwidth"));
    assert_eq!(bandwidth.verdict, Some(LongVerdict::ScoreFalling), "{bandwidth:?}");
    assert_eq!(latency.verdict, Some(LongVerdict::Stable), "{latency:?}");
    assert_eq!(bandwidth.metric.n, 4);
    // The summed throughput is still not trended and the series has no verdicts of its own.
    assert!(s.analysis.verdicts.is_empty() && s.analysis.ops.n == 0);
    // Two runs are too few for a verdict.
    let report = store.track(&TrackRequest { last: 2, ..track_req(None, now) }, &LongParams::default()).expect("track");
    for t in &report.series[0].headline_trends {
        assert_eq!(t.verdict, Some(LongVerdict::Insufficient { n: 2, need: 3 }), "{t:?}");
    }
}

#[test]
fn a_cpu_series_with_a_falling_single_thread_score_is_trended_as_score_falling() {
    let mut store = Store::open_in_memory().unwrap();
    // Single-thread falls 5 % per 10 days, Multi-thread wobbles around a constant.
    for (day, single, multi) in [(0, 1.0, 1.0), (10, 0.95, 1.002), (20, 0.9, 0.998), (30, 0.85, 1.001)] {
        record_by(&mut store, "bench.cpu", "baseline", day, &single_and_multi(single, multi), &[], 0);
    }
    let now = Utc.with_ymd_and_hms(2026, 2, 15, 12, 0, 0).unwrap();
    let report = store.track(&track_req(None, now), &LongParams::default()).expect("track");
    let s = &report.series[0];
    assert_eq!(s.workload_id, "bench.cpu");
    let keys: Vec<&str> = s.headline_trends.iter().map(|t| t.key.as_str()).collect();
    assert_eq!(keys, ["single", "multi"]);
    assert_eq!(s.headline_trends[0].verdict, Some(LongVerdict::ScoreFalling), "{:?}", s.headline_trends[0]);
    assert_eq!(s.headline_trends[1].verdict, Some(LongVerdict::Stable), "{:?}", s.headline_trends[1]);
    assert!(s.analysis.verdicts.is_empty() && s.analysis.ops.n == 0);
}

#[test]
fn a_headline_that_every_run_of_a_series_skipped_is_not_supported_and_has_no_verdict() {
    let mut store = Store::open_in_memory().unwrap();
    for (day, bw) in [(0, 1.0), (10, 0.95), (20, 0.9)] {
        record_by(&mut store, "bench.memory", "baseline", day, &bandwidth_only(bw), &["latency"], 0);
    }
    let now = Utc.with_ymd_and_hms(2026, 2, 15, 12, 0, 0).unwrap();
    let report = store.track(&track_req(None, now), &LongParams::default()).expect("track");
    let s = &report.series[0];
    let latency = &s.headline_trends[1];
    assert!(latency.not_supported && latency.verdict.is_none(), "{latency:?}");
    assert!(latency.metric.n == 0 && latency.metric.trend.is_none() && latency.metric.verdict.is_none());
    assert!(!s.headline_trends[0].not_supported);
    assert_eq!(s.headline_trends[0].verdict, Some(LongVerdict::ScoreFalling), "{:?}", s.headline_trends[0]);
    // Only the runs that have a score are trended: one run skips the latency part, two do not.
    record_by(&mut store, "bench.memory", "baseline", 30, &bandwidth_only(0.85), &[], 0);
    let report = store.track(&track_req(None, now), &LongParams::default()).expect("track");
    let latency = &report.series[0].headline_trends[1];
    assert!(!latency.not_supported && latency.metric.n == 1, "{latency:?}");
    assert_eq!(latency.verdict, Some(LongVerdict::Insufficient { n: 1, need: 3 }));
    // The three runs that skipped the part are left out of the trend, oldest first, as not supported.
    let ids: Vec<i64> = report.series[0].runs.iter().take(3).map(|r| r.run_id).collect();
    let want: Vec<store::LeftOutRun> =
        ids.iter().map(|&run_id| store::LeftOutRun { run_id, reason: "not supported".into() }).collect();
    assert_eq!(latency.left_out, want);
    assert!(report.series[0].headline_trends[0].left_out.is_empty());
}

#[test]
fn a_run_without_data_for_a_headline_is_left_out_of_that_trend_with_its_reason() {
    let mut store = Store::open_in_memory().unwrap();
    for day in [0, 10, 20] {
        record(&mut store, "baseline", day, 1.0, &[]);
    }
    let bad = record_without_latency_data(&mut store, "baseline", 30, RunStatus::Failed);
    let now = Utc.with_ymd_and_hms(2026, 2, 15, 12, 0, 0).unwrap();
    // A failed run is not tracked unless asked for.
    let report = store.track(&track_req(None, now), &LongParams::default()).expect("track");
    assert_eq!(report.series[0].runs.len(), 3);
    assert!(report.series[0].headline_trends.iter().all(|t| t.left_out.is_empty()));
    let req = TrackRequest { include_failed: true, ..track_req(None, now) };
    let report = store.track(&req, &LongParams::default()).expect("track");
    let s = &report.series[0];
    assert_eq!(s.runs.len(), 4);
    let (bandwidth, latency) = (&s.headline_trends[0], &s.headline_trends[1]);
    assert_eq!(latency.metric.n, 3, "{latency:?}");
    assert_eq!(latency.left_out, [store::LeftOutRun { run_id: bad, reason: "no data".into() }]);
    assert!(bandwidth.left_out.is_empty() && bandwidth.metric.n == 4, "{bandwidth:?}");
    let last = s.runs.last().unwrap();
    assert_eq!(last.run_id, bad);
    assert_eq!(last.headlines[1].no_score.as_deref(), Some("no data"));
    assert!(last.headlines[0].no_score.is_none() && last.headlines[0].score.is_some());
    assert!(s.runs[0].headlines.iter().all(|h| h.no_score.is_none()));
    // The same run, finished, is left out the same way.
    let mut store = Store::open_in_memory().unwrap();
    for day in [0, 10, 20] {
        record(&mut store, "baseline", day, 1.0, &[]);
    }
    let bad = record_without_latency_data(&mut store, "baseline", 30, RunStatus::Completed);
    let report = store.track(&track_req(None, now), &LongParams::default()).expect("track");
    let latency = &report.series[0].headline_trends[1];
    assert_eq!(latency.left_out, [store::LeftOutRun { run_id: bad, reason: "no data".into() }]);
    let json = serde_json::to_value(latency).unwrap();
    assert_eq!(json["left_out"], json!([{"run_id": bad, "reason": "no data"}]));
}

#[test]
fn a_series_whose_runs_are_all_scored_serializes_without_left_out_or_no_score() {
    let mut store = Store::open_in_memory().unwrap();
    for day in [0, 10, 20] {
        record(&mut store, "baseline", day, 1.0, &[]);
    }
    let now = Utc.with_ymd_and_hms(2026, 2, 15, 12, 0, 0).unwrap();
    let report = store.track(&track_req(None, now), &LongParams::default()).expect("track");
    let s = &report.series[0];
    assert_eq!(s.headline_trends.len(), 2);
    for t in &s.headline_trends {
        assert!(serde_json::to_value(t).unwrap().get("left_out").is_none(), "{t:?}");
    }
    for h in s.runs.iter().flat_map(|r| &r.headlines) {
        assert!(serde_json::to_value(h).unwrap().get("no_score").is_none(), "{h:?}");
    }
}

#[test]
fn a_benchmark_series_is_overdue_like_a_stress_series() {
    let mut store = Store::open_in_memory().unwrap();
    for day in [0, 10, 20] {
        record(&mut store, "baseline", day, 1.0, &[]);
    }
    // The newest run is from 2026-01-21; 100 days later it is older than 30 days, 5 days later it is not.
    let late = Utc.with_ymd_and_hms(2026, 5, 1, 12, 0, 0).unwrap();
    let report = store.track(&track_req(Some(30.0), late), &LongParams::default()).expect("track");
    assert!(report.series[0].overdue, "{}", report.series[0].last_run_age_days);
    let soon = Utc.with_ymd_and_hms(2026, 1, 26, 12, 0, 0).unwrap();
    let report = store.track(&track_req(Some(30.0), soon), &LongParams::default()).expect("track");
    assert!(!report.series[0].overdue);
    let report = store.track(&track_req(None, late), &LongParams::default()).expect("track");
    assert!(!report.series[0].overdue);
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
