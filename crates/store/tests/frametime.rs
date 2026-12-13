//! Run-level frame-time analysis: merged per-iteration histograms, first-frame exclusion, the resolvability guard on
//! real GPU captures, workload gating, persisted == scanned.
use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use std::path::PathBuf;
use store::{FrameTimes, Store, is_scene_workload};
use workload_api::frametime::encode;
use workload_api::{CONTRACT_VERSION, Descriptor, Metric, Mode, Requirements, WorkloadClass};

/// gpu.ray with api=vulkan (ray query) at 256x256, 3 iterations: the per-frame timestamps are skewed (fast outliers).
const VK: [&[(&str, f64)]; 3] = [
    &[
        ("ft_min_ms", 0.000704),
        ("ft_max_ms", 0.039104),
        ("ft_first_ms", 0.00096),
        ("ft_hist_0", 2.0),
        ("ft_hist_23", 28.0),
        ("ft_hist_24", 29.0),
        ("ft_hist_28", 21.0),
        ("ft_hist_29", 107.0),
        ("ft_hist_30", 52.0),
        ("ft_hist_31", 39.0),
        ("ft_hist_32", 46.0),
        ("ft_hist_33", 134.0),
        ("ft_hist_34", 360.0),
        ("ft_hist_35", 184.0),
        ("ft_hist_36", 5.0),
        ("ft_hist_41", 53.0),
        ("ft_hist_42", 3.0),
    ],
    &[
        ("ft_min_ms", 0.000736),
        ("ft_max_ms", 0.038912),
        ("ft_first_ms", 0.000928),
        ("ft_hist_0", 2.0),
        ("ft_hist_23", 32.0),
        ("ft_hist_24", 25.0),
        ("ft_hist_28", 19.0),
        ("ft_hist_29", 101.0),
        ("ft_hist_30", 60.0),
        ("ft_hist_31", 30.0),
        ("ft_hist_32", 44.0),
        ("ft_hist_33", 144.0),
        ("ft_hist_34", 363.0),
        ("ft_hist_35", 187.0),
        ("ft_hist_40", 2.0),
        ("ft_hist_41", 49.0),
        ("ft_hist_42", 5.0),
    ],
    &[
        ("ft_min_ms", 0.000736),
        ("ft_max_ms", 0.03952),
        ("ft_first_ms", 0.00096),
        ("ft_hist_0", 2.0),
        ("ft_hist_23", 33.0),
        ("ft_hist_24", 24.0),
        ("ft_hist_28", 21.0),
        ("ft_hist_29", 99.0),
        ("ft_hist_30", 58.0),
        ("ft_hist_31", 37.0),
        ("ft_hist_32", 39.0),
        ("ft_hist_33", 150.0),
        ("ft_hist_34", 365.0),
        ("ft_hist_35", 178.0),
        ("ft_hist_36", 1.0),
        ("ft_hist_41", 52.0),
        ("ft_hist_42", 4.0),
    ],
];

/// gpu.ray with api=d3d12 at 256x256, 3 iterations: a tight distribution.
const DX: [&[(&str, f64)]; 3] = [
    &[
        ("ft_min_ms", 0.01232),
        ("ft_max_ms", 0.016032),
        ("ft_first_ms", 0.014368),
        ("ft_hist_28", 1.0),
        ("ft_hist_29", 1302.0),
        ("ft_hist_30", 232.0),
        ("ft_hist_31", 45.0),
        ("ft_hist_32", 1.0),
    ],
    &[
        ("ft_min_ms", 0.01232),
        ("ft_max_ms", 0.015712),
        ("ft_first_ms", 0.013888),
        ("ft_hist_28", 1.0),
        ("ft_hist_29", 1307.0),
        ("ft_hist_30", 227.0),
        ("ft_hist_31", 46.0),
    ],
    &[
        ("ft_min_ms", 0.012224),
        ("ft_max_ms", 0.016096),
        ("ft_first_ms", 0.014016),
        ("ft_hist_28", 4.0),
        ("ft_hist_29", 1318.0),
        ("ft_hist_30", 213.0),
        ("ft_hist_31", 45.0),
        ("ft_hist_32", 1.0),
    ],
];

fn metrics(fixture: &[(&str, f64)]) -> Vec<Metric> {
    fixture
        .iter()
        .map(|(n, v)| Metric {
            name: (*n).into(),
            unit: if n.starts_with("ft_hist_") { "count" } else { "ms" }.into(),
            value: *v,
        })
        .collect()
}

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

fn started(workload_id: &str) -> RunEvent {
    let mut spec = RunSpec::new(workload_id, Mode::Bench);
    spec.label = Some("ft".into());
    RunEvent::Started {
        run_id: uuid::Uuid::new_v4(),
        started_at: chrono::Utc::now(),
        spec,
        descriptor: descriptor(workload_id),
        resolved_params: json!({}),
        threads: 1,
        channels: Vec::new(),
        system: engine::SystemInfo::default(),
        affinity: Vec::new(),
        cycle: Vec::new(),
    }
}

fn iter(index: u64, extra: Vec<Metric>) -> RunEvent {
    RunEvent::Iteration(IterationRecord {
        repeat: 0,
        worker: 0,
        index,
        t_start_ns: index * 1000,
        duration_ns: 1000,
        ops: 1,
        bytes: 0,
        extra,
        lp: None,
    })
}

fn finished() -> RunEvent {
    RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 1,
        iterations: 3,
        errors: 0,
        repeats: vec![RepeatSummary {
            repeat: 0,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: 1.0,
            iterations: 3,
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
    })
}

/// WorkloadInfo of worker 0 of a composite run with the given (role, workload) pairs.
fn roles_info(roles: &[(&str, &str)]) -> RunEvent {
    let roles: Vec<Value> = roles
        .iter()
        .enumerate()
        .map(|(i, (role, workload))| {
            json!({
                "role": role, "workload": workload, "version": "1", "first_worker": i, "workers": 1,
                "ops_unit": "ops", "params": {}
            })
        })
        .collect();
    RunEvent::WorkloadInfo { repeat: 0, worker: 0, t_ns: 1, info: json!({"roles": roles, "info": {}}) }
}

/// A temp-file store plus a raw second connection to tamper with rows.
struct Db {
    path: PathBuf,
    store: Store,
}

impl Db {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("stressbench-frametime-{}.db", uuid::Uuid::new_v4()));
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

    /// Records `start`, then `pre` events, then one iteration per element of `extras`, then Finished.
    fn record(&mut self, start: RunEvent, pre: Vec<RunEvent>, extras: Vec<Vec<Metric>>) -> i64 {
        let mut rec = self.store.recorder();
        let id = rec.record(&start).expect("started").expect("id");
        for ev in &pre {
            rec.record(ev).expect("event");
        }
        for (i, extra) in extras.into_iter().enumerate() {
            rec.record(&iter(i as u64, extra)).expect("iteration");
        }
        rec.record(&finished()).expect("finished");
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

/// 60 frames of 0.32 ms whose first frame took 0.4 ms.
fn steady_batch() -> Vec<Metric> {
    let mut ns = vec![320_000.0; 60];
    ns[0] = 400_000.0;
    encode(&ns)
}

#[test]
fn raster_run_excludes_the_first_frame_of_each_batch_and_persists() {
    let mut db = Db::new();
    let id = db.record(started("gpu.raster"), vec![], vec![steady_batch(), steady_batch(), steady_batch()]);
    let f = db.store.frame_times(id).unwrap().expect("frame times");
    assert_eq!(f.iterations, 3);
    assert_eq!(f.first_excluded, 3);
    assert_eq!(f.stats.frames, 180 - 3);
    assert!(f.stats.resolvable);
    assert_eq!(f.stats.stutter_frames, 0);
    assert!((f.stats.p50_ms - 0.32).abs() < 0.32 * 0.05, "{}", f.stats.p50_ms);
    let w = f.with_first.expect("with first");
    assert_eq!(w.frames, 180);
    assert!(f.first_median_ms.expect("first median") > 0.38);
    // Persisted at run end, and the stored value is what the reader returns.
    let d = db.derived(id).expect("derived_json");
    assert!(d.contains("\"v\":6") && d.contains("frame_times"), "{d}");
    let line = f.summary_line();
    assert!(line.starts_with("Frame times (GPU render, 177 frames in 3 batches): median "), "{line}");
    assert!(line.contains("0 stutter frames (> ") && line.contains("= 2× median)"), "{line}");
    assert!(line.contains("first frame of each batch excluded (median "), "{line}");
    let kv = f.key_values();
    let get = |k: &str| kv.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    assert_eq!(get("Frames"), Some("177 in 3 batches"));
    assert!(get("1% low").is_some_and(|v| v.ends_with("fps (mean of the slowest 1%)")));
    assert!(get("First frame").is_some_and(|v| v.starts_with("excluded: 3 frames, median ")));
    assert!(get("Including first frames").is_some());
    // Persisted == scanned.
    db.set_derived(id, None);
    assert_eq!(db.store.frame_times(id).unwrap().as_ref(), Some(&f));
}

#[test]
fn frame_times_cover_only_the_iterations_that_carry_a_histogram() {
    let mut db = Db::new();
    let plain = || vec![Metric { name: "m".into(), unit: "u".into(), value: 1.0 }];
    let mixed = db.record(
        started("gpu.raster"),
        vec![],
        vec![steady_batch(), plain(), steady_batch(), Vec::new(), steady_batch(), plain()],
    );
    let all = db.record(started("gpu.raster"), vec![], vec![steady_batch(), steady_batch(), steady_batch()]);
    let f = db.store.frame_times(mixed).unwrap().expect("frame times");
    assert_eq!(f.iterations, 3);
    assert_eq!(f.stats.frames, 180 - 3);
    assert!((f.stats.p50_ms - 0.32).abs() < 0.32 * 0.05, "{}", f.stats.p50_ms);
    // Same frames, same statistics as the run that has a histogram in every iteration.
    assert_eq!(Some(&f), db.store.frame_times(all).unwrap().as_ref());
    // Persisted == scanned.
    db.set_derived(mixed, None);
    assert_eq!(db.store.frame_times(mixed).unwrap().as_ref(), Some(&f));
    // A run where no iteration has one has no frame times.
    let none = db.record(started("gpu.raster"), vec![], vec![plain(), Vec::new()]);
    assert_eq!(db.store.frame_times(none).unwrap(), None);
}

fn check_fixtures(workload: &str, fixtures: &[&[(&str, f64)]; 3], resolvable: bool) {
    let verdict = |f: &FrameTimes, what: &str| {
        let s = &f.stats;
        assert_eq!(s.resolvable, resolvable, "{workload} {what}: p1 {} p50 {} ({s:?})", s.p1_ms, s.p50_ms);
        assert_eq!(f.summary_line().contains("not resolvable"), !resolvable, "{workload} {what}");
    };
    // Each capture as its own one-iteration run.
    for (i, fx) in fixtures.iter().enumerate() {
        let mut db = Db::new();
        let id = db.record(started(workload), vec![], vec![metrics(fx)]);
        let f = db.store.frame_times(id).unwrap().expect("frame times");
        assert_eq!(f.iterations, 1);
        verdict(&f, &format!("capture {i}"));
    }
    // All three merged in one run.
    let mut db = Db::new();
    let id = db.record(started(workload), vec![], fixtures.iter().map(|fx| metrics(fx)).collect());
    let f = db.store.frame_times(id).unwrap().expect("frame times");
    assert_eq!(f.iterations, 3);
    verdict(&f, "merged");
}

#[test]
fn vulkan_ray_query_timestamp_skew_is_not_resolvable() {
    check_fixtures("gpu.ray", &VK, false);
    // The not-resolvable report rows are Frames, Status and Min / max only.
    let mut db = Db::new();
    let id = db.record(started("gpu.ray"), vec![], VK.iter().map(|fx| metrics(fx)).collect());
    let kv = db.store.frame_times(id).unwrap().expect("frame times").key_values();
    let names: Vec<&str> = kv.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(names, ["Frames", "Status", "Min / max"]);
    assert!(kv[1].1.starts_with("not resolvable: fastest 1% "), "{}", kv[1].1);
}

#[test]
fn d3d12_ray_tracing_frame_times_are_resolvable() {
    check_fixtures("gpu.ray", &DX, true);
}

#[test]
fn non_scene_workloads_are_never_analysed() {
    let mut db = Db::new();
    let cpu = db.record(started("cpu.mock"), vec![], vec![steady_batch()]);
    assert_eq!(db.store.frame_times(cpu).unwrap(), None);
    let fp32 = db.record(started("gpu.compute"), vec![], vec![steady_batch()]);
    assert_eq!(db.store.frame_times(fp32).unwrap(), None);
    db.set_derived(fp32, None);
    assert_eq!(db.store.frame_times(fp32).unwrap(), None);
}

#[test]
fn composite_run_is_analysed_iff_its_gpu_role_is_a_scene() {
    let mut db = Db::new();
    let scene = db.record(
        started("sys.mixed"),
        vec![roles_info(&[("cpu", "cpu.fp64"), ("gpu", "gpu.raster")])],
        vec![steady_batch(), steady_batch()],
    );
    let f = db.store.frame_times(scene).unwrap().expect("scene role");
    assert_eq!(f.iterations, 2);
    let power = db.record(
        started("sys.mixed"),
        vec![roles_info(&[("cpu", "cpu.fp64"), ("gpu", "gpu.heat")])],
        vec![steady_batch(), steady_batch()],
    );
    assert_eq!(db.store.frame_times(power).unwrap(), None);
    db.set_derived(power, None);
    assert_eq!(db.store.frame_times(power).unwrap(), None);
}

#[test]
fn scene_workload_ids() {
    for yes in ["gpu.raster", "gpu.ray"] {
        assert!(is_scene_workload(yes), "{yes}");
    }
    for no in [
        "gpu.compute", "gpu.fp32", "gpu.rtx", "cpu.rt", "gpu.rasterx", "gpu.", "sys.mixed", "", "gpu.rt",
        "gpu.raster.d3d12", "gpu.rt.d3d12", "gpu.rays",
    ] {
        assert!(!is_scene_workload(no), "{no}");
    }
}

#[test]
fn old_version_derived_json_is_rescanned() {
    let mut db = Db::new();
    let id = db.record(started("gpu.raster"), vec![], vec![steady_batch(), steady_batch()]);
    let want = db.store.frame_times(id).unwrap().expect("frame times");
    db.set_derived(id, Some(r#"{"v":5,"repeat_clocks":[],"core_map":null,"roles":null,"role_clocks":null}"#));
    assert_eq!(db.store.frame_times(id).unwrap().expect("rescanned"), want);
    // A current-version blob is served as is (no frame_times means "nothing to show").
    db.set_derived(id, Some(r#"{"v":6,"repeat_clocks":[],"core_map":null,"roles":null,"role_clocks":null}"#));
    assert_eq!(db.store.frame_times(id).unwrap(), None);
}

#[test]
fn one_frame_per_batch_keeps_the_only_frame() {
    let mut db = Db::new();
    let one = || encode(&[320_000.0]);
    let id = db.record(started("gpu.raster"), vec![], vec![one(), one(), one()]);
    let f = db.store.frame_times(id).unwrap().expect("frame times");
    assert_eq!(f.iterations, 3);
    assert_eq!(f.first_excluded, 0);
    assert_eq!(f.stats.frames, 3);
    assert_eq!(f.with_first, None);
}

#[test]
fn run_without_histogram_has_no_frame_times() {
    let mut db = Db::new();
    let plain = Metric { name: "gpu_ms".into(), unit: "ms".into(), value: 12.0 };
    let id = db.record(started("gpu.raster"), vec![], vec![vec![plain]]);
    assert_eq!(db.store.frame_times(id).unwrap(), None);
}
