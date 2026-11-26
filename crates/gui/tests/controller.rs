use engine::{Pinning, RunSpec, RunStatus};
use gui::controller::{HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_registry, lock_live};
use gui::live::{LiveStatus, StoreStatus};
use std::time::{Duration, Instant};
use workload_api::Mode;

fn spec(mode: Mode, secs: u64, repeats: Option<u32>) -> RunSpec {
    let mut s = RunSpec::new("cpu.int-mix", mode);
    s.duration = Duration::from_secs(secs);
    s.threads = 2;
    s.params = serde_json::json!({"steps": 100000});
    s.telemetry_interval = Duration::from_millis(100);
    if let Some(r) = repeats {
        s.repeats = r;
    }
    s
}

fn wait_idle(ctrl: &mut RunController, timeout: Duration) {
    let t0 = Instant::now();
    while ctrl.is_running() {
        assert!(
            t0.elapsed() < timeout,
            "run did not finish within {timeout:?}"
        );
        ctrl.poll();
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn status_of(ctrl: &RunController) -> engine::RunSummary {
    let live = ctrl.live().expect("live state");
    let g = lock_live(&live);
    match &g.status {
        LiveStatus::Finished(s) => s.clone(),
        LiveStatus::Running => panic!("still running"),
    }
}

fn series_last_t(ctrl: &RunController, id: &str) -> (usize, f64) {
    let live = ctrl.live().unwrap();
    let g = lock_live(&live);
    let s = g.series.iter().find(|s| s.desc.id == id).expect("series");
    (s.ring.len(), s.ring.last_t().unwrap_or(0.0))
}

#[test]
fn completes_with_data() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    ctrl.start(spec(Mode::Stress, 2, None)).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let s = status_of(&ctrl);
    assert_eq!(s.status, RunStatus::Completed);
    let live = ctrl.live().unwrap();
    let g = lock_live(&live);
    assert!(g.iterations > 0);
    assert!(!g.throughput.is_empty());
    assert_eq!(g.late_dropped(), 0);
    drop(g);
    assert!(series_last_t(&ctrl, "synthetic.package_temp").0 >= 5);
}

#[test]
fn memory_workloads_complete() {
    let small = |kernel: &str| serde_json::json!({"kernel": kernel, "size_mib": 1, "passes": 1, "pages": "normal"});
    let cases = [
        ("mem.bandwidth", small("copy")),
        ("mem.bandwidth", small("write")),
        ("mem.bandwidth", small("read")),
        ("mem.bandwidth", small("write_nt")),
        ("mem.bandwidth", small("copy_nt")),
        ("mem.latency", serde_json::json!({"size_mib": 1, "hops": 1000, "pages": "normal"})),
        ("mem.latency", serde_json::json!({"size_mib": 1, "hops": 1000, "pages": "normal", "numa": "local"})),
        ("mem.pattern", serde_json::json!({"size_mib": 1, "pages": "normal"})),
        ("mem.pattern", serde_json::json!({"size_mib": 1, "pages": "normal", "test": "random"})),
    ];
    for (id, params) in cases {
        let mut ctrl = RunController::new(default_registry().unwrap());
        let mut s = RunSpec::new(id, Mode::Stress);
        s.duration = Duration::from_secs(1);
        s.threads = 2;
        s.params = params.clone();
        s.telemetry_interval = Duration::from_millis(100);
        ctrl.start(s).unwrap();
        wait_idle(&mut ctrl, Duration::from_secs(30));
        let sum = status_of(&ctrl);
        assert_eq!(sum.status, RunStatus::Completed, "{id} {params}: {:?}", sum.failure);
        assert_eq!(sum.errors, 0, "{id} {params}");
        assert!(sum.failure.is_none(), "{id} {params}");
    }
}

#[test]
fn cancel_yields_cancelled() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    ctrl.start(spec(Mode::Stress, 60, None)).unwrap();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(500) {
        ctrl.poll();
        std::thread::sleep(Duration::from_millis(20));
    }
    ctrl.stop();
    wait_idle(&mut ctrl, Duration::from_secs(10));
    assert_eq!(status_of(&ctrl).status, RunStatus::Cancelled);
}

#[test]
fn start_while_running_errs_and_shutdown_stops() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    ctrl.start(spec(Mode::Stress, 60, None)).unwrap();
    assert!(ctrl.start(spec(Mode::Stress, 60, None)).is_err());
    ctrl.shutdown();
    assert!(!ctrl.is_running());
}

#[test]
fn bench_timestamps_run_continuously_across_repeats() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    ctrl.start(spec(Mode::Bench, 1, Some(2))).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let s = status_of(&ctrl);
    assert_eq!(s.status, RunStatus::Completed);
    assert_eq!(s.repeats.len(), 2);
    let live = ctrl.live().unwrap();
    let thr_last = lock_live(&live).throughput.last_t().unwrap_or(0.0);
    assert!(thr_last > 1.5, "throughput last t = {thr_last}");
    assert_eq!(lock_live(&live).late_dropped(), 0);
    let (_, temp_last) = series_last_t(&ctrl, "synthetic.package_temp");
    assert!(temp_last > 1.5, "temp last t = {temp_last}");
}

fn log_lines(ctrl: &RunController) -> Vec<String> {
    let live = ctrl.live().unwrap();
    lock_live(&live).log.iter().cloned().collect()
}

#[test]
fn stores_run_to_db() {
    let path = std::env::temp_dir().join(format!("sb-gui-{}.db", uuid::Uuid::new_v4()));
    let mut ctrl = RunController::new(default_registry().unwrap());
    let opts = RunOptions {
        telemetry: TelemetryChoice::Synthetic,
        hw_errors: HwErrorsChoice::None,
        store_path: Some(path.clone()),
        module_dir: None,
    };
    ctrl.start_with(spec(Mode::Stress, 1, None), &opts).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let live = ctrl.live().unwrap();
    let st = lock_live(&live).store.clone();
    let StoreStatus::Stored(id) = st else {
        panic!("expected Stored, got {st:?}")
    };
    drop(live);
    drop(ctrl);
    let detail = store::Store::open(&path).unwrap().get_run(id).unwrap();
    assert!(detail.row.status.is_some(), "run row has no final status");
    for ext in ["", "-wal", "-shm"] {
        let mut p = path.clone().into_os_string();
        p.push(ext);
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn auto_sources_never_fail_start() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    let mut s = spec(Mode::Stress, 1, None);
    s.stop_on_error = false;
    let opts = RunOptions {
        telemetry: TelemetryChoice::Auto,
        hw_errors: HwErrorsChoice::Auto,
        store_path: None,
        module_dir: None,
    };
    ctrl.start_with(s, &opts).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let _ = status_of(&ctrl); // reached Finished, any status
    let live = ctrl.live().unwrap();
    let notes = lock_live(&live).notes.clone();
    eprintln!("auto notes: {notes:#?}");
    assert!(notes.iter().any(|n| n.starts_with("telemetry:")));
    assert!(notes.iter().any(|n| n.starts_with("hw-errors:")));
}

#[test]
fn explicit_pawnio_with_bad_module_dir_errs() {
    let bad = std::env::temp_dir().join(format!("sb-no-such-{}", uuid::Uuid::new_v4()));
    let mut ctrl = RunController::new(default_registry().unwrap());
    let opts = RunOptions {
        telemetry: TelemetryChoice::Pawnio,
        hw_errors: HwErrorsChoice::None,
        store_path: None,
        module_dir: Some(bad),
    };
    let err = ctrl.start_with(spec(Mode::Stress, 1, None), &opts).unwrap_err();
    assert!(err.contains("PawnIO unavailable"), "{err}");
    assert!(!ctrl.is_running());
}

#[test]
fn pinning_cores_and_core_cycle_run() {
    let ids: Vec<u32> = platform::cached()
        .topology
        .cores
        .iter()
        .filter(|c| !c.lps.is_empty())
        .map(|c| c.id)
        .collect();
    if ids.len() < 2 {
        eprintln!("skipping: fewer than 2 usable cores");
        return;
    }
    let mut ctrl = RunController::new(default_registry().unwrap());
    let mut s = spec(Mode::Stress, 1, None);
    s.threads = 0;
    s.pinning = Pinning::Cores;
    s.cores = vec![ids[0]];
    ctrl.start(s).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let _ = status_of(&ctrl);
    assert!(log_lines(&ctrl).iter().any(|l| l.starts_with("pinned 1 workers")));

    let mut s = spec(Mode::Stress, 1, None);
    s.threads = 0;
    s.pinning = Pinning::CoreCycle;
    s.cores = vec![ids[0], ids[1]];
    s.cycle_dwell = Duration::from_millis(100);
    ctrl.start(s).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let _ = status_of(&ctrl);
    assert!(log_lines(&ctrl).iter().any(|l| l.starts_with("core cycle: 2 cores")));
}
