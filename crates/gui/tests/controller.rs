use engine::{RunSpec, RunStatus};
use gui::controller::{RunController, default_registry, lock_live};
use gui::live::LiveStatus;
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
    drop(g);
    assert!(series_last_t(&ctrl, "synthetic.package_temp").0 >= 5);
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
    let (_, temp_last) = series_last_t(&ctrl, "synthetic.package_temp");
    assert!(temp_last > 1.5, "temp last t = {temp_last}");
}
