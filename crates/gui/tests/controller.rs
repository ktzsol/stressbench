use engine::{Pinning, RunSpec, RunStatus};
use gui::controller::{HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_registry, lock_live};
use gui::live::{LiveStatus, StoreStatus};
use gui::suite_run::lock_suite;
use std::sync::Arc;
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Mode, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

fn spec(mode: Mode, secs: u64, repeats: Option<u32>) -> RunSpec {
    let mut s = RunSpec::new("cpu.clock", mode);
    s.duration = Duration::from_secs(secs);
    s.threads = 2;
    s.params = serde_json::json!({"method": "mix", "mix_steps": 100000});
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
        ("mem.stability", serde_json::json!({"size_mib": 1, "pages": "normal"})),
        ("mem.stability", serde_json::json!({"size_mib": 1, "pages": "normal", "test": "random"})),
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
    assert!(err.contains("PawnIO") && err.contains("unavailable"), "{err}");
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

// ---- suites ----

fn temp_db() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("sb-gui-suite-{}.db", uuid::Uuid::new_v4()))
}

fn remove_db(path: &std::path::Path) {
    for ext in ["", "-wal", "-shm"] {
        let mut p = path.to_path_buf().into_os_string();
        p.push(ext);
        let _ = std::fs::remove_file(p);
    }
}

fn store_opts(path: Option<&std::path::Path>) -> RunOptions {
    RunOptions {
        telemetry: TelemetryChoice::Synthetic,
        hw_errors: HwErrorsChoice::None,
        store_path: path.map(std::path::Path::to_path_buf),
        module_dir: None,
    }
}

/// A suite of `cpu.clock` stress steps of `secs` seconds each, plus raw JSON fragments for extra steps.
fn suite_def(steps: &[String]) -> suite::SuiteDef {
    let text = format!(r#"{{"name": "gui-test", "description": "t", "steps": [{}]}}"#, steps.join(","));
    suite::SuiteDef::from_json(&text, "test").expect("suite json")
}

fn cpu_step(secs: u32) -> String {
    format!(
        r#"{{"workload": "cpu.clock", "mode": "stress", "duration": "{secs}s", "threads": 2,
            "params": {{"method": "mix", "mix_steps": 100000}}, "telemetry_interval": "100ms"}}"#
    )
}

fn suite_summary(ctrl: &RunController) -> suite::SuiteSummary {
    let p = ctrl.suite_progress().expect("suite progress");
    let g = lock_suite(&p);
    assert!(g.error.is_none(), "{:?}", g.error);
    g.summary.clone().expect("suite summary")
}

#[test]
fn suite_runs_and_stores_steps() {
    let path = temp_db();
    let mut ctrl = RunController::new(default_registry().unwrap());
    let def = suite_def(&[cpu_step(1), cpu_step(1)]);
    ctrl.start_suite(def, None, None, None, &store_opts(Some(&path))).unwrap();
    assert!(ctrl.is_running() && ctrl.is_suite_running());
    wait_idle(&mut ctrl, Duration::from_secs(60));
    assert!(!ctrl.is_suite_running());
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Completed);
    assert_eq!(sum.steps.len(), 2);
    assert!(sum.steps.iter().all(|r| r.run_id.is_some() && r.outcome == suite::StepOutcome::Completed));
    let id = lock_suite(&ctrl.suite_progress().unwrap()).suite_id.expect("stored suite id");
    // The last step's live state stays reachable after the suite ended.
    assert!(matches!(status_of(&ctrl).status, RunStatus::Completed));
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    let row = s.get_suite(id).unwrap();
    assert_eq!(row.status.as_deref(), Some("completed"));
    assert_eq!(s.suite_runs(id).unwrap().len(), 2);
    let stored: suite::SuiteSummary = serde_json::from_str(row.summary_json.as_deref().unwrap()).unwrap();
    assert_eq!(stored.steps.len(), 2);
    drop(s);
    remove_db(&path);
}

#[test]
fn suite_ambient_reaches_every_stored_run_spec() {
    let path = temp_db();
    let mut ctrl = RunController::new(default_registry().unwrap());
    let def = suite_def(&[cpu_step(1), cpu_step(1)]);
    ctrl.start_suite(def, None, Some(21.5), None, &store_opts(Some(&path))).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    assert_eq!(suite_summary(&ctrl).status, RunStatus::Completed);
    let id = lock_suite(&ctrl.suite_progress().unwrap()).suite_id.expect("stored suite id");
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    let runs = s.suite_runs(id).unwrap();
    assert_eq!(runs.len(), 2);
    for (_, run) in &runs {
        let spec = s.get_run(run.id).unwrap().spec_json;
        assert!(spec.contains("\"ambient_c\":21.5"), "{spec}");
    }
    drop(s);
    remove_db(&path);
}

#[test]
fn suite_cancel_stops_after_current_step() {
    let path = temp_db();
    let mut ctrl = RunController::new(default_registry().unwrap());
    let def = suite_def(&[cpu_step(30), cpu_step(30)]);
    ctrl.start_suite(def, None, None, None, &store_opts(Some(&path))).unwrap();
    let t0 = Instant::now();
    loop {
        assert!(t0.elapsed() < Duration::from_secs(20), "step 1 did not start");
        let p = ctrl.suite_progress().unwrap();
        let running_step_1 = lock_suite(&p).current.as_ref().is_some_and(|(k, _)| *k == 1);
        let live_running = lock_suite(&p).live.as_ref().is_some_and(|l| matches!(lock_live(l).status, LiveStatus::Running));
        if running_step_1 && live_running {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    ctrl.stop();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Cancelled);
    assert_eq!(sum.steps[0].outcome, suite::StepOutcome::Cancelled);
    assert!(sum.steps[0].run_id.is_some());
    assert_eq!(sum.steps[1].outcome, suite::StepOutcome::NotRun);
    let id = lock_suite(&ctrl.suite_progress().unwrap()).suite_id.unwrap();
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    assert_eq!(s.get_suite(id).unwrap().status.as_deref(), Some("cancelled"));
    drop(s);
    remove_db(&path);
}

#[test]
fn suite_optional_missing_workload_is_skipped() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    let missing = r#"{"workload": "gpu.nonexistent", "optional": true, "duration": "1s"}"#.to_string();
    let def = suite_def(&[cpu_step(1), missing, cpu_step(1)]);
    ctrl.start_suite(def, Some("lbl".into()), None, None, &store_opts(None)).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Completed);
    assert!(matches!(sum.steps[1].outcome, suite::StepOutcome::Skipped(_)), "{:?}", sum.steps);
    assert_eq!(sum.steps[2].outcome, suite::StepOutcome::Completed);
    assert_eq!(sum.steps[0].run_id, None);
    let p = ctrl.suite_progress().unwrap();
    let g = lock_suite(&p);
    assert_eq!(g.suite_id, None);
    assert_eq!(g.steps.len(), 3);
    assert_eq!(g.planned, 3);
    assert_eq!(g.titles, ["cpu.clock", "gpu.nonexistent", "cpu.clock"]);
}

#[test]
fn suite_invalid_preflight_errs_and_stores_nothing() {
    let path = temp_db();
    let mut ctrl = RunController::new(default_registry().unwrap());
    let bad = r#"{"workload": "cpu.clock", "params": {"method": "mix"}, "pin": "cores", "cores": [100000],
        "duration": "1s"}"#
        .to_string();
    let def = suite_def(&[bad, cpu_step(1)]);
    let err = ctrl.start_suite(def, None, None, None, &store_opts(Some(&path))).unwrap_err();
    assert!(err.contains("Step 1"), "{err}");
    assert!(!ctrl.is_running() && !ctrl.is_suite_running());
    assert!(ctrl.suite_progress().is_none());
    // Nothing was stored: the database was not even opened, or holds no suite.
    if path.exists() {
        assert!(store::Store::open(&path).unwrap().list_suites(10).unwrap().is_empty());
    }
    remove_db(&path);
}

#[test]
fn suite_overlay_is_strict() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    let opts = RunOptions { telemetry: TelemetryChoice::None, hw_errors: HwErrorsChoice::None, ..RunOptions::default() };
    let temp = suite::AbortDef { temp_c: Some(90.0), ..Default::default() };
    let err = ctrl.start_suite(suite_def(&[cpu_step(1)]), None, None, Some(temp), &opts).unwrap_err();
    // An ordinary suite keeps its per-step refusal text (a cycle's is one line without the step).
    assert!(err.starts_with("Step 1 (cpu.clock): abort limits: "), "{err}");
    assert!(!ctrl.is_running());
    let stall = suite::AbortDef { stall: Some(Duration::from_secs(30)), ..Default::default() };
    ctrl.start_suite(suite_def(&[cpu_step(1)]), None, None, Some(stall), &opts).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    assert_eq!(suite_summary(&ctrl).status, RunStatus::Completed);
}

#[test]
fn suite_and_run_exclude_each_other() {
    let mut ctrl = RunController::new(default_registry().unwrap());
    ctrl.start_suite(suite_def(&[cpu_step(30)]), None, None, None, &store_opts(None)).unwrap();
    let err = ctrl.start_with(spec(Mode::Stress, 1, None), &RunOptions::default()).unwrap_err();
    assert_eq!(err, "a run is already active");
    assert!(ctrl.start_suite(suite_def(&[cpu_step(1)]), None, None, None, &store_opts(None)).is_err());
    ctrl.shutdown();
    assert!(!ctrl.is_running());

    ctrl.start(spec(Mode::Stress, 30, None)).unwrap();
    assert!(ctrl.start_suite(suite_def(&[cpu_step(1)]), None, None, None, &store_opts(None)).is_err());
    ctrl.shutdown();
    assert!(!ctrl.is_running());
}

#[test]
fn suite_shutdown_finishes_the_stored_suite() {
    let path = temp_db();
    let mut ctrl = RunController::new(default_registry().unwrap());
    ctrl.start_suite(suite_def(&[cpu_step(30), cpu_step(30)]), None, None, None, &store_opts(Some(&path))).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let t0 = Instant::now();
    ctrl.shutdown();
    assert!(t0.elapsed() < Duration::from_secs(20), "shutdown took {:?}", t0.elapsed());
    assert!(!ctrl.is_running());
    let p = ctrl.suite_progress().expect("last suite kept");
    let id = lock_suite(&p).suite_id.expect("stored");
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    assert_eq!(s.get_suite(id).unwrap().status.as_deref(), Some("cancelled"));
    drop(s);
    remove_db(&path);
}

// ---- "Stop on error" of the Bench page ----

/// A workload whose result check fails after every iteration.
struct VerifyFails;

impl WorkloadFactory for VerifyFails {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "test.verify-fails".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "verify fails".into(),
            description: "a result check that always fails".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object", "additionalProperties": false, "properties": {}}),
            default_params: serde_json::json!({}),
            ops_unit: "ops".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(VerifyFailsWl)
    }
}

struct VerifyFailsWl;

impl Workload for VerifyFailsWl {
    fn prepare(&mut self, _ctx: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(IterationResult { ops: 10, bytes: 0, extra: vec![] })
    }
    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Fail { errors: 1, detail: "[single cpu.clock] wrong result".into() }
    }
}

/// Runs a bench spec like the Bench page builds it (3 repeats, stop on error on or off) on the failing workload
/// against a temp store; returns the stored status and the stored summary of the run.
fn run_failing_bench(stop_on_error: bool) -> (String, engine::RunSummary) {
    let mut registry = engine::Registry::new();
    registry.register(Arc::new(VerifyFails)).expect("register");
    let mut ctrl = RunController::new(registry);
    let mut s = RunSpec::new("test.verify-fails", Mode::Bench);
    s.stop_on_error = stop_on_error;
    s.error_stop_fails = stop_on_error;
    s.threads = 1;
    s.duration = Duration::from_secs(5);
    s.max_iterations = Some(5);
    s.telemetry_interval = Duration::from_millis(100);
    assert_eq!(s.repeats, 3);
    let path = temp_db();
    ctrl.start_with(s, &store_opts(Some(&path))).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    let live = ctrl.live().unwrap();
    let StoreStatus::Stored(id) = lock_live(&live).store.clone() else { panic!("the run was not stored") };
    drop(live);
    drop(ctrl);
    let detail = store::Store::open(&path).unwrap().get_run(id).unwrap();
    let status = detail.row.status.clone().expect("a final status");
    let summary: engine::RunSummary = serde_json::from_str(detail.summary_json.as_deref().unwrap()).unwrap();
    remove_db(&path);
    (status, summary)
}

/// A real `bench.gpu` run (one repeat, the spec the Bench page builds otherwise) into a temporary store: the VRAM and
/// 3D mixed headlines are stored outside the overall score, and the overall score is there. Needs a GPU and runs about
/// 2 minutes.
#[test]
#[ignore = "needs a GPU; about 2 minutes"]
fn a_real_gpu_benchmark_stores_the_vram_and_mixed_headlines_outside_the_overall() {
    use store::score::{NotScored, RunScore};
    let def = analysis::bench::bench_def("bench.gpu").expect("bench.gpu");
    let mut ctrl = RunController::new(default_registry().unwrap());
    let mut s = RunSpec::new(def.id, Mode::Bench);
    s.repeats = 1;
    s.duration = Duration::from_secs(analysis::bench::run_duration_secs(def));
    s.params = serde_json::json!({});
    let path = temp_db();
    let started = Instant::now();
    ctrl.start_with(s, &store_opts(Some(&path))).expect("the one-repeat spec is accepted");
    wait_idle(&mut ctrl, Duration::from_secs(600));
    let elapsed = started.elapsed();
    let live = ctrl.live().unwrap();
    let StoreStatus::Stored(id) = lock_live(&live).store.clone() else { panic!("the run was not stored") };
    drop(live);
    drop(ctrl);
    let st = store::Store::open(&path).unwrap();
    let detail = st.get_run(id).unwrap();
    let summary: engine::RunSummary = serde_json::from_str(detail.summary_json.as_deref().unwrap()).unwrap();
    let row = st.list_runs(0).unwrap().into_iter().find(|r| r.id == id).expect("the run row");
    drop(st);
    remove_db(&path);
    eprintln!("real bench.gpu run: {:.1} s wall, status {:?}", elapsed.as_secs_f64(), summary.status);
    for h in &row.headlines {
        eprintln!("  {} (in overall: {}): {}", h.name, h.in_overall, h.compact());
    }
    eprintln!("  overall: {}", row.score.text());
    let names: Vec<&str> = row.headlines.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, ["Compute", "Raster", "Ray tracing", "VRAM", "3D mixed"], "{:?}", row.headlines);
    let outside: Vec<&str> = row.headlines.iter().filter(|h| !h.in_overall).map(|h| h.key.as_str()).collect();
    assert_eq!(outside, ["vram", "mixed"], "{:?}", row.headlines);
    for h in &row.headlines {
        let supported = !matches!(h.score, RunScore::NotScored(NotScored::NotSupported { .. }));
        assert!(!supported || matches!(h.score, RunScore::Scored { .. }), "{} is not scored: {:?}", h.name, h.score);
    }
    assert!(matches!(row.score, RunScore::Scored { .. }), "overall: {:?}", row.score);
    assert_eq!((summary.errors, summary.hw_errors), (0, 0));
    assert_eq!(summary.status, RunStatus::Completed);
}

#[test]
fn a_benchmark_stopped_on_error_is_stored_as_failed_naming_the_error() {
    let (status, summary) = run_failing_bench(true);
    assert_eq!(status, "failed");
    assert_eq!(summary.status, RunStatus::Failed);
    let failure = summary.failure.expect("a stored failure");
    assert_eq!(failure.kind, ErrorKind::HardwareFault);
    assert!(failure.message.starts_with("Stopped on error: verify failed: "), "{}", failure.message);
    assert!(failure.message.contains("wrong result"), "{}", failure.message);
    assert!(summary.errors >= 1);
    assert!(summary.repeats.len() < 3, "the run stopped early: {} repeats", summary.repeats.len());
}

#[test]
fn a_benchmark_without_stop_on_error_runs_to_the_end_and_is_stored_with_errors() {
    let (status, summary) = run_failing_bench(false);
    assert_eq!(status, "completed_with_errors");
    assert_eq!(summary.status, RunStatus::CompletedWithErrors);
    assert!(summary.failure.is_none());
    assert_eq!(summary.repeats.len(), 3);
}

// ---- the Stress page's Cycle (one suite over a part's workloads) ----

/// How a mock cycle workload behaves.
#[derive(Clone, Copy)]
enum Behaviour {
    /// Runs and verifies.
    Fine,
    /// Runs; its result check fails after every iteration.
    VerifyFails,
    /// `prepare` says the device is unsupported.
    Unsupported,
}

struct Mock {
    id: &'static str,
    name: &'static str,
    how: Behaviour,
}

impl WorkloadFactory for Mock {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: self.id.into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: self.name.into(),
            description: "a cycle test workload".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object", "additionalProperties": false, "properties": {}}),
            default_params: serde_json::json!({}),
            ops_unit: "ops".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(MockWl(self.how))
    }
}

struct MockWl(Behaviour);

impl Workload for MockWl {
    fn prepare(&mut self, _ctx: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        match self.0 {
            Behaviour::Unsupported => Err(WlError::new(ErrorKind::Unsupported, "no such device on this PC")),
            _ => Ok(()),
        }
    }
    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(IterationResult { ops: 10, bytes: 0, extra: vec![] })
    }
    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        match self.0 {
            Behaviour::VerifyFails => VerifyOutcome::Fail { errors: 1, detail: "wrong result".into() },
            _ => VerifyOutcome::Pass,
        }
    }
}

fn mock_ctrl(mocks: Vec<Mock>) -> RunController {
    let mut registry = engine::Registry::new();
    for m in mocks {
        registry.register(Arc::new(m)).expect("register");
    }
    RunController::new(registry)
}

fn plan_of(workloads: &[(&str, &str)], count: u32, secs: u64) -> gui::cycle::CyclePlan {
    gui::cycle::CyclePlan {
        part: "Test".into(),
        key: "test".into(),
        workloads: workloads
            .iter()
            .map(|(id, name)| gui::cycle::CycleWorkload {
                id: (*id).into(),
                name: (*name).into(),
                params: serde_json::json!({}),
            })
            .collect(),
        count,
        workload_secs: secs,
    }
}

fn stored_summary(s: &store::Store, run_id: i64) -> engine::RunSummary {
    serde_json::from_str(s.get_run(run_id).unwrap().summary_json.as_deref().expect("a stored summary")).unwrap()
}

#[test]
fn cycle_runs_every_workload_per_cycle_in_order_as_linked_stored_runs() {
    let path = temp_db();
    let mut ctrl = mock_ctrl(vec![
        Mock { id: "test.a", name: "Alpha", how: Behaviour::Fine },
        Mock { id: "test.b", name: "Beta", how: Behaviour::Fine },
    ]);
    let plan = plan_of(&[("test.a", "Alpha"), ("test.b", "Beta")], 2, 1);
    ctrl.start_cycle(plan, None, None, None, &store_opts(Some(&path))).unwrap();
    {
        let p = ctrl.suite_progress().unwrap();
        let g = lock_suite(&p);
        let info = g.cycle.as_ref().expect("a cycle");
        assert_eq!((info.part.as_str(), info.workloads, info.count), ("Test", 2, 2));
        assert_eq!(g.planned, 4);
        assert_eq!(g.titles, ["Alpha", "Beta", "Alpha", "Beta"]);
    }
    wait_idle(&mut ctrl, Duration::from_secs(60));
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Completed);
    assert!(sum.steps.iter().all(|r| r.outcome == suite::StepOutcome::Completed && r.run_id.is_some()));
    let id = lock_suite(&ctrl.suite_progress().unwrap()).suite_id.expect("stored suite id");
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    let row = s.get_suite(id).unwrap();
    assert_eq!((row.name.as_str(), row.status.as_deref()), ("cycle-test", Some("completed")));
    let def = suite::SuiteDef::from_json(&row.definition_json, "stored").expect("the stored definition parses");
    assert_eq!(def.steps.len(), 4);
    let runs = s.suite_runs(id).unwrap();
    let got: Vec<(u32, &str)> = runs.iter().map(|(k, r)| (*k, r.workload_id.as_str())).collect();
    assert_eq!(got, [(1, "test.a"), (2, "test.b"), (3, "test.a"), (4, "test.b")]);
    for (_, run) in &runs {
        assert_eq!(run.status.as_deref(), Some("completed"));
        let spec: RunSpec = serde_json::from_str(&s.get_run(run.id).unwrap().spec_json).unwrap();
        assert_eq!(spec.duration, Duration::from_secs(1));
        assert_eq!(spec.mode, Mode::Stress);
    }
    drop(s);
    remove_db(&path);
}

#[test]
fn cycle_tries_an_unsupported_workload_once_and_skips_it_afterwards() {
    let path = temp_db();
    let mut ctrl = mock_ctrl(vec![
        Mock { id: "test.a", name: "Alpha", how: Behaviour::Fine },
        Mock { id: "test.u", name: "Gone", how: Behaviour::Unsupported },
    ]);
    let plan = plan_of(&[("test.a", "Alpha"), ("test.u", "Gone")], 2, 1);
    ctrl.start_cycle(plan, None, None, None, &store_opts(Some(&path))).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Completed);
    let outcomes: Vec<&suite::StepOutcome> = sum.steps.iter().map(|r| &r.outcome).collect();
    assert!(matches!(outcomes[..], [
        suite::StepOutcome::Completed,
        suite::StepOutcome::Skipped(_),
        suite::StepOutcome::Completed,
        suite::StepOutcome::Skipped(_)
    ]), "{outcomes:?}");
    assert!(sum.steps[1].run_id.is_some(), "the first try is a stored (failed) run");
    assert_eq!(sum.steps[3].run_id, None, "the repeat is not tried");
    let (id, msgs) = {
        let p = ctrl.suite_progress().unwrap();
        let g = lock_suite(&p);
        (g.suite_id.expect("stored"), g.step_messages.clone())
    };
    assert!(msgs[&2].contains("no such device"), "{msgs:?}");
    assert_eq!(msgs[&4], msgs[&2]);
    assert!(!msgs.contains_key(&1) && !msgs.contains_key(&3), "{msgs:?}");
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    let runs = s.suite_runs(id).unwrap();
    assert_eq!(runs.len(), 3, "A, the first try of the unsupported one, A");
    // The skipped workload's run keeps the workload's own words: no workload tag.
    let skipped = stored_summary(&s, sum.steps[1].run_id.unwrap());
    let failure = skipped.failure.expect("the unsupported failure");
    assert_eq!(failure.kind, ErrorKind::Unsupported);
    assert!(failure.message.contains("no such device") && !failure.message.starts_with('['), "{}", failure.message);
    drop(s);
    remove_db(&path);
}

#[test]
fn cycle_stop_cancels_the_running_workload_and_leaves_the_rest_not_run() {
    let mut ctrl = mock_ctrl(vec![
        Mock { id: "test.a", name: "Alpha", how: Behaviour::Fine },
        Mock { id: "test.b", name: "Beta", how: Behaviour::Fine },
    ]);
    let plan = plan_of(&[("test.a", "Alpha"), ("test.b", "Beta")], 2, 30);
    ctrl.start_cycle(plan, None, None, None, &store_opts(None)).unwrap();
    let t0 = Instant::now();
    loop {
        assert!(t0.elapsed() < Duration::from_secs(20), "step 1 did not start");
        let p = ctrl.suite_progress().unwrap();
        let g = lock_suite(&p);
        let live_running = g.live.as_ref().is_some_and(|l| matches!(lock_live(l).status, LiveStatus::Running));
        if g.current.as_ref().is_some_and(|(k, _)| *k == 1) && live_running {
            break;
        }
        drop(g);
        std::thread::sleep(Duration::from_millis(20));
    }
    ctrl.stop();
    wait_idle(&mut ctrl, Duration::from_secs(30));
    assert!(t0.elapsed() < Duration::from_secs(25), "stop took {:?}", t0.elapsed());
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Cancelled);
    assert_eq!(sum.steps[0].outcome, suite::StepOutcome::Cancelled);
    assert!(sum.steps[1..].iter().all(|r| r.outcome == suite::StepOutcome::NotRun), "{:?}", sum.steps);
}

#[test]
fn cycle_error_stops_the_cycle_and_every_stored_text_names_the_workload() {
    let path = temp_db();
    let mut ctrl = mock_ctrl(vec![
        Mock { id: "test.a", name: "Alpha", how: Behaviour::Fine },
        Mock { id: "test.f", name: "Fails Here", how: Behaviour::VerifyFails },
        Mock { id: "test.z", name: "Never", how: Behaviour::Fine },
    ]);
    let plan = plan_of(&[("test.a", "Alpha"), ("test.f", "Fails Here"), ("test.z", "Never")], 1, 2);
    ctrl.start_cycle(plan, None, None, None, &store_opts(Some(&path))).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Failed);
    let outcomes: Vec<&suite::StepOutcome> = sum.steps.iter().map(|r| &r.outcome).collect();
    assert_eq!(
        outcomes,
        [&suite::StepOutcome::Completed, &suite::StepOutcome::Failed, &suite::StepOutcome::NotRun]
    );
    let (id, msgs, live_failure) = {
        let p = ctrl.suite_progress().unwrap();
        let g = lock_suite(&p);
        let live = g.live.clone().expect("the last step's live run");
        let failure = match &lock_live(&live).status {
            LiveStatus::Finished(s) => s.failure.as_ref().map(|f| f.message.clone()),
            LiveStatus::Running => None,
        };
        (g.suite_id.expect("stored"), g.step_messages.clone(), failure)
    };
    // The page names the workload itself: its message is the run's own text.
    assert!(msgs[&2].starts_with("Stopped on error: verify failed: "), "{msgs:?}");
    assert!(!msgs.contains_key(&1) && !msgs.contains_key(&3));
    // The live monitor shows the tagged text too.
    assert!(live_failure.is_some_and(|m| m.starts_with("[Fails Here] ")));
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    let failed = stored_summary(&s, sum.steps[1].run_id.unwrap());
    assert_eq!(failed.status, RunStatus::Failed);
    let message = failed.failure.expect("a stored failure").message;
    assert!(message.starts_with("[Fails Here] Stopped on error: verify failed: "), "{message}");
    assert!(message.contains("wrong result"), "{message}");
    // The workload that did not fail is stored untagged and completed.
    let ok = stored_summary(&s, sum.steps[0].run_id.unwrap());
    assert_eq!((ok.status, ok.failure.is_none()), (RunStatus::Completed, true));
    assert_eq!(s.suite_runs(id).unwrap().len(), 2, "the third workload never started");
    // The exported suite report carries the tagged text.
    let report = reportgen::gather_suite(&s, id, true).expect("gather");
    let meta = reportgen::Meta::now();
    for fmt in [reportgen::Format::Markdown, reportgen::Format::Html] {
        let text = reportgen::render_suite(&report, fmt, &meta);
        // Markdown escapes the brackets.
        let forms = ["[Fails Here] Stopped on error", "\\[Fails Here\\] Stopped on error"];
        let tagged = forms.iter().any(|t| text.contains(t));
        assert!(tagged, "{fmt:?}: no tagged failure in the suite report");
    }
    drop(s);
    remove_db(&path);
}

#[test]
fn cycle_abort_limit_stop_names_the_workload_in_the_stored_abort_text() {
    let path = temp_db();
    let mut ctrl = mock_ctrl(vec![
        Mock { id: "test.a", name: "Alpha", how: Behaviour::Fine },
        Mock { id: "test.b", name: "Beta", how: Behaviour::Fine },
    ]);
    let plan = plan_of(&[("test.a", "Alpha"), ("test.b", "Beta")], 1, 2);
    // Synthetic telemetry has a package temperature channel; no real package is below 1 C.
    let overlay = suite::AbortDef { temp_c: Some(1.0), ..Default::default() };
    ctrl.start_cycle(plan, None, None, Some(overlay), &store_opts(Some(&path))).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.status, RunStatus::Aborted);
    assert_eq!(sum.steps[0].outcome, suite::StepOutcome::Aborted);
    assert_eq!(sum.steps[1].outcome, suite::StepOutcome::NotRun);
    let msg = lock_suite(&ctrl.suite_progress().unwrap()).step_messages.get(&1).cloned().expect("a message");
    assert!(msg.starts_with("Aborted: "), "{msg}");
    drop(ctrl);
    let s = store::Store::open(&path).unwrap();
    let aborted = stored_summary(&s, sum.steps[0].run_id.unwrap());
    let detail = aborted.abort.expect("a stored abort").detail;
    assert!(detail.starts_with("[Alpha] "), "{detail}");
    drop(s);
    remove_db(&path);
}

#[test]
fn cycle_limit_without_a_matching_sensor_is_refused_before_step_one() {
    let path = temp_db();
    let mut ctrl = mock_ctrl(vec![
        Mock { id: "test.a", name: "Alpha", how: Behaviour::Fine },
        Mock { id: "test.b", name: "Beta", how: Behaviour::Fine },
    ]);
    let plan = plan_of(&[("test.a", "Alpha"), ("test.b", "Beta")], 2, 1);
    let opts = RunOptions {
        telemetry: TelemetryChoice::None,
        hw_errors: HwErrorsChoice::None,
        store_path: Some(path.clone()),
        module_dir: None,
    };
    let temp = suite::AbortDef { temp_c: Some(90.0), ..Default::default() };
    let err = ctrl.start_cycle(plan.clone(), None, None, Some(temp), &opts).unwrap_err();
    // One line for the 4 identical steps, without a step prefix.
    assert_eq!(err.lines().count(), 1, "{err}");
    assert!(err.starts_with("Abort limits: ") && !err.contains("Step "), "{err}");
    assert!(!ctrl.is_running() && !ctrl.is_suite_running());
    // No step started: no suite row and no run row.
    if path.exists() {
        let s = store::Store::open(&path).unwrap();
        assert!(s.list_suites(10).unwrap().is_empty());
        assert!(s.list_runs(10).unwrap().is_empty());
    }
    // Without a limit the same plan starts.
    ctrl.start_cycle(plan, None, None, None, &opts).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    assert_eq!(suite_summary(&ctrl).status, RunStatus::Completed);
    remove_db(&path);
}

#[test]
fn cycle_that_cannot_run_is_refused_with_its_blocker() {
    let mut ctrl = mock_ctrl(vec![Mock { id: "test.a", name: "Alpha", how: Behaviour::Fine }]);
    let too_many = plan_of(&[("test.a", "Alpha")], 257, 1);
    let err = ctrl.start_cycle_async(too_many, None, None, None, &store_opts(None)).unwrap_err();
    assert_eq!(err, "A cycle runs at most 256 workloads: lower Cycles to 256 or less.");
    let empty = plan_of(&[], 1, 1);
    assert_eq!(
        ctrl.start_cycle(empty, None, None, None, &store_opts(None)).unwrap_err(),
        "This part has no workloads to cycle."
    );
    assert!(!ctrl.is_running());
}

#[test]
fn an_ordinary_suite_has_no_cycle_info_and_no_error_tag() {
    let mut ctrl = mock_ctrl(vec![Mock { id: "test.f", name: "Fails Here", how: Behaviour::VerifyFails }]);
    let text = r#"{"name": "plain", "description": "t", "steps": [
        {"workload": "test.f", "mode": "stress", "duration": "1s", "threads": 1, "stop_on_error": true}]}"#;
    let def = suite::SuiteDef::from_json(text, "test").unwrap();
    ctrl.start_suite(def, None, None, None, &store_opts(None)).unwrap();
    wait_idle(&mut ctrl, Duration::from_secs(60));
    // A suite step that stops on error is still the engine's "completed with errors", with no workload tag.
    let sum = suite_summary(&ctrl);
    assert_eq!(sum.steps[0].outcome, suite::StepOutcome::CompletedWithErrors);
    let p = ctrl.suite_progress().unwrap();
    let g = lock_suite(&p);
    assert!(g.cycle.is_none());
    assert_eq!(g.step_messages.get(&1).map(String::as_str), Some("Completed with errors (1 errors)"));
    let live = g.live.clone().unwrap();
    let LiveStatus::Finished(s) = &lock_live(&live).status else { panic!("not finished") };
    assert!(s.failure.is_none());
}
