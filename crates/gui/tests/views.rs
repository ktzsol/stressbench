use eframe::egui;
use gui::compare_view::CompareView;
use gui::controller::{HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_registry, lock_live};
use gui::history::{HistoryPage, HistoryView};
use gui::live::StoreStatus;
use gui::regression_view;
use analysis::{RegressionKind, RegressionParams, Verdict};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use store::compare::CompareNote;
use store::{ClockStats, NoClockReason, RegressionInput, RepeatPoint, RunPoints};
use workload_api::Mode;

struct Fixture {
    path: PathBuf,
    a1: i64,
    a2: i64,
    b: i64,
    cancelled: i64,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for ext in ["", "-wal", "-shm"] {
            let mut p = self.path.clone().into_os_string();
            p.push(ext);
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Runs one short real run with `label` into `path` and returns its store id; cancels it early when `cancel`.
fn record(path: &Path, label: &str, cancel: bool) -> i64 {
    let mut ctrl = RunController::new(default_registry().unwrap());
    let opts = RunOptions {
        telemetry: TelemetryChoice::Synthetic,
        hw_errors: HwErrorsChoice::None,
        store_path: Some(path.to_path_buf()),
        module_dir: None,
    };
    let mut spec = engine::RunSpec::new("cpu.clock", Mode::Stress);
    spec.duration = Duration::from_secs(if cancel { 60 } else { 1 });
    spec.threads = 2;
    spec.params = serde_json::json!({"method": "mix", "mix_steps": 100000});
    spec.telemetry_interval = Duration::from_millis(100);
    spec.label = Some(label.to_string());
    ctrl.start_with(spec, &opts).unwrap();
    let t0 = Instant::now();
    if cancel {
        while t0.elapsed() < Duration::from_millis(500) {
            ctrl.poll();
            std::thread::sleep(Duration::from_millis(20));
        }
        ctrl.stop();
    }
    while ctrl.is_running() {
        assert!(t0.elapsed() < Duration::from_secs(30), "run did not finish");
        ctrl.poll();
        std::thread::sleep(Duration::from_millis(20));
    }
    let live = ctrl.live().unwrap();
    let st = lock_live(&live).store.clone();
    let StoreStatus::Stored(id) = st else { panic!("expected Stored, got {st:?}") };
    id
}

fn fixture() -> Fixture {
    let path = std::env::temp_dir().join(format!("sb-gui-views-{}.db", uuid::Uuid::new_v4()));
    let a1 = record(&path, "a", false);
    let a2 = record(&path, "a", false);
    let b = record(&path, "b", false);
    let cancelled = record(&path, "c", true);
    Fixture { path, a1, a2, b, cancelled }
}

fn frame_sized(size: egui::Vec2, f: &mut dyn FnMut(&mut egui::Ui)) {
    let ctx = egui::Context::default();
    let _ = gui::fonts::install(&ctx);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
        ..Default::default()
    };
    for _ in 0..2 {
        ctx.run_ui(input.clone(), |ui| f(ui)).drop_without_applying_deltas();
    }
}

fn frame(f: &mut dyn FnMut(&mut egui::Ui)) {
    frame_sized(egui::vec2(1200.0, 800.0), f);
}

#[test]
fn history_refresh_filter_and_prune() {
    let fx = fixture();
    let mut h = HistoryView::new();
    h.refresh(&fx.path);
    assert_eq!(h.error(), None);
    assert_eq!(h.rows().len(), 4);
    for id in [fx.a1, fx.a2, fx.b] {
        h.set_checked(id, true);
    }
    assert_eq!(h.checked().len(), 3);
    h.set_label_filter("a");
    h.refresh(&fx.path);
    assert_eq!(h.rows().iter().map(|r| r.id).collect::<Vec<_>>(), vec![fx.a2, fx.a1]);
    assert_eq!(h.checked().iter().copied().collect::<Vec<_>>(), vec![fx.a1, fx.a2]);
    h.set_label_filter("nope");
    h.refresh(&fx.path);
    assert!(h.rows().is_empty() && h.checked().is_empty());
}

#[test]
fn history_error_keeps_rows() {
    let fx = fixture();
    let mut h = HistoryView::new();
    h.refresh(&fx.path);
    // a directory is not a database
    h.refresh(&std::env::temp_dir());
    assert!(h.error().is_some());
    assert_eq!(h.rows().len(), 4);
}

#[test]
fn compare_groups_notes_and_errors() {
    let fx = fixture();
    let mut c = CompareView::new();
    c.set_runs(vec![fx.a1, fx.a2, fx.b]);
    c.recompute(&fx.path);
    let r = c.result().expect("result").as_ref().expect("ok");
    assert_eq!(r.groups.len(), 2);
    assert!(c.notes().is_empty());

    c.set_runs(vec![fx.a1, fx.b, fx.cancelled]);
    c.recompute(&fx.path);
    assert!(c.result().unwrap().is_ok());
    assert_eq!(c.notes(), [CompareNote::DroppedStatus { run_id: fx.cancelled, status: "cancelled".into() }]);
    c.set_include_failed(true);
    c.recompute(&fx.path);
    assert_eq!(c.result().unwrap().as_ref().unwrap().groups.len(), 3);

    c.set_runs(vec![fx.a1, 9999]);
    c.recompute(&fx.path);
    assert!(c.result().unwrap().is_err());
}

#[test]
fn relabelling_runs_regroups_the_history_list_and_the_comparison() {
    let fx = fixture();
    let mut h = HistoryView::new();
    h.refresh(&fx.path);
    h.open_compare(vec![fx.a1, fx.a2, fx.b]);
    frame(&mut |ui| h.ui(ui, &fx.path, &[], &[]));
    let names = |h: &HistoryView| -> Vec<String> {
        h.compare().result().unwrap().as_ref().unwrap().groups.iter().map(|g| g.group.name.clone()).collect()
    };
    assert_eq!(names(&h), ["a", "b"]);
    // b joins the group "a"; a1 loses its label and stands alone as its run number.
    assert_eq!(h.apply_label(&fx.path, &[fx.b], " a "), Ok(Some("a".to_string())));
    assert_eq!(h.apply_label(&fx.path, &[fx.a1], ""), Ok(None));
    assert!(h.is_stale());
    h.show_list();
    h.open_compare(vec![fx.a1, fx.a2, fx.b]);
    frame(&mut |ui| h.ui(ui, &fx.path, &[], &[]));
    assert_eq!(names(&h), [format!("#{}", fx.a1), "a".to_string()]);
    let label_of = |h: &HistoryView, id: i64| h.rows().iter().find(|r| r.id == id).map(|r| r.label.clone());
    assert_eq!(label_of(&h, fx.a1), Some(None));
    assert_eq!(label_of(&h, fx.b), Some(Some("a".to_string())));
    // A refused label changes nothing.
    assert!(h.apply_label(&fx.path, &[fx.a2], "#9").is_err());
    h.refresh(&fx.path);
    assert_eq!(label_of(&h, fx.a2), Some(Some("a".to_string())));
    remove_db(&fx.path);
}

#[test]
fn compare_empty_selection_does_not_touch_the_store() {
    let mut c = CompareView::new();
    let missing = std::env::temp_dir().join(format!("sb-none-{}", uuid::Uuid::new_v4())).join("x.db");
    c.recompute(&missing);
    assert!(c.result().is_none() && c.notes().is_empty());
    assert!(!missing.parent().unwrap().exists(), "store was opened");
}

#[test]
fn views_render_one_frame() {
    let fx = fixture();
    let workloads = vec![("cpu.clock".to_string(), "CPU Clock".to_string())];
    let groups = vec![("CPU", vec![0usize])];
    let mut h = HistoryView::new();
    frame(&mut |ui| {
        h.ui(ui, &fx.path, &workloads, &groups);
    });
    assert_eq!(h.rows().len(), 4);
    let mut c = CompareView::new();
    frame(&mut |ui| c.ui(ui, &fx.path, &workloads)); // empty selection
    c.set_runs(vec![fx.a1, fx.a2, fx.b, fx.cancelled]);
    frame(&mut |ui| c.ui(ui, &fx.path, &workloads));
    assert!(c.result().unwrap().is_ok());
    assert!(matches!(c.regression(), Some(Ok(r)) if r.progression.configs.len() == 2));
    c.set_runs(vec![fx.a1, 9999]);
    frame(&mut |ui| c.ui(ui, &fx.path, &workloads));
    assert!(c.result().unwrap().is_err());
    assert!(c.regression().is_none());
}

fn remove_db(path: &Path) {
    for ext in ["", "-wal", "-shm"] {
        let mut p = path.to_path_buf().into_os_string();
        p.push(ext);
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn regression_orders_configs_and_params_use_the_cache() {
    let fx = fixture();
    let mut c = CompareView::new();
    c.set_runs(vec![fx.b, fx.a2, fx.a1]);
    c.recompute(&fx.path);
    let r = c.regression().expect("regression").as_ref().expect("ok");
    // ascending run id: label "a" (first run a1) before "b"
    let labels: Vec<_> = r.progression.configs.iter().map(|g| g.label.clone()).collect();
    assert_eq!(labels, vec![Some("a".to_string()), Some("b".to_string())]);
    assert_eq!(r.progression.configs[0].run_ids, vec![fx.a1, fx.a2]);
    assert_eq!(r.params, RegressionParams::default());
    // the database is gone: a parameter edit must be served from the cached input
    remove_db(&fx.path);
    c.set_regression_params(RegressionParams { drop_pct: 7.5, clock_tol_pct: 3.0 });
    let r = c.regression().expect("regression").as_ref().expect("still ok");
    assert_eq!(r.params, RegressionParams { drop_pct: 7.5, clock_tol_pct: 3.0 });
    assert_eq!(r.progression.configs.len(), 2);
}

#[test]
fn regression_view_renders_clock_columns() {
    let ok = |ops: f64, mhz: f64| RepeatPoint {
        repeat: 0,
        ops_per_sec: ops,
        clock: Ok(ClockStats { mean_mhz: mhz, min_mhz: mhz - 10.0, max_mhz: mhz + 10.0, samples: 9 }),
        ops_per_mhz: Some(ops / mhz),
    };
    let run = |id: i64, label: &str, ops: [f64; 3]| RunPoints {
        run_id: id,
        label: Some(label.into()),
        repeats: ops.iter().map(|o| ok(*o, 4000.0)).collect(),
    };
    let mut broken = run(3, "c", [100.0, 100.5, 99.5]);
    broken.repeats[0].clock = Err(NoClockReason::Unpinned);
    broken.repeats[0].ops_per_mhz = None;
    let input = RegressionInput {
        workload_id: "w".into(),
        labels: Vec::new(),
        runs: vec![run(1, "a", [110.0, 111.0, 109.0]), run(2, "b", [100.0, 101.0, 99.0]), broken],
        notes: Vec::new(),
        mixed: None,
        ops_unit: "ops".into(),
        run_units: (1..=3).map(|id| (id, None)).collect(),
        run_scores: Vec::new(),
    };
    let report = input.report(&RegressionParams::default());
    assert_eq!(report.progression.first_regression, Some(1));
    assert_eq!(report.progression.peak_before_regression, Some(0));
    assert_eq!(report.progression.configs[1].verdict, Verdict::Regression(RegressionKind::SameClock));
    frame(&mut |ui| regression_view::ui(ui, &report));
}

#[test]
fn history_empty_hints() {
    let fx = fixture();
    let workloads = vec![("cpu.clock".to_string(), "CPU Clock".to_string())];
    let groups = vec![("CPU", vec![0usize])];
    let mut h = HistoryView::new();
    h.refresh(&fx.path);
    assert_eq!(h.empty_hint(), None);
    h.set_label_filter("no-such-label");
    h.refresh(&fx.path);
    assert_eq!(h.empty_hint(), Some("No matching runs."));
    frame(&mut |ui| {
        h.ui(ui, &fx.path, &workloads, &groups);
    });
    h.set_label_filter("");
    assert_eq!(h.empty_hint(), Some("No matching runs."));
    h.refresh(&fx.path);
    assert_eq!(h.empty_hint(), None);
    remove_db(&fx.path);

    let fresh =std::env::temp_dir().join(format!("sb-gui-empty-{}.db", uuid::Uuid::new_v4()));
    let mut e = HistoryView::new();
    e.refresh(&fresh);
    assert!(e.error().is_none());
    assert_eq!(e.empty_hint(), Some(gui::history::EMPTY_DB_HINT));
    remove_db(&fresh);
}

#[test]
fn views_render_narrow() {
    let fx = fixture();
    let workloads = vec![("cpu.clock".to_string(), "CPU Clock".to_string())];
    let groups = vec![("CPU", vec![0usize])];
    let size = egui::vec2(960.0, 600.0);
    let mut h = HistoryView::new();
    frame_sized(size, &mut |ui| {
        h.ui(ui, &fx.path, &workloads, &groups);
    });
    assert_eq!(h.rows().len(), 4);
    let mut c = CompareView::new();
    c.set_runs(vec![fx.a1, fx.a2, fx.b, fx.cancelled]);
    frame_sized(size, &mut |ui| c.ui(ui, &fx.path, &workloads));
    assert!(c.result().unwrap().is_ok());
    remove_db(&fx.path);
}

#[test]
fn one_config_hint_for_single_label() {
    let fx = fixture();
    let workloads: Vec<(String, String)> = Vec::new();
    let mut c = CompareView::new();
    c.set_runs(vec![fx.a1, fx.a2]);
    frame(&mut |ui| c.ui(ui, &fx.path, &workloads));
    let r = c.regression().expect("regression").as_ref().expect("single-config compare is ok");
    assert!(regression_view::one_config_hint(r).is_some());
    c.set_runs(vec![fx.a1, fx.a2, fx.b]);
    frame(&mut |ui| c.ui(ui, &fx.path, &workloads));
    let r = c.regression().expect("regression").as_ref().expect("ok");
    assert!(regression_view::one_config_hint(r).is_none());
    remove_db(&fx.path);
}

/// How long a test waits for an import worker.
const IMPORT_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

fn temp_bundles_dir() -> PathBuf {
    std::env::temp_dir().join(format!("sb-gui-bundles-{}", uuid::Uuid::new_v4()))
}

#[test]
fn history_save_and_import_bundle() {
    let fx = fixture();
    let tmp = temp_bundles_dir();
    let mut h = HistoryView::new();
    h.set_bundles_dir(tmp.clone());
    h.save_bundle(&fx.path, &[fx.a1, fx.b]);
    let path = h.bundle_result().cloned().unwrap().unwrap();
    assert_eq!(path.file_name().unwrap().to_string_lossy(), format!("stressbench-runs-{}-{}.sbrun", fx.a1, fx.b));
    assert!(path.exists());
    assert_eq!(path.parent(), Some(tmp.as_path()), "the bundle goes to the bundles folder");

    let fresh = std::env::temp_dir().join(format!("sb-gui-views-{}.db", uuid::Uuid::new_v4()));
    let mut h2 = HistoryView::new();
    h2.set_bundles_dir(tmp.clone());
    h2.import_paths(&fresh, std::slice::from_ref(&path));
    assert!(h2.wait_import(IMPORT_WAIT), "the import did not finish");
    assert_eq!(h2.import_results().len(), 1);
    let ok = h2.import_results()[0].clone().unwrap();
    assert!(ok.contains("imported 2 runs as #"), "{ok}");
    assert!(h2.is_stale(), "an import refreshes the list");
    frame(&mut |ui| {
        h2.ui(ui, &fresh, &[], &[]);
    });
    assert_eq!(h2.rows().len(), 2);

    h2.import_paths(&fresh, std::slice::from_ref(&path));
    assert!(h2.wait_import(IMPORT_WAIT), "the import did not finish");
    let again = h2.import_results()[0].clone().unwrap();
    assert!(again.contains("2 already in history") && again.contains("imported 0"), "{again}");

    h2.set_import_blocked(true);
    h2.import_paths(&fresh, std::slice::from_ref(&path));
    assert_eq!(h2.import_results().len(), 1);
    assert!(h2.import_results()[0].as_ref().unwrap_err().contains("during a run"));
    h2.set_import_blocked(false);
    h2.import_paths(&fresh, &[tmp.join("x.txt")]);
    assert!(h2.wait_import(IMPORT_WAIT), "the import did not finish");
    assert!(h2.import_results()[0].as_ref().unwrap_err().contains("not a .sbrun bundle"));

    remove_db(&fresh);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn history_save_bundle_single_and_errors() {
    let fx = fixture();
    let tmp = temp_bundles_dir();
    let mut h = HistoryView::new();
    h.set_bundles_dir(tmp.clone());
    h.save_bundle(&fx.path, &[fx.a1]);
    let p1 = h.bundle_result().cloned().unwrap().unwrap();
    assert_eq!(p1.file_name().unwrap().to_string_lossy(), format!("stressbench-run-{}.sbrun", fx.a1));
    h.save_bundle(&fx.path, &[fx.a1]);
    let p2 = h.bundle_result().cloned().unwrap().unwrap();
    assert_eq!(p2.file_name().unwrap().to_string_lossy(), format!("stressbench-run-{}-2.sbrun", fx.a1));
    h.save_bundle(&fx.path, &[9999]);
    assert!(h.bundle_result().unwrap().as_ref().unwrap_err().starts_with("Couldn't save bundle:"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[derive(Debug)]
struct FakeDrop(PathBuf);

impl egui::DroppedFile for FakeDrop {
    fn path(&self) -> &Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        std::fs::read(&self.0).map_err(|e| e.to_string())
    }
}

#[test]
fn dropped_paths_feeds_import() {
    let fx = fixture();
    let tmp = temp_bundles_dir();
    let mut h = HistoryView::new();
    h.set_bundles_dir(tmp.clone());
    h.save_bundle(&fx.path, &[fx.a1]);
    let bundle = h.bundle_result().cloned().unwrap().unwrap();
    let fresh = std::env::temp_dir().join(format!("sb-gui-views-{}.db", uuid::Uuid::new_v4()));
    let screen = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)));
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        dropped_files: vec![std::sync::Arc::new(FakeDrop(bundle.clone()))],
        screen_rect: screen,
        ..Default::default()
    };
    let mut got = Vec::new();
    ctx.run_ui(input, |ui| {
        got = gui::bundles::dropped_paths(ui.ctx());
        h.import_paths(&fresh, &got);
    })
    .drop_without_applying_deltas();
    assert_eq!(got, vec![bundle]);
    assert!(h.wait_import(IMPORT_WAIT), "the import did not finish");
    assert!(h.import_results()[0].as_ref().unwrap().contains("imported"));
    let empty = egui::RawInput { screen_rect: screen, ..Default::default() };
    ctx.run_ui(empty, |ui| got = gui::bundles::dropped_paths(ui.ctx())).drop_without_applying_deltas();
    assert!(got.is_empty());
    remove_db(&fresh);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn empty_views_render_one_line() {
    let db = std::env::temp_dir().join(format!("sb-gui-empty-views-{}.db", uuid::Uuid::new_v4()));
    let mut h = HistoryView::new();
    frame(&mut |ui| {
        h.ui(ui, &db, &[], &[]);
    });
    assert!(h.rows().is_empty());
    assert!(h.error().is_none());
    assert_eq!(h.empty_hint(), Some(gui::history::EMPTY_DB_HINT));
    let mut c = CompareView::new();
    frame(&mut |ui| c.ui(ui, &db, &[])); // empty selection
    assert!(c.result().is_none());
    let mut track = gui::track_view::TrackView::new();
    let mut days = 7.0;
    frame(&mut |ui| {
        track.ui(ui, &db, &mut days, &[]);
    });
    assert!(track.wait(std::time::Duration::from_secs(10)), "the Track query did not finish");
    let report = track.result().expect("recomputed").as_ref().expect("an empty database is not an error");
    assert!(report.series.is_empty());
    assert!(gui::track_view::empty_text(report).starts_with("No runs labelled"));
    remove_db(&db);
}

/// Like `record` (one finished 1 s run) with `threads` worker threads; never cancelled.
fn record_threads(path: &Path, label: &str, threads: u32) -> i64 {
    let mut ctrl = RunController::new(default_registry().unwrap());
    let opts = RunOptions {
        telemetry: TelemetryChoice::Synthetic,
        hw_errors: HwErrorsChoice::None,
        store_path: Some(path.to_path_buf()),
        module_dir: None,
    };
    let mut spec = engine::RunSpec::new("cpu.clock", Mode::Stress);
    spec.duration = Duration::from_secs(1);
    spec.threads = threads;
    spec.params = serde_json::json!({"method": "mix", "mix_steps": 100000});
    spec.telemetry_interval = Duration::from_millis(100);
    spec.label = Some(label.to_string());
    ctrl.start_with(spec, &opts).unwrap();
    let t0 = Instant::now();
    while ctrl.is_running() {
        assert!(t0.elapsed() < Duration::from_secs(30), "run did not finish");
        ctrl.poll();
        std::thread::sleep(Duration::from_millis(20));
    }
    let live = ctrl.live().unwrap();
    let st = lock_live(&live).store.clone();
    let StoreStatus::Stored(id) = st else { panic!("expected Stored, got {st:?}") };
    id
}

#[test]
fn compare_mixed_refusal_offers_compare_anyway() {
    let path = std::env::temp_dir().join(format!("sb-gui-mixed-{}.db", uuid::Uuid::new_v4()));
    let x1 = record_threads(&path, "x", 2);
    let x2 = record_threads(&path, "x", 2);
    let y = record_threads(&path, "y", 4);
    let mut c = CompareView::new();
    c.set_runs(vec![x1, x2, y]);
    c.recompute(&path);
    let err = c.result().expect("result").as_ref().expect_err("the store refuses mixed configurations");
    assert!(err.starts_with("Can't compare: runs differ in"), "{err}");
    assert!(err.contains("threads"), "{err}");
    assert!(c.mixed_refusal().is_some());
    frame(&mut |ui| c.ui(ui, &path, &[]));
    c.set_allow_mixed(true);
    c.recompute(&path);
    let r = c.result().expect("result").as_ref().expect("allowed");
    assert!(r.mixed.is_some());
    assert!(c.mixed_refusal().is_none());
    frame(&mut |ui| c.ui(ui, &path, &[]));
    remove_db(&path);
}

#[test]
fn history_detail_renders() {
    let fx = fixture();
    let mut h = HistoryView::new();
    h.refresh(&fx.path);
    let status_of = |h: &HistoryView, id: i64| {
        let row = h.rows().iter().find(|r| r.id == id).expect("row");
        gui::history::status_text(row.status.as_deref()).0
    };
    assert_eq!(status_of(&h, fx.a1), "Completed");
    assert_eq!(status_of(&h, fx.cancelled), "Cancelled");
    assert_eq!(h.page(), HistoryPage::List);
    h.open_detail(&fx.path, fx.a1);
    assert_eq!(h.detail_id(), Some(fx.a1));
    assert_eq!(h.error(), None);
    assert_eq!(h.page(), HistoryPage::Detail, "opening a run goes to its own page");
    frame_sized(egui::vec2(1200.0, 800.0), &mut |ui| {
        h.ui(ui, &fx.path, &[("cpu.clock".to_string(), "CPU Clock".to_string())], &[("CPU", vec![0])]);
    });
    assert_eq!(h.detail_id(), Some(fx.a1));
    assert_eq!(h.page(), HistoryPage::Detail, "drawing the detail does not leave the page");
    // A run that fails to load leaves the page and the open run as they are.
    h.open_detail(&fx.path, 99_999);
    assert!(h.error().is_some());
    assert_eq!((h.page(), h.detail_id()), (HistoryPage::Detail, Some(fx.a1)));
    h.show_list();
    assert_eq!(h.page(), HistoryPage::List);
    assert_eq!(h.detail_id(), Some(fx.a1), "the last opened run stays selected in the list");
    assert!(h.wait_results(Duration::from_secs(10)));
    remove_db(&fx.path);
}

#[test]
fn history_compare_subview_renders() {
    let fx = fixture();
    let workloads = vec![("cpu.clock".to_string(), "CPU Clock".to_string())];
    let groups = vec![("CPU", vec![0usize])];
    let mut h = HistoryView::new();
    h.refresh(&fx.path);
    assert_eq!(h.page(), HistoryPage::List);
    h.open_compare(vec![fx.a1, fx.a2, fx.b]);
    assert_eq!(h.page(), HistoryPage::Compare);
    frame(&mut |ui| {
        h.ui(ui, &fx.path, &workloads, &groups);
    });
    frame_sized(egui::vec2(960.0, 600.0), &mut |ui| {
        h.ui(ui, &fx.path, &workloads, &groups);
    });
    assert_eq!(h.page(), HistoryPage::Compare, "drawing the comparison does not leave the page");
    assert!(h.compare().result().expect("compared").is_ok());
    assert_eq!(h.compare().result().unwrap().as_ref().unwrap().groups.len(), 2);
    // A drop or paste import goes back to the list, where its result is shown.
    h.import_paths(&fx.path, &[std::env::temp_dir().join("x.txt")]);
    assert_eq!(h.page(), HistoryPage::List);
    assert!(h.wait_import(IMPORT_WAIT), "the import did not finish");
    frame(&mut |ui| {
        h.ui(ui, &fx.path, &workloads, &groups);
    });
    assert_eq!(h.page(), HistoryPage::List);
    assert_eq!(h.rows().len(), 4);
    h.open_compare(vec![fx.a1, 9999]);
    frame(&mut |ui| {
        h.ui(ui, &fx.path, &workloads, &groups);
    });
    assert!(h.compare().result().unwrap().is_err());
    h.show_list();
    assert_eq!(h.page(), HistoryPage::List);
    remove_db(&fx.path);
}

#[test]
fn track_controls_render() {
    let fx = fixture();
    let workloads = vec![("cpu.clock".to_string(), "CPU Clock".to_string())];
    // Track follows the "baseline" label: record two runs of it so the view has a series to draw.
    record(&fx.path, "baseline", false);
    record(&fx.path, "baseline", false);
    let mut track = gui::track_view::TrackView::new();
    let mut days = 7.0;
    frame(&mut |ui| {
        track.ui(ui, &fx.path, &mut days, &workloads);
    });
    assert!(track.wait(std::time::Duration::from_secs(10)), "the Track query did not finish");
    frame_sized(egui::vec2(960.0, 600.0), &mut |ui| {
        track.ui(ui, &fx.path, &mut days, &workloads);
    });
    let report = track.result().expect("recomputed").as_ref().expect("a report");
    assert!(!report.series.is_empty(), "{report:?}");
    assert_eq!(report.series[0].workload_id, "cpu.clock");
    // The controls the GUI no longer has stay at their defaults.
    let req = track.request(days, chrono::Utc::now());
    assert_eq!(req.last, gui::track_view::DEFAULT_LAST);
    assert!(!req.include_failed);
    assert_eq!(gui::track_view::TrackView::params(), analysis::longitudinal::LongParams::default());
    remove_db(&fx.path);
}
