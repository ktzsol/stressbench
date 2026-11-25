use eframe::egui;
use gui::compare_view::CompareView;
use gui::controller::{HwErrorsChoice, RunController, RunOptions, TelemetryChoice, default_registry, lock_live};
use gui::history::HistoryView;
use gui::live::StoreStatus;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use store::compare::CompareNote;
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
    let mut spec = engine::RunSpec::new("cpu.int-mix", Mode::Stress);
    spec.duration = Duration::from_secs(if cancel { 60 } else { 1 });
    spec.threads = 2;
    spec.params = serde_json::json!({"steps": 100000});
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

fn frame(f: &mut dyn FnMut(&mut egui::Ui)) {
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0))),
        ..Default::default()
    };
    for _ in 0..2 {
        ctx.run_ui(input.clone(), |ui| f(ui)).drop_without_applying_deltas();
    }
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
    let workloads = vec!["cpu.int-mix".to_string()];
    let mut h = HistoryView::new();
    frame(&mut |ui| {
        h.ui(ui, &fx.path, &workloads);
    });
    assert_eq!(h.rows().len(), 4);
    let mut c = CompareView::new();
    frame(&mut |ui| c.ui(ui, &fx.path)); // empty selection
    c.set_runs(vec![fx.a1, fx.a2, fx.b, fx.cancelled]);
    frame(&mut |ui| c.ui(ui, &fx.path));
    assert!(c.result().unwrap().is_ok());
    c.set_runs(vec![fx.a1, 9999]);
    frame(&mut |ui| c.ui(ui, &fx.path));
    assert!(c.result().unwrap().is_err());
}
