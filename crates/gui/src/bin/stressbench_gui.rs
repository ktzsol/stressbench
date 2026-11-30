//! Stressbench GUI shell.
#![forbid(unsafe_code)]

use eframe::egui;
use gui::app::{GuiApp, SMOKE_EXIT, SmokeOpts};
use gui::controller::{self, RunController, default_registry};
use gui::settings::{self, GuiSettings};
use gui::theme;
use std::sync::atomic::Ordering;

const USAGE: &str = "usage: stressbench-gui [--smoke <workload-id>]";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let smoke = match args.as_slice() {
        [] => None,
        [flag, id] if flag == "--smoke" => Some(SmokeOpts {
            workload_id: id.clone(),
        }),
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    let db_path = controller::default_db_path();
    engine::panic_log::install(db_path.parent().map(|p| p.join("panic.log")));
    // Mark runs left behind by dead processes; never create the database just for this.
    if smoke.is_none() && db_path.exists() {
        let _ = std::thread::Builder::new().name("interrupted-sweep".into()).spawn(move || {
            if let Ok(mut s) = store::Store::open(&db_path) {
                let _ = s.reconcile_interrupted(&store::OsProbe);
                let _ = s.fill_post_mortem(&store::OsProbe, 20);
            }
        });
    }
    let registry = match default_registry() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("registry error: {e}");
            std::process::exit(1);
        }
    };
    let ctrl = RunController::new(registry);
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 900.0])
            .with_min_inner_size([960.0, 600.0])
            .with_title("Stressbench"),
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "Stressbench",
        opts,
        Box::new(move |cc| {
            let smoke_mode = smoke.is_some();
            let app = GuiApp::new(ctrl, smoke);
            if smoke_mode {
                return Ok(Box::new(app));
            }
            let path = settings::settings_path();
            let (s, err) = match settings::load(&path) {
                Ok(Some(s)) => (s, None),
                Ok(None) => (GuiSettings::default(), None),
                Err(e) => (
                    GuiSettings::default(),
                    Some(format!("settings ignored ({}): {e}", path.display())),
                ),
            };
            theme::apply(&cc.egui_ctx, s.theme);
            let mut app = app.with_settings(s, path);
            if let Some(msg) = err {
                app = app.with_settings_error(msg);
            }
            Ok(Box::new(app))
        }),
    ) {
        eprintln!("eframe error: {e}");
        std::process::exit(1);
    }
    std::process::exit(SMOKE_EXIT.load(Ordering::SeqCst));
}
