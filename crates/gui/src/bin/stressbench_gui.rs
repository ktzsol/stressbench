//! Stressbench GUI shell.
#![forbid(unsafe_code)]
// Release builds are a GUI-subsystem exe so shortcut/Explorer launches open no console window; debug builds keep the
// console for eprintln output. `--smoke` in release reports via exit code only (stderr is detached unless redirected).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use gui::app::{GuiApp, SMOKE_EXIT, SmokeOpts};
use gui::args::{GuiArgs, parse_args};
use gui::controller::{self, RunController, startup_registry};
use gui::settings::{self, GuiSettings};
use gui::theme;
use std::sync::atomic::Ordering;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut notices: Vec<String> = Vec::new();
    let a = match parse_args(&args) {
        Ok(a) => a,
        Err(e) => {
            // Scripted smoke use keeps the hard failure; a shortcut launch has no visible stderr.
            if args.iter().any(|t| t == "--smoke") {
                eprintln!("{e}");
                std::process::exit(2);
            }
            let msg = format!("Arguments ignored: {}", e.lines().next().unwrap_or_default());
            eprintln!("{e}");
            notices.push(msg);
            GuiArgs::default()
        }
    };
    let smoke = a.smoke.map(|workload_id| SmokeOpts { workload_id });
    let db_path = controller::default_db_path();
    engine::panic_log::install(db_path.parent().map(|p| p.join("panic.log")));
    // Mark runs left behind by dead processes; never create the database just for this.
    if smoke.is_none() && db_path.exists() {
        let _ = std::thread::Builder::new().name("interrupted-sweep".into()).spawn(move || {
            if let Ok(mut s) = store::Store::open(&db_path) {
                let _ = s.reconcile_interrupted(&store::OsProbe);
                let _ = s.reconcile_interrupted_suites(&store::OsProbe);
                let _ = s.fill_post_mortem(&store::OsProbe, 20);
            }
        });
    }
    let st = match startup_registry(&a.plugins) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("registry error: {e}");
            std::process::exit(1);
        }
    };
    for n in &st.notices {
        eprintln!("{n}");
    }
    notices.extend(st.notices);
    let labels = st.labels;
    let ctrl = RunController::new(st.registry);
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
            let font_warnings = gui::fonts::install(&cc.egui_ctx);
            let mut notices = notices;
            for w in font_warnings {
                eprintln!("{w}");
                notices.push(w);
            }
            let smoke_mode = smoke.is_some();
            let app = GuiApp::new(ctrl, smoke).with_plugins(notices, labels);
            if smoke_mode {
                return Ok(Box::new(app));
            }
            let path = settings::settings_path();
            let (s, err) = match settings::load(&path) {
                Ok(Some(s)) => (s, None),
                Ok(None) => (GuiSettings::default(), None),
                Err(e) => (
                    GuiSettings::default(),
                    Some(format!("Settings file unreadable; using defaults\n{}: {e}", path.display())),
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
