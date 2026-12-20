//! Stressbench GUI shell.
#![forbid(unsafe_code)]
// Release builds are a GUI-subsystem exe so shortcut/Explorer launches open no console window; debug builds keep the
// console for eprintln output. `--smoke` in release reports via exit code only (stderr is detached unless redirected).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use gui::app::{GuiApp, SMOKE_EXIT, SmokeOpts};
use gui::args::{GuiArgs, parse_args};
use gui::controller::{self, RunController, startup_registry};
use gui::settings;
use std::sync::atomic::Ordering;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut notices: Vec<String> = Vec::new();
    let a = match parse_args(&args) {
        Ok(a) => a,
        Err(e) => {
            // Scripted smoke use keeps the hard failure (exit 1, as in the CLI); a shortcut launch has no visible
            // stderr.
            if let Some(code) = gui::args::arg_error_exit(&args) {
                eprintln!("{e}");
                std::process::exit(code);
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
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1400.0, 900.0])
        .with_min_inner_size([960.0, 600.0])
        .with_title("Stressbench");
    match gui::app_icon::window_icon() {
        Ok(icon) => viewport = viewport.with_icon(icon),
        Err(e) => eprintln!("app icon: {e}"),
    }
    let opts = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "Stressbench",
        opts,
        Box::new(move |cc| {
            // The app is dark only: nothing follows the system theme or offers a switch.
            cc.egui_ctx.set_theme(egui::ThemePreference::Dark);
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
            // The launch-time PawnIO probe (cached); not applied in smoke mode, which stays host-independent.
            let p = &platform::cached().pawnio;
            let app = app.with_pawnio_status(p.driver_open, p.error.clone());
            let path = settings::settings_path();
            let startup = settings::load_for_startup(&path);
            let mut app = app.with_settings(startup.settings, path);
            if let Some(msg) = startup.warning {
                app = app.with_settings_error(msg);
            }
            if !startup.save {
                app = app.without_saving();
            }
            Ok(Box::new(app))
        }),
    ) {
        eprintln!("eframe error: {e}");
        std::process::exit(1);
    }
    std::process::exit(SMOKE_EXIT.load(Ordering::SeqCst));
}
