//! Stressbench GUI shell.
#![forbid(unsafe_code)]

use eframe::egui;
use gui::app::{GuiApp, SMOKE_EXIT, SmokeOpts};
use gui::controller::{RunController, default_registry};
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
            .with_title("Stressbench"),
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "Stressbench",
        opts,
        Box::new(move |_cc| Ok(Box::new(GuiApp::new(ctrl, smoke)))),
    ) {
        eprintln!("eframe error: {e}");
        std::process::exit(1);
    }
    std::process::exit(SMOKE_EXIT.load(Ordering::SeqCst));
}
