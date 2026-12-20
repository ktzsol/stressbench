//! Regenerates crates/gui/assets/app-icon.ico from crates/gui/assets/app-icon.png.
//! Run with `cargo run -p gui --example make_icon`.
use std::path::PathBuf;

fn main() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets").join("app-icon.ico");
    let ico = match gui::app_icon::build_ico(gui::app_icon::SOURCE_PNG) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("make_icon: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = std::fs::write(&path, &ico) {
        eprintln!("make_icon: cannot write {}: {e}", path.display());
        std::process::exit(1);
    }
    println!("wrote {} ({} bytes)", path.display(), ico.len());
}
