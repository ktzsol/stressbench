use embed_manifest::manifest::ExecutionLevel;
use embed_manifest::new_manifest;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if os != "windows" || env != "msvc" {
        println!("cargo:warning=stressbench-gui: admin manifest only embedded on windows-msvc");
        return;
    }
    // embed_manifest() would link the manifest into every bin; chart-soak must stay unelevated,
    // so emit the linker flags for stressbench-gui only.
    let manifest = new_manifest("Stressbench.Gui")
        .requested_execution_level(ExecutionLevel::RequireAdministrator)
        .remove_dependency("Microsoft.Windows.Common-Controls");
    let out_dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let path = out_dir.join("stressbench-gui.manifest");
    std::fs::write(&path, manifest.to_string()).expect("unable to write stressbench-gui manifest");
    let path = std::fs::canonicalize(&path).expect("unable to canonicalize manifest path");
    println!("cargo:rustc-link-arg-bin=stressbench-gui=/MANIFEST:EMBED");
    println!(
        "cargo:rustc-link-arg-bin=stressbench-gui=/MANIFESTINPUT:{}",
        path.display()
    );
    println!("cargo:rustc-link-arg-bin=stressbench-gui=/MANIFESTUAC:NO");
    let manifest_dir =
        std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
    let icon = manifest_dir.join("assets").join("app-icon.ico");
    emit_version_info("stressbench-gui", "Stressbench GUI", "stressbench-gui.exe", &icon);
}

/// Writes an icon + VERSIONINFO .rc into OUT_DIR and links the compiled resource into `bin` only.
fn emit_version_info(bin: &str, description: &str, original_filename: &str, icon: &std::path::Path) {
    println!("cargo:rerun-if-changed={}", icon.display());
    if !icon.is_file() {
        panic!(
            "application icon not found: {} (restore it from git or run `cargo run -p gui --example make_icon`)",
            icon.display()
        );
    }
    let icon_rc = icon.display().to_string().replace('\\', "\\\\");
    let part = |name: &str| -> u16 {
        std::env::var(name)
            .unwrap_or_else(|_| panic!("{name} not set"))
            .parse()
            .unwrap_or_else(|_| panic!("{name} is not a u16"))
    };
    let (major, minor, patch) = (
        part("CARGO_PKG_VERSION_MAJOR"),
        part("CARGO_PKG_VERSION_MINOR"),
        part("CARGO_PKG_VERSION_PATCH"),
    );
    let version = std::env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION not set");
    let rc = format!(
        "1 ICON \"{icon_rc}\"\n\
         1 VERSIONINFO\n\
         FILEVERSION {major},{minor},{patch},0\n\
         PRODUCTVERSION {major},{minor},{patch},0\n\
         FILEFLAGSMASK 0x3f\n\
         FILEFLAGS 0\n\
         FILEOS 0x40004\n\
         FILETYPE 1\n\
         FILESUBTYPE 0\n\
         BEGIN\n\
         \x20BLOCK \"StringFileInfo\"\n\
         \x20BEGIN\n\
         \x20\x20BLOCK \"040904B0\"\n\
         \x20\x20BEGIN\n\
         \x20\x20\x20VALUE \"CompanyName\", \"Stressbench contributors\"\n\
         \x20\x20\x20VALUE \"FileDescription\", \"{description}\"\n\
         \x20\x20\x20VALUE \"FileVersion\", \"{version}\"\n\
         \x20\x20\x20VALUE \"InternalName\", \"{bin}\"\n\
         \x20\x20\x20VALUE \"LegalCopyright\", \"Copyright (C) Stressbench contributors. GPL-3.0-or-later.\"\n\
         \x20\x20\x20VALUE \"OriginalFilename\", \"{original_filename}\"\n\
         \x20\x20\x20VALUE \"ProductName\", \"Stressbench\"\n\
         \x20\x20\x20VALUE \"ProductVersion\", \"{version}\"\n\
         \x20\x20END\n\
         \x20END\n\
         \x20BLOCK \"VarFileInfo\"\n\
         \x20BEGIN\n\
         \x20\x20VALUE \"Translation\", 0x0409, 1200\n\
         \x20END\n\
         END\n"
    );
    let out_dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let rc_path = out_dir.join(format!("{bin}.rc"));
    std::fs::write(&rc_path, rc).expect("unable to write version resource");
    embed_resource::compile_for(&rc_path, [bin], embed_resource::NONE)
        .manifest_required()
        .expect("unable to embed version resource (rc.exe from the Windows SDK is required)");
}
