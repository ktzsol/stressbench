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
}
