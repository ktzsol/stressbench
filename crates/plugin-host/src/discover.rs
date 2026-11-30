//! Plugin discovery: scans `<exe dir>\plugins` (only when the folder is protected from non-administrators) and loads
//! explicitly named DLLs, registering their workloads after the built-ins. Safe code only.

use crate::{PluginInfo, load_plugin};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// How a plugin was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginSource {
    /// Found by scanning the plugins folder.
    Scanned,
    /// Named by the user (`--plugin`).
    Explicit,
}

/// One successfully loaded plugin.
#[derive(Debug, Clone)]
pub struct PluginLoad {
    /// Path of the DLL as given / joined (never the `\\?\` form).
    pub path: PathBuf,
    /// How it was found.
    pub source: PluginSource,
    /// Plugin identity.
    pub info: PluginInfo,
    /// Workload ids that were registered (a subset of `info.workload_ids` when some collided).
    pub registered: Vec<String>,
}

/// Result of plugin discovery.
#[derive(Debug, Default)]
pub struct PluginReport {
    /// Plugins that loaded.
    pub loaded: Vec<PluginLoad>,
    /// Human-readable problems and warnings.
    pub notices: Vec<String>,
}

impl PluginReport {
    /// Provenance of a registered workload id, if it came from a plugin.
    pub fn provenance(&self, id: &str) -> Option<&PluginLoad> {
        self.loaded.iter().find(|l| l.registered.iter().any(|r| r == id))
    }
}

/// `<dir of std::env::current_exe()>\plugins`; None if current_exe fails.
pub fn exe_plugins_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.join("plugins"))
}

/// Production entry: `load_into_with(reg, plugins_dir, explicit, &platform::writable_by_non_admins)`.
pub fn load_into(
    reg: &mut engine::Registry,
    plugins_dir: Option<&Path>,
    explicit: &[PathBuf],
) -> Result<PluginReport, String> {
    load_into_with(reg, plugins_dir, explicit, &platform::writable_by_non_admins)
}

fn dedupe_key(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Testable core; `writable` decides the protection check.
pub fn load_into_with(
    reg: &mut engine::Registry,
    plugins_dir: Option<&Path>,
    explicit: &[PathBuf],
    writable: &dyn Fn(&Path) -> Result<bool, String>,
) -> Result<PluginReport, String> {
    let mut report = PluginReport::default();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for path in explicit {
        if !seen.insert(dedupe_key(path)) {
            continue;
        }
        let loaded = load_plugin(path).map_err(|e| format!("plugin {}: {e}", path.display()))?;
        match writable(path) {
            Ok(true) => report.notices.push(format!("plugins: warning: {} is writable by non-administrators", path.display())),
            Ok(false) => {}
            Err(e) => report.notices.push(format!("plugins: warning: {} could not be checked: {e}", path.display())),
        }
        let mut registered = Vec::new();
        for f in loaded.factories() {
            let id = f.descriptor().id;
            reg.register(f).map_err(|e| format!("plugin {}: workload {id}: {e}", path.display()))?;
            registered.push(id);
        }
        report.loaded.push(PluginLoad { path: path.clone(), source: PluginSource::Explicit, info: loaded.info.clone(), registered });
    }

    if cfg!(feature = "dynamic")
        && let Some(dir) = plugins_dir.filter(|d| d.is_dir())
    {
        scan(reg, dir, writable, &mut seen, &mut report);
    }
    Ok(report)
}

fn scan(
    reg: &mut engine::Registry,
    dir: &Path,
    writable: &dyn Fn(&Path) -> Result<bool, String>,
    seen: &mut HashSet<PathBuf>,
    report: &mut PluginReport,
) {
    let mut names: Vec<std::ffi::OsString> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(Result::ok)
            .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
            .map(|e| e.file_name())
            .filter(|n| Path::new(n).extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("dll")))
            .collect(),
        Err(_) => return,
    };
    names.sort();
    names.retain(|n| !seen.contains(&dedupe_key(&dir.join(n))));
    if names.is_empty() {
        return;
    }

    let refusal = [Some(dir), dir.parent()]
        .into_iter()
        .map(|p| match p {
            None => Some("has no parent folder".to_owned()),
            Some(p) => match writable(p) {
                Ok(false) => None,
                Ok(true) => Some("is writable by non-administrators".to_owned()),
                Err(e) => Some(format!("could not be checked: {e}")),
            },
        })
        .find(Option::is_some)
        .flatten();
    if let Some(reason) = refusal {
        report.notices.push(format!(
            "plugins: not loading {} plugin(s) from {}: the folder {reason}; install Stressbench under Program Files (or lock the folder down) or pass --plugin <path>",
            names.len(),
            dir.display()
        ));
        return;
    }

    for name in names {
        let path = dir.join(&name);
        let file = name.to_string_lossy().into_owned();
        if !seen.insert(dedupe_key(&path)) {
            continue;
        }
        match writable(&path) {
            Ok(false) => {}
            Ok(true) => {
                report.notices.push(format!("plugins: skipped {}: file is writable by non-administrators", path.display()));
                continue;
            }
            Err(e) => {
                report.notices.push(format!("plugins: skipped {}: {e}", path.display()));
                continue;
            }
        }
        let loaded = match load_plugin(&path) {
            Ok(l) => l,
            Err(e) => {
                report.notices.push(format!("plugins: failed to load {}: {e}", path.display()));
                continue;
            }
        };
        let mut registered = Vec::new();
        for f in loaded.factories() {
            let id = f.descriptor().id;
            match reg.register(f) {
                Ok(()) => registered.push(id),
                Err(e) => report.notices.push(format!("plugins: {file}: workload {id} not registered: {e}")),
            }
        }
        report.loaded.push(PluginLoad { path, source: PluginSource::Scanned, info: loaded.info.clone(), registered });
    }
}
