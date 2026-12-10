//! Run bundles in the GUI: pure helpers plus the store calls behind Save bundle and Import.
use eframe::egui;
use std::path::{Path, PathBuf};
use store::{BUNDLE_EXTENSION, BundleOptions, Store};

/// Trim whitespace, strip ONE pair of surrounding double quotes if both ends have one, trim again; empty -> None.
pub fn parse_pasted_path(s: &str) -> Option<PathBuf> {
    let t = s.trim();
    let t = if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') { t[1..t.len() - 1].trim() } else { t };
    (!t.is_empty()).then(|| PathBuf::from(t))
}

/// True when the extension equals the bundle extension, ASCII case-insensitive.
pub fn is_bundle_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(BUNDLE_EXTENSION))
}

/// Same naming as the CLI: one id -> `stressbench-run-{id}`, several -> `stressbench-runs-{first}-{last}`.
pub fn export_stem(ids: &[i64]) -> String {
    match ids {
        [] => "stressbench-runs".to_string(),
        [one] => format!("stressbench-run-{one}"),
        [first, .., last] => format!("stressbench-runs-{first}-{last}"),
    }
}

/// Saves `ids` (deduped, first-seen order) as a redacted bundle in `dir`; returns the new file.
pub fn save_bundle_in(db: &Path, dir: &Path, ids: &[i64]) -> Result<PathBuf, String> {
    let mut deduped: Vec<i64> = Vec::new();
    for id in ids {
        if !deduped.contains(id) {
            deduped.push(*id);
        }
    }
    if deduped.is_empty() {
        return Err("Couldn't save bundle: no runs ticked".to_string());
    }
    let run = || -> Result<PathBuf, store::StoreError> {
        let store = Store::open(db)?;
        let path = store::unique_bundle_path(dir, &export_stem(&deduped))?;
        store.export_bundle(&deduped, &path, BundleOptions::default())?;
        Ok(path)
    };
    run().map_err(|e| format!("Couldn't save bundle: {e}"))
}

fn file_text(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// Imports the bundle at `path` into the store at `db`; the text is a one-line outcome.
pub fn import_into(db: &Path, path: &Path) -> Result<String, String> {
    let file = file_text(path);
    if !is_bundle_path(path) {
        return Err(format!("{file}: not a .{BUNDLE_EXTENSION} bundle"));
    }
    let out = Store::open(db).and_then(|mut s| s.import_bundle(path)).map_err(|e| format!("{file}: {e}"))?;
    let n = out.imported.len();
    let mut text = format!("{file}: imported {n} {}", if n == 1 { "run" } else { "runs" });
    if !out.imported.is_empty() {
        let ids: Vec<String> = out.imported.iter().map(|(_, id)| format!("#{id}")).collect();
        text.push_str(&format!(" as {}", ids.join(", ")));
    }
    if !out.skipped_existing.is_empty() {
        text.push_str(&format!(", {} already in history", out.skipped_existing.len()));
    }
    if !out.skipped_unfinished.is_empty() {
        text.push_str(&format!(", {} unfinished skipped", out.skipped_unfinished.len()));
    }
    Ok(text)
}

/// Paths of files dropped on the window this frame.
pub fn dropped_paths(ctx: &egui::Context) -> Vec<PathBuf> {
    ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pasted_path_cases() {
        assert_eq!(parse_pasted_path("  \"C:\\a b\\x.sbrun\"  "), Some(PathBuf::from("C:\\a b\\x.sbrun")));
        assert_eq!(parse_pasted_path("x.sbrun"), Some(PathBuf::from("x.sbrun")));
        assert_eq!(parse_pasted_path(""), None);
        assert_eq!(parse_pasted_path("   "), None);
        assert_eq!(parse_pasted_path("\"\""), None);
        assert_eq!(parse_pasted_path("\"x.sbrun"), Some(PathBuf::from("\"x.sbrun")));
    }

    #[test]
    fn is_bundle_path_cases() {
        assert!(is_bundle_path(Path::new("a.SBRUN")));
        assert!(!is_bundle_path(Path::new("a.sbrun.txt")));
        assert!(!is_bundle_path(Path::new("a")));
    }

    #[test]
    fn export_stem_cases() {
        assert_eq!(export_stem(&[7]), "stressbench-run-7");
        assert_eq!(export_stem(&[3, 5, 9]), "stressbench-runs-3-9");
        assert_eq!(export_stem(&[]), "stressbench-runs");
    }

    #[test]
    fn import_into_refuses_non_bundles_without_opening_the_store() {
        let err = import_into(Path::new("nonexistent-dir/none.db"), Path::new("x.txt")).unwrap_err();
        assert!(err.contains("not a .sbrun bundle"), "{err}");
    }
}
