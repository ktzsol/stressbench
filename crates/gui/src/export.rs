//! Report export helpers shared by the History and Compare views.
use crate::theme;
use eframe::egui;
use reportgen::Format;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Two small buttons "Export HTML" / "Export Markdown"; returns the clicked format.
pub fn buttons(ui: &mut egui::Ui, enabled: bool) -> Option<Format> {
    let mut clicked = None;
    ui.horizontal(|ui| {
        if ui.add_enabled(enabled, egui::Button::new("Export HTML").small()).clicked() {
            clicked = Some(Format::Html);
        }
        if ui.add_enabled(enabled, egui::Button::new("Export Markdown").small()).clicked() {
            clicked = Some(Format::Markdown);
        }
    });
    clicked
}

/// Writes `content` as a new file in `dir`; the error is a display string.
pub fn write_in(dir: &Path, stem: &str, fmt: Format, content: &str) -> Result<PathBuf, String> {
    reportgen::write_report(dir, stem, fmt, content).map_err(|e| format!("Couldn't write report to {}: {e}", dir.display()))
}

/// Writes `content` to the default reports folder; the error is a display string.
pub fn write(stem: &str, fmt: Format, content: &str) -> Result<PathBuf, String> {
    write_in(&reportgen::default_reports_dir(), stem, fmt, content)
}

/// Opens `path` in Explorer. Explorer returns exit code 1 even on success, so the status is never looked at.
pub(crate) fn explorer(path: &Path) {
    let _ = Command::new("explorer").arg(path).spawn();
}

/// Shows the last result: the path with "Open" and "Open folder" buttons, or the error.
pub fn result_ui(ui: &mut egui::Ui, last: &Option<Result<PathBuf, String>>) {
    saved_ui(ui, last, true);
}

/// Like [`result_ui`] without the "Open" button (a bundle has no viewer).
pub fn bundle_result_ui(ui: &mut egui::Ui, last: &Option<Result<PathBuf, String>>) {
    saved_ui(ui, last, false);
}

fn saved_ui(ui: &mut egui::Ui, last: &Option<Result<PathBuf, String>>, open_file: bool) {
    match last {
        None => {}
        Some(Ok(path)) => {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Saved: {}", path.display()));
                if open_file && ui.small_button("Open").clicked() {
                    explorer(path);
                }
                if ui.small_button("Open folder").clicked()
                    && let Some(dir) = path.parent()
                {
                    explorer(dir);
                }
            });
        }
        Some(Err(e)) => {
            ui.colored_label(theme::error(ui), e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_in_creates_dir_and_never_overwrites() {
        let dir = std::env::temp_dir().join(format!("sb-gui-export-{}", std::process::id())).join("r");
        let a = write_in(&dir, "s", Format::Html, "x").unwrap();
        let b = write_in(&dir, "s", Format::Html, "y").unwrap();
        assert_ne!(a, b);
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "x");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn write_in_reports_errors_as_text() {
        let file = std::env::temp_dir().join(format!("sb-gui-export-file-{}", std::process::id()));
        std::fs::write(&file, "x").unwrap();
        let err = write_in(&file, "s", Format::Html, "x").unwrap_err();
        let _ = std::fs::remove_file(&file);
        assert!(err.contains("Couldn't write report to"), "{err}");
    }
}
