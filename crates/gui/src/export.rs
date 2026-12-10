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

/// What an entry of the "Export" menu asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportAction {
    /// Write a report in this format.
    Report(Format),
    /// Save a redacted run bundle.
    SaveBundle,
}

/// The entries of the "Export" menu in order: the two report formats, then "Save bundle" when `bundle` is set.
pub fn export_items(bundle: bool) -> Vec<(&'static str, ExportAction)> {
    let mut items =
        vec![("HTML", ExportAction::Report(Format::Html)), ("Markdown", ExportAction::Report(Format::Markdown))];
    if bundle {
        items.push(("Save bundle", ExportAction::SaveBundle));
    }
    items
}

/// One "Export \u{25be}" menu button (greyed out unless `enabled`); returns the clicked entry.
pub fn export_menu(ui: &mut egui::Ui, enabled: bool, bundle: bool) -> Option<ExportAction> {
    ui.add_enabled_ui(enabled, |ui| {
        ui.menu_button("Export \u{25be}", |ui| {
            let mut picked = None;
            for (label, action) in export_items(bundle) {
                let mut resp = ui.button(label);
                if action == ExportAction::SaveBundle {
                    resp = resp.on_hover_text("User paths are removed");
                }
                if resp.clicked() {
                    ui.close();
                    picked = Some(action);
                }
            }
            picked
        })
        .inner
    })
    .inner
    .flatten()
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
    fn export_items_are_two_reports_plus_the_bundle_on_request() {
        let labels = |bundle| export_items(bundle).into_iter().map(|(l, _)| l).collect::<Vec<_>>();
        assert_eq!(labels(false), ["HTML", "Markdown"]);
        assert_eq!(labels(true), ["HTML", "Markdown", "Save bundle"]);
        let items = export_items(true);
        assert_eq!(items[0].1, ExportAction::Report(Format::Html));
        assert_eq!(items[1].1, ExportAction::Report(Format::Markdown));
        assert_eq!(items[2].1, ExportAction::SaveBundle);
    }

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
