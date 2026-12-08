//! Peak-before-regression section of the Compare view: summary line and clock-normalised progression table.
use analysis::Verdict;
use eframe::egui;
use store::RegressionReport;

/// Shown when the selection forms a single config, where the summary line alone would read like a result.
pub const ONE_CONFIG_HINT: &str = "Peak needs two or more labels.";

/// Table headers (the store's originals are the hovers).
pub const HEADERS: [&str; 9] =
    ["Config", "Repeats", "Score", "Throughput", "Clock (MHz)", "Ops/MHz", "Vs peak", "Clock change", "Verdict"];

/// The hint for a single-config selection, `None` otherwise.
pub fn one_config_hint(r: &store::RegressionReport) -> Option<&'static str> {
    (r.progression.configs.len() < 2).then_some(ONE_CONFIG_HINT)
}

/// Draws the summary line, the progression table and the per-run missing-clock lines of `r`.
pub fn ui(ui: &mut egui::Ui, r: &RegressionReport) {
    let p = &r.progression;
    ui.label(store::summary_line(r));
    if let Some(h) = one_config_hint(r) {
        ui.weak(h);
    }
    if store::needs_more_repeats(r) {
        ui.weak("Each config needs 2+ repeats in total (Bench mode, or more runs).");
    }
    egui::Grid::new("regression-table").striped(true).show(ui, |ui| {
        for (h, full) in HEADERS.into_iter().zip(store::COLUMNS) {
            ui.strong(h).on_hover_text(full);
        }
        ui.end_row();
        for (i, c) in p.configs.iter().enumerate() {
            let mark = if p.peak_before_regression == Some(i) { "★ " } else { "" };
            ui.label(format!("{mark}{}", store::label_text(&c.label)));
            let cells = store::row_cells(r, i);
            let last = cells.len() - 1;
            for (j, cell) in cells.into_iter().enumerate() {
                if j == last {
                    let color = match c.verdict {
                        Verdict::Regression(_) => Some(ui.visuals().error_fg_color),
                        Verdict::EfficiencyDrop => Some(ui.visuals().warn_fg_color),
                        _ => None,
                    };
                    match color {
                        Some(col) => ui.colored_label(col, cell),
                        None => ui.label(cell),
                    };
                } else {
                    let resp = ui.label(cell);
                    // Cell 1 is the score; its hover names the caveats of a starred cell.
                    let caveats = r.config_score_caveats.get(i).filter(|v| j == 1 && !v.is_empty());
                    if let Some(caveats) = caveats {
                        resp.on_hover_text(format!("Caveats: {}", caveats.join(", ")));
                    }
                }
            }
            ui.end_row();
        }
    });
    if r.config_score_caveats.iter().any(|v| !v.is_empty()) {
        ui.weak(store::score::CAVEAT_LEGEND);
    }
    for run in &r.runs {
        if let Some(line) = store::missing_clock_line(run) {
            ui.weak(line);
        }
    }
}
