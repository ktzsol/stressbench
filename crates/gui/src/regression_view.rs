//! Peak-before-regression section of the Compare view: summary line and clock-normalised progression table.
use analysis::Verdict;
use eframe::egui;
use store::RegressionReport;

/// Shown when the selection forms a single config, where the summary line alone would read like a result.
pub const ONE_CONFIG_HINT: &str = "Peak needs two or more labels.";

/// Table headers (the store's originals are the hovers).
pub const HEADERS: [&str; 9] =
    ["Label", "Repeats", "Score", "Throughput", "Clock (MHz)", "Ops/MHz", "Vs peak", "Clock change", "Verdict"];

/// The hint for a single-config selection, `None` otherwise.
pub fn one_config_hint(r: &store::RegressionReport) -> Option<&'static str> {
    (r.progression.configs.len() < 2).then_some(ONE_CONFIG_HINT)
}

/// The repeats advice, or `None` when the compare section already showed one (`repeats_hint_shown`) or the selection
/// has fewer than two labels (the one-label hint covers that).
pub fn repeats_hint(r: &RegressionReport, repeats_hint_shown: bool) -> Option<&'static str> {
    (!repeats_hint_shown && one_config_hint(r).is_none() && store::needs_more_repeats(r))
        .then_some("Each label needs 2+ repeats (Bench mode or more runs).")
}

/// Draws the summary line, the progression table and the per-run missing-clock lines of `r`.
/// `repeats_hint_shown`: the compare section above already advised on repeats.
pub fn ui(ui: &mut egui::Ui, r: &RegressionReport, repeats_hint_shown: bool) {
    let p = &r.progression;
    ui.label(store::summary_line(r));
    if let Some(h) = one_config_hint(r) {
        ui.weak(h);
    }
    if let Some(h) = repeats_hint(r, repeats_hint_shown) {
        ui.weak(h);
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
                        _ if r.units_differ() => None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use analysis::RegressionParams;
    use store::{ClockStats, RegressionInput, RepeatPoint, RunPoints};

    fn report(labels: &[&str], repeats: usize) -> RegressionReport {
        let point = |ops: f64| RepeatPoint {
            repeat: 0,
            ops_per_sec: ops,
            clock: Ok(ClockStats { mean_mhz: 4000.0, min_mhz: 3990.0, max_mhz: 4010.0, samples: 9 }),
            ops_per_mhz: Some(ops / 4000.0),
        };
        let runs = labels
            .iter()
            .enumerate()
            .map(|(i, l)| RunPoints {
                run_id: i as i64 + 1,
                label: Some((*l).to_string()),
                repeats: (0..repeats).map(|k| point(100.0 + k as f64)).collect(),
            })
            .collect();
        RegressionInput {
            workload_id: "w".into(),
            labels: Vec::new(),
            runs,
            notes: Vec::new(),
            mixed: None,
            ops_unit: "ops".into(),
            run_units: (1..=labels.len() as i64).map(|id| (id, None)).collect(),
            run_scores: Vec::new(),
        }
        .report(&RegressionParams::default())
    }

    #[test]
    fn repeats_hint_only_when_not_shown_and_two_labels_need_repeats() {
        let two = report(&["a", "b"], 1);
        assert!(repeats_hint(&two, false).is_some());
        assert_eq!(repeats_hint(&two, true), None, "the compare section already advised");
        assert_eq!(repeats_hint(&report(&["a"], 1), false), None, "one label: the one-label hint covers it");
        assert_eq!(repeats_hint(&report(&["a", "b"], 3), false), None, "enough repeats");
    }
}
