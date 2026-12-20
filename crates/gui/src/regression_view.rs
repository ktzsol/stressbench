//! Peak-before-regression section of the Compare view: summary line and clock-normalised progression table.
use analysis::Verdict;
use eframe::egui;
use store::RegressionReport;

/// Shown when the selection forms a single config, where the summary line alone would read like a result.
pub const ONE_CONFIG_HINT: &str = "Peak needs two or more labels.";

/// Table headers (the store's originals are the hovers of the two columns that need one).
pub const HEADERS: [&str; 9] =
    ["Label", "Repeats", "Score", "Throughput", "Clock (MHz)", "Ops/MHz", "Vs peak", "Clock change", "Verdict"];

/// The hint for a single-config selection, `None` otherwise.
pub fn one_config_hint(r: &store::RegressionReport) -> Option<&'static str> {
    (r.progression.configs.len() < 2).then_some(ONE_CONFIG_HINT)
}

/// The repeats advice, or `None` when the selection has fewer than two labels (the one-label hint covers that).
pub fn repeats_hint(r: &RegressionReport) -> Option<&'static str> {
    (one_config_hint(r).is_none() && store::needs_more_repeats(r)).then_some("Each label needs 2+ repeats.")
}

/// Table headers of a benchmark headline (the store's `HEADLINE_COLUMNS` in the GUI's short names).
pub const BENCH_HEADERS: [&str; 5] = ["Label", "Repeats", "Score", "Vs peak", "Verdict"];

/// Number of configs (labels) of a benchmark report; every headline has the same configs.
fn bench_config_count(r: &store::BenchRegressionReport) -> usize {
    r.headlines.first().map_or(0, |h| h.configs.len())
}

/// The hint for a single-config benchmark selection, `None` otherwise.
pub fn bench_one_config_hint(r: &store::BenchRegressionReport) -> Option<&'static str> {
    (bench_config_count(r) < 2).then_some(ONE_CONFIG_HINT)
}

/// The repeats advice of a benchmark report, or `None` when the selection has fewer than two labels (the one-label
/// hint covers that).
pub fn bench_repeats_hint(r: &store::BenchRegressionReport) -> Option<&'static str> {
    (bench_one_config_hint(r).is_none() && store::bench_needs_more_repeats(r)).then_some("Each label needs 2+ repeats.")
}

/// Draws the summary line and the progression table of every headline of a benchmark report `r`.
pub fn bench_ui(ui: &mut egui::Ui, r: &store::BenchRegressionReport) {
    for h in &r.headlines {
        let p = &h.progression;
        ui.strong(&h.name);
        ui.label(store::headline_summary_line(h));
        egui::Grid::new(("bench-regression-table", h.key.as_str())).striped(true).show(ui, |ui| {
            for head in BENCH_HEADERS {
                ui.strong(head);
            }
            ui.end_row();
            for (i, c) in p.configs.iter().enumerate() {
                let mark = if p.peak_before_regression == Some(i) { "★ " } else { "" };
                ui.label(format!("{mark}{}", c.name));
                let cells = store::headline_row_cells(h, i);
                let last = cells.len() - 1;
                for (j, cell) in cells.into_iter().enumerate() {
                    if j == last {
                        match store::headline_verdict_key(h, i) {
                            "regression" => ui.colored_label(ui.visuals().error_fg_color, cell),
                            "skipped_not_supported" => ui.weak(cell),
                            _ => ui.label(cell),
                        };
                    } else {
                        let resp = ui.label(cell);
                        // Cell 1 is the score; its hover names the caveats of a starred cell.
                        let caveats = Some(&h.configs[i].score_caveats).filter(|v| j == 1 && !v.is_empty());
                        if let Some(caveats) = caveats {
                            resp.on_hover_text(format!("Caveats: {}", caveats.join(", ")));
                        }
                    }
                }
                ui.end_row();
            }
        });
    }
    if r.headlines.iter().flat_map(|h| &h.configs).any(|c| !c.score_caveats.is_empty()) {
        ui.weak(store::score::CAVEAT_LEGEND);
    }
    if let Some(h) = bench_repeats_hint(r) {
        ui.weak(h);
    }
    if let Some(h) = bench_one_config_hint(r) {
        ui.weak(h);
    }
}

/// Draws the summary line, the progression table and the per-run missing-clock lines of `r`.
pub fn ui(ui: &mut egui::Ui, r: &RegressionReport) {
    let p = &r.progression;
    ui.label(store::summary_line(r));
    if let Some(h) = one_config_hint(r) {
        ui.weak(h);
    }
    if let Some(h) = repeats_hint(r) {
        ui.weak(h);
    }
    egui::Grid::new("regression-table").striped(true).show(ui, |ui| {
        for (j, (h, full)) in HEADERS.into_iter().zip(store::COLUMNS).enumerate() {
            let resp = ui.strong(h);
            // Only the ± and the clock bracket need reading; the other store names restate their header.
            if matches!(j, 3 | 4) {
                resp.on_hover_text(full);
            }
        }
        ui.end_row();
        for (i, c) in p.configs.iter().enumerate() {
            let mark = if p.peak_before_regression == Some(i) { "★ " } else { "" };
            ui.label(format!("{mark}{}", c.name));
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
    fn repeats_hint_only_when_two_labels_need_repeats() {
        let two = report(&["a", "b"], 1);
        assert_eq!(repeats_hint(&two), Some("Each label needs 2+ repeats."));
        assert_eq!(repeats_hint(&report(&["a"], 1)), None, "one label: the one-label hint covers it");
        assert_eq!(repeats_hint(&report(&["a", "b"], 3)), None, "enough repeats");
    }

    /// A `bench.gpu` report of one run per label with `repeats` repeats each: Compute falls by 10 % at the second
    /// label, Raster holds and Ray tracing is not supported by the second label; the first label carries `caveat`.
    fn bench_report(labels: &[&str], repeats: usize, caveat: bool) -> store::BenchRegressionReport {
        use store::score::{Caveat, Headline, NotScored, RunScore};
        let scored = |v: f64, caveats: Vec<Caveat>| RunScore::Scored {
            score: v,
            repeat_scores: (0..repeats).map(|k| v + k as f64 * 5.0).collect(),
            ci95_half: None,
            caveats,
        };
        let h = |key: &str, name: &str, score| Headline {
            key: key.into(),
            name: name.into(),
            in_overall: !matches!(key, "vram" | "mixed"),
            score,
        };
        let runs = labels
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let c = if caveat && i == 0 { vec![Caveat::Errors] } else { Vec::new() };
                store::BenchRun {
                    run_id: i as i64 + 1,
                    label: Some((*l).into()),
                    headlines: vec![
                        h("compute", "Compute", scored(if i == 0 { 1000.0 } else { 900.0 }, c.clone())),
                        h("raster", "Raster", scored(2000.0, c.clone())),
                        h(
                            "ray",
                            "Ray tracing",
                            if i == 0 { scored(500.0, c.clone()) } else { RunScore::NotScored(NotScored::NotSupported { parts: vec![] }) },
                        ),
                        h("vram", "VRAM", scored(3000.0, c.clone())),
                        h("mixed", "3D mixed", scored(4000.0, c)),
                    ],
                }
            })
            .collect();
        store::BenchRegressionInput { workload_id: "bench.gpu".into(), labels: Vec::new(), runs, notes: Vec::new(), mixed: None }
            .report(&RegressionParams::default())
    }

    fn bench_lines(r: &store::BenchRegressionReport) -> Vec<String> {
        crate::monitor::test_text::rendered_lines(1400.0, |ui| bench_ui(ui, r))
    }

    #[test]
    fn a_benchmark_report_draws_a_titled_table_and_summary_per_headline() {
        let lines = bench_lines(&bench_report(&["a", "b"], 3, false));
        let has = |t: &str| lines.iter().any(|l| l == t);
        for t in ["Compute", "Raster", "Ray tracing", "VRAM", "3D mixed"] {
            assert!(has(t), "{t} in {lines:?}");
        }
        // The title precedes its summary line, in the benchmark's group order.
        let at = |t: &str| lines.iter().position(|l| l == t).unwrap();
        assert!(at("Compute") < at("Raster") && at("Raster") < at("Ray tracing") && at("Ray tracing") < at("VRAM"), "{lines:?}");
        assert!(at("VRAM") < at("3D mixed"), "{lines:?}");
        assert_eq!(lines[at("Compute") + 1], "Peak before regression: a (1,005); first regression: b — regression");
        assert_eq!(lines[at("Raster") + 1], "No regression detected; peak: a");
        assert_eq!(lines[at("Ray tracing") + 1], "No regression detected; peak: a");
        assert_eq!(lines[at("VRAM") + 1], "No regression detected; peak: a");
        assert_eq!(lines[at("3D mixed") + 1], "No regression detected; peak: a");
        // One table per headline with the short headers; the peak is starred, the verdicts are the headline words.
        for h in BENCH_HEADERS {
            assert_eq!(lines.iter().filter(|l| *l == h).count(), 5, "{h} in {lines:?}");
        }
        assert_eq!(lines.iter().filter(|l| *l == "\u{2605} a").count(), 1, "{lines:?}");
        assert!(has("regression") && has("skipped (not supported)") && has("no significant change"), "{lines:?}");
        assert!(has("baseline"), "{lines:?}");
        // No clock, no throughput, no overall score; no caveat legend and no hint for a clean report.
        assert!(!lines.iter().any(|l| l.contains("Clock") || l.contains("Throughput") || l.contains("Overall")), "{lines:?}");
        // A regression has no overall score, so its VRAM and 3D mixed headlines carry no "not in the overall score"
        // label.
        assert!(!lines.iter().any(|l| l.contains(store::score::NOT_IN_OVERALL)), "{lines:?}");
        assert!(!has(store::score::CAVEAT_LEGEND) && !has("Each label needs 2+ repeats."), "{lines:?}");
    }

    #[test]
    fn a_benchmark_report_explains_caveats_and_missing_repeats_and_a_single_label() {
        let lines = bench_lines(&bench_report(&["a", "b"], 3, true));
        assert!(lines.iter().any(|l| l == store::score::CAVEAT_LEGEND), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("1,005 *")), "the starred score cell: {lines:?}");
        // One repeat per config: the analysis needs two.
        let lines = bench_lines(&bench_report(&["a", "b"], 1, false));
        assert!(lines.iter().any(|l| l == "Each label needs 2+ repeats."), "{lines:?}");
        assert!(!lines.iter().any(|l| l == ONE_CONFIG_HINT), "{lines:?}");
        // One label: the one-label hint covers it and the repeats hint stays away.
        let lines = bench_lines(&bench_report(&["a"], 1, false));
        assert!(lines.iter().any(|l| l == ONE_CONFIG_HINT), "{lines:?}");
        assert!(!lines.iter().any(|l| l == "Each label needs 2+ repeats."), "{lines:?}");
        assert_eq!(bench_one_config_hint(&bench_report(&["a", "b"], 3, false)), None);
    }
}
