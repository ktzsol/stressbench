//! Comparison report with the clock-normalised regression section.

use crate::doc::{Bar, Block};
use crate::run::footer;
use crate::Meta;
use store::compare::CompareNote;
use store::{BenchRegressionReport, RegressionReport};
use store::compare::{CAVEAT, CompareReport, GROUP_COLUMNS, THERMAL_COLUMNS, THERMAL_COMPARE_NOTE, group_cells, thermal_cells};

/// The regression report's own notes (dropped runs, unmatched labels) as one list, leaving out the texts the page
/// already shows from the compare report's notes (`shown`).
fn new_notes(notes: &[CompareNote], shown: &[String]) -> Option<Block> {
    let items: Vec<String> = notes.iter().map(ToString::to_string).filter(|t| !shown.contains(t)).collect();
    (!items.is_empty()).then_some(Block::List(items))
}

fn regression_blocks(reg: Result<&RegressionReport, &str>, shown: &[String]) -> Vec<Block> {
    let heading = Block::Heading("Peak before regression (clock-normalised)".into());
    let r = match reg {
        Ok(r) => r,
        Err(msg) => return vec![heading, Block::Warn(msg.to_string())],
    };
    let p = &r.progression;
    let mut rows = Vec::new();
    for (i, c) in p.configs.iter().enumerate() {
        let mark = if p.peak_before_regression == Some(i) { " (peak)" } else { "" };
        let mut row = vec![format!("{}{mark}", c.name)];
        row.extend(store::row_cells(r, i));
        rows.push(row);
    }
    let mut b = vec![
        heading,
        Block::Para(format!("drop ≥ {} %, clock tolerance {} %", r.params.drop_pct, r.params.clock_tol_pct)),
        Block::Table { head: store::COLUMNS.iter().map(|c| (*c).to_string()).collect(), rows, numeric_from: 1 },
    ];
    if p.peak_before_regression.is_some() {
        b.push(Block::Para("(peak) = peak before the first regression".into()));
    }
    b.push(Block::Para(store::summary_line(r)));
    let missing: Vec<String> = r.runs.iter().filter_map(store::missing_clock_line).collect();
    if !missing.is_empty() {
        b.push(Block::List(missing));
    }
    b.extend(new_notes(&r.notes, shown));
    if let Some(m) = &r.mixed {
        b.push(Block::Warn(m.clone()));
    }
    b
}

/// The regression section of a comparison page: the stress one or the per-headline one of a benchmark.
pub(crate) enum RegSection<'a> {
    /// Clock-normalised throughput progression of a stress workload.
    Stress(Result<&'a RegressionReport, &'a str>),
    /// One progression per headline score of a benchmark.
    Bench(Result<&'a BenchRegressionReport, &'a str>),
}

/// The per-headline regression section of a benchmark comparison: one table per headline score.
fn bench_regression_blocks(reg: Result<&BenchRegressionReport, &str>, shown: &[String]) -> Vec<Block> {
    let heading = Block::Heading("Peak before regression (headline scores)".into());
    let r = match reg {
        Ok(r) => r,
        Err(msg) => return vec![heading, Block::Warn(msg.to_string())],
    };
    let mut b = vec![heading, Block::Para(format!("drop ≥ {} %", r.params.drop_pct))];
    for h in &r.headlines {
        b.push(Block::Para(h.name.clone()));
        let rows = h
            .progression
            .configs
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mark = if h.progression.peak_before_regression == Some(i) { " (peak)" } else { "" };
                let mut row = vec![format!("{}{mark}", c.name)];
                row.extend(store::headline_row_cells(h, i));
                row
            })
            .collect();
        b.push(Block::Table {
            head: store::HEADLINE_COLUMNS.iter().map(|c| (*c).to_string()).collect(),
            rows,
            numeric_from: 1,
        });
        b.push(Block::Para(store::headline_summary_line(h)));
    }
    if r.headlines.iter().any(|h| h.progression.peak_before_regression.is_some()) {
        b.push(Block::Para("(peak) = peak before the first regression".into()));
    }
    b.extend(new_notes(&r.notes, shown));
    if let Some(m) = &r.mixed {
        b.push(Block::Warn(m.clone()));
    }
    b
}

pub(crate) fn compare_blocks(c: &CompareReport, reg: Option<RegSection>, meta: &Meta) -> (String, Vec<Block>) {
    let title = format!("Stressbench comparison — {}", c.workload_id);
    let baseline = &c.groups[c.baseline].group.name;
    let mut b = vec![Block::Title(title.clone()), Block::Para(format!("Baseline: {baseline}"))];
    if let Some(m) = &c.mixed {
        b.push(Block::Warn(m.clone()));
    }
    let shown: Vec<String> = c.notes.iter().map(ToString::to_string).collect();
    if !shown.is_empty() {
        b.push(Block::List(shown.clone()));
    }
    b.push(Block::Table {
        head: GROUP_COLUMNS.iter().map(|h| (*h).to_string()).collect(),
        rows: (0..c.groups.len()).map(|i| group_cells(c, i)).collect(),
        numeric_from: 1,
    });
    // Average power of the loaded part; a benchmark's power rows are in its headline table below.
    if let Some((head, rows)) = store::compare::power_table(c) {
        b.push(Block::Heading("Power".into()));
        b.push(Block::Table { head, rows, numeric_from: 1 });
        b.push(Block::Para(store::compare::POWER_NOTE.to_string()));
    }
    // A benchmark is compared by its headline scores (its summed throughput is masked).
    let headlines = store::compare::headline_table(c);
    if let Some((head, rows)) = headlines.clone() {
        b.push(Block::Heading("Headline scores".into()));
        b.push(Block::Table { head, rows, numeric_from: 1 });
        if c.groups.iter().any(|g| !g.power.is_empty()) {
            b.push(Block::Para(store::compare::POWER_NOTE.to_string()));
        }
    }
    // A stress section is dropped for a benchmark comparison, a benchmark one is kept only for it. The benchmark one
    // feeds neither the scale note nor the caveat lines: the headline table above already does.
    let (reg, bench_reg) = match reg {
        Some(RegSection::Stress(r)) => (headlines.is_none().then_some(r), None),
        Some(RegSection::Bench(r)) => (None, headlines.is_some().then_some(r)),
        None => (None, None),
    };
    let head_scored = c.groups.iter().any(|g| g.headlines.iter().any(|h| h.score.is_some()));
    let head_marked = c.groups.iter().any(|g| g.headlines.iter().any(|h| !h.caveats.is_empty()));
    let scored = c.groups.iter().any(|g| g.score.is_some())
        || head_scored
        || matches!(reg, Some(Ok(r)) if r.config_scores.iter().any(Option::is_some));
    if scored {
        b.push(Block::Para(store::score::reference_note()));
    }
    let marked = c.groups.iter().any(|g| !g.score_caveats.is_empty())
        || head_marked
        || matches!(reg, Some(Ok(r)) if r.config_score_caveats.iter().any(|v| !v.is_empty()));
    if marked {
        b.push(Block::Para(store::score::CAVEAT_LEGEND.to_string()));
        for g in &c.groups {
            let caveats = store::compare::group_caveats(g);
            if !caveats.is_empty() {
                b.push(Block::Para(format!(
                    "{}: scored with caveats: {}",
                    g.group.name,
                    caveats.join(", ")
                )));
            }
        }
        if let Some(Ok(r)) = reg {
            let flagged = r.progression.configs.iter().zip(&r.config_score_caveats).filter(|(_, v)| !v.is_empty());
            for (cfg, caveats) in flagged {
                b.push(Block::Para(format!(
                    "{}: scored with caveats: {}",
                    cfg.name,
                    caveats.join(", ")
                )));
            }
        }
    }
    // A benchmark's summed throughput adds different units: no bars of it (its headline table above is the result).
    if headlines.is_none() && !analysis::bench::is_benchmark(&c.workload_id) {
        let items: Vec<Bar> = c
            .groups
            .iter()
            .filter_map(|g| {
                let st = g.group.stats.as_ref()?;
                Some(Bar {
                    label: g.group.name.clone(),
                    value: st.mean,
                    ci: (st.n >= 2).then_some((st.ci95_low, st.ci95_high)),
                })
            })
            .collect();
        let (bars_title, unit) = match c.ops_unit.as_str() {
            store::compare::MIXED_UNITS => {
                ("Mean throughput (units differ between groups, 95% CI)".to_string(), "ops")
            }
            "" | "mixed" => ("Mean throughput (ops/s, 95% CI)".to_string(), "ops"),
            u => (format!("Mean throughput ({u}/s, 95% CI)"), u),
        };
        b.push(Block::Bars { title: bars_title, unit: format!("{unit}/s"), items });
    }
    b.push(Block::Para(CAVEAT.to_string()));
    if !c.thermal.is_empty() {
        b.push(Block::Heading("Thermal".into()));
        b.push(Block::Table {
            head: THERMAL_COLUMNS.iter().map(|h| (*h).to_string()).collect(),
            rows: (0..c.thermal.len()).map(|i| thermal_cells(c, i)).collect(),
            numeric_from: 3,
        });
        b.push(Block::Para(THERMAL_COMPARE_NOTE.to_string()));
    }
    if let Some(reg) = reg {
        b.extend(regression_blocks(reg, &shown));
    }
    if let Some(reg) = bench_reg {
        b.extend(bench_regression_blocks(reg, &shown));
    }
    b.push(footer(meta));
    (title, b)
}
