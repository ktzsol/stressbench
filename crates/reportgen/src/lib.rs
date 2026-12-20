//! Human-readable report export (Markdown and self-contained HTML) for a run, a comparison and a suite.
#![forbid(unsafe_code)]

mod compare;
mod doc;
mod run;
mod suite_doc;

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use store::RunId;

/// Output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Markdown.
    Markdown,
    /// Self-contained HTML.
    Html,
}

impl Format {
    /// File extension without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Html => "html",
        }
    }
}

/// When and by what the report was generated.
#[derive(Debug, Clone)]
pub struct Meta {
    /// RFC 3339, seconds precision.
    pub generated_at: String,
    /// `YYYYmmdd-HHMMSS`, for file names.
    pub file_ts: String,
    /// Stressbench version.
    pub version: String,
}

impl Meta {
    /// Local time now, this crate's version.
    pub fn now() -> Self {
        let now = chrono::Local::now();
        Self {
            generated_at: now.to_rfc3339_opts(chrono::SecondsFormat::Secs, false),
            file_ts: now.format("%Y%m%d-%H%M%S").to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

/// Everything a single-run report needs.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// Stored run.
    pub detail: store::RunDetail,
    /// Parsed summary (None while unfinished).
    pub summary: Option<engine::RunSummary>,
    /// Per-repeat clock points (None if they could not be loaded).
    pub points: Option<store::RunPoints>,
    /// Per-core quality map (None for unpinned runs, runs without cpu.* workers, or when it could not be loaded).
    pub core_map: Option<store::CoreMap>,
    /// PCIe link health of the stressed GPU / NVMe drives (None for other workloads or when unavailable).
    pub link: Option<store::LinkHealth>,
    /// Per-role throughput of a composite (sys.*) run; None otherwise or on error.
    pub roles: Option<Vec<store::RoleThroughput>>,
    /// Per-role clock points of a composite run (cpu./gpu. roles); None otherwise or on error.
    pub role_points: Option<Vec<store::RolePoints>>,
    /// Thermal analysis of the stressed CPU package / GPU; None when there is no subject or on error.
    pub thermal: Option<Vec<store::ThermalSubject>>,
    /// Frame-time analysis of an M6 scene run; None when there is none or on error.
    pub frame_times: Option<store::FrameTimes>,
    /// True iff the frame-time read returned Ok(None) for a finished M6 scene run (prints "not available").
    pub frame_times_unavailable: bool,
    /// The run's `result.*` values per repeat; empty when it has none or on error.
    pub results: Vec<store::RepeatResults>,
    /// "Failures by preceding idle" of a run with a load schedule; None when there is none or on error.
    pub idle_failures: Option<store::IdleFailures>,
}

/// Loads a run. `get_run` and the summary are fatal on error; the repeat points are optional.
pub fn gather_run(store: &store::Store, id: RunId) -> Result<RunReport, store::StoreError> {
    let detail = store.get_run(id)?;
    let summary = store.summary(id)?;
    let points = store.repeat_points(id).ok();
    let core_map = store.core_map(id).ok().flatten();
    let link = store.link_health(id).ok().flatten();
    let roles = store.role_throughput(id).ok().flatten();
    let role_points = store.role_points(id).ok().flatten();
    let thermal = store.thermal(id).ok().flatten();
    let ft = store.frame_times(id);
    let frame_times = ft.as_ref().ok().cloned().flatten();
    // A run that finished with no iteration recorded no frame times either: "not available" is for runs that ran.
    let frame_times_unavailable = matches!(ft, Ok(None))
        && summary.as_ref().is_some_and(|s| s.iterations > 0)
        && store::is_scene_workload(&detail.row.workload_id);
    let results = store.run_results(id).unwrap_or_default();
    let idle_failures = store.idle_failures(id).unwrap_or(None);
    Ok(RunReport {
        detail,
        summary,
        points,
        core_map,
        link,
        roles,
        role_points,
        thermal,
        frame_times,
        frame_times_unavailable,
        results,
        idle_failures,
    })
}

/// Header + rows of the per-role table of a composite run, shared with the GUI: one row per role with its own unit,
/// the mean ops/s over the repeats and the CV.
pub fn role_table(roles: &[store::RoleThroughput]) -> (Vec<String>, Vec<Vec<String>>) {
    let head = ["role", "workload", "unit", "workers", "mean", "CV"].iter().map(|h| (*h).to_string()).collect();
    let rows = roles
        .iter()
        .map(|r| {
            let st = analysis::sample_stats(&r.ops_per_sec());
            let mean = st.as_ref().map_or_else(|| "-".to_string(), |s| analysis::units::fmt_rate(s.mean, &r.ops_unit));
            let cv = match &st {
                Some(s) if s.n >= 2 && s.mean > 0.0 => format!("{:.2}%", s.cv_pct),
                _ => "-".to_string(),
            };
            vec![r.role.clone(), r.workload.clone(), format!("{}/s", r.ops_unit), r.workers.to_string(), mean, cv]
        })
        .collect();
    (head, rows)
}

/// Everything a suite report shows.
#[derive(Debug, Clone)]
pub struct SuiteReport {
    /// Stored suite row.
    pub suite: store::SuiteRow,
    /// Parsed definition_json; None if it no longer parses.
    pub def: Option<suite::SuiteDef>,
    /// Parsed summary_json; None for an interrupted/unfinished suite or unparsable JSON.
    pub summary: Option<suite::SuiteSummary>,
    /// One entry per step 1..=N, N = max(planned_steps, highest stored suite_step, highest summary step).
    pub steps: Vec<SuiteStepReport>,
    /// Gathered with full run data (per-step run sections and the System section are rendered only when true).
    pub with_runs: bool,
    /// Composite score over all steps (skipped steps come from the outcome).
    pub composite: store::score::SuiteScore,
}

/// One step of a suite report.
#[derive(Debug, Clone)]
pub struct SuiteStepReport {
    /// 1-based step number.
    pub step: u32,
    /// Step name, else its workload id.
    pub title: String,
    /// Workload id (definition step, else the run row, else the summary record, else "?").
    pub workload: String,
    /// Resolved outcome; None only when it comes from the run row status (no summary record and no classification
    /// possible).
    pub outcome: Option<suite::StepOutcome>,
    /// Display text: `suite::outcome_text(outcome)` when Some, else the run row status / "unfinished".
    pub outcome_text: String,
    /// The stored run of this step, if any. Full (`gather_run`) when gathered with runs, else light (detail and
    /// summary only).
    pub run: Option<RunReport>,
    /// Hottest temperature of that run.
    pub max_temp: Option<store::MaxTemp>,
    /// Score of that run (`RunRow.score`); None when the step has no stored run.
    pub score: Option<store::score::RunScore>,
}

/// Loads a suite and its steps. Only a missing suite or a failing store read is fatal; an unreadable definition or
/// summary leaves `def` / `summary` None. `with_runs` loads each step run fully (`gather_run`) for the run sections.
pub fn gather_suite(store: &store::Store, id: i64, with_runs: bool) -> Result<SuiteReport, store::StoreError> {
    let suite = store.get_suite(id)?;
    let def = suite::SuiteDef::from_json(&suite.definition_json, &format!("<suite {id}>")).ok();
    let summary = suite.summary_json.as_deref().and_then(|j| serde_json::from_str::<suite::SuiteSummary>(j).ok());
    let runs = store.suite_runs(id)?;
    let n = [
        suite.planned_steps,
        runs.iter().map(|(s, _)| *s).max().unwrap_or(0),
        summary.as_ref().and_then(|s| s.steps.iter().map(|r| r.step).max()).unwrap_or(0),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let mut steps = Vec::new();
    for k in 1..=n {
        let rec = summary.as_ref().and_then(|s| s.steps.iter().find(|r| r.step == k));
        let def_step = def.as_ref().and_then(|d| d.steps.get(k as usize - 1));
        // The run the summary names, else the newest stored run of this step (a retried step keeps the newest).
        let row = rec
            .and_then(|r| r.run_id)
            .and_then(|rid| runs.iter().find(|(_, row)| row.id == rid))
            .or_else(|| runs.iter().rev().find(|(s, _)| *s == k))
            .map(|(_, row)| row);
        let run = match row {
            Some(row) if with_runs => Some(gather_run(store, row.id)?),
            Some(row) => Some(RunReport {
                detail: store.get_run(row.id)?,
                summary: store.summary(row.id)?,
                points: None,
                core_map: None,
                link: None,
                roles: None,
                role_points: None,
                thermal: None,
                frame_times: None,
                frame_times_unavailable: false,
                results: Vec::new(),
                idle_failures: store.idle_failures(row.id).unwrap_or(None),
            }),
            None => None,
        };
        let max_temp = row.and_then(|row| store.max_temperature(row.id).ok().flatten());
        let workload = def_step
            .map(|d| d.workload.clone())
            .or_else(|| row.map(|r| r.workload_id.clone()))
            .or_else(|| rec.map(|r| r.workload.clone()))
            .unwrap_or_else(|| "?".to_string());
        let title = def_step.and_then(|d| d.name.clone()).filter(|n| !n.trim().is_empty()).unwrap_or_else(|| workload.clone());
        let run_summary = run.as_ref().and_then(|r| r.summary.as_ref());
        let (outcome, outcome_text) = if let Some(rec) = rec {
            (Some(rec.outcome.clone()), suite::outcome_text(&rec.outcome))
        } else if let (Some(ds), Some(rs)) = (def_step, run_summary) {
            let o = suite::classify(ds, rs);
            let t = suite::outcome_text(&o);
            (Some(o), t)
        } else if let Some(row) = row {
            (None, row.status.clone().unwrap_or_else(|| "unfinished".to_string()))
        } else {
            (Some(suite::StepOutcome::NotRun), suite::outcome_text(&suite::StepOutcome::NotRun))
        };
        let score = row.map(|r| r.score.clone());
        steps.push(SuiteStepReport { step: k, title, workload, outcome, outcome_text, run, max_temp, score });
    }
    let inputs: Vec<store::score::SuiteStep<'_>> = steps
        .iter()
        .map(|s| store::score::SuiteStep {
            name: &s.title,
            workload_id: &s.workload,
            skipped: matches!(s.outcome, Some(suite::StepOutcome::Skipped(_))),
            score: s.score.as_ref(),
        })
        .collect();
    let composite = store::score::suite_composite(&inputs);
    Ok(SuiteReport { suite, def, summary, steps, with_runs, composite })
}

fn render(title: &str, blocks: &[doc::Block], fmt: Format) -> String {
    match fmt {
        Format::Markdown => doc::to_markdown(blocks),
        Format::Html => doc::to_html(title, blocks),
    }
}

/// Renders a single-run report.
pub fn render_run(r: &RunReport, fmt: Format, meta: &Meta) -> String {
    let (title, blocks) = run::run_blocks(r, meta);
    render(&title, &blocks, fmt)
}

/// Renders a suite report.
pub fn render_suite(r: &SuiteReport, fmt: Format, meta: &Meta) -> String {
    let (title, blocks) = suite_doc::suite_blocks(r, meta);
    render(&title, &blocks, fmt)
}

/// Renders a comparison. `reg`: `Some(Ok)` adds the regression section, `Some(Err(msg))` a warning in its place,
/// `None` omits it.
pub fn render_compare(
    c: &store::compare::CompareReport,
    reg: Option<Result<&store::RegressionReport, &str>>,
    fmt: Format,
    meta: &Meta,
) -> String {
    let (title, blocks) = compare::compare_blocks(c, reg.map(compare::RegSection::Stress), meta);
    render(&title, &blocks, fmt)
}

/// Renders a benchmark comparison. `reg`: `Some(Ok)` adds the per-headline regression section, `Some(Err(msg))` a
/// warning in its place, `None` omits it.
pub fn render_bench_compare(
    c: &store::compare::CompareReport,
    reg: Option<Result<&store::BenchRegressionReport, &str>>,
    fmt: Format,
    meta: &Meta,
) -> String {
    let (title, blocks) = compare::compare_blocks(c, reg.map(compare::RegSection::Bench), meta);
    render(&title, &blocks, fmt)
}

/// `%LOCALAPPDATA%\Stressbench\reports`, else `./reports`.
pub fn default_reports_dir() -> PathBuf {
    match std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        Some(base) => PathBuf::from(base).join("Stressbench").join("reports"),
        None => PathBuf::from("reports"),
    }
}

/// File stem of a run report: `run-<id>-<file_ts>`.
pub fn run_stem(id: RunId, meta: &Meta) -> String {
    format!("run-{id}-{}", meta.file_ts)
}

/// File stem of a suite report: `suite-<id>-<file_ts>`.
pub fn suite_stem(id: i64, meta: &Meta) -> String {
    format!("suite-{id}-{}", meta.file_ts)
}

/// File stem of a comparison report: `compare-<workload>-<file_ts>`, the workload id sanitised for file names.
pub fn compare_stem(workload_id: &str, meta: &Meta) -> String {
    let w: String =
        workload_id.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' }).collect();
    format!("compare-{w}-{}", meta.file_ts)
}

/// Writes `dir/<stem>.<ext>` (creating `dir`), never overwriting: an existing file makes it try `<stem>-2`, `-3`, ...
pub fn write_report(dir: &Path, stem: &str, fmt: Format, content: &str) -> io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let ext = fmt.extension();
    let mut last = io::Error::from(io::ErrorKind::AlreadyExists);
    for n in 1..=1000 {
        let name = if n == 1 { format!("{stem}.{ext}") } else { format!("{stem}-{n}.{ext}") };
        let path = dir.join(name);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                f.write_all(content.as_bytes())?;
                return Ok(path);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = e,
            Err(e) => return Err(e),
        }
    }
    Err(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use analysis::{group_by_label, sample_stats, welch};
    use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
    use store::compare::{CompareReport, GroupReport};
    use workload_api::{Descriptor, Mode, Requirements, WorkloadClass};

    fn meta() -> Meta {
        Meta { generated_at: "2026-01-02T03:04:05+00:00".into(), file_ts: "20260102-030405".into(), version: "9.9.9".into() }
    }

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("sb-reportgen-{}", uuid::Uuid::new_v4()))
    }

    fn compare_report(mixed: Option<String>) -> CompareReport {
        let rows: Vec<(i64, Option<String>, Vec<f64>)> = vec![
            (1, Some("base<x>".into()), vec![100.0, 101.0, 99.0]),
            (2, Some("fast".into()), vec![110.0, 111.0, 109.0]),
        ];
        let groups: Vec<GroupReport> = group_by_label(&rows)
            .into_iter()
            .enumerate()
            .map(|(i, g)| GroupReport {
                run_means: Vec::new(),
                errors: 0,
                vs_baseline: if i == 0 { None } else { welch(&sample_stats(&rows[0].2).unwrap(), &g.stats.unwrap()) },
                group: g,
                score: Some(10_000.0 + i as f64 * 500.0),
                score_caveats: Vec::new(),
                ops_unit: "FLOP".into(),
                headlines: Vec::new(),
                power: Vec::new(),
            })
            .collect();
        CompareReport {
            workload_id: "w/x".into(),
            baseline: 0,
            groups,
            notes: Vec::new(),
            mixed,
            thermal: Vec::new(),
            ops_unit: "FLOP".into(),
        }
    }

    fn scored_at(v: f64) -> store::score::RunScore {
        store::score::RunScore::Scored { score: v, repeat_scores: vec![v; 3], ci95_half: None, caveats: Vec::new() }
    }

    fn point(repeat: u32, ops: f64, mhz: Option<f64>) -> store::RepeatPoint {
        let clock = match mhz {
            Some(m) => Ok(store::ClockStats { mean_mhz: m, min_mhz: m, max_mhz: m, samples: 5 }),
            None => Err(store::NoClockReason::NoClockChannel),
        };
        store::RepeatPoint { repeat, ops_per_sec: ops, clock, ops_per_mhz: mhz.map(|m| ops / m) }
    }

    fn regression_report() -> store::RegressionReport {
        let run = |id: i64, label: &str, ops: [f64; 3], mhz: Option<f64>| store::RunPoints {
            run_id: id,
            label: Some(label.into()),
            repeats: ops.iter().enumerate().map(|(i, o)| point(i as u32, *o, mhz)).collect(),
        };
        let input = store::RegressionInput {
            workload_id: "w".into(),
            labels: Vec::new(),
            runs: vec![
                run(1, "a", [100.0, 101.0, 99.0], Some(4000.0)),
                run(2, "b", [90.0, 91.0, 89.0], Some(4000.0)),
                run(3, "c", [80.0, 81.0, 79.0], None),
            ],
            notes: Vec::new(),
            mixed: None,
            ops_unit: "FLOP".into(),
            run_units: (1..=3).map(|id| (id, Some("FLOP".to_string()))).collect(),
            run_scores: vec![(1, scored_at(10_000.0)), (2, scored_at(9_000.0)), (3, scored_at(8_000.0))],
        };
        input.report(&analysis::RegressionParams::default())
    }

    #[test]
    fn caveated_group_is_starred_with_one_legend() {
        let mut c = compare_report(None);
        c.groups[1].score_caveats = vec!["errors".into(), "custom settings".into()];
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, None, fmt, &meta());
            assert!(out.contains("10,500 *"), "{out}");
            assert_eq!(out.matches(store::score::CAVEAT_LEGEND).count(), 1, "{out}");
            assert!(out.contains("fast: scored with caveats: errors, custom settings"), "{out}");
        }
        // Markdown: the legend is its own paragraph and its leading star is escaped so it is no list marker.
        let md = render_compare(&c, None, Format::Markdown, &meta());
        assert!(md.contains(&format!("\n\n\\{}\n", store::score::CAVEAT_LEGEND)), "{md}");
        assert!(!md.contains("\n\n* after"), "{md}");
    }

    #[test]
    fn the_markdown_compare_note_escapes_its_star_and_angle_bracket() {
        let md = render_compare(&compare_report(None), None, Format::Markdown, &meta());
        assert!(md.contains("\n\\* in vs baseline = significant (p\\<0.05). CIs are optimistic"), "{md}");
        let html = render_compare(&compare_report(None), None, Format::Html, &meta());
        assert!(html.contains("* in vs baseline = significant (p&lt;0.05)."), "{html}");
    }

    #[test]
    fn caveated_regression_config_is_listed_with_one_legend() {
        let c = compare_report(None);
        let mut reg = regression_report();
        reg.config_score_caveats[1] = vec!["incomplete".into()];
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, Some(Ok(&reg)), fmt, &meta());
            assert_eq!(out.matches(store::score::CAVEAT_LEGEND).count(), 1, "{out}");
            assert!(out.contains("b: scored with caveats: incomplete"), "{out}");
        }
    }

    #[test]
    fn mixed_units_get_a_neutral_bar_title() {
        let mut c = compare_report(None);
        let out = render_compare(&c, None, Format::Html, &meta());
        assert!(out.contains("Mean throughput (FLOP/s, 95% CI)"), "{out}");
        c.ops_unit = store::compare::MIXED_UNITS.into();
        c.groups[1].ops_unit = "IOP".into();
        let out = render_compare(&c, None, Format::Html, &meta());
        assert!(out.contains("Mean throughput (units differ between groups, 95% CI)"), "{out}");
    }

    #[test]
    fn compare_has_title_label_columns_baseline_and_footer() {
        let c = compare_report(None);
        let reg = regression_report();
        assert!(reg.progression.peak_before_regression.is_some());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, Some(Ok(&reg)), fmt, &meta());
            assert!(out.contains("Stressbench comparison — w/x"), "{out}");
            assert!(out.contains("vs baseline") && out.contains("baseline"), "{out}");
            for col in store::COLUMNS {
                assert!(out.contains(col), "missing {col}");
            }
            assert!(out.contains("a (peak)"), "{out}");
            assert!(out.contains("(peak) = peak before the first regression"), "{out}");
            assert!(out.contains("Generated by Stressbench 9.9.9 at 2026-01-02T03:04:05+00:00"));
            assert!(out.contains("Peak before regression (clock-normalised)"));
            assert!(out.contains("run 3: no reference clock in 3/3 repeats"), "{out}");
            // Scores and human units: the score column, the scale sentence once, no raw exponent.
            for col in store::compare::GROUP_COLUMNS {
                assert!(out.contains(col), "missing {col}");
            }
            assert!(out.contains("10,500") && out.contains("100 FLOP/s"), "{out}");
            assert_eq!(out.matches(&store::score::reference_note()).count(), 1, "{out}");
            assert!(!out.contains("e2"), "{out}");
        }
        let html = render_compare(&c, None, Format::Html, &meta());
        assert!(!html.contains(store::score::CAVEAT_LEGEND));
        assert!(html.contains("base&lt;x&gt;") && !html.contains("base<x>"));
        assert!(!html.contains("clock-normalised"));
        assert!(html.contains("<svg"));
    }

    #[test]
    fn regression_without_peak_has_no_peak_legend() {
        let c = compare_report(None);
        let mut reg = regression_report();
        reg.progression.peak_before_regression = None;
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, Some(Ok(&reg)), fmt, &meta());
            assert!(out.contains("Peak before regression (clock-normalised)"), "{out}");
            assert!(!out.contains("(peak)"), "{out}");
        }
    }

    #[test]
    fn a_benchmark_group_without_an_overall_score_explains_the_caveats_of_its_headlines() {
        use store::compare::HeadlineReport;
        let mut c = compare_report(None);
        c.workload_id = "bench.gpu".into();
        // A part is not supported, so no group has an overall score; the second group's Compute score has a caveat.
        for (i, g) in c.groups.iter_mut().enumerate() {
            g.score = None;
            g.headlines = vec![HeadlineReport {
                key: "compute".into(),
                name: "Compute".into(),
                in_overall: true,
                score: Some(10_000.0),
                caveats: if i == 1 { vec!["errors".into()] } else { Vec::new() },
                not_supported: false,
                vs_baseline: None,
            }];
        }
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, None, fmt, &meta());
            assert!(out.contains(store::score::CAVEAT_LEGEND), "{out}");
            assert_eq!(out.matches("scored with caveats: errors").count(), 1, "{out}");
            assert!(out.contains("fast: scored with caveats: errors"), "{out}");
            assert!(!out.contains("base&lt;x&gt;: scored with caveats") && !out.contains("base<x>: scored with caveats"), "{out}");
            // A workload that is not a benchmark prints what it printed before: the overall caveats of its groups.
            let mut plain = compare_report(None);
            plain.groups[1].score_caveats = vec!["unfinished".into()];
            let out = render_compare(&plain, None, fmt, &meta());
            assert_eq!(out.matches("scored with caveats:").count(), 1, "{out}");
            assert!(out.contains("fast: scored with caveats: unfinished"), "{out}");
        }
    }

    #[test]
    fn a_benchmark_comparison_page_has_the_headline_table_and_a_per_headline_regression_section() {
        use store::compare::HeadlineReport;
        let mut c = compare_report(None);
        c.workload_id = "bench.gpu".into();
        for (i, g) in c.groups.iter_mut().enumerate() {
            let score = 10_000.0 + i as f64 * 1_000.0;
            g.headlines = vec![
                HeadlineReport {
                    key: "compute".into(),
                    name: "Compute".into(),
                    in_overall: true,
                    score: Some(score),
                    caveats: Vec::new(),
                    not_supported: false,
                    vs_baseline: None,
                },
                HeadlineReport {
                    key: "ray".into(),
                    name: "Ray tracing".into(),
                    in_overall: true,
                    score: None,
                    caveats: Vec::new(),
                    not_supported: true,
                    vs_baseline: None,
                },
                HeadlineReport {
                    key: "vram".into(),
                    name: "VRAM".into(),
                    in_overall: false,
                    score: Some(score * 3.0),
                    caveats: Vec::new(),
                    not_supported: false,
                    vs_baseline: None,
                },
            ];
        }
        let reg = regression_report();
        let bench_reg = bench_regression_report();
        const HEADING: &str = "Peak before regression (headline scores)";
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_bench_compare(&c, None, fmt, &meta());
            assert!(out.contains("Headline scores") && out.contains("Ray tracing") && out.contains("not supported"), "{out}");
            assert!(out.contains("11,000"), "{out}");
            // The headline outside the overall score says so in the headline table, next to the group table's Score.
            assert!(out.contains("VRAM (not in the overall score)") && out.contains("33,000"), "{out}");
            let plain = render_compare(&compare_report(None), Some(Ok(&reg)), fmt, &meta());
            assert!(!plain.contains("Headline scores"), "{plain}");
            assert!(plain.contains("Peak before regression (clock-normalised)"), "{plain}");
            // Without a benchmark section, or with a stress one, a benchmark page has no regression heading.
            assert!(!out.contains("Peak before regression"), "{out}");
            let stress = render_compare(&c, Some(Ok(&reg)), fmt, &meta());
            assert!(!stress.contains("Peak before regression"), "{stress}");
            // The summed throughput of different units is not charted for a benchmark.
            // (The Markdown page has no chart, so only the HTML page is checked.)
            if fmt == Format::Html {
                assert!(plain.contains("Mean throughput") && !out.contains("Mean throughput"), "{out}");
            }
            // The per-headline section: the words and rules of `regress`, one table per headline, no overall score.
            let out = render_bench_compare(&c, Some(Ok(&bench_reg)), fmt, &meta());
            assert_eq!(out.matches(HEADING).count(), 1, "{out}");
            let tail = &out[out.find(HEADING).unwrap()..];
            for name in ["Compute", "Raster", "Ray tracing", "VRAM", "3D mixed"] {
                assert!(tail.contains(name), "{name} missing: {tail}");
            }
            assert!(tail.contains("regression") && tail.contains("skipped (not supported)"), "{tail}");
            assert!(tail.contains(" *"), "{tail}");
            assert!(tail.contains("(peak) = peak before the first regression"), "{tail}");
            assert!(!out.contains("clock tolerance"), "{out}");
            let tables = match fmt {
                Format::Markdown => tail.matches("| Config |").count(),
                Format::Html => tail.matches("<table").count(),
            };
            assert_eq!(tables, 5, "{tail}");
            // The regression section has no overall score or verdict, and no "not in the overall score" label either.
            assert!(!tail.to_lowercase().contains("overall"), "{tail}");
            // A benchmark section still adds nothing to the page above it.
            let head = &out[..out.find(HEADING).unwrap()];
            assert!(head.contains("11,000") && !head.contains("clock tolerance"), "{head}");
            let out = render_bench_compare(&c, Some(Err("boom")), fmt, &meta());
            assert!(out.contains(HEADING) && out.contains("boom"), "{out}");
            // A stress comparison gets no benchmark section.
            let out = render_bench_compare(&compare_report(None), Some(Ok(&bench_reg)), fmt, &meta());
            assert!(!out.contains("Peak before regression"), "{out}");
        }
    }

    /// A `bench.gpu` regression of two labels: Compute falls by 10 %, Raster holds (the second label's score has a
    /// caveat) and Ray tracing is not supported by the second label.
    fn bench_regression_report() -> store::BenchRegressionReport {
        use store::score::{Caveat, Headline, NotScored, RunScore};
        let scored = |v: f64, caveats: Vec<Caveat>| RunScore::Scored {
            score: v,
            repeat_scores: vec![v - 5.0, v, v + 5.0],
            ci95_half: None,
            caveats,
        };
        let h = |key: &str, name: &str, score| Headline {
            key: key.into(),
            name: name.into(),
            in_overall: !matches!(key, "vram" | "mixed"),
            score,
        };
        let run = |id: i64, label: &str, second: bool| store::BenchRun {
            run_id: id,
            label: Some(label.into()),
            headlines: vec![
                h("compute", "Compute", scored(if second { 9_000.0 } else { 10_000.0 }, Vec::new())),
                h("raster", "Raster", scored(20_000.0, if second { vec![Caveat::Errors] } else { Vec::new() })),
                h(
                    "ray",
                    "Ray tracing",
                    if second {
                        RunScore::NotScored(NotScored::NotSupported { parts: vec![] })
                    } else {
                        scored(500.0, Vec::new())
                    },
                ),
                h("vram", "VRAM", scored(30_000.0, Vec::new())),
                h("mixed", "3D mixed", scored(40_000.0, Vec::new())),
            ],
        };
        store::BenchRegressionInput {
            workload_id: "bench.gpu".into(),
            labels: Vec::new(),
            runs: vec![run(1, "base<x>", false), run(2, "fast", true)],
            notes: Vec::new(),
            mixed: None,
        }
        .report(&analysis::RegressionParams::default())
    }

    #[test]
    fn a_benchmark_section_prints_a_mixed_warning() {
        let mut c = compare_report(None);
        c.workload_id = "bench.gpu".into();
        c.groups[0].headlines = vec![store::compare::HeadlineReport {
            key: "compute".into(),
            name: "Compute".into(),
            in_overall: true,
            score: Some(1.0),
            caveats: Vec::new(),
            not_supported: false,
            vs_baseline: None,
        }];
        let mut r = bench_regression_report();
        r.mixed = Some("configs differ".into());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_bench_compare(&c, Some(Ok(&r)), fmt, &meta());
            assert!(out.contains("configs differ") && out.contains("Warning:"), "{out}");
        }
    }

    #[test]
    fn regression_notes_are_listed_once_next_to_the_compare_notes() {
        use store::compare::CompareNote;
        let note = |l: &str| CompareNote::NoRunsForLabel(l.into());
        let mut c = compare_report(None);
        c.notes = vec![note("both")];
        let mut reg = regression_report();
        reg.notes = vec![note("both"), note("only-regression")];
        let mut bench_c = compare_report(None);
        bench_c.workload_id = "bench.gpu".into();
        bench_c.notes = vec![note("both")];
        bench_c.groups[0].headlines = vec![store::compare::HeadlineReport {
            key: "compute".into(),
            name: "Compute".into(),
            in_overall: true,
            score: Some(1.0),
            caveats: Vec::new(),
            not_supported: false,
            vs_baseline: None,
        }];
        let mut bench_reg = bench_regression_report();
        bench_reg.notes = vec![note("both"), note("only-regression")];
        for fmt in [Format::Markdown, Format::Html] {
            let outs = [
                render_compare(&c, Some(Ok(&reg)), fmt, &meta()),
                render_bench_compare(&bench_c, Some(Ok(&bench_reg)), fmt, &meta()),
            ];
            for out in outs {
                assert_eq!(out.matches("no runs for label both").count(), 1, "{out}");
                assert_eq!(out.matches("no runs for label only-regression").count(), 1, "{out}");
                // The regression's own note comes after the regression heading.
                assert!(out.find("only-regression") > out.find("Peak before regression"), "{out}");
            }
            // Without a regression section the page shows the compare notes only.
            let out = render_compare(&c, None, fmt, &meta());
            assert!(out.contains("no runs for label both") && !out.contains("only-regression"), "{out}");
        }
    }

    #[test]
    fn compare_thermal_section_only_with_rows() {
        use analysis::thermal::{BaselineKind, ThermalFit};
        let mut c = compare_report(None);
        for fmt in [Format::Markdown, Format::Html] {
            assert!(!render_compare(&c, None, fmt, &meta()).contains("Thermal"));
        }
        let fit = ThermalFit {
            baseline_kind: BaselineKind::Idle,
            baseline_temp_c: 40.0,
            baseline_power_w: Some(20.0),
            load_s: 600.0,
            peak_temp_c: 81.0,
            steady_window_s: 120.0,
            steady_temp_c: 80.0,
            steady_power_w: Some(120.0),
            rise_c: 40.0,
            slope_c_per_min: Some(0.0),
            steady: true,
            time_to_steady_s: Some(200.0),
            c_per_w: Some(0.4),
            cooldown: None,
            ambient_c: None,
            over_ambient_c: None,
        };
        let subject = store::ThermalSubject {
            label: "CPU package".into(),
            temp_channel: "t".into(),
            power_channel: None,
            fit,
        };
        c.thermal.push(store::compare::ThermalRow { group: 1, run_id: 2, subject, vs_baseline_pct: Some(12.5) });
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, None, fmt, &meta());
            assert!(out.contains("Thermal") && out.contains("°C/W") && out.contains("CPU package"), "{out}");
        }
    }

    #[test]
    fn compare_power_section_only_with_power_lines() {
        use store::{PowerSubject, RunPower};
        let mut c = compare_report(None);
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, None, fmt, &meta());
            assert!(!out.contains("Power") && !out.contains("CPU package"), "{out}");
        }
        let reading = |w: f64| {
            vec![RunPower { subject: PowerSubject::CpuPackage, channel: Some("amd.package_power".into()), watts: Ok(w) }]
        };
        store::compare::attach_power(&mut c, &[(1, reading(100.0)), (2, reading(90.0))].into());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, None, fmt, &meta());
            assert!(out.contains("Power") && out.contains("CPU package") && out.contains("90.0 W"), "{out}");
            assert!(out.contains("-10.00%"), "{out}");
            assert_eq!(out.matches(store::compare::POWER_NOTE).count(), 1, "{out}");
        }
        // A benchmark without a headline table has no table that carries its power: no orphan note either.
        c.workload_id = "bench.cpu".into();
        store::compare::attach_power(&mut c, &[(1, reading(100.0)), (2, reading(90.0))].into());
        assert!(c.groups[0].power.len() == 1 && store::compare::headline_table(&c).is_none());
        let out = render_compare(&c, None, Format::Markdown, &meta());
        assert!(!out.contains(store::compare::POWER_NOTE), "{out}");
    }

    #[test]
    fn compare_regression_error_and_mixed_warning() {
        let c = compare_report(Some("runs have differing configurations".into()));
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, Some(Err("not enough runs")), fmt, &meta());
            assert!(out.contains("not enough runs"), "{out}");
            assert!(out.contains("runs have differing configurations"));
            assert!(out.contains("Warning:"));
        }
    }

    fn descriptor() -> Descriptor {
        Descriptor {
            id: "t.x".into(),
            version: "1".into(),
            class: WorkloadClass::Cpu,
            name: "x".into(),
            description: "x".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "op".into(),
            requirements: Requirements::default(),
            contract_version: 1,
        }
    }

    fn started(label: &str, system: engine::SystemInfo) -> RunEvent {
        let mut spec = RunSpec::new("t.x", Mode::Bench);
        spec.label = Some(label.into());
        RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor(),
            resolved_params: serde_json::json!({"size": 4}),
            threads: 1,
            channels: Vec::new(),
            system,
            affinity: Vec::new(),
            cycle: Vec::new(),
        }
    }

    fn repeat(i: u32, ops_per_sec: f64) -> RepeatSummary {
        RepeatSummary { repeat: i, wall_ns: 10, busy_ns: 9, ops: 5, bytes: 6, ops_per_sec, iterations: 2, errors: 0, parts: Vec::new(), skipped_parts: Vec::new() }
    }

    fn seeded_store() -> store::Store {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut sys = engine::SystemInfo::default();
        sys.cpu.brand = "Test CPU <9000>".into();
        sys.memory_total_bytes = 16 << 30;
        sys.firmware.bios_vendor = Some("ACME".into());
        let mut rec = store.recorder();
        rec.record(&started("lbl", sys)).unwrap();
        let reps = vec![repeat(0, 100.0), repeat(1, 110.0)];
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 20,
            iterations: 2,
            errors: 0,
            repeats: reps,
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        store
    }

    #[test]
    fn run_report_end_to_end_from_a_temp_store() {
        let store = seeded_store();
        let r = gather_run(&store, 1).unwrap();
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Stressbench run #1 — t.x"), "{out}");
            assert!(out.contains("lbl"));
            assert!(out.contains("Generated by Stressbench 9.9.9"));
            assert!(out.contains("Throughput per repeat (op/s)") || fmt == Format::Markdown);
            assert!(out.contains("Not scored: no reference value for t.x v1 yet"), "{out}");
            assert!(!out.contains("Scores are relative to the reference system"), "{out}");
            // The random run UUID is rendered and may contain "e2": check the rest of the report only.
            assert!(out.contains("105 op/s") && !out.replace(&r.detail.row.uuid, "").contains("e2"), "{out}");
            assert!(out.contains("16.0 GiB") && out.contains("ACME"), "{out}");
            assert!(out.contains("size"), "{out}");
        }
        let html = render_run(&r, Format::Html, &meta());
        assert!(html.contains("Test CPU &lt;9000&gt;") && !html.contains("<9000>"));
        assert!(gather_run(&store, 99).is_err());
    }

    /// A finished gpu.raster run of `iterations` iterations in total, with no frame-time histogram recorded.
    fn scene_store(iterations: u64) -> store::Store {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut d = descriptor();
        d.id = "gpu.raster".into();
        d.class = WorkloadClass::Gpu;
        let mut rec = store.recorder();
        rec.record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("gpu.raster", Mode::Bench),
            descriptor: d,
            resolved_params: serde_json::json!({}),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .unwrap();
        let mut rep = repeat(0, 100.0);
        rep.iterations = iterations;
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 20,
            iterations,
            errors: 0,
            repeats: vec![rep],
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        store
    }

    #[test]
    fn frame_times_not_available_only_for_a_scene_run_that_iterated() {
        let none = gather_run(&scene_store(0), 1).unwrap();
        assert!(none.frame_times.is_none() && !none.frame_times_unavailable);
        let md = render_run(&none, Format::Markdown, &meta());
        assert!(!md.contains("Frame times"), "{md}");
        let ran = gather_run(&scene_store(4), 1).unwrap();
        assert!(ran.frame_times.is_none() && ran.frame_times_unavailable);
        let md = render_run(&ran, Format::Markdown, &meta());
        assert!(md.contains("Frame times") && md.contains(store::FRAME_TIMES_UNAVAILABLE), "{md}");
    }

    /// A finished bench.memory run whose repeats list every part at the reference throughput except `skip`, which the
    /// hardware could not run (listed, not measured).
    fn bench_store(skip: &[&str], errors: u64) -> store::Store {
        bench_store_of("bench.memory", skip, errors)
    }

    /// Like `bench_store` for any of the four benchmarks.
    fn bench_store_of(id: &str, skip: &[&str], errors: u64) -> store::Store {
        use engine::PartSummary;
        let def = analysis::bench::bench_def(id).unwrap();
        let mut store = store::Store::open_in_memory().unwrap();
        let mut d = descriptor();
        d.id = id.into();
        d.version = "1.0.0".into();
        d.ops_unit = "mixed".into();
        d.class = WorkloadClass::Memory;
        let mut spec = RunSpec::new(id, Mode::Bench);
        spec.label = Some("lbl".into());
        let mut rec = store.recorder();
        rec.record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: d,
            resolved_params: serde_json::json!({}),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .unwrap();
        let reps: Vec<RepeatSummary> = (0..3)
            .map(|i| {
                let parts: Vec<PartSummary> = def
                    .parts
                    .iter()
                    .filter(|p| !skip.contains(&p.key))
                    .map(|p| {
                        let (id, version, variant) = p.reference;
                        let ops = analysis::score::reference_variant(id, version, variant).unwrap().ops_per_sec;
                        PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec: ops }
                    })
                    .collect();
                let mut r = repeat(i, parts.iter().map(|p| p.ops_per_sec).sum());
                r.errors = errors;
                r.parts = parts;
                r.skipped_parts = skip.iter().map(|k| k.to_string()).collect();
                r
            })
            .collect();
        rec.record(&RunEvent::Finished(RunSummary {
            status: if errors > 0 { RunStatus::CompletedWithErrors } else { RunStatus::Completed },
            wall_ns: 20,
            iterations: 6,
            errors: errors * 3,
            repeats: reps,
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        store
    }

    #[test]
    fn a_benchmark_run_page_has_headlines_and_parts_but_no_summed_throughput() {
        for fmt in [Format::Markdown, Format::Html] {
            let r = gather_run(&bench_store(&[], 0), 1).unwrap();
            let out = render_run(&r, fmt, &meta());
            // The headline table, the parts table, the status and the scale note (once).
            assert!(out.contains("Headline scores") && out.contains("Bandwidth") && out.contains("Latency"), "{out}");
            assert!(out.contains("Parts") && out.contains("completed") && out.contains("iterations"), "{out}");
            assert_eq!(out.matches(&store::score::reference_note()).count(), 1, "{out}");
            // Nothing built from the summed ops/s of different units.
            let absent = ["Throughput per repeat", "stddev", "CV", "95% CI", "mean", "ops/MHz", "clock MHz"];
            for text in absent.into_iter().chain(["Mean throughput"]) {
                assert!(!out.contains(text), "`{text}` in {out}");
            }
            assert!(!out.contains(">ops<") && !out.contains("| ops |"), "{out}");
            assert!(!out.contains(store::score::BENCH_NOT_SUPPORTED), "{out}");
        }
    }

    #[test]
    fn a_benchmark_run_with_a_part_skipped_still_gets_the_scale_note_for_its_scored_headlines() {
        // No overall score (a part is not supported), but the Bandwidth headline is a number.
        let r = gather_run(&bench_store(&["latency"], 0), 1).unwrap();
        let out = render_run(&r, Format::Markdown, &meta());
        assert!(r.detail.row.score.value().is_none() && r.detail.row.headlines[0].score.value().is_some());
        assert_eq!(out.matches(&store::score::reference_note()).count(), 1, "{out}");
        assert!(!out.contains(store::score::BENCH_NOT_SUPPORTED), "{out}");
    }

    /// The Markdown run page of `store`'s run 1.
    fn run_page(store: &store::Store) -> String {
        render_run(&gather_run(store, 1).unwrap(), Format::Markdown, &meta())
    }

    #[test]
    fn a_benchmark_no_part_of_which_runs_says_so_in_one_line() {
        let all: Vec<&str> = analysis::bench::bench_def("bench.memory").unwrap().parts.iter().map(|p| p.key).collect();
        let r = gather_run(&bench_store(&all, 0), 1).unwrap();
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert_eq!(out.matches(store::score::BENCH_NOT_SUPPORTED).count(), 1, "{out}");
            // The banner is the only statement: no score row, no repeat count, no scale note, no bars.
            for text in ["Score", "Not scored", "Overall"] {
                assert!(!out.contains(text), "`{text}` in {out}");
            }
            assert!(!out.contains(&store::score::reference_note()), "{out}");
            assert!(!out.contains("Throughput per repeat"), "{out}");
        }
        let out = render_run(&r, Format::Markdown, &meta());
        assert!(!out.contains("| n |"), "{out}");
        // The banner is the only statement: no parts table (four "not supported" rows would repeat it).
        assert!(!out.contains("| part |") && !out.contains("Parts"), "{out}");
        for part in ["Read", "Write", "Copy", "Latency"] {
            assert!(!out.contains(&format!("| {part} |")), "`{part}` row in {out}");
        }
        assert_eq!(out.matches("not supported").count(), 1, "{out}");
    }

    #[test]
    fn a_benchmark_with_every_headline_unsupported_but_a_part_that_ran_shows_its_parts() {
        // Both write parts of bench.storage are not supported: both headlines say so, the two read parts ran.
        let r = gather_run(&bench_store_of("bench.storage", &["seq_write", "rand_write"], 0), 1).unwrap();
        assert!(store::score::all_not_supported(&r.detail.row.headlines));
        assert!(r.detail.row.score.value().is_none());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(!out.contains(store::score::BENCH_NOT_SUPPORTED), "{out}");
            assert!(out.contains("Sequential read") && out.contains("Random read"), "{out}");
        }
        let out = render_run(&r, Format::Markdown, &meta());
        assert!(out.contains("| Sequential | not supported |\n| Random | not supported |\n"), "{out}");
        let parts = "| part | throughput | score |\n|---|---:|---:|\n\
            | Sequential read | 6.91 GiB/s | 10,000 |\n| Random read | 201 k IOPS | 10,000 |\n\
            | Sequential write | — | not supported |\n| Random write | — | not supported |\n";
        assert!(out.contains(parts), "{out}");
        assert!(out.contains("| Score | Not scored: Sequential write, Random write are not supported by this hardware |"), "{out}");
        assert!(!out.contains("Overall"), "{out}");
        // Every part of it unsupported: the one line.
        let all = ["seq_read", "rand_read", "seq_write", "rand_write"];
        let out = run_page(&bench_store_of("bench.storage", &all, 0));
        assert_eq!(out.matches(store::score::BENCH_NOT_SUPPORTED).count(), 1, "{out}");
        assert!(!out.contains("| Score |") && !out.contains("| n |"), "{out}");
    }

    #[test]
    fn a_benchmark_page_with_one_unsupported_headline_and_no_caveat_has_no_marks() {
        let out = run_page(&bench_store(&["latency"], 0));
        assert!(out.contains("| Bandwidth | 10,000 ±0.0% |\n| Latency | not supported |\n"), "{out}");
        // No caveat anywhere: no caveat note on a score, no caveat line, no legend, no overall score row.
        assert!(!out.contains("(errors)") && !out.contains("caveats") && !out.contains("Overall"), "{out}");
        assert!(!out.contains(store::score::CAVEAT_LEGEND) && !out.contains(" *"), "{out}");
        assert!(out.contains("| Score | Not scored: Latency is not supported by this hardware |"), "{out}");
    }

    #[test]
    fn a_benchmark_run_with_verify_errors_marks_its_headline_scores_and_says_why() {
        let store = bench_store(&[], 2);
        let out = run_page(&store);
        assert!(out.contains("| Bandwidth | 10,000 ±0.0% (errors) |\n| Latency | 10,000 ±0.0% (errors) |\n"), "{out}");
        assert!(out.contains("| Score | 10,000 ±0.0% (errors) |"), "{out}");
        assert!(out.contains("Scored with caveats: the run had errors"), "{out}");
        let html = render_run(&gather_run(&store, 1).unwrap(), Format::Html, &meta());
        assert!(html.matches("(errors)").count() >= 3 && html.contains("Scored with caveats"), "{html}");
    }

    #[test]
    fn a_benchmark_run_without_an_overall_score_still_lists_the_caveat_details_of_its_headlines_once() {
        // A part is not supported (no overall score) and the run had errors: the Bandwidth headline carries the caveat.
        let r = gather_run(&bench_store(&["latency"], 2), 1).unwrap();
        assert!(r.detail.row.score.value().is_none());
        assert!(!r.detail.row.headlines[0].score.caveats().is_empty());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert_eq!(out.matches("Scored with caveats: the run had errors").count(), 1, "{out}");
        }
    }

    #[test]
    fn run_report_flags_same_clock_drift() {
        let store = seeded_store();
        let mut r = gather_run(&store, 1).unwrap();
        r.detail.row.workload_id = "cpu.x".into();
        let ys = [100.0, 97.0, 96.0, 95.7, 95.6];
        let mut sum = r.summary.clone().unwrap();
        sum.repeats = ys.iter().enumerate().map(|(i, y)| repeat(i as u32, *y)).collect();
        r.summary = Some(sum);
        r.points = Some(store::RunPoints {
            run_id: 1,
            label: None,
            repeats: ys
                .iter()
                .enumerate()
                .map(|(i, y)| store::RepeatPoint {
                    repeat: i as u32,
                    ops_per_sec: *y,
                    clock: Ok(store::ClockStats { mean_mhz: 4500.0, min_mhz: 4500.0, max_mhz: 4500.0, samples: 5 }),
                    ops_per_mhz: Some(*y / 4500.0),
                })
                .collect(),
        });
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("at a steady effective clock") && out.contains("not explained by the clock"), "{out}");
            assert!(out.contains("Warning:"));
        }
    }

    #[test]
    fn run_report_shows_stressed_gpu_only_with_devices_json() {
        let store = seeded_store();
        let mut r = gather_run(&store, 1).unwrap();
        for fmt in [Format::Markdown, Format::Html] {
            assert!(!render_run(&r, fmt, &meta()).contains("Stressed GPU"));
        }
        r.detail.devices_json = Some(
            serde_json::json!({
                "telemetry": [{"provider": "nvml", "channel_prefix": "nvml.gpu1_", "name": "RTX", "pci_bus_id": "00000000:0A:00.0"}],
                "workload": {"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "0000:0a:00.0", "luid": null}
            })
            .to_string(),
        );
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Stressed GPU"), "{out}");
            assert!(out.contains("RTX · Vulkan device 0 · PCI 0000:0a:00.0 · telemetry nvml.gpu1 (matched by pci)"), "{out}");
        }
    }

    #[test]
    fn run_report_skips_nameless_gpu_and_plugin_only_workload_info() {
        let store = seeded_store();
        let mut r = gather_run(&store, 1).unwrap();
        for w in [
            serde_json::json!({"kind": "gpu", "name": ""}),
            serde_json::json!({"kind": "gpu"}),
            serde_json::json!({"plugin": {"name": "p", "version": "1"}}),
        ] {
            r.detail.devices_json = Some(serde_json::json!({"telemetry": [], "workload": w}).to_string());
            for fmt in [Format::Markdown, Format::Html] {
                assert!(!render_run(&r, fmt, &meta()).contains("Stressed GPU"));
            }
        }
    }

    #[test]
    fn run_report_shows_pcie_link_health_for_gpu_runs_only() {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut rec = store.recorder();
        let id = rec.record(&started("g", engine::SystemInfo::default())).unwrap().unwrap();
        let dev = serde_json::json!({
            "provider": "nvml", "channel_prefix": "nvml.gpu0_", "name": "RTX", "pci_bus_id": "00000000:01:00.0",
            "pcie": {"max_gen": 5, "max_width": 16, "device_max_gen": 5, "device_max_width": 16}
        });
        rec.record(&RunEvent::TelemetryDevices { t_ns: 0, devices: vec![serde_json::from_value(dev).unwrap()] }).unwrap();
        rec.record(&RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: serde_json::json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:01:00.0", "luid": null}),
        })
        .unwrap();
        let readings = |g: f64| -> Vec<_> {
            [("nvml.gpu0_pcie_gen", g), ("nvml.gpu0_pcie_width", 16.0)]
                .iter()
                .map(|(c, v)| serde_json::from_value(serde_json::json!({"channel": c, "value": v})).unwrap())
                .collect()
        };
        rec.record(&RunEvent::Telemetry { t_ns: 2, readings: readings(1.0) }).unwrap();
        rec.record(&RunEvent::Telemetry { t_ns: 3, readings: readings(3.0) }).unwrap();
        rec.finish().unwrap();
        let r = gather_run(&store, id).unwrap();
        let out = render_run(&r, Format::Markdown, &meta());
        assert!(out.contains("ran below the slot's capability"), "{out}");
        assert!(out.contains("Gen3 x16 under load"), "{out}");
        let cpu = gather_run(&seeded_store(), 1).unwrap();
        assert!(!render_run(&cpu, Format::Markdown, &meta()).contains("PCIe link"));
    }

    fn role_tp(role: &str, workload: &str, unit: &str, ops: &[f64]) -> store::RoleThroughput {
        store::RoleThroughput {
            role: role.into(),
            workload: workload.into(),
            first_worker: 0,
            workers: 2,
            ops_unit: unit.into(),
            repeats: ops
                .iter()
                .enumerate()
                .map(|(i, o)| store::RoleRepeat { repeat: i as u32, ops_per_sec: *o, ops: 10, iterations: 2 })
                .collect(),
        }
    }

    #[test]
    fn composite_run_report_has_role_table_and_no_clock_columns() {
        let store = seeded_store();
        let mut r = gather_run(&store, 1).unwrap();
        let cpu_out = render_run(&r, Format::Markdown, &meta());
        assert!(cpu_out.contains("clock MHz") && !cpu_out.contains("Per-role throughput"), "{cpu_out}");
        r.detail.row.workload_id = "sys.power".into();
        r.summary.as_mut().unwrap().repeats.push(repeat(2, 105.0));
        r.roles = Some(vec![
            role_tp("mem", "mem.stream", "B", &[2000.0, 2200.0, 2100.0]),
            role_tp("cpu", "cpu.fp64", "ops", &[50.0, 50.0, 50.0]),
        ]);
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Per-role throughput"), "{out}");
            assert!(out.contains("mem role (mem.stream): "), "{out}");
            assert!(out.contains("mem.stream") && out.contains("B/s") && out.contains("ops/s"), "{out}");
            assert!(!out.contains("clock MHz") && !out.contains("ops/MHz"), "{out}");
        }
        r.roles = None;
        assert!(!render_run(&r, Format::Markdown, &meta()).contains("Per-role throughput"));
    }

    #[test]
    fn role_table_formats_mean_and_cv() {
        let (head, rows) = role_table(&[role_tp("mem", "mem.stream", "B", &[100.0, 200.0]), role_tp("cpu", "cpu.fp64", "ops", &[5.0])]);
        assert_eq!(head, ["role", "workload", "unit", "workers", "mean", "CV"]);
        assert_eq!(rows[0][..4], ["mem", "mem.stream", "B/s", "2"]);
        assert_eq!(rows[0][4], "150 B/s");
        assert!(rows[0][5].ends_with('%'), "{:?}", rows[0]);
        assert_eq!(rows[1][5], "-");
    }

    /// Core 0 = LPs 0,1; core 1 = LPs 2,3.
    fn core_system() -> engine::SystemInfo {
        let core = |id: u32, a: u8| serde_json::json!({"id": id, "lps": [{"group": 0, "number": a}, {"group": 0, "number": a + 1}]});
        serde_json::from_value(serde_json::json!({"topology": {"cores": [core(0, 0), core(1, 2)]}})).unwrap()
    }

    /// A core-cycle run: core 0 for 0-300 ms, core 1 for 350-700 ms (core 1 runs 4 % below its requested clock).
    fn record_core_cycle(store: &mut store::Store, finish: bool) -> RunId {
        let mut ev = started("cc", core_system());
        if let RunEvent::Started { spec, descriptor, .. } = &mut ev {
            spec.workload_id = "cpu.t".into();
            descriptor.id = "cpu.t".into();
            spec.pinning = engine::Pinning::CoreCycle;
        }
        let mut rec = store.recorder();
        let id = rec.record(&ev).unwrap().unwrap();
        for k in 0..=7u64 {
            let readings: Vec<_> = [
                ("amd.core0_active_clock", 5000.0),
                ("amd.core0_req_clock", 5000.0),
                ("amd.core1_active_clock", 4800.0),
                ("amd.core1_req_clock", 5000.0),
            ]
            .iter()
            .map(|(c, v)| serde_json::from_value(serde_json::json!({"channel": c, "value": v})).unwrap())
            .collect();
            rec.record(&RunEvent::Telemetry { t_ns: k * 100_000_000, readings }).unwrap();
        }
        let it = |t_ms: u64, n: u8| {
            RunEvent::Iteration(engine::IterationRecord {
                repeat: 0,
                worker: 0,
                index: t_ms / 10,
                t_start_ns: t_ms * 1_000_000,
                duration_ns: 10_000_000,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: Some(engine::LogicalProcessor { group: 0, number: n }),
            })
        };
        for t in (0..300).step_by(10) {
            rec.record(&it(t, 0)).unwrap();
        }
        for t in (350..700).step_by(10) {
            rec.record(&it(t, 2)).unwrap();
        }
        if finish {
            rec.record(&RunEvent::Finished(RunSummary {
                status: RunStatus::Completed,
                wall_ns: 700_000_000,
                iterations: 65,
                errors: 0,
                repeats: vec![repeat(0, 100.0)],
                failure: None,
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: Vec::new(),
                abort: None,
                abandoned_workers: 0,
            }))
            .unwrap();
        }
        // Without a Finished event, finish() marks the run interrupted (cause RecorderClosed).
        rec.finish().unwrap();
        id
    }

    #[test]
    fn run_report_has_per_core_quality_section() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = record_core_cycle(&mut store, true);
        let r = gather_run(&store, id).unwrap();
        assert!(r.core_map.is_some());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Per-core quality"), "{out}");
            assert!(out.contains("stretched") && out.contains("clean"), "{out}");
            assert!(!out.contains("suspect core"), "{out}");
        }
        // no core map -> no section
        let mut r = r;
        r.core_map = None;
        assert!(!render_run(&r, Format::Markdown, &meta()).contains("Per-core quality"));
    }

    #[test]
    fn interrupted_core_cycle_report_names_the_suspect_core() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = record_core_cycle(&mut store, false);
        let r = gather_run(&store, id).unwrap();
        let m = r.core_map.as_ref().expect("core map");
        assert!(m.interrupted, "{:?}", r.detail.row.status);
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("suspect core 1: the run was interrupted while this core was loaded"), "{out}");
        }
    }

    #[test]
    fn gather_run_fills_the_failures_by_preceding_idle_of_a_scheduled_run() {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut ev = started("idle", engine::SystemInfo::default());
        if let RunEvent::Started { spec, .. } = &mut ev {
            spec.load_schedule = Some(engine::LoadSchedule { load_ms: 250, idle_ms: vec![2, 20] });
        }
        let mut rec = store.recorder();
        let id = rec.record(&ev).unwrap().unwrap();
        let it = |index: u64, t_ms: u64, idle: Option<f64>| {
            RunEvent::Iteration(engine::IterationRecord {
                repeat: 0,
                worker: 0,
                index,
                t_start_ns: t_ms * 1_000_000,
                duration_ns: 10_000_000,
                ops: 1,
                bytes: 0,
                extra: idle
                    .map(|v| workload_api::Metric { name: "idle_before".into(), unit: "ms".into(), value: v })
                    .into_iter()
                    .collect(),
                lp: None,
            })
        };
        for e in [it(0, 10, None), it(1, 100, Some(45.0)), it(2, 200, Some(61.0))] {
            rec.record(&e).unwrap();
        }
        rec.record(&RunEvent::VerifyFailed {
            repeat: 0,
            worker: 0,
            index: 2,
            t_ns: 210_000_000,
            errors: 2,
            detail: "2 mismatches (load window after 61 ms idle)".into(),
            lp: None,
        })
        .unwrap();
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::CompletedWithErrors,
            wall_ns: 300_000_000,
            iterations: 3,
            errors: 2,
            repeats: vec![repeat(0, 100.0)],
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        let r = gather_run(&store, id).unwrap();
        assert!(r.idle_failures.is_some());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Failures by preceding idle"), "{out}");
            assert!(out.contains("after 2 ms idle: no failures in 1 load window"), "{out}");
            assert!(out.contains("after 20 ms idle: 1 failure in 1 load window (1 verify)"), "{out}");
        }
        // A run without a schedule has no section.
        let plain = gather_run(&seeded_store(), 1).unwrap();
        assert!(plain.idle_failures.is_none());
        assert!(!render_run(&plain, Format::Markdown, &meta()).contains("Failures by preceding idle"));
    }

    #[test]
    fn run_report_without_system_info_and_unfinished() {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut rec = store.recorder();
        rec.record(&started("open", engine::SystemInfo::default())).unwrap();
        std::mem::forget(rec); // finish()/drop would mark the run interrupted; this models a killed process
        let mut r = gather_run(&store, 1).unwrap();
        r.detail.system_json = None;
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("System information was not recorded for this run."), "{out}");
            assert!(out.contains("Run did not finish; no per-repeat data."));
            assert!(out.contains("unfinished"));
        }
    }

    #[test]
    fn system_section_uses_only_the_allowlist() {
        let sys = serde_json::json!({
            "hostname": "SECRET-HOST", "username": "secret-user", "serial": "SN123",
            "cpu": {"brand": "CPU X", "vendor": "V", "family": 25, "model": 97, "stepping": 2},
            "os": {"build": 26200, "ubr": 5, "display_version": "25H2", "product_name": "Windows 11 Pro"},
            "memory_total_bytes": 17179869184u64,
            "topology": {"cores": [{"lps": [{}, {}]}, {"lps": [{}]}]},
            "firmware": {"bios_vendor": "B", "bios_version": "1.2", "board_manufacturer": "M", "board_product": "P",
                         "system_serial": "SN999"}
        });
        let rows = run::system_rows(&sys);
        let text = format!("{rows:?}");
        assert!(!text.contains("SECRET") && !text.contains("SN123") && !text.contains("SN999"), "{text}");
        assert!(text.contains("Windows 11 Pro 25H2 (build 26200.5)"));
        assert!(text.contains("\"Cores\", \"2\"") && text.contains("\"Logical processors\", \"3\""), "{text}");
        assert!(text.contains("V family 25 model 97 stepping 2"));
    }

    #[test]
    fn system_section_memory_modules() {
        let a = serde_json::json!({"locator": "DIMM_A2", "size_mib": 16384, "memory_type": "DDR5", "speed_mts": 4800,
            "configured_speed_mts": 6000, "manufacturer": "G.Skill", "part_number": "F5-6000J3038F16G",
            "serial": "SN-DIMM-1"});
        let mut b = a.clone();
        b["locator"] = "DIMM_B2".into();
        let c = serde_json::json!({"locator": "DIMM_A1", "size_mib": 8192, "memory_type": "DDR5", "speed_mts": 4800,
            "configured_speed_mts": 4800, "manufacturer": "Kingston", "part_number": "KF548C38-8"});
        let d = serde_json::json!({"locator": "DIMM_X"});
        let sys = serde_json::json!({"firmware": {"memory_devices": [a, b, c, d]}});
        let rows = run::system_rows(&sys);
        let find = |n: &str| rows.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
        assert_eq!(
            find("Memory modules"),
            Some("2 × 16 GiB DDR5 6000 MT/s (rated 4800) G.Skill F5-6000J3038F16G; 1 × 8 GiB DDR5 4800 MT/s Kingston KF548C38-8")
        );
        assert_eq!(find("Memory slots"), Some("DIMM_A2, DIMM_B2, DIMM_A1, DIMM_X"));
        assert!(!format!("{rows:?}").contains("SN-DIMM-1"));
        let e = serde_json::json!({"locator": "DIMM 1", "bank_locator": "P0 CHANNEL A", "size_mib": 16384,
            "memory_type": "DDR5", "speed_mts": 6000, "configured_speed_mts": 6000, "manufacturer": "CORSAIR",
            "part_number": "CMH32GX5M2B6000Z30"});
        let mut f = e.clone();
        f["bank_locator"] = "P0 CHANNEL B".into();
        let rows = run::system_rows(&serde_json::json!({"firmware": {"memory_devices": [e, f]}}));
        let find = |n: &str| rows.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
        assert_eq!(find("Memory slots"), Some("P0 CHANNEL A DIMM 1, P0 CHANNEL B DIMM 1"));
        assert_eq!(find("Memory modules"), Some("2 × 16 GiB DDR5 6000 MT/s CORSAIR CMH32GX5M2B6000Z30"));
        for sys in [serde_json::json!({"firmware": {}}), serde_json::json!({"firmware": {"memory_devices": []}})] {
            let rows = run::system_rows(&sys);
            assert!(rows.iter().all(|(k, _)| k != "Memory modules" && k != "Memory slots"), "{rows:?}");
        }
    }

    const SUITE_JSON: &str = r#"{"name":"burn","description":"Burn <in>","steps":[
        {"workload":"t.x","name":"warm up","duration":"1s"},
        {"workload":"t.x","optional":true,"duration":"1s"},
        {"workload":"t.x","duration":"1s"}]}"#;

    /// Exactly what `run_suite` stores: the validated definition re-serialised.
    fn suite_def_json(json: &str) -> String {
        suite::SuiteDef::from_json(json, "t").expect("definition parses").to_json()
    }

    fn begin_suite(store: &mut store::Store, json: &str, planned: u32) -> i64 {
        store
            .begin_suite(&store::NewSuite {
                uuid: uuid::Uuid::new_v4().to_string(),
                name: "burn".into(),
                label: Some("lab".into()),
                definition_json: suite_def_json(json),
                planned_steps: planned,
            })
            .unwrap()
    }

    fn run_summary(status: RunStatus, failure: Option<workload_api::WlError>, iterations: u64) -> RunSummary {
        RunSummary {
            status,
            wall_ns: 20,
            iterations,
            errors: 0,
            repeats: if iterations > 0 { vec![repeat(0, 100.0), repeat(1, 110.0)] } else { Vec::new() },
            failure,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    fn step_system() -> engine::SystemInfo {
        let mut sys = engine::SystemInfo::default();
        sys.cpu.brand = "Suite CPU".into();
        sys
    }

    /// A step run of suite `suite_id`; `temp` adds a temperature and a (hotter) clock channel.
    fn record_step(
        store: &mut store::Store,
        suite_id: i64,
        step: u32,
        summary: RunSummary,
        temp: Option<f64>,
    ) -> RunId {
        let mut ev = started("step", step_system());
        let channels = serde_json::from_value(serde_json::json!([
            {"id": "cpu.temp", "name": "CPU temp", "unit": "C", "kind": "temperature_c"},
            {"id": "cpu.clock", "name": "Clock", "unit": "MHz", "kind": "clock_mhz"}
        ]))
        .unwrap();
        if let (RunEvent::Started { channels: c, .. }, Some(_)) = (&mut ev, temp) {
            *c = channels;
        }
        let mut rec = store.recorder_for_suite(suite_id, step);
        let id = rec.record(&ev).unwrap().unwrap();
        if let Some(t) = temp {
            let readings = serde_json::from_value(serde_json::json!([
                {"channel": "cpu.temp", "value": t},
                {"channel": "cpu.clock", "value": 5000.0}
            ]))
            .unwrap();
            rec.record(&RunEvent::Telemetry { t_ns: 1, readings }).unwrap();
        }
        rec.record(&RunEvent::Finished(summary)).unwrap();
        rec.finish().unwrap();
        id
    }

    fn unsupported_run() -> RunSummary {
        let failure = workload_api::WlError::new(workload_api::ErrorKind::Unsupported, "no gpu");
        run_summary(RunStatus::Failed, Some(failure), 0)
    }

    fn finish_suite(store: &mut store::Store, id: i64, records: Vec<suite::StepRecord>) {
        let outcomes: Vec<suite::StepOutcome> = records.iter().map(|r| r.outcome.clone()).collect();
        let summary = suite::SuiteSummary { status: suite::rollup(&outcomes), steps: records, wall_s: 12.34 };
        assert!(store.finish_suite(id, summary.status, &serde_json::to_string(&summary).unwrap()).unwrap());
    }

    fn step_record(step: u32, run_id: Option<RunId>, outcome: suite::StepOutcome) -> suite::StepRecord {
        suite::StepRecord { step, workload: "t.x".into(), run_id, outcome }
    }

    #[test]
    fn suite_report_shows_the_failures_by_preceding_idle_of_a_step() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = begin_suite(&mut store, SUITE_JSON, 3);
        let r1 = record_step(&mut store, id, 1, run_summary(RunStatus::Completed, None, 2), None);
        finish_suite(&mut store, id, vec![step_record(1, Some(r1), suite::StepOutcome::Completed)]);
        let mut r = gather_suite(&store, id, true).unwrap();
        let md = render_suite(&r, Format::Markdown, &meta());
        assert!(!md.contains("Failures by preceding idle"), "{md}");
        r.steps[0].run.as_mut().unwrap().idle_failures = Some(store::IdleFailures {
            rows: vec![store::IdleFailureRow { idle_ms: 200, windows: 4, verify: 1, workload: 0 }],
            without_idle: 0,
            hardware_errors: false,
        });
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_suite(&r, fmt, &meta());
            assert!(out.contains("Step 1 · Failures by preceding idle"), "{out}");
            assert!(out.contains("after 200 ms idle: 1 failure in 4 load windows (1 verify)"), "{out}");
        }
    }

    #[test]
    fn suite_report_finished_suite_with_skipped_and_unreached_steps() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = begin_suite(&mut store, SUITE_JSON, 3);
        let r1 = record_step(&mut store, id, 1, run_summary(RunStatus::Completed, None, 2), Some(71.5));
        let r2 = record_step(&mut store, id, 2, unsupported_run(), None);
        finish_suite(
            &mut store,
            id,
            vec![
                step_record(1, Some(r1), suite::StepOutcome::Completed),
                step_record(2, Some(r2), suite::StepOutcome::Skipped("no gpu".into())),
                step_record(3, None, suite::StepOutcome::NotRun),
            ],
        );
        let r = gather_suite(&store, id, true).unwrap();
        assert!(r.def.is_some() && r.summary.is_some() && r.with_runs);
        assert_eq!(r.steps.len(), 3);
        assert_eq!(r.steps[0].title, "warm up");
        assert_eq!(r.steps[1].title, "t.x");
        assert_eq!(r.steps[2].outcome, Some(suite::StepOutcome::NotRun));
        assert_eq!(r.steps[0].max_temp.as_ref().map(|t| t.value), Some(71.5));
        let md = render_suite(&r, Format::Markdown, &meta());
        assert!(md.starts_with("# Stressbench suite #1 — burn"), "{md}");
        assert!(!md.contains("Suite definition could not be read"), "{md}");
        assert!(md.contains("Burn \\<in>") && md.contains("| Label | lab |"), "{md}");
        assert!(md.contains("| Status | completed |") && md.contains("12.3 s"), "{md}");
        assert!(md.contains("3 planned · 1 run · 1 skipped · 1 not run"), "{md}");
        assert!(md.contains("skipped: no gpu") && md.contains("not_run"), "{md}");
        assert!(md.contains(&format!("#{r1}")) && md.contains(&format!("#{r2}")), "{md}");
        assert!(md.contains("71.5 °C (CPU temp)") && md.contains("105 op/s"), "{md}");
        assert!(md.contains("| Suite score | — (t.x: no result) |") && !md.contains("10,000 ="), "{md}");
        assert!(md.contains("Step 1 · Run"), "{md}");
        assert!(md.contains(&format!("## Step 1 — warm up (run #{r1})")), "{md}");
        assert_eq!(md.matches("\n## System\n").count(), 1, "{md}");
        assert!(md.contains("Suite CPU"), "{md}");
        assert!(!md.contains("Step 2 —") && !md.contains("Step 3 —"), "{md}");
        assert!(md.contains("Generated by Stressbench 9.9.9"));
        // Summary only: header and table, no run sections and no System section.
        let light = gather_suite(&store, id, false).unwrap();
        let md = render_suite(&light, Format::Markdown, &meta());
        assert!(!md.contains("Step 1 ·") && !md.contains("Step 1 —") && !md.contains("## System"), "{md}");
        assert!(md.contains("skipped: no gpu") && md.contains("71.5 °C (CPU temp)"), "{md}");
        assert!(light.steps[0].run.as_ref().is_some_and(|r| r.points.is_none() && r.summary.is_some()));
    }

    /// A one-step run of the scored workload `cpu.heat` at its reference settings, `factor` times the reference speed.
    fn record_scored_step(store: &mut store::Store, suite_id: i64, step: u32, factor: f64) -> RunId {
        let r = analysis::score::reference("cpu.heat", "1.0.0").unwrap();
        let mut ev = started("score", step_system());
        if let RunEvent::Started { spec, descriptor, resolved_params, .. } = &mut ev {
            spec.workload_id = "cpu.heat".into();
            descriptor.id = "cpu.heat".into();
            descriptor.version = "1.0.0".into();
            descriptor.ops_unit = "FLOP".into();
            *resolved_params = serde_json::from_str(r.params_json).unwrap();
        }
        let mut rec = store.recorder_for_suite(suite_id, step);
        let id = rec.record(&ev).unwrap().unwrap();
        let mut sum = run_summary(RunStatus::Completed, None, 2);
        sum.repeats = vec![repeat(0, r.ops_per_sec * factor), repeat(1, r.ops_per_sec * factor)];
        rec.record(&RunEvent::Finished(sum)).unwrap();
        rec.finish().unwrap();
        id
    }

    #[test]
    fn scored_run_and_suite_reports_show_scores_and_units() {
        let mut store = store::Store::open_in_memory().unwrap();
        let json = r#"{"name":"burn","steps":[{"workload":"cpu.heat","duration":"1s"},{"workload":"cpu.heat","duration":"1s"}]}"#;
        let id = begin_suite(&mut store, json, 2);
        let r1 = record_scored_step(&mut store, id, 1, 1.0);
        let r2 = record_scored_step(&mut store, id, 2, 4.0);
        let rec = |step, run| suite::StepRecord {
            step,
            workload: "cpu.heat".into(),
            run_id: Some(run),
            outcome: suite::StepOutcome::Completed,
        };
        finish_suite(&mut store, id, vec![rec(1, r1), rec(2, r2)]);
        let note = store::score::reference_note();
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&gather_run(&store, r2).unwrap(), fmt, &meta());
            assert!(out.contains("40,000"), "{out}");
            assert!(out.contains("2.25 TFLOP/s"), "{out}");
            assert!(out.contains("Throughput per repeat (FLOP/s)") || fmt == Format::Markdown, "{out}");
            assert_eq!(out.matches(&note).count(), 1, "{out}");
            assert!(!out.contains("e11"), "{out}");
        }
        let r = gather_suite(&store, id, true).unwrap();
        let store::score::SuiteScore::Scored { score, steps, .. } = r.composite else { panic!("{:?}", r.composite) };
        assert!((score - 20_000.0).abs() < 1e-6 && steps == 2);
        assert!(matches!(r.steps[1].score, Some(store::score::RunScore::Scored { .. })));
        let md = render_suite(&r, Format::Markdown, &meta());
        assert!(md.contains("| Suite score | 20,000 (geomean of 2 steps) |"), "{md}");
        assert!(md.contains("10,000") && md.contains("40,000") && md.contains("563 GFLOP/s"), "{md}");
        assert_eq!(md.matches(&note).count(), 1, "{md}");
    }

    #[test]
    fn suite_report_html_is_one_document_with_a_section_per_step() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = begin_suite(&mut store, SUITE_JSON, 2);
        let r1 = record_step(&mut store, id, 1, run_summary(RunStatus::Completed, None, 2), None);
        let r2 = record_step(&mut store, id, 2, run_summary(RunStatus::Completed, None, 2), None);
        finish_suite(
            &mut store,
            id,
            vec![
                step_record(1, Some(r1), suite::StepOutcome::Completed),
                step_record(2, Some(r2), suite::StepOutcome::Completed),
            ],
        );
        let html = render_suite(&gather_suite(&store, id, true).unwrap(), Format::Html, &meta());
        assert!(html.starts_with("<!doctype html>"));
        assert_eq!(html.matches("<html").count(), 1);
        assert!(html.contains("Step 1 —") && html.contains("Step 2 —"), "{html}");
        assert!(html.contains("Burn &lt;in&gt;") && !html.contains("Burn <in>"));
    }

    #[test]
    fn suite_report_unfinished_suite_shows_unreached_steps_as_not_run() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = begin_suite(&mut store, SUITE_JSON, 3);
        record_step(&mut store, id, 1, run_summary(RunStatus::Completed, None, 2), None);
        let r = gather_suite(&store, id, true).unwrap();
        assert!(r.summary.is_none());
        assert_eq!(r.steps.len(), 3);
        assert_eq!(r.steps[0].outcome, Some(suite::StepOutcome::Completed));
        assert_eq!(r.steps[1].outcome, Some(suite::StepOutcome::NotRun));
        assert_eq!(r.steps[2].outcome_text, "not_run");
        let md = render_suite(&r, Format::Markdown, &meta());
        assert!(md.contains("| Status | unfinished |"), "{md}");
        assert!(md.contains("3 planned · 1 run · 2 not run"), "{md}");
        assert!(!md.contains("| Finished |"), "{md}");
        let light = render_suite(&gather_suite(&store, id, false).unwrap(), Format::Markdown, &meta());
        assert!(!light.contains("Wall time"), "{light}");
    }

    #[test]
    fn suite_report_without_summary_classifies_an_optional_step_skipped_at_start() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = begin_suite(&mut store, SUITE_JSON, 3);
        record_step(&mut store, id, 1, run_summary(RunStatus::Completed, None, 2), None);
        record_step(&mut store, id, 2, unsupported_run(), None);
        let r = gather_suite(&store, id, true).unwrap();
        assert!(r.steps[1].outcome_text.starts_with("skipped"), "{:?}", r.steps[1].outcome_text);
        let md = render_suite(&r, Format::Markdown, &meta());
        assert!(md.contains("3 planned · 1 run · 1 skipped · 1 not run"), "{md}");
        assert!(!md.contains("Step 2 —"), "{md}");
    }

    #[test]
    fn suite_report_interrupted_suite_and_unreadable_definition() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = begin_suite(&mut store, SUITE_JSON, 3);
        record_step(&mut store, id, 1, run_summary(RunStatus::Completed, None, 2), None);
        let mut r = gather_suite(&store, id, false).unwrap();
        r.suite.crash = Some(
            serde_json::from_str(r#"{"cause":"process_exit","detected_at":"2026-01-01T00:00:00Z"}"#).unwrap(),
        );
        let md = render_suite(&r, Format::Markdown, &meta());
        assert!(md.contains("Suite interrupted: process ended without finishing the run — planned 3, got 1 step(s)"), "{md}");
        assert!(md.contains("| Status | interrupted |"), "{md}");
        // A definition that no longer parses: names come from the runs, with a warning.
        let bad = store
            .begin_suite(&store::NewSuite {
                uuid: uuid::Uuid::new_v4().to_string(),
                name: "old".into(),
                label: None,
                definition_json: "{\"name\":\"old\"}".into(),
                planned_steps: 1,
            })
            .unwrap();
        record_step(&mut store, bad, 1, run_summary(RunStatus::Completed, None, 2), None);
        let r = gather_suite(&store, bad, true).unwrap();
        assert!(r.def.is_none());
        assert_eq!(r.steps[0].title, "t.x");
        let md = render_suite(&r, Format::Markdown, &meta());
        assert!(md.contains("Suite definition could not be read; step names are taken from the runs."), "{md}");
        assert!(matches!(gather_suite(&store, 99, true), Err(store::StoreError::SuiteNotFound(99))));
    }

    #[test]
    fn stems_and_formats() {
        assert_eq!(run_stem(7, &meta()), "run-7-20260102-030405");
        assert_eq!(suite_stem(3, &meta()), "suite-3-20260102-030405");
        assert_eq!(compare_stem("a/b:c.d-e_f g", &meta()), "compare-a_b_c.d-e_f_g-20260102-030405");
        assert_eq!((Format::Markdown.extension(), Format::Html.extension()), ("md", "html"));
        assert!(default_reports_dir().ends_with("reports"));
    }

    #[test]
    fn write_report_never_overwrites() {
        let dir = temp_dir().join("nested");
        let a = write_report(&dir, "stem", Format::Html, "one").unwrap();
        let b = write_report(&dir, "stem", Format::Html, "two").unwrap();
        let c = write_report(&dir, "stem", Format::Markdown, "md").unwrap();
        assert_eq!(a.file_name().unwrap(), "stem.html");
        assert!(b.to_string_lossy().ends_with("stem-2.html"), "{b:?}");
        assert_eq!(c.file_name().unwrap(), "stem.md");
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "one");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "two");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }
}
