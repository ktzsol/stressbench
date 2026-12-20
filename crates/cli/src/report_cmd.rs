//! `report` command: HTML or Markdown report of a stored run, a stored suite or a comparison.

use crate::ModeArg;
use crate::report::{ReportError, msg, print_note};
use analysis::RegressionParams;
use clap::{Args, Subcommand, ValueEnum};
use reportgen::{Format, Meta};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use store::compare::{CompareNote, CompareRequest};
use store::{Store, StoreError};

/// Subcommands of `report`.
#[derive(Subcommand)]
pub enum ReportCmd {
    /// Report for one stored run.
    Run {
        /// Run id.
        run_id: i64,
        #[command(flatten)]
        out: OutArgs,
    },
    /// Report for one suite run.
    Suite {
        /// Suite id (printed by `suite run`).
        suite_id: i64,
        /// Header and step table only.
        #[arg(long)]
        summary_only: bool,
        #[command(flatten)]
        out: OutArgs,
    },
    /// Comparison and regression report.
    Compare(ReportCompareArgs),
}

/// Report file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum FormatArg {
    /// Markdown.
    Md,
    /// Self-contained HTML.
    Html,
}

impl FormatArg {
    fn format(self) -> Format {
        match self {
            Self::Md => Format::Markdown,
            Self::Html => Format::Html,
        }
    }
}

/// Where the report goes.
#[derive(Args)]
pub struct OutArgs {
    /// Report format.
    #[arg(long, value_enum, default_value_t = FormatArg::Html)]
    pub format: FormatArg,
    /// Output file ("-" = stdout; default: reports folder).
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Arguments of `report compare`.
#[derive(Args)]
pub struct ReportCompareArgs {
    /// Run numbers to compare (omit to select by filters). An unlabelled run is compared on its own and shown as
    /// #<run number>.
    #[arg(value_parser = store::parse_run_ref)]
    pub run_ids: Vec<i64>,
    /// Only runs of this workload.
    #[arg(long)]
    pub workload: Option<String>,
    /// Only runs with this label (repeatable; also sets the group order).
    #[arg(long = "label")]
    pub labels: Vec<String>,
    /// Only runs of this mode.
    #[arg(long, value_enum)]
    pub mode: Option<ModeArg>,
    /// Baseline label (default: the first group).
    #[arg(long)]
    pub baseline: Option<String>,
    /// Baseline: the group that holds this run (for unlabelled runs).
    #[arg(long = "baseline-run", value_name = "N", value_parser = store::parse_run_ref, conflicts_with = "baseline")]
    pub baseline_run: Option<i64>,
    /// Include failed and cancelled runs.
    #[arg(long)]
    pub include_failed: bool,
    /// Compare runs whose settings differ.
    #[arg(long)]
    pub allow_mixed: bool,
    /// Percent below the peak that counts as a regression.
    #[arg(long, default_value_t = 2.0)]
    pub drop_pct: f64,
    /// Percent the clock may fall and still count as held.
    #[arg(long, default_value_t = 1.0)]
    pub clock_tol_pct: f64,
    /// Leave the regression section out.
    #[arg(long)]
    pub no_regress: bool,
    #[command(flatten)]
    pub out: OutArgs,
}

/// Writes `content` to stdout (`out` = "-", returns None), to `out` (creating parent directories), or to a new file in
/// `default_dir`; returns the path written.
fn emit(content: &str, out: Option<&Path>, default_dir: &Path, stem: &str, fmt: Format) -> io::Result<Option<PathBuf>> {
    match out {
        Some(p) if p == Path::new("-") => {
            let mut o = io::stdout().lock();
            o.write_all(content.as_bytes())?;
            o.flush()?;
            Ok(None)
        }
        Some(p) => {
            if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(p, content)?;
            Ok(Some(p.to_path_buf()))
        }
        None => reportgen::write_report(default_dir, stem, fmt, content).map(Some),
    }
}

fn output(content: &str, out: &OutArgs, stem: &str) -> Result<(), ReportError> {
    let fmt = out.format.format();
    if let Some(path) = emit(content, out.out.as_deref(), &reportgen::default_reports_dir(), stem, fmt)?
        && out.out.is_none()
    {
        println!("{}", path.display());
    }
    Ok(())
}

fn report_compare(store: &Store, a: &ReportCompareArgs) -> Result<(), ReportError> {
    let req = CompareRequest {
        run_ids: a.run_ids.clone(),
        workload_id: a.workload.clone(),
        labels: a.labels.clone(),
        mode: a.mode.map(|m| m.as_str().to_string()),
        baseline: a.baseline.clone(),
        baseline_run: a.baseline_run,
        include_failed: a.include_failed,
        allow_mixed: a.allow_mixed,
    };
    if !a.no_regress {
        if !(a.drop_pct.is_finite() && a.drop_pct > 0.0) {
            return msg("--drop-pct must be a finite number > 0");
        }
        if !(a.clock_tol_pct.is_finite() && a.clock_tol_pct >= 0.0) {
            return msg("--clock-tol-pct must be a finite number >= 0");
        }
    }
    let report = match store.compare(&req) {
        Ok(r) => r,
        Err(e) => {
            e.notes.iter().for_each(print_note);
            return match e.error {
                StoreError::MixedConfigs(d) => msg(format!("{d}\npass --allow-mixed to compare anyway")),
                other => Err(other.into()),
            };
        }
    };
    let is_label_note = |n: &&CompareNote| matches!(n, CompareNote::NoRunsForLabel(_));
    report.notes.iter().filter(|n| !is_label_note(n)).for_each(print_note);
    if let Some(desc) = &report.mixed {
        eprintln!("warning: {desc}");
    }
    report.notes.iter().filter(is_label_note).for_each(print_note);

    let reg_req = CompareRequest { baseline: None, baseline_run: None, ..req };
    let params = RegressionParams { drop_pct: a.drop_pct, clock_tol_pct: a.clock_tol_pct };
    let meta = Meta::now();
    let fmt = a.out.format.format();
    let content = if a.no_regress {
        if analysis::bench::is_benchmark(&report.workload_id) {
            reportgen::render_bench_compare(&report, None, fmt, &meta)
        } else {
            reportgen::render_compare(&report, None, fmt, &meta)
        }
    } else if analysis::bench::is_benchmark(&report.workload_id) {
        // A benchmark's export carries its per-headline verdicts, with the words and rules of `regress`.
        let reg: Result<store::BenchRegressionReport, String> = match store.any_regression_input(&reg_req) {
            Ok(store::AnyRegressionInput::Bench(b)) => Ok(b.report(&params)),
            Ok(store::AnyRegressionInput::Stress(_)) => Err("internal: not a benchmark".into()),
            Err(e) => Err(e.to_string()),
        };
        reportgen::render_bench_compare(&report, Some(reg.as_ref().map_err(String::as_str)), fmt, &meta)
    } else {
        let reg = store.regression(&reg_req, &params).map_err(|e| e.to_string());
        reportgen::render_compare(&report, Some(reg.as_ref().map_err(String::as_str)), fmt, &meta)
    };
    output(&content, &a.out, &reportgen::compare_stem(&report.workload_id, &meta))
}

/// Runs `report`.
pub fn run_report(store: &Store, cmd: &ReportCmd) -> Result<(), ReportError> {
    match cmd {
        ReportCmd::Run { run_id, out } => {
            let r = reportgen::gather_run(store, *run_id)?;
            let meta = Meta::now();
            let content = reportgen::render_run(&r, out.format.format(), &meta);
            output(&content, out, &reportgen::run_stem(*run_id, &meta))
        }
        ReportCmd::Suite { suite_id, summary_only, out } => {
            let r = reportgen::gather_suite(store, *suite_id, !*summary_only)?;
            let meta = Meta::now();
            let content = reportgen::render_suite(&r, out.format.format(), &meta);
            output(&content, out, &reportgen::suite_stem(*suite_id, &meta))
        }
        ReportCmd::Compare(a) => report_compare(store, a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cli;
    use clap::{CommandFactory, Parser};

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("sb-report-cmd-{}", uuid::Uuid::new_v4()))
    }

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_report_run() {
        let c = Cli::try_parse_from(["stressbench", "report", "run", "3", "--format", "md", "--out", "-"]).unwrap();
        let crate::Cmd::Report(ReportCmd::Run { run_id, out }) = c.cmd else { panic!("not report run") };
        assert_eq!(run_id, 3);
        assert_eq!(out.format, FormatArg::Md);
        assert_eq!(out.out.as_deref(), Some(Path::new("-")));
        let c = Cli::try_parse_from(["stressbench", "report", "run", "4"]).unwrap();
        let crate::Cmd::Report(ReportCmd::Run { out, .. }) = c.cmd else { panic!("not report run") };
        assert_eq!((out.format, out.out), (FormatArg::Html, None));
    }

    #[test]
    fn parses_report_suite() {
        let args = ["stressbench", "report", "suite", "5", "--summary-only", "--format", "md", "--out", "-"];
        let c = Cli::try_parse_from(args).unwrap();
        let crate::Cmd::Report(ReportCmd::Suite { suite_id, summary_only, out }) = c.cmd else { panic!("not report suite") };
        assert_eq!((suite_id, summary_only, out.format), (5, true, FormatArg::Md));
        assert_eq!(out.out.as_deref(), Some(Path::new("-")));
        let c = Cli::try_parse_from(["stressbench", "report", "suite", "6"]).unwrap();
        let crate::Cmd::Report(ReportCmd::Suite { summary_only, out, .. }) = c.cmd else { panic!("not report suite") };
        assert_eq!((summary_only, out.format, out.out), (false, FormatArg::Html, None));
    }

    #[test]
    fn parses_report_compare() {
        let args = ["stressbench", "report", "compare", "--label", "A", "--label", "B", "--no-regress"];
        let c = Cli::try_parse_from(args).unwrap();
        let crate::Cmd::Report(ReportCmd::Compare(a)) = c.cmd else { panic!("not report compare") };
        assert_eq!(a.labels, vec!["A", "B"]);
        assert!(a.no_regress && a.run_ids.is_empty());
        assert_eq!((a.drop_pct, a.clock_tol_pct), (2.0, 1.0));
        assert_eq!(a.out.format, FormatArg::Html);
    }

    #[test]
    fn emit_routes_to_explicit_path_and_default_dir() {
        let root = temp_dir();
        let explicit = root.join("a").join("b").join("r.md");
        let got = emit("hello", Some(&explicit), &root.join("default"), "stem", Format::Markdown).unwrap();
        assert_eq!(got.as_deref(), Some(explicit.as_path()));
        assert_eq!(std::fs::read_to_string(&explicit).unwrap(), "hello");

        let dflt = root.join("default");
        let p1 = emit("one", None, &dflt, "stem", Format::Html).unwrap().unwrap();
        let p2 = emit("two", None, &dflt, "stem", Format::Html).unwrap().unwrap();
        assert_eq!(p1, dflt.join("stem.html"));
        assert_eq!(p2, dflt.join("stem-2.html"));
        assert_eq!(std::fs::read_to_string(&p2).unwrap(), "two");
        assert!(!explicit.parent().unwrap().join("stem.html").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn emit_dash_goes_to_stdout() {
        let root = temp_dir();
        let got = emit("", Some(Path::new("-")), &root, "stem", Format::Html).unwrap();
        assert!(got.is_none());
        assert!(!root.exists());
    }

    #[test]
    fn report_run_end_to_end_into_a_temp_file() {
        let mut store = Store::open_in_memory().unwrap();
        {
            let mut rec = store.recorder();
            let mut spec = engine::RunSpec::new("t.x", workload_api::Mode::Bench);
            spec.label = Some("lbl".into());
            rec.record(&engine::RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec,
                descriptor: workload_api::Descriptor {
                    id: "t.x".into(),
                    version: "1".into(),
                    class: workload_api::WorkloadClass::Cpu,
                    name: "x".into(),
                    description: "x".into(),
                    stresses: Vec::new(),
                    params_schema: serde_json::json!({"type": "object"}),
                    default_params: serde_json::json!({}),
                    ops_unit: "op".into(),
                    requirements: workload_api::Requirements::default(),
                    contract_version: 1,
                },
                resolved_params: serde_json::json!({}),
                threads: 1,
                channels: Vec::new(),
                system: engine::SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap();
            rec.finish().unwrap();
        }
        let dir = temp_dir();
        let path = dir.join("out.md");
        let cmd = ReportCmd::Run {
            run_id: 1,
            out: OutArgs { format: FormatArg::Md, out: Some(path.clone()) },
        };
        run_report(&store, &cmd).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(text.starts_with("# Stressbench run #1 — t.x"), "{text}");
        assert!(text.contains("lbl") && text.contains("Generated by Stressbench"));
        assert!(matches!(run_report(&store, &ReportCmd::Run { run_id: 9, out: OutArgs { format: FormatArg::Md, out: Some(dir.join("x.md")) } }), Err(ReportError::Store(StoreError::NotFound(9)))));
        assert!(!dir.join("x.md").exists());
    }

    /// A one-step suite whose definition is stored exactly as `run_suite` stores it, with one finished step run.
    fn suite_store() -> Store {
        let json = r#"{"name":"burn","steps":[{"workload":"t.x","duration":"1s"}]}"#;
        let def = suite::SuiteDef::from_json(json, "t").unwrap();
        let mut store = Store::open_in_memory().unwrap();
        let id = store
            .begin_suite(&store::NewSuite {
                uuid: uuid::Uuid::new_v4().to_string(),
                name: "burn".into(),
                label: None,
                definition_json: def.to_json(),
                planned_steps: 1,
            })
            .unwrap();
        let mut rec = store.recorder_for_suite(id, 1);
        let run_id = rec
            .record(&engine::RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec: engine::RunSpec::new("t.x", workload_api::Mode::Bench),
                descriptor: workload_api::Descriptor {
                    id: "t.x".into(),
                    version: "1".into(),
                    class: workload_api::WorkloadClass::Cpu,
                    name: "x".into(),
                    description: "x".into(),
                    stresses: Vec::new(),
                    params_schema: serde_json::json!({"type": "object"}),
                    default_params: serde_json::json!({}),
                    ops_unit: "op".into(),
                    requirements: workload_api::Requirements::default(),
                    contract_version: 1,
                },
                resolved_params: serde_json::json!({}),
                threads: 1,
                channels: Vec::new(),
                system: engine::SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        rec.record(&engine::RunEvent::Finished(engine::RunSummary {
            status: engine::RunStatus::Completed,
            wall_ns: 20,
            iterations: 2,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        let summary = suite::SuiteSummary {
            status: engine::RunStatus::Completed,
            steps: vec![suite::StepRecord {
                step: 1,
                workload: "t.x".into(),
                run_id: Some(run_id),
                outcome: suite::StepOutcome::Completed,
            }],
            wall_s: 1.0,
        };
        assert!(store.finish_suite(id, summary.status, &serde_json::to_string(&summary).unwrap()).unwrap());
        store
    }

    #[test]
    fn report_suite_end_to_end_into_a_temp_file() {
        let store = suite_store();
        let dir = temp_dir();
        let path = dir.join("suite.md");
        let cmd = |id, summary_only, p: &Path| ReportCmd::Suite {
            suite_id: id,
            summary_only,
            out: OutArgs { format: FormatArg::Md, out: Some(p.to_path_buf()) },
        };
        let cmd_for = |id, p: &Path| cmd(id, false, p);
        run_report(&store, &cmd(1, false, &path)).unwrap();
        let full = std::fs::read_to_string(&path).unwrap();
        assert!(full.starts_with("# Stressbench suite #1 — burn"), "{full}");
        assert!(!full.contains("Suite definition could not be read"), "{full}");
        assert!(full.contains("| Status | completed |") && full.contains("Step 1 — t.x (run #1)"), "{full}");
        assert!(full.contains("## System"), "{full}");
        let short = dir.join("short.md");
        run_report(&store, &cmd(1, true, &short)).unwrap();
        let text = std::fs::read_to_string(&short).unwrap();
        assert!(text.contains("| 1 | t.x | t.x | completed | #1 |") && !text.contains("Step 1 —") && !text.contains("## System"), "{text}");
        let err = run_report(&store, &cmd_for(999, &dir.join("none.md"))).unwrap_err();
        assert!(err.to_string().contains("suite 999 not found"), "{err}");
        assert!(matches!(err, ReportError::Store(StoreError::SuiteNotFound(999))));
        assert!(!dir.join("none.md").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
