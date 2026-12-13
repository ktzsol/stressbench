//! Suite report: header, per-step table and each step's run section.

use crate::doc::Block;
use crate::run::{footer, run_body, system_rows_of};
use crate::{Meta, SuiteReport, SuiteStepReport};
use analysis::fps::{derived_fps, with_fps};
use analysis::units::{fmt_rate, fmt_score};
use store::score::{NotScored, RunScore, SuiteScore};
use suite::StepOutcome;

const DASH: &str = "—";

fn skipped(s: &SuiteStepReport) -> bool {
    matches!(s.outcome, Some(StepOutcome::Skipped(_)))
}

/// Steps that have a stored run and were not skipped at start.
fn ran(r: &SuiteReport) -> usize {
    r.steps.iter().filter(|s| s.run.is_some() && !skipped(s)).count()
}

fn status_text(r: &SuiteReport) -> String {
    if let Some(s) = &r.summary {
        suite::status_text(s.status).to_string()
    } else if let Some(s) = &r.suite.status {
        s.clone()
    } else if r.suite.crash.is_some() {
        "interrupted".to_string()
    } else {
        "unfinished".to_string()
    }
}

fn steps_text(r: &SuiteReport) -> String {
    let skipped_n = r.steps.iter().filter(|s| skipped(s)).count();
    let not_run = r.steps.iter().filter(|s| s.outcome == Some(StepOutcome::NotRun)).count();
    let mut t = format!("{} planned · {} run", r.steps.len(), ran(r));
    if skipped_n > 0 {
        t.push_str(&format!(" · {skipped_n} skipped"));
    }
    if not_run > 0 {
        t.push_str(&format!(" · {not_run} not run"));
    }
    t
}

fn step_row(s: &SuiteStepReport) -> Vec<String> {
    let row = s.run.as_ref().map(|r| &r.detail.row);
    let summary = s.run.as_ref().and_then(|r| r.summary.as_ref());
    let params = s.run.as_ref().and_then(|r| serde_json::from_str::<serde_json::Value>(&r.detail.resolved_params_json).ok());
    let hw = match summary {
        Some(sm) if !sm.hw_sources.is_empty() => {
            let mem = if sm.hw_memory_errors > 0 { format!(" ({} memory)", sm.hw_memory_errors) } else { String::new() };
            format!("{}{mem}", sm.hw_errors)
        }
        _ => DASH.to_string(),
    };
    vec![
        s.step.to_string(),
        s.title.clone(),
        s.workload.clone(),
        s.outcome_text.clone(),
        row.map_or_else(|| DASH.to_string(), |r| format!("#{}", r.id)),
        // A benchmark's summed throughput adds different units and is shown nowhere.
        row.filter(|r| !analysis::bench::is_benchmark(&r.workload_id))
            .and_then(|r| {
                r.ops_per_sec_mean
                    .map(|v| with_fps(fmt_rate(v, r.unit()), derived_fps(&r.workload_id, params.as_ref(), v)))
            })
            .unwrap_or_else(|| DASH.to_string()),
        match &s.score {
            Some(RunScore::NotScored(NotScored::NotABenchmark)) => String::new(),
            Some(sc) => sc.cell(),
            None => DASH.to_string(),
        },
        summary.map_or_else(|| DASH.to_string(), |sm| sm.errors.to_string()),
        hw,
        s.max_temp.as_ref().map_or_else(|| DASH.to_string(), |t| format!("{:.1} °C ({})", t.value, t.channel_name)),
    ]
}

pub(crate) fn suite_blocks(r: &SuiteReport, meta: &Meta) -> (String, Vec<Block>) {
    let row = &r.suite;
    let title = format!("Stressbench suite #{} — {}", row.id, suite::title(&row.name));
    let mut b = vec![Block::Title(title.clone()), Block::Heading("Suite".into())];
    let mut kv = vec![("Label".to_string(), store::label_text(&row.label).to_string())];
    if let Some(d) = r.def.as_ref().map(|d| d.description.trim()).filter(|d| !d.is_empty()) {
        kv.push(("Description".into(), d.to_string()));
    }
    kv.push(("Status".into(), status_text(r)));
    kv.push(("Started".into(), row.started_at.clone()));
    if let Some(f) = &row.finished_at {
        kv.push(("Finished".into(), f.clone()));
    }
    if let Some(s) = &r.summary {
        kv.push(("Wall time".into(), format!("{:.1} s", s.wall_s)));
    }
    kv.push(("Steps".into(), steps_text(r)));
    let suite_score = match &r.composite {
        SuiteScore::Scored { score, steps, caveat_steps } => {
            let unit = if *steps == 1 { "step" } else { "steps" };
            let caveats =
                if caveat_steps.is_empty() { String::new() } else { format!("; caveats in: {}", caveat_steps.join(", ")) };
            format!("{} (geomean of {steps} {unit}{caveats})", fmt_score(*score))
        }
        SuiteScore::NotScored(why) => format!("{DASH} ({why})"),
    };
    kv.push(("Suite score".into(), suite_score));
    kv.push(("UUID".into(), row.uuid.clone()));
    b.push(Block::KeyValues(kv));
    let note = store::score::reference_note();
    let any_scored = matches!(r.composite, SuiteScore::Scored { .. })
        || r.steps.iter().any(|s| matches!(s.score, Some(RunScore::Scored { .. })));
    if any_scored {
        b.push(Block::Para(note.clone()));
    }
    if r.steps.iter().any(|s| s.score.as_ref().is_some_and(|sc| !sc.caveats().is_empty())) {
        b.push(Block::Para(store::score::CAVEAT_LEGEND.to_string()));
    }
    if let Some(c) = &row.crash {
        b.push(Block::Warn(format!(
            "Suite interrupted: {} — planned {}, got {} step(s)",
            c.summary_line(),
            row.planned_steps,
            ran(r)
        )));
    }
    if r.def.is_none() {
        b.push(Block::Warn("Suite definition could not be read; step names are taken from the runs.".into()));
    }

    b.push(Block::Heading("Steps".into()));
    let head: Vec<String> =
        ["Step", "Name", "Workload", "Outcome", "Run", "Throughput", "Score", "Errors", "HW errors", "Max temp"]
            .iter()
            .map(|h| (*h).to_string())
            .collect();
    b.push(Block::Table { head, rows: r.steps.iter().map(step_row).collect(), numeric_from: 4 });

    if r.with_runs {
        b.push(Block::Heading("System".into()));
        let rows = r
            .steps
            .iter()
            .filter_map(|s| s.run.as_ref())
            .find(|run| run.detail.system_json.is_some())
            .map(|run| system_rows_of(&run.detail))
            .unwrap_or_default();
        if rows.is_empty() {
            b.push(Block::Para("System information was not recorded for this suite.".into()));
        } else {
            b.push(Block::KeyValues(rows));
        }
        for s in r.steps.iter().filter(|s| !skipped(s)) {
            let Some(run) = &s.run else { continue };
            b.push(Block::Heading(format!("Step {} — {} (run #{})", s.step, s.title, run.detail.row.id)));
            // The scale sentence appears once, under the suite header.
            for block in run_body(run, false).into_iter().filter(|x| !matches!(x, Block::Para(p) if *p == note)) {
                b.push(match block {
                    Block::Heading(x) => Block::Heading(format!("Step {} · {x}", s.step)),
                    other => other,
                });
            }
        }
    }
    b.push(footer(meta));
    (title, b)
}
