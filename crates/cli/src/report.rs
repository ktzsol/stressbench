//! `compare` and `export` commands, plus the JSON shapes shared with `show` and `history`.

use crate::ModeArg;
use analysis::{RegressionParams, SampleStats, Verdict, sample_stats};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::fmt::Display;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use store::compare::{
    CAVEAT, CompareNote, CompareReport, CompareRequest, GROUP_COLUMNS, THERMAL_COLUMNS, THERMAL_COMPARE_NOTE, group_cells,
    thermal_cells,
};
use store::score::{CAVEAT_LEGEND, Caveat, NotScored, RunScore, score_cell};
use store::{RegressionReport, RunDetail, RunRow, Store, StoreError};
// the regression helpers live in the `store` crate's glob-exported module; alias them for readability
use store as regression;

/// Error type of the report commands.
#[derive(Debug)]
pub enum ReportError {
    /// Store failure.
    Store(StoreError),
    /// Output failure.
    Io(io::Error),
    /// Anything else (bad arguments, JSON failure, ...).
    Msg(String),
}

impl From<StoreError> for ReportError {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

impl From<io::Error> for ReportError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for ReportError {
    fn from(e: serde_json::Error) -> Self {
        Self::Msg(format!("json: {e}"))
    }
}

impl Display for ReportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Store(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "{e}"),
            Self::Msg(m) => write!(f, "{m}"),
        }
    }
}

pub(crate) fn msg<T>(s: impl Into<String>) -> Result<T, ReportError> {
    Err(ReportError::Msg(s.into()))
}

/// The unit and score keys every run JSON gains: `ops_unit`, `score`, `score_ci95_half`, `score_note` and, for a
/// scored run, `score_caveats` (the caveat details; an empty array at reference conditions).
///
/// `score_note` is set whenever the score is missing (the reason) or present with caveats (their short labels);
/// consumers must test `score` for null, never `score_note`, to decide whether a run is scored.
fn score_fields(r: &RunRow) -> serde_json::Map<String, Value> {
    let ci = match &r.score {
        RunScore::Scored { ci95_half, .. } => *ci95_half,
        RunScore::NotScored(_) => None,
    };
    let mut m = serde_json::Map::new();
    m.insert("ops_unit".into(), json!(r.ops_unit));
    m.insert("score".into(), json!(r.score.value()));
    m.insert("score_ci95_half".into(), json!(ci));
    m.insert("score_note".into(), json!(r.score.note()));
    if r.score.value().is_some() {
        let details: Vec<String> = r.score.caveats().iter().map(Caveat::detail).collect();
        m.insert("score_caveats".into(), json!(details));
    }
    // A benchmark run leads with its headline scores; `score` above is the overall one.
    if !r.headlines.is_empty() {
        m.insert("headlines".into(), headlines_json(&r.headlines));
    }
    m
}

/// The headline scores of a benchmark run as a JSON array: key, name, in_overall (whether it counts in the overall
/// score), score, ci (half width of the 95% interval, in score points), note (reason or caveat labels), caveats
/// (details) and not_supported.
pub fn headlines_json(headlines: &[store::score::Headline]) -> Value {
    Value::Array(
        headlines
            .iter()
            .map(|h| {
                let ci = match &h.score {
                    RunScore::Scored { ci95_half, .. } => *ci95_half,
                    RunScore::NotScored(_) => None,
                };
                let caveats: Vec<String> = h.score.caveats().iter().map(Caveat::detail).collect();
                json!({
                    "key": h.key,
                    "name": h.name,
                    "in_overall": h.in_overall,
                    "score": h.score.value(),
                    "ci": ci,
                    "note": h.score.note(),
                    "caveats": caveats,
                    "not_supported": matches!(h.score, RunScore::NotScored(NotScored::NotSupported { .. })),
                })
            })
            .collect(),
    )
}

/// Sets `keys` of a JSON object to null. A benchmark's summed throughput adds parts of different units and is no
/// result: every value derived from it is null in the machine-readable output (the keys stay, so the shape is stable).
fn mask_rate(m: &mut serde_json::Map<String, Value>, keys: &[&str]) {
    for k in keys {
        m.insert((*k).to_string(), Value::Null);
    }
}

/// JSON object describing one stored run (shared by `show` and `export --what summary`).
/// The summed throughput fields of a benchmark run are null; its `summary` object is the stored record as it is.
pub fn run_json(d: &RunDetail, counts: store::RunCounts) -> Value {
    fn parse_or_string(s: &str) -> Value {
        serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_string()))
    }
    let mut v = json!({
        "id": d.row.id,
        "uuid": d.row.uuid,
        "workload_id": d.row.workload_id,
        "mode": d.row.mode,
        "label": d.row.label,
        "started_at": d.row.started_at,
        "status": d.row.status,
        "ops_per_sec_mean": d.row.ops_per_sec_mean,
        "ops_per_sec": sample_stats(&d.row.repeat_ops_per_sec),
        "errors": d.row.errors,
        "spec": parse_or_string(&d.spec_json),
        "resolved_params": parse_or_string(&d.resolved_params_json),
        "summary": d.summary_json.as_deref().map(parse_or_string),
        "crash": d.crash,
        "system": d.system_json.as_deref().map(parse_or_string),
        "affinity": d.affinity_json.as_deref().map(parse_or_string),
        "iteration_count": counts.iterations,
        "telemetry_count": counts.telemetry,
        "event_count": counts.events,
    });
    if let Value::Object(m) = &mut v {
        if analysis::bench::is_benchmark(&d.row.workload_id) {
            mask_rate(m, &["ops_per_sec_mean", "ops_per_sec"]);
        }
        m.extend(score_fields(&d.row));
        let repeat_scores = match &d.row.score {
            RunScore::Scored { repeat_scores, .. } => repeat_scores.clone(),
            RunScore::NotScored(_) => Vec::new(),
        };
        m.insert("repeat_scores".into(), json!(repeat_scores));
        // A benchmark run also lists the result of each of its parts.
        if let Some(parts) =
            store::score::part_scores_json(&d.row.workload_id, &d.row.workload_version, d.summary_json.as_deref())
        {
            m.insert("parts".into(), part_scores_json(&parts));
        }
    }
    v
}

/// The per-part results of a benchmark run as a JSON array.
pub fn part_scores_json(parts: &[store::score::PartScore]) -> Value {
    Value::Array(
        parts
            .iter()
            .map(|p| {
                json!({
                    "key": p.key,
                    "name": p.name,
                    "unit": p.unit,
                    "ops_per_sec": p.ops_per_sec,
                    "score": p.score,
                    "not_supported": p.not_supported,
                })
            })
            .collect(),
    )
}

/// JSON array for `history --json`.
pub fn history_json(runs: &[RunRow]) -> Value {
    Value::Array(
        runs.iter()
            .map(|r| {
                let mut v = json!({
                    "id": r.id,
                    "uuid": r.uuid,
                    "workload_id": r.workload_id,
                    "mode": r.mode,
                    "label": r.label,
                    "started_at": r.started_at,
                    "status": r.status,
                    "errors": r.errors,
                    "ops_per_sec": sample_stats(&r.repeat_ops_per_sec),
                });
                if let Value::Object(m) = &mut v {
                    if analysis::bench::is_benchmark(&r.workload_id) {
                        mask_rate(m, &["ops_per_sec"]);
                    }
                    m.extend(score_fields(r));
                }
                v
            })
            .collect(),
    )
}

// ===== compare =====

/// Arguments of `compare`.
#[derive(Args)]
pub struct CompareArgs {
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
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

fn render_text(r: &CompareReport) -> String {
    let mut s = format!("workload: {}  baseline: {}\n", r.workload_id, r.groups[r.baseline].group.name);
    let line = |c: &[String]| {
        format!(
            "{:<20} {:>4} {:>4} {:>6} {:>8} {:>14} {:>8} {:>8} {:>14} {:>14}  {}\n",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]
        )
    };
    s.push_str(&line(&GROUP_COLUMNS.map(String::from)));
    for i in 0..r.groups.len() {
        s.push_str(&line(&group_cells(r, i)));
    }
    if let Some((header, rows)) = store::compare::power_table(r) {
        let mut table = vec![header];
        table.extend(rows);
        s.push_str("\npower:\n");
        s.push_str(&aligned(&table));
        s.push_str(store::compare::POWER_NOTE);
        s.push_str("\n\n");
    }
    s.push_str(CAVEAT);
    s.push('\n');
    if r.groups.iter().any(|g| g.score.is_some()) {
        s.push_str(&store::score::reference_note());
        s.push('\n');
    }
    let caveated: Vec<(&str, Vec<String>)> = r
        .groups
        .iter()
        .map(|g| (g.group.name.as_str(), store::compare::group_caveats(g)))
        .filter(|(_, c)| !c.is_empty())
        .collect();
    if !caveated.is_empty() {
        s.push_str(CAVEAT_LEGEND);
        s.push('\n');
        for (label, caveats) in &caveated {
            s.push_str(&format!("  {label}: with caveats: {}\n", caveats.join(", ")));
        }
    }
    if let Some((header, rows)) = store::compare::headline_table(r) {
        // A benchmark's summed throughput means nothing: its headline scores are what the groups are compared by.
        let mut table = vec![header];
        table.extend(rows);
        s.push_str("\nheadlines:\n");
        s.push_str(&aligned(&table));
        if r.groups.iter().any(|g| !g.power.is_empty()) {
            s.push_str(store::compare::POWER_NOTE);
            s.push('\n');
        }
        let any_scored = r.groups.iter().any(|g| g.headlines.iter().any(|h| h.score.is_some()));
        if any_scored && !r.groups.iter().any(|g| g.score.is_some()) {
            s.push_str(&store::score::reference_note());
            s.push('\n');
        }
    }
    if !r.thermal.is_empty() {
        let mut table: Vec<Vec<String>> = vec![THERMAL_COLUMNS.iter().map(|h| h.to_string()).collect()];
        table.extend((0..r.thermal.len()).map(|i| thermal_cells(r, i)));
        s.push_str("\nthermal:\n");
        s.push_str(&aligned(&table));
        s.push_str(THERMAL_COMPARE_NOTE);
        s.push('\n');
    }
    s
}

/// Rows of cells as left-aligned columns separated by two spaces, one line per row.
fn aligned(table: &[Vec<String>]) -> String {
    let cols = table.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> = (0..cols)
        .map(|c| table.iter().filter_map(|row| row.get(c)).map(|x| x.chars().count()).max().unwrap_or(0))
        .collect();
    let mut s = String::new();
    for row in table {
        let cells: Vec<String> = row.iter().zip(&widths).map(|(c, w)| format!("{c:<w$}")).collect();
        s.push_str(cells.join("  ").trim_end());
        s.push('\n');
    }
    s
}

/// One power line of a group: its average W (null with the reason in `missing`), the change vs the baseline and the
/// reading of each member run.
fn power_json(p: &store::compare::GroupPower) -> Value {
    let (watts, missing) = match &p.watts {
        Ok(w) => (json!(w), Value::Null),
        Err(why) => (Value::Null, json!(why)),
    };
    let runs: Vec<Value> = p
        .runs
        .iter()
        .map(|(id, rp)| {
            let (watts, missing) = match &rp.watts {
                Ok(w) => (json!(w), Value::Null),
                Err(why) => (Value::Null, json!(why)),
            };
            json!({"run_id": id, "channel": rp.channel, "watts": watts, "missing": missing})
        })
        .collect();
    json!({
        "subject": p.subject,
        "name": p.subject.name(),
        "watts": watts,
        "missing": missing,
        "vs_baseline_pct": p.vs_baseline_pct,
        "runs": runs,
    })
}

fn render_json(r: &CompareReport) -> Value {
    // The summed throughput of a benchmark adds different units: its means, samples and statistics are null.
    let bench = analysis::bench::is_benchmark(&r.workload_id);
    let groups: Vec<Value> = r
        .groups
        .iter()
        .map(|g| {
            let mut v = json!({
                "label": g.group.label,
                "name": g.group.name,
                "run_ids": g.group.run_ids,
                "run_means": g.run_means.iter().map(|(id, m)| json!({"run_id": id, "mean": m})).collect::<Vec<_>>(),
                "errors": g.errors,
                "samples": g.group.samples,
                "stats": g.group.stats,
                "vs_baseline": g.vs_baseline,
                "score": g.score,
                "score_caveats": g.score_caveats,
                "ops_unit": g.ops_unit,
            });
            if bench {
                if let Value::Object(m) = &mut v {
                    mask_rate(m, &["samples", "stats", "vs_baseline"]);
                }
                v["run_means"] = g.run_means.iter().map(|(id, _)| json!({"run_id": id, "mean": Value::Null})).collect();
            }
            if !g.headlines.is_empty() {
                v["headlines"] = g
                    .headlines
                    .iter()
                    .map(|h| {
                        json!({
                            "key": h.key,
                            "name": h.name,
                            "in_overall": h.in_overall,
                            "score": h.score,
                            "caveats": h.caveats,
                            "not_supported": h.not_supported,
                            "vs_baseline": h.vs_baseline,
                        })
                    })
                    .collect();
            }
            if !g.power.is_empty() {
                v["power"] = g.power.iter().map(power_json).collect();
            }
            v
        })
        .collect();
    let mut out = json!({
        "workload_id": r.workload_id,
        "ops_unit": r.ops_unit,
        "baseline": r.groups[r.baseline].group.label,
        "baseline_name": r.groups[r.baseline].group.name,
        "mixed_configs": r.mixed.is_some(),
        "groups": groups,
        "notes": r.notes.iter().map(ToString::to_string).collect::<Vec<_>>(),
    });
    if !r.thermal.is_empty() {
        out["thermal"] = r
            .thermal
            .iter()
            .map(|t| {
                json!({
                    "label": r.groups[t.group].group.label,
                    "name": r.groups[t.group].group.name,
                    "run_id": t.run_id,
                    "subject": t.subject.label,
                    "temp_channel": t.subject.temp_channel,
                    "power_channel": t.subject.power_channel,
                    "fit": serde_json::to_value(&t.subject.fit).unwrap_or(Value::Null),
                    "vs_baseline_pct": t.vs_baseline_pct,
                })
            })
            .collect();
    }
    out
}

/// Prints one note the way M2a did.
pub(crate) fn print_note(n: &CompareNote) {
    match n {
        CompareNote::DroppedStatus { .. } => eprintln!("note: {n} (use --include-failed)"),
        _ => eprintln!("note: {n}"),
    }
}

/// Runs `compare` and prints the result to stdout.
pub fn run_compare(store: &Store, a: &CompareArgs) -> Result<(), ReportError> {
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
    if a.json {
        println!("{}", serde_json::to_string_pretty(&render_json(&report))?);
    } else {
        print!("{}", render_text(&report));
    }
    Ok(())
}

// ===== regress =====

/// Arguments of `regress`.
#[derive(Args)]
pub struct RegressArgs {
    /// Run numbers to analyse (omit to select by filters). An unlabelled run is its own config, shown as #<run number>.
    #[arg(value_parser = store::parse_run_ref)]
    pub run_ids: Vec<i64>,
    /// Only runs of this workload.
    #[arg(long)]
    pub workload: Option<String>,
    /// Only runs with this label (repeatable; the order IS the progression order).
    #[arg(long = "label")]
    pub labels: Vec<String>,
    /// Only runs of this mode.
    #[arg(long, value_enum)]
    pub mode: Option<ModeArg>,
    /// Include failed and cancelled runs.
    #[arg(long)]
    pub include_failed: bool,
    /// Analyse runs whose settings differ.
    #[arg(long)]
    pub allow_mixed: bool,
    /// Percent below the peak that counts as a regression.
    #[arg(long, default_value_t = 2.0)]
    pub drop_pct: f64,
    /// Percent the clock may fall and still count as held.
    #[arg(long, default_value_t = 1.0)]
    pub clock_tol_pct: f64,
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

fn regress_text(r: &RegressionReport) -> String {
    let p = &r.progression;
    let mut s = format!(
        "Workload {} — progression of {} configs (drop ≥ {} %, clock tolerance {} %)\n",
        r.workload_id,
        p.configs.len(),
        r.params.drop_pct,
        r.params.clock_tol_pct
    );
    let mut rows: Vec<Vec<String>> = vec![regression::COLUMNS.iter().map(|c| (*c).to_string()).collect()];
    for (i, c) in p.configs.iter().enumerate() {
        let mark = if p.peak_before_regression == Some(i) { " *" } else { "" };
        let mut row = vec![format!("{}{mark}", c.name)];
        row.extend(regression::row_cells(r, i));
        rows.push(row);
    }
    let widths: Vec<usize> = (0..regression::COLUMNS.len())
        .map(|j| rows.iter().map(|r| r[j].chars().count()).max().unwrap_or(0))
        .collect();
    for row in &rows {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let pad = " ".repeat(widths[j] - c.chars().count());
                if j == 0 || j == row.len() - 1 { format!("{c}{pad}") } else { format!("{pad}{c}") }
            })
            .collect();
        s.push_str(cells.join("  ").trim_end());
        s.push('\n');
    }
    s.push_str(&regression::summary_line(r));
    s.push('\n');
    if r.config_scores.iter().any(Option::is_some) {
        s.push_str(&store::score::reference_note());
        s.push('\n');
    }
    if r.config_score_caveats.iter().any(|c| !c.is_empty()) {
        s.push_str(CAVEAT_LEGEND);
        s.push('\n');
        for (c, caveats) in p.configs.iter().zip(&r.config_score_caveats).filter(|(_, v)| !v.is_empty()) {
            s.push_str(&format!("  {}: with caveats: {}\n", c.name, caveats.join(", ")));
        }
    }
    for run in &r.runs {
        if let Some(line) = regression::missing_clock_line(run) {
            s.push_str(&line);
            s.push('\n');
        }
    }
    s
}

fn clock_json(c: &Result<regression::ClockStats, regression::NoClockReason>) -> (Value, Value) {
    match c {
        Ok(c) => (
            json!({"mean_mhz": c.mean_mhz, "min_mhz": c.min_mhz, "max_mhz": c.max_mhz, "samples": c.samples}),
            Value::Null,
        ),
        Err(r) => (Value::Null, json!(r.key())),
    }
}

/// The six repeats-CSV clock cells of one repeat (empty when `p` is None).
fn repeat_clock_cells(p: Option<&regression::RepeatPoint>) -> [Cow<'static, str>; 6] {
    let e = || Cow::Borrowed("");
    match p {
        None => [e(), e(), e(), e(), e(), e()],
        Some(pt) => match &pt.clock {
            Ok(c) => [num(c.mean_mhz), num(c.min_mhz), num(c.max_mhz), num(c.samples), e(), opt_num(pt.ops_per_mhz)],
            Err(r) => [e(), e(), e(), e(), Cow::Borrowed(r.key()), opt_num(pt.ops_per_mhz)],
        },
    }
}

/// Adds "clock", "no_clock_reason" and "ops_per_mhz" to one repeats-export JSON object (null when `p` is None).
fn add_repeat_clock_json(v: &mut Value, p: Option<&regression::RepeatPoint>) {
    match p {
        None => {
            v["clock"] = Value::Null;
            v["no_clock_reason"] = Value::Null;
            v["ops_per_mhz"] = Value::Null;
        }
        Some(pt) => {
            let (clock, reason) = clock_json(&pt.clock);
            v["clock"] = clock;
            v["no_clock_reason"] = reason;
            v["ops_per_mhz"] = json!(pt.ops_per_mhz);
        }
    }
}

/// JSON of a regression report; non-finite numbers render as null.
fn regress_json(r: &RegressionReport) -> Value {
    let p = &r.progression;
    let label_of = |i: Option<usize>| i.map_or(Value::Null, |i| json!(p.configs[i].label));
    let configs: Vec<Value> = p
        .configs
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut v = serde_json::to_value(c).unwrap_or(Value::Null);
            if let Some(o) = v.as_object_mut() {
                o.insert("score".into(), json!(r.config_scores.get(i).copied().flatten()));
                o.insert("score_caveats".into(), json!(r.config_score_caveats.get(i).cloned().unwrap_or_default()));
                o.insert("ops_unit".into(), json!(r.config_units.get(i)));
                let differ = r.units_differ() && c.verdict != Verdict::Baseline;
                o.insert("verdict".into(), json!(if differ { "units_differ" } else { c.verdict.key() }));
                o.insert("verdict_text".into(), json!(regression::config_verdict_text(r, i)));
                o.insert("clock_coverage".into(), json!({"with_clock": c.clock_coverage.0, "total": c.clock_coverage.1}));
            }
            v
        })
        .collect();
    let runs: Vec<Value> = r
        .runs
        .iter()
        .map(|run| {
            let repeats: Vec<Value> = run
                .repeats
                .iter()
                .map(|p| {
                    let (clock, reason) = clock_json(&p.clock);
                    json!({
                        "repeat": p.repeat,
                        "ops_per_sec": p.ops_per_sec,
                        "clock": clock,
                        "no_clock_reason": reason,
                        "ops_per_mhz": p.ops_per_mhz,
                    })
                })
                .collect();
            json!({"run_id": run.run_id, "label": run.label, "repeats": repeats})
        })
        .collect();
    json!({
        "workload_id": r.workload_id,
        "ops_unit": r.ops_unit,
        "params": {"drop_pct": r.params.drop_pct, "clock_tol_pct": r.params.clock_tol_pct},
        "configs": configs,
        "overall_peak": p.overall_peak,
        "overall_peak_label": label_of(p.overall_peak),
        "first_regression": p.first_regression,
        "first_regression_label": label_of(p.first_regression),
        "peak_before_regression": p.peak_before_regression,
        "peak_before_regression_label": label_of(p.peak_before_regression),
        "runs": runs,
        "notes": r.notes.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "mixed": r.mixed,
    })
}

/// A text table: first and last column left-aligned, the others right-aligned, two spaces between columns, `indent`
/// before every line, trailing blanks trimmed.
fn table_text(rows: &[Vec<String>], indent: &str) -> String {
    let cols = rows.first().map_or(0, Vec::len);
    let widths: Vec<usize> = (0..cols).map(|j| rows.iter().map(|r| r[j].chars().count()).max().unwrap_or(0)).collect();
    let mut s = String::new();
    for row in rows {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let pad = " ".repeat(widths[j] - c.chars().count());
                if j == 0 || j == row.len() - 1 { format!("{c}{pad}") } else { format!("{pad}{c}") }
            })
            .collect();
        s.push_str(indent);
        s.push_str(cells.join("  ").trim_end());
        s.push('\n');
    }
    s
}

/// Text of a benchmark regression report: one table per headline score, no overall score and no clock.
fn bench_regress_text(r: &store::BenchRegressionReport) -> String {
    let configs = r.headlines.first().map_or(0, |h| h.configs.len());
    let (id, drop) = (&r.workload_id, r.params.drop_pct);
    let mut s = format!("Benchmark {id} — headline scores of {configs} configs (drop ≥ {drop} %)\n");
    for h in &r.headlines {
        let mut rows: Vec<Vec<String>> = vec![regression::HEADLINE_COLUMNS.iter().map(|c| (*c).to_string()).collect()];
        for (i, c) in h.progression.configs.iter().enumerate() {
            let mark = if h.progression.peak_before_regression == Some(i) { " *" } else { "" };
            let mut row = vec![format!("{}{mark}", c.name)];
            row.extend(regression::headline_row_cells(h, i));
            rows.push(row);
        }
        s.push_str(&format!("\n{}\n", h.name));
        s.push_str(&table_text(&rows, "  "));
        s.push_str(&format!("  {}\n", regression::headline_summary_line(h)));
    }
    if r.headlines.iter().flat_map(|h| &h.configs).any(|c| c.score.is_some()) {
        s.push_str(&store::score::reference_note());
        s.push('\n');
    }
    // The caveats of a label, over all its headlines, in the order errors, incomplete, custom settings.
    let caveats_of = |i: usize| -> Vec<&str> {
        ["errors", "incomplete", "custom settings"]
            .into_iter()
            .filter(|c| r.headlines.iter().any(|h| h.configs[i].score_caveats.iter().any(|x| x == c)))
            .collect()
    };
    if r.headlines.iter().flat_map(|h| &h.configs).any(|c| !c.score_caveats.is_empty()) {
        s.push_str(CAVEAT_LEGEND);
        s.push('\n');
        if let Some(first) = r.headlines.first() {
            for (i, c) in first.progression.configs.iter().enumerate().filter(|(i, _)| !caveats_of(*i).is_empty()) {
                let label = &c.name;
                s.push_str(&format!("  {label}: with caveats: {}\n", caveats_of(i).join(", ")));
            }
        }
    }
    s
}

/// JSON of a benchmark regression report; non-finite numbers render as null.
fn bench_regress_json(r: &store::BenchRegressionReport) -> Value {
    let headlines: Vec<Value> = r
        .headlines
        .iter()
        .map(|h| {
            let p = &h.progression;
            let label_of = |i: Option<usize>| i.map_or(Value::Null, |i| json!(p.configs[i].label));
            let configs: Vec<Value> = p
                .configs
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    json!({
                        "label": c.label,
                        "name": c.name,
                        "run_ids": c.run_ids,
                        "n": c.ops.map_or(0, |o| o.n),
                        "score": h.configs[i].score,
                        "score_caveats": h.configs[i].score_caveats,
                        "ci95_half": c.ops.map(|o| o.ci95_half),
                        "vs_peak_pct": c.vs_peak.map(|w| w.diff_pct),
                        "not_supported": h.configs[i].not_supported,
                        "no_score": h.configs[i].no_score,
                        "verdict": regression::headline_verdict_key(h, i),
                        "verdict_text": regression::headline_verdict_text(h, i),
                    })
                })
                .collect();
            json!({
                "key": h.key,
                "name": h.name,
                "configs": configs,
                "overall_peak": p.overall_peak,
                "overall_peak_label": label_of(p.overall_peak),
                "first_regression": p.first_regression,
                "first_regression_label": label_of(p.first_regression),
                "peak_before_regression": p.peak_before_regression,
                "peak_before_regression_label": label_of(p.peak_before_regression),
                "summary": regression::headline_summary_line(h),
            })
        })
        .collect();
    json!({
        "workload_id": r.workload_id,
        "params": {"drop_pct": r.params.drop_pct},
        "headlines": headlines,
        "runs": r.runs.iter().map(|run| json!({"run_id": run.run_id, "label": run.label})).collect::<Vec<_>>(),
        "notes": r.notes.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "mixed": r.mixed,
    })
}

/// Prints the notes of a regression report to stderr: drop notes, the mixed-configuration warning, then label notes.
fn print_regress_notes(notes: &[CompareNote], mixed: &Option<String>) {
    let is_label_note = |n: &&CompareNote| matches!(n, CompareNote::NoRunsForLabel(_));
    notes.iter().filter(|n| !is_label_note(n)).for_each(print_note);
    if let Some(desc) = mixed {
        eprintln!("warning: {desc}");
    }
    notes.iter().filter(is_label_note).for_each(print_note);
}

/// Runs `regress` and prints the result to stdout.
pub fn run_regress(store: &Store, a: &RegressArgs) -> Result<(), ReportError> {
    if !(a.drop_pct.is_finite() && a.drop_pct > 0.0) {
        return msg("--drop-pct must be a finite number > 0");
    }
    if !(a.clock_tol_pct.is_finite() && a.clock_tol_pct >= 0.0) {
        return msg("--clock-tol-pct must be a finite number >= 0");
    }
    let req = CompareRequest {
        run_ids: a.run_ids.clone(),
        workload_id: a.workload.clone(),
        labels: a.labels.clone(),
        mode: a.mode.map(|m| m.as_str().to_string()),
        baseline: None,
        baseline_run: None,
        include_failed: a.include_failed,
        allow_mixed: a.allow_mixed,
    };
    let params = RegressionParams { drop_pct: a.drop_pct, clock_tol_pct: a.clock_tol_pct };
    let input = match store.any_regression_input(&req) {
        Ok(i) => i,
        Err(e) => {
            e.notes.iter().for_each(print_note);
            return match e.error {
                StoreError::MixedConfigs(d) => msg(format!("{d}\npass --allow-mixed to analyse anyway")),
                other => Err(other.into()),
            };
        }
    };
    match input {
        store::AnyRegressionInput::Stress(input) => {
            let report = input.report(&params);
            print_regress_notes(&report.notes, &report.mixed);
            if regression::needs_more_repeats(&report) {
                eprintln!("{}", regression::FEW_REPEATS_HINT);
            }
            if a.json {
                println!("{}", serde_json::to_string_pretty(&regress_json(&report))?);
            } else {
                print!("{}", regress_text(&report));
            }
        }
        store::AnyRegressionInput::Bench(input) => {
            let report = input.report(&params);
            print_regress_notes(&report.notes, &report.mixed);
            if regression::bench_needs_more_repeats(&report) {
                eprintln!("{}", regression::BENCH_FEW_REPEATS_HINT);
            }
            if a.json {
                println!("{}", serde_json::to_string_pretty(&bench_regress_json(&report))?);
            } else {
                print!("{}", bench_regress_text(&report));
            }
        }
    }
    Ok(())
}

// ===== track =====

/// Arguments of `track`.
#[derive(Args)]
pub struct TrackArgs {
    /// Track runs with this label.
    #[arg(long, default_value = store::DEFAULT_TRACK_LABEL)]
    pub label: String,
    /// Only runs of this workload.
    #[arg(long)]
    pub workload: Option<String>,
    /// Only runs of this mode.
    #[arg(long, value_enum)]
    pub mode: Option<ModeArg>,
    /// Analyse only the newest N runs of each series (0 = all).
    #[arg(long, default_value_t = 30)]
    pub last: usize,
    /// Remind after this many days without a run (0 = off).
    #[arg(long, default_value_t = 7.0)]
    pub max_age_days: f64,
    /// Percent change that counts as drift.
    #[arg(long, default_value_t = 2.0)]
    pub drop_pct: f64,
    /// Clock fall, in percent, still counted as steady.
    #[arg(long, default_value_t = 1.0)]
    pub clock_tol_pct: f64,
    /// Clock stretch rise that counts, in percentage points.
    #[arg(long, default_value_t = 1.0)]
    pub stretch_pp: f64,
    /// °C/W rise that counts, in percent.
    #[arg(long, default_value_t = 10.0)]
    pub cooling_pct: f64,
    /// Days a series must span.
    #[arg(long, default_value_t = 1.0)]
    pub min_span_days: f64,
    /// Include failed and cancelled runs.
    #[arg(long)]
    pub include_failed: bool,
    /// Print JSON instead of text.
    #[arg(long)]
    pub json: bool,
}

fn metric_line(name: &str, m: &analysis::longitudinal::Metric, unit: &str, negate: bool) -> String {
    let change = match &m.trend {
        Some(t) => format!("{:+.2} {unit}", if negate { -t.total_pct } else { t.total_pct }),
        None => "n/a".to_string(),
    };
    let verdict = m.verdict.map_or("n/a", |v| v.key());
    format!("  {name:<10} n {:<3} {change:<12} {verdict}\n", m.n)
}

/// The °C/W metric line and the steady-state detail of one thermal subject.
fn thermal_lines(t: &store::ThermalSeries) -> String {
    let m = &t.analysis.c_per_w;
    let change = match &m.trend {
        Some(tr) => format!("{:+.2} %", tr.total_pct),
        None => "n/a".to_string(),
    };
    let verdict = m.verdict.map_or("n/a", |v| v.key());
    let mut s = format!("  °C/W ({}) n {:<3} {change:<12} {verdict}\n", t.subject, m.n);
    if let (Some(first), Some(last)) = (t.runs.first(), t.runs.last()) {
        let at = last.steady_power_w.map(|p| format!(" at {p:.0} W")).unwrap_or_default();
        s.push_str(&format!(
            "    steady {:.1} °C{at} · °C/W {:.3} → {:.3}\n",
            last.steady_temp_c, first.c_per_w, last.c_per_w
        ));
    }
    if t.excluded > 0 {
        s.push_str(&format!("    {} run(s) without a steady idle-baseline fit\n", t.excluded));
    }
    s
}

fn date_of(started_at: &str) -> &str {
    started_at.get(..10).unwrap_or(started_at)
}

fn track_text(r: &store::TrackReport, max_age_days: Option<f64>) -> String {
    let mut s = String::new();
    for (i, se) in r.series.iter().enumerate() {
        if i > 0 {
            s.push('\n');
        }
        match &se.role {
            None => s.push_str(&format!("{} · {}\n", se.workload_id, se.config)),
            Some(ro) => s.push_str(&format!(
                "{} [{}: {}, {}/s] · {}\n",
                se.workload_id, ro.role, ro.workload, ro.ops_unit, se.config
            )),
        }
        let h = &se.hardware;
        let mut hw = vec![h.cpu.clone()];
        hw.extend(h.bios.as_ref().map(|b| format!("bios {b}")));
        hw.extend(h.board.as_ref().map(|b| format!("board {b}")));
        hw.extend(h.memory.as_ref().map(|m| format!("memory {m}")));
        s.push_str(&format!("hardware: {}\n", hw.join(" · ")));
        let bench = analysis::bench::is_benchmark(&se.workload_id);
        if let (Some(first), Some(last)) = (se.runs.first(), se.runs.last()) {
            let latest = if bench && !last.headlines.is_empty() {
                // The summed ops/s of a benchmark mean nothing: the latest run is shown by its headline scores.
                format!(" · latest {}", store::series_headlines_cell(&last.headlines))
            } else {
                last.score.map_or_else(String::new, |v| {
                    let note = if last.score_caveats.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", last.score_caveats.join(", "))
                    };
                    format!(" · latest score {}{note}", score_cell(v, &last.score_caveats))
                })
            };
            s.push_str(&format!(
                "runs {} · {} → {} ({:.1} days){latest}\n",
                se.runs.len(),
                date_of(&first.started_at),
                date_of(&last.started_at),
                last.point.days
            ));
        }
        let a = &se.analysis;
        if bench {
            // The summed ops/s of a benchmark mean nothing: each headline score is trended on its own.
            for t in &se.headline_trends {
                if t.not_supported {
                    s.push_str(&format!("  {:<13} not supported\n", t.name));
                    continue;
                }
                let m = &t.metric;
                let change = match &m.trend {
                    Some(tr) => format!("{:+.2} %", tr.total_pct),
                    None => "n/a".to_string(),
                };
                let verdict = m.verdict.map_or("n/a", |v| v.key());
                s.push_str(&format!("  {:<13} n {:<3} {change:<12} {verdict}\n", t.name, m.n));
                if !t.left_out.is_empty() {
                    let count = match t.left_out.len() {
                        1 => "1 run".to_string(),
                        n => format!("{n} runs"),
                    };
                    let list: Vec<String> =
                        t.left_out.iter().map(|l| format!("run {} ({})", l.run_id, l.reason)).collect();
                    s.push_str(&format!("  {:<13} left out: {count} without a score: {}\n", "", list.join(", ")));
                }
            }
        } else {
            s.push_str(&metric_line("ops/s", &a.ops, "%", false));
            s.push_str(&metric_line("clock MHz", &a.clock, "%", false));
            s.push_str(&metric_line("ops/MHz", &a.ops_per_mhz, "%", false));
            s.push_str(&metric_line("stretch", &a.stretch, "pp", true));
        }
        for t in &se.thermal {
            s.push_str(&thermal_lines(t));
        }
        for v in &a.verdicts {
            s.push_str(&format!("  => {}\n", analysis::longitudinal::long_verdict_text(v)));
        }
        for t in &se.headline_trends {
            if let Some(v) = t.verdict.as_ref().filter(|_| !t.not_supported) {
                s.push_str(&format!("  => {}: {}\n", t.name, analysis::longitudinal::long_verdict_text(v)));
            }
        }
        for t in &se.thermal {
            for v in &t.analysis.verdicts {
                s.push_str(&format!("  => {}: {}\n", t.subject, analysis::longitudinal::long_verdict_text(v)));
            }
        }
        // The clock note qualifies the ops-per-MHz trend, which a benchmark does not have.
        if let Some(n) = se.clock_note.as_ref().filter(|_| !bench) {
            s.push_str(&format!("  note: {n}\n"));
        }
        if let Some(n) = &se.link_note {
            s.push_str(&format!("  note: {n}\n"));
        }
        if se.overdue {
            s.push_str(&format!(
                "  baseline overdue: last run {:.1} days ago (interval {} days)\n",
                se.last_run_age_days,
                max_age_days.unwrap_or(0.0)
            ));
        }
    }
    let latest_scored = |l: &store::SeriesRun| l.score.is_some() || l.headlines.iter().any(|h| h.score.is_some());
    let latest_marked = |l: &store::SeriesRun| {
        let head_marked = l.headlines.iter().any(|h| h.score.is_some() && !h.caveats.is_empty());
        (l.score.is_some() && !l.score_caveats.is_empty()) || head_marked
    };
    if r.series.iter().any(|se| se.runs.last().is_some_and(latest_scored)) {
        s.push_str(&format!("\n{}\n", store::score::reference_note()));
    }
    if r.series.iter().any(|se| se.runs.last().is_some_and(latest_marked)) {
        s.push_str(&format!("{CAVEAT_LEGEND}\n"));
    }
    if !r.series.is_empty() {
        s.push_str(&skipped_text(r, "\n"));
    }
    s
}

/// The `skipped:` block (empty when nothing was skipped), starting with `lead`.
fn skipped_text(r: &store::TrackReport, lead: &str) -> String {
    let mut s = String::new();
    if !r.skipped.is_empty() {
        s.push_str(lead);
        s.push_str("skipped:\n");
        for k in &r.skipped {
            s.push_str(&format!("  {k}\n"));
        }
    }
    s
}

/// Text for a report without any series: says why, then lists the skipped runs.
fn track_empty_text(r: &store::TrackReport) -> String {
    let head = if r.skipped.is_empty() { "no finished runs with label" } else { "no usable runs with label" };
    format!("{head} {}\n{}", r.label, skipped_text(r, ""))
}

/// The track report to serialize for `--json`: in the series of a benchmark the per-run `ops_per_sec` and `ops_per_mhz`
/// are null (the summed throughput adds different units); everything else is as stored (the store draws no ops/s trend
/// for a benchmark). It stays a struct, so any other report serializes in the field order it always had.
fn track_masked(r: &store::TrackReport) -> store::TrackReport {
    let mut masked = r.clone();
    let benchmarks = masked.series.iter_mut().filter(|s| analysis::bench::is_benchmark(&s.workload_id));
    for run in benchmarks.flat_map(|s| &mut s.runs) {
        // A non-finite number serializes as null.
        run.point.ops_per_sec = f64::NAN;
        run.point.ops_per_mhz = None;
    }
    masked
}

/// Runs `track` and prints the result to stdout. Always succeeds unless the store fails: it is a report, not a gate.
pub fn run_track(store: &Store, a: &TrackArgs) -> Result<(), ReportError> {
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !positive(a.drop_pct) || !positive(a.stretch_pp) || !positive(a.cooling_pct) {
        return msg("--drop-pct, --stretch-pp and --cooling-pct must be finite numbers > 0");
    }
    if !(a.clock_tol_pct.is_finite() && a.clock_tol_pct >= 0.0)
        || !(a.min_span_days.is_finite() && a.min_span_days >= 0.0)
        || !(a.max_age_days.is_finite() && a.max_age_days >= 0.0)
    {
        return msg("--clock-tol-pct, --min-span-days and --max-age-days must be finite numbers >= 0");
    }
    let max_age = (a.max_age_days > 0.0).then_some(a.max_age_days);
    let req = store::TrackRequest {
        label: a.label.clone(),
        workload_id: a.workload.clone(),
        mode: a.mode.map(|m| m.as_str().to_string()),
        include_failed: a.include_failed,
        last: a.last,
        max_age_days: max_age,
        now: chrono::Utc::now(),
    };
    let params = analysis::longitudinal::LongParams {
        drop_pct: a.drop_pct,
        clock_tol_pct: a.clock_tol_pct,
        stretch_pp: a.stretch_pp,
        min_points: 3,
        min_span_days: a.min_span_days,
        cooling_pct: a.cooling_pct,
    };
    let report = store.track(&req, &params)?;
    report.notes.iter().for_each(print_note);
    if a.json {
        println!("{}", serde_json::to_string_pretty(&track_masked(&report))?);
    } else if report.series.is_empty() {
        print!("{}", track_empty_text(&report));
    } else {
        print!("{}", track_text(&report, max_age));
    }
    Ok(())
}

// ===== export =====

/// Output format of `export`.
#[derive(Clone, Copy, ValueEnum)]
pub enum ExportFormat {
    /// JSON array.
    Json,
    /// CSV with a header line.
    Csv,
}

/// What `export` writes.
#[derive(Clone, Copy, ValueEnum)]
pub enum ExportWhat {
    /// One row per run.
    Summary,
    /// One row per repeat.
    Repeats,
    /// One row per iteration (can be large).
    Iterations,
    /// One row per sensor reading (can be large).
    Telemetry,
}

/// Arguments of `export`.
#[derive(Args)]
pub struct ExportArgs {
    /// Run ids to export.
    #[arg(required = true, num_args = 1..)]
    pub run_ids: Vec<i64>,
    /// Output format.
    #[arg(long, value_enum, default_value = "json")]
    pub format: ExportFormat,
    /// What to export.
    #[arg(long, value_enum, default_value = "summary")]
    pub what: ExportWhat,
    /// Output file (default: stdout).
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Quotes a CSV field when it contains a comma, quote or line break.
pub fn csv_field(s: &str) -> Cow<'_, str> {
    if s.contains([',', '"', '\n', '\r']) { Cow::Owned(format!("\"{}\"", s.replace('"', "\"\""))) } else { Cow::Borrowed(s) }
}

fn num<T: Display>(x: T) -> Cow<'static, str> {
    Cow::Owned(x.to_string())
}

fn opt_num<T: Display>(x: Option<T>) -> Cow<'static, str> {
    x.map_or(Cow::Borrowed(""), num)
}

fn opt_text(x: Option<&str>) -> Cow<'_, str> {
    x.map_or(Cow::Borrowed(""), csv_field)
}

fn csv_row(w: &mut dyn Write, fields: &[Cow<'_, str>]) -> io::Result<()> {
    for (i, f) in fields.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        w.write_all(f.as_bytes())?;
    }
    w.write_all(b"\n")
}

fn csv_header(w: &mut dyn Write, cols: &str) -> io::Result<()> {
    w.write_all(cols.as_bytes())?;
    w.write_all(b"\n")
}

/// Incrementally written JSON array.
struct JsonArray<'a> {
    w: &'a mut dyn Write,
    first: bool,
}

impl<'a> JsonArray<'a> {
    fn begin(w: &'a mut dyn Write) -> io::Result<Self> {
        w.write_all(b"[")?;
        Ok(Self { w, first: true })
    }

    fn push(&mut self, v: &Value) -> Result<(), ReportError> {
        if !self.first {
            self.w.write_all(b",\n")?;
        }
        self.first = false;
        serde_json::to_writer(&mut *self.w, v)?;
        Ok(())
    }

    fn end(self) -> io::Result<()> {
        self.w.write_all(b"]\n")
    }
}

fn with_run_id<T: serde::Serialize>(row: &T, run_id: i64) -> Result<Value, ReportError> {
    let mut v = serde_json::to_value(row)?;
    v["run_id"] = json!(run_id);
    Ok(v)
}

/// Positions of the summed-rate cells in a repeats-CSV row.
const REPEAT_OPS_COL: usize = 5;
const REPEAT_OPS_PER_SEC_COL: usize = 7;
const REPEAT_OPS_PER_MHZ_COL: usize = 15;

/// Writes the requested data for `rows` to `w`; iterations and telemetry are streamed.
fn export_to(store: &Store, rows: &[RunRow], format: ExportFormat, what: ExportWhat, w: &mut dyn Write) -> Result<(), ReportError> {
    let csv = matches!(format, ExportFormat::Csv);
    match what {
        ExportWhat::Summary if csv => {
            csv_header(
                w,
                "run_id,uuid,workload_id,mode,label,started_at,status,errors,repeats,ops_per_sec_mean,ops_per_sec_stddev,ci95_low,ci95_high,cv_pct,ops_unit,score,unfinished_parts",
            )?;
            for r in rows {
                // A benchmark's summed throughput adds different units: its rate cells are empty.
                let bench = analysis::bench::is_benchmark(&r.workload_id);
                let st: Option<SampleStats> = sample_stats(&r.repeat_ops_per_sec).filter(|_| !bench);
                // The parts a run that hit its time limit did not finish; a run whose summary cannot be read has none.
                let unfinished = store
                    .summary(r.id)
                    .ok()
                    .flatten()
                    .and_then(|s| s.failure)
                    .filter(|f| f.kind == workload_api::ErrorKind::Resource)
                    .and_then(|f| store::score::time_limit_parts(&f.message))
                    .map(|p| p.join("; "));
                csv_row(
                    w,
                    &[
                        num(r.id),
                        csv_field(&r.uuid),
                        csv_field(&r.workload_id),
                        csv_field(&r.mode),
                        opt_text(r.label.as_deref()),
                        csv_field(&r.started_at),
                        opt_text(r.status.as_deref()),
                        opt_num(r.errors),
                        num(r.repeat_ops_per_sec.len()),
                        opt_num(r.ops_per_sec_mean.filter(|_| !bench)),
                        opt_num(st.filter(|s| s.n >= 2).map(|s| s.stddev)),
                        opt_num(st.filter(|s| s.n >= 2).map(|s| s.ci95_low)),
                        opt_num(st.filter(|s| s.n >= 2).map(|s| s.ci95_high)),
                        opt_num(st.filter(|s| s.n >= 2).map(|s| s.cv_pct)),
                        opt_text(r.ops_unit.as_deref()),
                        opt_num(r.score.value()),
                        opt_text(unfinished.as_deref()),
                    ],
                )?;
            }
        }
        ExportWhat::Summary => {
            let mut arr = JsonArray::begin(w)?;
            for r in rows {
                arr.push(&run_json(&store.get_run(r.id)?, store.run_counts(r.id)?))?;
            }
            arr.end()?;
        }
        ExportWhat::Repeats if csv => {
            csv_header(
                w,
                "run_id,label,repeat,wall_ns,busy_ns,ops,bytes,ops_per_sec,iterations,errors,ref_clock_mhz,\
                 ref_clock_min_mhz,ref_clock_max_mhz,ref_clock_samples,no_clock_reason,ops_per_mhz,score",
            )?;
            for r in rows {
                let Some(s) = store.summary(r.id)? else { continue };
                // A clock-derivation failure on one run must not fail the whole export.
                let points = store.repeat_points(r.id).ok();
                // The repeat scores need the run's variant, which is in its resolved params.
                let resolved = match &r.score {
                    RunScore::Scored { .. } => {
                        serde_json::from_str::<Value>(&store.get_run(r.id)?.resolved_params_json).ok()
                    }
                    RunScore::NotScored(_) => None,
                };
                let bench = analysis::bench::is_benchmark(&r.workload_id);
                for p in &s.repeats {
                    let pt = points.as_ref().and_then(|ps| ps.repeats.iter().find(|x| x.repeat == p.repeat));
                    let mut cells: Vec<Cow<'_, str>> = vec![
                        num(r.id),
                        opt_text(r.label.as_deref()),
                        num(p.repeat),
                        num(p.wall_ns),
                        num(p.busy_ns),
                        num(p.ops),
                        num(p.bytes),
                        num(p.ops_per_sec),
                        num(p.iterations),
                        num(p.errors),
                    ];
                    cells.extend(repeat_clock_cells(pt));
                    let rs = match &r.score {
                        RunScore::Scored { .. } => store::score::repeat_score_for(
                            &r.workload_id,
                            &r.workload_version,
                            resolved.as_ref(),
                            p.ops_per_sec,
                        ),
                        RunScore::NotScored(_) => None,
                    };
                    cells.push(opt_num(rs));
                    if bench {
                        // ops, ops_per_sec and ops_per_mhz add different units: empty.
                        for i in [REPEAT_OPS_COL, REPEAT_OPS_PER_SEC_COL, REPEAT_OPS_PER_MHZ_COL] {
                            cells[i] = Cow::Borrowed("");
                        }
                    }
                    csv_row(w, &cells)?;
                }
            }
        }
        ExportWhat::Repeats => {
            let mut arr = JsonArray::begin(w)?;
            for r in rows {
                let Some(s) = store.summary(r.id)? else { continue };
                // A clock-derivation failure on one run must not fail the whole export.
                let points = store.repeat_points(r.id).ok();
                let bench = analysis::bench::is_benchmark(&r.workload_id);
                for p in &s.repeats {
                    let pt = points.as_ref().and_then(|ps| ps.repeats.iter().find(|x| x.repeat == p.repeat));
                    let mut v = with_run_id(p, r.id)?;
                    add_repeat_clock_json(&mut v, pt);
                    if let (true, Value::Object(m)) = (bench, &mut v) {
                        mask_rate(m, &["ops", "ops_per_sec", "ops_per_mhz"]);
                    }
                    arr.push(&v)?;
                }
            }
            arr.end()?;
        }
        ExportWhat::Iterations if csv => {
            csv_header(w, "run_id,repeat,worker,idx,t_start_ns,duration_ns,ops,bytes,lp_group,lp_number,extra_json")?;
            for r in rows {
                store.for_each_iteration(r.id, |it| {
                    csv_row(
                        w,
                        &[
                            num(r.id),
                            num(it.repeat),
                            num(it.worker),
                            num(it.idx),
                            num(it.t_start_ns),
                            num(it.duration_ns),
                            num(it.ops),
                            num(it.bytes),
                            opt_num(it.lp_group),
                            opt_num(it.lp_number),
                            opt_text(it.extra_json.as_deref()),
                        ],
                    )?;
                    Ok::<(), ReportError>(())
                })?;
            }
        }
        ExportWhat::Iterations => {
            let mut arr = JsonArray::begin(w)?;
            for r in rows {
                store.for_each_iteration(r.id, |it| arr.push(&with_run_id(&it, r.id)?))?;
            }
            arr.end()?;
        }
        ExportWhat::Telemetry if csv => {
            csv_header(w, "run_id,t_ns,channel,value")?;
            for r in rows {
                store.for_each_telemetry(r.id, |t| {
                    csv_row(w, &[num(r.id), num(t.t_ns), csv_field(&t.channel), num(t.value)])?;
                    Ok::<(), ReportError>(())
                })?;
            }
        }
        ExportWhat::Telemetry => {
            let mut arr = JsonArray::begin(w)?;
            for r in rows {
                store.for_each_telemetry(r.id, |t| arr.push(&with_run_id(&t, r.id)?))?;
            }
            arr.end()?;
        }
    }
    Ok(())
}

/// Runs `export`: validates the ids first, then writes to `--out` or stdout.
pub fn run_export(store: &Store, a: &ExportArgs) -> Result<(), ReportError> {
    let mut ids: Vec<i64> = Vec::new();
    for id in &a.run_ids {
        if !ids.contains(id) {
            ids.push(*id);
        }
    }
    let rows = store.get_runs(&ids)?;
    match &a.out {
        Some(p) => {
            let mut w = BufWriter::new(std::fs::File::create(p)?);
            export_to(store, &rows, a.format, a.what, &mut w)?;
            w.flush()?;
        }
        None => {
            let out = io::stdout();
            let mut w = BufWriter::new(out.lock());
            export_to(store, &rows, a.format, a.what, &mut w)?;
            w.flush()?;
        }
    }
    Ok(())
}

/// Index of the throughput column of the per-core table.
const THROUGHPUT_COL: usize = 5;

/// Plain-text per-core quality map (`stressbench cores`). A benchmark's table has no throughput column.
pub fn core_map_text(m: &store::CoreMap, ops_unit: &str) -> String {
    use std::fmt::Write as _;
    let mut out = format!("run {} · {} · pinning {}", m.run_id, m.workload_id, m.pinning.as_deref().unwrap_or("-"));
    if m.interrupted {
        out.push_str(" · interrupted");
    }
    out.push('\n');
    let mut head = vec![
        "core", "L3", "verdict", "iters", "busy s", "throughput", "verify", "wl err", "hw err", "active MHz", "req MHz",
        "stretch %", "VID V", "power W", "samples",
    ];
    // The summed throughput of a benchmark adds different units: its per-core table has no throughput column.
    let bench = analysis::bench::is_benchmark(&m.workload_id);
    if bench {
        head.remove(THROUGHPUT_COL);
    }
    let opt = |v: Option<String>| v.unwrap_or_else(|| "-".into());
    let rows: Vec<Vec<String>> = m
        .cores
        .iter()
        .map(|c| {
            let tested = c.tested();
            let cnt = |n: u64| if tested || n > 0 { n.to_string() } else { "-".into() };
            let mut cells = vec![
                c.core.to_string(),
                opt(c.l3.map(|l| l.to_string())),
                store::core_verdict_text(c.verdict()).to_string(),
                opt(tested.then(|| c.iterations.to_string())),
                opt(tested.then(|| format!("{:.1}", c.busy_ns as f64 / 1e9))),
                opt(c.ops_per_sec.map(|v| analysis::units::fmt_rate(v, ops_unit))),
                cnt(c.verify_errors),
                cnt(c.workload_errors),
                cnt(c.hw_errors),
                opt(c.active_clock.as_ref().map(|s| format!("{:.0}", s.mean))),
                opt(c.req_clock.as_ref().map(|s| format!("{:.0}", s.mean))),
                opt(c.stretch_pct.map(|v| format!("{v:+.1}"))),
                opt(c.vid.as_ref().map(|s| format!("{:.3}", s.mean))),
                opt(c.power.as_ref().map(|s| format!("{:.1}", s.mean))),
                opt(c.active_clock.as_ref().map(|s| s.samples.to_string())),
            ];
            if bench {
                cells.remove(THROUGHPUT_COL);
            }
            cells
        })
        .collect();
    let widths: Vec<usize> =
        (0..head.len()).map(|i| rows.iter().map(|r| r[i].chars().count()).chain([head[i].len()]).max().unwrap_or(0)).collect();
    let line = |cells: Vec<&str>| {
        let mut l = String::new();
        for (i, c) in cells.iter().enumerate() {
            if i > 0 {
                l.push_str("  ");
            }
            let pad = widths[i].saturating_sub(c.chars().count());
            if i == 2 {
                let _ = write!(l, "{c}{}", " ".repeat(pad));
            } else {
                let _ = write!(l, "{}{c}", " ".repeat(pad));
            }
        }
        l.trim_end().to_string() + "\n"
    };
    out.push_str(&line(head.to_vec()));
    for r in &rows {
        out.push_str(&line(r.iter().map(String::as_str).collect()));
    }
    if m.skipped_events > 0 {
        let _ = writeln!(out, "{} error events could not be read and are not counted", m.skipped_events);
    }
    let u = &m.unattributed;
    if u.verify_errors + u.workload_errors + u.hw_errors > 0 {
        let _ = writeln!(
            out,
            "unattributed: verify {} · workload {} · hardware {} (memory/uncore or no core)",
            u.verify_errors, u.workload_errors, u.hw_errors
        );
    }
    if let Some(t) = store::core_suspect_text(&m.suspect_cores) {
        let _ = writeln!(out, "{t}");
    }
    if !m.has_req_clock {
        out.push_str("stretch n/a: needs a requested-clock sensor (AMD Zen through PawnIO)\n");
    }
    let _ = writeln!(
        out,
        "stretch = active clock below the requested clock; flagged at >= {:.1} %",
        store::STRETCH_FLAG_PCT
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use analysis::{group_by_label, welch};
    use engine::{IterationRecord, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
    use store::compare::GroupReport;
    use workload_api::{Descriptor, Metric, Mode, Requirements, WorkloadClass};

    fn report(rows: &[(i64, &str, &[f64])]) -> CompareReport {
        let input: Vec<(i64, Option<String>, Vec<f64>)> =
            rows.iter().map(|(id, l, s)| (*id, Some(l.to_string()), s.to_vec())).collect();
        let groups: Vec<GroupReport> = group_by_label(&input)
            .into_iter()
            .enumerate()
            .map(|(i, g)| GroupReport {
                run_means: Vec::new(),
                errors: 1,
                vs_baseline: match (i, &g.stats) {
                    (0, _) | (_, None) => None,
                    _ => welch(&rows_stats(&input[0].2), &g.stats.unwrap()),
                },
                group: g,
                score: Some(10_000.0 + i as f64 * 1_000.0),
                score_caveats: Vec::new(),
                ops_unit: "MiB".into(),
                headlines: Vec::new(),
                power: Vec::new(),
            })
            .collect();
        CompareReport {
            workload_id: "w".into(),
            baseline: 0,
            groups,
            notes: Vec::new(),
            mixed: None,
            thermal: Vec::new(),
            ops_unit: "MiB".into(),
        }
    }

    fn rows_stats(s: &[f64]) -> SampleStats {
        sample_stats(s).unwrap()
    }

    #[test]
    fn csv_quoting() {
        assert_eq!(csv_field("plain"), "plain");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(csv_field("a\nb"), "\"a\nb\"");
        assert_eq!(csv_field("a\rb"), "\"a\rb\"");
        assert_eq!(csv_field(""), "");
    }

    #[test]
    fn compare_groups_carry_their_own_unit() {
        let mut r = report(&[(1, "x", &[100.0, 101.0, 99.0]), (2, "y", &[110.0, 111.0, 109.0])]);
        r.ops_unit = store::compare::MIXED_UNITS.into();
        r.groups[1].ops_unit = "IOP".into();
        r.groups[1].vs_baseline = None;
        let j = render_json(&r);
        assert_eq!(j["ops_unit"], json!("mixed units"));
        assert_eq!((j["groups"][0]["ops_unit"].as_str(), j["groups"][1]["ops_unit"].as_str()), (Some("MiB"), Some("IOP")));
        let text = render_text(&r);
        assert!(text.contains("units differ") && text.contains("100 MiB/s") && text.contains("110 IOP/s"), "{text}");
    }

    #[test]
    fn render_text_and_json() {
        let r = report(&[(1, "x", &[100.0, 101.0, 99.0]), (2, "y", &[110.0, 111.0, 109.0])]);
        let text = render_text(&r);
        assert!(text.contains("baseline: x") && text.contains('*') && text.contains("baseline\n"));
        let j = render_json(&r);
        assert_eq!(j["groups"].as_array().unwrap().len(), 2);
        assert_eq!(j["mixed_configs"], json!(false));
        assert!(j["groups"][0]["vs_baseline"].is_null());
        assert_eq!((j["groups"][0]["score"].as_f64(), j["groups"][1]["score"].as_f64()), (Some(10_000.0), Some(11_000.0)));
        assert_eq!(j["ops_unit"], json!("MiB"));
        // Scores and human units in the table; the scale sentence once; no raw exponent.
        assert!(text.contains("score") && text.contains("11,000") && text.contains("100 MiB/s"), "{text}");
        assert_eq!(text.matches(&store::score::reference_note()).count(), 1, "{text}");
        assert!(!text.contains("e2"), "{text}");
        assert!(!text.contains(store::score::CAVEAT_LEGEND), "{text}");
        assert_eq!(j["groups"][0]["score_caveats"], json!([]));
        let mut r = r;
        r.mixed = Some("d".into());
        assert_eq!(render_json(&r)["mixed_configs"], json!(true));

        let mut r = report(&[(1, "x", &[100.0]), (2, "y", &[200.0])]);
        r.groups.iter_mut().for_each(|g| g.score = None);
        let text = render_text(&r);
        assert!(!text.contains(&store::score::reference_note()), "{text}");
        assert!(render_json(&r)["groups"][0]["score"].is_null());
        assert!(text.contains("n<2"));
        assert!(!text.contains("±0.0%"));
    }

    fn headline_report(key: &str, name: &str, score: Option<f64>, samples: &[f64]) -> store::compare::HeadlineReport {
        let base = [10_000.0, 10_100.0, 9_900.0];
        store::compare::HeadlineReport {
            key: key.into(),
            name: name.into(),
            in_overall: key != "vram",
            score,
            caveats: Vec::new(),
            not_supported: score.is_none(),
            vs_baseline: score.and_then(|_| welch(&rows_stats(&base), &rows_stats(samples))),
        }
    }

    #[test]
    fn a_benchmark_comparison_prints_and_serializes_the_headline_table() {
        let mut r = report(&[(1, "x", &[1.0, 2.0]), (2, "y", &[1.0, 2.0])]);
        r.workload_id = "bench.gpu".into();
        r.groups[0].headlines = vec![
            headline_report("compute", "Compute", Some(10_000.0), &[10_000.0, 10_100.0, 9_900.0]),
            headline_report("ray", "Ray tracing", None, &[]),
            headline_report("vram", "VRAM", Some(30_000.0), &[30_000.0, 30_100.0, 29_900.0]),
        ];
        r.groups[1].headlines = vec![
            headline_report("compute", "Compute", Some(11_000.0), &[11_000.0, 11_100.0, 10_900.0]),
            headline_report("ray", "Ray tracing", None, &[]),
            headline_report("vram", "VRAM", Some(30_300.0), &[30_300.0, 30_400.0, 30_200.0]),
        ];
        r.groups[1].headlines[0].caveats = vec!["errors".into()];
        // A part is not supported, so no group has an overall score.
        r.groups.iter_mut().for_each(|g| g.score = None);
        let text = render_text(&r);
        let table = text.split("headlines:\n").nth(1).unwrap_or_else(|| panic!("no headline table: {text}"));
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines[0].split_whitespace().collect::<Vec<_>>(), ["headline", "x", "y", "vs", "baseline", "(y)"], "{text}");
        assert!(lines[1].starts_with("Compute") && lines[1].contains("10,000") && lines[1].contains("11,000 *"), "{text}");
        assert!(lines[1].contains("+10.00% *"), "{text}");
        assert!(lines[2].starts_with("Ray tracing") && lines[2].matches("not supported").count() == 2, "{text}");
        assert!(lines[2].trim_end().ends_with('—'), "{text}");
        // The headline outside the overall score says so in its row label (the other labels stay plain).
        assert!(lines[3].starts_with("VRAM (not in the overall score)  "), "{text}");
        assert!(!lines[1].contains("overall") && !lines[2].contains("overall"), "{text}");
        assert_eq!(text.matches(store::score::CAVEAT_LEGEND).count(), 1, "{text}");
        // The hardware cannot run a part, so there is no overall score: the " *" of the headline table is explained
        // by the caveats of the headlines.
        assert!(r.groups.iter().all(|g| g.score.is_none() && g.score_caveats.is_empty()));
        assert!(text.contains("  y: with caveats: errors\n"), "{text}");
        assert!(!text.contains("  x: with caveats"), "{text}");
        let j = render_json(&r);
        assert_eq!(j["groups"][1]["headlines"][0]["name"], json!("Compute"));
        assert_eq!(j["groups"][1]["headlines"][0]["in_overall"], json!(true));
        assert_eq!(j["groups"][1]["headlines"][2]["key"], json!("vram"));
        assert_eq!(j["groups"][1]["headlines"][2]["in_overall"], json!(false));
        assert_eq!(j["groups"][1]["headlines"][0]["score"], json!(11_000.0));
        assert_eq!(j["groups"][1]["headlines"][0]["caveats"], json!(["errors"]));
        assert_eq!(j["groups"][0]["headlines"][1]["not_supported"], json!(true));
        assert!(j["groups"][0]["headlines"][1]["score"].is_null());
        assert!(j["groups"][1]["headlines"][0]["vs_baseline"]["diff_pct"].is_number());
        // A workload that is not a benchmark has no headline table and no headlines key.
        let plain = report(&[(1, "x", &[1.0, 2.0]), (2, "y", &[1.0, 2.0])]);
        assert!(!render_text(&plain).contains("headlines:") && render_json(&plain)["groups"][0].get("headlines").is_none());
    }

    /// Attaches one reading per run id (`Err` = the reason it has none) as the CPU package or GPU line of `r`.
    fn with_power(r: &mut CompareReport, gpu: bool, watts: &[(i64, Result<f64, &str>)]) {
        use store::{PowerSubject, RunPower};
        let (subject, channel) =
            if gpu { (PowerSubject::Gpu, "nvml.gpu0_power") } else { (PowerSubject::CpuPackage, "amd.package_power") };
        let map = watts
            .iter()
            .map(|(id, w)| {
                let p = RunPower { subject, channel: Some(channel.into()), watts: w.clone().map_err(str::to_string) };
                (*id, vec![p])
            })
            .collect();
        store::compare::attach_power(r, &map);
    }

    #[test]
    fn a_stress_comparison_prints_its_power_table_before_the_caveat_and_serializes_it() {
        let mut r = report(&[(1, "x", &[1.0, 2.0]), (2, "y", &[1.0, 2.0]), (3, "z", &[1.0, 2.0])]);
        with_power(&mut r, false, &[(1, Ok(100.0)), (2, Ok(90.0)), (3, Err("no power sensor"))]);
        let text = render_text(&r);
        let power = text.split("\npower:\n").nth(1).unwrap_or_else(|| panic!("no power table: {text}"));
        let table = power.split(store::compare::CAVEAT).next().unwrap();
        assert_eq!(
            table,
            format!(
                "power        x      y       z  vs baseline (y)  vs baseline (z)\n\
                 CPU package  100 W  90.0 W  —  -10.00%          —\n{}\n\n",
                store::compare::POWER_NOTE
            ),
            "{text}"
        );
        assert!(text.find("\npower:\n").unwrap() < text.find(store::compare::CAVEAT).unwrap());
        assert_eq!(text.matches(store::compare::POWER_NOTE).count(), 1, "{text}");
        let j = render_json(&r);
        let p = &j["groups"][1]["power"][0];
        assert_eq!((p["subject"].clone(), p["name"].clone()), (json!("cpu_package"), json!("CPU package")));
        assert_eq!(p["watts"], json!(90.0));
        assert!(p["missing"].is_null());
        assert!((p["vs_baseline_pct"].as_f64().unwrap() + 10.0).abs() < 1e-9);
        assert_eq!(p["runs"], json!([{"run_id": 2, "channel": "amd.package_power", "watts": 90.0, "missing": null}]));
        assert!(j["groups"][0]["power"][0]["vs_baseline_pct"].is_null());
        let m = &j["groups"][2]["power"][0];
        assert!(m["watts"].is_null() && m["vs_baseline_pct"].is_null());
        assert_eq!(m["missing"], json!("no power sensor"));
        assert_eq!(m["runs"][0]["missing"], json!("no power sensor"));
        assert!(m["runs"][0]["watts"].is_null());
    }

    #[test]
    fn a_comparison_without_power_lines_prints_and_serializes_as_before() {
        // A report with no power lines (storage, or one built without them) has no table, no note and no key.
        let mut r = report(&[(1, "x", &[1.0, 2.0]), (2, "y", &[1.0, 2.0])]);
        r.workload_id = "storage.seq".into();
        with_power(&mut r, false, &[(1, Ok(100.0)), (2, Ok(90.0))]);
        let text = render_text(&r);
        assert!(!text.contains("power:") && !text.contains(store::compare::POWER_NOTE), "{text}");
        assert!(render_json(&r)["groups"].as_array().unwrap().iter().all(|g| g.get("power").is_none()));
    }

    #[test]
    fn a_benchmark_comparison_ends_its_headline_table_with_the_power_row_and_has_one_note() {
        let mut r = report(&[(1, "x", &[1.0, 2.0]), (2, "y", &[1.0, 2.0])]);
        r.workload_id = "bench.gpu".into();
        r.groups[0].headlines = vec![headline_report("compute", "Compute", Some(10_000.0), &[10_000.0, 10_100.0, 9_900.0])];
        r.groups[1].headlines = vec![headline_report("compute", "Compute", Some(11_000.0), &[11_000.0, 11_100.0, 10_900.0])];
        with_power(&mut r, true, &[(1, Ok(200.0)), (2, Ok(230.0))]);
        let text = render_text(&r);
        let table = text.split("headlines:\n").nth(1).unwrap_or_else(|| panic!("no headline table: {text}"));
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines[2], "Power (GPU)  200 W   230 W   +15.00%", "{text}");
        assert_eq!(lines[3], store::compare::POWER_NOTE, "{text}");
        assert_eq!(text.matches(store::compare::POWER_NOTE).count(), 1, "{text}");
        // The stress power table is not printed for a benchmark.
        assert!(!text.contains("\npower:\n"), "{text}");
        let j = render_json(&r);
        assert_eq!(j["groups"][1]["power"][0]["subject"], json!("gpu"));
        assert!((j["groups"][1]["power"][0]["vs_baseline_pct"].as_f64().unwrap() - 15.0).abs() < 1e-9);
    }

    #[test]
    fn a_benchmark_run_json_lists_its_headlines_next_to_the_overall_score() {
        use store::score::{Headline, NotScored};
        let mut row = row_with(RunScore::NotScored(NotScored::NotSupported { parts: vec!["Ray".into()] }));
        assert!(score_fields(&row).get("headlines").is_none());
        let scored = RunScore::Scored {
            score: 10_120.0,
            repeat_scores: vec![10_000.0, 10_240.0],
            ci95_half: Some(1_000.0),
            caveats: vec![Caveat::Errors],
        };
        row.headlines = vec![
            Headline { key: "compute".into(), name: "Compute".into(), in_overall: true, score: scored },
            Headline {
                key: "ray".into(),
                name: "Ray tracing".into(),
                in_overall: true,
                score: RunScore::NotScored(NotScored::NotSupported { parts: vec!["Ray".into()] }),
            },
            Headline {
                key: "vram".into(),
                name: "VRAM".into(),
                in_overall: false,
                score: RunScore::Scored { score: 10_200.0, repeat_scores: vec![10_200.0], ci95_half: None, caveats: Vec::new() },
            },
        ];
        let m = score_fields(&row);
        assert!(m["score"].is_null());
        let h = m["headlines"].as_array().unwrap();
        assert_eq!(h.len(), 3);
        assert_eq!((h[0]["key"].as_str(), h[0]["name"].as_str(), h[0]["score"].as_f64()), (Some("compute"), Some("Compute"), Some(10_120.0)));
        assert_eq!((h[0]["ci"].as_f64(), h[0]["note"].as_str()), (Some(1_000.0), Some("errors")));
        assert_eq!(h[0]["caveats"], json!(["the run had errors"]));
        assert_eq!(h[0]["not_supported"], json!(false));
        assert_eq!((h[0]["in_overall"].as_bool(), h[1]["in_overall"].as_bool()), (Some(true), Some(true)));
        assert_eq!((h[2]["key"].as_str(), h[2]["in_overall"].as_bool(), h[2]["score"].as_f64()), (Some("vram"), Some(false), Some(10_200.0)));
        assert!(h[1]["score"].is_null() && h[1]["ci"].is_null());
        assert_eq!(h[1]["note"], json!("not supported"));
        assert_eq!(h[1]["not_supported"], json!(true));
        let parts = part_scores_json(&[store::score::PartScore {
            key: "ray".into(),
            name: "Ray".into(),
            unit: "ray".into(),
            ops_per_sec: 0.0,
            score: None,
            not_supported: true,
        }]);
        assert_eq!(parts[0]["not_supported"], json!(true));
    }

    #[test]
    fn render_thermal_section_only_with_rows() {
        use analysis::thermal::{BaselineKind, ThermalFit};
        let mut r = report(&[(1, "x", &[100.0]), (2, "y", &[200.0])]);
        assert!(!render_text(&r).contains("thermal:") && render_json(&r).get("thermal").is_none());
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
            power_channel: Some("p".into()),
            fit,
        };
        r.thermal.push(store::compare::ThermalRow { group: 1, run_id: 2, subject, vs_baseline_pct: Some(12.5) });
        let text = render_text(&r);
        let header = text.lines().find(|l| l.starts_with("label") && l.contains("°C/W")).expect("header");
        assert!(!header.ends_with(' '));
        assert!(text.contains("\nthermal:\n") && text.contains("CPU package") && text.contains("+12.5 %"));
        let j = render_json(&r);
        assert_eq!(j["thermal"][0]["label"], json!("y"));
        assert_eq!(j["thermal"][0]["run_id"], json!(2));
        assert_eq!(j["thermal"][0]["vs_baseline_pct"], json!(12.5));
        assert_eq!(j["thermal"][0]["fit"]["c_per_w"], json!(0.4));
    }

    fn descriptor() -> Descriptor {
        Descriptor {
            id: "t.x".into(),
            version: "1".into(),
            class: WorkloadClass::Cpu,
            name: "x".into(),
            description: "x".into(),
            stresses: Vec::new(),
            params_schema: json!({"type": "object"}),
            default_params: json!({}),
            ops_unit: "op".into(),
            requirements: Requirements::default(),
            contract_version: 1,
        }
    }

    fn started(label: &str) -> RunEvent {
        let mut spec = RunSpec::new("t.x", Mode::Bench);
        spec.label = Some(label.into());
        RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor(),
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        }
    }

    fn repeat(i: u32, ops_per_sec: f64) -> RepeatSummary {
        RepeatSummary { repeat: i, wall_ns: 10, busy_ns: 9, ops: 5, bytes: 6, ops_per_sec, iterations: 2, errors: 0, parts: Vec::new(), skipped_parts: Vec::new() }
    }

    fn populated() -> Store {
        let mut store = Store::open_in_memory().unwrap();
        {
            let mut rec = store.recorder();
            rec.record(&started("a,b")).unwrap();
            for i in 0..2 {
                rec.record(&RunEvent::Iteration(IterationRecord {
                    repeat: 0,
                    worker: 0,
                    index: i,
                    t_start_ns: i,
                    duration_ns: 1,
                    ops: 1,
                    bytes: 0,
                    extra: vec![Metric { name: "m".into(), unit: "u".into(), value: 1.0 }],
                    lp: None,
                }))
                .unwrap();
            }
            rec.record(&RunEvent::Telemetry {
                t_ns: 5,
                readings: vec![telemetry::Reading { channel: "c".into(), value: 1.5 }],
            })
            .unwrap();
            let reps = vec![repeat(0, 100.0), repeat(1, 110.0)];
            rec.record(&RunEvent::RepeatFinished(reps[1].clone())).unwrap();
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
        }
        {
            // unfinished, no data
            let mut rec = store.recorder();
            rec.record(&started("open")).unwrap();
            std::mem::forget(rec); // finish()/drop would mark the run interrupted; this models a killed process
        }
        store
    }

    fn export_string(store: &Store, ids: &[i64], format: ExportFormat, what: ExportWhat) -> String {
        let rows = store.get_runs(ids).unwrap();
        let mut buf: Vec<u8> = Vec::new();
        export_to(store, &rows, format, what, &mut buf).unwrap();
        String::from_utf8(buf).unwrap()
    }

    #[test]
    fn export_json_parses() {
        let store = populated();
        for what in [ExportWhat::Summary, ExportWhat::Repeats, ExportWhat::Iterations, ExportWhat::Telemetry] {
            let s = export_string(&store, &[1, 2], ExportFormat::Json, what);
            assert!(s.ends_with("]\n"));
            let v: Value = serde_json::from_str(&s).unwrap();
            let n = v.as_array().unwrap().len();
            let want = match what {
                ExportWhat::Summary => 2,
                ExportWhat::Repeats => 2,
                ExportWhat::Iterations => 2,
                ExportWhat::Telemetry => 1,
            };
            assert_eq!(n, want);
        }
        let s = export_string(&store, &[2], ExportFormat::Json, ExportWhat::Telemetry);
        assert_eq!(s, "[]\n");
        let v: Value = serde_json::from_str(&export_string(&store, &[1], ExportFormat::Json, ExportWhat::Summary)).unwrap();
        assert_eq!(v[0]["ops_per_sec"]["n"], json!(2));
        let v: Value = serde_json::from_str(&export_string(&store, &[1], ExportFormat::Json, ExportWhat::Iterations)).unwrap();
        assert_eq!(v[0]["run_id"], json!(1));
        let v: Value = serde_json::from_str(&export_string(&store, &[1], ExportFormat::Json, ExportWhat::Repeats)).unwrap();
        let o = v[0].as_object().unwrap();
        for k in ["clock", "no_clock_reason", "ops_per_mhz", "run_id", "ops_per_sec"] {
            assert!(o.contains_key(k), "{k}");
        }
        let pts = store.repeat_points(1).unwrap();
        let rep = v[0]["repeat"].as_u64().unwrap() as u32;
        match &pts.repeats.iter().find(|x| x.repeat == rep).unwrap().clock {
            Err(r) => {
                assert_eq!(v[0]["no_clock_reason"], json!(r.key()));
                assert!(v[0]["clock"].is_null());
            }
            Ok(c) => assert_eq!(v[0]["clock"]["mean_mhz"], json!(c.mean_mhz)),
        }
    }

    #[test]
    fn run_and_history_json_gain_unit_and_score_keys() {
        let store = populated();
        let rows = store.list_runs(10).unwrap();
        let h = history_json(&rows);
        let first = &h[0];
        assert_eq!(first["ops_unit"], json!("op"));
        assert!(first["score"].is_null() && first["score_ci95_half"].is_null());
        assert_eq!(first["score_note"], json!("no reference (v1)"));
        let d = store.get_run(1).unwrap();
        let v = run_json(&d, store.run_counts(1).unwrap());
        assert_eq!(v["ops_unit"], json!("op"));
        assert_eq!(v["repeat_scores"], json!([]));
        assert_eq!(v["score_note"], json!("no reference (v1)"));
        // Existing keys are kept.
        assert!(v.get("ops_per_sec_mean").is_some() && v.get("spec").is_some());
    }

    #[test]
    fn export_repeat_clock_cells_and_json() {
        let ok = point(0, 1000.0, Some(2000.0));
        let cells = repeat_clock_cells(Some(&ok));
        assert_eq!(cells[0], "2000");
        assert_eq!(cells[1], "2000");
        assert_eq!(cells[2], "2000");
        assert_eq!(cells[3], "5");
        assert_eq!(cells[4], "");
        assert_eq!(cells[5], num(0.5));
        let mut v = json!({});
        add_repeat_clock_json(&mut v, Some(&ok));
        assert_eq!(v["clock"]["mean_mhz"], json!(2000.0));
        assert!(v["no_clock_reason"].is_null());
        assert_eq!(v["ops_per_mhz"], json!(0.5));

        let none = point(1, 1000.0, None);
        let key = store::NoClockReason::NoClockChannel.key();
        let cells = repeat_clock_cells(Some(&none));
        for c in &cells[..4] {
            assert_eq!(c, "");
        }
        assert_eq!(cells[4], key);
        assert_eq!(cells[5], "");
        let mut v = json!({});
        add_repeat_clock_json(&mut v, Some(&none));
        assert!(v["clock"].is_null());
        assert_eq!(v["no_clock_reason"], json!(key));
        assert!(v["ops_per_mhz"].is_null());

        let cells = repeat_clock_cells(None);
        assert!(cells.iter().all(|c| c.is_empty()));
        let mut v = json!({});
        add_repeat_clock_json(&mut v, None);
        for k in ["clock", "no_clock_reason", "ops_per_mhz"] {
            assert!(v.get(k).unwrap().is_null());
        }
    }

    #[test]
    fn export_csv_rows() {
        let store = populated();
        let lines = |what| export_string(&store, &[1, 2], ExportFormat::Csv, what).lines().count();
        assert_eq!(lines(ExportWhat::Summary), 3);
        assert_eq!(lines(ExportWhat::Repeats), 3); // header + 2 repeats of run 1, none for unfinished run 2
        assert_eq!(lines(ExportWhat::Iterations), 3);
        assert_eq!(lines(ExportWhat::Telemetry), 2);
        let s = export_string(&store, &[1], ExportFormat::Csv, ExportWhat::Summary);
        assert!(s.lines().nth(1).unwrap().contains("\"a,b\""));
        let s = export_string(&store, &[1], ExportFormat::Csv, ExportWhat::Iterations);
        assert!(s.contains("\"[{\"\"name\"\""));
        assert_eq!(export_string(&store, &[2], ExportFormat::Csv, ExportWhat::Telemetry), "run_id,t_ns,channel,value\n");
        let s = export_string(&store, &[1], ExportFormat::Csv, ExportWhat::Repeats);
        assert_eq!(
            s.lines().next().unwrap(),
            "run_id,label,repeat,wall_ns,busy_ns,ops,bytes,ops_per_sec,iterations,errors,ref_clock_mhz,\
             ref_clock_min_mhz,ref_clock_max_mhz,ref_clock_samples,no_clock_reason,ops_per_mhz,score"
        );
        let pts = store.repeat_points(1).unwrap();
        let data: Vec<&str> = s.lines().skip(1).collect();
        assert_eq!(data.len(), pts.repeats.len());
        for (line, pt) in data.iter().zip(&pts.repeats) {
            // The score column is last and empty for an unscored run.
            assert!(line.ends_with(&format!(",{},", repeat_clock_cells(Some(pt)).join(","))), "{line}");
        }
    }

    #[test]
    fn single_repeat_summary_csv_has_empty_spread_columns() {
        let mut store = Store::open_in_memory().unwrap();
        {
            let mut rec = store.recorder();
            rec.record(&started("one")).unwrap();
            rec.record(&RunEvent::Finished(RunSummary {
                status: RunStatus::Completed,
                wall_ns: 20,
                iterations: 2,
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
            rec.finish().unwrap();
        }
        let s = export_string(&store, &[1], ExportFormat::Csv, ExportWhat::Summary);
        let row = s.lines().nth(1).unwrap();
        assert!(row.ends_with(",100,,,,,op,,"), "{row}");
        assert!(s.lines().next().unwrap().ends_with(",cv_pct,ops_unit,score,unfinished_parts"), "{s}");
        let s = export_string(&populated(), &[1], ExportFormat::Csv, ExportWhat::Summary);
        assert!(!s.lines().nth(1).unwrap().ends_with(",,,,"));
    }

    #[test]
    fn export_dedupes_run_ids() {
        let store = populated();
        let out = std::env::temp_dir().join(format!("sb-export-{}.csv", uuid::Uuid::new_v4()));
        let a = ExportArgs { run_ids: vec![1, 1], format: ExportFormat::Csv, what: ExportWhat::Summary, out: Some(out.clone()) };
        run_export(&store, &a).unwrap();
        let text = std::fs::read_to_string(&out).unwrap();
        let _ = std::fs::remove_file(&out);
        assert_eq!(text.lines().count(), 2);
    }

    #[test]
    fn unknown_run_id_fails_before_output() {
        let store = populated();
        let a = ExportArgs { run_ids: vec![1, 99], format: ExportFormat::Json, what: ExportWhat::Summary, out: None };
        assert!(matches!(run_export(&store, &a), Err(ReportError::Store(StoreError::NotFound(99)))));
    }

    fn point(repeat: u32, ops: f64, mhz: Option<f64>) -> store::RepeatPoint {
        let clock = match mhz {
            Some(m) => Ok(store::ClockStats { mean_mhz: m, min_mhz: m, max_mhz: m, samples: 5 }),
            None => Err(store::NoClockReason::NoClockChannel),
        };
        store::RepeatPoint { repeat, ops_per_sec: ops, clock, ops_per_mhz: mhz.map(|m| ops / m) }
    }

    fn scored_at(v: f64) -> RunScore {
        RunScore::Scored { score: v, repeat_scores: vec![v; 3], ci95_half: None, caveats: Vec::new() }
    }

    fn regress_report() -> RegressionReport {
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
                run(2, "b", [90.0, 91.0, f64::NAN], Some(4000.0)),
                run(3, "c", [80.0, 81.0, 79.0], None),
            ],
            notes: Vec::new(),
            mixed: None,
            ops_unit: "FLOP".into(),
            run_units: (1..=3).map(|id| (id, Some("FLOP".to_string()))).collect(),
            run_scores: vec![(1, scored_at(10_000.0)), (2, scored_at(9_000.0)), (3, scored_at(8_000.0))],
        };
        input.report(&RegressionParams::default())
    }

    /// Like `regress_report` but config "b" was stored in IOP: the report's unit is mixed.
    fn mixed_regress_report() -> RegressionReport {
        let run = |id: i64, label: &str, ops: [f64; 3], unit: &str| {
            let repeats = ops.iter().enumerate().map(|(i, o)| point(i as u32, *o, Some(4000.0))).collect();
            (store::RunPoints { run_id: id, label: Some(label.into()), repeats }, (id, Some(unit.to_string())))
        };
        let ((a, ua), (b, ub)) = (run(1, "a", [100.0, 101.0, 99.0], "FLOP"), run(2, "b", [90.0, 91.0, 89.0], "IOP"));
        let input = store::RegressionInput {
            workload_id: "w".into(),
            labels: Vec::new(),
            runs: vec![a, b],
            notes: Vec::new(),
            mixed: None,
            ops_unit: store::compare::MIXED_UNITS.into(),
            run_units: vec![ua, ub],
            run_scores: Vec::new(),
        };
        input.report(&RegressionParams::default())
    }

    #[test]
    fn regress_json_of_a_mixed_unit_report_has_per_config_units_and_no_verdict() {
        let r = mixed_regress_report();
        let v: Value = serde_json::from_str(&serde_json::to_string(&regress_json(&r)).unwrap()).unwrap();
        assert_eq!(v["ops_unit"], store::compare::MIXED_UNITS);
        assert_eq!(v["configs"][0]["ops_unit"], "FLOP");
        assert_eq!(v["configs"][1]["ops_unit"], "IOP");
        assert_eq!(v["configs"][0]["verdict"], "baseline");
        assert_eq!(v["configs"][1]["verdict"], "units_differ");
        assert_eq!(v["configs"][1]["verdict_text"], "units differ");
        assert_eq!(v["configs"][1]["vs_peak"], Value::Null);
        for key in ["first_regression", "peak_before_regression", "overall_peak"] {
            assert_eq!(v[key], Value::Null, "{key}");
        }
        let text = regress_text(&r);
        assert!(text.contains("units differ") && !text.contains(" *"), "{text}");
    }

    #[derive(clap::Parser)]
    struct T {
        #[command(flatten)]
        a: RegressArgs,
    }

    #[test]
    fn regress_args_parse() {
        use clap::Parser;
        let t = T::try_parse_from(["t", "--label", "a", "--label", "b", "--drop-pct", "3"]).unwrap();
        assert_eq!(t.a.labels, vec!["a", "b"]);
        assert_eq!(t.a.drop_pct, 3.0);
        assert_eq!(t.a.clock_tol_pct, 1.0);
        let d = T::try_parse_from(["t", "5", "6"]).unwrap();
        assert_eq!((d.a.run_ids, d.a.drop_pct, d.a.json), (vec![5, 6], 2.0, false));
    }

    #[test]
    fn regress_json_has_no_nan_and_parses_back() {
        let r = regress_report();
        let text = serde_json::to_string_pretty(&regress_json(&r)).unwrap();
        assert!(!text.contains("NaN") && !text.contains("inf"));
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["configs"].as_array().unwrap().len(), 3);
        assert_eq!(v["configs"][1]["verdict"], "regression_same_clock");
        assert_eq!(v["first_regression"], 1);
        assert_eq!(v["peak_before_regression"], 0);
        assert_eq!(v["peak_before_regression_label"], "a");
        assert_eq!(v["runs"][1]["repeats"][2]["ops_per_sec"], Value::Null);
        assert_eq!(v["runs"][2]["repeats"][0]["clock"], Value::Null);
        assert_eq!(v["runs"][2]["repeats"][0]["no_clock_reason"], "no_clock_channel");
        assert_eq!(v["runs"][0]["repeats"][0]["clock"]["mean_mhz"], 4000.0);
        assert_eq!(v["configs"][2]["clock_coverage"]["with_clock"], 0);
        assert_eq!(v["mixed"], Value::Null);
        assert_eq!(v["ops_unit"], "FLOP");
        assert_eq!((v["configs"][0]["score"].as_f64(), v["configs"][2]["score"].as_f64()), (Some(10_000.0), Some(8_000.0)));
    }

    #[test]
    fn regress_text_marks_peak_and_missing_clocks() {
        let t = regress_text(&regress_report());
        assert!(t.starts_with("Workload w — progression of 3 configs (drop ≥ 2 %, clock tolerance 1 %)"));
        assert!(t.contains("a *"), "{t}");
        assert!(t.contains("Peak before regression: a ("), "{t}");
        assert!(t.contains("first regression: b — REGRESSION (clock held or rose)"), "{t}");
        assert!(t.contains("run 3: no reference clock in 3/3 repeats (no clock sensor channel)"), "{t}");
        assert!(!t.contains("run 1:"));
        assert!(t.contains("score") && t.contains("10,000") && t.contains("100 FLOP/s"), "{t}");
        assert_eq!(t.matches(&store::score::reference_note()).count(), 1, "{t}");
        assert!(!t.contains("e+") && !t.contains("e2"), "{t}");
    }

    fn stats(mean: f64, samples: u32) -> store::ChannelStats {
        store::ChannelStats { mean, min: mean, max: mean, samples }
    }

    fn quality(core: u32, iterations: u64) -> store::CoreQuality {
        store::CoreQuality {
            core,
            l3: Some(0),
            iterations,
            busy_ns: iterations * 1_000_000_000,
            ops: iterations * 10,
            ops_per_sec: (iterations > 0).then_some(10.0),
            verify_errors: 0,
            verify_failures: 0,
            workload_errors: 0,
            hw_errors: 0,
            active_clock: None,
            req_clock: None,
            stretch_pct: None,
            vid: None,
            power: None,
            suspect: false,
        }
    }

    fn core_map_fixture() -> store::CoreMap {
        let mut errs = quality(0, 5);
        errs.verify_errors = 3;
        errs.verify_failures = 1;
        let mut stretched = quality(1, 5);
        stretched.active_clock = Some(stats(4800.0, 9));
        stretched.req_clock = Some(stats(5000.0, 9));
        stretched.stretch_pct = Some(4.0);
        stretched.vid = Some(stats(1.35, 9));
        stretched.power = Some(stats(11.0, 9));
        store::CoreMap {
            run_id: 7,
            workload_id: "cpu.mock".into(),
            pinning: Some("core_cycle".into()),
            interrupted: false,
            cores: vec![errs, stretched, quality(2, 0)],
            unattributed: store::Unattributed::default(),
            suspect_cores: Vec::new(),
            has_req_clock: true,
            skipped_events: 0,
        }
    }

    fn row_of<'a>(t: &'a str, core: &str) -> &'a str {
        t.lines().find(|l| l.split_whitespace().next() == Some(core)).unwrap_or_else(|| panic!("no row {core}: {t}"))
    }

    #[test]
    fn core_map_text_rows() {
        let t = core_map_text(&core_map_fixture(), "ops");
        assert!(t.starts_with("run 7 · cpu.mock · pinning core_cycle\n"), "{t}");
        assert!(t.contains("core  L3  verdict"), "{t}");
        assert!(row_of(&t, "0").contains("errors"), "{t}");
        let s = row_of(&t, "1");
        assert!(s.contains("stretched") && s.contains("+4.0") && s.contains("1.350") && s.contains("11.0"), "{s}");
        let n = row_of(&t, "2");
        assert!(n.contains("not tested") && !n.contains("0.0"), "{n}");
        assert!(!t.contains("unattributed") && !t.contains("suspect core") && !t.contains("stretch n/a"), "{t}");
        assert!(t.contains("flagged at >= 1.0 %"), "{t}");
    }

    #[test]
    fn core_map_text_notes() {
        let mut m = core_map_fixture();
        m.interrupted = true;
        m.suspect_cores = vec![1];
        m.cores[1].suspect = true;
        m.has_req_clock = false;
        m.unattributed = store::Unattributed { verify_errors: 2, workload_errors: 1, hw_errors: 4 };
        m.skipped_events = 2;
        let t = core_map_text(&m, "ops");
        assert!(t.lines().next().unwrap().ends_with(" · interrupted"), "{t}");
        assert!(t.contains("suspect core 1: the run was interrupted while this core was loaded"), "{t}");
        assert!(t.contains("unattributed: verify 2 · workload 1 · hardware 4 (memory/uncore or no core)"), "{t}");
        assert!(t.contains("stretch n/a: needs a requested-clock sensor"), "{t}");
        assert!(t.contains("2 error events could not be read and are not counted"), "{t}");
        assert!(row_of(&t, "1").contains("suspect"), "{t}");
    }

    #[test]
    fn core_map_text_zero_tested_suspect() {
        let mut m = core_map_fixture();
        m.interrupted = true;
        m.cores = vec![quality(0, 0), quality(1, 0)];
        m.cores[0].suspect = true;
        m.suspect_cores = vec![0];
        let t = core_map_text(&m, "ops");
        assert!(t.contains(&store::core_suspect_text(&[0]).unwrap()), "{t}");
        assert!(row_of(&t, "0").contains("suspect") && row_of(&t, "1").contains("not tested"), "{t}");
    }

    fn track_series(n: usize, overdue: bool) -> store::Series {
        use analysis::longitudinal::{LongParams, Point, analyze};
        let pts: Vec<Point> = (0..n)
            .map(|i| Point {
                run_id: i as i64 + 1,
                days: i as f64 * 7.0,
                ops_per_sec: 1000.0 - 25.0 * i as f64,
                clock_mhz: Some(5000.0),
                ops_per_mhz: Some(0.2),
                stretch_pct: None,
            })
            .collect();
        store::Series {
            workload_id: "cpu.mock".into(),
            config: "bench · threads 4".into(),
            hardware: store::HardwareKey { cpu: "CPU A (fam 25)".into(), bios: Some("v1".into()), board: None, memory: None },
            runs: pts
                .iter()
                .map(|p| store::SeriesRun {
                    run_id: p.run_id,
                    started_at: format!("2026-01-{:02}T12:00:00+00:00", 1 + p.days as u32),
                    point: p.clone(),
                    score: None,
                    score_caveats: Vec::new(),
                    headlines: Vec::new(),
                })
                .collect(),
            analysis: analyze(&pts, &LongParams::default()),
            last_run_age_days: 12.34,
            overdue,
            clock_note: None,
            link_note: None,
            thermal: vec![],
            role: None,
            headline_trends: Vec::new(),
        }
    }

    #[test]
    fn track_text_role_series_header() {
        let mut se = track_series(5, false);
        se.workload_id = "sys.power".into();
        se.role = Some(store::SeriesRole { role: "cpu".into(), workload: "cpu.fp64".into(), ops_unit: "ops".into() });
        let r = track_report(vec![se]);
        let t = track_text(&r, None);
        assert!(t.starts_with("sys.power [cpu: cpu.fp64, ops/s] · bench · threads 4\n"), "{t}");
        let j: Value = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(j["series"][0]["role"]["workload"], "cpu.fp64");
    }

    fn thermal_series(cs: &[f64]) -> store::ThermalSeries {
        use analysis::longitudinal::{LongParams, ThermalPoint, analyze_thermal};
        let runs: Vec<ThermalPoint> = cs
            .iter()
            .enumerate()
            .map(|(i, c)| ThermalPoint {
                run_id: i as i64 + 1,
                days: i as f64 * 3.0,
                c_per_w: *c,
                steady_temp_c: 40.0 + 100.0 * c,
                steady_power_w: Some(120.0),
                time_to_steady_s: Some(200.0),
            })
            .collect();
        store::ThermalSeries {
            subject: "CPU package".into(),
            analysis: analyze_thermal(&runs, &LongParams::default()),
            excluded: 1,
            runs,
        }
    }

    fn thermal_report() -> store::TrackReport {
        let mut se = track_series(5, false);
        se.thermal = vec![thermal_series(&[0.30, 0.33, 0.36, 0.40])];
        track_report(vec![se])
    }

    #[test]
    fn track_text_thermal_lines_and_verdict() {
        let r = thermal_report();
        let t = track_text(&r, Some(7.0));
        let metric = t.lines().find(|l| l.starts_with("  °C/W (CPU package) n 4")).unwrap_or_else(|| panic!("{t}"));
        assert!(metric.trim_end().ends_with("up"), "{t}");
        assert!(t.contains("    steady 80.0 °C at 120 W · °C/W 0.300 → 0.400\n"), "{t}");
        assert!(t.contains("    1 run(s) without a steady idle-baseline fit\n"), "{t}");
        assert!(t.contains("  => CPU package: COOLING DEGRADING: °C/W rising\n"), "{t}");
        // Metric lines come before the series verdict lines, the thermal verdict after them.
        let (m, v, tv) = (t.find("°C/W (CPU").unwrap(), t.find("  => DEGRADATION").unwrap(), t.find("=> CPU package").unwrap());
        assert!(m < v && v < tv, "{t}");
        let j: Value = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(j["series"][0]["thermal"][0]["subject"], "CPU package");
    }

    #[test]
    fn track_text_without_thermal_has_no_c_per_w_line() {
        let r = track_report(vec![track_series(5, false)]);
        let t = track_text(&r, Some(7.0));
        assert!(!t.contains("°C/W"), "{t}");
        let j: Value = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert!(j["series"][0].get("thermal").is_none());
    }

    fn track_report(series: Vec<store::Series>) -> store::TrackReport {
        store::TrackReport { label: "baseline".into(), series, notes: Vec::new(), skipped: vec!["run 9: unparseable started_at".into()] }
    }

    fn headline_trend(key: &str, name: &str, scores: &[f64], not_supported: bool) -> store::HeadlineTrend {
        use analysis::longitudinal::{LongParams, analyze_score};
        let pts: Vec<(f64, f64)> = scores.iter().enumerate().map(|(i, v)| (i as f64 * 7.0, *v)).collect();
        let (metric, verdict) = analyze_score(&pts, &LongParams::default());
        if not_supported {
            let metric = analysis::longitudinal::Metric { n: 0, trend: None, verdict: None };
            let (key, name, left_out) = (key.into(), name.into(), Vec::new());
            return store::HeadlineTrend { key, name, not_supported, metric, verdict: None, left_out };
        }
        let (key, name, left_out) = (key.into(), name.into(), Vec::new());
        store::HeadlineTrend { key, name, not_supported, metric, verdict: Some(verdict), left_out }
    }

    /// A bench.cpu series of five weekly runs: Single-thread falls (10,000 -> 9,500), Multi-thread is flat.
    fn bench_track_series(overdue: bool) -> store::Series {
        let mut se = track_series(5, overdue);
        se.workload_id = "bench.cpu".into();
        let single = [10_000.0, 9_900.0, 9_790.0, 9_700.0, 9_500.0];
        let multi = [20_000.0, 20_010.0, 19_990.0, 20_005.0, 19_995.0];
        for (i, run) in se.runs.iter_mut().enumerate() {
            let h = |key: &str, name: &str, v: f64| store::SeriesHeadline {
                key: key.into(),
                name: name.into(),
                score: Some(v),
                caveats: Vec::new(),
                not_supported: false,
                no_score: None,
            };
            run.headlines = vec![h("single", "Single-thread", single[i]), h("multi", "Multi-thread", multi[i])];
        }
        se.headline_trends = vec![
            headline_trend("single", "Single-thread", &single, false),
            headline_trend("multi", "Multi-thread", &multi, false),
        ];
        // The store draws no verdict from the summed ops/s of a benchmark.
        se.analysis.verdicts.clear();
        se
    }

    #[test]
    fn track_text_of_a_benchmark_shows_the_latest_headlines_and_one_trend_per_headline() {
        let mut se = bench_track_series(false);
        // Nothing derived from the summed ops/s is printed, not even a note about the clock behind ops per MHz.
        se.clock_note = Some("clock unknown".into());
        let last = se.runs.last_mut().unwrap();
        last.headlines[0].caveats = vec!["errors".into()];
        let t = track_text(&track_report(vec![se]), None);
        assert!(!t.contains("clock unknown") && !t.contains("note:"), "{t}");
        assert!(t.contains(" days) · latest Single-thread 9,500 * · Multi-thread 19,995\n"), "{t}");
        assert!(!t.contains("no ops/s trend"), "{t}");
        let lines: Vec<&str> = t.lines().collect();
        let at = lines.iter().position(|l| l.starts_with("  Single-thread ")).expect(&t);
        assert_eq!(lines[at], "  Single-thread n 5   -4.79 %      down", "{t}");
        assert!(lines[at + 1].starts_with("  Multi-thread  n 5   ") && lines[at + 1].ends_with("stable"), "{t}");
        assert_eq!(lines[at + 2], "  => Single-thread: score falling", "{t}");
        assert_eq!(lines[at + 3], "  => Multi-thread: stable", "{t}");
        assert!(!t.contains("ops/s  ") && !t.contains("clock MHz") && !t.contains("ops/MHz"), "{t}");
        assert_eq!(t.matches(&store::score::reference_note()).count(), 1, "{t}");
        assert_eq!(t.matches(store::score::CAVEAT_LEGEND).count(), 1, "{t}");
    }

    #[test]
    fn track_text_of_an_overdue_benchmark_series_prints_the_overdue_line() {
        let t = track_text(&track_report(vec![bench_track_series(true)]), Some(7.0));
        assert!(t.contains("  baseline overdue: last run 12.3 days ago (interval 7 days)\n"), "{t}");
        let t = track_text(&track_report(vec![bench_track_series(false)]), Some(7.0));
        assert!(!t.contains("baseline overdue"), "{t}");
    }

    #[test]
    fn track_text_shows_the_latest_score() {
        let mut se = track_series(5, false);
        let none = track_text(&track_report(vec![se.clone()]), None);
        assert!(!none.contains("latest score"));
        assert!(!none.contains(&store::score::reference_note()), "{none}");
        se.runs.last_mut().unwrap().score = Some(10_412.6);
        let t = track_text(&track_report(vec![se]), None);
        assert_eq!(t.matches(&store::score::reference_note()).count(), 1, "{t}");
        assert!(t.contains(" days) · latest score 10,413\n"), "{t}");
        assert!(!t.contains(store::score::CAVEAT_LEGEND), "{t}");
        let mut se = track_series(5, false);
        let last = se.runs.last_mut().unwrap();
        last.score = Some(9_592.0);
        last.score_caveats = vec!["custom settings".into()];
        let t = track_text(&track_report(vec![se]), None);
        assert!(t.contains(" days) · latest score 9,592 * (custom settings)\n"), "{t}");
        assert_eq!(t.matches(store::score::CAVEAT_LEGEND).count(), 1, "{t}");
    }

    #[test]
    fn caveated_group_is_marked_with_one_legend() {
        let mut r = report(&[(1, "x", &[100.0, 101.0, 99.0]), (2, "y", &[110.0, 111.0, 109.0])]);
        r.groups[1].score_caveats = vec!["errors".into(), "custom settings".into()];
        let text = render_text(&r);
        assert!(text.contains("11,000 *"), "{text}");
        assert_eq!(text.matches(store::score::CAVEAT_LEGEND).count(), 1, "{text}");
        assert!(text.contains("y: with caveats: errors, custom settings"), "{text}");
        assert_eq!(render_json(&r)["groups"][1]["score_caveats"], json!(["errors", "custom settings"]));
    }

    #[test]
    fn caveated_config_adds_the_legend_and_json_key() {
        let mut r = regress_report();
        r.config_score_caveats[1] = vec!["incomplete".into()];
        let t = regress_text(&r);
        assert!(t.contains("9,000 *"), "{t}");
        assert_eq!(t.matches(store::score::CAVEAT_LEGEND).count(), 1, "{t}");
        let v = regress_json(&r);
        assert_eq!(v["configs"][1]["score_caveats"], json!(["incomplete"]));
        assert_eq!(v["configs"][0]["score_caveats"], json!([]));
    }

    fn row_with(score: RunScore) -> RunRow {
        RunRow {
            id: 1,
            uuid: "u".into(),
            workload_id: "cpu.heat".into(),
            mode: "bench".into(),
            label: None,
            started_at: "2026-01-01T00:00:00+00:00".into(),
            status: Some("completed".into()),
            ops_per_sec_mean: None,
            repeat_ops_per_sec: vec![1.0],
            errors: Some(0),
            workload_version: "1.0.0".into(),
            score,
            ops_unit: None,
            ops_per_frame: None,
            headlines: Vec::new(),
        }
    }

    #[test]
    fn score_fields_carry_caveats_next_to_the_score() {
        use store::score::NotScored;
        let marked = RunScore::Scored {
            score: 9_000.0,
            repeat_scores: vec![9_000.0],
            ci95_half: None,
            caveats: vec![Caveat::Errors, Caveat::CustomSettings(vec!["isa avx2 (reference auto)".into()])],
        };
        let m = score_fields(&row_with(marked));
        assert_eq!(m["score"], json!(9_000.0));
        assert_eq!(m["score_note"], json!("errors, custom settings"));
        assert_eq!(m["score_caveats"], json!(["the run had errors", "custom settings: isa avx2 (reference auto)"]));
        let clean = score_fields(&row_with(scored_at(10_000.0)));
        assert_eq!(clean["score"], json!(10_000.0));
        assert!(clean["score_note"].is_null());
        assert_eq!(clean["score_caveats"], json!([]));
        let none = score_fields(&row_with(RunScore::NotScored(NotScored::NoData)));
        assert!(none["score"].is_null());
        assert_eq!(none["score_note"], json!("no data"));
        assert!(none.get("score_caveats").is_none());
    }

    #[test]
    fn track_text_overdue_and_header() {
        let t = track_text(&track_report(vec![track_series(5, true)]), Some(7.0));
        assert!(t.contains("cpu.mock · bench · threads 4"), "{t}");
        assert!(t.contains("hardware: CPU A (fam 25) · bios v1"), "{t}");
        assert!(t.contains("baseline overdue: last run 12.3 days ago (interval 7 days)"), "{t}");
        assert!(t.contains("DEGRADATION: throughput falling at the same clock"), "{t}");
        assert!(t.contains("run 9: unparseable started_at"), "{t}");
        let t = track_text(&track_report(vec![track_series(5, false)]), Some(7.0));
        assert!(!t.contains("baseline overdue"), "{t}");
    }

    #[test]
    fn track_empty_text_lists_skipped() {
        let t = track_empty_text(&track_report(Vec::new()));
        assert_eq!(t, "no usable runs with label baseline\nskipped:\n  run 9: unparseable started_at\n");
        let mut r = track_report(Vec::new());
        r.skipped.clear();
        assert_eq!(track_empty_text(&r), "no finished runs with label baseline\n");
    }

    #[test]
    fn track_text_insufficient_and_json() {
        let r = track_report(vec![track_series(2, false)]);
        let t = track_text(&r, None);
        assert!(t.contains("insufficient data: 2 runs, need 3"), "{t}");
        let v: Value = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(v["series"][0]["analysis"]["verdicts"][0]["insufficient"]["n"], 2);
    }

    /// Three finished bench.memory runs (ids 1 and 2 labelled "a", id 3 "b"), one a day apart, every part at its
    /// reference throughput.
    fn bench_store() -> Store {
        let def = analysis::bench::bench_def("bench.memory").unwrap();
        let mut store = Store::open_in_memory().unwrap();
        for (i, label) in ["a", "a", "b"].into_iter().enumerate() {
            let mut d = descriptor();
            d.id = "bench.memory".into();
            d.version = "1.0.0".into();
            d.ops_unit = "mixed".into();
            let mut spec = RunSpec::new("bench.memory", Mode::Bench);
            spec.label = Some(label.into());
            let mut rec = store.recorder();
            rec.record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now() - chrono::Duration::days(3 - i as i64),
                spec,
                descriptor: d,
                resolved_params: json!({}),
                threads: 1,
                channels: Vec::new(),
                system: engine::SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap();
            let repeats: Vec<RepeatSummary> = (0..3)
                .map(|n| {
                    let parts: Vec<engine::PartSummary> = def
                        .parts
                        .iter()
                        .map(|p| {
                            let (id, version, variant) = p.reference;
                            let row = analysis::score::reference_variant(id, version, variant).unwrap();
                            let ops_per_sec = row.ops_per_sec;
                            engine::PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec }
                        })
                        .collect();
                    let mut r = repeat(n, parts.iter().map(|p| p.ops_per_sec).sum());
                    r.parts = parts;
                    r
                })
                .collect();
            rec.record(&RunEvent::Finished(RunSummary {
                status: RunStatus::Completed,
                wall_ns: 20,
                iterations: 6,
                errors: 0,
                repeats,
                failure: None,
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: Vec::new(),
                abort: None,
                abandoned_workers: 0,
            }))
            .unwrap();
            rec.finish().unwrap();
        }
        store
    }

    /// The summed-rate keys of a benchmark's JSON are null (the keys stay), its scores and headlines are still there.
    #[test]
    fn a_benchmark_run_has_null_summed_rates_in_show_and_history_json() {
        let store = bench_store();
        let v = run_json(&store.get_run(1).unwrap(), store.run_counts(1).unwrap());
        for k in ["ops_per_sec_mean", "ops_per_sec"] {
            assert!(v.get(k).is_some_and(Value::is_null), "{k}: {v}");
        }
        assert!(v["score"].is_number() && v["headlines"].as_array().is_some_and(|h| h.len() == 2), "{v}");
        assert_eq!(v["parts"].as_array().map(Vec::len), Some(4));
        assert!(v["parts"][0]["ops_per_sec"].is_number());
        // The stored record is not touched.
        assert!(v["summary"]["repeats"][0]["ops_per_sec"].is_number(), "{v}");
        let h = history_json(&store.list_runs(10).unwrap());
        assert!(h.as_array().unwrap().iter().all(|r| r.get("ops_per_sec").is_some_and(Value::is_null)));
        assert!(h[0]["score"].is_number() && h[0]["headlines"].is_array());
        // Any other workload keeps its numbers.
        let plain = populated();
        let v = run_json(&plain.get_run(1).unwrap(), plain.run_counts(1).unwrap());
        assert!(v["ops_per_sec_mean"].is_number() && v["ops_per_sec"]["n"] == json!(2), "{v}");
        assert!(history_json(&plain.list_runs(10).unwrap())[1]["ops_per_sec"]["mean"].is_number());
    }

    #[test]
    fn a_benchmark_comparison_has_null_summed_rates_in_json_and_keeps_the_headlines() {
        let store = bench_store();
        let req = CompareRequest { labels: vec!["a".into(), "b".into()], ..CompareRequest::default() };
        let r = store.compare(&req).unwrap();
        // The store computed numbers; the JSON does not carry them.
        assert!(r.groups[0].group.stats.is_some() && !r.groups[0].run_means.is_empty());
        let j = render_json(&r);
        for g in j["groups"].as_array().unwrap() {
            for k in ["samples", "stats", "vs_baseline"] {
                assert!(g.get(k).is_some_and(Value::is_null), "{k}: {g}");
            }
            for m in g["run_means"].as_array().unwrap() {
                assert!(m["run_id"].is_number() && m["mean"].is_null(), "{g}");
            }
            assert!(g["score"].is_number() && g["headlines"][0]["score"].is_number(), "{g}");
        }
        assert!(j["groups"][1]["headlines"][0]["vs_baseline"].is_object(), "{j}");
        // Any other workload keeps its numbers.
        let p = render_json(&report(&[(1, "x", &[1.0, 2.0]), (2, "y", &[1.0, 3.0])]));
        let (g, m) = (&p["groups"][0], &p["groups"][0]["run_means"]);
        assert!(g["samples"].is_array() && g["stats"]["mean"].is_number() && m.is_array());
        assert!(p["groups"][1]["vs_baseline"].is_object());
    }

    #[test]
    fn a_benchmark_series_has_null_summed_rates_and_its_headline_trends_in_track_json() {
        let store = bench_store();
        let req = store::TrackRequest {
            label: "a".into(),
            workload_id: None,
            mode: None,
            include_failed: false,
            last: 0,
            max_age_days: None,
            now: chrono::Utc::now(),
        };
        let report = store.track(&req, &analysis::longitudinal::LongParams::default()).unwrap();
        assert_eq!(report.series.len(), 1);
        let v = serde_json::to_value(track_masked(&report)).unwrap();
        let runs = v["series"][0]["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 2);
        for run in runs {
            assert!(run["point"]["ops_per_sec"].is_null() && run["point"]["ops_per_mhz"].is_null(), "{run}");
            assert!(run["point"]["days"].is_number(), "{run}");
            assert!(run["headlines"].as_array().is_some_and(|h| h.len() == 2), "{run}");
        }
        // Each headline has its own trend (two runs: too few for a verdict); the keys are those of the headlines.
        let trends = v["series"][0]["headline_trends"].as_array().unwrap();
        assert_eq!(trends.len(), 2);
        assert_eq!((trends[0]["key"].as_str(), trends[0]["name"].as_str()), (Some("bandwidth"), Some("Bandwidth")));
        assert_eq!(trends[1]["key"], "latency");
        assert_eq!(trends[0]["verdict"]["insufficient"]["n"], 2);
        assert_eq!((trends[0]["not_supported"].as_bool(), trends[0]["metric"]["n"].as_u64()), (Some(false), Some(2)));
        // Any other workload keeps its numbers.
        let plain = track_report(vec![track_series(3, false)]);
        let v = serde_json::to_value(track_masked(&plain)).unwrap();
        assert!(v["series"][0].get("headline_trends").is_none(), "{}", v["series"][0]);
        assert!(v["series"][0]["runs"][0]["point"]["ops_per_sec"].is_number());
        assert!(v["series"][0]["runs"][0]["point"]["ops_per_mhz"].is_number());
        // The text of a report that has no benchmark is the one of the unmasked report, key order included.
        assert_eq!(
            serde_json::to_string_pretty(&track_masked(&plain)).unwrap(),
            serde_json::to_string_pretty(&plain).unwrap()
        );
    }

    #[test]
    fn a_benchmark_export_leaves_the_summed_rate_cells_empty() {
        let store = bench_store();
        let csv = export_string(&store, &[1], ExportFormat::Csv, ExportWhat::Summary);
        let head: Vec<&str> = csv.lines().next().unwrap().split(',').collect();
        let cells: Vec<&str> = csv.lines().nth(1).unwrap().split(',').collect();
        assert_eq!(head.len(), cells.len(), "{csv}");
        for k in ["ops_per_sec_mean", "ops_per_sec_stddev", "ci95_low", "ci95_high", "cv_pct"] {
            let i = head.iter().position(|h| *h == k).unwrap();
            assert_eq!(cells[i], "", "{k}: {csv}");
        }
        let at = |k: &str| cells[head.iter().position(|h| *h == k).unwrap()];
        assert_eq!((at("ops_unit"), at("repeats")), ("mixed", "3"));
        assert!(!at("score").is_empty(), "{csv}");

        let csv = export_string(&store, &[1], ExportFormat::Csv, ExportWhat::Repeats);
        let head: Vec<&str> = csv.lines().next().unwrap().split(',').collect();
        assert_eq!(csv.lines().count(), 4, "{csv}");
        for line in csv.lines().skip(1) {
            let cells: Vec<&str> = line.split(',').collect();
            assert_eq!(head.len(), cells.len(), "{line}");
            for k in ["ops", "ops_per_sec", "ops_per_mhz"] {
                assert_eq!(cells[head.iter().position(|h| *h == k).unwrap()], "", "{k}: {line}");
            }
            // A benchmark repeat has no score of its own against one part's reference row.
            assert_eq!(cells[head.iter().position(|h| *h == "score").unwrap()], "", "{line}");
            for k in ["wall_ns", "busy_ns", "bytes", "iterations", "errors"] {
                assert!(!cells[head.iter().position(|h| *h == k).unwrap()].is_empty(), "{k}: {line}");
            }
        }
        let json = export_string(&store, &[1], ExportFormat::Json, ExportWhat::Repeats);
        let v: Value = serde_json::from_str(&json).unwrap();
        for k in ["ops", "ops_per_sec", "ops_per_mhz"] {
            assert!(v[0].get(k).is_some_and(Value::is_null), "{k}: {}", v[0]);
        }
        assert!(v[0]["bytes"].is_number() && v[0]["wall_ns"].is_number());
        let json = export_string(&store, &[1], ExportFormat::Json, ExportWhat::Summary);
        let v: Value = serde_json::from_str(&json).unwrap();
        assert!(v[0]["ops_per_sec_mean"].is_null() && v[0]["score"].is_number());

        // Any other workload keeps its numbers.
        let plain = populated();
        let csv = export_string(&plain, &[1], ExportFormat::Csv, ExportWhat::Repeats);
        let cells: Vec<&str> = csv.lines().nth(1).unwrap().split(',').collect();
        // The label "a,b" is quoted and splits in two here: ops and ops_per_sec are one column further right.
        assert_eq!((cells[6], cells[8]), ("5", "100"), "{csv}");
    }

    #[test]
    fn a_benchmark_core_map_has_no_throughput_column() {
        let mut m = core_map_fixture();
        m.workload_id = "cpu.heat".into();
        let plain = core_map_text(&m, "ops");
        assert!(plain.contains("busy s  throughput  verify") && row_of(&plain, "1").contains("10.0 ops/s"), "{plain}");
        m.workload_id = "bench.cpu".into();
        let t = core_map_text(&m, "ops");
        let tail = "busy s  verify  wl err  hw err  active MHz  req MHz  stretch %  VID V  power W  samples";
        assert!(t.contains(tail), "{t}");
        assert!(!t.contains("throughput") && !t.contains("ops/s"), "{t}");
        // Every other column and note is the one of the other table.
        assert_eq!(t.lines().count(), plain.lines().count());
        let s = row_of(&t, "1");
        assert!(s.contains("stretched") && s.contains("+4.0") && s.contains("1.350") && s.contains("11.0"), "{s}");
        assert!(row_of(&t, "0").contains("errors") && row_of(&t, "2").contains("not tested"), "{t}");
        assert!(t.contains("flagged at >= 1.0 %"), "{t}");
        // A plugin id that only looks like a benchmark is not one.
        m.workload_id = "bench.x".into();
        assert_eq!(core_map_text(&m, "ops").lines().nth(1), plain.lines().nth(1));
    }

    #[test]
    fn track_text_of_a_benchmark_without_any_supported_part_reads_not_supported_per_headline() {
        let mut se = track_series(5, false);
        se.workload_id = "bench.gpu".into();
        let hl = |name: &str, score: Option<f64>, not_supported: bool| store::SeriesHeadline {
            key: name.to_lowercase(),
            name: name.into(),
            score,
            caveats: Vec::new(),
            not_supported,
            no_score: None,
        };
        se.runs.last_mut().unwrap().headlines = vec![hl("Compute", None, true), hl("Ray tracing", None, true)];
        se.headline_trends = vec![
            headline_trend("compute", "Compute", &[], true),
            headline_trend("ray tracing", "Ray tracing", &[], true),
        ];
        se.analysis.verdicts.clear();
        let t = track_text(&track_report(vec![se.clone()]), None);
        assert!(t.contains(" days) · latest not supported\n"), "{t}");
        assert!(!t.contains("n/s"), "{t}");
        // A headline no run supports has a line that says so and no verdict.
        assert!(t.contains("\n  Compute       not supported\n  Ray tracing   not supported\n"), "{t}");
        assert!(!t.contains("=>"), "{t}");
        // One supported headline keeps the per-headline forms.
        let (compute, ray) = (hl("Compute", Some(10_000.0), false), hl("Ray tracing", None, true));
        se.runs.last_mut().unwrap().headlines = vec![compute, ray];
        let t = track_text(&track_report(vec![se]), None);
        assert!(t.contains(" · latest Compute 10,000 · Ray tracing n/s\n"), "{t}");
    }

    #[test]
    fn track_text_names_the_runs_left_out_of_a_headline_trend() {
        let left = |run_id: i64, reason: &str| store::LeftOutRun { run_id, reason: reason.into() };
        let mut se = bench_track_series(false);
        let plain = track_text(&track_report(vec![se.clone()]), None);
        assert!(!plain.contains("left out"), "{plain}");
        se.headline_trends[0].left_out = vec![left(12, "no data"), left(15, "not supported")];
        se.headline_trends[1].left_out = vec![left(15, "no reference (v2)")];
        let t = track_text(&track_report(vec![se.clone()]), None);
        let want = "                left out: 2 runs without a score: run 12 (no data), run 15 (not supported)\n";
        let line = "left out: 2 runs without a score: run 12 (no data), run 15 (not supported)";
        assert_eq!(t.matches(line).count(), 1, "{t}");
        assert!(t.contains(want), "{t}");
        assert!(t.contains("                left out: 1 run without a score: run 15 (no reference (v2))\n"), "{t}");
        // The trend line, the verdict lines and everything else are those of the report without left-out runs.
        let strip = |s: &str| s.lines().filter(|l| !l.contains("left out")).collect::<Vec<_>>().join("\n");
        assert_eq!(strip(&t), strip(&plain));
        let lines: Vec<&str> = t.lines().collect();
        let at = lines.iter().position(|l| l.starts_with("  Single-thread ")).expect(&t);
        assert_eq!(lines[at + 1], want.trim_end_matches('\n'), "{t}");
        // JSON: `left_out` appears only on the trend that has it.
        se.headline_trends[1].left_out.clear();
        let v = serde_json::to_value(track_masked(&track_report(vec![se]))).unwrap();
        let trends = &v["series"][0]["headline_trends"];
        let want = json!([{"run_id": 12, "reason": "no data"}, {"run_id": 15, "reason": "not supported"}]);
        assert_eq!(trends[0]["left_out"], want);
        assert!(trends[1].get("left_out").is_none(), "{}", trends[1]);
        assert!(v["series"][0]["runs"][0]["headlines"][0].get("no_score").is_none());
    }

    #[test]
    fn summary_csv_names_the_parts_a_time_limit_left_unfinished() {
        let limit = "Time limit reached: the 30 s allowed for one repeat ended before these parts finished: Read (cut \
                     short), Copy. Their scores are missing or come from a shortened measurement.";
        let mut store = Store::open_in_memory().unwrap();
        for (status, failure) in [
            (RunStatus::Failed, Some(workload_api::WlError::new(workload_api::ErrorKind::Resource, limit))),
            (RunStatus::Completed, None),
            (RunStatus::Failed, Some(workload_api::WlError::new(workload_api::ErrorKind::Resource, "out of memory"))),
            (RunStatus::Failed, Some(workload_api::WlError::new(workload_api::ErrorKind::Internal, limit))),
        ] {
            let mut rec = store.recorder();
            rec.record(&started("x")).unwrap();
            rec.record(&RunEvent::Finished(RunSummary {
                status,
                wall_ns: 20,
                iterations: 2,
                errors: 0,
                repeats: vec![repeat(0, 100.0)],
                failure,
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: Vec::new(),
                abort: None,
                abandoned_workers: 0,
            }))
            .unwrap();
            rec.finish().unwrap();
        }
        let s = export_string(&store, &[1, 2, 3, 4], ExportFormat::Csv, ExportWhat::Summary);
        let lines: Vec<&str> = s.lines().collect();
        assert!(lines[0].ends_with(",score,unfinished_parts"), "{s}");
        assert_eq!(lines.len(), 5, "{s}");
        assert!(lines[1].ends_with(",Read (cut short); Copy"), "{s}");
        // Only a time-limit failure names parts; every other run has an empty last cell and the same number of cells.
        for line in &lines[2..] {
            assert!(line.ends_with(","), "{line}");
        }
        for line in &lines {
            assert_eq!(line.split(',').count(), lines[0].split(',').count(), "{line}");
        }
    }

    fn bench_head(key: &str, name: &str, score: store::score::RunScore) -> store::score::Headline {
        store::score::Headline { key: key.into(), name: name.into(), in_overall: true, score }
    }

    fn scored_of(repeats: &[f64], caveats: Vec<Caveat>) -> RunScore {
        let score = repeats.iter().sum::<f64>() / repeats.len() as f64;
        RunScore::Scored { score, repeat_scores: repeats.to_vec(), ci95_half: None, caveats }
    }

    fn bench_run(id: i64, label: &str, single: RunScore, multi: RunScore) -> store::BenchRun {
        store::BenchRun {
            run_id: id,
            label: Some(label.into()),
            headlines: vec![bench_head("single", "Single-thread", single), bench_head("multi", "Multi-thread", multi)],
        }
    }

    fn bench_regress_report(runs: Vec<store::BenchRun>) -> store::BenchRegressionReport {
        let input = store::BenchRegressionInput {
            workload_id: "bench.cpu".into(),
            labels: Vec::new(),
            runs,
            notes: Vec::new(),
            mixed: None,
        };
        input.report(&RegressionParams::default())
    }

    const MULTI_FLAT: [f64; 3] = [20_010.0, 19_990.0, 20_000.0];

    #[test]
    fn bench_regress_text_has_one_table_per_headline() {
        let multi = || scored_of(&MULTI_FLAT, Vec::new());
        let r = bench_regress_report(vec![
            bench_run(1, "before", scored_of(&[10_100.0, 10_120.0, 10_140.0], Vec::new()), multi()),
            bench_run(2, "after", scored_of(&[9_680.0, 9_700.0, 9_720.0], Vec::new()), multi()),
        ]);
        let want = "Benchmark bench.cpu — headline scores of 2 configs (drop ≥ 2 %)\n\
\n\
Single-thread\n\
\x20 Config    n  score ± 95% CI  Δ score vs peak %  verdict\n\
\x20 before *  3    10,120 ±0.5%                  —  baseline\n\
\x20 after     3     9,700 ±0.5%              -4.15  regression\n\
\x20 Peak before regression: before (10,120); first regression: after — regression\n\
\n\
Multi-thread\n\
\x20 Config  n  score ± 95% CI  Δ score vs peak %  verdict\n\
\x20 before  3    20,000 ±0.1%                  —  baseline\n\
\x20 after   3    20,000 ±0.1%              +0.00  no significant change\n\
\x20 No regression detected; peak: before\n";
        let t = bench_regress_text(&r);
        assert_eq!(t, format!("{want}{}\n", store::score::reference_note()), "{t}");
        assert!(!t.contains("clock") && !t.contains("Overall"), "{t}");
    }

    #[test]
    fn bench_regress_text_shows_skipped_configs_and_the_caveats_of_a_label_once() {
        let multi = |c: Vec<Caveat>| scored_of(&MULTI_FLAT, c);
        let not_supported = RunScore::NotScored(NotScored::NotSupported { parts: vec!["Single-thread".into()] });
        let r = bench_regress_report(vec![
            bench_run(1, "a", scored_of(&[9_980.0, 10_000.0, 10_020.0], Vec::new()), multi(Vec::new())),
            bench_run(2, "b", not_supported, multi(vec![Caveat::Errors, Caveat::Unfinished])),
        ]);
        let t = bench_regress_text(&r);
        let lines: Vec<&str> = t.lines().collect();
        assert!(lines.contains(&"  b       0               —                  —  skipped (not supported)"), "{t}");
        assert_eq!(lines.iter().filter(|l| **l == "  No regression detected; peak: a").count(), 2, "{t}");
        assert!(lines.contains(&"  b       3  20,000 * ±0.1%              +0.00  no significant change"), "{t}");
        assert_eq!(t.matches(CAVEAT_LEGEND).count(), 1, "{t}");
        assert_eq!(t.matches("  b: with caveats: errors, incomplete\n").count(), 1, "{t}");
        assert_eq!(t.matches(&store::score::reference_note()).count(), 1, "{t}");
    }

    #[test]
    fn bench_regress_json_parses_back_with_verdict_keys_and_no_nan() {
        let multi = || scored_of(&MULTI_FLAT, Vec::new());
        let not_supported = RunScore::NotScored(NotScored::NotSupported { parts: vec!["Single-thread".into()] });
        let r = bench_regress_report(vec![
            bench_run(1, "before", scored_of(&[10_100.0, 10_120.0, 10_140.0], Vec::new()), multi()),
            bench_run(2, "after", scored_of(&[9_680.0, 9_700.0, 9_720.0], Vec::new()), multi()),
            bench_run(3, "skipped", not_supported, multi()),
        ]);
        let text = serde_json::to_string_pretty(&bench_regress_json(&r)).unwrap();
        assert!(!text.contains("NaN") && !text.contains("inf"), "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!((v["workload_id"].as_str(), v["params"]["drop_pct"].as_f64()), (Some("bench.cpu"), Some(2.0)));
        assert!(v["params"].get("clock_tol_pct").is_none() && v.get("configs").is_none());
        let heads = v["headlines"].as_array().unwrap();
        assert_eq!(heads.iter().map(|h| h["name"].as_str().unwrap()).collect::<Vec<_>>(), ["Single-thread", "Multi-thread"]);
        let single = &heads[0];
        let verdicts: Vec<&str> = single["configs"].as_array().unwrap().iter().map(|c| c["verdict"].as_str().unwrap()).collect();
        assert_eq!(verdicts, ["baseline", "regression", "skipped_not_supported"]);
        assert_eq!(single["key"], "single");
        assert_eq!(single["configs"][1]["verdict_text"], "regression");
        assert_eq!((single["configs"][1]["n"].as_u64(), single["configs"][1]["score"].as_f64()), (Some(3), Some(9_700.0)));
        assert!(single["configs"][1]["vs_peak_pct"].as_f64().is_some_and(|d| (d + 4.15).abs() < 0.01), "{single}");
        assert!(single["configs"][1]["ci95_half"].as_f64().is_some_and(|c| c > 0.0 && c < 100.0));
        assert_eq!(single["configs"][1]["run_ids"], json!([2]));
        assert_eq!(single["configs"][0]["vs_peak_pct"], Value::Null);
        assert_eq!(single["configs"][2]["not_supported"], true);
        assert_eq!((single["configs"][1]["no_score"].clone(), single["configs"][2]["no_score"].clone()), (Value::Null, Value::Null));
        assert_eq!((single["configs"][2]["score"].clone(), single["configs"][2]["n"].clone()), (Value::Null, json!(0)));
        assert_eq!(single["configs"][2]["ci95_half"], Value::Null);
        assert_eq!((single["first_regression"].as_u64(), single["peak_before_regression_label"].as_str()), (Some(1), Some("before")));
        assert_eq!(single["first_regression_label"], "after");
        assert_eq!(single["summary"], "Peak before regression: before (10,120); first regression: after — regression");
        assert_eq!(heads[1]["first_regression"], Value::Null);
        assert_eq!(v["runs"][2], json!({"run_id": 3, "label": "skipped"}));
        assert_eq!(v["mixed"], Value::Null);
        assert_eq!(v["notes"], json!([]));
    }

    #[test]
    fn bench_regress_names_a_label_without_a_score_in_text_and_json() {
        let multi = || scored_of(&MULTI_FLAT, Vec::new());
        let no_data = RunScore::NotScored(NotScored::NoData);
        let reason = NotScored::NoData.short();
        let r = bench_regress_report(vec![
            bench_run(1, "a", scored_of(&[9_980.0, 10_000.0, 10_020.0], Vec::new()), multi()),
            bench_run(2, "b", no_data, multi()),
        ]);
        let t = bench_regress_text(&r);
        assert!(t.lines().any(|l| l.ends_with(&format!("  no score ({reason})"))), "{t}");
        assert!(t.contains(&format!("  No regression detected; peak: a; no score: b ({reason})\n")), "{t}");
        let v = bench_regress_json(&r);
        let single = &v["headlines"][0];
        assert_eq!((single["configs"][0]["no_score"].clone(), single["configs"][1]["no_score"].clone()), (Value::Null, json!(reason)));
        assert_eq!((single["configs"][1]["verdict"].as_str(), single["configs"][1]["n"].as_u64()), (Some("no_score"), Some(0)));
        assert_eq!(single["configs"][1]["verdict_text"], format!("no score ({reason})"));
        assert_eq!(single["summary"], format!("No regression detected; peak: a; no score: b ({reason})"));
    }

    fn regress_args(labels: &[&str], json: bool) -> RegressArgs {
        RegressArgs {
            run_ids: Vec::new(),
            workload: None,
            labels: labels.iter().map(|l| l.to_string()).collect(),
            mode: None,
            include_failed: false,
            allow_mixed: false,
            drop_pct: 2.0,
            clock_tol_pct: 1.0,
            json,
        }
    }

    #[test]
    fn regress_of_benchmark_runs_succeeds_in_text_and_json() {
        let store = bench_store();
        // Runs 1 and 2 are labelled "a", run 3 "b": a report, not a refusal.
        assert!(run_regress(&store, &regress_args(&["a", "b"], false)).is_ok());
        assert!(run_regress(&store, &regress_args(&["a", "b"], true)).is_ok());
        let any = store.any_regression_input(&CompareRequest {
            labels: vec!["a".into(), "b".into()],
            ..CompareRequest::default()
        });
        match any.unwrap() {
            store::AnyRegressionInput::Bench(b) => {
                let r = b.report(&RegressionParams::default());
                assert_eq!(r.headlines.len(), 2);
                assert!(bench_regress_text(&r).starts_with("Benchmark bench.memory — headline scores of 2 configs"));
            }
            other => panic!("{other:?}"),
        }
        // A stress workload still takes the old path.
        assert!(run_regress(&populated(), &regress_args(&[], false)).is_ok());
    }

    #[test]
    fn report_compare_of_benchmarks_has_the_per_headline_section() {
        use crate::report_cmd::{FormatArg, OutArgs, ReportCmd, ReportCompareArgs, run_report};
        let store = bench_store();
        let dir = std::env::temp_dir().join(format!("sb-report-bench-{}", uuid::Uuid::new_v4()));
        let args = |no_regress: bool, file: &str| {
            ReportCmd::Compare(ReportCompareArgs {
                run_ids: Vec::new(),
                workload: None,
                labels: vec!["a".into(), "b".into()],
                mode: None,
                baseline: None,
                baseline_run: None,
                include_failed: false,
                allow_mixed: false,
                drop_pct: 2.0,
                clock_tol_pct: 1.0,
                no_regress,
                out: OutArgs { format: FormatArg::Md, out: Some(dir.join(file)) },
            })
        };
        run_report(&store, &args(false, "with.md")).unwrap();
        run_report(&store, &args(true, "without.md")).unwrap();
        let with = std::fs::read_to_string(dir.join("with.md")).unwrap();
        let without = std::fs::read_to_string(dir.join("without.md")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(with.contains("Peak before regression (headline scores)"), "{with}");
        assert!(with.contains("Bandwidth") && with.contains("Latency") && with.contains("baseline"), "{with}");
        assert!(!with.contains("clock tolerance"), "{with}");
        assert!(without.contains("Headline scores") && !without.contains("Peak before regression"), "{without}");
    }

    #[test]
    fn track_args_defaults() {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct W {
            #[command(flatten)]
            a: TrackArgs,
        }
        let w = W::try_parse_from(["t"]).unwrap();
        assert_eq!((w.a.label.as_str(), w.a.last, w.a.max_age_days), ("baseline", 30, 7.0));
        assert_eq!(w.a.cooling_pct, 10.0);
    }
}
