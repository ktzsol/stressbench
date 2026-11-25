//! `compare` and `export` commands, plus the JSON shapes shared with `show` and `history`.

use crate::ModeArg;
use analysis::{ConfigGroup, SampleStats, Welch, group_by_label, sample_stats, welch};
use clap::{Args, ValueEnum};
use engine::RunSpec;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::fmt::Display;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use store::{RunDetail, RunFilter, RunRow, Store, StoreError};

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

fn msg<T>(s: impl Into<String>) -> Result<T, ReportError> {
    Err(ReportError::Msg(s.into()))
}

/// JSON object describing one stored run (shared by `show` and `export --what summary`).
pub fn run_json(d: &RunDetail) -> Value {
    fn parse_or_string(s: &str) -> Value {
        serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_string()))
    }
    json!({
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
        "system": d.system_json.as_deref().map(parse_or_string),
        "affinity": d.affinity_json.as_deref().map(parse_or_string),
        "iteration_count": d.iteration_count,
        "telemetry_count": d.telemetry_count,
        "event_count": d.event_count,
    })
}

/// JSON array for `history --json`.
pub fn history_json(runs: &[RunRow]) -> Value {
    Value::Array(
        runs.iter()
            .map(|r| {
                json!({
                    "id": r.id,
                    "uuid": r.uuid,
                    "workload_id": r.workload_id,
                    "mode": r.mode,
                    "label": r.label,
                    "started_at": r.started_at,
                    "status": r.status,
                    "errors": r.errors,
                    "ops_per_sec": sample_stats(&r.repeat_ops_per_sec),
                })
            })
            .collect(),
    )
}

// ===== compare =====

/// Arguments of `compare`.
#[derive(Args)]
pub struct CompareArgs {
    /// Run ids to compare (omit to select by filters).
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
    /// Label of the baseline configuration (default: the first group).
    #[arg(long)]
    pub baseline: Option<String>,
    /// Include failed and cancelled runs.
    #[arg(long)]
    pub include_failed: bool,
    /// Compare runs even if their mode, threads, pinning, cores or params differ.
    #[arg(long)]
    pub allow_mixed: bool,
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

/// One compared configuration.
struct GroupReport {
    group: ConfigGroup,
    run_means: Vec<(i64, f64)>,
    errors: i64,
    vs_baseline: Option<Welch>,
}

/// Result of grouping and testing the selected runs.
struct Report {
    workload_id: String,
    baseline: usize,
    groups: Vec<GroupReport>,
    notes: Vec<String>,
}

/// Configuration fields that must match for runs to be comparable.
#[derive(Debug, Clone, PartialEq)]
struct ConfigKey {
    mode: String,
    threads: Value,
    params: Value,
    pinning: Value,
    cores: Value,
}

impl ConfigKey {
    fn diff(&self, o: &Self) -> Vec<&'static str> {
        let mut d = Vec::new();
        if self.mode != o.mode {
            d.push("mode");
        }
        if self.threads != o.threads {
            d.push("threads");
        }
        if self.pinning != o.pinning {
            d.push("pinning");
        }
        if self.cores != o.cores {
            d.push("cores");
        }
        if self.params != o.params {
            d.push("params");
        }
        d
    }
}

fn config_key(d: &RunDetail) -> ConfigKey {
    match serde_json::from_str::<RunSpec>(&d.spec_json) {
        Ok(spec) => ConfigKey {
            mode: d.row.mode.clone(),
            threads: json!(spec.threads),
            params: serde_json::from_str(&d.resolved_params_json).unwrap_or_else(|_| Value::String(d.resolved_params_json.clone())),
            pinning: serde_json::to_value(spec.pinning).unwrap_or(Value::Null),
            cores: json!(spec.cores),
        },
        Err(_) => ConfigKey {
            mode: d.row.mode.clone(),
            threads: Value::Null,
            params: Value::String(format!("unparseable spec run {}", d.row.id)),
            pinning: Value::Null,
            cores: Value::Null,
        },
    }
}

/// Describes the differences if the runs do not share one configuration key.
fn mixed_description(keys: &[(i64, ConfigKey)]) -> Option<String> {
    let mut distinct: Vec<(&ConfigKey, Vec<i64>)> = Vec::new();
    for (id, k) in keys {
        match distinct.iter_mut().find(|(dk, _)| *dk == k) {
            Some((_, ids)) => ids.push(*id),
            None => distinct.push((k, vec![*id])),
        }
    }
    if distinct.len() < 2 {
        return None;
    }
    let ids = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(",");
    let mut s = String::from("runs have differing configurations:");
    s.push_str(&format!("\n  runs {}: first configuration", ids(&distinct[0].1)));
    for (k, v) in &distinct[1..] {
        s.push_str(&format!("\n  runs {}: differs in {}", ids(v), k.diff(distinct[0].0).join(", ")));
    }
    Some(s)
}

/// Picks the candidate runs, sorted by id.
fn select(store: &Store, a: &CompareArgs) -> Result<Vec<RunRow>, ReportError> {
    let mut rows = if a.run_ids.is_empty() {
        let f = RunFilter {
            workload_id: a.workload.clone(),
            mode: a.mode.map(|m| m.as_str().to_string()),
            finished_only: true,
            ..RunFilter::default()
        };
        let mut rows = store.list_runs_filtered(&f)?;
        if !a.labels.is_empty() {
            rows.retain(|r| r.label.as_ref().is_some_and(|l| a.labels.contains(l)));
        }
        rows
    } else {
        if a.workload.is_some() || !a.labels.is_empty() || a.mode.is_some() {
            return msg("pass either run ids or filters");
        }
        let mut ids: Vec<i64> = Vec::new();
        for id in &a.run_ids {
            if !ids.contains(id) {
                ids.push(*id);
            }
        }
        store.get_runs(&ids)?
    };
    rows.sort_by_key(|r| r.id);
    Ok(rows)
}

/// Drops unfinished runs and (unless `include_failed`) failed/cancelled ones, with one note per dropped run.
fn drop_unusable(rows: Vec<RunRow>, include_failed: bool) -> (Vec<RunRow>, Vec<String>) {
    let mut kept = Vec::new();
    let mut notes = Vec::new();
    for r in rows {
        match r.status.as_deref() {
            None => notes.push(format!("note: run {} dropped: unfinished", r.id)),
            Some(s @ ("failed" | "cancelled")) if !include_failed => {
                notes.push(format!("note: run {} dropped: status {s} (use --include-failed)", r.id));
            }
            Some(_) => kept.push(r),
        }
    }
    (kept, notes)
}

fn single_workload(rows: &[RunRow]) -> Result<(), ReportError> {
    let mut ids: Vec<&str> = Vec::new();
    for r in rows {
        if !ids.contains(&r.workload_id.as_str()) {
            ids.push(&r.workload_id);
        }
    }
    if ids.len() > 1 {
        return msg(format!("runs span multiple workloads ({}); pass --workload", ids.join(", ")));
    }
    Ok(())
}

/// Groups `rows` (non-empty, one workload) by label, orders groups by `labels`, picks the baseline and tests the rest.
fn build_report(rows: &[RunRow], labels: &[String], baseline: Option<&str>) -> Result<Report, ReportError> {
    let input: Vec<(i64, Option<String>, Vec<f64>)> =
        rows.iter().map(|r| (r.id, r.label.clone(), r.repeat_ops_per_sec.clone())).collect();
    let mut groups = group_by_label(&input);
    let mut notes = Vec::new();
    if !labels.is_empty() {
        for l in labels {
            if !groups.iter().any(|g| g.label.as_deref() == Some(l.as_str())) {
                notes.push(format!("note: no runs for label {l}"));
            }
        }
        groups.sort_by_key(|g| g.label.as_ref().and_then(|l| labels.iter().position(|x| x == l)).unwrap_or(usize::MAX));
    }
    let base = match baseline {
        Some(b) => match groups.iter().position(|g| g.label.as_deref() == Some(b)) {
            Some(i) => i,
            None => return msg(format!("baseline label '{b}' not found among the compared runs")),
        },
        None => 0,
    };
    let base_stats = groups[base].stats;
    let groups = groups
        .into_iter()
        .enumerate()
        .map(|(i, g)| {
            let members: Vec<&RunRow> = rows.iter().filter(|r| g.run_ids.contains(&r.id)).collect();
            let run_means = members
                .iter()
                .filter(|r| !r.repeat_ops_per_sec.is_empty())
                .map(|r| (r.id, r.repeat_ops_per_sec.iter().sum::<f64>() / r.repeat_ops_per_sec.len() as f64))
                .collect();
            let errors = members.iter().filter_map(|r| r.errors).sum();
            let vs_baseline = match (i == base, &base_stats, &g.stats) {
                (false, Some(a), Some(b)) => welch(a, b),
                _ => None,
            };
            GroupReport { group: g, run_means, errors, vs_baseline }
        })
        .collect();
    Ok(Report { workload_id: rows[0].workload_id.clone(), baseline: base, groups, notes })
}

fn label_str(l: &Option<String>) -> &str {
    l.as_deref().unwrap_or("(unlabelled)")
}

fn render_text(r: &Report) -> String {
    let mut s = format!("workload: {}  baseline: {}\n", r.workload_id, label_str(&r.groups[r.baseline].group.label));
    s.push_str(&format!(
        "{:<20} {:>4} {:>4} {:>6} {:>11} {:>8} {:>8} {:>11} {:>11}  {}\n",
        "label", "runs", "n", "errors", "mean", "±CI95", "CV", "min", "max", "vs baseline"
    ));
    for (i, g) in r.groups.iter().enumerate() {
        let dash = || "-".to_string();
        let (n, mean, ci, cv, min, max) = match &g.group.stats {
            Some(st) => (
                st.n,
                format!("{:.4e}", st.mean),
                if st.n >= 2 && st.mean != 0.0 { format!("±{:.1}%", st.ci95_half / st.mean.abs() * 100.0) } else { dash() },
                if st.n >= 2 { format!("{:.2}%", st.cv_pct) } else { dash() },
                format!("{:.4e}", st.min),
                format!("{:.4e}", st.max),
            ),
            None => (0, dash(), dash(), dash(), dash(), dash()),
        };
        let vs = if i == r.baseline {
            "baseline".to_string()
        } else {
            match &g.vs_baseline {
                Some(w) => format!("{:+.2}%{}", w.diff_pct, if w.significant_95 { " *" } else { "" }),
                None => "n<2".to_string(),
            }
        };
        s.push_str(&format!(
            "{:<20} {:>4} {:>4} {:>6} {:>11} {:>8} {:>8} {:>11} {:>11}  {}\n",
            label_str(&g.group.label),
            g.group.run_ids.len(),
            n,
            g.errors,
            mean,
            ci,
            cv,
            min,
            max,
            vs
        ));
    }
    s.push_str(
        "* = Welch t-test p<0.05; samples are per-repeat ops/s pooled across runs (repeats within one run are correlated, so CIs are optimistic when a label has several runs)\n",
    );
    s
}

fn render_json(r: &Report, mixed: bool) -> Value {
    let groups: Vec<Value> = r
        .groups
        .iter()
        .map(|g| {
            json!({
                "label": g.group.label,
                "run_ids": g.group.run_ids,
                "run_means": g.run_means.iter().map(|(id, m)| json!({"run_id": id, "mean": m})).collect::<Vec<_>>(),
                "errors": g.errors,
                "samples": g.group.samples,
                "stats": g.group.stats,
                "vs_baseline": g.vs_baseline,
            })
        })
        .collect();
    json!({
        "workload_id": r.workload_id,
        "baseline": r.groups[r.baseline].group.label,
        "mixed_configs": mixed,
        "groups": groups,
    })
}

/// Runs `compare` and prints the result to stdout.
pub fn run_compare(store: &Store, a: &CompareArgs) -> Result<(), ReportError> {
    let rows = select(store, a)?;
    let (rows, notes) = drop_unusable(rows, a.include_failed);
    for n in &notes {
        eprintln!("{n}");
    }
    if rows.is_empty() {
        return msg("no matching finished runs");
    }
    single_workload(&rows)?;
    let mut keys = Vec::with_capacity(rows.len());
    for r in &rows {
        keys.push((r.id, config_key(&store.get_run(r.id)?)));
    }
    let mixed = mixed_description(&keys);
    if let Some(desc) = &mixed {
        if !a.allow_mixed {
            return msg(format!("{desc}\npass --allow-mixed to compare anyway"));
        }
        eprintln!("warning: {desc}");
    }
    let report = build_report(&rows, &a.labels, a.baseline.as_deref())?;
    for n in &report.notes {
        eprintln!("{n}");
    }
    if a.json {
        println!("{}", serde_json::to_string_pretty(&render_json(&report, mixed.is_some()))?);
    } else {
        print!("{}", render_text(&report));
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
    /// One row per telemetry reading (can be large).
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

/// Writes the requested data for `rows` to `w`; iterations and telemetry are streamed.
fn export_to(store: &Store, rows: &[RunRow], format: ExportFormat, what: ExportWhat, w: &mut dyn Write) -> Result<(), ReportError> {
    let csv = matches!(format, ExportFormat::Csv);
    match what {
        ExportWhat::Summary if csv => {
            csv_header(
                w,
                "run_id,uuid,workload_id,mode,label,started_at,status,errors,repeats,ops_per_sec_mean,ops_per_sec_stddev,ci95_low,ci95_high,cv_pct",
            )?;
            for r in rows {
                let st: Option<SampleStats> = sample_stats(&r.repeat_ops_per_sec);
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
                        opt_num(r.ops_per_sec_mean),
                        opt_num(st.map(|s| s.stddev)),
                        opt_num(st.map(|s| s.ci95_low)),
                        opt_num(st.map(|s| s.ci95_high)),
                        opt_num(st.map(|s| s.cv_pct)),
                    ],
                )?;
            }
        }
        ExportWhat::Summary => {
            let mut arr = JsonArray::begin(w)?;
            for r in rows {
                arr.push(&run_json(&store.get_run(r.id)?))?;
            }
            arr.end()?;
        }
        ExportWhat::Repeats if csv => {
            csv_header(w, "run_id,label,repeat,wall_ns,busy_ns,ops,bytes,ops_per_sec,iterations,errors")?;
            for r in rows {
                let Some(s) = store.summary(r.id)? else { continue };
                for p in &s.repeats {
                    csv_row(
                        w,
                        &[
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
                        ],
                    )?;
                }
            }
        }
        ExportWhat::Repeats => {
            let mut arr = JsonArray::begin(w)?;
            for r in rows {
                let Some(s) = store.summary(r.id)? else { continue };
                for p in &s.repeats {
                    arr.push(&with_run_id(p, r.id)?)?;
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
    let rows = store.get_runs(&a.run_ids)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use engine::{IterationRecord, RepeatSummary, RunEvent, RunStatus, RunSummary};
    use workload_api::{Descriptor, Metric, Mode, Requirements, WorkloadClass};

    fn row(id: i64, label: Option<&str>, samples: &[f64]) -> RunRow {
        RunRow {
            id,
            uuid: format!("u{id}"),
            workload_id: "w".into(),
            mode: "bench".into(),
            label: label.map(str::to_string),
            started_at: "2026-01-01T00:00:00+00:00".into(),
            status: Some("completed".into()),
            ops_per_sec_mean: None,
            repeat_ops_per_sec: samples.to_vec(),
            errors: Some(1),
        }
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
    fn groups_baseline_and_flag_order() {
        let rows = vec![
            row(1, Some("x"), &[100.0, 101.0, 99.0]),
            row(2, Some("y"), &[110.0, 111.0, 109.0]),
            row(3, Some("x"), &[100.5, 99.5]),
        ];
        let r = build_report(&rows, &[], None).unwrap();
        assert_eq!(r.baseline, 0);
        assert_eq!(r.groups.len(), 2);
        assert_eq!(r.groups[0].group.run_ids, vec![1, 3]);
        assert_eq!(r.groups[0].errors, 2);
        assert_eq!(r.groups[0].run_means.len(), 2);
        assert!(r.groups[0].vs_baseline.is_none());
        let w = r.groups[1].vs_baseline.unwrap();
        assert!(w.significant_95 && w.diff_pct > 9.0);
        let text = render_text(&r);
        assert!(text.contains("baseline: x") && text.contains('*'));
        let j = render_json(&r, false);
        assert_eq!(j["groups"].as_array().unwrap().len(), 2);
        assert_eq!(j["mixed_configs"], json!(false));
        assert!(j["groups"][0]["vs_baseline"].is_null());

        let labels = vec!["y".to_string(), "x".to_string(), "z".to_string()];
        let r = build_report(&rows, &labels, Some("x")).unwrap();
        assert_eq!(r.groups[0].group.label.as_deref(), Some("y"));
        assert_eq!(r.baseline, 1);
        assert_eq!(r.notes, vec!["note: no runs for label z".to_string()]);
        assert!(r.groups[0].vs_baseline.is_some());
        assert!(build_report(&rows, &[], Some("nope")).is_err());
    }

    #[test]
    fn single_sample_groups_have_no_test() {
        let rows = vec![row(1, Some("x"), &[100.0]), row(2, Some("y"), &[200.0])];
        let r = build_report(&rows, &[], None).unwrap();
        assert!(r.groups[1].vs_baseline.is_none());
        let text = render_text(&r);
        assert!(text.contains("n<2"));
        assert!(!text.contains("±0.0%"));
    }

    #[test]
    fn dropping_and_workload_check() {
        let mut failed = row(2, None, &[1.0]);
        failed.status = Some("failed".into());
        let mut open = row(3, None, &[]);
        open.status = None;
        let mut ce = row(4, None, &[1.0]);
        ce.status = Some("completed_with_errors".into());
        let (kept, notes) = drop_unusable(vec![row(1, None, &[1.0]), failed.clone(), open, ce], false);
        assert_eq!(kept.iter().map(|r| r.id).collect::<Vec<_>>(), vec![1, 4]);
        assert_eq!(notes.len(), 2);
        let (kept, _) = drop_unusable(vec![failed], true);
        assert_eq!(kept.len(), 1);
        let mut other = row(5, None, &[1.0]);
        other.workload_id = "v".into();
        assert!(single_workload(&[row(1, None, &[1.0]), other]).is_err());
    }

    #[test]
    fn mixed_configs_are_detected() {
        let k = |threads: u32, p: Value| ConfigKey {
            mode: "bench".into(),
            threads: json!(threads),
            params: p,
            pinning: json!("none"),
            cores: json!([]),
        };
        assert!(mixed_description(&[(1, k(2, json!({"a": 1}))), (2, k(2, json!({"a": 1})))]).is_none());
        let d = mixed_description(&[(1, k(2, json!({"a": 1}))), (2, k(4, json!({"a": 1}))), (3, k(2, json!({"a": 2})))]).unwrap();
        assert!(d.contains("runs 2: differs in threads"));
        assert!(d.contains("runs 3: differs in params"));
    }

    fn descriptor() -> Descriptor {
        Descriptor {
            id: "t.x".into(),
            version: "1".into(),
            class: WorkloadClass::Cpu,
            name: "x".into(),
            description: "x".into(),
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
        RepeatSummary { repeat: i, wall_ns: 10, busy_ns: 9, ops: 5, bytes: 6, ops_per_sec, iterations: 2, errors: 0 }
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
                hw_sources: Vec::new(),
            }))
            .unwrap();
            rec.finish().unwrap();
        }
        {
            // unfinished, no data
            let mut rec = store.recorder();
            rec.record(&started("open")).unwrap();
            rec.finish().unwrap();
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
    }

    #[test]
    fn unknown_run_id_fails_before_output() {
        let store = populated();
        let a = ExportArgs { run_ids: vec![1, 99], format: ExportFormat::Json, what: ExportWhat::Summary, out: None };
        assert!(matches!(run_export(&store, &a), Err(ReportError::Store(StoreError::NotFound(99)))));
    }
}
