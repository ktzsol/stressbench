//! Run scores, computed at read time from the stored spec, resolved params and summary; nothing is persisted.
//! The arithmetic and the reference table live in `analysis::score`; this module decides which runs are scorable.
//! A run is scored at any settings: errors, an unfinished status and settings that differ from the reference run are
//! caveats shown next to the score, never a reason to hide it.
use analysis::bench::{BenchDef, BenchGroup, BenchPart};
use analysis::score::{NOT_BENCHMARKS, REFERENCES, RefLookup, Reference, VARIANT_SELECTORS, VariantSelector};
use analysis::units::fmt_score;
use engine::{Pinning, RunSpec, RunStatus, RunSummary};
use serde_json::Value;

/// The score of one run, or why it has none.
#[derive(Debug, Clone, PartialEq)]
pub enum RunScore {
    /// Scored run.
    Scored {
        /// Mean of `repeat_scores`.
        score: f64,
        /// Score of each usable repeat.
        repeat_scores: Vec<f64>,
        /// Half width of the 95% confidence interval of the mean score; `None` with a single repeat.
        ci95_half: Option<f64>,
        /// What makes the run differ from reference conditions, in the order errors, unfinished, custom settings;
        /// empty at reference conditions.
        caveats: Vec<Caveat>,
    },
    /// Not scored, with the reason.
    NotScored(NotScored),
}

/// Why a run has no score.
#[derive(Debug, Clone, PartialEq)]
pub enum NotScored {
    /// The workload id is in `NOT_BENCHMARKS`.
    NotABenchmark,
    /// Plugin or unknown id, or a version or variant without a reference.
    NoReference {
        /// Workload id.
        workload_id: String,
        /// Workload version.
        version: String,
        /// The run's variant as "param value" (e.g. "math int32"); None for a workload without a selector or an
        /// unknown variant.
        variant: Option<String>,
    },
    /// No summary at all.
    Incomplete,
    /// Unparsable summary, or no usable repeat.
    NoData,
    /// The hardware cannot run these parts of a benchmark (their display names); a headline reads "not supported",
    /// and the run has no overall score.
    NotSupported {
        /// Display names of the parts, in the benchmark's part order.
        parts: Vec<String>,
    },
}

/// Why a score is shown with a mark: the run differs from reference conditions.
#[derive(Debug, Clone, PartialEq)]
pub enum Caveat {
    /// Verify errors, hardware errors or abandoned workers.
    Errors,
    /// Status other than `Completed`/`CompletedWithErrors` (cancelled, aborted, failed) but with usable repeats.
    Unfinished,
    /// Settings that differ from the reference run (`custom_settings`), or `["settings unavailable"]` when the spec or
    /// resolved params are missing or unparsable.
    CustomSettings(Vec<String>),
}

impl Caveat {
    /// Short label for a cell or note.
    pub fn short(&self) -> String {
        match self {
            Self::Errors => "errors",
            Self::Unfinished => "incomplete",
            Self::CustomSettings(_) => "custom settings",
        }
        .to_string()
    }

    /// Full text for a tooltip or detail line.
    pub fn detail(&self) -> String {
        match self {
            Self::Errors => "the run had errors".to_string(),
            Self::Unfinished => "the run did not complete".to_string(),
            Self::CustomSettings(list) => format!("custom settings: {}", list.join(", ")),
        }
    }
}

impl RunScore {
    /// The score, if scored.
    pub fn value(&self) -> Option<f64> {
        match self {
            Self::Scored { score, .. } => Some(*score),
            Self::NotScored(_) => None,
        }
    }

    /// Half width of the 95% interval as a percent of the score; None when not scored, with a single repeat, or
    /// for a zero score.
    pub fn ci_pct(&self) -> Option<f64> {
        match self {
            Self::Scored { score, ci95_half: Some(h), .. } if *score != 0.0 => Some(h / score * 100.0),
            _ => None,
        }
    }

    /// The score with its interval, e.g. "10,413 ±1.2%"; "—" when not scored.
    pub fn text(&self) -> String {
        match (self.value(), self.ci_pct()) {
            (Some(v), Some(p)) => format!("{} ±{p:.1}%", fmt_score(v)),
            (Some(v), None) => fmt_score(v),
            _ => "—".to_string(),
        }
    }

    /// Table cell text: the rounded score ("*" appended when it has caveats), or "—".
    pub fn cell(&self) -> String {
        match self {
            Self::Scored { score, caveats, .. } if !caveats.is_empty() => format!("{} *", fmt_score(*score)),
            Self::Scored { score, .. } => fmt_score(*score),
            Self::NotScored(_) => "—".to_string(),
        }
    }

    /// The caveats of a scored run; empty for a run without a score.
    pub fn caveats(&self) -> &[Caveat] {
        match self {
            Self::Scored { caveats, .. } => caveats,
            Self::NotScored(_) => &[],
        }
    }

    /// Short note: the caveat labels joined by ", " for a scored run with caveats, the reason for a run without a
    /// score, None for a clean scored run.
    pub fn note(&self) -> Option<String> {
        match self {
            Self::Scored { caveats, .. } if !caveats.is_empty() => {
                Some(caveats.iter().map(Caveat::short).collect::<Vec<_>>().join(", "))
            }
            Self::Scored { .. } => None,
            Self::NotScored(n) => Some(n.short()),
        }
    }

    /// Full note for a tooltip; see `note`.
    pub fn note_detail(&self) -> Option<String> {
        match self {
            Self::Scored { caveats, .. } if !caveats.is_empty() => {
                let details = caveats.iter().map(Caveat::detail).collect::<Vec<_>>().join("; ");
                Some(format!("Scored with caveats: {details}"))
            }
            Self::Scored { .. } => None,
            Self::NotScored(n) => Some(n.detail()),
        }
    }
}

impl NotScored {
    /// Short reason for a table cell or label.
    pub fn short(&self) -> String {
        match self {
            Self::NotABenchmark => "test workload".to_string(),
            Self::NoReference { version, variant: None, .. } => format!("no reference (v{version})"),
            Self::NoReference { version, variant: Some(v), .. } => format!("no reference (v{version}, {v})"),
            Self::Incomplete => "incomplete".to_string(),
            Self::NoData => "no data".to_string(),
            Self::NotSupported { .. } => NOT_SUPPORTED.to_string(),
        }
    }

    /// Full reason for a tooltip.
    pub fn detail(&self) -> String {
        match self {
            Self::NotABenchmark => "Not scored: this workload is a test or stressor, not a benchmark".to_string(),
            Self::NoReference { workload_id, version, variant: None } => {
                format!("Not scored: no reference value for {workload_id} v{version} yet")
            }
            Self::NoReference { workload_id, version, variant: Some(v) } => {
                format!("Not scored: no reference value for {workload_id} v{version} ({v}) yet")
            }
            Self::Incomplete => "Not scored: the run did not complete".to_string(),
            Self::NoData => "Not scored: the run has no usable result data".to_string(),
            Self::NotSupported { parts } => match parts.as_slice() {
                [one] => format!("Not scored: {one} is not supported by this hardware"),
                many => format!("Not scored: {} are not supported by this hardware", many.join(", ")),
            },
        }
    }
}

/// The sentence that explains the scale; shown once next to any score value.
pub fn reference_note() -> String {
    format!(
        "Scores are relative to the reference system: {} = {} running each workload at its default settings",
        fmt_score(analysis::score::SCORE_SCALE),
        analysis::score::REFERENCE_SYSTEM
    )
}

/// The part names a "Time limit reached" failure names (`engine/src/run.rs` writes the message), in order, each as
/// written (a part cut mid-measurement keeps its " (cut short)" suffix). None when `message` is not that failure.
pub fn time_limit_parts(message: &str) -> Option<Vec<String>> {
    const MARKER: &str = " ended before these parts finished: ";
    const SUFFIX: &str = ". Their scores";
    let rest = message.strip_prefix("Time limit reached: ")?;
    let rest = &rest[rest.find(MARKER)? + MARKER.len()..];
    let list = &rest[..rest.rfind(SUFFIX)?];
    let parts: Vec<String> = list.split(", ").map(str::trim).filter(|p| !p.is_empty()).map(str::to_string).collect();
    (!parts.is_empty()).then_some(parts)
}

/// The legend line printed once under any text or HTML output that contains a starred score cell.
pub const CAVEAT_LEGEND: &str =
    "* after a score: scored with caveats (errors, incomplete run or settings that differ from the reference run)";

/// A pooled or series score as a cell: the rounded score, with " *" appended when `caveats` is non-empty.
pub fn score_cell(score: f64, caveats: &[String]) -> String {
    if caveats.is_empty() { fmt_score(score) } else { format!("{} *", fmt_score(score)) }
}

/// Union of the caveat labels (`Caveat::short`) of the scored members of `scores`, de-duplicated, in the order errors,
/// incomplete, custom settings; empty when no member has caveats.
pub fn pooled_caveats<'a>(scores: impl IntoIterator<Item = &'a RunScore>) -> Vec<String> {
    let (mut errors, mut unfinished, mut custom) = (false, false, false);
    for c in scores.into_iter().flat_map(RunScore::caveats) {
        match c {
            Caveat::Errors => errors = true,
            Caveat::Unfinished => unfinished = true,
            Caveat::CustomSettings(_) => custom = true,
        }
    }
    let mut out = Vec::new();
    if errors {
        out.push(Caveat::Errors.short());
    }
    if unfinished {
        out.push(Caveat::Unfinished.short());
    }
    if custom {
        out.push(Caveat::CustomSettings(Vec::new()).short());
    }
    out
}

/// Mean of the pooled repeat scores of `scores`; None when empty or any is NotScored.
pub fn pooled_score<'a>(scores: impl IntoIterator<Item = &'a RunScore>) -> Option<f64> {
    let mut sum = 0.0;
    let mut n = 0usize;
    for s in scores {
        let RunScore::Scored { repeat_scores, .. } = s else { return None };
        sum += repeat_scores.iter().sum::<f64>();
        n += repeat_scores.len();
    }
    (n > 0).then(|| sum / n as f64)
}

/// Score of one repeat against the run's reference (`analysis::score::score`); None for test workloads and for
/// workloads without a reference. Callers show it only when the run's RunScore is Scored. None for a workload that
/// declares a variant selector (its variant is unknown here): callers that know the run's params use
/// `repeat_score_for`.
pub fn repeat_score(workload_id: &str, workload_version: &str, ops_per_sec: f64) -> Option<f64> {
    if analysis::score::selector(workload_id).is_some() {
        return None;
    }
    repeat_score_for(workload_id, workload_version, None, ops_per_sec)
}

/// Score of one repeat against the reference `evaluate` uses for a run with these resolved params (None when they
/// are unknown); None for test workloads, for runs without a reference and for every benchmark (its repeat's ops/s is
/// a sum over parts of different units; the per-repeat scores of a benchmark are `RunScore::Scored::repeat_scores`).
pub fn repeat_score_for(
    workload_id: &str,
    workload_version: &str,
    resolved_params: Option<&Value>,
    ops_per_sec: f64,
) -> Option<f64> {
    repeat_score_for_in(REFERENCES, VARIANT_SELECTORS, workload_id, workload_version, resolved_params, ops_per_sec)
}

fn repeat_score_for_in(
    refs: &'static [Reference],
    selectors: &'static [VariantSelector],
    workload_id: &str,
    workload_version: &str,
    resolved_params: Option<&Value>,
    ops_per_sec: f64,
) -> Option<f64> {
    // A benchmark repeat's ops/s adds the throughputs of different units: never a score against one part's row.
    if analysis::bench::is_benchmark(workload_id) {
        return None;
    }
    lookup_run(refs, selectors, workload_id, workload_version, resolved_params)
        .ok()
        .map(|r| analysis::score::score(ops_per_sec, r))
}

/// One suite step for the composite.
#[derive(Debug, Clone, Copy)]
pub struct SuiteStep<'a> {
    /// Step name, used in the reason when the step blocks the composite.
    pub name: &'a str,
    /// Workload id of the step.
    pub workload_id: &'a str,
    /// The outcome is `StepOutcome::Skipped` (optional step, unavailable).
    pub skipped: bool,
    /// The step's run score; None when the step produced no run or summary.
    pub score: Option<&'a RunScore>,
}

/// Composite score of a suite, or why there is none.
#[derive(Debug, Clone, PartialEq)]
pub enum SuiteScore {
    /// Geometric mean of the benchmark steps' scores.
    Scored {
        /// The composite.
        score: f64,
        /// Number of steps that went into it.
        steps: usize,
        /// Names of the included steps whose score has caveats, in step order.
        caveat_steps: Vec<String>,
    },
    /// Not scored, with the reason.
    NotScored(String),
}

/// Composite of a suite. Pass every step of the suite. Skipped steps, steps of workloads in `NOT_BENCHMARKS` and
/// steps scored `NotABenchmark` are ignored; a remaining step without a score blocks the composite
/// ("{name}: no result", then "{name}: {reason}"); the rest is the geometric mean of the step scores, steps with
/// caveats included and named in `caveat_steps`.
pub fn suite_composite(steps: &[SuiteStep<'_>]) -> SuiteScore {
    let rest: Vec<&SuiteStep<'_>> = steps
        .iter()
        .filter(|s| !s.skipped)
        .filter(|s| !NOT_BENCHMARKS.contains(&s.workload_id))
        .filter(|s| !matches!(s.score, Some(RunScore::NotScored(NotScored::NotABenchmark))))
        .collect();
    if let Some(s) = rest.iter().find(|s| s.score.is_none()) {
        return SuiteScore::NotScored(format!("{}: no result", s.name));
    }
    for s in &rest {
        if let Some(RunScore::NotScored(n)) = s.score {
            return SuiteScore::NotScored(format!("{}: {}", s.name, n.short()));
        }
    }
    if rest.is_empty() {
        return SuiteScore::NotScored("no benchmark steps".to_string());
    }
    let values: Vec<f64> = rest.iter().filter_map(|s| s.score.and_then(RunScore::value)).collect();
    match analysis::score::geomean(&values) {
        Some(score) => {
            let caveat_steps =
                rest.iter().filter(|s| s.score.is_some_and(|sc| !sc.caveats().is_empty())).map(|s| s.name.to_string());
            SuiteScore::Scored { score, steps: values.len(), caveat_steps: caveat_steps.collect() }
        }
        None => SuiteScore::NotScored("no usable step scores".to_string()),
    }
}

/// The checks that need only the workload id, version and resolved params: not a benchmark, then no reference. For a
/// workload with a variant selector the reference is the run's variant row (see `analysis::score::lookup_in`); the
/// variant is unknown when `resolved` is not a JSON object or the selector param is not a string.
fn lookup_run(
    refs: &'static [Reference],
    selectors: &'static [VariantSelector],
    workload_id: &str,
    workload_version: &str,
    resolved: Option<&Value>,
) -> Result<&'static Reference, NotScored> {
    if NOT_BENCHMARKS.contains(&workload_id) {
        return Err(NotScored::NotABenchmark);
    }
    let sel = selectors.iter().find(|s| s.workload_id == workload_id);
    let variant: Option<String> = sel.and_then(|sel| match resolved?.as_object()?.get(sel.param) {
        None => Some(sel.default.to_string()),
        Some(Value::String(v)) => Some(v.clone()),
        Some(_) => None,
    });
    match analysis::score::lookup_in(refs, selectors, workload_id, workload_version, variant.as_deref()) {
        RefLookup::Exact(r) | RefLookup::DefaultVariant(r) => Ok(r),
        RefLookup::Missing => Err(NotScored::NoReference {
            workload_id: workload_id.to_string(),
            version: workload_version.to_string(),
            variant: sel.zip(variant).map(|(sel, v)| format!("{} {v}", sel.param)),
        }),
    }
}

/// Score of a run at any settings. The first matching rule wins: test workload, no reference, no summary, no usable
/// repeat. Otherwise the run is scored and its caveats say how it differs from the reference run: errors (a run with
/// verify errors finishes as `CompletedWithErrors`), a status other than `Completed`/`CompletedWithErrors`, custom settings.
pub fn evaluate(
    workload_id: &str,
    workload_version: &str,
    spec: Option<&RunSpec>,
    resolved_params: Option<&Value>,
    summary: Option<&RunSummary>,
) -> RunScore {
    evaluate_in(REFERENCES, VARIANT_SELECTORS, workload_id, workload_version, spec, resolved_params, summary)
}

fn evaluate_in(
    refs: &'static [Reference],
    selectors: &'static [VariantSelector],
    workload_id: &str,
    workload_version: &str,
    spec: Option<&RunSpec>,
    resolved_params: Option<&Value>,
    summary: Option<&RunSummary>,
) -> RunScore {
    if let Some(def) = analysis::bench::bench_def(workload_id) {
        return evaluate_bench(refs, def, workload_version, spec, resolved_params, summary);
    }
    match lookup_run(refs, selectors, workload_id, workload_version, resolved_params) {
        Ok(r) => evaluate_with(r, spec, resolved_params, summary),
        Err(n) => RunScore::NotScored(n),
    }
}

fn evaluate_with(
    r: &Reference,
    spec: Option<&RunSpec>,
    resolved_params: Option<&Value>,
    summary: Option<&RunSummary>,
) -> RunScore {
    let Some(summary) = summary else { return RunScore::NotScored(NotScored::Incomplete) };
    let repeat_scores: Vec<f64> = summary
        .repeats
        .iter()
        .map(|rep| rep.ops_per_sec)
        .filter(|ops| ops.is_finite() && *ops > 0.0)
        .map(|ops| analysis::score::score(ops, r))
        .collect();
    if repeat_scores.is_empty() {
        return RunScore::NotScored(NotScored::NoData);
    }
    let mut caveats = Vec::new();
    if summary.errors > 0 || summary.hw_errors > 0 || summary.abandoned_workers > 0 {
        caveats.push(Caveat::Errors);
    }
    if !matches!(summary.status, RunStatus::Completed | RunStatus::CompletedWithErrors) {
        caveats.push(Caveat::Unfinished);
    }
    match (spec, resolved_params) {
        (Some(spec), Some(resolved)) => {
            let custom = custom_settings(r, spec, resolved);
            if !custom.is_empty() {
                caveats.push(Caveat::CustomSettings(custom));
            }
        }
        _ => caveats.push(Caveat::CustomSettings(vec!["settings unavailable".to_string()])),
    }
    let score = repeat_scores.iter().sum::<f64>() / repeat_scores.len() as f64;
    let ci95_half = analysis::sample_stats(&repeat_scores).filter(|s| s.n >= 2).map(|s| s.ci95_half);
    RunScore::Scored { score, repeat_scores, ci95_half, caveats }
}

/// `evaluate` over the JSON columns as stored. An unparsable summary gives `NotScored::NoData`, after the
/// not-a-benchmark and no-reference checks; a missing summary is `Incomplete`. An unparsable spec or params column
/// counts as missing (a "settings unavailable" caveat).
pub fn evaluate_json(
    workload_id: &str,
    workload_version: &str,
    spec_json: Option<&str>,
    resolved_params_json: Option<&str>,
    summary_json: Option<&str>,
) -> RunScore {
    evaluate_json_in(
        REFERENCES,
        VARIANT_SELECTORS,
        workload_id,
        workload_version,
        spec_json,
        resolved_params_json,
        summary_json,
    )
}

fn evaluate_json_in(
    refs: &'static [Reference],
    selectors: &'static [VariantSelector],
    workload_id: &str,
    workload_version: &str,
    spec_json: Option<&str>,
    resolved_params_json: Option<&str>,
    summary_json: Option<&str>,
) -> RunScore {
    let resolved = resolved_params_json.and_then(|s| serde_json::from_str::<Value>(s).ok());
    if let Some(def) = analysis::bench::bench_def(workload_id) {
        if workload_version != def.version {
            return RunScore::NotScored(bench_no_reference(def.id, workload_version, None));
        }
        let summary = match summary_json {
            None => None,
            Some(s) => match serde_json::from_str::<RunSummary>(s) {
                Ok(v) => Some(v),
                Err(_) => return RunScore::NotScored(NotScored::NoData),
            },
        };
        let spec = spec_json.and_then(|s| serde_json::from_str::<RunSpec>(s).ok());
        return evaluate_bench(refs, def, workload_version, spec.as_ref(), resolved.as_ref(), summary.as_ref());
    }
    let r = match lookup_run(refs, selectors, workload_id, workload_version, resolved.as_ref()) {
        Ok(r) => r,
        Err(n) => return RunScore::NotScored(n),
    };
    let summary = match summary_json {
        None => None,
        Some(s) => match serde_json::from_str::<RunSummary>(s) {
            Ok(v) => Some(v),
            Err(_) => return RunScore::NotScored(NotScored::NoData),
        },
    };
    let spec = spec_json.and_then(|s| serde_json::from_str::<RunSpec>(s).ok());
    evaluate_with(r, spec.as_ref(), resolved.as_ref(), summary.as_ref())
}

fn bench_no_reference(workload_id: &str, version: &str, part: Option<&str>) -> NotScored {
    NotScored::NoReference {
        workload_id: workload_id.to_string(),
        version: version.to_string(),
        variant: part.map(|k| format!("part {k}")),
    }
}

/// The row a benchmark part is scored against: exactly its (id, version, variant) triple.
fn part_row(refs: &'static [Reference], part: &BenchPart) -> Option<&'static Reference> {
    let (id, version, variant) = part.reference;
    refs.iter().find(|r| r.workload_id == id && r.version == version && r.variant == variant)
}

/// The throughput of `key` in a repeat when it is usable (finite and above zero).
fn part_ops(rep: &engine::RepeatSummary, key: &str) -> Option<f64> {
    rep.parts.iter().find(|p| p.part == key).map(|p| p.ops_per_sec).filter(|v| v.is_finite() && *v > 0.0)
}

/// The parts of `def` some repeat of the run lists as skipped (the hardware cannot run them), in part order.
fn unsupported_parts(def: &BenchDef, summary: &RunSummary) -> Vec<&'static BenchPart> {
    let parts: &'static [BenchPart] = def.parts;
    parts.iter().filter(|p| summary.repeats.iter().any(|r| r.skipped_parts.iter().any(|k| k == p.key))).collect()
}

fn not_supported(parts: &[&BenchPart]) -> NotScored {
    NotScored::NotSupported { parts: parts.iter().map(|p| p.name.to_string()).collect() }
}

fn def_part<'a>(def: &'a BenchDef, key: &str) -> Option<&'a BenchPart> {
    def.parts.iter().find(|p| p.key == key)
}

/// The first of `keys` whose part has no reference row.
fn first_missing_row<'a>(refs: &'static [Reference], def: &BenchDef, keys: &[&'a str]) -> Option<&'a str> {
    keys.iter().copied().find(|k| def_part(def, k).is_none_or(|p| part_row(refs, p).is_none()))
}

/// Score of the group of `keys` in one repeat: the geometric mean of its parts' scores; None when the repeat lacks a
/// usable throughput for a part or a part has no row.
fn repeat_group_score(
    refs: &'static [Reference],
    def: &BenchDef,
    rep: &engine::RepeatSummary,
    keys: &[&str],
) -> Option<f64> {
    let scores: Option<Vec<f64>> = keys
        .iter()
        .map(|k| {
            let p = def_part(def, k)?;
            Some(analysis::score::score(part_ops(rep, k)?, part_row(refs, p)?))
        })
        .collect();
    analysis::score::geomean(&scores?)
}

/// The caveats of a benchmark run, computed once and shared by its headlines and its overall score: errors, an
/// unfinished status, custom settings (a thread count, pinning and so on; the forwarded `device` / `dir` param is not
/// one). A part the hardware cannot run is no caveat.
fn bench_caveats(
    def: &BenchDef,
    spec: Option<&RunSpec>,
    resolved_params: Option<&Value>,
    summary: &RunSummary,
) -> Vec<Caveat> {
    let mut caveats = Vec::new();
    if summary.errors > 0 || summary.hw_errors > 0 || summary.abandoned_workers > 0 {
        caveats.push(Caveat::Errors);
    }
    if !matches!(summary.status, RunStatus::Completed | RunStatus::CompletedWithErrors) {
        caveats.push(Caveat::Unfinished);
    }
    match (spec, resolved_params) {
        (Some(spec), Some(resolved)) => {
            let ignore: &'static [&'static str] = match def.forward_param {
                Some("device") => &["device"],
                Some("dir") => &["dir"],
                _ => &[],
            };
            // The benchmark has no settings of its own: its defaults are an empty object plus the forwarded param.
            let reference = Reference {
                workload_id: def.id,
                version: def.version,
                variant: "",
                ops_per_sec: 1.0,
                params_json: "{}",
                ignore_params: ignore,
            };
            let custom = custom_settings(&reference, spec, resolved);
            if !custom.is_empty() {
                caveats.push(Caveat::CustomSettings(custom));
            }
        }
        _ => caveats.push(Caveat::CustomSettings(vec!["settings unavailable".to_string()])),
    }
    caveats
}

/// A score from per-repeat scores: their mean with its interval.
fn scored_from(repeat_scores: Vec<f64>, caveats: Vec<Caveat>) -> RunScore {
    let score = repeat_scores.iter().sum::<f64>() / repeat_scores.len() as f64;
    let ci95_half = analysis::sample_stats(&repeat_scores).filter(|s| s.n >= 2).map(|s| s.ci95_half);
    RunScore::Scored { score, repeat_scores, ci95_half, caveats }
}

/// Overall score of a benchmark run: per repeat the geometric mean of the scores of the headlines (groups) that count in
/// the overall (`BenchGroup::in_overall`), the mean over the usable repeats (those that contain every part of those
/// groups) for the run. A headline outside the overall never changes it: a run without its parts, or one whose parts
/// the hardware cannot run, keeps its overall score. The first matching rule wins: another version, no summary, a
/// counted part the hardware cannot run (no overall score then), no usable repeat, a counted part without a reference
/// row. The caveats are those of any run (see `bench_caveats`).
fn evaluate_bench(
    refs: &'static [Reference],
    def: &BenchDef,
    version: &str,
    spec: Option<&RunSpec>,
    resolved_params: Option<&Value>,
    summary: Option<&RunSummary>,
) -> RunScore {
    if version != def.version {
        return RunScore::NotScored(bench_no_reference(def.id, version, None));
    }
    let Some(summary) = summary else { return RunScore::NotScored(NotScored::Incomplete) };
    let counted: Vec<&BenchGroup> = def.groups.iter().filter(|g| g.in_overall).collect();
    let unsupported: Vec<&BenchPart> = unsupported_parts(def, summary)
        .into_iter()
        .filter(|p| counted.iter().any(|g| g.parts.contains(&p.key)))
        .collect();
    if !unsupported.is_empty() {
        return RunScore::NotScored(not_supported(&unsupported));
    }
    let all: Vec<&str> = def
        .parts
        .iter()
        .map(|p| p.key)
        .filter(|k| counted.iter().any(|g| g.parts.contains(k)))
        .collect();
    let usable: Vec<&engine::RepeatSummary> =
        summary.repeats.iter().filter(|rep| all.iter().all(|k| part_ops(rep, k).is_some())).collect();
    if usable.is_empty() {
        return RunScore::NotScored(NotScored::NoData);
    }
    if let Some(k) = first_missing_row(refs, def, &all) {
        return RunScore::NotScored(bench_no_reference(def.id, version, Some(k)));
    }
    let repeat_scores: Vec<f64> = usable
        .iter()
        .filter_map(|rep| {
            let groups: Option<Vec<f64>> =
                counted.iter().map(|g| repeat_group_score(refs, def, rep, g.parts)).collect();
            analysis::score::geomean(&groups?)
        })
        .collect();
    if repeat_scores.is_empty() {
        return RunScore::NotScored(NotScored::NoData);
    }
    scored_from(repeat_scores, bench_caveats(def, spec, resolved_params, summary))
}

/// A headline score of a benchmark run.
#[derive(Debug, Clone, PartialEq)]
pub struct Headline {
    /// Group key (`BenchGroup::key`).
    pub key: String,
    /// Display name of the group.
    pub name: String,
    /// Whether the headline counts in the overall score (`BenchGroup::in_overall`).
    pub in_overall: bool,
    /// The score of the group's parts together, or why there is none.
    pub score: RunScore,
}

impl Headline {
    /// The compact form used in a table cell: "<name> <score>", with " *" after a score that has caveats, "n/s" for a
    /// headline the hardware cannot run and "—" for any other missing score ("Compute 10,120 *").
    pub fn compact(&self) -> String {
        let caveats: Vec<String> = self.score.caveats().iter().map(Caveat::short).collect();
        let not_supported = matches!(self.score, RunScore::NotScored(NotScored::NotSupported { .. }));
        headline_compact(&self.name, self.score.value(), &caveats, not_supported)
    }
}

/// `Headline::compact` from its parts.
pub fn headline_compact(name: &str, score: Option<f64>, caveats: &[String], not_supported: bool) -> String {
    let value = match score {
        Some(v) => score_cell(v, caveats),
        None if not_supported => "n/s".to_string(),
        None => "—".to_string(),
    };
    format!("{name} {value}")
}

/// What a headline outside the overall score says next to its value.
pub const NOT_IN_OVERALL: &str = "not in the overall score";

/// "" for a headline in the overall score, " (not in the overall score)" for one outside it.
pub fn outside_overall_suffix(in_overall: bool) -> &'static str {
    if in_overall {
        ""
    } else {
        " (not in the overall score)"
    }
}

/// What a headline, a part or a whole benchmark reads when the hardware cannot run it.
pub const NOT_SUPPORTED: &str = "not supported";

/// The one line shown in place of scores when the hardware can run no part of a benchmark.
pub const BENCH_NOT_SUPPORTED: &str = "This benchmark is not supported on this hardware";

/// True when `headlines` is not empty and every one is `NotScored::NotSupported`.
pub fn all_not_supported(headlines: &[Headline]) -> bool {
    let not_supported = |h: &Headline| matches!(h.score, RunScore::NotScored(NotScored::NotSupported { .. }));
    !headlines.is_empty() && headlines.iter().all(not_supported)
}

/// True when `parts` is not empty and every one is `not_supported`: the hardware can run no part of the benchmark. Only
/// then does a run show the one line `BENCH_NOT_SUPPORTED` in place of its scores and parts table; a headline can read
/// "not supported" while other parts ran (`all_not_supported`).
pub fn all_parts_not_supported(parts: &[PartScore]) -> bool {
    !parts.is_empty() && parts.iter().all(|p| p.not_supported)
}

/// The headline scores as one table cell: the compact forms joined with " · " ("Compute 10,120 · Raster 9,980 * ·
/// Ray tracing n/s"); "not supported" when `all_not_supported`; "" for an empty slice.
pub fn headlines_cell(headlines: &[Headline]) -> String {
    cell_of(headlines.iter())
}

/// `headlines_cell` over the headlines that count in the overall score only (`Headline::in_overall`): the short
/// form for a table cell with a fixed width. A headline outside the overall is shown elsewhere (hover, detail).
pub fn overall_headlines_cell(headlines: &[Headline]) -> String {
    cell_of(headlines.iter().filter(|h| h.in_overall))
}

/// The cell text of `headlines_cell` over any selection of headlines.
fn cell_of<'a>(headlines: impl Iterator<Item = &'a Headline>) -> String {
    let shown: Vec<&Headline> = headlines.collect();
    let not_supported = |h: &&Headline| matches!(h.score, RunScore::NotScored(NotScored::NotSupported { .. }));
    if !shown.is_empty() && shown.iter().all(not_supported) {
        return NOT_SUPPORTED.to_string();
    }
    shown.into_iter().map(Headline::compact).collect::<Vec<_>>().join(" · ")
}

/// The headline scores of a benchmark run, in group order; empty for any other workload. Each is the geometric mean of
/// its group's part scores per repeat, the mean over the repeats that hold every part of the group. A group with a part
/// the hardware cannot run is `NotScored::NotSupported`; the other groups are scored as usual and carry the run's
/// caveats (errors, unfinished, custom settings), nothing more.
pub fn headlines(
    workload_id: &str,
    workload_version: &str,
    spec: Option<&RunSpec>,
    resolved_params: Option<&Value>,
    summary: Option<&RunSummary>,
) -> Vec<Headline> {
    match analysis::bench::bench_def(workload_id) {
        Some(def) => headlines_in(REFERENCES, def, workload_version, spec, resolved_params, summary),
        None => Vec::new(),
    }
}

/// `headlines` over the JSON columns as stored: an unparsable summary gives `NoData` for every headline, an unparsable
/// spec or params column counts as missing (a "settings unavailable" caveat).
pub fn headlines_json(
    workload_id: &str,
    workload_version: &str,
    spec_json: Option<&str>,
    resolved_params_json: Option<&str>,
    summary_json: Option<&str>,
) -> Vec<Headline> {
    let Some(def) = analysis::bench::bench_def(workload_id) else { return Vec::new() };
    if workload_version != def.version {
        return uniform_headlines(def, RunScore::NotScored(bench_no_reference(def.id, workload_version, None)));
    }
    let summary = match summary_json {
        None => None,
        Some(s) => match serde_json::from_str::<RunSummary>(s) {
            Ok(v) => Some(v),
            Err(_) => return uniform_headlines(def, RunScore::NotScored(NotScored::NoData)),
        },
    };
    let spec = spec_json.and_then(|s| serde_json::from_str::<RunSpec>(s).ok());
    let resolved = resolved_params_json.and_then(|s| serde_json::from_str::<Value>(s).ok());
    headlines_in(REFERENCES, def, workload_version, spec.as_ref(), resolved.as_ref(), summary.as_ref())
}

fn uniform_headlines(def: &BenchDef, score: RunScore) -> Vec<Headline> {
    let headline = |g: &BenchGroup| Headline {
        key: g.key.to_string(),
        name: g.name.to_string(),
        in_overall: g.in_overall,
        score: score.clone(),
    };
    def.groups.iter().map(headline).collect()
}

fn headlines_in(
    refs: &'static [Reference],
    def: &BenchDef,
    version: &str,
    spec: Option<&RunSpec>,
    resolved_params: Option<&Value>,
    summary: Option<&RunSummary>,
) -> Vec<Headline> {
    if version != def.version {
        return uniform_headlines(def, RunScore::NotScored(bench_no_reference(def.id, version, None)));
    }
    let Some(summary) = summary else { return uniform_headlines(def, RunScore::NotScored(NotScored::Incomplete)) };
    let caveats = bench_caveats(def, spec, resolved_params, summary);
    let unsupported = unsupported_parts(def, summary);
    def.groups
        .iter()
        .map(|g| Headline {
            key: g.key.to_string(),
            name: g.name.to_string(),
            in_overall: g.in_overall,
            score: headline_score(refs, def, g, &unsupported, summary, &caveats),
        })
        .collect()
}

fn headline_score(
    refs: &'static [Reference],
    def: &BenchDef,
    g: &BenchGroup,
    unsupported: &[&BenchPart],
    summary: &RunSummary,
    caveats: &[Caveat],
) -> RunScore {
    let mine: Vec<&BenchPart> = unsupported.iter().copied().filter(|p| g.parts.contains(&p.key)).collect();
    if !mine.is_empty() {
        return RunScore::NotScored(not_supported(&mine));
    }
    let usable: Vec<&engine::RepeatSummary> =
        summary.repeats.iter().filter(|rep| g.parts.iter().all(|k| part_ops(rep, k).is_some())).collect();
    if usable.is_empty() {
        return RunScore::NotScored(NotScored::NoData);
    }
    if let Some(k) = first_missing_row(refs, def, g.parts) {
        return RunScore::NotScored(bench_no_reference(def.id, def.version, Some(k)));
    }
    let repeat_scores: Vec<f64> = usable.iter().filter_map(|rep| repeat_group_score(refs, def, rep, g.parts)).collect();
    if repeat_scores.is_empty() {
        return RunScore::NotScored(NotScored::NoData);
    }
    scored_from(repeat_scores, caveats.to_vec())
}

/// The result of one part of a benchmark run.
#[derive(Debug, Clone, PartialEq)]
pub struct PartScore {
    /// Part key.
    pub key: String,
    /// Display name.
    pub name: String,
    /// Throughput unit of the part.
    pub unit: String,
    /// Mean of the part's ops/s over the repeats that contain it.
    pub ops_per_sec: f64,
    /// `ops_per_sec` / reference x 10,000; None while the part's reference row is missing.
    pub score: Option<f64>,
    /// The hardware cannot run the part: it was skipped (`ops_per_sec` 0, no score).
    pub not_supported: bool,
}

/// Per-part results of a benchmark run, in the benchmark's part order: parts with a usable throughput in at least one
/// repeat, so an unfinished run lists what it got through, and the parts the hardware cannot run (`not_supported`, ops
/// 0, no score). None for an id that is not a benchmark; Some(empty) without a summary, for another version, or without
/// usable data.
pub fn part_scores(workload_id: &str, workload_version: &str, summary: Option<&RunSummary>) -> Option<Vec<PartScore>> {
    part_scores_in(REFERENCES, analysis::bench::bench_def(workload_id)?, workload_version, summary)
}

/// `part_scores` over the JSON column as stored; an unparsable summary gives Some(empty).
pub fn part_scores_json(
    workload_id: &str,
    workload_version: &str,
    summary_json: Option<&str>,
) -> Option<Vec<PartScore>> {
    let def = analysis::bench::bench_def(workload_id)?;
    let summary = summary_json.and_then(|s| serde_json::from_str::<RunSummary>(s).ok());
    part_scores_in(REFERENCES, def, workload_version, summary.as_ref())
}

fn part_scores_in(
    refs: &'static [Reference],
    def: &BenchDef,
    version: &str,
    summary: Option<&RunSummary>,
) -> Option<Vec<PartScore>> {
    let mut out = Vec::new();
    let Some(summary) = summary.filter(|_| version == def.version) else { return Some(out) };
    let unsupported = unsupported_parts(def, summary);
    for p in def.parts {
        let (key, name, unit) = (p.key.to_string(), p.name.to_string(), p.unit.to_string());
        if unsupported.iter().any(|u| u.key == p.key) {
            out.push(PartScore { key, name, unit, ops_per_sec: 0.0, score: None, not_supported: true });
            continue;
        }
        let rates: Vec<f64> = summary.repeats.iter().filter_map(|rep| part_ops(rep, p.key)).collect();
        if rates.is_empty() {
            continue;
        }
        let ops_per_sec = rates.iter().sum::<f64>() / rates.len() as f64;
        let score = part_row(refs, p).map(|r| analysis::score::score(ops_per_sec, r));
        out.push(PartScore { key, name, unit, ops_per_sec, score, not_supported: false });
    }
    Some(out)
}

/// What makes the run differ from the reference run, user-readable; empty when the run is at reference settings.
/// Mode, duration, repeats, soak, seed, verify_every, label, ambient and abort do not count: the score is a rate.
/// A thread count the engine resolved from automatic (`threads_auto`) is the reference setting, not a custom one.
pub fn custom_settings(r: &Reference, spec: &RunSpec, resolved: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if spec.threads != 0 && !spec.threads_auto {
        out.push(format!("threads {} (reference: auto)", spec.threads));
    }
    if spec.pinning != Pinning::None {
        let name = match spec.pinning {
            Pinning::PhysicalFirst => "physical cores first",
            Pinning::Cores => "selected cores",
            Pinning::CoreCycle => "core cycling",
            Pinning::None => "none",
        };
        out.push(format!("pinning {name} (reference: none)"));
    }
    if !spec.cores.is_empty() {
        out.push("core selection".to_string());
    }
    if spec.load_schedule.is_some() {
        out.push("idle/load transitions".to_string());
    }
    if spec.max_iterations.is_some() {
        out.push("iteration cap".to_string());
    }
    out.extend(params_diff(r, resolved));
    out
}

/// The params that differ from the reference run's, as "{key} {value} (reference {refvalue})", sorted by key.
/// Keys in `r.ignore_params` are skipped; numbers compare by value (1400 equals 1400.0).
pub fn params_diff(r: &Reference, resolved: &Value) -> Vec<String> {
    let Some(have) = resolved.as_object() else { return vec!["params unreadable".to_string()] };
    let want = match serde_json::from_str::<Value>(r.params_json) {
        Ok(Value::Object(m)) => m,
        _ => return vec!["reference params unreadable".to_string()],
    };
    let mut keys: Vec<&String> = want.keys().chain(have.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut out = Vec::new();
    for key in keys {
        if r.ignore_params.contains(&key.as_str()) {
            continue;
        }
        let (a, b) = (have.get(key), want.get(key));
        if !same_value(a, b) {
            out.push(format!("{key} {} (reference {})", show(a), show(b)));
        }
    }
    out
}

fn same_value(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a, b) {
        (Some(Value::Number(x)), Some(Value::Number(y))) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

fn show(v: Option<&Value>) -> String {
    match v {
        None => "unset".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use analysis::score::SCORE_SCALE;
    use engine::{RepeatSummary, RunEvent};
    use serde_json::json;
    use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

    fn refr(id: &str) -> &'static Reference {
        REFERENCES.iter().find(|r| r.workload_id == id).unwrap()
    }

    fn ref_params(id: &str) -> Value {
        serde_json::from_str(refr(id).params_json).unwrap()
    }

    #[test]
    fn reference_note_says_relative_and_workload_settings() {
        let note = reference_note();
        let reference = analysis::score::REFERENCE_SYSTEM;
        let tail = "running each workload at its default settings";
        for want in ["relative to the reference system", "10,000 = ", reference, tail] {
            assert!(note.contains(want), "{want}: {note}");
        }
        assert!(!note.contains(&format!("{reference} at default settings")), "{note}");
    }

    #[test]
    fn time_limit_parts_reads_the_parts_the_engine_names() {
        let msg = |parts: &str| {
            format!(
                "Time limit reached: the 30 s allowed for one repeat ended before these parts finished: {parts}. Their \
                 scores are missing or come from a shortened measurement."
            )
        };
        let two = time_limit_parts(&msg("Alpha, Beta (cut short)"));
        assert_eq!(two, Some(vec!["Alpha".to_string(), "Beta (cut short)".to_string()]));
        assert_eq!(time_limit_parts(&msg("Read")), Some(vec!["Read".to_string()]));
        assert_eq!(time_limit_parts("Verify error: bad block"), None);
        assert_eq!(time_limit_parts("Time limit reached: "), None);
        assert_eq!(time_limit_parts(&msg("")), None);
    }

    fn repeat(i: u32, ops_per_sec: f64) -> RepeatSummary {
        RepeatSummary {
            repeat: i,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec,
            iterations: 1,
            errors: 0,
            parts: Vec::new(),
            skipped_parts: Vec::new(),
        }
    }

    fn summary(status: RunStatus, errors: u64, ops: &[f64]) -> RunSummary {
        RunSummary {
            status,
            wall_ns: 10,
            iterations: 1,
            errors,
            repeats: ops.iter().enumerate().map(|(i, o)| repeat(i as u32, *o)).collect(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    fn spec(id: &str) -> RunSpec {
        RunSpec::new(id, Mode::Bench)
    }

    fn ok_summary(id: &str, n: usize) -> RunSummary {
        summary(RunStatus::Completed, 0, &vec![refr(id).ops_per_sec; n])
    }

    fn eval(id: &str, version: &str, sp: &RunSpec, params: &Value, sum: &RunSummary) -> RunScore {
        evaluate(id, version, Some(sp), Some(params), Some(sum))
    }

    fn scored(s: &RunScore) -> (f64, usize, Option<f64>) {
        match s {
            RunScore::Scored { score, repeat_scores, ci95_half, .. } => (*score, repeat_scores.len(), *ci95_half),
            other => panic!("expected Scored, got {other:?}"),
        }
    }

    #[test]
    fn every_reference_params_json_is_an_object() {
        for r in REFERENCES {
            let v: Value = serde_json::from_str(r.params_json).unwrap_or_else(|e| panic!("{}: {e}", r.workload_id));
            assert!(v.is_object(), "{}", r.workload_id);
            for k in r.ignore_params {
                assert!(v.get(k).is_some(), "{} ignores {k}, which is not a param", r.workload_id);
            }
            // A row of a workload with a variant selector records the variant it was measured at.
            if let Some(sel) = analysis::score::selector(r.workload_id) {
                let at = v.get(sel.param).and_then(Value::as_str);
                assert_eq!(at, Some(r.variant), "{} {}", r.workload_id, sel.param);
            }
        }
    }

    #[test]
    fn default_params_score_ten_thousand() {
        let s = eval("cpu.heat", "1.0.0", &spec("cpu.heat"), &ref_params("cpu.heat"), &ok_summary("cpu.heat", 3));
        let (score, n, ci) = scored(&s);
        assert!((score - 10_000.0).abs() < 1e-6);
        assert_eq!(n, 3);
        assert!(ci.is_some_and(|c| c.abs() < 1e-6));
        assert_eq!(s.value(), Some(score));
        assert_eq!(s.cell(), "10,000");
        assert!(s.caveats().is_empty());
        assert_eq!(s.note(), None);
        assert_eq!(s.note_detail(), None);
    }

    #[test]
    fn score_is_linear_in_ops() {
        let id = "cpu.heat";
        let sum = summary(RunStatus::Completed, 0, &[refr(id).ops_per_sec * 1.5]);
        let s = eval(id, "1.0.0", &spec(id), &ref_params(id), &sum);
        assert!((scored(&s).0 - 15_000.0).abs() < 1e-6);
    }

    #[test]
    fn threads_make_the_run_custom_but_still_scored() {
        let mut sp = spec("cpu.heat");
        sp.threads = 8;
        let s = eval("cpu.heat", "1.0.0", &sp, &ref_params("cpu.heat"), &ok_summary("cpu.heat", 1));
        let [Caveat::CustomSettings(list)] = s.caveats() else { panic!("{s:?}") };
        assert!(list.iter().any(|l| l.contains("threads 8")), "{list:?}");
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        assert_eq!(s.cell(), "10,000 *");
        assert_eq!(s.text(), "10,000");
        assert_eq!(s.note().as_deref(), Some("custom settings"));
    }

    #[test]
    fn engine_resolved_threads_stay_at_reference() {
        let mut sp = spec("cpu.heat");
        sp.threads = 32;
        sp.threads_auto = true;
        assert!(custom_settings(refr("cpu.heat"), &sp, &ref_params("cpu.heat")).is_empty());
        let json = serde_json::to_string(&sp).unwrap();
        let params = refr("cpu.heat").params_json;
        let sum = serde_json::to_string(&ok_summary("cpu.heat", 1)).unwrap();
        let s = evaluate_json("cpu.heat", "1.0.0", Some(&json), Some(params), Some(&sum));
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        sp.threads_auto = false;
        sp.threads = 8;
        let list = custom_settings(refr("cpu.heat"), &sp, &ref_params("cpu.heat"));
        assert!(list.iter().any(|l| l.contains("threads 8")), "{list:?}");
    }

    #[test]
    fn spec_json_without_threads_auto_reads_false() {
        let mut v = serde_json::to_value(spec("cpu.heat")).unwrap();
        assert!(v.get("threads_auto").is_none());
        v["threads"] = json!(8);
        let sp: RunSpec = serde_json::from_value(v).unwrap();
        assert!(!sp.threads_auto);
        assert_eq!(sp.threads, 8);
    }

    #[test]
    fn other_engine_settings_make_the_run_custom() {
        let mut sp = spec("cpu.heat");
        sp.pinning = Pinning::PhysicalFirst;
        sp.cores = vec![0, 1];
        sp.max_iterations = Some(5);
        sp.load_schedule = Some(engine::LoadSchedule::default());
        let list = custom_settings(refr("cpu.heat"), &sp, &ref_params("cpu.heat"));
        assert_eq!(
            list,
            vec![
                "pinning physical cores first (reference: none)",
                "core selection",
                "idle/load transitions",
                "iteration cap"
            ]
        );
    }

    #[test]
    fn rate_irrelevant_settings_stay_scored() {
        let mut sp = spec("cpu.heat");
        sp.mode = Mode::Stress;
        sp.duration = std::time::Duration::from_secs(5);
        sp.repeats = 7;
        sp.verify_every = 3;
        sp.seed = 99;
        sp.label = Some("x".into());
        sp.ambient_c = Some(21.0);
        sp.soak = Some(engine::Soak { idle_before_ms: 1000, cooldown_ms: 1000 });
        let s = eval("cpu.heat", "1.0.0", &sp, &ref_params("cpu.heat"), &ok_summary("cpu.heat", 1));
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
    }

    #[test]
    fn a_changed_param_names_the_key() {
        let mut p = ref_params("cpu.heat");
        p["size_log2"] = json!(12);
        p["isa"] = json!("avx2");
        let s = eval("cpu.heat", "1.0.0", &spec("cpu.heat"), &p, &ok_summary("cpu.heat", 1));
        let [c @ Caveat::CustomSettings(list)] = s.caveats() else { panic!("{s:?}") };
        assert_eq!(list, &vec!["isa avx2 (reference auto)".to_string(), "size_log2 12 (reference 13)".to_string()]);
        assert!(list.iter().any(|l| l.starts_with("isa")));
        assert_eq!(c.short(), "custom settings");
        assert_eq!(c.detail(), "custom settings: isa avx2 (reference auto), size_log2 12 (reference 13)");
        assert_eq!(
            s.note_detail().as_deref(),
            Some("Scored with caveats: custom settings: isa avx2 (reference auto), size_log2 12 (reference 13)")
        );
        assert!(scored(&s).0 > 0.0);
    }

    #[test]
    fn missing_and_extra_params_are_reported() {
        let mut p = ref_params("cpu.heat");
        p.as_object_mut().unwrap().remove("rounds");
        p["extra"] = json!(true);
        let d = params_diff(refr("cpu.heat"), &p);
        assert_eq!(d, vec!["extra true (reference unset)".to_string(), "rounds unset (reference 1400)".to_string()]);
        assert_eq!(params_diff(refr("cpu.heat"), &json!([1])), vec!["params unreadable".to_string()]);
    }

    #[test]
    fn ignored_params_do_not_matter() {
        let mut p = ref_params("storage.throughput");
        p["dir"] = json!("D:\\sbtest");
        let s = eval("storage.throughput", "0.1.0", &spec("storage.throughput"), &p, &ok_summary("storage.throughput", 2));
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        let mut g = ref_params("gpu.compute");
        g["device"] = json!(1);
        let s = eval("gpu.compute", "0.3.0", &spec("gpu.compute"), &g, &ok_summary("gpu.compute", 1));
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        // The ignore list is per reference: "dir" is a real param for a workload that does not ignore it.
        let mut m = ref_params("cpu.heat");
        m["dir"] = json!("x");
        assert!(!params_diff(refr("cpu.heat"), &m).is_empty());
    }

    #[test]
    fn numbers_compare_by_value() {
        let mut p = ref_params("cpu.heat");
        p["rounds"] = json!(1400.0);
        let s = eval("cpu.heat", "1.0.0", &spec("cpu.heat"), &p, &ok_summary("cpu.heat", 1));
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        p["rounds"] = json!(1400.5);
        assert!(!params_diff(refr("cpu.heat"), &p).is_empty());
    }

    #[test]
    fn errors_are_a_caveat_not_a_blocker() {
        let id = "cpu.heat";
        let sum = summary(RunStatus::CompletedWithErrors, 1, &[refr(id).ops_per_sec]);
        let s = eval(id, "1.0.0", &spec(id), &ref_params(id), &sum);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        assert_eq!(s.caveats(), [Caveat::Errors]);
        assert_eq!(s.cell(), "10,000 *");
        assert_eq!(s.note().as_deref(), Some("errors"));
        let mut hw = ok_summary(id, 1);
        hw.hw_errors = 1;
        assert_eq!(eval(id, "1.0.0", &spec(id), &ref_params(id), &hw).caveats(), [Caveat::Errors]);
        let mut ab = ok_summary(id, 1);
        ab.abandoned_workers = 1;
        assert_eq!(eval(id, "1.0.0", &spec(id), &ref_params(id), &ab).caveats(), [Caveat::Errors]);
    }

    #[test]
    fn caveats_keep_their_order() {
        let id = "cpu.heat";
        let mut sp = spec(id);
        sp.threads = 8;
        let sum = summary(RunStatus::Cancelled, 2, &[refr(id).ops_per_sec]);
        let s = eval(id, "1.0.0", &sp, &ref_params(id), &sum);
        let c = s.caveats();
        assert_eq!(c.len(), 3);
        assert_eq!(c[0], Caveat::Errors);
        assert_eq!(c[1], Caveat::Unfinished);
        assert!(matches!(c[2], Caveat::CustomSettings(_)));
        assert_eq!(s.note().as_deref(), Some("errors, incomplete, custom settings"));
        let d = s.note_detail().unwrap();
        assert!(d.starts_with("Scored with caveats: the run had errors; the run did not complete; custom settings: "));
    }

    #[test]
    fn unfinished_statuses_with_repeats_are_scored_with_a_caveat() {
        let id = "cpu.heat";
        for status in [RunStatus::Failed, RunStatus::Cancelled, RunStatus::Aborted] {
            let sum = summary(status, 0, &[refr(id).ops_per_sec]);
            let s = eval(id, "1.0.0", &spec(id), &ref_params(id), &sum);
            assert_eq!(s.caveats(), [Caveat::Unfinished], "{status:?}");
            assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        }
        // No usable repeat is still no data, whatever the status.
        let sum = summary(RunStatus::Failed, 0, &[]);
        assert_eq!(eval(id, "1.0.0", &spec(id), &ref_params(id), &sum), RunScore::NotScored(NotScored::NoData));
        // No summary at all is incomplete.
        let none = evaluate(id, "1.0.0", Some(&spec(id)), Some(&ref_params(id)), None);
        assert_eq!(none, RunScore::NotScored(NotScored::Incomplete));
        assert_eq!(NotScored::Incomplete.short(), "incomplete");
        assert_eq!(Caveat::Unfinished.short(), "incomplete");
        assert_eq!(Caveat::Errors.detail(), "the run had errors");
        assert_eq!(Caveat::Unfinished.detail(), "the run did not complete");
    }

    #[test]
    fn completed_run_at_reference_settings_has_no_caveats() {
        let id = "cpu.heat";
        let mut sp = spec(id);
        sp.threads = 16;
        sp.threads_auto = true;
        let s = eval(id, "1.0.0", &sp, &ref_params(id), &ok_summary(id, 2));
        assert!(s.caveats().is_empty());
        assert_eq!(s.cell(), "10,000");
    }

    #[test]
    fn test_workloads_are_not_benchmarks() {
        for id in NOT_BENCHMARKS {
            let s = evaluate(id, "1.0.0", None, None, None);
            assert_eq!(s, RunScore::NotScored(NotScored::NotABenchmark), "{id}");
        }
        assert_eq!(NotScored::NotABenchmark.short(), "test workload");
    }

    #[test]
    fn unknown_versions_and_ids_have_no_reference() {
        let s = evaluate("cpu.heat", "9.9.9", None, None, None);
        let RunScore::NotScored(n) = &s else { panic!("{s:?}") };
        let want = NotScored::NoReference { workload_id: "cpu.heat".into(), version: "9.9.9".into(), variant: None };
        assert_eq!(*n, want);
        assert_eq!(n.short(), "no reference (v9.9.9)");
        let plugin = evaluate("cpu.sample.xorshift", "1.2.3", None, None, None);
        assert!(matches!(plugin, RunScore::NotScored(NotScored::NoReference { .. })));
        // A version of the ray tracer without a row (the retired 0.1.0) is not scored either.
        let rt = evaluate_json("gpu.ray", "0.1.0", None, None, None);
        let RunScore::NotScored(n) = &rt else { panic!("{rt:?}") };
        assert_eq!(n.detail(), "Not scored: no reference value for gpu.ray v0.1.0 yet");
    }

    #[test]
    fn single_repeat_has_no_interval() {
        let s = eval("cpu.heat", "1.0.0", &spec("cpu.heat"), &ref_params("cpu.heat"), &ok_summary("cpu.heat", 1));
        assert_eq!(scored(&s).2, None);
    }

    #[test]
    fn interval_covers_the_spread() {
        let id = "cpu.heat";
        let o = refr(id).ops_per_sec;
        let sum = summary(RunStatus::Completed, 0, &[o * 0.9, o * 1.1]);
        let (score, n, ci) = scored(&eval(id, "1.0.0", &spec(id), &ref_params(id), &sum));
        assert!((score - 10_000.0).abs() < 1e-6);
        assert_eq!(n, 2);
        assert!(ci.is_some_and(|c| c > 0.0));
    }

    #[test]
    fn bad_repeats_are_dropped_not_averaged() {
        let id = "cpu.heat";
        let o = refr(id).ops_per_sec;
        let sum = summary(RunStatus::Completed, 0, &[o, f64::NAN, 0.0, o]);
        let (score, n, _) = scored(&eval(id, "1.0.0", &spec(id), &ref_params(id), &sum));
        assert_eq!(n, 2);
        assert!((score - 10_000.0).abs() < 1e-6);
    }

    #[test]
    fn all_bad_or_no_repeats_is_no_data() {
        let id = "cpu.heat";
        let sum = summary(RunStatus::Completed, 0, &[0.0, 0.0, -1.0]);
        let s = eval(id, "1.0.0", &spec(id), &ref_params(id), &sum);
        assert_eq!(s, RunScore::NotScored(NotScored::NoData));
        let empty = summary(RunStatus::Completed, 0, &[]);
        assert_eq!(eval(id, "1.0.0", &spec(id), &ref_params(id), &empty), RunScore::NotScored(NotScored::NoData));
        assert_eq!(NotScored::NoData.short(), "no data");
    }

    #[test]
    fn missing_spec_or_params_is_a_settings_caveat() {
        let id = "cpu.heat";
        let sum = ok_summary(id, 1);
        let unavailable = [Caveat::CustomSettings(vec!["settings unavailable".to_string()])];
        let s = evaluate(id, "1.0.0", None, Some(&ref_params(id)), Some(&sum));
        assert_eq!(s.caveats(), unavailable);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6);
        let s = evaluate(id, "1.0.0", Some(&spec(id)), None, Some(&sum));
        assert_eq!(s.caveats(), unavailable);
    }

    #[test]
    fn json_parse_failures_are_no_data_or_a_settings_caveat() {
        let id = "cpu.heat";
        let spec_json = serde_json::to_string(&spec(id)).unwrap();
        let params = refr(id).params_json;
        let sum = serde_json::to_string(&ok_summary(id, 1)).unwrap();
        let good = evaluate_json(id, "1.0.0", Some(&spec_json), Some(params), Some(&sum));
        assert!((scored(&good).0 - 10_000.0).abs() < 1e-6);
        let unavailable = [Caveat::CustomSettings(vec!["settings unavailable".to_string()])];
        assert_eq!(evaluate_json(id, "1.0.0", Some("{"), Some(params), Some(&sum)).caveats(), unavailable);
        assert_eq!(evaluate_json(id, "1.0.0", Some(&spec_json), Some("nope"), Some(&sum)).caveats(), unavailable);
        assert_eq!(evaluate_json(id, "1.0.0", None, Some(params), Some(&sum)).caveats(), unavailable);
        let bad = RunScore::NotScored(NotScored::NoData);
        assert_eq!(evaluate_json(id, "1.0.0", Some(&spec_json), Some(params), Some("{}")), bad);
        // No summary yet is incomplete, not bad data.
        let unfinished = evaluate_json(id, "1.0.0", Some(&spec_json), Some(params), None);
        assert_eq!(unfinished, RunScore::NotScored(NotScored::Incomplete));
        // Unscorable ids are reported as such even with garbage columns.
        let tests = evaluate_json("mem.stability", "1.0.0", Some("{"), Some("{"), Some("{"));
        assert_eq!(tests, RunScore::NotScored(NotScored::NotABenchmark));
    }

    #[test]
    fn cell_and_details() {
        let sc = scored_at(10_412.6);
        assert_eq!(sc.cell(), "10,413");
        let custom =
            Caveat::CustomSettings(vec!["threads 8 (reference: auto)".into(), "rounds 5 (reference 1400)".into()]);
        assert_eq!(custom.detail(), "custom settings: threads 8 (reference: auto), rounds 5 (reference 1400)");
        let marked = caveated(10_412.6, vec![custom]);
        assert_eq!(marked.cell(), "10,413 *");
        assert_eq!(marked.text(), "10,413");
        assert_eq!(RunScore::NotScored(NotScored::NoData).note().as_deref(), Some("no data"));
        assert_eq!(
            RunScore::NotScored(NotScored::NoData).note_detail().as_deref(),
            Some("Not scored: the run has no usable result data")
        );
        assert!(RunScore::NotScored(NotScored::NoData).caveats().is_empty());
        for n in [
            NotScored::NotABenchmark,
            NotScored::Incomplete,
            NotScored::NoData,
            NotScored::NoReference { workload_id: "a".into(), version: "1".into(), variant: None },
            NotScored::NoReference { workload_id: "a".into(), version: "1".into(), variant: Some("math x".into()) },
        ] {
            assert!(n.detail().starts_with("Not scored: "), "{n:?}");
        }
        const { assert!(SCORE_SCALE > 0.0) };
    }

    /// The reference box persisted these exact params strings; replaying them must score as the reference.
    #[test]
    fn replayed_reference_runs_score_ten_thousand() {
        for id in ["cpu.heat", "mem.bandwidth", "storage.throughput"] {
            let r = refr(id);
            let mut params = r.params_json.to_string();
            if id == "storage.throughput" {
                params = params.replace(r#""dir":"""#, r#""dir":"D:\\sbtest""#);
                assert!(params.contains("sbtest"));
            }
            let spec_json = serde_json::to_string(&spec(id)).unwrap();
            let sum = serde_json::to_string(&summary(RunStatus::Completed, 0, &[r.ops_per_sec; 3])).unwrap();
            let s = evaluate_json(id, r.version, Some(&spec_json), Some(&params), Some(&sum));
            assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{id}: {s:?}");
        }
    }

    /// Records one finished run through a store recorder.
    fn record(store: &mut crate::Store, id: &str, version: &str, params: Value, sum: RunSummary) -> crate::RunId {
        let descriptor = Descriptor {
            id: id.into(),
            version: version.into(),
            class: WorkloadClass::Cpu,
            name: "n".into(),
            description: "d".into(),
            stresses: Vec::new(),
            params_schema: json!({"type": "object"}),
            default_params: params.clone(),
            ops_unit: "op".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        };
        let mut rec = store.recorder();
        let run = rec
            .record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec: spec(id),
                descriptor,
                resolved_params: params,
                threads: 1,
                channels: Vec::new(),
                system: engine::SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        rec.record(&RunEvent::Finished(sum)).unwrap();
        rec.finish().unwrap();
        run
    }

    fn step<'a>(name: &'a str, id: &'a str, skipped: bool, score: Option<&'a RunScore>) -> SuiteStep<'a> {
        SuiteStep { name, workload_id: id, skipped, score }
    }

    fn scored_at(v: f64) -> RunScore {
        caveated(v, Vec::new())
    }

    fn caveated(v: f64, caveats: Vec<Caveat>) -> RunScore {
        RunScore::Scored { score: v, repeat_scores: vec![v], ci95_half: None, caveats }
    }

    #[test]
    fn composite_is_the_geomean_of_scored_steps() {
        let (a, b) = (scored_at(1_000.0), scored_at(100_000.0));
        let steps = [step("a", "cpu.heat", false, Some(&a)), step("b", "cpu.clock", false, Some(&b))];
        let SuiteScore::Scored { score, steps, caveat_steps } = suite_composite(&steps) else { panic!() };
        assert!((score - 10_000.0).abs() < 1e-6);
        assert_eq!(steps, 2);
        assert!(caveat_steps.is_empty());
    }

    #[test]
    fn composite_includes_steps_with_caveats_and_names_them() {
        let a = scored_at(1_000.0);
        let b = caveated(100_000.0, vec![Caveat::Errors]);
        let c = caveated(10_000.0, vec![Caveat::Unfinished]);
        let steps =
            [step("a", "cpu.heat", false, Some(&a)), step("b", "cpu.clock", false, Some(&b)), step("c", "cpu.heat", false, Some(&c))];
        let SuiteScore::Scored { score, steps, caveat_steps } = suite_composite(&steps) else { panic!() };
        assert!((score - 10_000.0).abs() < 1e-6);
        assert_eq!(steps, 3);
        assert_eq!(caveat_steps, vec!["b".to_string(), "c".to_string()]);
    }

    #[test]
    fn composite_ignores_skipped_and_test_steps() {
        let (a, nb) = (scored_at(8_000.0), RunScore::NotScored(NotScored::NotABenchmark));
        let custom = RunScore::NotScored(NotScored::NoData);
        let steps = [
            step("a", "cpu.heat", false, Some(&a)),
            step("skipped", "gpu.compute", true, None),
            step("skipped2", "gpu.compute", true, Some(&custom)),
            step("pattern", "mem.stability", false, None),
            step("pattern2", "mem.stability", false, Some(&custom)),
            step("nb", "cpu.other", false, Some(&nb)),
        ];
        let SuiteScore::Scored { score, steps, .. } = suite_composite(&steps) else { panic!() };
        assert!((score - 8_000.0).abs() < 1e-6);
        assert_eq!(steps, 1);
    }

    #[test]
    fn composite_is_blocked_by_an_unscored_step() {
        let a = scored_at(8_000.0);
        let steps = [step("a", "cpu.heat", false, Some(&a)), step("b", "cpu.clock", false, None)];
        assert_eq!(suite_composite(&steps), SuiteScore::NotScored("b: no result".into()));
        let bad = RunScore::NotScored(NotScored::NoData);
        let steps = [step("a", "cpu.heat", false, Some(&a)), step("c", "cpu.clock", false, Some(&bad))];
        assert_eq!(suite_composite(&steps), SuiteScore::NotScored("c: no data".into()));
    }

    #[test]
    fn composite_without_benchmark_steps() {
        assert_eq!(suite_composite(&[]), SuiteScore::NotScored("no benchmark steps".into()));
        let steps = [step("p", "mem.stability", false, None), step("v", "gpu.vram", false, None)];
        assert_eq!(suite_composite(&steps), SuiteScore::NotScored("no benchmark steps".into()));
    }

    #[test]
    fn pooled_score_is_the_mean_of_all_repeat_scores() {
        let a = RunScore::Scored { score: 150.0, repeat_scores: vec![100.0, 200.0], ci95_half: None, caveats: vec![] };
        let b = RunScore::Scored { score: 600.0, repeat_scores: vec![600.0], ci95_half: None, caveats: vec![] };
        assert!((pooled_score([&a, &b]).unwrap() - 300.0).abs() < 1e-9);
        let bad = RunScore::NotScored(NotScored::NoData);
        assert_eq!(pooled_score([&a, &bad]), None);
        assert_eq!(pooled_score(std::iter::empty::<&RunScore>()), None);
        let marked =
            RunScore::Scored { score: 150.0, repeat_scores: vec![100.0, 200.0], ci95_half: None, caveats: vec![Caveat::Errors] };
        assert!((pooled_score([&marked, &b]).unwrap() - 300.0).abs() < 1e-9);
    }

    #[test]
    fn pooled_caveats_dedupe_in_caveat_order() {
        let with = |c: Vec<Caveat>| caveated(1.0, c);
        let custom = || Caveat::CustomSettings(vec!["x".into()]);
        let a = with(vec![Caveat::Errors, custom()]);
        let b = with(vec![Caveat::Unfinished, custom()]);
        let c = with(vec![Caveat::Errors]);
        let nope = RunScore::NotScored(NotScored::NoData);
        assert_eq!(
            pooled_caveats([&b, &a, &c, &nope]),
            vec!["errors".to_string(), "incomplete".to_string(), "custom settings".to_string()]
        );
        assert_eq!(pooled_caveats([&custom_only(), &nope]), vec!["custom settings".to_string()]);
        let clean = scored_at(5.0);
        assert!(pooled_caveats([&clean, &nope]).is_empty());
        assert!(pooled_caveats(std::iter::empty::<&RunScore>()).is_empty());
    }

    fn custom_only() -> RunScore {
        caveated(1.0, vec![Caveat::CustomSettings(vec!["y".into()])])
    }

    #[test]
    fn repeat_score_uses_the_reference() {
        let o = refr("cpu.heat").ops_per_sec;
        assert!((repeat_score("cpu.heat", "1.0.0", o * 2.0).unwrap() - 20_000.0).abs() < 1e-6);
        assert_eq!(repeat_score("mem.stability", "1.0.0", 1.0), None);
        assert_eq!(repeat_score("cpu.heat", "9.9.9", 1.0), None);
    }

    static T_SELECTORS: &[VariantSelector] = &[
        VariantSelector {
            workload_id: "x.variant",
            param: "math",
            default: "fp32",
            variants: &[("fp32", "FLOP"), ("fp16", "FLOP"), ("bf16", "FLOP"), ("int32", "IOP")],
        },
        VariantSelector {
            workload_id: "x.same",
            param: "api",
            default: "d3d12",
            variants: &[("d3d12", "frames"), ("vulkan", "frames")],
        },
    ];

    static T_REFS: &[Reference] = &[
        Reference {
            workload_id: "x.variant",
            version: "1.0.0",
            variant: "fp32",
            ops_per_sec: 1.0e12,
            params_json: r#"{"math":"fp32","n":1}"#,
            ignore_params: &[],
        },
        Reference {
            workload_id: "x.variant",
            version: "1.0.0",
            variant: "fp16",
            ops_per_sec: 2.0e12,
            params_json: r#"{"math":"fp16","n":1}"#,
            ignore_params: &[],
        },
        Reference {
            workload_id: "x.same",
            version: "1.0.0",
            variant: "d3d12",
            ops_per_sec: 1.0e3,
            params_json: r#"{"api":"d3d12","n":1}"#,
            ignore_params: &[],
        },
    ];

    fn t_eval(id: &str, params: Option<&Value>, ops: f64) -> RunScore {
        let sum = summary(RunStatus::Completed, 0, &[ops]);
        evaluate_in(T_REFS, T_SELECTORS, id, "1.0.0", Some(&spec(id)), params, Some(&sum))
    }

    #[test]
    fn test_tables_rows_record_their_variant() {
        for r in T_REFS {
            let sel = T_SELECTORS.iter().find(|s| s.workload_id == r.workload_id).unwrap();
            let v: Value = serde_json::from_str(r.params_json).unwrap();
            assert_eq!(v[sel.param], json!(r.variant));
        }
    }

    #[test]
    fn variant_run_scores_against_its_own_reference() {
        let s = t_eval("x.variant", Some(&json!({"math": "fp16", "n": 1})), 2.0e12);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert!(s.caveats().is_empty(), "{s:?}");
        let s = t_eval("x.variant", Some(&json!({"math": "fp32", "n": 1})), 1.0e12);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert!(s.caveats().is_empty(), "{s:?}");
        // The param absent resolves to the default variant.
        let s = t_eval("x.variant", Some(&json!({"n": 1})), 1.0e12);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        // The JSON path reads the variant from the stored params too.
        let spec_json = serde_json::to_string(&spec("x.variant")).unwrap();
        let sum = serde_json::to_string(&summary(RunStatus::Completed, 0, &[2.0e12])).unwrap();
        let params = r#"{"math":"fp16","n":1}"#;
        let s = evaluate_json_in(T_REFS, T_SELECTORS, "x.variant", "1.0.0", Some(&spec_json), Some(params), Some(&sum));
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert!(s.caveats().is_empty(), "{s:?}");
    }

    #[test]
    fn same_unit_variant_falls_back_with_custom_settings_caveat() {
        let s = t_eval("x.variant", Some(&json!({"math": "bf16", "n": 1})), 1.0e12);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert_eq!(s.caveats(), [Caveat::CustomSettings(vec!["math bf16 (reference fp32)".to_string()])]);
        assert_eq!(s.cell(), "10,000 *");
    }

    #[test]
    fn different_unit_variant_is_not_scored() {
        let s = t_eval("x.variant", Some(&json!({"math": "int32", "n": 1})), 1.0e12);
        let RunScore::NotScored(n) = &s else { panic!("{s:?}") };
        let want = NotScored::NoReference {
            workload_id: "x.variant".into(),
            version: "1.0.0".into(),
            variant: Some("math int32".into()),
        };
        assert_eq!(*n, want);
        assert_eq!(n.short(), "no reference (v1.0.0, math int32)");
        assert_eq!(n.detail(), "Not scored: no reference value for x.variant v1.0.0 (math int32) yet");
        // A variant the workload does not declare has no unit, so no reference either.
        let s = t_eval("x.variant", Some(&json!({"math": "fp64", "n": 1})), 1.0e12);
        assert!(matches!(s, RunScore::NotScored(NotScored::NoReference { variant: Some(_), .. })), "{s:?}");
        // The no-reference check still comes before the summary is read.
        let bad = evaluate_json_in(
            T_REFS,
            T_SELECTORS,
            "x.variant",
            "1.0.0",
            None,
            Some(r#"{"math":"int32"}"#),
            Some("{}"),
        );
        assert!(matches!(bad, RunScore::NotScored(NotScored::NoReference { .. })), "{bad:?}");
    }

    /// cpu.clock scores per `method`, cycle included; mem.bandwidth scores per `kernel`.
    #[test]
    fn cpu_clock_and_mem_bandwidth_score_per_variant() {
        let row = |id: &str, variant: &str| {
            let version = if id == "cpu.clock" { "1.0.0" } else { "1.1.0" };
            analysis::score::reference_variant(id, version, variant).unwrap()
        };
        // A cpu.clock run with every param at its default and method "sort" is the sort row: no custom-settings
        // caveat, and the other methods' params do not matter.
        let sort = row("cpu.clock", "sort");
        let mut p: Value = serde_json::from_str(sort.params_json).unwrap();
        let sum = summary(RunStatus::Completed, 0, &[sort.ops_per_sec; 2]);
        let s = eval("cpu.clock", "1.0.0", &spec("cpu.clock"), &p, &sum);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert!(s.caveats().is_empty(), "{s:?}");
        p["hash_rounds"] = json!(7);
        p["chase_size_kib"] = json!(64);
        let s = eval("cpu.clock", "1.0.0", &spec("cpu.clock"), &p, &sum);
        assert!(s.caveats().is_empty(), "{s:?}");
        // ... but a param of its own method does.
        p["sort_rounds"] = json!(7);
        let s = eval("cpu.clock", "1.0.0", &spec("cpu.clock"), &p, &sum);
        assert_eq!(s.caveats(), [Caveat::CustomSettings(vec!["sort_rounds 7 (reference 110)".to_string()])]);
        // Each method is scored against its own row.
        for (m, unit) in [("hash", "words"), ("mix", "lane-steps"), ("chase", "loads")] {
            let r = row("cpu.clock", m);
            let params: Value = serde_json::from_str(r.params_json).unwrap();
            let sum = summary(RunStatus::Completed, 0, &[r.ops_per_sec * 2.0]);
            let s = eval("cpu.clock", "1.0.0", &spec("cpu.clock"), &params, &sum);
            assert!((scored(&s).0 - 20_000.0).abs() < 1e-6, "{m} ({unit}): {s:?}");
            assert!(s.caveats().is_empty(), "{m}: {s:?}");
        }
        // cycle scores against its own row: 10,000 at the row's ops, no caveats.
        let cycle_row = row("cpu.clock", "cycle");
        let mut cycle: Value = serde_json::from_str(cycle_row.params_json).unwrap();
        let sum = summary(RunStatus::Completed, 0, &[cycle_row.ops_per_sec; 2]);
        let s = eval("cpu.clock", "1.0.0", &spec("cpu.clock"), &cycle, &sum);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert!(s.caveats().is_empty(), "{s:?}");
        // cycle runs all four methods, so a param of any of them is a custom setting.
        cycle["sort_rounds"] = json!(7);
        let s = eval("cpu.clock", "1.0.0", &spec("cpu.clock"), &cycle, &sum);
        assert_eq!(s.caveats(), [Caveat::CustomSettings(vec!["sort_rounds 7 (reference 110)".to_string()])]);
        // An absent method is the default, cycle: scored against its row, with the unset method as a custom setting.
        cycle["sort_rounds"] = json!(110);
        cycle.as_object_mut().unwrap().remove("method");
        let s = eval("cpu.clock", "1.0.0", &spec("cpu.clock"), &cycle, &sum);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert_eq!(s.caveats(), [Caveat::CustomSettings(vec!["method unset (reference cycle)".to_string()])]);

        // mem.bandwidth: every kernel is scored against its own row, with no caveat.
        for k in ["read", "write", "copy", "write_nt", "copy_nt"] {
            let r = row("mem.bandwidth", k);
            let mut params = ref_params("mem.bandwidth");
            params["kernel"] = json!(k);
            let sum = summary(RunStatus::Completed, 0, &[r.ops_per_sec]);
            let s = eval("mem.bandwidth", "1.1.0", &spec("mem.bandwidth"), &params, &sum);
            assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{k}: {s:?}");
            assert!(s.caveats().is_empty(), "{k}: {s:?}");
        }
        // An unset kernel is the default, read. A same-unit fallback to another row is covered by the synthetic
        // x.variant / x.same tests above and below.
        let mut unset = ref_params("mem.bandwidth");
        unset.as_object_mut().unwrap().remove("kernel");
        let sum = summary(RunStatus::Completed, 0, &[row("mem.bandwidth", "read").ops_per_sec]);
        let s = eval("mem.bandwidth", "1.1.0", &spec("mem.bandwidth"), &unset, &sum);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert_eq!(s.caveats(), [Caveat::CustomSettings(vec!["kernel unset (reference read)".to_string()])]);
    }

    /// The ten captures the reference rows were taken from, each scored back against its row: 10,000 within the 4
    /// significant figures the row keeps, at the row's own params, with no caveats.
    #[test]
    fn reference_captures_score_10000() {
        let captures: [(&str, &str, &str, &str, [f64; 3]); 10] = [
            ("gpu.raster", "0.2.0", "api", "d3d12", [453172264.9784642, 453355754.0050432, 453405139.61332226]),
            ("gpu.raster", "0.2.0", "api", "vulkan", [443430637.04078615, 443453445.0287919, 443449061.4157437]),
            ("gpu.ray", "0.2.0", "api", "d3d12", [9996057856.071085, 9977951403.213106, 9992926962.582071]),
            ("gpu.ray", "0.2.0", "api", "vulkan", [16280117965.254637, 16280639866.196499, 16270861970.760662]),
            ("cpu.clock", "1.0.0", "method", "cycle", [32927702351.449337, 33079514542.02131, 32991768958.484505]),
            ("cpu.clock", "1.0.0", "method", "chase", [912893986.4572487, 903233465.0583453, 907873575.6504612]),
            ("mem.bandwidth", "1.1.0", "kernel", "write", [41615.02343376254, 41645.06739001743, 41311.68421421298]),
            ("mem.bandwidth", "1.1.0", "kernel", "copy", [91149.06653650115, 91483.97696122222, 90922.14978901498]),
            (
                "mem.bandwidth",
                "1.1.0",
                "kernel",
                "write_nt",
                [100056.28600616733, 98827.80674257776, 98335.01329327075],
            ),
            ("mem.bandwidth", "1.1.0", "kernel", "copy_nt", [91928.53782008191, 91371.67002480364, 92484.03010714294]),
        ];
        for (id, version, param, variant, ops) in captures {
            let r = analysis::score::reference_variant(id, version, variant).expect(variant);
            let params: Value = serde_json::from_str(r.params_json).unwrap();
            assert_eq!(params[param], json!(variant), "{id} {variant}");
            let s = eval(id, version, &spec(id), &params, &summary(RunStatus::Completed, 0, &ops));
            let score = scored(&s).0;
            assert!((score - 10_000.0).abs() <= 10.0, "{id} {variant}: {score}");
            assert!(s.caveats().is_empty(), "{id} {variant}: {s:?}");
        }
    }

    #[test]
    fn variant_unknown_params() {
        let unavailable = [Caveat::CustomSettings(vec!["settings unavailable".to_string()])];
        for params in [None, Some(&json!([1])), Some(&json!({"math": 3}))] {
            let s = t_eval("x.variant", params, 1.0e12);
            let RunScore::NotScored(n) = &s else { panic!("{s:?}") };
            assert!(matches!(n, NotScored::NoReference { variant: None, .. }), "{n:?}");
            assert_eq!(n.short(), "no reference (v1.0.0)");
        }
        // Every variant of x.same is in one unit: the default variant's row applies.
        let s = t_eval("x.same", None, 1.0e3);
        assert!((scored(&s).0 - 10_000.0).abs() < 1e-6, "{s:?}");
        assert_eq!(s.caveats(), unavailable);
        // Unparsable stored params are the same as missing ones.
        let sum = serde_json::to_string(&summary(RunStatus::Completed, 0, &[1.0e12])).unwrap();
        let none = evaluate_json_in(T_REFS, T_SELECTORS, "x.variant", "1.0.0", None, Some("nope"), Some(&sum));
        assert!(matches!(none, RunScore::NotScored(NotScored::NoReference { variant: None, .. })), "{none:?}");
        let same = evaluate_json_in(T_REFS, T_SELECTORS, "x.same", "1.0.0", None, Some("nope"), Some(&sum));
        assert_eq!(same.caveats(), unavailable);
    }

    #[test]
    fn repeat_score_for_uses_the_run_variant() {
        let rs = |params: Option<&Value>, ops: f64| {
            repeat_score_for_in(T_REFS, T_SELECTORS, "x.variant", "1.0.0", params, ops)
        };
        let fp16 = rs(Some(&json!({"math": "fp16"})), 2.0e12).unwrap();
        assert!((fp16 - 10_000.0).abs() < 1e-6);
        let bf16 = rs(Some(&json!({"math": "bf16"})), 1.0e12).unwrap();
        assert!((bf16 - 10_000.0).abs() < 1e-6);
        assert_eq!(rs(Some(&json!({"math": "int32"})), 1.0e12), None);
        assert_eq!(rs(None, 1.0e12), None);
        // Without a selector the params do not matter, and the statics agree with repeat_score.
        let o = refr("cpu.heat").ops_per_sec;
        let want = repeat_score("cpu.heat", "1.0.0", o).unwrap();
        assert!((want - 10_000.0).abs() < 1e-6);
        assert_eq!(repeat_score_for("cpu.heat", "1.0.0", Some(&json!({"anything": 1})), o), Some(want));
        assert_eq!(repeat_score_for("cpu.heat", "1.0.0", None, o), Some(want));
        assert_eq!(repeat_score_for("mem.stability", "1.0.0", None, 1.0), None);
        assert_eq!(repeat_score_for("cpu.heat", "9.9.9", None, 1.0), None);
    }

    #[test]
    fn run_rows_carry_version_and_score() {
        let mut store = crate::Store::open_in_memory().unwrap();
        let id = "cpu.heat";
        let ops = refr(id).ops_per_sec;
        let good = record(&mut store, id, "1.0.0", ref_params(id), summary(RunStatus::Completed, 0, &[ops, ops]));
        let errored = record(
            &mut store,
            id,
            "1.0.0",
            ref_params(id),
            summary(RunStatus::CompletedWithErrors, 2, &[ops]),
        );
        let old = record(&mut store, id, "0.9.0", ref_params(id), summary(RunStatus::Completed, 0, &[ops]));

        let rows = store.list_runs(10).unwrap();
        assert_eq!(rows.len(), 3);
        let by_id = |i: crate::RunId| rows.iter().find(|r| r.id == i).unwrap();
        assert_eq!(by_id(good).workload_version, "1.0.0");
        assert!((scored(&by_id(good).score).0 - 10_000.0).abs() < 1e-6);
        assert_eq!(by_id(errored).score.caveats(), [Caveat::Errors]);
        assert!((scored(&by_id(errored).score).0 - 10_000.0).abs() < 1e-6);
        assert_eq!(by_id(old).workload_version, "0.9.0");
        assert!(matches!(by_id(old).score, RunScore::NotScored(NotScored::NoReference { .. })));

        let detail = store.get_run(good).unwrap();
        assert_eq!(detail.row.workload_version, "1.0.0");
        assert!((scored(&detail.row.score).0 - 10_000.0).abs() < 1e-6);
        let again = store.get_runs(&[good, errored]).unwrap();
        assert_eq!(again[1].score.caveats(), [Caveat::Errors]);
    }
}

#[cfg(test)]
mod bench_tests {
    use super::*;
    use analysis::bench::PartThreads;
    use engine::{PartSummary, RepeatSummary};
    use serde_json::json;
    use workload_api::Mode;

    const fn row(id: &'static str, variant: &'static str, ops: f64) -> Reference {
        Reference { workload_id: id, version: "1.0.0", variant, ops_per_sec: ops, params_json: "{}", ignore_params: &[] }
    }

    static T_REFS: &[Reference] = &[row("x.one", "", 100.0), row("x.two", "", 50.0), row("bench.t", "three", 10.0)];

    const fn part(key: &'static str, reference: (&'static str, &'static str, &'static str)) -> BenchPart {
        BenchPart {
            key,
            name: key,
            workload_id: "x.one",
            version: "1.0.0",
            params_json: "{}",
            threads: PartThreads::All,
            unit: "ops",
            reference,
            reason: "test",
        }
    }

    static PARTS: [BenchPart; 3] = [
        part("one", ("x.one", "1.0.0", "")),
        part("two", ("x.two", "1.0.0", "")),
        part("three", ("bench.t", "1.0.0", "three")),
    ];
    static PARTS_MISSING: [BenchPart; 3] = [
        part("one", ("x.one", "1.0.0", "")),
        part("two", ("x.nope", "1.0.0", "")),
        part("three", ("bench.t", "1.0.0", "three")),
    ];
    /// One part per group: the overall score equals phase A's flat geomean of the parts.
    static SINGLES: [BenchGroup; 3] = [
        BenchGroup { key: "g1", name: "One", parts: &["one"], in_overall: true },
        BenchGroup { key: "g2", name: "Two", parts: &["two"], in_overall: true },
        BenchGroup { key: "g3", name: "Three", parts: &["three"], in_overall: true },
    ];
    /// Two groups: (one, two) and (three).
    static PAIRED: [BenchGroup; 2] = [
        BenchGroup { key: "ab", name: "A and B", parts: &["one", "two"], in_overall: true },
        BenchGroup { key: "c", name: "C", parts: &["three"], in_overall: true },
    ];
    /// Like SINGLES, but the headline of `three` is outside the overall score.
    static OUTSIDE_ONE: [BenchGroup; 3] = [
        BenchGroup { key: "g1", name: "One", parts: &["one"], in_overall: true },
        BenchGroup { key: "g2", name: "Two", parts: &["two"], in_overall: true },
        BenchGroup { key: "g3", name: "Three", parts: &["three"], in_overall: false },
    ];
    /// Only `one` counts in the overall score; the headlines of `two` and `three` are outside it.
    static OUTSIDE_TWO: [BenchGroup; 3] = [
        BenchGroup { key: "g1", name: "One", parts: &["one"], in_overall: true },
        BenchGroup { key: "g2", name: "Two", parts: &["two"], in_overall: false },
        BenchGroup { key: "g3", name: "Three", parts: &["three"], in_overall: false },
    ];
    /// `two` has no reference row (PARTS_MISSING) and is the headline outside the overall score.
    static OUTSIDE_MISSING: [BenchGroup; 3] = [
        BenchGroup { key: "g1", name: "One", parts: &["one"], in_overall: true },
        BenchGroup { key: "g3", name: "Three", parts: &["three"], in_overall: true },
        BenchGroup { key: "g2", name: "Two", parts: &["two"], in_overall: false },
    ];
    static DEF: BenchDef = BenchDef {
        id: "bench.t",
        name: "T",
        version: "1.0.0",
        description: "T.",
        parts: &PARTS,
        groups: &SINGLES,
        forward_param: Some("device"),
    };
    static DEF_PAIRED: BenchDef = BenchDef {
        id: "bench.t",
        name: "T",
        version: "1.0.0",
        description: "T.",
        parts: &PARTS,
        groups: &PAIRED,
        forward_param: Some("device"),
    };
    static DEF_MISSING: BenchDef = BenchDef {
        id: "bench.t",
        name: "T",
        version: "1.0.0",
        description: "T.",
        parts: &PARTS_MISSING,
        groups: &SINGLES,
        forward_param: Some("device"),
    };
    static DEF_OUTSIDE_ONE: BenchDef = BenchDef {
        id: "bench.t",
        name: "T",
        version: "1.0.0",
        description: "T.",
        parts: &PARTS,
        groups: &OUTSIDE_ONE,
        forward_param: Some("device"),
    };
    static DEF_OUTSIDE_TWO: BenchDef = BenchDef {
        id: "bench.t",
        name: "T",
        version: "1.0.0",
        description: "T.",
        parts: &PARTS,
        groups: &OUTSIDE_TWO,
        forward_param: Some("device"),
    };
    static DEF_OUTSIDE_MISSING: BenchDef = BenchDef {
        id: "bench.t",
        name: "T",
        version: "1.0.0",
        description: "T.",
        parts: &PARTS_MISSING,
        groups: &OUTSIDE_MISSING,
        forward_param: Some("device"),
    };

    fn rep(i: u32, parts: &[(&str, f64)]) -> RepeatSummary {
        RepeatSummary {
            repeat: i,
            wall_ns: 1,
            busy_ns: 1,
            ops: 1,
            bytes: 0,
            ops_per_sec: 12345.0,
            iterations: 1,
            errors: 0,
            parts: parts
                .iter()
                .map(|(k, v)| PartSummary { part: (*k).to_string(), ops: 1, busy_ns: 1, ops_per_sec: *v })
                .collect(),
            skipped_parts: Vec::new(),
        }
    }

    fn run(status: RunStatus, errors: u64, reps: Vec<RepeatSummary>) -> RunSummary {
        RunSummary {
            status,
            wall_ns: 10,
            iterations: 1,
            errors,
            repeats: reps,
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    fn spec() -> RunSpec {
        RunSpec::new("bench.t", Mode::Bench)
    }

    fn eval(def: &BenchDef, version: &str, sp: Option<&RunSpec>, sum: Option<&RunSummary>) -> RunScore {
        evaluate_bench(T_REFS, def, version, sp, Some(&json!({"device": -1})), sum)
    }

    /// Two repeats: parts at (200, 25, 40) and (400, 100, 10) against references (100, 50, 10).
    fn two_repeats() -> RunSummary {
        run(
            RunStatus::Completed,
            0,
            vec![
                rep(0, &[("one", 200.0), ("two", 25.0), ("three", 40.0)]),
                rep(1, &[("one", 400.0), ("two", 100.0), ("three", 10.0)]),
            ],
        )
    }

    fn scored(s: &RunScore) -> (f64, Vec<f64>, Option<f64>) {
        match s {
            RunScore::Scored { score, repeat_scores, ci95_half, .. } => (*score, repeat_scores.clone(), *ci95_half),
            other => panic!("expected Scored, got {other:?}"),
        }
    }

    #[test]
    fn repeat_score_is_the_geomean_of_the_part_scores_and_the_run_score_their_mean() {
        let s = eval(&DEF, "1.0.0", Some(&spec()), Some(&two_repeats()));
        // Repeat 0: scores 20000, 5000, 40000 -> cbrt(4e12); repeat 1: 40000, 20000, 10000 -> cbrt(8e12).
        let (r0, r1) = ((2.0e4_f64 * 5.0e3 * 4.0e4).cbrt(), (4.0e4_f64 * 2.0e4 * 1.0e4).cbrt());
        let (score, reps, ci) = scored(&s);
        assert!((reps[0] - r0).abs() < 1e-6 && (reps[1] - r1).abs() < 1e-6, "{reps:?}");
        assert!((score - (r0 + r1) / 2.0).abs() < 1e-6, "{score}");
        assert!(ci.is_some());
        assert!(s.caveats().is_empty(), "{:?}", s.caveats());
    }

    #[test]
    fn a_repeat_missing_a_part_is_skipped() {
        let mut sum = two_repeats();
        sum.repeats.push(rep(2, &[("one", 1.0e9), ("two", 1.0e9)]));
        sum.repeats[0].parts[1].ops_per_sec = f64::NAN;
        let (score, reps, ci) = scored(&eval(&DEF, "1.0.0", Some(&spec()), Some(&sum)));
        assert_eq!(reps.len(), 1);
        assert!((score - (4.0e4_f64 * 2.0e4 * 1.0e4).cbrt()).abs() < 1e-6);
        assert_eq!(ci, None);
        // A zero part is as unusable as a missing one.
        let mut sum = two_repeats();
        sum.repeats[1].parts[0].ops_per_sec = 0.0;
        assert_eq!(scored(&eval(&DEF, "1.0.0", Some(&spec()), Some(&sum))).1.len(), 1);
    }

    #[test]
    fn no_usable_repeat_is_no_data_and_no_summary_is_incomplete() {
        let sum = run(RunStatus::Completed, 0, vec![rep(0, &[("one", 1.0), ("two", 1.0)])]);
        assert_eq!(eval(&DEF, "1.0.0", Some(&spec()), Some(&sum)), RunScore::NotScored(NotScored::NoData));
        let sum = run(RunStatus::Completed, 0, Vec::new());
        assert_eq!(eval(&DEF, "1.0.0", Some(&spec()), Some(&sum)), RunScore::NotScored(NotScored::NoData));
        // A run of the engine without parts (old runs, plugins) has none either.
        let sum = run(RunStatus::Completed, 0, vec![rep(0, &[])]);
        assert_eq!(eval(&DEF, "1.0.0", Some(&spec()), Some(&sum)), RunScore::NotScored(NotScored::NoData));
        assert_eq!(eval(&DEF, "1.0.0", Some(&spec()), None), RunScore::NotScored(NotScored::Incomplete));
    }

    #[test]
    fn another_version_has_no_reference() {
        assert_eq!(
            eval(&DEF, "2.0.0", Some(&spec()), Some(&two_repeats())),
            RunScore::NotScored(NotScored::NoReference {
                workload_id: "bench.t".into(),
                version: "2.0.0".into(),
                variant: None
            })
        );
    }

    #[test]
    fn a_part_without_a_row_blocks_the_score_but_not_the_part_results() {
        let sum = two_repeats();
        let s = eval(&DEF_MISSING, "1.0.0", Some(&spec()), Some(&sum));
        let RunScore::NotScored(n) = &s else { panic!("{s:?}") };
        assert_eq!(
            *n,
            NotScored::NoReference { workload_id: "bench.t".into(), version: "1.0.0".into(), variant: Some("part two".into()) }
        );
        assert_eq!(n.short(), "no reference (v1.0.0, part two)");
        assert!(n.detail().contains("(part two)"), "{}", n.detail());
        let parts = part_scores_in(T_REFS, &DEF_MISSING, "1.0.0", Some(&sum)).unwrap();
        let scores: Vec<(&str, Option<f64>)> = parts.iter().map(|p| (p.key.as_str(), p.score)).collect();
        assert_eq!(scores, [("one", Some(30_000.0)), ("two", None), ("three", Some(25_000.0))]);
    }

    #[test]
    fn part_scores_average_the_repeats_that_contain_the_part() {
        let mut sum = two_repeats();
        sum.status = RunStatus::Cancelled;
        sum.repeats.push(rep(2, &[("one", 300.0)]));
        let parts = part_scores_in(T_REFS, &DEF, "1.0.0", Some(&sum)).unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!((parts[0].key.as_str(), parts[0].name.as_str(), parts[0].unit.as_str()), ("one", "one", "ops"));
        assert!((parts[0].ops_per_sec - 300.0).abs() < 1e-9 && (parts[0].score.unwrap() - 30_000.0).abs() < 1e-6);
        assert!((parts[1].ops_per_sec - 62.5).abs() < 1e-9 && (parts[1].score.unwrap() - 12_500.0).abs() < 1e-6);
        assert!((parts[2].ops_per_sec - 25.0).abs() < 1e-9);
        // Only what was run is listed; nothing without a summary, other versions or unusable numbers.
        let sum = run(RunStatus::Cancelled, 0, vec![rep(0, &[("two", 50.0), ("one", f64::INFINITY)])]);
        let parts = part_scores_in(T_REFS, &DEF, "1.0.0", Some(&sum)).unwrap();
        assert_eq!(parts.iter().map(|p| p.key.as_str()).collect::<Vec<_>>(), ["two"]);
        assert_eq!(part_scores_in(T_REFS, &DEF, "1.0.0", None), Some(Vec::new()));
        assert_eq!(part_scores_in(T_REFS, &DEF, "9.9.9", Some(&two_repeats())), Some(Vec::new()));
    }

    #[test]
    fn part_scores_json_and_non_benchmarks() {
        assert_eq!(part_scores("cpu.heat", "1.0.0", None), None);
        assert_eq!(part_scores_json("cpu.heat", "1.0.0", Some("{}")), None);
        assert_eq!(part_scores_json("bench.cpu", "1.0.0", None), Some(Vec::new()));
        assert_eq!(part_scores_json("bench.cpu", "1.0.0", Some("not json")), Some(Vec::new()));
        let sum = serde_json::to_string(&run(RunStatus::Completed, 0, vec![rep(0, &[("single", 3.0)])])).unwrap();
        let parts = part_scores_json("bench.cpu", "1.0.0", Some(&sum)).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!((parts[0].key.as_str(), parts[0].name.as_str(), parts[0].unit.as_str()), ("single", "Single thread", "hash-words"));
    }

    #[test]
    fn the_usual_caveats_apply() {
        let at = |sum: &RunSummary, sp: &RunSpec| eval(&DEF, "1.0.0", Some(sp), Some(sum));
        let mut sum = two_repeats();
        sum.errors = 2;
        assert_eq!(at(&sum, &spec()).caveats(), [Caveat::Errors]);
        let sum = run(RunStatus::Cancelled, 1, two_repeats().repeats);
        assert_eq!(at(&sum, &spec()).caveats(), [Caveat::Errors, Caveat::Unfinished]);
        // Custom threads, in the usual order after the other caveats.
        let mut sp = spec();
        sp.threads = 8;
        let sum = run(RunStatus::Aborted, 0, two_repeats().repeats);
        let s = at(&sum, &sp);
        let [Caveat::Unfinished, Caveat::CustomSettings(list)] = s.caveats() else { panic!("{:?}", s.caveats()) };
        assert!(list.iter().any(|l| l.contains("threads 8")), "{list:?}");
        // The engine's own resolution of automatic threads is the reference setting.
        sp.threads_auto = true;
        assert!(at(&two_repeats(), &sp).caveats().is_empty());
        // Unknown settings.
        let s = evaluate_bench(T_REFS, &DEF, "1.0.0", None, None, Some(&two_repeats()));
        assert_eq!(s.caveats(), [Caveat::CustomSettings(vec!["settings unavailable".to_string()])]);
        // A param that is not the forwarded one differs; the forwarded one does not.
        let s = evaluate_bench(T_REFS, &DEF, "1.0.0", Some(&spec()), Some(&json!({"device": 1, "x": 2})), Some(&two_repeats()));
        let [Caveat::CustomSettings(list)] = s.caveats() else { panic!("{:?}", s.caveats()) };
        assert_eq!(list, &["x 2 (reference unset)".to_string()]);
    }

    #[test]
    fn the_real_definitions_are_clean_at_their_defaults_and_scored_through_evaluate() {
        for (def, params) in analysis::bench::BENCHMARKS.iter().zip([json!({}), json!({}), json!({"device": 1}), json!({"dir": "D:\\x"})]) {
            let mut sp = RunSpec::new(def.id, Mode::Bench);
            sp.threads = 12;
            sp.threads_auto = true;
            let reps: Vec<RepeatSummary> = (0..3)
                .map(|i| {
                    let parts: Vec<(&str, f64)> = def.parts.iter().map(|p| (p.key, 1.0e6)).collect();
                    rep(i, &parts)
                })
                .collect();
            let sum = run(RunStatus::Completed, 0, reps);
            let s = evaluate(def.id, def.version, Some(&sp), Some(&params), Some(&sum));
            // Every part has its reference row: the run is scored, at reference conditions.
            assert!(def.parts.iter().all(|p| part_row(REFERENCES, p).is_some()), "{}", def.id);
            assert!(s.value().is_some() && s.caveats().is_empty(), "{}: {s:?}", def.id);
            // No benchmark has a whole-run reference: the single-row path stays None.
            assert_eq!(repeat_score_for(def.id, def.version, Some(&params), 1.0), None);
            assert_eq!(repeat_score(def.id, def.version, 1.0), None);
            // The JSON path agrees.
            let j = evaluate_json(
                def.id,
                def.version,
                Some(&serde_json::to_string(&sp).unwrap()),
                Some(&params.to_string()),
                Some(&serde_json::to_string(&sum).unwrap()),
            );
            assert_eq!(j, s, "{}", def.id);
        }
        assert_eq!(
            evaluate_json("bench.cpu", "0.1.0", None, None, None),
            RunScore::NotScored(NotScored::NoReference { workload_id: "bench.cpu".into(), version: "0.1.0".into(), variant: None })
        );
        assert_eq!(evaluate_json("bench.cpu", "1.0.0", None, None, Some("junk")), RunScore::NotScored(NotScored::NoData));
        assert_eq!(evaluate_json("bench.cpu", "1.0.0", None, None, None), RunScore::NotScored(NotScored::Incomplete));
    }

    #[test]
    fn a_benchmark_step_scores_in_a_suite() {
        let s = eval(&DEF, "1.0.0", Some(&spec()), Some(&two_repeats()));
        let step = SuiteStep { name: "cpu", workload_id: "bench.cpu", skipped: false, score: Some(&s) };
        assert!(matches!(suite_composite(&[step]), SuiteScore::Scored { steps: 1, .. }));
    }

    // ---- headlines ----------------------------------------------------------------------------------------------

    fn heads(def: &BenchDef, sp: Option<&RunSpec>, sum: Option<&RunSummary>) -> Vec<Headline> {
        headlines_in(T_REFS, def, "1.0.0", sp, Some(&json!({"device": -1})), sum)
    }

    fn skipping(mut sum: RunSummary, keys: &[&str]) -> RunSummary {
        for r in &mut sum.repeats {
            // The skipped part is not measured.
            r.parts.retain(|p| !keys.contains(&p.part.as_str()));
            r.skipped_parts = keys.iter().map(|k| k.to_string()).collect();
        }
        sum
    }

    #[test]
    fn a_headline_is_the_geomean_of_its_parts_and_the_overall_the_geomean_of_the_headlines() {
        // Repeat 0 part scores: one 20000, two 5000, three 40000; repeat 1: 40000, 20000, 10000.
        let sum = two_repeats();
        let h = heads(&DEF_PAIRED, Some(&spec()), Some(&sum));
        assert_eq!(h.iter().map(|h| (h.key.as_str(), h.name.as_str())).collect::<Vec<_>>(), [("ab", "A and B"), ("c", "C")]);
        let (ab0, ab1) = ((2.0e4_f64 * 5.0e3).sqrt(), (4.0e4_f64 * 2.0e4).sqrt());
        let (ab, ab_reps, _) = scored(&h[0].score);
        assert!((ab_reps[0] - ab0).abs() < 1e-6 && (ab_reps[1] - ab1).abs() < 1e-6, "{ab_reps:?}");
        assert!((ab - (ab0 + ab1) / 2.0).abs() < 1e-6);
        let (c, c_reps, _) = scored(&h[1].score);
        assert!((c_reps[0] - 4.0e4).abs() < 1e-6 && (c_reps[1] - 1.0e4).abs() < 1e-6 && (c - 2.5e4).abs() < 1e-6);
        // Overall: per repeat the geomean of that repeat's headline scores, then the mean.
        let (o0, o1) = ((ab0 * 4.0e4).sqrt(), (ab1 * 1.0e4).sqrt());
        let (overall, reps, _) = scored(&evaluate_bench(T_REFS, &DEF_PAIRED, "1.0.0", Some(&spec()), Some(&json!({"device": -1})), Some(&sum)));
        assert!((reps[0] - o0).abs() < 1e-6 && (reps[1] - o1).abs() < 1e-6, "{reps:?}");
        assert!((overall - (o0 + o1) / 2.0).abs() < 1e-6);
        // With one part per group the overall is phase A's flat geomean of the parts.
        let flat = scored(&eval(&DEF, "1.0.0", Some(&spec()), Some(&sum)));
        let (r0, r1) = ((2.0e4_f64 * 5.0e3 * 4.0e4).cbrt(), (4.0e4_f64 * 2.0e4 * 1.0e4).cbrt());
        assert!((flat.1[0] - r0).abs() < 1e-6 && (flat.1[1] - r1).abs() < 1e-6, "{:?}", flat.1);
        // ... and a one-part group's headline is that part's score.
        let singles = heads(&DEF, Some(&spec()), Some(&sum));
        assert_eq!(singles.len(), 3);
        assert!((scored(&singles[0].score).0 - 3.0e4).abs() < 1e-6);
        assert!(singles.iter().all(|h| h.score.caveats().is_empty()));
    }

    #[test]
    fn a_skipped_part_makes_its_headline_not_supported_and_leaves_the_others_clean() {
        let sum = skipping(two_repeats(), &["two"]);
        let h = heads(&DEF_PAIRED, Some(&spec()), Some(&sum));
        assert_eq!(h[0].score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["two".to_string()] }));
        assert_eq!(h[0].score.note().as_deref(), Some("not supported"));
        assert_eq!(h[0].score.note_detail().as_deref(), Some("Not scored: two is not supported by this hardware"));
        assert_eq!(h[0].compact(), "A and B n/s");
        // The other headline is scored, with no caveat for the skipped part.
        let (c, _, _) = scored(&h[1].score);
        assert!((c - 2.5e4).abs() < 1e-6);
        assert!(h[1].score.caveats().is_empty(), "{:?}", h[1].score.caveats());
        assert_eq!(h[1].compact(), "C 25,000");
        // Single-part groups: only the group of the skipped part reads not supported.
        let h = heads(&DEF, Some(&spec()), Some(&sum));
        assert!(matches!(h[1].score, RunScore::NotScored(NotScored::NotSupported { .. })));
        assert!(h[0].score.value().is_some() && h[2].score.value().is_some());
        // The overall score does not exist, and `part_scores` flags the part.
        let overall = eval(&DEF, "1.0.0", Some(&spec()), Some(&sum));
        assert_eq!(overall, RunScore::NotScored(NotScored::NotSupported { parts: vec!["two".to_string()] }));
        let parts = part_scores_in(T_REFS, &DEF, "1.0.0", Some(&sum)).unwrap();
        let flags: Vec<(&str, bool, f64, Option<f64>)> =
            parts.iter().map(|p| (p.key.as_str(), p.not_supported, p.ops_per_sec, p.score)).collect();
        assert_eq!(flags, [("one", false, 300.0, Some(30_000.0)), ("two", true, 0.0, None), ("three", false, 25.0, Some(25_000.0))]);
        // Two skipped parts are named in part order.
        let sum = skipping(two_repeats(), &["three", "one"]);
        let RunScore::NotScored(n) = eval(&DEF, "1.0.0", Some(&spec()), Some(&sum)) else { panic!() };
        assert_eq!(n.detail(), "Not scored: one, three are not supported by this hardware");
        // A part skipped in only one repeat still counts as not supported for the run.
        let mut sum = two_repeats();
        sum.repeats[1].skipped_parts = vec!["three".to_string()];
        assert!(matches!(heads(&DEF, Some(&spec()), Some(&sum))[2].score, RunScore::NotScored(NotScored::NotSupported { .. })));
    }

    /// The overall score of a run whose counted parts are `one` and `two`: per repeat their geomean (repeat 0: 20000 and
    /// 5000, repeat 1: 40000 and 20000), then the mean.
    fn counted_overall() -> (f64, [f64; 2]) {
        let (o0, o1) = ((2.0e4_f64 * 5.0e3).sqrt(), (4.0e4_f64 * 2.0e4).sqrt());
        ((o0 + o1) / 2.0, [o0, o1])
    }

    fn assert_counted_overall(s: &RunScore) {
        let (want, reps) = counted_overall();
        let (score, got, _) = scored(s);
        assert!((got[0] - reps[0]).abs() < 1e-6 && (got[1] - reps[1]).abs() < 1e-6, "{got:?}");
        assert!((score - want).abs() < 1e-6, "{score}");
    }

    #[test]
    fn a_run_without_the_part_of_a_headline_outside_the_overall_keeps_its_overall_score() {
        let mut sum = two_repeats();
        for r in &mut sum.repeats {
            r.parts.retain(|p| p.part != "three");
        }
        let overall = eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&sum));
        assert_counted_overall(&overall);
        assert!(overall.caveats().is_empty(), "{:?}", overall.caveats());
        let h = heads(&DEF_OUTSIDE_ONE, Some(&spec()), Some(&sum));
        assert_eq!(h.iter().map(|h| (h.key.as_str(), h.in_overall)).collect::<Vec<_>>(), [("g1", true), ("g2", true), ("g3", false)]);
        assert_eq!(h[2].score, RunScore::NotScored(NotScored::NoData));
        assert_eq!(h[2].compact(), "Three —");
        assert!(h[0].score.value().is_some() && h[1].score.value().is_some());
    }

    #[test]
    fn a_skipped_part_of_a_headline_outside_the_overall_does_not_touch_the_overall_score() {
        let mut older = two_repeats();
        for r in &mut older.repeats {
            r.parts.retain(|p| p.part != "three");
        }
        let without = scored(&eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&older)));
        let sum = skipping(two_repeats(), &["three"]);
        let overall = eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&sum));
        assert_counted_overall(&overall);
        // Exactly the value of the run that never had the part.
        assert_eq!(scored(&overall), without);
        assert!(overall.caveats().is_empty(), "{:?}", overall.caveats());
        let h = heads(&DEF_OUTSIDE_ONE, Some(&spec()), Some(&sum));
        assert_eq!(h[2].score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["three".to_string()] }));
        assert_eq!(h[2].compact(), "Three n/s");
        assert!(!h[2].in_overall && h[0].score.value().is_some() && h[1].score.value().is_some());
        // One headline not supported among scored ones is not "all not supported".
        assert!(!all_not_supported(&h));
        // The part list still flags the part.
        let parts = part_scores_in(T_REFS, &DEF_OUTSIDE_ONE, "1.0.0", Some(&sum)).unwrap();
        assert!(parts.iter().any(|p| p.key == "three" && p.not_supported));
    }

    #[test]
    fn a_headline_outside_the_overall_never_moves_it() {
        let mut older = two_repeats();
        for r in &mut older.repeats {
            r.parts.retain(|p| p.part != "three");
        }
        let without = scored(&eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&older)));
        let all = two_repeats();
        let overall = eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&all));
        assert_counted_overall(&overall);
        assert_eq!(scored(&overall), without);
        let h = heads(&DEF_OUTSIDE_ONE, Some(&spec()), Some(&all));
        let (three, reps, _) = scored(&h[2].score);
        assert!(!h[2].in_overall && (three - 2.5e4).abs() < 1e-6 && (reps[0] - 4.0e4).abs() < 1e-6, "{three}");
        // A very different value of the outside part leaves the overall exactly where it was.
        let mut other = two_repeats();
        for r in &mut other.repeats {
            r.parts.iter_mut().filter(|p| p.part == "three").for_each(|p| p.ops_per_sec = 1.0e9);
        }
        assert_eq!(scored(&eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&other))), without);
        // A repeat that lacks only the outside part is still usable for the overall.
        let mut partial = two_repeats();
        partial.repeats[1].parts.retain(|p| p.part != "three");
        assert_eq!(scored(&eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&partial))), without);
        // The run-level caveats still mark every score, the overall included.
        let mut sum = two_repeats();
        sum.errors = 1;
        assert_eq!(eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&sum)).caveats(), [Caveat::Errors]);
    }

    #[test]
    fn a_counted_part_skipped_still_leaves_no_overall_and_names_only_counted_parts() {
        let sum = skipping(two_repeats(), &["two"]);
        let overall = eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&sum));
        assert_eq!(overall, RunScore::NotScored(NotScored::NotSupported { parts: vec!["two".to_string()] }));
        // With the outside part skipped as well it is still named alone.
        let sum = skipping(two_repeats(), &["three", "two"]);
        let overall = eval(&DEF_OUTSIDE_ONE, "1.0.0", Some(&spec()), Some(&sum));
        assert_eq!(overall, RunScore::NotScored(NotScored::NotSupported { parts: vec!["two".to_string()] }));
        let h = heads(&DEF_OUTSIDE_ONE, Some(&spec()), Some(&sum));
        assert!(matches!(h[1].score, RunScore::NotScored(NotScored::NotSupported { .. })));
        assert!(matches!(h[2].score, RunScore::NotScored(NotScored::NotSupported { .. })));
        assert!(h[0].score.value().is_some());
    }

    #[test]
    fn any_number_of_headlines_can_be_outside_the_overall() {
        // Only `one` counts: its score alone is the overall (repeat 0: 20000, repeat 1: 40000).
        let all = two_repeats();
        let overall = eval(&DEF_OUTSIDE_TWO, "1.0.0", Some(&spec()), Some(&all));
        let (score, reps, _) = scored(&overall);
        assert!((reps[0] - 2.0e4).abs() < 1e-6 && (reps[1] - 4.0e4).abs() < 1e-6 && (score - 3.0e4).abs() < 1e-6, "{reps:?}");
        let h = heads(&DEF_OUTSIDE_TWO, Some(&spec()), Some(&all));
        assert_eq!(h.iter().map(|h| h.in_overall).collect::<Vec<_>>(), [true, false, false]);
        assert!(h.iter().all(|h| h.score.value().is_some()));
        // Neither outside part present: the overall is the same, both headlines have no data.
        let mut older = two_repeats();
        for r in &mut older.repeats {
            r.parts.retain(|p| p.part == "one");
        }
        assert_eq!(scored(&eval(&DEF_OUTSIDE_TWO, "1.0.0", Some(&spec()), Some(&older))), scored(&overall));
        let h = heads(&DEF_OUTSIDE_TWO, Some(&spec()), Some(&older));
        assert!(h[1..].iter().all(|h| h.score == RunScore::NotScored(NotScored::NoData)));
        // Both skipped: the overall is the same, both headlines are not supported.
        let sum = skipping(two_repeats(), &["two", "three"]);
        assert_eq!(scored(&eval(&DEF_OUTSIDE_TWO, "1.0.0", Some(&spec()), Some(&sum))), scored(&overall));
        let h = heads(&DEF_OUTSIDE_TWO, Some(&spec()), Some(&sum));
        assert!(h[1..].iter().all(|h| matches!(h.score, RunScore::NotScored(NotScored::NotSupported { .. }))));
        // The counted part skipped: no overall.
        let sum = skipping(two_repeats(), &["one"]);
        assert_eq!(
            eval(&DEF_OUTSIDE_TWO, "1.0.0", Some(&spec()), Some(&sum)),
            RunScore::NotScored(NotScored::NotSupported { parts: vec!["one".to_string()] })
        );
    }

    #[test]
    fn a_headline_outside_the_overall_without_a_reference_row_leaves_the_overall_scored() {
        // Counted: one (row) and three (row); outside: two (no row).
        let sum = two_repeats();
        let overall = eval(&DEF_OUTSIDE_MISSING, "1.0.0", Some(&spec()), Some(&sum));
        // Repeat 0: one 20000, three 40000; repeat 1: 40000, 10000.
        let (o0, o1) = ((2.0e4_f64 * 4.0e4).sqrt(), (4.0e4_f64 * 1.0e4).sqrt());
        let (score, reps, _) = scored(&overall);
        assert!((reps[0] - o0).abs() < 1e-6 && (reps[1] - o1).abs() < 1e-6 && (score - (o0 + o1) / 2.0).abs() < 1e-6);
        let h = heads(&DEF_OUTSIDE_MISSING, Some(&spec()), Some(&sum));
        assert_eq!(
            h[2].score,
            RunScore::NotScored(NotScored::NoReference {
                workload_id: "bench.t".into(),
                version: "1.0.0".into(),
                variant: Some("part two".into())
            })
        );
        assert!(!h[2].in_overall && h[0].score.value().is_some() && h[1].score.value().is_some());
    }

    #[test]
    fn the_suffix_of_a_headline_outside_the_overall() {
        assert_eq!(outside_overall_suffix(true), "");
        assert_eq!(outside_overall_suffix(false), format!(" ({NOT_IN_OVERALL})"));
        assert_eq!(NOT_IN_OVERALL, "not in the overall score");
        // The real GPU benchmark: the VRAM and 3D mixed headlines are outside.
        let h = headlines_json("bench.gpu", "1.0.0", None, None, None);
        assert_eq!(
            h.iter().map(|h| (h.key.as_str(), h.in_overall)).collect::<Vec<_>>(),
            [("compute", true), ("raster", true), ("ray", true), ("vram", false), ("mixed", false)]
        );
        // The uniform paths (another version, no summary) carry the flag too.
        let h = headlines_json("bench.gpu", "0.1.0", None, None, None);
        assert_eq!(h.iter().map(|h| h.in_overall).collect::<Vec<_>>(), [true, true, true, false, false]);
    }

    #[test]
    fn headlines_share_the_run_caveats_and_the_rules_of_the_overall_score() {
        let mut sum = two_repeats();
        sum.errors = 1;
        let h = heads(&DEF_PAIRED, Some(&spec()), Some(&sum));
        assert!(h.iter().all(|h| h.score.caveats() == [Caveat::Errors]));
        assert_eq!(h[1].compact(), "C 25,000 *");
        // Settings unavailable.
        let h = headlines_in(T_REFS, &DEF_PAIRED, "1.0.0", None, None, Some(&two_repeats()));
        assert!(h.iter().all(|h| h.score.caveats() == [Caveat::CustomSettings(vec!["settings unavailable".to_string()])]));
        // A repeat that lacks a part of one group only is unusable for that group alone.
        let mut sum = two_repeats();
        sum.repeats[1].parts.retain(|p| p.part != "three");
        let h = heads(&DEF_PAIRED, Some(&spec()), Some(&sum));
        assert_eq!(scored(&h[0].score).1.len(), 2);
        assert_eq!(scored(&h[1].score).1.len(), 1);
        // No usable repeat of a group is no data; a part without a row names it; no summary is incomplete.
        let sum = run(RunStatus::Cancelled, 0, vec![rep(0, &[("one", 100.0), ("two", 50.0)])]);
        let h = heads(&DEF_PAIRED, Some(&spec()), Some(&sum));
        assert!(h[0].score.value().is_some() && h[0].score.caveats() == [Caveat::Unfinished]);
        assert_eq!(h[1].score, RunScore::NotScored(NotScored::NoData));
        let h = heads(&DEF_MISSING, Some(&spec()), Some(&two_repeats()));
        assert_eq!(
            h[1].score,
            RunScore::NotScored(NotScored::NoReference {
                workload_id: "bench.t".into(),
                version: "1.0.0".into(),
                variant: Some("part two".into())
            })
        );
        assert!(h[0].score.value().is_some() && h[2].score.value().is_some());
        assert!(heads(&DEF, Some(&spec()), None).iter().all(|h| h.score == RunScore::NotScored(NotScored::Incomplete)));
        assert!(headlines_in(T_REFS, &DEF, "9.0.0", None, None, Some(&two_repeats()))
            .iter()
            .all(|h| matches!(h.score, RunScore::NotScored(NotScored::NoReference { variant: None, .. }))));
    }

    #[test]
    fn headlines_json_follows_the_stored_columns() {
        assert!(headlines_json("cpu.heat", "1.0.0", None, None, Some("{}")).is_empty());
        let keys = |v: Vec<Headline>| v.into_iter().map(|h| h.key).collect::<Vec<_>>();
        assert_eq!(keys(headlines_json("bench.cpu", "1.0.0", None, None, None)), ["single", "multi"]);
        let h = headlines_json("bench.cpu", "1.0.0", None, None, Some("junk"));
        assert!(h.iter().all(|h| h.score == RunScore::NotScored(NotScored::NoData)));
        let h = headlines_json("bench.cpu", "0.1.0", None, None, None);
        assert!(h.iter().all(|h| matches!(h.score, RunScore::NotScored(NotScored::NoReference { variant: None, .. }))));
        // The real table through the JSON path: a skipped ray part gives a not-supported headline, the rest is scored.
        let Some(def) = analysis::bench::bench_def("bench.memory") else { panic!() };
        let reps: Vec<RepeatSummary> = (0..2)
            .map(|i| {
                let parts: Vec<(&str, f64)> = def.parts.iter().map(|p| (p.key, 1.0e9)).collect();
                rep(i, &parts)
            })
            .collect();
        let sum = skipping(run(RunStatus::Completed, 0, reps), &["latency"]);
        let h = headlines_json(def.id, def.version, None, None, Some(&serde_json::to_string(&sum).unwrap()));
        assert_eq!(h.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["Bandwidth", "Latency"]);
        assert!(h[0].score.value().is_some());
        assert_eq!(h[1].score, RunScore::NotScored(NotScored::NotSupported { parts: vec!["Latency".to_string()] }));
    }

    #[test]
    fn the_per_repeat_score_of_a_benchmark_is_never_the_summed_ops_against_a_part_row() {
        // bench.cpu has a row for its `single` part under the benchmark's own id; it must not score the summed ops/s.
        assert!(analysis::score::reference_variant("bench.cpu", "1.0.0", "single").is_some());
        assert_eq!(repeat_score_for("bench.cpu", "1.0.0", Some(&json!({})), 12345.0), None);
        assert_eq!(repeat_score_for("bench.cpu", "1.0.0", None, 12345.0), None);
        assert_eq!(repeat_score("bench.cpu", "1.0.0", 12345.0), None);
        assert_eq!(repeat_score_for("bench.storage", "1.0.0", Some(&json!({})), 12345.0), None);
    }

    #[test]
    fn headlines_cell_and_all_not_supported() {
        let head = |name: &str, score: RunScore| Headline {
            key: name.to_lowercase(),
            name: name.to_string(),
            in_overall: true,
            score,
        };
        let scored = |v: f64, caveats: Vec<Caveat>| {
            RunScore::Scored { score: v, repeat_scores: vec![v], ci95_half: None, caveats }
        };
        let ns = |p: &str| RunScore::NotScored(NotScored::NotSupported { parts: vec![p.to_string()] });
        // Empty slice: no cell, not "all not supported".
        assert_eq!(headlines_cell(&[]), "");
        assert!(!all_not_supported(&[]));
        // All scored.
        let all = [head("Compute", scored(10_120.0, vec![])), head("Raster", scored(9_980.0, vec![]))];
        assert_eq!(headlines_cell(&all), "Compute 10,120 · Raster 9,980");
        assert!(!all_not_supported(&all));
        // One not supported among scored ones.
        let one = [head("Compute", scored(10_120.0, vec![])), head("Ray tracing", ns("Ray tracing"))];
        assert_eq!(headlines_cell(&one), "Compute 10,120 · Ray tracing n/s");
        assert!(!all_not_supported(&one));
        // Every headline not supported.
        let none = [head("Compute", ns("Compute")), head("Ray tracing", ns("Ray tracing"))];
        assert!(all_not_supported(&none));
        assert_eq!(headlines_cell(&none), "not supported");
        // A headline without data among not-supported ones is not "all not supported".
        let mixed = [head("Compute", ns("Compute")), head("Raster", RunScore::NotScored(NotScored::NoData))];
        assert!(!all_not_supported(&mixed));
        assert_eq!(headlines_cell(&mixed), "Compute n/s · Raster —");
    }

    #[test]
    fn overall_headlines_cell_leaves_out_the_headlines_outside_the_overall_score() {
        let head = |name: &str, in_overall: bool, score: RunScore| Headline {
            key: name.to_lowercase(),
            name: name.to_string(),
            in_overall,
            score,
        };
        let scored = |v: f64| RunScore::Scored { score: v, repeat_scores: vec![v], ci95_half: None, caveats: vec![] };
        let ns = |p: &str| RunScore::NotScored(NotScored::NotSupported { parts: vec![p.to_string()] });
        // Every headline in the overall: the same as `headlines_cell`.
        let all = [head("Compute", true, scored(10_120.0)), head("Raster", true, ns("Raster"))];
        assert_eq!(overall_headlines_cell(&all), headlines_cell(&all));
        assert_eq!(overall_headlines_cell(&all), "Compute 10,120 · Raster n/s");
        // One outside: the same as `headlines_cell` of the others.
        let with_outside = [all[0].clone(), all[1].clone(), head("VRAM", false, scored(10_200.0))];
        assert_eq!(overall_headlines_cell(&with_outside), headlines_cell(&all));
        assert_eq!(headlines_cell(&with_outside), "Compute 10,120 · Raster n/s · VRAM 10,200");
        // The "not supported" rule applies to the headlines that are shown.
        let outside_scored = [head("Compute", true, ns("Compute")), head("VRAM", false, scored(10_200.0))];
        assert_eq!(overall_headlines_cell(&outside_scored), NOT_SUPPORTED);
        // Only headlines outside the overall, or none: the same as an empty slice.
        let only_outside = [head("VRAM", false, scored(10_200.0)), head("Other", false, ns("Other"))];
        assert_eq!(overall_headlines_cell(&only_outside), headlines_cell(&[]));
        assert_eq!(overall_headlines_cell(&[]), "");
    }

    #[test]
    fn all_parts_not_supported_needs_every_part_of_a_non_empty_list_unsupported() {
        let part = |key: &str, not_supported: bool| PartScore {
            key: key.into(),
            name: key.into(),
            unit: "MiB".into(),
            ops_per_sec: if not_supported { 0.0 } else { 1.0 },
            score: (!not_supported).then_some(10_000.0),
            not_supported,
        };
        assert!(!all_parts_not_supported(&[]));
        assert!(!all_parts_not_supported(&[part("a", false), part("b", true)]));
        assert!(!all_parts_not_supported(&[part("a", false)]));
        assert!(all_parts_not_supported(&[part("a", true)]));
        assert!(all_parts_not_supported(&[part("a", true), part("b", true)]));
    }

    #[test]
    fn not_supported_texts() {
        let n = NotScored::NotSupported { parts: vec!["Ray tracing".to_string()] };
        assert_eq!(n.short(), "not supported");
        assert_eq!(n.detail(), "Not scored: Ray tracing is not supported by this hardware");
        assert_eq!(RunScore::NotScored(n).cell(), "—");
    }
}
