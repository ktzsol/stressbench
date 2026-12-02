//! `suite` command: list, show and validate suite definitions (running them is not part of this command yet).

use clap::{ArgGroup, Subcommand};
use engine::Engine;
use std::path::PathBuf;
use std::time::Duration;
use suite::{Loaded, Source, StepCheck, SuiteDef};

/// Subcommands of `suite`.
#[derive(Subcommand)]
pub enum SuiteCmd {
    /// List built-in and user suites.
    List {
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Print one suite's definition as JSON (pretty).
    #[command(group = ArgGroup::new("target").required(true).multiple(false).args(["name", "file"]))]
    Show {
        /// Suite name.
        name: Option<String>,
        /// Read the suite from this file instead.
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Validate a suite against the installed workloads without running it.
    #[command(group = ArgGroup::new("target").required(true).multiple(false).args(["name", "file"]))]
    Validate {
        /// Suite name.
        name: Option<String>,
        /// Read the suite from this file instead.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Load a workload plugin DLL (absolute path; repeatable).
        #[arg(long = "plugin", value_name = "PATH")]
        plugins: Vec<PathBuf>,
    },
}

const DEVICE_NOTE: &str =
    "note: device presence (GPU, storage target), core ids and abort channels are checked when the suite runs";

/// Runs `suite`.
pub fn run(cmd: SuiteCmd) -> Result<u8, String> {
    match cmd {
        SuiteCmd::List { json } => {
            let (loaded, notices) = suite::load_all(suite::user_dir().as_deref());
            for n in &notices {
                eprintln!("{n}");
            }
            println!("{}", render_list(&loaded, json));
            Ok(0)
        }
        SuiteCmd::Show { name, file } => {
            let def = resolve(name, file)?;
            println!("{}", def.to_json());
            Ok(0)
        }
        SuiteCmd::Validate { name, file, plugins } => {
            let def = resolve(name, file)?;
            let (reg, _) = crate::registry(&plugins)?;
            let checks = def.validate(&Engine::new(reg));
            let (text, valid) = render_validate(&def, &checks);
            println!("{text}");
            if valid {
                Ok(0)
            } else {
                let bad = checks.iter().filter(|c| matches!(c, StepCheck::Invalid(_))).count();
                Err(format!("suite '{}': {bad} invalid step(s)", def.name))
            }
        }
    }
}

/// Resolve the suite named on the command line: by name (built-ins and the user folder) or from a file. Every
/// notice of the suite scan goes to stderr before the result is reported.
fn resolve(name: Option<String>, file: Option<PathBuf>) -> Result<SuiteDef, String> {
    match (name, file) {
        (_, Some(path)) => suite::load_file(&path).map_err(|e| e.to_string()),
        (Some(name), None) => {
            let (loaded, notices) = suite::load_all(suite::user_dir().as_deref());
            for n in &notices {
                eprintln!("{n}");
            }
            loaded
                .into_iter()
                .find(|l| l.def.name == name)
                .map(|l| l.def)
                .ok_or_else(|| suite::SuiteError::NotFound(name).to_string())
        }
        (None, None) => Err("give a suite name or --file".to_string()),
    }
}

fn source_text(s: &Source) -> String {
    match s {
        Source::Builtin => "built-in".to_string(),
        Source::File(p) => p.display().to_string(),
    }
}

fn estimate_text(def: &SuiteDef) -> String {
    let (d, lower) = def.estimated();
    let rounded = Duration::from_secs((d.as_secs().saturating_add(30) / 60).saturating_mul(60));
    format!("{}{}", if lower { "≥" } else { "" }, humantime::format_duration(rounded))
}

pub(crate) fn render_list(loaded: &[Loaded], json: bool) -> String {
    if json {
        let rows: Vec<serde_json::Value> = loaded
            .iter()
            .map(|l| {
                let (d, lower) = l.def.estimated();
                serde_json::json!({
                    "name": l.def.name,
                    "description": l.def.description,
                    "steps": l.def.steps.len(),
                    "estimate_s": d.as_secs(),
                    "estimate_is_lower_bound": lower,
                    "source": match &l.source {
                        Source::Builtin => "builtin".to_string(),
                        Source::File(p) => p.display().to_string(),
                    },
                })
            })
            .collect();
        return serde_json::to_string_pretty(&rows).unwrap_or_else(|_| "[]".to_string());
    }
    let rows: Vec<[String; 5]> = loaded
        .iter()
        .map(|l| {
            [
                l.def.name.clone(),
                l.def.steps.len().to_string(),
                estimate_text(&l.def),
                source_text(&l.source),
                l.def.description.clone(),
            ]
        })
        .collect();
    let mut widths = [0usize; 4];
    for r in &rows {
        for (w, c) in widths.iter_mut().zip(r.iter()) {
            *w = (*w).max(c.chars().count());
        }
    }
    let pad = |s: &str, w: usize| format!("{s}{}", " ".repeat(w.saturating_sub(s.chars().count())));
    rows.iter()
        .map(|r| {
            let cells: Vec<String> = (0..4).map(|i| pad(&r[i], widths[i])).collect();
            format!("{}  {}", cells.join("  "), r[4]).trim_end().to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn render_validate(def: &SuiteDef, checks: &[StepCheck]) -> (String, bool) {
    let mut lines: Vec<String> = Vec::new();
    for (i, (step, check)) in def.steps.iter().zip(checks).enumerate() {
        let verdict = match check {
            StepCheck::Ok => "ok".to_string(),
            StepCheck::Skipped(why) => format!("skipped: {why}"),
            StepCheck::Invalid(why) => format!("INVALID: {why}"),
        };
        lines.push(format!("  {}  {}  {verdict}", i + 1, step.workload));
    }
    lines.push(DEVICE_NOTE.to_string());
    let invalid = checks.iter().any(|c| matches!(c, StepCheck::Invalid(_)));
    if !invalid {
        let skipped = checks.iter().filter(|c| matches!(c, StepCheck::Skipped(_))).count();
        lines.push(format!("suite '{}': valid ({skipped} skipped)", def.name));
    }
    (lines.join("\n"), !invalid)
}

#[cfg(test)]
mod tests {
    use super::{render_list, render_validate};
    use engine::{Engine, Registry};
    use suite::{Loaded, Source, StepCheck, SuiteDef};

    fn builtin_loaded() -> Vec<Loaded> {
        suite::builtin().into_iter().map(|def| Loaded { def, source: Source::Builtin }).collect()
    }

    fn engine() -> Engine {
        let mut r = Registry::new();
        let all = workloads_cpu::factories()
            .into_iter()
            .chain(workloads_mem::factories())
            .chain(workloads_gpu::factories())
            .chain(workloads_storage::factories());
        for f in all {
            r.register(f).expect("register");
        }
        Engine::new(r)
    }

    #[test]
    fn list_shows_builtins() {
        let loaded = builtin_loaded();
        let text = render_list(&loaded, false);
        for n in ["quick-check", "overnight-soak", "baseline"] {
            assert!(text.contains(n), "{text}");
        }
        assert_eq!(text.lines().count(), 3);
        assert!(text.contains("built-in"));
        let v: serde_json::Value = serde_json::from_str(&render_list(&loaded, true)).expect("json");
        let rows = v.as_array().expect("array");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["name"], "quick-check");
        assert_eq!(rows[0]["source"], "builtin");
        assert_eq!(rows[0]["steps"], 4);
        assert_eq!(rows[0]["estimate_s"], 15 * 60);
        assert_eq!(rows[0]["estimate_is_lower_bound"], false);
    }

    #[test]
    fn show_round_trips() {
        for def in suite::builtin() {
            assert_eq!(SuiteDef::from_json(&def.to_json(), "show").expect("parse"), def);
        }
    }

    #[test]
    fn validate_valid_and_invalid() {
        let e = engine();
        let def = suite::builtin().remove(0);
        let (text, valid) = render_validate(&def, &def.validate(&e));
        assert!(valid, "{text}");
        assert!(text.contains("  1  cpu.fft  ok"), "{text}");
        assert!(text.contains("checked when the suite runs"), "{text}");
        assert!(text.ends_with("suite 'quick-check': valid (0 skipped)"), "{text}");

        let bad = SuiteDef::from_json(
            r#"{"name": "bad", "steps": [{"workload": "nope.nothing"}, {"workload": "nope.nothing", "optional": true}]}"#,
            "t",
        )
        .expect("parse");
        let checks = bad.validate(&e);
        let (text, valid) = render_validate(&bad, &checks);
        assert!(!valid);
        assert!(text.contains("  1  nope.nothing  INVALID: "), "{text}");
        assert!(text.contains("  2  nope.nothing  skipped: "), "{text}");
        assert!(text.contains("checked when the suite runs"));
        assert!(!text.contains("valid ("));
        assert!(matches!(checks[0], StepCheck::Invalid(_)));
    }
}
