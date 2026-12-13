//! Command-line arguments of the GUI binary.
use std::path::PathBuf;

/// Usage line.
pub const USAGE: &str = "usage: stressbench-gui [--plugin <absolute path to dll>]... [--smoke <workload-id>]";

/// Parsed arguments.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct GuiArgs {
    /// Workload to smoke-test, if any.
    pub smoke: Option<String>,
    /// Explicit plugin DLLs, in order.
    pub plugins: Vec<PathBuf>,
}

/// `args` excludes argv[0]. Flags in any order; `--plugin` repeatable; `--smoke` at most once; a flag missing
/// its value, a repeated `--smoke`, or any other token is an error.
pub fn parse_args(args: &[String]) -> Result<GuiArgs, String> {
    let mut out = GuiArgs::default();
    let mut it = args.iter();
    while let Some(tok) = it.next() {
        match tok.as_str() {
            "--plugin" => {
                let v = it.next().ok_or_else(|| format!("--plugin needs a path\n{USAGE}"))?;
                out.plugins.push(PathBuf::from(v));
            }
            "--smoke" => {
                let v = it.next().ok_or_else(|| format!("--smoke needs a workload id\n{USAGE}"))?;
                if out.smoke.replace(v.clone()).is_some() {
                    return Err(format!("--smoke given twice\n{USAGE}"));
                }
            }
            other => return Err(format!("unexpected argument {other:?}\n{USAGE}")),
        }
    }
    Ok(out)
}

/// Exit code for an argument error: `Some(1)` when `--smoke` is among the args (scripted use fails hard, the same code
/// as the CLI's bad-argument exit), `None` when the GUI should start with an "arguments ignored" notice.
pub fn arg_error_exit(args: &[String]) -> Option<i32> {
    args.iter().any(|t| t == "--smoke").then_some(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(a: &[&str]) -> Result<GuiArgs, String> {
        parse_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn parses_valid_forms() {
        assert_eq!(p(&[]).unwrap(), GuiArgs::default());
        assert_eq!(p(&["--smoke", "X"]).unwrap().smoke.as_deref(), Some("X"));
        let a = p(&["--plugin", "A", "--plugin", "B", "--smoke", "X"]).unwrap();
        assert_eq!(a.plugins, vec![PathBuf::from("A"), PathBuf::from("B")]);
        assert_eq!(a.smoke.as_deref(), Some("X"));
        let a = p(&["--smoke", "X", "--plugin", "A"]).unwrap();
        assert_eq!(a.plugins, vec![PathBuf::from("A")]);
    }

    #[test]
    fn rejects_bad_forms() {
        assert!(p(&["--plugin"]).is_err());
        assert!(p(&["--smoke"]).is_err());
        assert!(p(&["--smoke", "X", "--smoke", "Y"]).is_err());
        assert!(p(&["--bogus"]).is_err());
    }

    #[test]
    fn bad_arguments_with_smoke_exit_1() {
        let exit = |a: &[&str]| arg_error_exit(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(exit(&["--smoke"]), Some(1));
        assert_eq!(exit(&["--smoke", "cpu.heat", "--bogus"]), Some(1));
        assert_eq!(exit(&["--bogus"]), None);
        assert_eq!(exit(&["--plugin"]), None);
    }
}
