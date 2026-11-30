//! `bundle` command: portable `.sbrun` run bundles (export, import, info).

use clap::Subcommand;
use std::path::{Path, PathBuf};
use store::{BundleOptions, StoreError};

/// Subcommands of `bundle`.
#[derive(Subcommand)]
pub enum BundleCmd {
    /// Write stored runs to a portable .sbrun bundle (redacted by default).
    ///
    /// Redaction strips the storage "dir" parameter, the PawnIO library path and the user-profile part of paths in
    /// text; the label, GPU PCI/LUID and memory part numbers are kept. Without --out the bundle goes to a new file in
    /// %LOCALAPPDATA%\Stressbench\bundles and its path is printed.
    ///
    /// Known limitation: compare keeps the full resolved parameters of a run, so a redacted storage run (dir =
    /// "<redacted>") is reported as a mixed configuration against local storage runs. Compare imported storage runs
    /// among themselves, use --allow-mixed, or export with --no-redact.
    Export {
        /// Ids of the runs to export.
        #[arg(required = true, num_args = 1..)]
        run_ids: Vec<i64>,
        /// Output file (must not exist). Default: a new file in the bundles folder.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Keep paths and other redacted fields as stored.
        #[arg(long)]
        no_redact: bool,
    },
    /// Import a bundle's runs into the database (runs already present are skipped).
    Import {
        /// Bundle file.
        path: PathBuf,
    },
    /// Show what a bundle holds.
    Info {
        /// Bundle file.
        path: PathBuf,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
}

/// Runs `bundle`.
pub fn run_bundle(db: &Path, cmd: &BundleCmd) -> Result<(), StoreError> {
    match cmd {
        BundleCmd::Export { run_ids, out, no_redact } => {
            let mut ids: Vec<i64> = Vec::new();
            for &id in run_ids {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            let store = crate::open_store(db)?;
            let path = match out {
                Some(p) => p.clone(),
                None => {
                    let stem = match ids.as_slice() {
                        [one] => format!("stressbench-run-{one}"),
                        [first, .., last] => format!("stressbench-runs-{first}-{last}"),
                        [] => "stressbench-runs".to_string(),
                    };
                    store::unique_bundle_path(&store::default_bundles_dir(), &stem)?
                }
            };
            let info = store.export_bundle(&ids, &path, BundleOptions { redact: !*no_redact })?;
            println!("wrote {}: {} run(s){}", path.display(), info.runs.len(), if info.redacted { ", redacted" } else { "" });
        }
        BundleCmd::Import { path } => {
            let mut store = crate::open_store(db)?;
            let out = store.import_bundle(path)?;
            for (uuid, id) in &out.imported {
                println!("imported {uuid} as run {id}");
            }
            for uuid in &out.skipped_existing {
                println!("skipped {uuid}: already in the database");
            }
            for uuid in &out.skipped_unfinished {
                println!("skipped {uuid}: run did not finish");
            }
            println!("{} imported, {} skipped", out.imported.len(), out.skipped_existing.len() + out.skipped_unfinished.len());
        }
        BundleCmd::Info { path, json } => {
            let info = store::read_bundle_info(path)?;
            if *json {
                println!("{}", serde_json::to_string_pretty(&info)?);
                return Ok(());
            }
            println!("bundle version: {}", info.bundle_version);
            println!("schema: {}", info.schema_version);
            println!("created: {}", info.created_at);
            println!("app version: {}", info.app_version);
            println!("redacted: {}", if info.redacted { "yes" } else { "no" });
            println!("runs: {}", info.runs.len());
            for r in &info.runs {
                println!(
                    "{:>4}  {}  {}  {}  {}  {}  {}",
                    r.id,
                    r.uuid,
                    r.workload_id,
                    r.mode,
                    r.label.as_deref().unwrap_or("-"),
                    r.started_at,
                    r.status.as_deref().unwrap_or("-"),
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cli;
    use clap::Parser;

    #[test]
    fn parses_bundle_export() {
        let args = ["stressbench", "bundle", "export", "1", "2", "-o", "x.sbrun", "--no-redact"];
        let c = Cli::try_parse_from(args).unwrap();
        let crate::Cmd::Bundle(BundleCmd::Export { run_ids, out, no_redact }) = c.cmd else { panic!("not bundle export") };
        assert_eq!(run_ids, vec![1, 2]);
        assert_eq!(out.as_deref(), Some(Path::new("x.sbrun")));
        assert!(no_redact);
        let c = Cli::try_parse_from(["stressbench", "bundle", "export", "7"]).unwrap();
        let crate::Cmd::Bundle(BundleCmd::Export { run_ids, out, no_redact }) = c.cmd else { panic!("not bundle export") };
        assert_eq!((run_ids, out, no_redact), (vec![7], None, false));
        assert!(Cli::try_parse_from(["stressbench", "bundle", "export"]).is_err());
    }

    #[test]
    fn parses_bundle_import_and_info() {
        let c = Cli::try_parse_from(["stressbench", "bundle", "import", "x.sbrun"]).unwrap();
        let crate::Cmd::Bundle(BundleCmd::Import { path }) = c.cmd else { panic!("not bundle import") };
        assert_eq!(path, Path::new("x.sbrun"));
        let c = Cli::try_parse_from(["stressbench", "bundle", "info", "x.sbrun", "--json"]).unwrap();
        let crate::Cmd::Bundle(BundleCmd::Info { path, json }) = c.cmd else { panic!("not bundle info") };
        assert_eq!((path.as_path(), json), (Path::new("x.sbrun"), true));
    }

    #[test]
    fn bundle_export_help_states_the_storage_compare_limitation() {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        let export = cmd.find_subcommand_mut("bundle").unwrap().find_subcommand_mut("export").unwrap();
        let help = export.render_long_help().to_string();
        assert!(help.contains("Known limitation"), "{help}");
        assert!(help.contains("--allow-mixed") && help.contains("--no-redact"), "{help}");
    }
}
