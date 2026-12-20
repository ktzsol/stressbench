//! `stressbench` command line interface.
#![forbid(unsafe_code)]

mod bundle_cmd;
mod params;
mod report;
mod report_cmd;
mod suite_cmd;

use clap::{Args, FromArgMatches, Parser, Subcommand, ValueEnum};
use engine::{Engine, LoadSchedule, Pinning, Registry, RunEvent, RunSpec, RunStatus, RunSummary, Soak, SoakPhase, SystemInfo};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};
use store::{Recorder, Store};
use telemetry::TelemetryProvider;
use telemetry::amd_zen::resolve_module_dir;
use telemetry::hwerr::HwErrorSource;
use telemetry::hwerr::mca::{McaBankKind, McaPoller};
use telemetry::hwerr::whea::{WheaSource, recent_events};
use telemetry::nvml::{NvmlOpenError, NvmlProvider};
use telemetry::synthetic::SyntheticProvider;
use workload_api::{Mode, WorkloadClass};

#[derive(Parser)]
#[command(name = "stressbench", version, about = "Stress test and benchmark PC hardware; every workload checks its own results")]
struct Cli {
    /// Results database file.
    #[arg(long, global = true)]
    db: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Cmd {
    /// List workloads.
    List {
        /// Load a plugin DLL (absolute path; repeatable).
        #[arg(long = "plugin", value_name = "PATH")]
        plugins: Vec<PathBuf>,
    },
    /// Show a workload's details and parameters (JSON).
    Describe {
        /// Workload id.
        id: String,
        /// Load a plugin DLL (absolute path; repeatable).
        #[arg(long = "plugin", value_name = "PATH")]
        plugins: Vec<PathBuf>,
    },
    /// Run a workload.
    Run(RunArgs),
    /// Run a fixed benchmark: a defined mix of workloads, headline scores and an overall score.
    #[command(subcommand)]
    Bench(BenchCmd),
    /// Show recent runs.
    History {
        /// Maximum rows.
        #[arg(long, default_value_t = 20)]
        limit: u32,
        /// Only runs with this label.
        #[arg(long)]
        label: Option<String>,
        /// Only runs of this workload.
        #[arg(long)]
        workload: Option<String>,
        /// Only runs of this mode.
        #[arg(long, value_enum)]
        mode: Option<ModeArg>,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Compare runs, grouped by label, against a baseline.
    Compare(report::CompareArgs),
    /// Find where throughput started dropping across runs, grouped by label.
    Regress(report::RegressArgs),
    /// Set or clear the label of stored runs.
    Label(LabelArgs),
    /// Show how baseline runs drift over days.
    Track(report::TrackArgs),
    /// Export stored runs as JSON or CSV.
    Export(report::ExportArgs),
    /// Write an HTML or Markdown report.
    #[command(subcommand)]
    Report(report_cmd::ReportCmd),
    /// Export, import or inspect run bundles (.sbrun).
    #[command(subcommand)]
    Bundle(bundle_cmd::BundleCmd),
    /// List, show, check or run suites (workload sequences).
    #[command(subcommand)]
    Suite(suite_cmd::SuiteCmd),
    /// Print system information as JSON.
    Sysinfo,
    /// Show one stored run as JSON.
    Show {
        /// Run id.
        run_id: i64,
    },
    /// Per-core errors and clocks of a pinned CPU run.
    Cores {
        /// Run id.
        run_id: i64,
    },
    /// Print hardware sensor readings.
    Sensors {
        /// Directory holding the PawnIO module blobs.
        #[arg(long)]
        pawnio_modules: Option<PathBuf>,
        /// Time between samples.
        #[arg(long, default_value = "1s", value_parser = humantime::parse_duration)]
        interval: Duration,
        /// Number of printed samples (after one baseline sample).
        #[arg(long, default_value_t = 3)]
        count: u32,
    },
    /// List recent hardware errors (WHEA) logged by Windows.
    HwErrors {
        /// Maximum number of events.
        #[arg(long, default_value_t = 20)]
        max: usize,
        /// List MCA bank types instead (needs PawnIO).
        #[arg(long)]
        banks: bool,
        /// List Kernel-WHEA event 42 entries instead.
        #[arg(long, conflicts_with = "banks")]
        kernel: bool,
        /// Directory with the PawnIO modules (with --banks).
        #[arg(long)]
        pawnio_modules: Option<PathBuf>,
    },
    // Only allow-listed page-select writes are issued (SPD5118 MR11, EE1004 page 0/1) and page 0 is always restored.
    // The PIIX4 port is never switched unless --port is given. Interrupting the command (Ctrl+C) mid-scan can leave
    // an SPD5118 on a non-zero page; this command then refuses to touch it (MR0/MR1 read 0) until a power cycle.
    // The whole scan takes about 1-2 s.
    /// Read memory module (SPD) data (read-only; needs PawnIO).
    ///
    /// Do not interrupt: Ctrl+C mid-scan can leave a module unreadable until a power cycle.
    Spd {
        /// Directory holding the PawnIO module blobs.
        #[arg(long)]
        pawnio_modules: Option<PathBuf>,
        /// Use this PIIX4 SMBus port (0-2), then restore it.
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=2))]
        port: Option<u8>,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
        /// Add a hex dump (serial masked unless --serial).
        #[arg(long)]
        raw: bool,
        /// Show the DIMM serial number.
        #[arg(long)]
        serial: bool,
    },
    /// Show NVMe drive health (read-only).
    Nvme {
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Show PCIe link state for GPUs and NVMe drives (read-only).
    Pcie {
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum HwErrorsArg {
    Auto,
    Whea,
    Mca,
    None,
}

#[derive(Clone, Copy, ValueEnum)]
enum TelemetryArg {
    Auto,
    Pawnio,
    Nvml,
    Synthetic,
    None,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModeArg {
    Stress,
    Bench,
}

impl ModeArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Stress => "stress",
            Self::Bench => "bench",
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum PinArg {
    None,
    PhysicalFirst,
    Cores,
    CoreCycle,
}

#[derive(Args)]
struct RunArgs {
    /// Workload id.
    id: String,
    /// Load a plugin DLL (absolute path; repeatable).
    #[arg(long = "plugin", value_name = "PATH")]
    plugins: Vec<PathBuf>,
    #[arg(long, value_enum, default_value = "stress")]
    mode: ModeArg,
    /// Time per repeat, e.g. 60s.
    #[arg(long, default_value = "60s", value_parser = humantime::parse_duration)]
    duration: Duration,
    /// Iteration cap per worker per repeat.
    #[arg(long)]
    iterations: Option<u64>,
    /// Repeats (default 3 in bench mode, 1 in stress mode).
    #[arg(long)]
    repeats: Option<u32>,
    /// Worker threads (0 = all).
    #[arg(long, default_value_t = 0)]
    threads: u32,
    /// Set a parameter, key=value (repeatable).
    #[arg(short = 'p', long = "param", value_parser = params::parse_kv)]
    params: Vec<(String, Value)>,
    /// JSON file of parameters.
    #[arg(long)]
    params_file: Option<PathBuf>,
    /// Label for this run (up to 64 characters; not '#' followed by digits). compare and regress group runs by label.
    #[arg(long)]
    label: Option<String>,
    /// Random seed.
    #[arg(long, default_value_t = 0x5EED)]
    seed: u64,
    /// Check results every Nth iteration.
    #[arg(long, default_value_t = 1)]
    verify_every: u32,
    /// Stop on first error (default: true in stress mode, false in bench mode).
    #[arg(long)]
    stop_on_error: Option<bool>,
    /// Sensor sampling interval.
    #[arg(long, default_value = "500ms", value_parser = humantime::parse_duration)]
    telemetry_interval: Duration,
    /// Pin worker threads to cores.
    #[arg(long, value_enum, default_value = "none")]
    pin: PinArg,
    /// Core ids for --pin cores or core-cycle, comma-separated (default: all).
    #[arg(long, value_delimiter = ',')]
    cores: Vec<u32>,
    /// Time per core with --pin core-cycle.
    #[arg(long, default_value = "30s", value_parser = humantime::parse_duration)]
    dwell: Duration,
    /// Alternate load and short idle gaps to expose unstable clock changes.
    #[arg(long)]
    transitions: bool,
    /// Load time per cycle (default 250ms; implies --transitions).
    #[arg(long, value_parser = humantime::parse_duration)]
    load: Option<Duration>,
    /// Idle times to cycle, comma-separated (default 2ms,20ms,200ms,2s; implies --transitions).
    #[arg(long, value_delimiter = ',', value_parser = humantime::parse_duration)]
    idle: Vec<Duration>,
    /// Record idle sensors this long before the load, e.g. 2m.
    #[arg(long, value_parser = humantime::parse_duration)]
    idle_before: Option<Duration>,
    /// Record sensors this long after the load.
    #[arg(long, value_parser = humantime::parse_duration)]
    cooldown: Option<Duration>,
    /// Room temperature in °C, to show temperature over ambient.
    #[arg(long, value_name = "°C", allow_negative_numbers = true, value_parser = parse_ambient)]
    ambient: Option<f64>,
    /// Do not store the run.
    #[arg(long)]
    no_store: bool,
    #[command(flatten)]
    src: SourceArgs,
    #[command(flatten)]
    abort: AbortArgs,
}

/// `--ambient` value: a finite room temperature within the range the engine accepts.
pub(crate) fn parse_ambient(s: &str) -> Result<f64, String> {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|c| engine::ambient_ok(*c))
        .ok_or_else(|| "room temperature must be a number from -30 to 60 °C".to_string())
}

/// The soak phases the run flags ask for; either `--idle-before` or `--cooldown` enables them.
fn soak_of(a: &RunArgs) -> Option<Soak> {
    (a.idle_before.is_some() || a.cooldown.is_some()).then(|| Soak::from_parts(a.idle_before, a.cooldown))
}

/// The idle↔load schedule the run flags ask for; any of `--transitions`, `--load`, `--idle` enables it.
fn load_schedule_of(a: &RunArgs) -> Option<LoadSchedule> {
    (a.transitions || a.load.is_some() || !a.idle.is_empty()).then(|| LoadSchedule::from_parts(a.load, &a.idle))
}

// Telemetry and hardware-error source options shared by `run` and `suite run`.
#[derive(Args, Clone)]
struct SourceArgs {
    /// Sensor source (synthetic = fake data).
    #[arg(long, value_enum, default_value = "auto")]
    telemetry: TelemetryArg,
    /// Directory holding the PawnIO module blobs.
    #[arg(long)]
    pawnio_modules: Option<PathBuf>,
    /// Disable sensors (same as --telemetry none).
    #[arg(long)]
    no_telemetry: bool,
    /// Hardware error detection.
    #[arg(long, value_enum, default_value = "auto")]
    hw_errors: HwErrorsArg,
}

// `--abort-*` options shared by `run` and `suite run`.
#[derive(Args, Clone)]
struct AbortArgs {
    /// Abort at this temperature (°C) on any sensor.
    #[arg(long, value_name = "C")]
    abort_temp: Option<f64>,
    /// Abort at this power (W) on any measured CPU or GPU channel.
    #[arg(long, value_name = "W")]
    abort_power: Option<f64>,
    /// Abort when a sensor reaches MAX, e.g. nvml.gpu0_temp=85 (repeatable).
    #[arg(long, value_name = "ID=MAX")]
    abort_channel: Vec<String>,
    /// Abort after N hardware errors (instead of stopping at the first).
    #[arg(long, value_name = "N")]
    abort_hw_errors: Option<u64>,
    /// Abort if one iteration runs longer than this, e.g. 30s.
    #[arg(long, value_name = "DURATION", value_parser = humantime::parse_duration)]
    abort_stall: Option<Duration>,
    /// Samples over a limit needed to abort (default 1).
    #[arg(long, value_name = "N")]
    abort_sustain: Option<u32>,
}

impl AbortArgs {
    fn channel_limits(&self) -> Result<Vec<engine::ChannelLimit>, String> {
        self.abort_channel.iter().map(|c| parse_channel_limit(c)).collect()
    }

    /// Limits for `run`: unset sustain = 1.
    fn limits(&self) -> Result<engine::AbortLimits, String> {
        Ok(engine::AbortLimits {
            temp_c: self.abort_temp,
            power_w: self.abort_power,
            channels: self.channel_limits()?,
            hw_errors: self.abort_hw_errors,
            stall: self.abort_stall,
            sustain: self.abort_sustain.unwrap_or(1),
        })
    }

    /// Strict overlay for `suite run` (best_effort false); None when no --abort-* flag was given.
    fn overlay(&self) -> Result<Option<suite::AbortDef>, String> {
        if self.abort_temp.is_none()
            && self.abort_power.is_none()
            && self.abort_hw_errors.is_none()
            && self.abort_stall.is_none()
            && self.abort_sustain.is_none()
            && self.abort_channel.is_empty()
        {
            return Ok(None);
        }
        Ok(Some(suite::AbortDef {
            temp_c: self.abort_temp,
            power_w: self.abort_power,
            channels: self.channel_limits()?,
            hw_errors: self.abort_hw_errors,
            stall: self.abort_stall,
            sustain: self.abort_sustain,
            best_effort: false,
        }))
    }
}

/// Parse `ID=MAX` (split on the last `=`).
fn parse_channel_limit(s: &str) -> Result<engine::ChannelLimit, String> {
    let (id, max) = s.rsplit_once('=').ok_or_else(|| format!("'{s}': expected ID=MAX"))?;
    let id = id.trim();
    if id.is_empty() {
        return Err(format!("'{s}': channel id is empty"));
    }
    let max: f64 = max.trim().parse().map_err(|_| format!("'{s}': '{}' is not a number", max.trim()))?;
    if !max.is_finite() {
        return Err(format!("'{s}': limit must be a finite number"));
    }
    Ok(engine::ChannelLimit { channel: id.to_string(), max })
}

fn default_db() -> PathBuf {
    match std::env::var_os("LOCALAPPDATA") {
        Some(d) => PathBuf::from(d).join("Stressbench").join("stressbench.db"),
        None => PathBuf::from("./stressbench.db"),
    }
}

fn registry(plugins: &[PathBuf]) -> Result<(Registry, plugin_host::PluginReport), String> {
    let mut r = Registry::new();
    for f in workloads_cpu::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_mem::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_gpu::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_storage::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_sys::factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    for f in workloads_sys::bench_factories() {
        r.register(f).map_err(|e| e.to_string())?;
    }
    let report = plugin_host::load_into(&mut r, plugin_host::exe_plugins_dir().as_deref(), plugins)?;
    for n in &report.notices {
        eprintln!("{n}");
    }
    Ok((r, report))
}

/// Whether `--db` names a run bundle (`.sbrun`, any case).
fn is_bundle_path(db: &Path) -> bool {
    db.extension().is_some_and(|e| e.eq_ignore_ascii_case(store::BUNDLE_EXTENSION))
}

/// Open the store and mark runs left behind by dead processes as interrupted, noting each on stderr.
/// A `.sbrun` bundle opens read-only through a private copy: nothing is swept or written, the file is untouched.
pub(crate) fn open_store(db: &Path) -> Result<Store, store::StoreError> {
    if is_bundle_path(db) {
        return Store::open_bundle(db);
    }
    let mut store = Store::open(db)?;
    let marked = match store.reconcile_interrupted(&store::OsProbe) {
        Ok(runs) => runs,
        Err(e) => {
            eprintln!("warning: interrupted-run check failed: {e}");
            Vec::new()
        }
    };
    // Event-log queries: callers must not hold a measured run window open around this.
    let filled = store.fill_post_mortem(&store::OsProbe, 20).unwrap_or_else(|e| {
        eprintln!("warning: post-mortem check failed: {e}");
        Vec::new()
    });
    for r in marked {
        let report = filled.iter().find(|(id, _)| *id == r.id).map_or(&r.report, |(_, rep)| rep);
        eprintln!(
            "note: run {} ({}, started {}) was interrupted: {}",
            r.id,
            r.workload_id,
            r.started_at,
            report.summary_line()
        );
    }
    match store.reconcile_interrupted_suites(&store::OsProbe) {
        Ok(suites) => {
            for s in suites {
                eprintln!(
                    "note: suite {} ({}, started {}) was interrupted: {}",
                    s.id,
                    suite::title(&s.name),
                    s.started_at,
                    s.report.summary_line()
                );
            }
        }
        Err(e) => eprintln!("warning: interrupted-suite check failed: {e}"),
    }
    Ok(store)
}

/// Exit code for a clap parse outcome that is not a [`Cli`]: bad arguments exit 1 as docs/cli.md says;
/// `--help` and `--version` (clap prints those to stdout) exit 0.
fn usage_exit_code(e: &clap::Error) -> u8 {
    if e.use_stderr() { 1 } else { 0 }
}

/// Parse the command line. On `Err` clap's message is already printed and the value is the exit code.
fn parse_args<I, T>(args: I) -> Result<Cli, u8>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    Cli::try_parse_from(args).map_err(|e| {
        let _ = e.print();
        usage_exit_code(&e)
    })
}

/// The refusal text when `cmd` would record into `db` and `db` is a run bundle, which only opens read-only.
/// `suite run` is refused even with `--no-store`: that flag is private to the suite module, and without a refusal the
/// suite would record into the bundle's throw-away copy.
fn bundle_db_refusal(cmd: &Cmd, db: &Path) -> Option<String> {
    if !is_bundle_path(db) {
        return None;
    }
    let what = match cmd {
        Cmd::Run(a) if !a.no_store => "run",
        Cmd::Bench(b) => {
            let common = match b {
                BenchCmd::Cpu(c) | BenchCmd::Memory(c) => c,
                BenchCmd::Gpu(g) => &g.common,
                BenchCmd::Storage(s) => &s.common,
            };
            if common.no_store {
                return None;
            }
            "bench"
        }
        Cmd::Suite(suite_cmd::SuiteCmd::Run(_)) => "suite run",
        Cmd::Label(_) => "label",
        Cmd::Bundle(bundle_cmd::BundleCmd::Import { .. }) => "bundle import",
        _ => return None,
    };
    let path = db.display();
    Some(format!(
        "--db {path} is a run bundle (.sbrun), which opens read-only: {what} cannot write to it; \
         import it into a database first with `stressbench bundle import {path}`"
    ))
}

fn main() -> ExitCode {
    let cli = match parse_args(std::env::args_os()) {
        Ok(c) => c,
        Err(code) => return ExitCode::from(code),
    };
    let db = cli.db.unwrap_or_else(default_db);
    if let Some(msg) = bundle_db_refusal(&cli.cmd, &db) {
        return ExitCode::from(exit_value(Err(msg)));
    }
    engine::panic_log::install(db.parent().map(|p| p.join("panic.log")));
    let res = match cli.cmd {
        Cmd::List { plugins } => cmd_list(&plugins),
        Cmd::Describe { id, plugins } => cmd_describe(&id, &plugins),
        Cmd::Run(a) => dispatch_run(a, &db),
        Cmd::Bench(b) => cmd_bench(b, &db),
        Cmd::History { limit, label, workload, mode, json } => cmd_history(&db, limit, label, workload, mode, json),
        Cmd::Compare(a) => cmd_compare(&db, &a),
        Cmd::Regress(a) => cmd_regress(&db, &a),
        Cmd::Label(a) => cmd_label(&db, &a),
        Cmd::Track(a) => cmd_track(&db, &a),
        Cmd::Export(a) => cmd_export(&db, &a),
        Cmd::Report(c) => cmd_report(&db, &c),
        Cmd::Bundle(c) => cmd_bundle(&db, &c),
        Cmd::Suite(c) => suite_cmd::run(c, &db),
        Cmd::Sysinfo => cmd_sysinfo(),
        Cmd::Show { run_id } => cmd_show(&db, run_id),
        Cmd::Cores { run_id } => cmd_cores(&db, run_id),
        Cmd::Sensors { pawnio_modules, interval, count } => cmd_sensors(pawnio_modules.as_deref(), interval, count),
        Cmd::HwErrors { banks: true, pawnio_modules, .. } => cmd_hw_banks(pawnio_modules.as_deref()),
        Cmd::HwErrors { kernel: true, max, .. } => cmd_hw_kernel(max),
        Cmd::HwErrors { max, .. } => cmd_hw_errors(max),
        Cmd::Spd { pawnio_modules, port, json, raw, serial } => cmd_spd(pawnio_modules.as_deref(), port, json, raw, serial),
        Cmd::Nvme { json } => cmd_nvme(json),
        Cmd::Pcie { json } => cmd_pcie(json),
    };
    ExitCode::from(exit_value(res))
}

/// The process exit code of a command result; an error is printed on stderr and exits 1.
fn exit_value(res: Result<u8, String>) -> u8 {
    match res {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

/// `stressbench run <id>`: refuses a benchmark id (`run_refusal`), otherwise runs it.
fn dispatch_run(a: RunArgs, db: &std::path::Path) -> Result<u8, String> {
    run_refusal(&a.id).map_or_else(|| cmd_run(a, db), Err)
}

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
}

fn cmd_list(plugins: &[PathBuf]) -> Result<u8, String> {
    let (reg, report) = registry(plugins)?;
    for line in list_lines(&reg.list(), |id| report.provenance(id)) {
        println!("{line}");
    }
    Ok(0)
}

/// The `list` output: the workloads, then the fixed benchmarks as a group of their own.
fn list_lines<'a>(
    descs: &[workload_api::Descriptor],
    prov: impl Fn(&str) -> Option<&'a plugin_host::PluginLoad>,
) -> Vec<String> {
    let (benches, workloads): (Vec<_>, Vec<_>) = descs.iter().partition(|d| analysis::bench::is_benchmark(&d.id));
    let mut lines: Vec<String> = workloads.iter().map(|d| list_row(d, prov(&d.id))).collect();
    if !benches.is_empty() {
        lines.push(String::new());
        lines.push("Benchmarks (stressbench bench <cpu|memory|gpu|storage>):".to_string());
        lines.extend(benches.iter().map(|d| list_row(d, prov(&d.id))));
    }
    lines
}

/// One `list` line; plugin workloads get a provenance suffix, built-ins are unchanged.
fn list_row(d: &workload_api::Descriptor, prov: Option<&plugin_host::PluginLoad>) -> String {
    let mut row = format!("{}  {}  {}  {}", d.id, d.version, class_str(d), d.name);
    if let Some(p) = prov {
        row.push_str(&format!("  [plugin {} {}, {}]", p.info.name, p.info.version, p.info.file_name));
    }
    row
}

/// `describe` output; plugin workloads additionally carry a `plugin` object.
fn describe_json(d: &workload_api::Descriptor, prov: Option<&plugin_host::PluginLoad>) -> Result<Value, String> {
    let mut v = serde_json::to_value(d).map_err(|e| e.to_string())?;
    if let (Some(def), Some(obj)) = (analysis::bench::bench_def(&d.id), v.as_object_mut()) {
        obj.insert("run".into(), bench_run_json(def));
        obj.insert("parts".into(), bench_parts_json(def));
        obj.insert("headlines".into(), bench_headlines_json(def));
    }
    if let (Some(p), Some(obj)) = (prov, v.as_object_mut()) {
        obj.insert(
            "plugin".into(),
            serde_json::json!({
                "name": p.info.name,
                "version": p.info.version,
                "file": p.info.file_name,
                "path": p.path.display().to_string(),
            }),
        );
    }
    Ok(v)
}

/// What a benchmark run does: repeats, the measured window of each part and the cap on the time of one repeat.
fn bench_run_json(def: &analysis::bench::BenchDef) -> Value {
    serde_json::json!({
        "repeats": analysis::bench::BENCH_REPEATS,
        "part_seconds": analysis::bench::PART_SECS,
        "repeat_cap_seconds": analysis::bench::run_duration_secs(def),
    })
}

/// The headline scores of a benchmark in group order, each with the keys of the parts it is made of, for `describe`.
fn bench_headlines_json(def: &analysis::bench::BenchDef) -> Value {
    Value::Array(
        def.groups
            .iter()
            .map(|g| serde_json::json!({"key": g.key, "name": g.name, "in_overall": g.in_overall, "parts": g.parts}))
            .collect(),
    )
}

/// The parts of a benchmark in run order, for `describe`.
fn bench_parts_json(def: &analysis::bench::BenchDef) -> Value {
    Value::Array(
        def.parts
            .iter()
            .map(|p| {
                serde_json::json!({
                    "key": p.key,
                    "name": p.name,
                    "workload": p.workload_id,
                    "version": p.version,
                    "params": serde_json::from_str::<Value>(p.params_json).unwrap_or(Value::Null),
                    "threads": match p.threads {
                        analysis::bench::PartThreads::All => "all",
                        analysis::bench::PartThreads::Single => "single",
                    },
                    "unit": p.unit,
                    "reason": p.reason,
                })
            })
            .collect(),
    )
}

fn class_str(d: &workload_api::Descriptor) -> String {
    serde_json::to_value(d.class).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

fn cmd_describe(id: &str, plugins: &[PathBuf]) -> Result<u8, String> {
    let (reg, report) = registry(plugins)?;
    let f = reg.get(id).ok_or_else(|| format!("unknown workload {id}"))?;
    let v = describe_json(&f.descriptor(), report.provenance(id))?;
    println!("{}", pretty(&v));
    Ok(0)
}

fn cmd_history(
    db: &std::path::Path,
    limit: u32,
    label: Option<String>,
    workload: Option<String>,
    mode: Option<ModeArg>,
    as_json: bool,
) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    let filter = store::RunFilter { label, workload_id: workload, mode: mode.map(|m| m.as_str().to_string()), finished_only: false, limit, ..store::RunFilter::default() };
    let runs = store.list_runs_filtered(&filter).map_err(|e| e.to_string())?;
    if as_json {
        println!("{}", pretty(&report::history_json(&runs)));
        return Ok(0);
    }
    if runs.is_empty() {
        println!("no runs");
    }
    let marked = runs.iter().any(|r| {
        let marked_headline = bench_headlines_shown(r) && r.headlines.iter().any(|h| !h.score.caveats().is_empty());
        !r.score.caveats().is_empty() || marked_headline
    });
    let fps_shown = runs.iter().any(|r| r.ops_per_sec_mean.and_then(|m| r.fps(m)).is_some());
    for r in &runs {
        println!("{}", history_line(r));
    }
    if marked {
        println!("{}", store::score::CAVEAT_LEGEND);
    }
    if fps_shown {
        println!("{}", analysis::fps::FPS_LEGEND);
    }
    Ok(0)
}

/// Whether `history` shows a benchmark run by its headline scores: at least one is a score or "not supported".
fn bench_headlines_shown(r: &store::RunRow) -> bool {
    use store::score::{NotScored, RunScore};
    r.headlines
        .iter()
        .any(|h| h.score.value().is_some() || matches!(h.score, RunScore::NotScored(NotScored::NotSupported { .. })))
}

/// One text line of the `history` list; scene runs (GPU Raster, GPU Ray) append " · <n> FPS" after the rate.
/// A benchmark run has no meaningful summed rate: its score cell lists the headline scores ("Compute 10,120 · Raster
/// 9,980 · Ray tracing n/s", a mark after a score with caveats, "n/s" for not supported, "not supported" when every
/// part is) or "—" when there is no usable headline, and the rate and interval are left out.
fn history_line(r: &store::RunRow) -> String {
    let head = format!(
        "{:>4}  {}  {}  {}  {}",
        r.id,
        r.started_at,
        r.workload_id,
        r.mode,
        r.status.as_deref().unwrap_or("unfinished"),
    );
    let errors = r.errors.map_or("-".to_string(), |v| v.to_string());
    let label = r.label.as_deref().unwrap_or("");
    if analysis::bench::is_benchmark(&r.workload_id) {
        // Never the summed rate: it adds different units.
        let usable = bench_headlines_shown(r);
        let cell = if usable { store::score::headlines_cell(&r.headlines) } else { "—".to_string() };
        return format!("{head}  {cell}  errors {errors}  {label}");
    }
    let ci = match (r.ops_per_sec_mean, analysis::sample_stats(&r.repeat_ops_per_sec)) {
        (Some(m), Some(st)) if r.repeat_ops_per_sec.len() >= 2 && m > 0.0 => {
            format!(" ±{:.1}%", st.ci95_half / m * 100.0)
        }
        _ => String::new(),
    };
    let fps = r
        .ops_per_sec_mean
        .and_then(|m| r.fps(m))
        .map_or(String::new(), |f| format!(" · {}", analysis::fps::fmt_fps_compact(f)));
    format!(
        "{head}  score {}  {}{ci}{fps}  errors {errors}  {label}",
        r.score.cell(),
        r.ops_per_sec_mean.map_or("-".to_string(), |v| analysis::units::fmt_rate(v, r.unit())),
    )
}

fn cmd_compare(db: &std::path::Path, a: &report::CompareArgs) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    report::run_compare(&store, a).map_err(|e| e.to_string())?;
    Ok(0)
}

fn cmd_regress(db: &std::path::Path, a: &report::RegressArgs) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    report::run_regress(&store, a).map_err(|e| e.to_string())?;
    Ok(0)
}

/// Arguments of `label`: which runs, and the new label or `--clear`.
#[derive(Args)]
#[command(group(clap::ArgGroup::new("action").required(true).args(["set", "clear"])))]
struct LabelArgs {
    /// Run numbers to label (several allowed).
    #[arg(required = true, value_name = "RUNS", value_parser = store::parse_run_ref)]
    runs: Vec<i64>,
    /// The new label (up to 64 characters; not '#' followed by digits; blank clears it).
    #[arg(long, value_name = "LABEL")]
    set: Option<String>,
    /// Remove the label.
    #[arg(long)]
    clear: bool,
}

/// `stressbench label`: one `Store::set_labels` call for all runs; one line per distinct run.
fn cmd_label(db: &std::path::Path, a: &LabelArgs) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    let mut ids: Vec<i64> = Vec::new();
    for &id in &a.runs {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    let written = store.set_labels(&ids, a.set.as_deref()).map_err(|e| match e {
        store::StoreError::InvalidLabel(l) => format!("invalid label: {l}"),
        other => other.to_string(),
    })?;
    for id in ids {
        match &written {
            Some(l) => println!("run {id}: label set to '{l}'"),
            None => println!("run {id}: label cleared"),
        }
    }
    Ok(0)
}

fn cmd_track(db: &std::path::Path, a: &report::TrackArgs) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    report::run_track(&store, a).map_err(|e| e.to_string())?;
    Ok(0)
}

fn cmd_export(db: &std::path::Path, a: &report::ExportArgs) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    report::run_export(&store, a).map_err(|e| e.to_string())?;
    Ok(0)
}

fn cmd_report(db: &std::path::Path, c: &report_cmd::ReportCmd) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    report_cmd::run_report(&store, c).map_err(|e| e.to_string())?;
    Ok(0)
}

fn cmd_bundle(db: &std::path::Path, c: &bundle_cmd::BundleCmd) -> Result<u8, String> {
    bundle_cmd::run_bundle(db, c).map_err(|e| e.to_string())?;
    Ok(0)
}

fn cmd_sysinfo() -> Result<u8, String> {
    let v = serde_json::to_value(SystemInfo::collect()).map_err(|e| e.to_string())?;
    println!("{}", pretty(&v));
    Ok(0)
}

fn cmd_show(db: &std::path::Path, id: i64) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    let d = store.get_run(id).map_err(|e| e.to_string())?;
    let counts = store.run_counts(id).map_err(|e| e.to_string())?;
    if !d.row.headlines.is_empty() {
        // The JSON keys are sorted, so a benchmark's headlines lead on stderr; stdout stays valid JSON.
        eprintln!("headlines: {}", store::score::headlines_cell(&d.row.headlines));
    }
    println!("{}", pretty(&report::run_json(&d, counts)));
    if let Some(c) = &d.crash {
        // stderr keeps stdout valid JSON.
        eprintln!("interrupted: {}", c.summary_line());
    }
    Ok(0)
}

fn cmd_cores(db: &std::path::Path, id: i64) -> Result<u8, String> {
    let store = open_store(db).map_err(|e| e.to_string())?;
    match store.core_map(id).map_err(|e| e.to_string())? {
        Some(m) => {
            let unit = store.get_runs(&[id]).map_err(|e| e.to_string())?.first().and_then(|r| r.ops_unit.clone());
            print!("{}", report::core_map_text(&m, unit.as_deref().unwrap_or("ops")));
        }
        None => println!(
            "run {id}: no per-core map; needs a stored cpu.* or sys.* run with pinned CPU workers \
             (--pin cores, or core-cycle for cpu.*)"
        ),
    }
    Ok(0)
}

/// Failure to open the CPU provider: the message plus an optional PawnIO install hint (printed after the message).
struct CpuOpenFailure {
    msg: String,
    hint: Option<&'static str>,
}

impl std::fmt::Display for CpuOpenFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl CpuOpenFailure {
    /// Print the install hint on its own stderr line, if there is one.
    fn print_hint(&self) {
        print_pawnio_hint(self.hint);
    }
}

impl From<CpuOpenFailure> for String {
    /// Used by `?` where the error becomes the command's final message: the hint follows on its own line
    /// (unless it was already shown).
    fn from(e: CpuOpenFailure) -> String {
        format!("{}{}", e.msg, pawnio_hint_suffix(e.hint))
    }
}

/// Set once the PawnIO install hint has been shown, so a run that hits several PawnIO failures shows it once.
static PAWNIO_HINT_SHOWN: AtomicBool = AtomicBool::new(false);

/// Returns `h` the first time it is Some for `flag`, None afterwards (and always None for None).
fn take_hint_with(flag: &AtomicBool, h: Option<&'static str>) -> Option<&'static str> {
    let h = h?;
    if flag.swap(true, Ordering::Relaxed) { None } else { Some(h) }
}

/// Process-wide: print the hint on its own stderr line unless already shown.
fn print_pawnio_hint(h: Option<&'static str>) {
    if let Some(h) = take_hint_with(&PAWNIO_HINT_SHOWN, h) {
        eprintln!("{h}");
    }
}

/// Process-wide: "\n<hint>" for appending to a fatal error message, or "" if None / already shown.
fn pawnio_hint_suffix(h: Option<&'static str>) -> String {
    take_hint_with(&PAWNIO_HINT_SHOWN, h).map(|h| format!("\n{h}")).unwrap_or_default()
}

/// Open the CPU provider (AMD Zen or Intel by vendor) and print its success line (unless `quiet`).
fn open_cpu(modules: Option<&Path>, quiet: bool) -> Result<Box<dyn TelemetryProvider>, CpuOpenFailure> {
    let p = telemetry::cpu::open_cpu_provider(&resolve_module_dir(modules))
        .map_err(|e| CpuOpenFailure { msg: e.msg, hint: e.hint })?;
    if !quiet {
        eprintln!("sensors: {}", p.summary);
    }
    Ok(p.provider)
}

/// Open the NVML provider and print its success line (plus a skipped line when metrics or devices were omitted),
/// unless `quiet`.
fn open_nvml(quiet: bool) -> Result<Box<dyn TelemetryProvider>, NvmlOpenError> {
    let p = NvmlProvider::open()?;
    if !quiet {
        eprintln!("sensors: nvml ({})", p.info().summary());
        if let Some(s) = p.info().skipped_summary() {
            eprintln!("sensors: nvml skipped: {s}");
        }
    }
    Ok(Box::new(p))
}

fn cmd_sensors(modules: Option<&std::path::Path>, interval: Duration, count: u32) -> Result<u8, String> {
    let mut providers: Vec<Box<dyn TelemetryProvider>> = Vec::new();
    let mut errors = Vec::new();
    match open_cpu(modules, false) {
        Ok(p) => providers.push(p),
        Err(e) => {
            eprintln!("note: cpu sensors unavailable: {e}");
            e.print_hint();
            errors.push(format!("cpu: {e}"));
        }
    }
    match open_nvml(false) {
        Ok(p) => providers.push(p),
        Err(e) => {
            eprintln!("note: nvml unavailable: {e}");
            errors.push(format!("nvml: {e}"));
        }
    }
    if providers.is_empty() {
        return Err(errors.join("; "));
    }
    let units: HashMap<String, String> = providers.iter().flat_map(|p| p.channels()).map(|c| (c.id, c.unit)).collect();
    for p in &mut providers {
        p.sample();
    }
    for k in 1..=count {
        std::thread::sleep(interval);
        println!("--- sample {k} ---");
        for p in &mut providers {
            for r in p.sample() {
                println!("{:<28} {:>10.1} {}", r.channel, r.value, units.get(&r.channel).map_or("", String::as_str));
            }
        }
    }
    Ok(0)
}

fn cmd_hw_banks(pawnio_modules: Option<&Path>) -> Result<u8, String> {
    let poller = match McaPoller::open(&resolve_module_dir(pawnio_modules)) {
        Ok(p) => p,
        Err(e) => {
            println!("{e}");
            print_pawnio_hint(e.hint());
            return Ok(1);
        }
    };
    if poller.virtualized() {
        println!(
            "note: a hypervisor (Hyper-V/VBS) is running, so MCA reads are likely zero; rely on WHEA."
        );
    }
    let kinds = poller.bank_kinds();
    let summary = kinds.summary();
    if !summary.iter().any(|(_, i, _)| i.raw != 0) {
        if poller.virtualized() {
            println!("IPID reads zero on all LPs (MCA banks virtualized by the hypervisor)");
        } else {
            println!("IPID unreadable on all LPs (module denied the read or not SMCA)");
        }
        return Ok(1);
    }
    for (bank, i, lps) in &summary {
        let kind = match i.kind {
            McaBankKind::Umc => "umc",
            McaBankKind::Core => "core",
            McaBankKind::Other => "other",
            McaBankKind::Unknown => "unknown",
        };
        let (first, last) = (lps.first().map_or(0, |l| l.number), lps.last().map_or(0, |l| l.number));
        println!(
            "bank {bank:>2}  {kind:<7}  hwid {:#05x}  type {:#06x}  inst {:#010x}  ipid {:#018x}  lps {} [{first}..{last}]",
            i.hwid,
            i.mca_type,
            i.instance,
            i.raw,
            lps.len()
        );
    }
    println!("{} banks max, {} UMC (memory) banks", poller.banks(), kinds.umc_banks());
    Ok(0)
}

/// Serial byte range inside the raw image, for masking.
fn spd_serial_range(kind: telemetry::spd::SpdKind) -> std::ops::RangeInclusive<usize> {
    match kind {
        telemetry::spd::SpdKind::Ddr5Spd5118 => 517..=520,
        telemetry::spd::SpdKind::Ddr4Ee1004 => 325..=328,
    }
}

fn spd_raw_bytes(d: &telemetry::spd::DimmRead, serial: bool) -> Vec<String> {
    let range = spd_serial_range(d.kind);
    d.raw.iter().enumerate().map(|(i, b)| if !serial && range.contains(&i) { "xx".to_string() } else { format!("{b:02x}") }).collect()
}

fn spd_timings(t: &telemetry::spd::Timings) -> String {
    format!("{} MT/s {}-{}-{}-{}", t.mts, t.cl, t.rcd, t.rp, t.ras)
}

fn spd_size(mib: u64) -> String {
    if mib.is_multiple_of(1024) { format!("{} GiB", mib / 1024) } else { format!("{mib} MiB") }
}

fn print_spd_dimm(d: &telemetry::spd::DimmRead, serial: bool, raw: bool) {
    let info = telemetry::spd::decode(&d.raw);
    let mut l1 = format!("{:#04x}  {}", d.addr, info.dram_type);
    if let Some(m) = &info.module_type {
        l1 += &format!(" {m}");
    }
    if let Some(c) = info.capacity_mib {
        l1 += &format!("  {}", spd_size(c));
    }
    if let (Some(r), Some(w)) = (info.ranks, info.device_width) {
        l1 += &format!("  {r}R x{w}");
    }
    if let Some(g) = info.die_density_gbit {
        l1 += &format!("  {g} Gb dies");
    }
    if info.ecc {
        l1 += "  ECC";
    }
    if let Some(j) = &info.jedec {
        l1 += &format!("  JEDEC {}", spd_timings(j));
    }
    let core_crc: Vec<bool> = info.crc_ok.iter().filter(|(n, _)| n == "base" || n == "module").map(|(_, ok)| *ok).collect();
    l1 += if core_crc.is_empty() {
        "  CRC n/a"
    } else if core_crc.iter().all(|ok| *ok) {
        "  CRC ok"
    } else {
        "  CRC MISMATCH"
    };
    println!("{l1}");
    let mut l2 = Vec::new();
    match (&info.module_maker, &info.part_number) {
        (Some(m), Some(p)) => l2.push(format!("{m} {p}")),
        (Some(m), None) => l2.push(m.clone()),
        (None, Some(p)) => l2.push(p.clone()),
        (None, None) => {}
    }
    if let Some(dt) = &info.mfg_date {
        l2.push(format!("made {dt}"));
    }
    if let Some(m) = &info.dram_maker {
        l2.push(format!("DRAM {m}"));
    }
    if serial && let Some(s) = &info.serial {
        l2.push(format!("serial {s}"));
    }
    if !l2.is_empty() {
        println!("      {}", l2.join(", "));
    }
    for p in &info.profiles {
        let key = if p.source.starts_with("XMP 3") {
            Some("xmp")
        } else if p.source.starts_with("EXPO") {
            Some("expo")
        } else {
            None
        };
        let Some(key) = key else {
            println!("      {}", p.source);
            continue;
        };
        let mut line = format!("      {} (unofficial layout): {}", p.source, spd_timings(&p.timings));
        if let Some(mv) = p.vdd_mv {
            line += &format!(" {:.2} V", f64::from(mv) / 1000.0);
        }
        if info.crc_ok.iter().any(|(n, ok)| n == key && !*ok) {
            line += " (unverified layout, CRC differs)";
        }
        println!("{line}");
    }
    for n in &d.notes {
        println!("      note: {n}");
    }
    if raw {
        let bytes = spd_raw_bytes(d, serial);
        for (i, chunk) in bytes.chunks(16).enumerate() {
            println!("      {:04x}: {}", i * 16, chunk.join(" "));
        }
    }
}

/// Explains a `--port` request that was not applied (I801 has no port select; PIIX4 port read failed).
fn spd_port_note(requested: Option<u8>, module: &str, port_now: Option<u8>) -> Option<String> {
    let n = requested?;
    if module != "SmbusPIIX4" {
        Some(format!("--port {n} ignored: {module} has no port select"))
    } else if port_now != Some(n) {
        Some(format!("--port {n} ignored: current PIIX4 port could not be read"))
    } else {
        None
    }
}

fn fmt_temp(t: Option<f64>) -> String {
    t.map_or_else(|| "n/a".to_string(), |c| format!("{c:.0} C"))
}

fn nvme_health_lines(h: &platform::nvme::NvmeHealth) -> Vec<String> {
    let flags = h.warning_flags();
    let cw = if flags.is_empty() {
        format!("  critical warning: 0x{:02x} (none)", h.critical_warning)
    } else {
        format!("  critical warning: 0x{:02x} WARNING: {}", h.critical_warning, flags.join(", "))
    };
    let mut temp = format!("  temperature: {}", fmt_temp(h.composite_temp_c));
    let sensors: Vec<String> = h
        .sensor_temps_c
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|c| format!("{}: {c:.0}", i + 1)))
        .collect();
    if !sensors.is_empty() {
        temp.push_str(&format!(" (sensors: {})", sensors.join(", ")));
    }
    let tb = |b: u128| b as f64 / 1e12;
    let warn = if h.media_errors > 0 { "WARNING: " } else { "" };
    vec![
        cw,
        temp,
        format!("  available spare: {}% (threshold {}%)", h.available_spare_pct, h.available_spare_threshold_pct),
        format!("  percentage used: {}%", h.percentage_used),
        format!("  data read: {:.2} TB", tb(h.bytes_read())),
        format!("  data written: {:.2} TB", tb(h.bytes_written())),
        format!("  power-on hours: {}", h.power_on_hours),
        format!("  power cycles: {}", h.power_cycles),
        format!("  unsafe shutdowns: {}", h.unsafe_shutdowns),
        format!("  {warn}media errors: {}", h.media_errors),
        format!("  error log entries: {}", h.error_log_entries),
        format!("  warning temperature time: {} min", h.warning_temp_minutes),
        format!("  critical temperature time: {} min", h.critical_temp_minutes),
    ]
}

fn nvme_health_json(h: &platform::nvme::NvmeHealth) -> Value {
    serde_json::json!({
        "critical_warning": h.critical_warning,
        "warning_flags": h.warning_flags(),
        "composite_temp_c": h.composite_temp_c,
        "available_spare_pct": h.available_spare_pct,
        "available_spare_threshold_pct": h.available_spare_threshold_pct,
        "percentage_used": h.percentage_used,
        "data_units_read": h.data_units_read,
        "data_units_written": h.data_units_written,
        "bytes_read": h.bytes_read() as f64,
        "bytes_written": h.bytes_written() as f64,
        "host_read_commands": h.host_read_commands,
        "host_write_commands": h.host_write_commands,
        "controller_busy_minutes": h.controller_busy_minutes,
        "power_cycles": h.power_cycles,
        "power_on_hours": h.power_on_hours,
        "unsafe_shutdowns": h.unsafe_shutdowns,
        "media_errors": h.media_errors,
        "error_log_entries": h.error_log_entries,
        "warning_temp_minutes": h.warning_temp_minutes,
        "critical_temp_minutes": h.critical_temp_minutes,
        "sensor_temps_c": h.sensor_temps_c,
    })
}

fn cmd_nvme(as_json: bool) -> Result<u8, String> {
    let drives = platform::nvme::list_drives();
    if drives.is_empty() {
        println!("no physical drives found");
        return Ok(1);
    }
    let mut out = Vec::new();
    for d in &drives {
        let res = d.is_nvme().then(|| platform::nvme::query_health(d.index));
        if as_json {
            let (health, error) = match &res {
                Some(Ok(h)) => (nvme_health_json(h), Value::Null),
                Some(Err(e)) => (Value::Null, Value::String(e.to_string())),
                None => (Value::Null, Value::Null),
            };
            out.push(serde_json::json!({
                "index": d.index, "model": d.model, "firmware": d.firmware, "bus_type": d.bus_type,
                "nvme": d.is_nvme(), "health": health, "error": error,
            }));
            continue;
        }
        let kind = if d.is_nvme() { "  NVMe".to_string() } else { format!("  bus type {} (not NVMe, skipped)", d.bus_type) };
        println!("PhysicalDrive{}  {}  fw {}{kind}", d.index, d.model, d.firmware);
        match res {
            Some(Ok(h)) => nvme_health_lines(&h).iter().for_each(|l| println!("{l}")),
            Some(Err(e)) => println!("  health unavailable: {e}"),
            None => {}
        }
    }
    if as_json {
        println!("{}", pretty(&Value::Array(out)));
    }
    Ok(0)
}

/// One PCIe device row of `stressbench pcie`. Never carries instance ids or serials.
#[derive(Debug, Clone, Default, PartialEq)]
struct PcieRow {
    /// "gpu" or "nvme".
    kind: &'static str,
    name: String,
    bus: Option<u32>,
    device: Option<u32>,
    function: Option<u32>,
    cur_gen: Option<u32>,
    cur_width: Option<u32>,
    device_max_gen: Option<u32>,
    device_max_width: Option<u32>,
    /// Best link the slot allows (NVML GPUs only).
    slot_max_gen: Option<u32>,
    slot_max_width: Option<u32>,
    /// True when NVML supplied slot data for this row.
    has_slot: bool,
}

fn pcie_slot_matches(n: &telemetry::nvml::NvmlPcieLink, bus: Option<u32>, dev: Option<u32>, func: Option<u32>) -> bool {
    match (telemetry::nvml::parse_bus_id_bdf(&n.pci_bus_id), bus, dev, func) {
        (Some((b, d, f)), Some(rb), Some(rd), Some(rf)) => (b, d, f) == (rb, rd, rf),
        _ => false,
    }
}

/// Pure: GPUs (PnP rows merged with NVML) followed by NVMe rows.
fn build_rows(
    gpus: &[platform::GpuInfo],
    pci: &[platform::pcie::PciDevice],
    nvml: &[telemetry::nvml::NvmlPcieLink],
    nvme: Vec<(String, Option<platform::pcie::PcieLink>)>,
) -> Vec<PcieRow> {
    use platform::pcie::gen_of;
    let mut rows = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    let mut used = vec![false; nvml.len()];
    for g in gpus {
        let prefix = format!("PCI\\VEN_{:04X}&DEV_{:04X}", g.vendor_id, g.device_id);
        for p in pci {
            let id = p.instance_id.as_str();
            if id.len() < prefix.len() || !id[..prefix.len()].eq_ignore_ascii_case(&prefix) || seen.contains(&id) {
                continue;
            }
            seen.push(id);
            let slot = nvml.iter().enumerate().find(|(_, n)| pcie_slot_matches(n, p.bus, p.device, p.function));
            let mut row = PcieRow {
                kind: "gpu",
                name: g.name.clone(),
                bus: p.bus,
                device: p.device,
                function: p.function,
                cur_gen: p.link.cur_speed.and_then(gen_of),
                cur_width: p.link.cur_width,
                device_max_gen: p.link.max_speed.and_then(gen_of),
                device_max_width: p.link.max_width,
                ..PcieRow::default()
            };
            if let Some((i, n)) = slot {
                used[i] = true;
                row.cur_gen = n.cur_gen.or(row.cur_gen);
                row.cur_width = n.cur_width.or(row.cur_width);
                row.slot_max_gen = n.max_gen;
                row.slot_max_width = n.max_width;
                row.has_slot = true;
            }
            rows.push(row);
        }
    }
    for (n, _) in nvml.iter().zip(&used).filter(|(_, u)| !**u) {
        let bdf = telemetry::nvml::parse_bus_id_bdf(&n.pci_bus_id);
        rows.push(PcieRow {
            kind: "gpu",
            name: n.name.clone(),
            bus: bdf.map(|v| v.0),
            device: bdf.map(|v| v.1),
            function: bdf.map(|v| v.2),
            cur_gen: n.cur_gen,
            cur_width: n.cur_width,
            slot_max_gen: n.max_gen,
            slot_max_width: n.max_width,
            has_slot: true,
            ..PcieRow::default()
        });
    }
    for (name, link) in nvme {
        let l = link.unwrap_or_default();
        rows.push(PcieRow {
            kind: "nvme",
            name,
            cur_gen: l.cur_speed.and_then(gen_of),
            cur_width: l.cur_width,
            device_max_gen: l.max_speed.and_then(gen_of),
            device_max_width: l.max_width,
            ..PcieRow::default()
        });
    }
    rows
}

/// True when `a` is known and below `b` in generation or width.
fn pcie_below(a: (Option<u32>, Option<u32>), b: (Option<u32>, Option<u32>)) -> bool {
    matches!((a.0, b.0), (Some(x), Some(y)) if x < y) || matches!((a.1, b.1), (Some(x), Some(y)) if x < y)
}

/// Pure: the text lines for one row.
fn pcie_row_lines(row: &PcieRow) -> Vec<String> {
    use platform::pcie::link_text;
    let mut head = format!(
        "{}  current {}  device max {}",
        row.name,
        link_text(row.cur_gen, row.cur_width),
        link_text(row.device_max_gen, row.device_max_width)
    );
    if row.has_slot {
        head.push_str(&format!("  slot max {}", link_text(row.slot_max_gen, row.slot_max_width)));
    }
    let mut out = vec![head];
    let dev_max = (row.device_max_gen, row.device_max_width);
    let (best, label) = if row.has_slot {
        ((row.slot_max_gen.or(row.device_max_gen), row.slot_max_width.or(row.device_max_width)), "the best link this slot allows")
    } else {
        (dev_max, "device max")
    };
    if pcie_below((row.cur_gen, row.cur_width), best) {
        let tail = if row.kind == "nvme" { " (the slot may be the limit)" } else { "" };
        out.push(format!(
            "  note: below {label}; links slow down when idle (a gpu.* or storage.* run records the loaded link){tail}"
        ));
    }
    if row.has_slot && pcie_below((row.slot_max_gen, row.slot_max_width), dev_max) {
        out.push(format!(
            "  note: the slot/host limits this GPU to {}",
            link_text(row.slot_max_gen, row.slot_max_width)
        ));
    }
    out
}

fn pcie_row_json(r: &PcieRow) -> Value {
    let slot = |v: Option<u32>| if r.kind == "gpu" { serde_json::json!(v) } else { Value::Null };
    serde_json::json!({
        "kind": r.kind, "name": r.name, "bus": r.bus, "device": r.device, "function": r.function,
        "cur_gen": r.cur_gen, "cur_width": r.cur_width,
        "device_max_gen": r.device_max_gen, "device_max_width": r.device_max_width,
        "slot_max_gen": slot(r.slot_max_gen), "slot_max_width": slot(r.slot_max_width),
    })
}

fn cmd_pcie(as_json: bool) -> Result<u8, String> {
    let gpus = SystemInfo::collect().gpus;
    let pci = platform::pcie::enumerate_pci().unwrap_or_else(|e| {
        let msg = format!("PCI enumeration failed: {e}");
        if as_json { eprintln!("{msg}") } else { println!("{msg}") }
        Vec::new()
    });
    let nvml = telemetry::nvml::pcie_links();
    let nvme: Vec<_> = platform::nvme::list_drives()
        .iter()
        .filter(|d| d.is_nvme())
        .map(|d| {
            let link = platform::pcie::pci_controller_for_disk(d.index)
                .ok()
                .flatten()
                .and_then(|c| platform::pcie::link_for_instance(&c).ok());
            (format!("PhysicalDrive{} {}", d.index, d.model), link)
        })
        .collect();
    let rows = build_rows(&gpus, &pci, &nvml, nvme);
    if rows.is_empty() {
        if as_json {
            println!("[]");
        } else {
            println!("no PCIe GPUs or NVMe drives found");
        }
        return Ok(1);
    }
    if as_json {
        println!("{}", pretty(&Value::Array(rows.iter().map(pcie_row_json).collect())));
    } else {
        rows.iter().flat_map(pcie_row_lines).for_each(|l| println!("{l}"));
    }
    Ok(0)
}

fn cmd_spd(modules: Option<&Path>, port: Option<u8>, as_json: bool, raw: bool, serial: bool) -> Result<u8, String> {
    use telemetry::spd::{PawnioSmbus, SMBUS_MUTEX_NAME, scan};
    let mutex = telemetry::spd::NamedMutex::open_or_create(SMBUS_MUTEX_NAME).map_err(|e| e.to_string())?;
    let guard = mutex
        .try_lock(Duration::from_secs(5))
        .ok_or_else(|| "SMBus busy: another tool holds Access_SMBUS.HTP.Method".to_string())?;
    let mut bus = match PawnioSmbus::open(&resolve_module_dir(modules), port) {
        Ok(b) => b,
        Err(e) => {
            println!("{e}");
            if let telemetry::spd::SpdError::Pawnio(p) = &e {
                print_pawnio_hint(p.hint());
            }
            return Ok(1);
        }
    };
    let generation = telemetry::spd::smbios_generation();
    let write_protected = bus.write_protected();
    let (module, port_now, identity) = (bus.module, bus.port, bus.identity);
    let port_note = spd_port_note(port, module, port_now);
    let res = scan(&mut bus, generation);
    // Drop the bus (restores the PIIX4 port) while still holding the SMBus mutex.
    drop(bus);
    drop(guard);
    if as_json {
        let dimms: Vec<Value> = res
            .dimms
            .iter()
            .map(|d| {
                let mut decoded = serde_json::to_value(telemetry::spd::decode(&d.raw)).unwrap_or(Value::Null);
                if !serial && let Some(o) = decoded.as_object_mut() {
                    o.insert("serial".into(), Value::Null);
                }
                let mut v = serde_json::json!({ "addr": d.addr, "kind": d.kind, "notes": d.notes, "decoded": decoded });
                if raw && let Some(o) = v.as_object_mut() {
                    o.insert("raw".into(), Value::String(spd_raw_bytes(d, serial).concat()));
                }
                v
            })
            .collect();
        let pair = |l: &[(u8, String)]| -> Vec<Value> {
            l.iter().map(|(a, m)| serde_json::json!({ "addr": a, "message": m })).collect()
        };
        let v = serde_json::json!({
            "module": module,
            "port": port_now,
            "port_note": port_note,
            "write_protected": write_protected,
            "dimms": dimms,
            "unidentified": pair(&res.unidentified),
            "errors": pair(&res.errors),
        });
        println!("{}", pretty(&v));
        return Ok(u8::from(res.dimms.is_empty()));
    }
    let gen_name = match generation {
        telemetry::spd::Generation::Ddr5 => "DDR5",
        telemetry::spd::Generation::Ddr4 => "DDR4",
        telemetry::spd::Generation::Unknown => "unknown",
    };
    let mut head = format!("module {module}  identity tag {:#x} io base {:#x}", identity[0], identity[1]);
    if module == "SmbusPIIX4" {
        head += &format!("  port {}", port_now.map_or("?".to_string(), |p| p.to_string()));
    }
    if let Some(wp) = write_protected {
        head += &format!("  SPD write protection {}", if wp { "on" } else { "off" });
    }
    println!("{head}  SMBIOS: {gen_name}");
    if let Some(n) = &port_note {
        println!("note: {n}");
    }
    for d in &res.dimms {
        print_spd_dimm(d, serial, raw);
    }
    for (a, m) in &res.unidentified {
        println!("{a:#04x}  unidentified: {m}");
    }
    for (a, m) in &res.errors {
        println!("{a:#04x}  error: {m}");
    }
    if res.dimms.is_empty() {
        for (a, code) in &res.probe_failures {
            match code {
                Some(c) => println!("{a:#04x}: no response (HRESULT 0x{c:08X})"),
                None => println!("{a:#04x}: no response"),
            }
        }
    }
    Ok(u8::from(res.dimms.is_empty()))
}

fn cmd_hw_errors(max: usize) -> Result<u8, String> {
    let events = recent_events(max).map_err(|e| e.to_string())?;
    if events.is_empty() {
        println!("no WHEA-Logger events in the System log");
    }
    for ev in events {
        match ev {
            Ok(e) => {
                let mut line = format!(
                    "{}  id {}  {:?}  {:?}",
                    e.time_created.as_deref().unwrap_or("-"),
                    e.event_id.map_or("-".to_string(), |v| v.to_string()),
                    e.severity,
                    e.component
                );
                if let Some(a) = e.apic_id {
                    line.push_str(&format!("  apic {a}"));
                }
                if let Some(b) = e.bank {
                    line.push_str(&format!("  bank {b}"));
                }
                if let Some(st) = e.mci_status {
                    line.push_str(&format!("  status {st:#018x}"));
                }
                println!("{line}");
            }
            Err(e) => println!("unparsed: {e}"),
        }
    }
    Ok(0)
}

fn cmd_hw_kernel(max: usize) -> Result<u8, String> {
    let entries = telemetry::hwerr::kernel_whea::recent_events(max).map_err(|e| e.to_string())?;
    if entries.is_empty() {
        println!("no Kernel-WHEA event 42 entries");
    }
    for ev in entries {
        match ev {
            Ok(e) => println!("{}  {}", e.time_created.as_deref().unwrap_or("-"), e.detail),
            Err(e) => println!("unparsed: {e}"),
        }
    }
    Ok(0)
}

fn exit_code(s: RunStatus) -> u8 {
    match s {
        RunStatus::Completed => 0,
        RunStatus::CompletedWithErrors => 2,
        RunStatus::Failed => 3,
        RunStatus::Cancelled => 130,
        RunStatus::Aborted => 4,
    }
}

/// The engine pinning for a `--pin` value.
fn pinning_of(pin: PinArg) -> Pinning {
    match pin {
        PinArg::None => Pinning::None,
        PinArg::PhysicalFirst => Pinning::PhysicalFirst,
        PinArg::Cores => Pinning::Cores,
        PinArg::CoreCycle => Pinning::CoreCycle,
    }
}

/// Why `stressbench run <id>` refuses the id, when it does: a benchmark has fixed settings and runs through
/// `stressbench bench <x>` (which builds the `run` arguments itself and calls `cmd_run`, so the refusal sits in the
/// `run` dispatch, not in `cmd_run`).
fn run_refusal(id: &str) -> Option<String> {
    let short = id.strip_prefix("bench.").filter(|_| analysis::bench::is_benchmark(id))?;
    Some(format!("{id} is a benchmark with fixed settings: use `stressbench bench {short}`"))
}

/// The `--label` of `run`, `bench` and `suite run` under the shared label rule (`store::normalize_label`): trimmed,
/// blank = no label. Checked before any hardware work or store write.
pub(crate) fn checked_label(raw: Option<&str>) -> Result<Option<String>, String> {
    match raw {
        None => Ok(None),
        Some(r) => store::normalize_label(r).map_err(|e| format!("invalid --label: {e}")),
    }
}

fn cmd_run(a: RunArgs, db: &std::path::Path) -> Result<u8, String> {
    let label = checked_label(a.label.as_deref())?;
    let engine = Engine::new(registry(&a.plugins)?.0);
    let mode = match a.mode {
        ModeArg::Stress => Mode::Stress,
        ModeArg::Bench => Mode::Bench,
    };
    let mut spec = RunSpec::new(a.id.clone(), mode);
    spec.params = params::build_params(a.params_file.as_deref(), &a.params)?;
    spec.threads = a.threads;
    spec.duration = a.duration;
    spec.max_iterations = a.iterations;
    if let Some(r) = a.repeats {
        spec.repeats = r;
    }
    spec.verify_every = a.verify_every;
    if let Some(s) = a.stop_on_error {
        spec.stop_on_error = s;
    }
    spec.label = label;
    spec.seed = a.seed;
    spec.telemetry_interval = a.telemetry_interval;
    spec.pinning = pinning_of(a.pin);
    spec.cores = a.cores.clone();
    spec.cycle_dwell = a.dwell;
    spec.load_schedule = load_schedule_of(&a);
    spec.soak = soak_of(&a);
    spec.ambient_c = a.ambient;
    spec.abort = a.abort.limits()?;

    let threads = resolve_threads(a.threads);
    let providers = open_telemetry(&a.src, a.seed, threads, false)?;
    let hw = open_hw(&a.src, false)?;

    // Open the store (and run its event-log post-mortem sweep) before the run starts, never inside the measured window.
    let mut store = None;
    if !a.no_store {
        match open_store(db) {
            Ok(s) => store = Some(s),
            Err(e) => eprintln!("warning: store disabled: {e}"),
        }
    }

    let handle = engine.start_with(spec, providers, hw).map_err(|e| e.to_string())?;

    let token = handle.cancel_token();
    let presses = AtomicU32::new(0);
    if let Err(e) = ctrlc::set_handler(move || {
        if presses.fetch_add(1, Ordering::SeqCst) == 0 {
            eprintln!("\ncancelling... (press Ctrl+C again to exit immediately)");
            token.cancel();
        } else {
            std::process::exit(130);
        }
    }) {
        eprintln!("warning: cannot install Ctrl+C handler: {e}");
    }

    let rec = store.as_mut().map(Store::recorder);
    let (summary, stored_id, ui) = drive_run(handle, rec);
    print_run_end(&ui, &summary, stored_id, &a.id, db);
    Ok(exit_code(summary.status))
}

/// Options every benchmark takes: the `run` options that make sense for a fixed mix.
#[derive(Args)]
struct BenchCommon {
    /// Do not store the run.
    #[arg(long)]
    no_store: bool,
    /// Label for this run (up to 64 characters; not '#' followed by digits). compare and regress group runs by label.
    #[arg(long)]
    label: Option<String>,
    #[command(flatten)]
    src: SourceArgs,
}

/// `stressbench bench <cpu|memory|gpu|storage>`.
#[derive(Subcommand)]
enum BenchCmd {
    /// CPU: single-thread, integer, vector and memory loads in turn.
    Cpu(BenchCommon),
    /// Memory: read, write, copy and random-access loads in turn.
    Memory(BenchCommon),
    /// GPU: compute, raster, ray-tracing, VRAM and 3D mixed loads in turn (VRAM and 3D mixed are not in the overall
    /// score).
    Gpu(GpuBench),
    /// Storage: sequential and random reads and writes in turn (the write parts write real data).
    Storage(StorageBench),
}

#[derive(Args)]
struct GpuBench {
    /// GPU to use, in Windows high-performance order (default: the first GPU).
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(0..=15))]
    device: Option<u8>,
    #[command(flatten)]
    common: BenchCommon,
}

#[derive(Args)]
struct StorageBench {
    /// Folder for the test file; its drive is the one measured (default: the temp folder).
    #[arg(long, value_name = "PATH")]
    dir: Option<PathBuf>,
    #[command(flatten)]
    common: BenchCommon,
}

/// The `run` arguments of a benchmark run: every `run` default, the benchmark's own repeats and duration, mode bench,
/// and the forwarded param when given.
fn bench_run_args(id: &str, forward: Option<(&str, Value)>, c: BenchCommon) -> Result<RunArgs, String> {
    let def = analysis::bench::bench_def(id).ok_or_else(|| format!("unknown benchmark {id}"))?;
    let m = RunArgs::augment_args(clap::Command::new("run"))
        .try_get_matches_from(["run", id])
        .map_err(|e| e.to_string())?;
    let mut a = RunArgs::from_arg_matches(&m).map_err(|e| e.to_string())?;
    a.mode = ModeArg::Bench;
    a.duration = Duration::from_secs(analysis::bench::run_duration_secs(def));
    a.repeats = Some(analysis::bench::BENCH_REPEATS);
    a.label = c.label;
    a.no_store = c.no_store;
    a.src = c.src;
    a.params = forward.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    Ok(a)
}

fn cmd_bench(b: BenchCmd, db: &std::path::Path) -> Result<u8, String> {
    let a = match b {
        BenchCmd::Cpu(c) => bench_run_args("bench.cpu", None, c)?,
        BenchCmd::Memory(c) => bench_run_args("bench.memory", None, c)?,
        BenchCmd::Gpu(g) => {
            let device = g.device.map(|d| ("device", serde_json::json!(d)));
            bench_run_args("bench.gpu", device, g.common)?
        }
        BenchCmd::Storage(s) => {
            let dir = match s.dir {
                Some(p) => {
                    let p = p.into_os_string().into_string().map_err(|_| "--dir is not valid UTF-8")?;
                    Some(("dir", Value::String(p)))
                }
                None => None,
            };
            bench_run_args("bench.storage", dir, s.common)?
        }
    };
    cmd_run(a, db)
}

/// 0 = every available core (fallback 1), else `n`.
fn resolve_threads(n: u32) -> u32 {
    if n == 0 {
        std::thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(1))
    } else {
        n
    }
}

/// Open the telemetry providers selected by `src`. `quiet` suppresses every eprintln and pawnio hint of this function
/// (an `Err` return is unchanged).
fn open_telemetry(
    src: &SourceArgs,
    seed: u64,
    threads: u32,
    quiet: bool,
) -> Result<Vec<Box<dyn TelemetryProvider>>, String> {
    let mut providers: Vec<Box<dyn TelemetryProvider>> = Vec::new();
    let sel = if src.no_telemetry { TelemetryArg::None } else { src.telemetry };
    match sel {
        TelemetryArg::None => {}
        TelemetryArg::Synthetic => {
            if !quiet {
                eprintln!("sensors: synthetic (fake data)");
            }
            providers.push(Box::new(SyntheticProvider::new(seed, threads)));
        }
        TelemetryArg::Pawnio => providers.push(open_cpu(src.pawnio_modules.as_deref(), quiet)?),
        TelemetryArg::Nvml => providers.push(open_nvml(quiet).map_err(|e| e.to_string())?),
        TelemetryArg::Auto => {
            match open_cpu(src.pawnio_modules.as_deref(), quiet) {
                Ok(p) => providers.push(p),
                Err(e) => {
                    if !quiet {
                        eprintln!("sensors: PawnIO unavailable ({e})");
                        e.print_hint();
                    }
                }
            }
            match open_nvml(quiet) {
                Ok(p) => providers.push(p),
                Err(NvmlOpenError::NotInstalled) => {}
                Err(e) => {
                    if !quiet {
                        eprintln!("sensors: NVML unavailable ({e})");
                    }
                }
            }
            if providers.is_empty() && !quiet {
                eprintln!("sensors: running without sensors");
            }
        }
    }
    Ok(providers)
}

/// Open the hardware error sources selected by `src`. `quiet` suppresses every eprintln and hint of this function
/// (an `Err` return is unchanged).
fn open_hw(src: &SourceArgs, quiet: bool) -> Result<Vec<Box<dyn HwErrorSource>>, String> {
    let mut hw: Vec<Box<dyn HwErrorSource>> = Vec::new();
    let (mut whea_on, mut mca_banks) = (false, None);
    // MCA first: its bank kinds let WHEA classify UMC machine checks as memory errors.
    let mut mca = None;
    if matches!(src.hw_errors, HwErrorsArg::Auto | HwErrorsArg::Mca) {
        match McaPoller::open(&resolve_module_dir(src.pawnio_modules.as_deref())) {
            Ok(m) => mca = Some(m),
            Err(e) if matches!(src.hw_errors, HwErrorsArg::Mca) => {
                return Err(format!("{e}{}", pawnio_hint_suffix(e.hint())));
            }
            Err(e) => {
                if !quiet {
                    eprintln!("hw-errors: MCA polling unavailable ({e})");
                    print_pawnio_hint(e.hint());
                }
            }
        }
    }
    if matches!(src.hw_errors, HwErrorsArg::Auto | HwErrorsArg::Whea) {
        match WheaSource::start() {
            Ok(mut w) => {
                // Accepted limitation: whea-only mode, or auto with MCA unavailable, does not classify UMC banks
                // (WHEA 18/19 stay ProcessorCore). Also under a hypervisor: IPIDs read 0, so bank kinds are all
                // Unknown and WHEA 18/19 are not reclassified as Memory either.
                if let Some(m) = &mca {
                    w.set_bank_kinds(m.bank_kinds());
                }
                whea_on = true;
                hw.push(Box::new(w));
            }
            Err(e) if matches!(src.hw_errors, HwErrorsArg::Whea) => return Err(e.to_string()),
            Err(e) => {
                if !quiet {
                    eprintln!("hw-errors: WHEA subscription unavailable ({e})");
                }
            }
        }
    }
    if let Some(m) = mca {
        mca_banks = Some((m.banks(), m.bank_kinds().umc_banks(), m.virtualized()));
        hw.push(Box::new(m));
    }
    if !quiet && !matches!(src.hw_errors, HwErrorsArg::None) {
        eprintln!(
            "hw-errors: whea {}, mca {}",
            if whea_on { "on" } else { "off" },
            mca_banks.map_or("off".to_string(), |(n, umc, virt)| telemetry::hwerr::mca::mca_status_text(n, umc, virt))
        );
    }
    Ok(hw)
}

/// Event loop, join and recorder finish of one started run. Returns the final summary, the stored run id and the live
/// UI state.
fn drive_run(handle: engine::RunHandle, rec: Option<Recorder<'_>>) -> (RunSummary, Option<i64>, Live) {
    let mut rec = rec;
    let mut stored_id = None;

    let mut ui = Live { score_note: true, ..Live::default() };
    let mut summary: Option<RunSummary> = None;
    loop {
        match handle.events().recv_timeout(Duration::from_millis(250)) {
            Ok(ev) => {
                if let Some(r) = rec.as_mut() {
                    match r.record(&ev) {
                        Ok(Some(id)) => stored_id = Some(id),
                        Ok(None) => {}
                        Err(e) => {
                            eprintln!("warning: store error, storing disabled: {e}");
                            if let Some(r) = rec.take() {
                                r.abandon(&e.to_string());
                            }
                        }
                    }
                }
                ui.on_event(&ev);
                if let RunEvent::Finished(s) = ev {
                    summary = Some(s);
                    break;
                }
            }
            Err(e) if e.is_disconnected() => break,
            Err(_) => {}
        }
        ui.tick();
    }
    let final_summary = handle.join();
    if let Some(mut r) = rec.take() {
        if summary.is_none() && stored_id.is_some() {
            // No Finished arrived (coordinator panic): store the synthesized summary as a real run end.
            if let Err(e) = r.record(&RunEvent::Finished(final_summary.clone())) {
                eprintln!("warning: store error: {e}");
            }
        }
        if let Err(e) = r.finish() {
            eprintln!("warning: store error: {e}");
        }
    }
    (summary.unwrap_or(final_summary), stored_id, ui)
}

/// Within-run drift and the printed run summary.
fn print_run_end(ui: &Live, summary: &RunSummary, stored_id: Option<i64>, workload_id: &str, db: &Path) {
    // Within-run drift: only a confirmed drop on a clock-bearing workload needs the stored per-repeat clock. Plain
    // `Store::open` (not `open_store`: no reconcile / event-log I/O); any failure just skips the clock classification.
    let params = analysis::drift::DriftParams::default();
    let d0 = store::drift::run_drift(workload_id, summary, None, &params);
    let st = stored_id.and_then(|id| Store::open(db).ok().map(|s| (id, s)));
    let points = match &st {
        Some((id, s)) if store::drift::needs_points(&d0) => s.repeat_points(*id).ok(),
        _ => None,
    };
    // Thermal analysis of the stored run, its sensors named in plain words from the run's channel list; --no-store
    // runs have nothing to read.
    let thermal = st.as_ref().and_then(|(id, s)| {
        let subjects = s.thermal(*id).ok().flatten()?;
        let channels_json = s.get_run(*id).ok().map(|d| d.channels_json);
        Some(subjects.iter().map(|t| t.named(channels_json.as_deref())).collect::<Vec<_>>())
    });
    // Frame-time analysis of an M6 scene run; an open failure or a read error prints nothing. A run that never
    // iterated has no frame times to miss.
    let frame_times: Option<String> = st.as_ref().and_then(|(id, s)| match s.frame_times(*id) {
        Ok(Some(f)) => Some(f.summary_line()),
        Ok(None) => frame_times_missing(summary.iterations, workload_id),
        _ => None,
    });
    // Within-run drift of each role of a composite (sys.*) run, from the stored per-role throughput.
    let roles = st.as_ref().map(|(id, s)| role_drift_lines(summary, s, *id)).unwrap_or_default();
    let extras = StoredExtras { thermal: thermal.as_deref(), frame_times: frame_times.as_deref(), role_drift: &roles };
    ui.print_summary(summary, stored_id, workload_id, points.as_ref(), &extras);
}

/// What the end-of-run summary prints from the stored run, besides the run-level lines.
struct StoredExtras<'a> {
    /// Thermal subjects (sensors named in plain words).
    thermal: Option<&'a [store::ThermalSubject]>,
    /// The frame-time line of a scene run.
    frame_times: Option<&'a str>,
    /// Drift lines per role of a composite run.
    role_drift: &'a [RoleLine],
}

/// "Frame times: not available" for a scene run that iterated but stored no frame times; None for other workloads and
/// for a run with no iteration at all (nothing was rendered, so nothing is missing).
fn frame_times_missing(iterations: u64, workload_id: &str) -> Option<String> {
    (iterations > 0 && store::is_scene_workload(workload_id)).then(|| store::FRAME_TIMES_UNAVAILABLE.to_string())
}

/// The drift lines of one role of a composite run: the neutral summary line and/or the warning (both optional).
#[derive(Debug, PartialEq)]
struct RoleLine {
    summary: Option<String>,
    warning: Option<String>,
}

/// One `RoleLine` per role that has a line to print, in role order ("<role> role (<workload>): ..." texts).
fn role_lines(ds: &[store::drift::RoleDrift], total_repeats: usize) -> Vec<RoleLine> {
    ds.iter()
        .map(|d| RoleLine {
            summary: store::drift::role_drift_summary(d, total_repeats),
            warning: store::drift::role_drift_warning(d),
        })
        .filter(|l| l.summary.is_some() || l.warning.is_some())
        .collect()
}

/// Role drift lines of a stored composite run; no lines for other runs or when the store cannot be read. The per-role
/// clock is loaded only when a confirmed drop of a cpu./gpu. role has to be classified.
fn role_drift_lines(summary: &RunSummary, st: &Store, id: i64) -> Vec<RoleLine> {
    let Ok(Some(roles)) = st.role_throughput(id) else { return Vec::new() };
    if roles.is_empty() {
        return Vec::new();
    }
    let params = analysis::drift::DriftParams::default();
    let mut ds = store::drift::role_drifts(summary, &roles, None, &params);
    if store::drift::role_needs_points(&ds)
        && let Ok(Some(p)) = st.role_points(id)
    {
        ds = store::drift::role_drifts(summary, &roles, Some(&p), &params);
    }
    role_lines(&ds, summary.repeats.len())
}

#[derive(Default)]
struct Live {
    /// Print the reference note on the `score:` line (the suite sets false: its `suite score:` line carries it).
    score_note: bool,
    unit: String,
    /// The run is one of the fixed benchmarks: its summed ops/s adds different units, so no rate is shown.
    bench: bool,
    repeats_total: u32,
    repeat: u32,
    iterations: u64,
    errors: u64,
    window: VecDeque<(Instant, u64)>,
    started: Option<Instant>,
    last_print: Option<Instant>,
    units: HashMap<String, String>,
    stats: BTreeMap<String, Stat>,
    /// Memory workload with `pages` auto: a large-page fallback is worth reporting.
    mem_auto_pages: bool,
    /// A large-page note was already printed.
    lp_noted: bool,
    /// Telemetry devices announced by the run.
    tele_devices: Vec<telemetry::TelemetryDevice>,
    /// The stressed-device line was handled (only the first WorkloadInfo counts).
    device_noted: bool,
    /// Latest `result.*` metrics per (repeat, worker).
    results: BTreeMap<(u32, u32), Vec<workload_api::Metric>>,
    /// First WorkloadInfo payload (input of the PCIe link health judgement).
    workload_info: Option<serde_json::Value>,
    /// Max over the run of the storage `pcie_gen` / `pcie_width` iteration extras and their per-drive `_d{disk}` forms.
    extra_max: BTreeMap<String, f64>,
    /// (sum, count) of the gpu.pcie `result.*_gbs` iteration extras.
    result_acc: BTreeMap<String, (f64, u64)>,
    /// The run has soak phases: telemetry statistics count only the load phase.
    soak: bool,
    /// Between the `Load` and `Cooldown` markers of a soak run.
    in_load: bool,
    /// (t_ns, planned_ms) of the `Cooldown` marker, if one was seen.
    cooldown: Option<(u64, u64)>,
    /// (workload id, version, spec, resolved params) of the run, for its score.
    score_ctx: Option<(String, String, RunSpec, serde_json::Value)>,
    /// First successful iteration of each worker after an idle (`idle_before`), for "Failures by preceding idle".
    idle_marks: Vec<store::IdleMark>,
    /// Verify failures and workload errors with the idle named in their suffix.
    idle_fail: Vec<store::FailureMark>,
    /// A hardware error that is not pre-existing was seen.
    live_hw_error: bool,
}

#[derive(Clone, Copy)]
struct Stat {
    count: u64,
    min: f64,
    max: f64,
    sum: f64,
}

impl Stat {
    fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }
}

/// Decimals for a telemetry summary value: volts need 3, everything else 1.
fn tele_prec(unit: &str) -> usize {
    if unit == "V" { 3 } else { 1 }
}

/// For ids like `amd.core3_eff_clock` return `eff_clock`.
fn core_suffix(id: &str) -> Option<&str> {
    let rest = id.split_once('.')?.1.strip_prefix("core")?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    rest[digits..].strip_prefix('_')
}

/// Disk number of a per-drive storage link extra ("pcie_gen_d{disk}" / "pcie_width_d{disk}").
fn drive_extra(name: &str) -> Option<u32> {
    use store::link_health::{PCIE_GEN_DRIVE_PREFIX, PCIE_WIDTH_DRIVE_PREFIX, drive_metric_disk};
    drive_metric_disk(name, PCIE_GEN_DRIVE_PREFIX).or_else(|| drive_metric_disk(name, PCIE_WIDTH_DRIVE_PREFIX))
}

impl Live {
    fn on_event(&mut self, ev: &RunEvent) {
        match ev {
            RunEvent::Started { descriptor, spec, cycle, channels, resolved_params, .. } => {
                self.mem_auto_pages = descriptor.class == WorkloadClass::Memory
                    && resolved_params.get("pages").is_none_or(|p| p.as_str() == Some("auto"));
                let note = workloads_mem::large_page_note(descriptor, resolved_params);
                self.lp_noted = note.is_some();
                if let Some(n) = note {
                    eprintln!("{n}");
                }
                self.units = channels.iter().map(|c| (c.id.clone(), c.unit.clone())).collect();
                // Mixed units (a composite run) are summed, so show plain ops.
                let unit = descriptor.ops_unit_for(resolved_params);
                self.unit = if unit == "mixed" { "ops".to_string() } else { unit };
                self.bench = analysis::bench::is_benchmark(&descriptor.id);
                self.repeats_total = spec.repeats;
                self.score_ctx =
                    Some((descriptor.id.clone(), descriptor.version.clone(), spec.clone(), resolved_params.clone()));
                self.started = Some(Instant::now());
                let n = cycle.len();
                if matches!(spec.pinning, Pinning::CoreCycle)
                    && !spec.duration.is_zero()
                    && n > 1
                    && !spec.cycle_dwell.is_zero()
                    && spec.duration < spec.cycle_dwell.saturating_mul(u32::try_from(n).unwrap_or(u32::MAX))
                {
                    let k = usize::try_from(spec.duration.as_nanos().div_ceil(spec.cycle_dwell.as_nanos())).map_or(n, |k| k.min(n));
                    eprintln!(
                        "warning: core-cycle visits only {k} of {n} cores (duration {} < dwell {} × {n}); raise --duration or lower --dwell",
                        humantime::format_duration(spec.duration),
                        humantime::format_duration(spec.cycle_dwell)
                    );
                }
                if let Some(ls) = &spec.load_schedule {
                    let ms = |v: u64| humantime::format_duration(Duration::from_millis(v)).to_string();
                    let idle: Vec<String> = ls.idle_ms.iter().map(|&v| ms(v)).collect();
                    eprintln!("load schedule: load {}, then all workers idle {} in turn", ms(ls.load_ms), idle.join(", "));
                }
                self.soak = spec.soak.is_some();
                if let Some(s) = &spec.soak {
                    let ms = |v: u64| humantime::format_duration(Duration::from_millis(v)).to_string();
                    let mut parts = Vec::new();
                    if s.idle_before_ms > 0 {
                        parts.push(format!("idle baseline {}", ms(s.idle_before_ms)));
                    }
                    if s.cooldown_ms > 0 {
                        parts.push(format!("cooldown {}", ms(s.cooldown_ms)));
                    }
                    eprintln!("soak: {}", parts.join(", "));
                    if channels.is_empty() {
                        eprintln!("warning: no sensor channels; the soak phases record nothing");
                    }
                }
            }
            RunEvent::SoakPhase { t_ns, phase, planned_ms } => {
                let ms = |v: u64| humantime::format_duration(Duration::from_millis(v)).to_string();
                match phase {
                    SoakPhase::IdleBaseline => eprintln!("idle baseline {} (sensors only)...", ms(*planned_ms)),
                    SoakPhase::Load => {
                        self.in_load = true;
                        eprintln!("load...");
                    }
                    SoakPhase::Cooldown => {
                        self.in_load = false;
                        self.cooldown = Some((*t_ns, *planned_ms));
                        eprintln!("cooldown {} (sensors only)...", ms(*planned_ms));
                    }
                }
            }
            RunEvent::Finished(s) => {
                if let Some((t_ns, planned_ms)) = self.cooldown
                    && s.wall_ns < t_ns.saturating_add(planned_ms.saturating_mul(1_000_000))
                {
                    eprintln!("cooldown cut short");
                }
            }
            RunEvent::TelemetryDevices { devices, .. } => self.tele_devices.clone_from(devices),
            RunEvent::WorkloadInfo { info, .. } => {
                if !std::mem::replace(&mut self.device_noted, true) {
                    self.workload_info = serde_json::to_value(info).ok();
                    let v = serde_json::json!({"telemetry": self.tele_devices, "workload": info});
                    // A plugin may report kind gpu without a name; print nothing rather than a blank device line.
                    if let Some(g) = store::stressed_gpu(&v)
                        && !g.name.trim().is_empty()
                    {
                        let (api, idx) = g.api_and_index();
                        let pci = g.pci_bus_id.as_deref().unwrap_or("unknown");
                        let tele = match (&g.telemetry_prefix, g.matched_by) {
                            (Some(p), Some(by)) => format!("{} ({by})", p.trim_end_matches('_')),
                            _ => "not matched".to_string(),
                        };
                        eprintln!("device: {} ({api} {idx}, PCI {pci}) · sensors {tele}", g.name);
                    }
                }
            }
            RunEvent::Telemetry { readings, .. } => {
                // With soak phases the summary covers the load phase only.
                if !self.soak || self.in_load {
                    for r in readings {
                        let e = self.stats.entry(r.channel.clone()).or_insert(Stat { count: 0, min: r.value, max: r.value, sum: 0.0 });
                        e.count += 1;
                        e.min = e.min.min(r.value);
                        e.max = e.max.max(r.value);
                        e.sum += r.value;
                    }
                }
            }
            RunEvent::RepeatStarted { repeat, .. } => self.repeat = *repeat,
            RunEvent::Iteration(it) => {
                if self.mem_auto_pages && !self.lp_noted && it.extra.iter().any(|m| m.name == "large_pages" && m.value == 0.0) {
                    eprintln!("{}", workloads_mem::fallback_note());
                    self.lp_noted = true;
                }
                if let Some(m) = it.extra.iter().find(|m| m.name == engine::IDLE_BEFORE_METRIC) {
                    self.idle_marks.push(store::IdleMark {
                        repeat: it.repeat,
                        worker: it.worker,
                        t_ns: it.t_start_ns,
                        ms: m.value,
                    });
                }
                if it.extra.iter().any(|m| m.name.starts_with("result.")) {
                    store::merge_iteration_results(self.results.entry((it.repeat, it.worker)).or_default(), &it.extra);
                }
                for m in it.extra.iter().filter(|m| m.value.is_finite()) {
                    if m.name == store::link_health::PCIE_GEN_METRIC
                        || m.name == store::link_health::PCIE_WIDTH_METRIC
                        || drive_extra(&m.name).is_some()
                    {
                        let e = self.extra_max.entry(m.name.clone()).or_insert(m.value);
                        *e = e.max(m.value);
                    } else if store::link_health::PCIE_RESULT_METRICS.contains(&m.name.as_str()) {
                        let e = self.result_acc.entry(m.name.clone()).or_insert((0.0, 0));
                        e.0 += m.value;
                        e.1 += 1;
                    }
                }
                self.iterations += 1;
                self.window.push_back((Instant::now(), it.ops));
            }
            RunEvent::VerifyFailed { repeat, worker, index, t_ns, errors, detail, lp } => {
                self.errors += errors;
                self.idle_fail.push(store::FailureMark {
                    repeat: *repeat,
                    worker: *worker,
                    t_ns: *t_ns,
                    kind: store::FailureKind::Verify,
                    idle_ms: store::parse_idle_suffix(detail),
                });
                let on = lp.map(|l| format!(" on cpu {}:{}", l.group, l.number)).unwrap_or_default();
                eprintln!("VERIFY FAILED rep {} worker {worker} iter {index}: {errors} error(s): {detail}{on}", repeat + 1);
            }
            RunEvent::WorkloadError { repeat, worker, t_ns, error, lp } => {
                self.idle_fail.push(store::FailureMark {
                    repeat: *repeat,
                    worker: *worker,
                    t_ns: *t_ns,
                    kind: store::FailureKind::Workload,
                    idle_ms: store::parse_idle_suffix(&error.message),
                });
                let on = lp.map(|l| format!(" on cpu {}:{}", l.group, l.number)).unwrap_or_default();
                eprintln!("WORKLOAD ERROR rep {} worker {worker}: {error}{on}", repeat + 1);
            }
            RunEvent::AbortLimit { abort, .. } => eprintln!("ABORT: {}", abort.detail),
            RunEvent::HardwareError { error, .. } => {
                self.live_hw_error |= !error.preexisting;
                let prefix = if error.preexisting {
                    "HW (pre-existing)".to_string()
                } else if error.counts() {
                    "HW ERROR".to_string()
                } else {
                    "HW (non-counting)".to_string()
                };
                let lp = error.lp.map_or("-".to_string(), |l| format!("{}:{}", l.group, l.number));
                eprintln!("{prefix} [{:?} {:?}] lp={lp} {}", error.origin, error.severity, error.detail);
            }
            _ => {}
        }
    }

    fn tick(&mut self) {
        let now = Instant::now();
        if self.last_print.is_some_and(|t| now.duration_since(t) < Duration::from_secs(1)) {
            return;
        }
        let Some(start) = self.started else { return };
        while self.window.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(1)) {
            self.window.pop_front();
        }
        let sum: u64 = self.window.iter().map(|(_, o)| *o).sum();
        self.last_print = Some(now);
        eprintln!("{}", self.progress_line(now.duration_since(start).as_secs_f64(), sum));
    }

    /// The live progress line at `t` seconds; `sum` is the ops over the last second. A benchmark run shows no rate:
    /// the sum adds different units.
    fn progress_line(&self, t: f64, sum: u64) -> String {
        let rate = if self.bench {
            String::new()
        } else {
            format!("{}  ", analysis::units::fmt_rate(sum as f64, &self.unit))
        };
        format!(
            "[t={t:.1}s rep {}/{}] {rate}iters {}  errors {}",
            self.repeat + 1,
            self.repeats_total,
            self.iterations,
            self.errors
        )
    }

    fn print_telemetry(&self) {
        if self.stats.is_empty() {
            return;
        }
        let unit = |id: &str| self.units.get(id).map_or("", String::as_str);
        println!("sensors summary{}:", if self.soak { " (load phase)" } else { "" });
        // suffix -> (min of mins, sum of means, max of maxes, cores, unit)
        let mut agg: BTreeMap<&str, (f64, f64, f64, u32, &str)> = BTreeMap::new();
        for (id, s) in &self.stats {
            match core_suffix(id) {
                None => {
                    let p = tele_prec(unit(id));
                    println!("  {id}: min {:.p$} / mean {:.p$} / max {:.p$} {}", s.min, s.mean(), s.max, unit(id))
                }
                Some(suffix) => {
                    let a = agg.entry(suffix).or_insert((f64::INFINITY, 0.0, f64::NEG_INFINITY, 0, unit(id)));
                    a.0 = a.0.min(s.min);
                    a.1 += s.mean();
                    a.2 = a.2.max(s.max);
                    a.3 += 1;
                }
            }
        }
        for (suffix, (min, mean_sum, max, n, u)) in agg {
            let p = tele_prec(u);
            println!("  cores {suffix}: min {min:.p$} / mean {:.p$} / max {max:.p$} {u}", mean_sum / f64::from(n));
        }
    }

    fn print_results(&self) {
        for r in store::results_from_latest(&self.results) {
            println!("results (repeat {}):", r.repeat + 1);
            for l in r.lines() {
                println!("  {l}");
            }
        }
    }

    /// The "Failures by preceding idle" section from what was seen live; None without a load schedule or without a
    /// failure that carries an idle suffix.
    fn idle_failures(&self) -> Option<store::IdleFailures> {
        let (_, _, spec, _) = self.score_ctx.as_ref()?;
        let schedule = &spec.load_schedule.as_ref()?.idle_ms;
        store::idle_failures(schedule, &self.idle_marks, &self.idle_fail, self.live_hw_error)
    }

    fn print_idle_failures(&self) {
        if let Some(f) = self.idle_failures() {
            println!("{}:", store::IdleFailures::HEADING);
            for l in f.lines() {
                println!("  {l}");
            }
        }
    }

    /// PCIe link health of the stressed device from what was seen live; None for other workloads.
    fn link_health(&self) -> Option<store::LinkHealth> {
        let info = self.workload_info.as_ref()?;
        let v = serde_json::json!({"telemetry": self.tele_devices, "workload": info});
        let target = store::link_health::link_target(&v)?;
        let (g, w) = match &target.source {
            store::link_health::LoadedSource::Telemetry { gen_channel, width_channel } => {
                (self.stats.get(gen_channel).map(|s| s.max), self.stats.get(width_channel).map(|s| s.max))
            }
            store::link_health::LoadedSource::Extras => (
                self.extra_max.get(store::link_health::PCIE_GEN_METRIC).copied(),
                self.extra_max.get(store::link_health::PCIE_WIDTH_METRIC).copied(),
            ),
            store::link_health::LoadedSource::Unavailable => (None, None),
        };
        let means: Vec<(String, f64)> =
            self.result_acc.iter().map(|(n, (sum, count))| (n.clone(), sum / *count as f64)).collect();
        let mut by_disk: BTreeMap<u32, (Option<f64>, Option<f64>)> = BTreeMap::new();
        for (name, value) in &self.extra_max {
            if let Some(disk) = store::link_health::drive_metric_disk(name, store::link_health::PCIE_GEN_DRIVE_PREFIX) {
                by_disk.entry(disk).or_default().0 = Some(*value);
            } else if let Some(disk) =
                store::link_health::drive_metric_disk(name, store::link_health::PCIE_WIDTH_DRIVE_PREFIX)
            {
                by_disk.entry(disk).or_default().1 = Some(*value);
            }
        }
        let drives_loaded: Vec<store::DriveLoaded> = by_disk.into_iter().map(|(d, (g, w))| (d, g, w)).collect();
        Some(store::assess_with_drives(&target, g, w, &means, &drives_loaded))
    }

    /// Score of the finished run against its reference; None when the run's identity was not seen.
    fn score(&self, s: &RunSummary) -> Option<store::score::RunScore> {
        let (id, version, spec, resolved) = self.score_ctx.as_ref()?;
        Some(store::score::evaluate(id, version, Some(spec), Some(resolved), Some(s)))
    }

    /// `ops_per_sec` as a rate in the run's unit, followed by the derived FPS of a scene run (`gpu.raster`, `gpu.ray`)
    /// whose resolved params, captured on `Started`, give a frame size.
    fn rate_text(&self, workload_id: &str, ops_per_sec: f64) -> String {
        let params = self.score_ctx.as_ref().map(|c| &c.3);
        analysis::fps::with_fps(
            analysis::units::fmt_rate(ops_per_sec, &self.unit),
            analysis::fps::derived_fps(workload_id, params, ops_per_sec),
        )
    }

    fn print_summary(
        &self,
        s: &RunSummary,
        stored: Option<i64>,
        workload_id: &str,
        points: Option<&store::RunPoints>,
        extras: &StoredExtras,
    ) {
        println!("status: {:?}", s.status);
        let score = self.score(s);
        // A benchmark prints its headline scores after the run's other lines, at the end.
        let bench = analysis::bench::bench_def(workload_id);
        if bench.is_none() {
            self.print_score(score.as_ref());
        }
        println!("wall: {:.2}s  iterations: {}  errors: {}", s.wall_ns as f64 / 1e9, s.iterations, s.errors);
        let scored = matches!(score, Some(store::score::RunScore::Scored { .. }));
        for r in &s.repeats {
            if bench.is_some() {
                // The summed ops of different units mean nothing: a benchmark reports its parts and headlines instead.
                continue;
            }
            let part = match (&self.score_ctx, scored) {
                (Some((id, version, _, resolved)), true) => {
                    store::score::repeat_score_for(id, version, Some(resolved), r.ops_per_sec)
                        .map_or_else(String::new, |v| format!("  score {}", analysis::units::fmt_score(v)))
                }
                _ => String::new(),
            };
            println!(
                "  repeat {}: {}{part}  ({} iterations, {} errors)",
                r.repeat + 1,
                self.rate_text(workload_id, r.ops_per_sec),
                r.iterations,
                r.errors
            );
        }
        if s.repeats.len() > 1 && bench.is_none() {
            let xs: Vec<f64> = s.repeats.iter().map(|r| r.ops_per_sec).collect();
            if let Some(st) = analysis::sample_stats(&xs) {
                let ci = if st.mean != 0.0 { st.ci95_half / st.mean.abs() * 100.0 } else { 0.0 };
                println!(
                    "  mean: {}  ±{:.2}% (95% CI)  CV: {:.2}%",
                    self.rate_text(workload_id, st.mean),
                    ci,
                    st.cv_pct
                );
            }
            let d = store::drift::run_drift(workload_id, s, points, &analysis::drift::DriftParams::default());
            if let Some(line) = store::drift::drift_summary(&d, s.repeats.len()) {
                println!("  {line}");
            }
            if let Some(w) = store::drift::drift_warning(&d) {
                println!("warning: {w}");
            }
            // A composite run's roles each drift on their own; the run-level lines above are the summed total.
            for l in extras.role_drift {
                if let Some(line) = &l.summary {
                    println!("  {line}");
                }
                if let Some(w) = &l.warning {
                    println!("warning: {w}");
                }
            }
        }
        if let Some(h) = self.link_health() {
            println!("{}", h.summary_line());
            for l in h.throughput_lines() {
                println!("  {l}");
            }
            if let Some(w) = h.warning() {
                println!("warning: {w}");
            }
            for n in h.notes() {
                println!("note: {n}");
            }
        }
        for t in extras.thermal.unwrap_or_default() {
            println!("{}", t.summary_line());
            if let Some(w) = t.warning() {
                println!("warning: {w}");
            }
        }
        if let Some(l) = extras.frame_times {
            println!("{l}");
        }
        if !s.hw_sources.is_empty() {
            let mem = if s.hw_memory_errors > 0 { format!(" ({} memory)", s.hw_memory_errors) } else { String::new() };
            println!("hardware errors: {}{mem}  (sources: {})", s.hw_errors, s.hw_sources.join(", "));
        }
        if let Some(f) = &s.failure {
            println!("failure: {f}");
        }
        self.print_idle_failures();
        if let Some(a) = &s.abort {
            println!("aborted: {}", a.detail);
        }
        if s.abandoned_workers > 0 {
            println!(
                "warning: {} worker(s) did not stop and were abandoned; restart stressbench before the next run",
                s.abandoned_workers
            );
        }
        self.print_results();
        self.print_telemetry();
        match stored {
            Some(id) => println!("stored run id: {id}"),
            None => println!("run not stored"),
        }
        if let Some((id, version, spec, resolved)) = self.score_ctx.as_ref().filter(|_| bench.is_some()) {
            let headlines = store::score::headlines(id, version, Some(spec), Some(resolved), Some(s));
            let parts = store::score::part_scores(workload_id, version, Some(s)).unwrap_or_default();
            for line in bench_end_lines(&headlines, score.as_ref(), &parts, self.score_note) {
                println!("{line}");
            }
        }
    }

    /// The `score:` line with its caveats; the reference note is on it once (not in a suite, whose composite carries
    /// it).
    fn print_score(&self, score: Option<&store::score::RunScore>) {
        match score {
            Some(store::score::RunScore::NotScored(n)) => println!("score: — ({})", n.detail()),
            Some(sc @ store::score::RunScore::Scored { .. }) => {
                if self.score_note {
                    println!("score: {}  ({})", sc.text(), store::score::reference_note());
                } else {
                    println!("score: {}", sc.text());
                }
                if !sc.caveats().is_empty() {
                    let details: Vec<String> = sc.caveats().iter().map(store::score::Caveat::detail).collect();
                    println!("  caveats: {}", details.join("; "));
                }
            }
            None => {}
        }
    }
}

/// The end of a benchmark run: one line per headline score, the overall score when there is one, the caveats shared by
/// the scores, the per-part table, then (when `note`) the scale note once and the caveat legend if a mark was printed.
/// When the hardware can run no part (every entry of `parts` is not supported), that is the one line
/// (`BENCH_NOT_SUPPORTED`): no scores, parts table or note. A headline whose parts are unsupported while others ran
/// reads "not supported" among the other lines, and the parts table is shown.
fn bench_end_lines(
    headlines: &[store::score::Headline],
    overall: Option<&store::score::RunScore>,
    parts: &[store::score::PartScore],
    note: bool,
) -> Vec<String> {
    use store::score::{Caveat, NotScored, RunScore};
    if store::score::all_parts_not_supported(parts) {
        return vec![store::score::BENCH_NOT_SUPPORTED.to_string()];
    }
    let mut lines = Vec::new();
    let mut marked = false;
    let mut caveats: Vec<String> = Vec::new();
    let mut add_caveats = |sc: &RunScore| {
        for c in sc.caveats().iter().map(Caveat::detail) {
            if !caveats.contains(&c) {
                caveats.push(c);
            }
        }
    };
    let text = |sc: &RunScore| match sc {
        RunScore::Scored { caveats, .. } if !caveats.is_empty() => format!("{} *", sc.text()),
        RunScore::NotScored(NotScored::NotSupported { .. }) => store::score::NOT_SUPPORTED.to_string(),
        RunScore::NotScored(n) => format!("— ({})", n.short()),
        scored => scored.text(),
    };
    for h in headlines {
        marked |= !h.score.caveats().is_empty();
        add_caveats(&h.score);
        lines.push(format!("{}: {}{}", h.name, text(&h.score), store::score::outside_overall_suffix(h.in_overall)));
    }
    if let Some(sc @ RunScore::Scored { .. }) = overall {
        marked |= !sc.caveats().is_empty();
        add_caveats(sc);
        lines.push(format!("Overall: {}", text(sc)));
    }
    if !caveats.is_empty() {
        lines.push(format!("  caveats: {}", caveats.join("; ")));
    }
    lines.extend(part_table_lines(parts));
    let scored = headlines.iter().any(|h| h.score.value().is_some()) || overall.is_some_and(|o| o.value().is_some());
    if note && scored {
        lines.push(store::score::reference_note());
    }
    if marked {
        lines.push(store::score::CAVEAT_LEGEND.to_string());
    }
    lines
}

/// The per-part results of a benchmark run: name, mean throughput in the part's unit, score or "no reference".
fn part_table_lines(parts: &[store::score::PartScore]) -> Vec<String> {
    if parts.is_empty() {
        return Vec::new();
    }
    let width = parts.iter().map(|p| p.name.chars().count()).max().unwrap_or(0);
    let rates: Vec<String> = parts
        .iter()
        .map(|p| if p.not_supported { "—".to_string() } else { analysis::units::fmt_rate(p.ops_per_sec, &p.unit) })
        .collect();
    let rate_width = rates.iter().map(|r| r.chars().count()).max().unwrap_or(0);
    let mut lines = vec!["parts:".to_string()];
    for (p, rate) in parts.iter().zip(&rates) {
        let score = match p.score {
            _ if p.not_supported => store::score::NOT_SUPPORTED.to_string(),
            Some(v) => format!("score {}", analysis::units::fmt_score(v)),
            None => "no reference".to_string(),
        };
        lines.push(format!("  {:<width$}  {:>rate_width$}  {score}", p.name, rate));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::{
        Cli, Cmd, LoadSchedule, PcieRow, PinArg, build_rows, describe_json, exit_code, list_row, load_schedule_of,
        nvme_health_lines, parse_ambient, parse_args, parse_channel_limit, pcie_row_lines, pinning_of, soak_of,
        spd_port_note, take_hint_with,
    };
    use engine::Pinning;
    use clap::{CommandFactory, Parser};
    use std::sync::atomic::AtomicBool;

    fn history_row(workload_id: &str, ops_per_frame: Option<u64>) -> store::RunRow {
        store::RunRow {
            id: 7,
            uuid: "u".into(),
            workload_id: workload_id.into(),
            workload_version: "1.0.0".into(),
            mode: "bench".into(),
            label: Some("lbl".into()),
            started_at: "2026-01-01T00:00:00+00:00".into(),
            status: Some("completed".into()),
            ops_per_sec_mean: Some(2.0e6),
            repeat_ops_per_sec: vec![2.0e6],
            errors: Some(0),
            score: store::score::RunScore::NotScored(store::score::NotScored::NoData),
            ops_unit: None,
            ops_per_frame,
            headlines: Vec::new(),
        }
    }

    #[test]
    fn history_line_shows_fps_for_scene_runs_only() {
        use super::history_line;
        let scene = history_line(&history_row("gpu.raster", Some(1000)));
        assert!(scene.contains("2000 FPS"), "{scene}");
        let rate = analysis::units::fmt_rate(2.0e6, "ops");
        assert!(scene.contains(&format!("{rate} · 2000 FPS  errors 0  lbl")), "{scene}");
        let cpu = history_line(&history_row("cpu.heat", None));
        assert!(!cpu.contains("FPS"), "{cpu}");
        let expected = format!(
            "   7  2026-01-01T00:00:00+00:00  cpu.heat  bench  completed  score {}  {rate}  errors 0  lbl",
            store::score::RunScore::NotScored(store::score::NotScored::NoData).cell(),
        );
        assert_eq!(cpu, expected);
    }

    fn scored(score: f64, caveats: Vec<store::score::Caveat>) -> store::score::RunScore {
        store::score::RunScore::Scored { score, repeat_scores: vec![score], ci95_half: None, caveats }
    }

    fn headline(key: &str, name: &str, score: store::score::RunScore) -> store::score::Headline {
        store::score::Headline { key: key.into(), name: name.into(), in_overall: true, score }
    }

    #[test]
    fn a_headline_outside_the_overall_says_so_on_its_line_in_the_end_of_a_benchmark_run() {
        use super::bench_end_lines;
        use store::score::{NotScored, RunScore};
        let outside = |score| store::score::Headline { in_overall: false, ..headline("vram", "VRAM", score) };
        // Every part ran: the VRAM line says it is outside, the overall line is there.
        let heads = vec![headline("compute", "Compute", scored(10_000.0, Vec::new())), outside(scored(10_120.0, Vec::new()))];
        let overall = scored(10_000.0, Vec::new());
        let lines = bench_end_lines(&heads, Some(&overall), &[], false);
        assert_eq!(lines, ["Compute: 10,000", "VRAM: 10,120 (not in the overall score)", "Overall: 10,000"]);
        assert_eq!(lines[1], format!("VRAM: 10,120{}", store::score::outside_overall_suffix(false)));
        // A run stored before the VRAM part existed: no data, still marked, and the overall score stays.
        let heads = vec![
            headline("compute", "Compute", scored(10_000.0, Vec::new())),
            outside(RunScore::NotScored(NotScored::NoData)),
        ];
        let lines = bench_end_lines(&heads, Some(&overall), &[], false);
        assert_eq!(lines, ["Compute: 10,000", "VRAM: — (no data) (not in the overall score)", "Overall: 10,000"]);
        // Not supported: the same suffix.
        let ns = RunScore::NotScored(NotScored::NotSupported { parts: vec!["VRAM bandwidth".into()] });
        let lines = bench_end_lines(&[outside(ns)], Some(&overall), &[], false);
        assert_eq!(lines[0], "VRAM: not supported (not in the overall score)");
        // A headline in the overall score never gets it.
        assert!(!bench_end_lines(&[headline("a", "Compute", scored(1.0, Vec::new()))], None, &[], false)[0].contains("overall"));
    }

    #[test]
    fn the_3d_mixed_headline_says_it_is_outside_the_overall_on_its_line_in_the_end_of_a_benchmark_run() {
        use super::bench_end_lines;
        use store::score::{NotScored, RunScore};
        let mixed = |score| store::score::Headline { in_overall: false, ..headline("mixed", "3D mixed", score) };
        let overall = scored(10_000.0, Vec::new());
        // Every part ran: the 3D mixed line says it is outside, the overall line is there.
        let heads =
            vec![headline("compute", "Compute", scored(10_000.0, Vec::new())), mixed(scored(9_870.0, Vec::new()))];
        let lines = bench_end_lines(&heads, Some(&overall), &[], false);
        assert_eq!(lines, ["Compute: 10,000", "3D mixed: 9,870 (not in the overall score)", "Overall: 10,000"]);
        assert_eq!(lines[1], format!("3D mixed: 9,870{}", store::score::outside_overall_suffix(false)));
        // A run stored before the 3D mixed part existed: no data, still marked, and the overall score stays.
        let heads = vec![
            headline("compute", "Compute", scored(10_000.0, Vec::new())),
            mixed(RunScore::NotScored(NotScored::NoData)),
        ];
        let lines = bench_end_lines(&heads, Some(&overall), &[], false);
        assert_eq!(lines, ["Compute: 10,000", "3D mixed: — (no data) (not in the overall score)", "Overall: 10,000"]);
        // Not supported: the same suffix.
        let ns = RunScore::NotScored(NotScored::NotSupported { parts: vec!["3D mixed".into()] });
        let lines = bench_end_lines(&[mixed(ns)], Some(&overall), &[], false);
        assert_eq!(lines[0], "3D mixed: not supported (not in the overall score)");
    }

    #[test]
    fn history_line_of_a_benchmark_lists_its_headlines_without_the_summed_rate() {
        use super::history_line;
        use store::score::{Caveat, NotScored, RunScore};
        let mut r = history_row("bench.gpu", None);
        r.headlines = vec![
            headline("compute", "Compute", scored(10_120.0, Vec::new())),
            headline("raster", "Raster", scored(9_980.0, vec![Caveat::Errors])),
            headline("ray", "Ray tracing", RunScore::NotScored(NotScored::NotSupported { parts: vec!["Ray".into()] })),
        ];
        let line = history_line(&r);
        assert_eq!(
            line,
            "   7  2026-01-01T00:00:00+00:00  bench.gpu  bench  completed  Compute 10,120 · Raster 9,980 * · Ray tracing n/s  errors 0  lbl"
        );
        // Without a score or a "not supported" headline the score place shows a dash, never the summed rate.
        r.headlines = vec![headline("compute", "Compute", RunScore::NotScored(NotScored::NoData))];
        let line = history_line(&r);
        assert_eq!(line, "   7  2026-01-01T00:00:00+00:00  bench.gpu  bench  completed  —  errors 0  lbl");
        assert!(!line.contains("Compute") && !line.contains("ops"), "{line}");
        r.headlines = Vec::new();
        assert_eq!(history_line(&r), line);
        // Every part not supported: the one phrase.
        let ns = |p: &str| RunScore::NotScored(NotScored::NotSupported { parts: vec![p.into()] });
        r.headlines = vec![headline("compute", "Compute", ns("Compute")), headline("ray", "Ray tracing", ns("Ray"))];
        assert_eq!(
            history_line(&r),
            "   7  2026-01-01T00:00:00+00:00  bench.gpu  bench  completed  not supported  errors 0  lbl"
        );
    }

    #[test]
    fn the_live_progress_line_of_a_benchmark_shows_no_rate() {
        let mut ui = super::Live { repeats_total: 3, unit: "ops".into(), iterations: 12, ..Default::default() };
        let plain = ui.progress_line(2.0, 5_000_000);
        assert!(plain.starts_with("[t=2.0s rep 1/3] ") && plain.ends_with("iters 12  errors 0"), "{plain}");
        assert!(plain.contains(&analysis::units::fmt_rate(5_000_000.0, "ops")), "{plain}");
        ui.bench = true;
        assert_eq!(ui.progress_line(2.0, 5_000_000), "[t=2.0s rep 1/3] iters 12  errors 0");
    }

    #[test]
    fn run_refuses_a_benchmark_id_and_bench_does_not() {
        use super::run_refusal;
        assert_eq!(
            run_refusal("bench.cpu").as_deref(),
            Some("bench.cpu is a benchmark with fixed settings: use `stressbench bench cpu`")
        );
        for def in analysis::bench::BENCHMARKS {
            assert!(run_refusal(def.id).is_some(), "{}", def.id);
        }
        // Only the four ids; any other workload (a plugin "bench.x" among them) runs as before.
        assert_eq!(run_refusal("cpu.heat"), None);
        assert_eq!(run_refusal("bench.x"), None);
        // Through `run <id>` the refusal applies; `bench cpu` builds the same run itself and `cmd_run` does not refuse.
        let Cmd::Run(r) = Cli::try_parse_from(["stressbench", "run", "bench.cpu"]).unwrap().cmd else { panic!() };
        assert_eq!(
            run_refusal(&r.id).as_deref(),
            Some("bench.cpu is a benchmark with fixed settings: use `stressbench bench cpu`")
        );
        // Through the dispatch `main` uses: the refusal comes before anything is opened, and the exit code is 1.
        let db = std::env::temp_dir().join(format!("sb-never-opened-{}.db", std::process::id()));
        let res = super::dispatch_run(r, &db);
        assert_eq!(
            res.clone().err().as_deref(),
            Some("bench.cpu is a benchmark with fixed settings: use `stressbench bench cpu`")
        );
        assert!(!db.exists());
        assert_eq!(super::exit_value(res), 1);
        assert_eq!(super::exit_value(Ok(0)), 0);
        let Ok(Cmd::Bench(super::BenchCmd::Cpu(c))) = bench_parsed(&["cpu"]) else { panic!("not bench cpu") };
        assert_eq!(super::bench_run_args("bench.cpu", None, c).unwrap().id, "bench.cpu");
    }

    #[test]
    fn a_benchmark_run_ends_with_headlines_overall_parts_and_one_scale_note() {
        use super::bench_end_lines;
        use store::score::{Caveat, NotScored, PartScore, RunScore};
        let part = |key: &str, ops: f64, score: Option<f64>, not_supported: bool| PartScore {
            key: key.into(),
            name: key.into(),
            unit: "ops".into(),
            ops_per_sec: ops,
            score,
            not_supported,
        };
        let heads = vec![
            headline("a", "Compute", scored(10_120.0, vec![Caveat::Errors])),
            headline("b", "Ray tracing", RunScore::NotScored(NotScored::NotSupported { parts: vec!["Ray".into()] })),
        ];
        let parts = vec![part("Cmp", 5.0e6, Some(10_120.0), false), part("Ray", 0.0, None, true)];
        let overall = RunScore::NotScored(NotScored::NotSupported { parts: vec!["Ray".into()] });
        let lines = bench_end_lines(&heads, Some(&overall), &parts, true);
        assert_eq!(lines[0], "Compute: 10,120 *");
        assert_eq!(lines[1], "Ray tracing: not supported");
        assert_eq!(lines[2], "  caveats: the run had errors");
        assert_eq!(lines[3], "parts:");
        assert!(lines[5].starts_with("  Ray  ") && lines[5].ends_with("—  not supported"), "{}", lines[5]);
        assert!(lines[6].starts_with("Scores are relative to the reference system: 10,000 = "), "{}", lines[6]);
        assert_eq!(lines[7], store::score::CAVEAT_LEGEND);
        assert_eq!(lines.len(), 8, "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Overall")));

        // Every part ran: the overall line follows the headlines; no mark, no legend; a suite step prints no scale note.
        let heads = vec![headline("a", "Compute", scored(10_000.0, Vec::new()))];
        let overall = scored(10_000.0, Vec::new());
        let lines = bench_end_lines(&heads, Some(&overall), &[], false);
        assert_eq!(lines, ["Compute: 10,000", "Overall: 10,000"]);
        // Nothing scored: reasons instead of numbers and no scale note.
        let heads = vec![headline("a", "Compute", RunScore::NotScored(NotScored::NoData))];
        let lines = bench_end_lines(&heads, None, &[], true);
        assert_eq!(lines, ["Compute: — (no data)"]);
        // No part runs on this hardware: the one phrase, no scores, caveats, parts table or scale note.
        let ns = |p: &str| RunScore::NotScored(NotScored::NotSupported { parts: vec![p.into()] });
        let heads = vec![headline("a", "Compute", ns("Cmp")), headline("b", "Ray tracing", ns("Ray"))];
        let parts = vec![part("Cmp", 0.0, None, true), part("Ray", 0.0, None, true)];
        let lines = bench_end_lines(&heads, Some(&ns("Cmp")), &parts, true);
        assert_eq!(lines, [store::score::BENCH_NOT_SUPPORTED]);
    }

    fn part(key: &str, ops: f64, score: Option<f64>, not_supported: bool) -> store::score::PartScore {
        store::score::PartScore {
            key: key.into(),
            name: key.into(),
            unit: "ops".into(),
            ops_per_sec: ops,
            score,
            not_supported,
        }
    }

    #[test]
    fn a_benchmark_block_with_one_unsupported_headline_and_no_caveat_has_no_marks() {
        use super::bench_end_lines;
        use store::score::{NotScored, RunScore};
        let ns = RunScore::NotScored(NotScored::NotSupported { parts: vec!["Ray".into()] });
        let heads =
            vec![headline("a", "Compute", scored(10_120.0, Vec::new())), headline("b", "Ray tracing", ns.clone())];
        let parts = vec![part("Cmp", 5.0e6, Some(10_120.0), false), part("Ray", 0.0, None, true)];
        let lines = bench_end_lines(&heads, Some(&ns), &parts, true);
        assert_eq!(lines[..3], ["Compute: 10,120", "Ray tracing: not supported", "parts:"], "{lines:?}");
        assert!(lines[3].starts_with("  Cmp  ") && lines[4].ends_with("—  not supported"), "{lines:?}");
        assert!(lines[5].starts_with("Scores are relative to the reference system: 10,000 = "), "{lines:?}");
        assert_eq!(lines.len(), 6, "{lines:?}");
        // No mark, no caveats line, no legend, no overall score.
        let text = lines.join("\n");
        assert!(!text.contains(" *") && !text.contains("caveats") && !text.contains("Overall"), "{text}");
        assert!(!text.contains(store::score::CAVEAT_LEGEND), "{text}");
    }

    #[test]
    fn every_headline_unsupported_but_a_part_ran_shows_the_headlines_and_the_parts_not_the_one_line() {
        use super::bench_end_lines;
        use store::score::{NotScored, RunScore};
        // bench.storage with both write parts unsupported: the reads ran.
        let ns = |p: &str| RunScore::NotScored(NotScored::NotSupported { parts: vec![p.into()] });
        let heads = vec![headline("s", "Sequential", ns("Seq write")), headline("r", "Random", ns("Rand write"))];
        let parts = vec![
            part("Seq read", 7.0e9, Some(10_000.0), false),
            part("Rand read", 2.0e5, Some(10_000.0), false),
            part("Seq write", 0.0, None, true),
            part("Rand write", 0.0, None, true),
        ];
        assert!(store::score::all_not_supported(&heads) && !store::score::all_parts_not_supported(&parts));
        let lines = bench_end_lines(&heads, Some(&ns("Seq write")), &parts, true);
        assert_eq!(lines[..3], ["Sequential: not supported", "Random: not supported", "parts:"], "{lines:?}");
        assert!(lines[3].starts_with("  Seq read  ") && lines[3].ends_with("score 10,000"), "{lines:?}");
        assert!(lines[4].starts_with("  Rand read  ") && lines[4].ends_with("score 10,000"), "{lines:?}");
        assert!(lines[5].ends_with("—  not supported") && lines[6].ends_with("—  not supported"), "{lines:?}");
        // No headline or overall score is a number: no scale note, no overall line, no one-line banner.
        assert_eq!(lines.len(), 7, "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("Overall") || l.contains(store::score::BENCH_NOT_SUPPORTED)), "{lines:?}");
    }

    #[test]
    fn hint_shown_once() {
        let f = AtomicBool::new(false);
        assert_eq!(take_hint_with(&f, None), None);
        assert!(!f.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(take_hint_with(&f, Some("x")), Some("x"));
        assert_eq!(take_hint_with(&f, Some("x")), None);
        assert_eq!(take_hint_with(&f, None), None);
    }

    #[test]
    fn cli_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    /// The tooltip (descriptor description) of every built-in workload: one short sentence, "<kind of load> to
    /// <specific point it is optimized for>".
    const TOOLTIPS: &[(&str, &str)] = &[
        ("cpu.clock", "Simple integer operations to maximize clock speeds."),
        ("cpu.heat", "Heavy floating point operations to maximize heat."),
        ("cpu.memory", "Application-style data processing to stress the CPU and memory together."),
        ("mem.bandwidth", "Streaming reads and writes to maximize memory bandwidth."),
        ("mem.latency", "Dependent random reads to measure memory latency."),
        ("mem.stability", "Pattern writes and checks to expose RAM bit errors."),
        ("storage.throughput", "Large sequential reads or writes to maximize drive throughput."),
        ("storage.responsiveness", "Small random reads and writes to maximize drive IOPS."),
        ("storage.sustained", "Long sequential writes to exhaust the drive's fast write cache."),
        ("sys.power", "CPU, memory and GPU loads at once to maximize total system power draw."),
        ("gpu.compute", "Long shader math chains to maximize GPU compute throughput."),
        ("gpu.heat", "Mixed shader math and VRAM reads to maximize GPU power and heat."),
        ("gpu.raster", "Game-like 3D rendering to maximize rasterization throughput."),
        ("gpu.ray", "Ray-traced rendering to maximize load on the ray-tracing units."),
        ("gpu.vram", "Pattern writes and checks to expose VRAM bit errors."),
        ("gpu.bandwidth", "Streams a large block of VRAM in place to measure memory bandwidth."),
        ("gpu.mixed", "A raster and ray-traced 3D scene on data too large for the GPU caches."),
        ("gpu.pcie", "Host-to-GPU and GPU-to-host copies to maximize PCIe transfer rate."),
    ];

    #[test]
    fn builtin_descriptions_are_one_sentence_tooltips() {
        let all = workloads_cpu::factories()
            .into_iter()
            .chain(workloads_mem::factories())
            .chain(workloads_gpu::factories())
            .chain(workloads_storage::factories())
            .chain(workloads_sys::factories());
        let descriptors: Vec<_> = all.map(|f| f.descriptor()).collect();
        let mut ids: Vec<&str> = descriptors.iter().map(|d| d.id.as_str()).collect();
        let mut want: Vec<&str> = TOOLTIPS.iter().map(|(id, _)| *id).collect();
        ids.sort_unstable();
        want.sort_unstable();
        assert_eq!(ids, want, "every built-in workload needs exactly one TOOLTIPS row");
        for (id, text) in TOOLTIPS {
            let d = descriptors.iter().find(|d| d.id == *id).unwrap();
            assert_eq!(d.description, *text, "{id}");
            assert!(text.ends_with('.'), "{id}: {text}");
            assert!(!text.contains(". "), "{id}: more than one sentence");
            assert!(text.chars().count() <= 80, "{id}: {} chars", text.chars().count());
            let j = describe_json(d, None).unwrap();
            assert_eq!(j["description"], *text, "{id}: describe shows the same text");
        }
    }

    #[test]
    fn docs_list_every_builtin_workload() {
        let doc = include_str!("../../../docs/workloads.md");
        let all = workloads_cpu::factories()
            .into_iter()
            .chain(workloads_mem::factories())
            .chain(workloads_gpu::factories())
            .chain(workloads_storage::factories())
            .chain(workloads_sys::factories());
        for f in all {
            let d = f.descriptor();
            let id = d.id.clone();
            assert!(doc.contains(&format!("`{id}`")), "docs/workloads.md does not mention `{id}`");
            assert!(!d.stresses.is_empty(), "`{id}` has no stresses tags");
            let start = doc.find(&format!("### `{id}` ")).unwrap_or_else(|| panic!("no heading for `{id}`"));
            let rest = &doc[start + 1..];
            let end = ["\n## ", "\n### "].iter().filter_map(|m| rest.find(m)).min().map_or(doc.len(), |e| start + 1 + e);
            assert!(
                doc[start..end].contains(&format!("Stresses: {}.", d.stresses.join(" · "))),
                "docs/workloads.md entry for `{id}` lacks its Stresses line"
            );
            let section = &doc[start..end];
            let mut last = 0;
            for key in builtin_x_order(&d) {
                let at = section.find(&format!("| `{key}` |")).unwrap_or_else(|| panic!("`{id}` docs lack a row for `{key}`"));
                assert!(at > last, "`{id}` docs: row `{key}` is out of x-order");
                last = at;
            }
        }
    }

    /// The tooltip of every fixed benchmark; the 18 workloads' are in `TOOLTIPS`.
    const BENCH_TOOLTIPS: &[(&str, &str)] = &[
        ("bench.cpu", "Single-thread, integer, vector and memory loads in turn to rate the whole CPU."),
        ("bench.memory", "Read, write, copy and random-access loads in turn to rate memory speed."),
        ("bench.gpu", "Compute, raster, ray-tracing, VRAM and 3D mixed loads to rate the whole GPU."),
        ("bench.storage", "Sequential and random reads and writes in turn to rate the whole drive."),
    ];

    #[test]
    fn builtin_benchmark_descriptions_are_one_sentence_tooltips() {
        let descriptors: Vec<_> = workloads_sys::bench_factories().iter().map(|f| f.descriptor()).collect();
        let mut ids: Vec<&str> = descriptors.iter().map(|d| d.id.as_str()).collect();
        let mut want: Vec<&str> = BENCH_TOOLTIPS.iter().map(|(id, _)| *id).collect();
        // Storage workloads exist on Windows only, and so does bench.storage.
        if !cfg!(windows) {
            want.retain(|id| *id != "bench.storage");
        }
        ids.sort_unstable();
        want.sort_unstable();
        assert_eq!(ids, want, "every built-in benchmark needs exactly one BENCH_TOOLTIPS row");
        let mut def_ids: Vec<&str> = analysis::bench::BENCHMARKS.iter().map(|d| d.id).collect();
        def_ids.sort_unstable();
        let mut tip_ids: Vec<&str> = BENCH_TOOLTIPS.iter().map(|(id, _)| *id).collect();
        tip_ids.sort_unstable();
        assert_eq!(def_ids, tip_ids);
        assert!(def_ids.iter().all(|id| analysis::bench::is_benchmark(id)));
        for (id, text) in BENCH_TOOLTIPS {
            let Some(d) = descriptors.iter().find(|d| d.id == *id) else { continue };
            assert_eq!(d.description, *text, "{id}");
            assert!(text.ends_with('.'), "{id}: {text}");
            assert!(!text.contains(". "), "{id}: more than one sentence");
            assert!(text.chars().count() <= 80, "{id}: {} chars", text.chars().count());
            let j = describe_json(d, None).unwrap();
            assert_eq!(j["description"], *text, "{id}: describe shows the same text");
        }
    }

    #[test]
    fn readme_tables_carry_every_tooltip() {
        let readme = include_str!("../../../README.md");
        let start =
            readme.lines().position(|l| l.trim_end() == "## Workloads").expect("README has no Workloads section");
        let section: Vec<&str> = readme.lines().skip(start + 1).take_while(|l| !l.starts_with("## ")).collect();
        let all: Vec<&(&str, &str)> = TOOLTIPS.iter().chain(BENCH_TOOLTIPS.iter()).collect();
        for (id, text) in &all {
            let hits = section
                .iter()
                .filter(|l| l.contains(&format!("| `{id}` |")) && l.trim_end().ends_with(&format!("| {text} |")))
                .count();
            assert_eq!(hits, 1, "README row for `{id}` must carry its tooltip exactly once");
        }
        let rows = section.iter().filter(|l| l.split('|').nth(2).is_some_and(|c| c.trim().starts_with('`'))).count();
        assert_eq!(rows, all.len(), "README workload/benchmark tables must have one row per tooltip");
    }

    #[test]
    fn docs_list_every_benchmark() {
        let doc = include_str!("../../../docs/benchmarks.md");
        for def in analysis::bench::BENCHMARKS {
            let heading = format!("### `{}` ", def.id);
            let start = doc.find(&heading).unwrap_or_else(|| panic!("docs/benchmarks.md has no heading `{}`", def.id));
            let rest = &doc[start + 1..];
            let end = ["\n## ", "\n### "].iter().filter_map(|m| rest.find(m)).min().map_or(doc.len(), |e| start + 1 + e);
            let section = &doc[start..end];
            assert!(section.contains(def.description), "`{}` section lacks its tooltip sentence", def.id);
            for p in def.parts {
                assert!(section.contains(&format!("`{}`", p.key)), "`{}` section does not name part `{}`", def.id, p.key);
                assert!(section.contains(p.reason), "`{}` section lacks the reason of part `{}`", def.id, p.key);
            }
            // Parts are listed in run order.
            let mut last = 0;
            for p in def.parts {
                let at = section.find(&format!("| `{}` |", p.key)).unwrap_or_else(|| panic!("`{}` has no row for `{}`", def.id, p.key));
                assert!(at > last, "`{}`: row `{}` is out of order", def.id, p.key);
                last = at;
            }
            assert!(section.contains(&format!("stressbench bench {}", def.id.trim_start_matches("bench."))), "{}", def.id);
            // Each headline row names its parts, in group order, and the duration line matches the table.
            let mut last = 0;
            for g in def.groups {
                let keys: Vec<String> = g.parts.iter().map(|k| format!("`{k}`")).collect();
                let row = format!("| {} | {} |", g.name, keys.join(", "));
                let at = section.find(&row).unwrap_or_else(|| panic!("`{}` has no headline row `{row}`", def.id));
                assert!(at > last, "`{}`: headline `{}` is out of order", def.id, g.name);
                last = at;
            }
            let expected = format!(
                "{} parts x {} s x {} repeats",
                def.parts.len(),
                analysis::bench::PART_SECS,
                analysis::bench::BENCH_REPEATS
            );
            assert!(section.contains(&expected), "`{}` lacks `{expected}`", def.id);
        }
        // The general section states the window of a part and the repeat count.
        assert_eq!(analysis::bench::BENCH_REPEATS, 3);
        assert!(doc.contains(&format!("runs for {} seconds", analysis::bench::PART_SECS)));
        assert!(doc.contains("three repeats"));
    }

    #[test]
    fn bench_options_that_a_fixed_benchmark_does_not_take_are_rejected() {
        for bad in [
            &["cpu", "--mode", "stress"][..],
            &["cpu", "--duration", "10s"],
            &["cpu", "--threads", "4"],
            &["cpu", "--repeats", "5"],
            &["cpu", "-p", "kernel=read"],
            &["cpu", "--pin", "cores"],
            &["cpu", "--iterations", "3"],
            &["cpu", "--device", "0"],
            &["cpu", "--dir", "x"],
        ] {
            assert!(bench_parsed(bad).is_err(), "bench {bad:?} must be rejected");
        }
    }

    /// The benchmark table and the workloads it names agree: ids, versions, params, units; the registry has the 18
    /// workloads and the four benchmarks, and a benchmark never contains `sys.power`.
    #[test]
    fn benchmark_definitions_match_the_registry() {
        let ids: Vec<&str> = analysis::bench::BENCHMARKS.iter().map(|d| d.id).collect();
        assert_eq!(ids, ["bench.cpu", "bench.memory", "bench.gpu", "bench.storage"]);
        let (reg, _) = super::registry(&[]).unwrap();
        let all = reg.list();
        let workloads: Vec<&workload_api::Descriptor> = all.iter().filter(|d| !analysis::bench::is_benchmark(&d.id)).collect();
        let benches: Vec<&workload_api::Descriptor> = all.iter().filter(|d| analysis::bench::is_benchmark(&d.id)).collect();
        if cfg!(windows) {
            assert_eq!(workloads.len(), 18, "{:?}", workloads.iter().map(|d| &d.id).collect::<Vec<_>>());
            assert_eq!(benches.len(), 4);
        }
        assert!(workloads.iter().any(|d| d.id == "sys.power"));
        // The registered "bench." ids are exactly the benchmarks of the table (all four on Windows).
        let mut like: Vec<&str> = all.iter().map(|d| d.id.as_str()).filter(|id| id.starts_with("bench.")).collect();
        like.sort_unstable();
        let mut found: Vec<&str> = benches.iter().map(|d| d.id.as_str()).collect();
        found.sort_unstable();
        assert_eq!(like, found);
        assert!(found.iter().all(|id| ids.contains(id)));
        if cfg!(windows) {
            let mut want = ids.clone();
            want.sort_unstable();
            assert_eq!(found, want);
        }
        for def in analysis::bench::BENCHMARKS {
            if !all.iter().any(|d| d.id == def.id) {
                if cfg!(windows) {
                    panic!("{} is not registered", def.id);
                }
                continue;
            }
            for p in def.parts {
                assert_ne!(p.workload_id, "sys.power", "{}: a benchmark must not contain sys.power", def.id);
                assert!(!analysis::bench::is_benchmark(p.workload_id), "{} part {} is a benchmark", def.id, p.key);
                let d = workloads
                    .iter()
                    .find(|d| d.id == p.workload_id)
                    .unwrap_or_else(|| panic!("{} part {}: no workload {}", def.id, p.key, p.workload_id));
                assert_eq!(d.version, p.version, "{} part {}: {} changed version", def.id, p.key, p.workload_id);
                let over: serde_json::Value = serde_json::from_str(p.params_json).unwrap();
                let mut merged = d.default_params.clone();
                for (k, v) in over.as_object().unwrap() {
                    merged[k] = v.clone();
                }
                let schema = jsonschema::validator_for(&d.params_schema).unwrap();
                assert!(schema.is_valid(&merged), "{} part {}: params {merged} do not validate", def.id, p.key);
                assert_eq!(p.unit, d.ops_unit_for(&merged), "{} part {}: unit", def.id, p.key);
                // The part is scored against the variant it runs.
                let (rid, rversion, rvariant) = p.reference;
                if rid != def.id {
                    assert_eq!(rid, p.workload_id, "{} part {}", def.id, p.key);
                    assert_eq!(rversion, p.version, "{} part {}", def.id, p.key);
                    assert_eq!(rvariant, d.variant_of(&merged).unwrap_or_default(), "{} part {}", def.id, p.key);
                }
            }
            // The forwarded param is a real param of every sub-workload and of the benchmark.
            let b = benches.iter().find(|d| d.id == def.id).unwrap();
            assert_eq!(b.version, def.version);
            assert_eq!(b.ops_unit, "mixed");
            let props: Vec<&str> = b.params_schema["properties"].as_object().unwrap().keys().map(String::as_str).collect();
            assert_eq!(props, def.forward_param.into_iter().collect::<Vec<_>>(), "{}", def.id);
            if let Some(f) = def.forward_param {
                for p in def.parts {
                    let d = workloads.iter().find(|d| d.id == p.workload_id).unwrap();
                    assert!(d.params_schema["properties"].get(f).is_some(), "{} part {} has no {f}", def.id, p.key);
                }
            }
        }
    }

    fn bench_parsed(args: &[&str]) -> Result<Cmd, clap::Error> {
        let mut v = vec!["stressbench", "bench"];
        v.extend_from_slice(args);
        Cli::try_parse_from(v).map(|c| c.cmd)
    }

    #[test]
    fn bench_command_takes_device_for_gpu_and_dir_for_storage_only() {
        for which in ["cpu", "memory", "gpu", "storage"] {
            assert!(bench_parsed(&[which]).is_ok(), "{which}");
            assert!(bench_parsed(&[which, "--no-store", "--label", "x", "--no-telemetry"]).is_ok(), "{which}");
            assert!(bench_parsed(&[which, "--telemetry", "none", "--hw-errors", "none"]).is_ok(), "{which}");
        }
        assert!(bench_parsed(&["gpu", "--device", "1"]).is_ok());
        assert!(bench_parsed(&["gpu", "--device", "16"]).is_err());
        assert!(bench_parsed(&["storage", "--dir", "D:\\bench"]).is_ok());
        for which in ["cpu", "memory", "storage"] {
            assert!(bench_parsed(&[which, "--device", "0"]).is_err(), "{which} must not take --device");
        }
        for which in ["cpu", "memory", "gpu"] {
            assert!(bench_parsed(&[which, "--dir", "D:\\x"]).is_err(), "{which} must not take --dir");
        }
        assert!(bench_parsed(&["power"]).is_err());
        assert!(bench_parsed(&[]).is_err());
    }

    #[test]
    fn bench_command_builds_the_run_of_the_benchmark() {
        let Ok(Cmd::Bench(super::BenchCmd::Gpu(g))) = bench_parsed(&["gpu", "--device", "2", "--no-store", "--label", "L"]) else {
            panic!("not bench gpu");
        };
        let a = super::bench_run_args("bench.gpu", g.device.map(|d| ("device", serde_json::json!(d))), g.common).unwrap();
        assert_eq!(a.id, "bench.gpu");
        assert!(matches!(a.mode, super::ModeArg::Bench));
        assert_eq!(a.repeats, Some(3));
        assert_eq!(a.duration, std::time::Duration::from_secs(300));
        assert_eq!((a.threads, a.no_store, a.label.as_deref()), (0, true, Some("L")));
        assert!(matches!(a.pin, PinArg::None));
        assert_eq!(a.params, vec![("device".to_string(), serde_json::json!(2))]);
        // The rest is what `run` defaults to.
        let Cmd::Run(r) = Cli::try_parse_from(["stressbench", "run", "bench.gpu"]).unwrap().cmd else { panic!() };
        assert_eq!((a.seed, a.verify_every, a.telemetry_interval, a.iterations), (r.seed, r.verify_every, r.telemetry_interval, r.iterations));
        let Ok(Cmd::Bench(super::BenchCmd::Cpu(c))) = bench_parsed(&["cpu"]) else { panic!("not bench cpu") };
        let a = super::bench_run_args("bench.cpu", None, c).unwrap();
        assert_eq!(a.duration, std::time::Duration::from_secs(240));
        assert!(a.params.is_empty() && !a.no_store && a.label.is_none());
        // `run bench.*` still parses with every `run` option: the dispatch of `run` refuses the id (`run_refusal`).
        assert!(Cli::try_parse_from(["stressbench", "run", "bench.cpu", "--mode", "bench", "--duration", "30s", "--threads", "4"]).is_ok());
    }

    #[test]
    fn list_shows_the_benchmarks_as_a_group_of_their_own() {
        let (reg, _) = super::registry(&[]).unwrap();
        let lines = super::list_lines(&reg.list(), |_| None);
        let at = lines.iter().position(|l| l.starts_with("Benchmarks")).expect("benchmark group");
        assert_eq!(lines[at - 1], "", "a blank line separates the group");
        let (before, after) = (&lines[..at - 1], &lines[at + 1..]);
        assert!(before.iter().all(|l| !l.starts_with("bench.")), "{before:?}");
        assert!(after.iter().all(|l| l.starts_with("bench.")), "{after:?}");
        assert_eq!(after.len(), if cfg!(windows) { 4 } else { 3 });
        if cfg!(windows) {
            assert_eq!(before.len(), 18);
        }
        assert!(after[0].starts_with("bench.cpu  1.0.0  cpu  CPU"), "{}", after[0]);
        assert_eq!(super::list_lines(&[], |_| None), Vec::<String>::new());
    }

    #[test]
    fn describe_shows_the_parts_of_a_benchmark_and_nothing_extra_for_a_workload() {
        let d = workloads_sys::bench_factories().remove(0).descriptor();
        let j = describe_json(&d, None).unwrap();
        assert_eq!(j["id"], "bench.cpu");
        let parts = j["parts"].as_array().unwrap();
        let keys: Vec<&str> = parts.iter().map(|p| p["key"].as_str().unwrap()).collect();
        assert_eq!(keys, ["single", "integer", "vector", "memory"]);
        assert_eq!(parts[0]["workload"], "cpu.clock");
        assert_eq!(parts[0]["threads"], "single");
        assert_eq!(parts[2]["workload"], "cpu.heat");
        assert!(parts.iter().all(|p| !p["reason"].as_str().unwrap().is_empty()));
        assert_eq!(j["run"], serde_json::json!({"repeats": 3, "part_seconds": 20, "repeat_cap_seconds": 240}));
        assert_eq!(
            j["headlines"],
            serde_json::json!([
                {"key": "single", "name": "Single-thread", "in_overall": true, "parts": ["single"]},
                {"key": "multi", "name": "Multi-thread", "in_overall": true, "parts": ["integer", "vector", "memory"]},
            ])
        );
        // The GPU benchmark's VRAM and 3D mixed headlines are outside the overall score.
        let g = describe_json(&workloads_sys::bench_factories().remove(2).descriptor(), None).unwrap();
        assert_eq!(g["run"], serde_json::json!({"repeats": 3, "part_seconds": 20, "repeat_cap_seconds": 300}));
        let heads = g["headlines"].as_array().unwrap();
        assert_eq!(heads.len(), 5);
        assert_eq!(heads[3], serde_json::json!({"key": "vram", "name": "VRAM", "in_overall": false, "parts": ["vram"]}));
        assert_eq!(
            heads[4],
            serde_json::json!({"key": "mixed", "name": "3D mixed", "in_overall": false, "parts": ["mixed"]})
        );
        assert!(heads[..3].iter().all(|h| h["in_overall"] == true));
        let w = describe_json(&workloads_cpu::factories().remove(0).descriptor(), None).unwrap();
        assert!(w.get("parts").is_none() && w.get("run").is_none());
    }

    #[test]
    fn part_table_names_rates_and_scores() {
        use store::score::PartScore;
        let p = |name: &str, unit: &str, ops: f64, score: Option<f64>| PartScore {
            key: "k".into(),
            name: name.into(),
            unit: unit.into(),
            ops_per_sec: ops,
            score,
            not_supported: false,
        };
        let lines = super::part_table_lines(&[
            p("Single thread", "hash-words", 3.30e10, Some(10_000.0)),
            p("Read", "MiB", 80_000.0, Some(10_204.0)),
            p("Ray", "ray", 1.0e10, None),
        ]);
        assert_eq!(lines[0], "parts:");
        assert_eq!(lines.len(), 4);
        assert!(lines[1].starts_with("  Single thread  ") && lines[1].contains("33.0 G hash-words/s") && lines[1].ends_with("score 10,000"), "{}", lines[1]);
        assert!(lines[2].contains("78.1 GiB/s") && lines[2].ends_with("score 10,204"), "{}", lines[2]);
        assert!(lines[3].starts_with("  Ray  ") && lines[3].ends_with("no reference"), "{}", lines[3]);
        assert!(super::part_table_lines(&[]).is_empty());
        let skipped = PartScore { not_supported: true, ops_per_sec: 0.0, score: None, ..p("Ray", "ray", 0.0, None) };
        let lines = super::part_table_lines(&[skipped]);
        assert!(lines[1].starts_with("  Ray  ") && lines[1].ends_with("—  not supported"), "{}", lines[1]);
    }

    fn builtin_x_order(d: &workload_api::Descriptor) -> Vec<String> {
        let order = d.params_schema["x-order"].as_array().unwrap_or_else(|| panic!("`{}` has no x-order", d.id));
        order.iter().map(|k| k.as_str().unwrap_or_else(|| panic!("`{}` x-order has a non-string", d.id)).to_string()).collect()
    }

    /// The GUI form orders parameters by `x-order`, so it must list every property exactly once.
    #[test]
    fn every_builtin_schema_has_x_order() {
        let all = workloads_cpu::factories()
            .into_iter()
            .chain(workloads_mem::factories())
            .chain(workloads_gpu::factories())
            .chain(workloads_storage::factories())
            .chain(workloads_sys::factories());
        for f in all {
            let d = f.descriptor();
            let mut order = builtin_x_order(&d);
            order.sort();
            let mut props: Vec<String> = d.params_schema["properties"].as_object().unwrap().keys().cloned().collect();
            props.sort();
            assert_eq!(order, props, "`{}`: x-order must be a permutation of the properties", d.id);
        }
    }

    /// Built-in (workload id, variant) pairs that wait for a reference the user measures on the reference system;
    /// "" = a workload without a variant selector. A benchmark part with a row of its own names the benchmark id and
    /// the part key, e.g. ("bench.cpu", "single"). Remove an entry when its row lands in
    /// analysis::score::REFERENCES.
    const AWAITING_REFERENCE: &[(&str, &str)] = &[];

    /// Scores are only comparable while the reference matches the workload: a version bump or a changed default
    /// parameter must come with a new measurement. A workload that declares a variant selector needs one reference
    /// row per declared variant, and `analysis::score::VARIANT_SELECTORS` must mirror its declaration.
    #[test]
    fn every_builtin_benchmark_has_a_current_reference() {
        let all = workloads_cpu::factories()
            .into_iter()
            .chain(workloads_mem::factories())
            .chain(workloads_gpu::factories())
            .chain(workloads_storage::factories())
            .chain(workloads_sys::factories());
        let mut ids = Vec::new();
        // (id, variant) of every built-in variant, the pairs checked or exempted.
        let mut variants: Vec<(String, String)> = Vec::new();
        let mut seen_awaiting: Vec<(&str, &str)> = Vec::new();
        for f in all {
            let d = f.descriptor();
            ids.push(d.id.clone());
            let sel = d.variant_selector().unwrap_or_else(|e| panic!("`{}`: malformed x-variant: {e}", d.id));
            let mirror = analysis::score::selector(&d.id);
            match (&sel, mirror) {
                (None, None) => {}
                (Some(s), Some(m)) => {
                    let want: Vec<(String, String)> =
                        m.variants.iter().map(|(v, u)| (v.to_string(), u.to_string())).collect();
                    assert!(
                        s.param == m.param && s.default == m.default && s.variants == want,
                        "`{}`: analysis::score::VARIANT_SELECTORS differs from the descriptor's x-variant ({s:?}); \
                         update analysis::score::VARIANT_SELECTORS",
                        d.id
                    );
                }
                _ => panic!(
                    "`{}`: analysis::score::VARIANT_SELECTORS and the descriptor's x-variant disagree on whether a \
                     selector exists; update analysis::score::VARIANT_SELECTORS",
                    d.id
                ),
            }
            if analysis::score::NOT_BENCHMARKS.contains(&d.id.as_str()) {
                continue;
            }
            let runs: Vec<(String, serde_json::Value)> = match &sel {
                Some(s) => s
                    .variants
                    .iter()
                    .map(|(v, _)| {
                        let mut params = d.default_params.clone();
                        params[s.param.as_str()] = serde_json::json!(v);
                        (v.clone(), params)
                    })
                    .collect(),
                None => vec![(String::new(), d.default_params.clone())],
            };
            for (v, params) in runs {
                variants.push((d.id.clone(), v.clone()));
                if let Some(a) = AWAITING_REFERENCE.iter().find(|(id, av)| *id == d.id && *av == v) {
                    seen_awaiting.push(*a);
                    continue;
                }
                let Some(r) = analysis::score::reference_variant(&d.id, &d.version, &v) else {
                    panic!(
                        "{} v{} variant {v:?} has no reference: re-measure the reference and update \
                         analysis::score::REFERENCES",
                        d.id, d.version
                    );
                };
                let diff = store::score::params_diff(r, &params);
                assert!(
                    diff.is_empty(),
                    "default params of {} v{} variant {v:?} differ from its reference: {diff:?}; re-measure the \
                     reference and update analysis::score::REFERENCES",
                    d.id,
                    d.version
                );
            }
        }
        // Every part of a benchmark is scored against a row: an existing workload's, or one of its own. A part without
        // a row is awaiting its measurement, and only then.
        for f in workloads_sys::bench_factories() {
            let d = f.descriptor();
            let def = analysis::bench::bench_def(&d.id).unwrap_or_else(|| panic!("`{}` is not a benchmark definition", d.id));
            ids.push(d.id.clone());
            for p in def.parts {
                let (rid, rversion, rvariant) = p.reference;
                if rid == def.id {
                    variants.push((def.id.to_string(), p.key.to_string()));
                    assert_eq!(rvariant, p.key, "{} part {}: a row of its own is keyed by the part key", def.id, p.key);
                }
                match AWAITING_REFERENCE.iter().find(|(id, k)| *id == def.id && *k == p.key) {
                    Some(a) => {
                        seen_awaiting.push(*a);
                        assert!(
                            analysis::score::reference_variant(rid, rversion, rvariant).is_none(),
                            "{} part {} has a row now: remove it from AWAITING_REFERENCE",
                            def.id,
                            p.key
                        );
                    }
                    None => assert!(
                        analysis::score::reference_variant(rid, rversion, rvariant).is_some(),
                        "{} part {} has no reference row {:?}: measure it and add it to analysis::score::REFERENCES",
                        def.id,
                        p.key,
                        p.reference
                    ),
                }
            }
        }
        // The storage factories exist on Windows only (D3D12 is the `api` param of gpu.raster / gpu.ray, so those
        // exist everywhere).
        #[cfg(windows)]
        {
            for r in analysis::score::REFERENCES {
                assert!(ids.iter().any(|i| i == r.workload_id), "reference for unknown built-in {}", r.workload_id);
                if !r.variant.is_empty() {
                    assert!(
                        variants.iter().any(|(i, v)| i == r.workload_id && v == r.variant),
                        "reference for {} names variant {:?}, which the built-in does not declare",
                        r.workload_id,
                        r.variant
                    );
                }
            }
            for (id, v) in AWAITING_REFERENCE {
                assert!(seen_awaiting.contains(&(*id, *v)), "AWAITING_REFERENCE lists unknown built-in ({id}, {v:?})");
                let has_row = analysis::score::REFERENCES.iter().any(|r| r.workload_id == *id && r.variant == *v);
                assert!(!has_row, "AWAITING_REFERENCE entry ({id}, {v:?}) has a reference row now: remove the entry");
            }
        }
        #[cfg(not(windows))]
        let _ = (ids, variants, seen_awaiting);
    }

    fn desc() -> workload_api::Descriptor {
        workload_api::Descriptor {
            id: "cpu.sample.xorshift".into(),
            version: "1.2.3".into(),
            class: workload_api::WorkloadClass::Cpu,
            name: "Sample".into(),
            description: "d".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "ops".into(),
            requirements: workload_api::Requirements::default(),
            contract_version: workload_api::CONTRACT_VERSION,
        }
    }

    fn load() -> plugin_host::PluginLoad {
        plugin_host::PluginLoad {
            path: std::path::PathBuf::from(r"C:\p\sample.dll"),
            source: plugin_host::PluginSource::Explicit,
            info: plugin_host::PluginInfo {
                name: "Sample plugin".into(),
                version: "0.1".into(),
                file_name: "sample.dll".into(),
                workload_ids: vec!["cpu.sample.xorshift".into()],
            },
            registered: vec!["cpu.sample.xorshift".into()],
        }
    }

    #[test]
    fn run_defaults_to_all_cores() {
        for id in ["cpu.heat", "cpu.clock", "cpu.memory"] {
            let Cmd::Run(r) = Cli::try_parse_from(["stressbench", "run", id]).unwrap().cmd else {
                panic!("{id}: not run");
            };
            assert!(matches!(r.pin, PinArg::None), "{id}");
            assert_eq!(r.threads, 0, "{id}");
            assert!(r.cores.is_empty(), "{id}");
            assert_eq!(pinning_of(r.pin), Pinning::None, "{id}");
        }
    }

    #[test]
    fn plugin_flag_parses_where_allowed() {
        let a = Cli::try_parse_from(["stressbench", "list", "--plugin", "C:\\a.dll", "--plugin", "C:\\b.dll"]).unwrap();
        assert!(matches!(a.cmd, Cmd::List { ref plugins } if plugins.len() == 2));
        let a = Cli::try_parse_from(["stressbench", "describe", "X", "--plugin", "C:\\a.dll"]).unwrap();
        assert!(matches!(a.cmd, Cmd::Describe { ref plugins, .. } if plugins.len() == 1));
        let a = Cli::try_parse_from(["stressbench", "run", "X", "--plugin", "C:\\a.dll", "--plugin", "C:\\b.dll"]).unwrap();
        assert!(matches!(a.cmd, Cmd::Run(ref r) if r.plugins.len() == 2));
        assert!(Cli::try_parse_from(["stressbench", "history", "--plugin", "C:\\a.dll"]).is_err());
    }

    #[test]
    fn transitions_flags_build_the_schedule() {
        let of = |flags: &[&str]| {
            let mut v = vec!["stressbench", "run", "X"];
            v.extend_from_slice(flags);
            match Cli::try_parse_from(v).unwrap().cmd {
                Cmd::Run(r) => load_schedule_of(&r),
                _ => panic!("not run"),
            }
        };
        assert_eq!(of(&[]), None);
        assert_eq!(of(&["--transitions"]), Some(LoadSchedule::default()));
        assert_eq!(of(&["--idle", "5ms,50ms"]), Some(LoadSchedule { load_ms: 250, idle_ms: vec![5, 50] }));
        assert_eq!(
            of(&["--load", "100ms"]),
            Some(LoadSchedule { load_ms: 100, idle_ms: LoadSchedule::DEFAULT_IDLE_MS.to_vec() })
        );
    }

    #[test]
    fn soak_flags_build_the_soak() {
        let of = |flags: &[&str]| {
            let mut v = vec!["stressbench", "run", "X"];
            v.extend_from_slice(flags);
            match Cli::try_parse_from(v).unwrap().cmd {
                Cmd::Run(r) => soak_of(&r),
                _ => panic!("not run"),
            }
        };
        assert_eq!(of(&[]), None);
        assert_eq!(of(&["--cooldown", "2m"]), Some(engine::Soak { idle_before_ms: 0, cooldown_ms: 120_000 }));
        assert_eq!(of(&["--idle-before", "30s"]), Some(engine::Soak { idle_before_ms: 30_000, cooldown_ms: 0 }));
        assert_eq!(
            of(&["--idle-before", "1m", "--cooldown", "5m"]),
            Some(engine::Soak { idle_before_ms: 60_000, cooldown_ms: 300_000 })
        );
        // --idle (transition idle lengths) is a different flag and does not enable the soak.
        assert_eq!(of(&["--idle", "5ms"]), None);
    }

    #[test]
    fn ambient_flag_parses_into_the_run_args() {
        let of = |flags: &[&str]| {
            let mut v = vec!["stressbench", "run", "X"];
            v.extend_from_slice(flags);
            match Cli::try_parse_from(v).map(|c| c.cmd) {
                Ok(Cmd::Run(r)) => Ok(r.ambient),
                Ok(_) => panic!("not run"),
                Err(e) => Err(e),
            }
        };
        assert_eq!(of(&[]).unwrap(), None);
        assert_eq!(of(&["--ambient", "22.5"]).unwrap(), Some(22.5));
        assert_eq!(of(&["--ambient", "-5"]).unwrap(), Some(-5.0));
        assert_eq!(of(&["--ambient=-5"]).unwrap(), Some(-5.0));
        assert!(of(&["--ambient", "61"]).is_err());
    }

    #[test]
    fn ambient_parser_accepts_the_range_only() {
        assert_eq!(parse_ambient("22.5"), Ok(22.5));
        assert_eq!(parse_ambient("-5"), Ok(-5.0));
        for bad in ["61", "-31", "NaN", "inf", "x", ""] {
            assert!(parse_ambient(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn list_row_marks_plugins_only() {
        let d = desc();
        assert_eq!(list_row(&d, None), "cpu.sample.xorshift  1.2.3  cpu  Sample");
        assert_eq!(
            list_row(&d, Some(&load())),
            "cpu.sample.xorshift  1.2.3  cpu  Sample  [plugin Sample plugin 0.1, sample.dll]"
        );
    }

    #[test]
    fn describe_json_adds_plugin_object() {
        let d = desc();
        let plain = describe_json(&d, None).unwrap();
        assert_eq!(plain, serde_json::to_value(&d).unwrap());
        assert!(plain.get("plugin").is_none());
        let v = describe_json(&d, Some(&load())).unwrap();
        assert_eq!(
            v["plugin"],
            serde_json::json!({"name": "Sample plugin", "version": "0.1", "file": "sample.dll", "path": r"C:\p\sample.dll"})
        );
        assert_eq!(v["id"], "cpu.sample.xorshift");
    }

    #[test]
    fn channel_limit_parsing() {
        let ok = parse_channel_limit("a.b=450").unwrap();
        assert_eq!((ok.channel.as_str(), ok.max), ("a.b", 450.0));
        let last = parse_channel_limit("a=b=1").unwrap();
        assert_eq!((last.channel.as_str(), last.max), ("a=b", 1.0));
        let trimmed = parse_channel_limit(" x = 2.5 ").unwrap();
        assert_eq!((trimmed.channel.as_str(), trimmed.max), ("x", 2.5));
        for bad in ["=5", "x=", "x=nan", "x=inf", "x", ""] {
            assert!(parse_channel_limit(bad).is_err(), "{bad}");
        }
    }

    fn abort_args(args: &[&str]) -> Result<super::AbortArgs, clap::Error> {
        let mut v = vec!["stressbench"];
        v.extend_from_slice(args);
        Cli::try_parse_from(v).map(|c| match c.cmd {
            Cmd::Run(r) => r.abort,
            Cmd::Suite(crate::suite_cmd::SuiteCmd::Run(a)) => a.abort,
            _ => panic!("not a run command"),
        })
    }

    #[test]
    fn suite_run_abort_overlay() {
        let a = abort_args(&[
            "suite", "run", "quick-check", "--abort-temp", "90", "--abort-channel", "nvml.gpu0_temp=85",
        ])
        .unwrap();
        let o = a.overlay().unwrap().expect("overlay");
        assert_eq!(o.temp_c, Some(90.0));
        assert_eq!(o.channels.len(), 1);
        assert_eq!((o.channels[0].channel.as_str(), o.channels[0].max), ("nvml.gpu0_temp", 85.0));
        assert_eq!(o.sustain, None);
        assert!(!o.best_effort);
        assert!(abort_args(&["suite", "run", "quick-check"]).unwrap().overlay().unwrap().is_none());
        let s = abort_args(&["suite", "run", "quick-check", "--abort-sustain", "3"]).unwrap();
        assert_eq!(s.overlay().unwrap().expect("overlay").sustain, Some(3));
        assert!(abort_args(&["suite", "run", "quick-check", "--abort-channel", "bad"]).unwrap().overlay().is_err());
    }

    #[test]
    fn run_abort_limits_default_sustain_is_1() {
        let a = abort_args(&["run", "cpu.x", "--abort-temp", "90"]).unwrap();
        let l = a.limits().unwrap();
        assert_eq!((l.temp_c, l.sustain), (Some(90.0), 1));
        assert_eq!(abort_args(&["run", "cpu.x", "--abort-sustain", "4"]).unwrap().limits().unwrap().sustain, 4);
    }

    #[test]
    fn suite_run_needs_exactly_one_target() {
        assert!(Cli::try_parse_from(["stressbench", "suite", "run", "quick-check", "--file", "x.json"]).is_err());
        assert!(Cli::try_parse_from(["stressbench", "suite", "run"]).is_err());
        assert!(Cli::try_parse_from(["stressbench", "suite", "run", "--file", "x.json"]).is_ok());
    }

    /// Bad arguments exit 1 (not clap's 2); help and version exit 0.
    #[test]
    fn usage_errors_exit_1_and_help_and_version_exit_0() {
        let code = |args: &[&str]| match parse_args(args.iter().copied()) {
            Ok(_) => panic!("{args:?} parsed"),
            Err(c) => c,
        };
        assert_eq!(code(&["stressbench", "--help"]), 0);
        assert_eq!(code(&["stressbench", "--version"]), 0);
        assert_eq!(code(&["stressbench", "bench", "--help"]), 0);
        assert_eq!(code(&["stressbench"]), 1);
        assert_eq!(code(&["stressbench", "nope"]), 1);
        assert_eq!(code(&["stressbench", "run"]), 1);
        assert_eq!(code(&["stressbench", "run", "cpu.heat", "--threads", "x"]), 1);
        assert!(parse_args(["stressbench", "list"]).is_ok());
    }

    #[test]
    fn aborted_exit_code_is_4() {
        assert_eq!(exit_code(engine::RunStatus::Aborted), 4);
    }

    /// A run that ends Completed exits 0. That covers a benchmark with unsupported parts: skipped parts leave the
    /// status at Completed (engine test `skipped_parts_are_the_union_over_workers_in_first_appearance_order`).
    #[test]
    fn a_completed_run_exits_0_and_every_other_status_has_its_own_code() {
        assert_eq!(exit_code(engine::RunStatus::Completed), 0);
        assert_eq!(exit_code(engine::RunStatus::CompletedWithErrors), 2);
        assert_eq!(exit_code(engine::RunStatus::Failed), 3);
        assert_eq!(exit_code(engine::RunStatus::Cancelled), 130);
        assert_eq!(exit_code(engine::RunStatus::Aborted), 4);
    }

    fn health() -> platform::nvme::NvmeHealth {
        platform::nvme::NvmeHealth {
            critical_warning: 0,
            composite_temp_c: None,
            available_spare_pct: 100,
            available_spare_threshold_pct: 5,
            percentage_used: 3,
            data_units_read: 2_000_000_000,
            data_units_written: 1_000_000_000,
            host_read_commands: 1,
            host_write_commands: 2,
            controller_busy_minutes: 3,
            power_cycles: 40,
            power_on_hours: 500,
            unsafe_shutdowns: 7,
            media_errors: 0,
            error_log_entries: 0,
            warning_temp_minutes: 0,
            critical_temp_minutes: 0,
            sensor_temps_c: [Some(45.2), Some(52.0), None, None, None, None, None, None],
        }
    }

    #[test]
    fn nvme_lines_formatting() {
        let mut h = health();
        let l = nvme_health_lines(&h).join("\n");
        assert!(l.contains("critical warning: 0x00 (none)"), "{l}");
        assert!(l.contains("temperature: n/a (sensors: 1: 45, 2: 52)"), "{l}");
        assert!(l.contains("data read: 1024.00 TB"), "{l}");
        assert!(l.contains("data written: 512.00 TB"), "{l}");
        assert!(l.contains("available spare: 100% (threshold 5%)"), "{l}");
        assert!(!l.contains("WARNING"), "{l}");
        h.critical_warning = 0b0000_0110;
        h.composite_temp_c = Some(44.85);
        h.sensor_temps_c = [None; 8];
        h.media_errors = 2;
        let l = nvme_health_lines(&h).join("\n");
        assert!(l.contains("WARNING: temperature threshold, reliability degraded"), "{l}");
        assert!(l.contains("temperature: 45 C\n"), "{l}");
        assert!(l.contains("WARNING: media errors: 2"), "{l}");
    }

    #[test]
    fn spd_port_note_cases() {
        assert_eq!(spd_port_note(None, "SmbusI801", None), None);
        let n = spd_port_note(Some(1), "SmbusI801", None).unwrap();
        assert!(n.contains("ignored") && n.contains("SmbusI801"));
        let n = spd_port_note(Some(1), "SmbusPIIX4", None).unwrap();
        assert!(n.contains("could not be read"));
        assert_eq!(spd_port_note(Some(1), "SmbusPIIX4", Some(1)), None);
        assert_eq!(spd_port_note(Some(0), "SmbusPIIX4", Some(0)), None);
        assert_eq!(spd_port_note(None, "SmbusPIIX4", None), None);
    }

    fn gpu(name: &str) -> platform::GpuInfo {
        platform::GpuInfo { name: name.into(), vendor_id: 0x10DE, device_id: 0x2C02, dedicated_vram_bytes: 0 }
    }

    fn pnp(id: &str, bus: u32, cur: (u32, u32), max: (u32, u32)) -> platform::pcie::PciDevice {
        platform::pcie::PciDevice {
            instance_id: id.into(),
            bus: Some(bus),
            device: Some(0),
            function: Some(0),
            location: None,
            link: platform::pcie::PcieLink {
                cur_speed: Some(cur.0),
                cur_width: Some(cur.1),
                max_speed: Some(max.0),
                max_width: Some(max.1),
                spec_version: None,
            },
            undecoded: vec![],
        }
    }

    fn nvml_link(bus: &str, cur: (u32, u32), max: (u32, u32)) -> telemetry::nvml::NvmlPcieLink {
        telemetry::nvml::NvmlPcieLink {
            index: 0,
            name: "NV".into(),
            pci_bus_id: format!("00000000:{bus}:00.0"),
            cur_gen: Some(cur.0),
            cur_width: Some(cur.1),
            max_gen: Some(max.0),
            max_width: Some(max.1),
        }
    }

    #[test]
    fn pcie_rows_dual_identical_gpus() {
        let pci = vec![
            pnp("PCI\\VEN_10DE&DEV_2C02&SUBSYS_1&REV_A1\\4&1", 1, (1, 16), (5, 16)),
            pnp("pci\\ven_10de&dev_2c02&SUBSYS_1&REV_A1\\4&2", 10, (1, 16), (5, 16)),
            pnp("PCI\\VEN_10DE&DEV_22E8&SUBSYS_1&REV_A1\\4&3", 1, (1, 16), (5, 16)),
        ];
        let rows = build_rows(&[gpu("RTX"), gpu("RTX")], &pci, &[], vec![]);
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|r| r.kind == "gpu" && r.name == "RTX" && !r.has_slot));
        assert_eq!((rows[0].bus, rows[1].bus), (Some(1), Some(10)));
    }

    #[test]
    fn pcie_rows_nvml_merge_and_nvml_only() {
        let pci = vec![pnp("PCI\\VEN_10DE&DEV_2C02&X", 10, (1, 16), (5, 16))];
        let nv = vec![nvml_link("0A", (5, 16), (4, 16)), nvml_link("0B", (3, 8), (3, 8))];
        let rows = build_rows(&[gpu("RTX")], &pci, &nv, vec![]);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].cur_gen, rows[0].slot_max_gen, rows[0].device_max_gen), (Some(5), Some(4), Some(5)));
        assert!(rows[0].has_slot);
        assert_eq!(rows[1].name, "NV");
        assert_eq!((rows[1].bus, rows[1].device_max_gen, rows[1].cur_width), (Some(11), None, Some(8)));
    }

    #[test]
    fn pcie_rows_without_nvml_use_pnp_current() {
        let pci = vec![pnp("PCI\\VEN_10DE&DEV_2C02&X", 1, (1, 16), (5, 16))];
        let rows = build_rows(&[gpu("RTX")], &pci, &[], vec![]);
        assert_eq!((rows[0].cur_gen, rows[0].slot_max_gen, rows[0].has_slot), (Some(1), None, false));
    }

    #[test]
    fn pcie_rows_nvme() {
        let link = platform::pcie::PcieLink { cur_speed: Some(4), cur_width: Some(4), max_speed: Some(4), max_width: Some(4), spec_version: None };
        let rows = build_rows(&[], &[], &[], vec![("PhysicalDrive0 M".into(), Some(link)), ("PhysicalDrive1 N".into(), None)]);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].kind, rows[0].cur_gen, rows[0].device_max_width), ("nvme", Some(4), Some(4)));
        assert_eq!(rows[1].cur_gen, None);
    }

    #[test]
    fn pcie_lines_notes() {
        let mut r = PcieRow {
            kind: "gpu",
            name: "RTX".into(),
            cur_gen: Some(1),
            cur_width: Some(16),
            device_max_gen: Some(5),
            device_max_width: Some(16),
            slot_max_gen: Some(4),
            slot_max_width: Some(16),
            has_slot: true,
            ..PcieRow::default()
        };
        let l = pcie_row_lines(&r);
        assert_eq!(l[0], "RTX  current Gen1 x16  device max Gen5 x16  slot max Gen4 x16");
        assert!(l[1].contains("below the best link this slot allows") && l[1].contains("links slow down when idle"), "{l:?}");
        assert_eq!(l[2], "  note: the slot/host limits this GPU to Gen4 x16");
        r.cur_gen = Some(4);
        r.slot_max_gen = Some(5);
        assert_eq!(pcie_row_lines(&r).len(), 2);
        r.cur_gen = Some(5);
        assert_eq!(pcie_row_lines(&r).len(), 1);
    }

    #[test]
    fn pcie_lines_at_slot_max_no_idle_note() {
        let r = PcieRow {
            kind: "gpu",
            name: "RTX".into(),
            cur_gen: Some(4),
            cur_width: Some(16),
            device_max_gen: Some(5),
            device_max_width: Some(16),
            slot_max_gen: Some(4),
            slot_max_width: Some(16),
            has_slot: true,
            ..PcieRow::default()
        };
        let l = pcie_row_lines(&r);
        assert_eq!(l.len(), 2, "{l:?}");
        assert_eq!(l[1], "  note: the slot/host limits this GPU to Gen4 x16");
        assert!(!l.iter().any(|s| s.contains("links slow down when idle")));
    }

    #[test]
    fn pcie_lines_nvml_only_idle_note() {
        let r = PcieRow {
            kind: "gpu",
            name: "NV".into(),
            cur_gen: Some(3),
            cur_width: Some(16),
            slot_max_gen: Some(5),
            slot_max_width: Some(16),
            has_slot: true,
            ..PcieRow::default()
        };
        let l = pcie_row_lines(&r);
        assert!(l.iter().any(|s| s.contains("below the best link this slot allows")), "{l:?}");
    }

    #[test]
    fn pcie_lines_nvme_and_unknown() {
        let r = PcieRow {
            kind: "nvme",
            name: "PhysicalDrive0 M".into(),
            cur_gen: Some(1),
            cur_width: Some(4),
            device_max_gen: Some(4),
            device_max_width: Some(4),
            ..PcieRow::default()
        };
        let l = pcie_row_lines(&r);
        assert_eq!(l[0], "PhysicalDrive0 M  current Gen1 x4  device max Gen4 x4");
        assert!(l[1].ends_with("(the slot may be the limit)"), "{l:?}");
        assert_eq!(l.len(), 2);
        let u = PcieRow { kind: "gpu", name: "G".into(), cur_gen: Some(3), ..PcieRow::default() };
        assert_eq!(pcie_row_lines(&u), vec!["G  current Gen3 x?  device max unknown".to_string()]);
        let v = PcieRow { kind: "gpu", name: "G".into(), device_max_width: Some(8), ..PcieRow::default() };
        assert!(pcie_row_lines(&v)[0].contains("current unknown  device max Gen? x8"));
        let w = PcieRow { kind: "gpu", name: "G".into(), cur_width: Some(4), ..PcieRow::default() };
        assert!(pcie_row_lines(&w)[0].contains("current Gen? x4"));
    }

    #[test]
    fn live_link_health_from_events() {
        use engine::{IterationRecord, RunEvent};
        use telemetry::{PcieCaps, Reading, TelemetryDevice};
        use workload_api::Metric;
        let mut live = super::Live::default();
        let pci = "00000000:01:00.0";
        live.on_event(&RunEvent::TelemetryDevices {
            t_ns: 0,
            devices: vec![TelemetryDevice {
                provider: "nvml".into(),
                channel_prefix: "nvml.gpu0_".into(),
                name: "RTX".into(),
                pci_bus_id: Some(pci.into()),
                pcie: Some(PcieCaps {
                    max_gen: Some(5),
                    max_width: Some(16),
                    device_max_gen: Some(5),
                    device_max_width: Some(16),
                }),
            }],
        });
        live.on_event(&RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: serde_json::json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": pci, "luid": null}),
        });
        for (g, w) in [(1.0, 16.0), (5.0, 16.0)] {
            live.on_event(&RunEvent::Telemetry {
                t_ns: 2,
                readings: vec![
                    Reading { channel: "nvml.gpu0_pcie_gen".into(), value: g },
                    Reading { channel: "nvml.gpu0_pcie_width".into(), value: w },
                ],
            });
        }
        for (i, v) in [50.0, 52.0].into_iter().enumerate() {
            live.on_event(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: 0,
                index: i as u64,
                t_start_ns: 0,
                duration_ns: 1,
                ops: 1,
                bytes: 0,
                extra: vec![Metric { name: "result.h2d_gbs".into(), unit: "GB/s".into(), value: v }],
                lp: None,
            }));
        }
        let h = live.link_health().expect("link health");
        assert_eq!((h.loaded_gen, h.loaded_width), (Some(5), Some(16)));
        assert_eq!(h.verdict, store::LinkVerdict::AtCapability);
        let t = &h.throughput[0];
        assert!((t.gbs - 51.0).abs() < 1e-9);
        assert!((t.pct.unwrap() - 51.0 / 63.0154 * 100.0).abs() < 0.01, "{:?}", t.pct);
        assert!(super::Live::default().link_health().is_none());
    }

    #[test]
    fn live_aggregates_partial_iteration_extras_over_the_iterations_that_have_them() {
        use engine::{IterationRecord, RunEvent};
        use workload_api::Metric;
        let mut live = super::Live::default();
        let m = |name: &str, value: f64| Metric { name: name.into(), unit: "x".into(), value };
        // result.h2d_gbs in iterations 0 and 2 only, pcie_gen in 1 and 3, pcie_width in 3 only; nvme_* is not read.
        let extras: Vec<Vec<Metric>> = vec![
            vec![m("result.h2d_gbs", 40.0)],
            vec![m("pcie_gen", 3.0), m("nvme_temp_c", 41.0)],
            vec![m("result.h2d_gbs", 60.0), m("other", 1.0)],
            vec![m("pcie_gen", 4.0), m("pcie_width", 2.0), m("result.h2d_gbs", f64::NAN)],
            Vec::new(),
        ];
        for (i, extra) in extras.into_iter().enumerate() {
            live.on_event(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: 0,
                index: i as u64,
                t_start_ns: 0,
                duration_ns: 1,
                ops: 1,
                bytes: 0,
                extra,
                lp: None,
            }));
        }
        // Mean over the two finite values, not over the five iterations.
        assert_eq!(live.result_acc.get("result.h2d_gbs"), Some(&(100.0, 2)));
        // Maximum over the iterations that carry the metric.
        assert_eq!(live.extra_max.get("pcie_gen"), Some(&4.0));
        assert_eq!(live.extra_max.get("pcie_width"), Some(&2.0));
        assert!(!live.extra_max.contains_key("nvme_temp_c"));
        assert_eq!(live.iterations, 5);
        // No device was announced, so there is no link verdict; printing the results must not panic either.
        assert!(live.link_health().is_none());
        live.print_results();
    }

    #[test]
    fn live_results_follow_the_latest_iteration_and_match_the_old_text() {
        use engine::{IterationRecord, RunEvent};
        use workload_api::Metric;
        let m = |name: &str, unit: &str, value: f64| Metric { name: name.into(), unit: unit.into(), value };
        let mut live = super::Live::default();
        let iterations = [
            (0, vec![m("result.plateau_mibs", "MiB/s", 100.0), m("result.cliff_pct", "%", 5.0)]),
            (0, vec![m("result.plateau_mibs", "MiB/s", 3120.5), m("nvme_temp_c", "C", 40.0)]),
            (1, vec![m("result.nvme_temp_c", "C", 41.0)]),
            // Worker 2: the cliff metrics appear between cliff_detected and write_pass_complete once a cliff exists.
            (2, vec![m("result.plateau_mibs", "MiB/s", 1.0), m("result.cliff_detected", "", 0.0), m("result.write_pass_complete", "", 0.0)]),
            (
                2,
                vec![
                    m("result.plateau_mibs", "MiB/s", 2.0),
                    m("result.cliff_detected", "", 1.0),
                    m("result.cliff_gib", "GiB", 3.0),
                    m("result.post_cliff_mibs", "MiB/s", 4.0),
                    m("result.write_pass_complete", "", 0.0),
                ],
            ),
        ];
        for (index, (worker, extra)) in iterations.into_iter().enumerate() {
            live.on_event(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker,
                index: index as u64,
                t_start_ns: index as u64,
                duration_ns: 1,
                ops: 1,
                bytes: 0,
                extra,
                lp: None,
            }));
        }
        let r = store::results_from_latest(&live.results);
        assert_eq!(r.len(), 1);
        assert_eq!(
            r[0].lines(),
            vec![
                "worker 0 plateau_mibs = 3120.50 MiB/s",
                "worker 0 cliff_pct = 5.00 %",
                "worker 1 nvme_temp_c = 41.00 C",
                "worker 2 plateau_mibs = 2.00 MiB/s",
                "worker 2 cliff_detected = 1.00",
                "worker 2 cliff_gib = 3.00 GiB",
                "worker 2 post_cliff_mibs = 4.00 MiB/s",
                "worker 2 write_pass_complete = 0.00"
            ]
        );
        let mut one = std::collections::BTreeMap::new();
        one.insert((0, 0), vec![m("result.plateau_mibs", "MiB/s", 3120.5), m("result.flag", "", 1.0)]);
        let r = store::results_from_latest(&one);
        let printed: Vec<String> = r[0].lines().iter().map(|l| format!("  {l}")).collect();
        assert_eq!(printed, vec!["  plateau_mibs = 3120.50 MiB/s", "  flag = 1.00"]);
    }

    /// Events of a run with the load schedule `schedule`: one worker, 3 idles; a verify failure in the window of the
    /// 2nd mark (k = 1) and a workload error whose suffix matches no mark (k = 2).
    fn idle_stream(schedule: Option<Vec<u64>>) -> Vec<engine::RunEvent> {
        use engine::{IterationRecord, RunEvent, RunSpec};
        use workload_api::{CONTRACT_VERSION, Descriptor, ErrorKind, Metric, Mode, Requirements, WlError, WorkloadClass};
        const MS: u64 = 1_000_000;
        let mut spec = RunSpec::new("cpu.mock", Mode::Bench);
        spec.load_schedule = schedule.map(|idle_ms| LoadSchedule { load_ms: 250, idle_ms });
        let it = |index: u64, t_ms: u64, idle: Option<f64>| {
            RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: 0,
                index,
                t_start_ns: t_ms * MS,
                duration_ns: 10 * MS,
                ops: 1,
                bytes: 0,
                extra: idle
                    .map(|v| Metric { name: "idle_before".into(), unit: "ms".into(), value: v })
                    .into_iter()
                    .collect(),
                lp: None,
            })
        };
        vec![
            RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec,
                descriptor: Descriptor {
                    id: "cpu.mock".into(),
                    version: "1".into(),
                    class: WorkloadClass::Cpu,
                    name: "mock".into(),
                    description: "mock".into(),
                    stresses: Vec::new(),
                    params_schema: serde_json::json!({"type": "object"}),
                    default_params: serde_json::json!({}),
                    ops_unit: "ops".into(),
                    requirements: Requirements::default(),
                    contract_version: CONTRACT_VERSION,
                },
                resolved_params: serde_json::json!({}),
                threads: 1,
                channels: Vec::new(),
                system: engine::SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            },
            it(0, 10, None),
            it(1, 100, Some(45.0)),
            it(2, 200, Some(61.0)),
            RunEvent::VerifyFailed {
                repeat: 0,
                worker: 0,
                index: 2,
                t_ns: 210 * MS,
                errors: 2,
                detail: "2 mismatches (load window after 61 ms idle)".into(),
                lp: None,
            },
            RunEvent::WorkloadError {
                repeat: 0,
                worker: 0,
                t_ns: 300 * MS,
                error: WlError::new(ErrorKind::Internal, "worker panicked: x (load window after 70 ms idle)"),
                lp: None,
            },
        ]
    }

    #[test]
    fn live_idle_failures_are_counted_per_scheduled_idle_and_absent_without_a_schedule() {
        let mut live = super::Live::default();
        for ev in idle_stream(Some(vec![2, 20])) {
            live.on_event(&ev);
        }
        let f = live.idle_failures().expect("section");
        assert_eq!(store::IdleFailures::HEADING, "Failures by preceding idle");
        assert_eq!(
            f.lines(),
            vec![
                "after 2 ms idle: 1 failure in 2 load windows (1 workload error)",
                "after 20 ms idle: 1 failure in 1 load window (1 verify)",
            ]
        );
        live.print_idle_failures();

        let mut live = super::Live::default();
        for ev in idle_stream(None) {
            live.on_event(&ev);
        }
        assert_eq!(live.idle_failures(), None);
        assert!(super::Live::default().idle_failures().is_none());
    }

    #[test]
    fn live_idle_failures_equal_the_stored_run_for_the_same_events() {
        use engine::{RunEvent, RunStatus, RunSummary};
        let events = idle_stream(Some(vec![2, 20]));
        let mut live = super::Live::default();
        let mut st = store::Store::open_in_memory().expect("store");
        let mut rec = st.recorder();
        let mut id = None;
        for ev in &events {
            live.on_event(ev);
            if let Some(new) = rec.record(ev).expect("record") {
                id = Some(new);
            }
        }
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::CompletedWithErrors,
            wall_ns: 1,
            iterations: 3,
            errors: 2,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .expect("finished");
        rec.finish().expect("finish");
        let stored = st.idle_failures(id.expect("run id")).expect("read").expect("stored section");
        assert_eq!(live.idle_failures().expect("live section").lines(), stored.lines());
        assert_eq!(live.idle_failures(), Some(stored));
    }

    #[test]
    fn live_storage_link_health_judges_each_drive_against_its_own_maximum() {
        use engine::{IterationRecord, RunEvent};
        use workload_api::Metric;
        let drive = |disk: u32, gen_max: u32| {
            serde_json::json!({"disk": disk, "model": format!("M{disk}"), "pcie": {"cur_gen": 4, "cur_width": 4, "max_gen": gen_max, "max_width": 4}})
        };
        let mut live = super::Live::default();
        live.on_event(&RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: serde_json::json!({"kind": "storage", "nvme": {"drives": [drive(1, 4), drive(2, 3)]}}),
        });
        let m = |name: &str, value: f64| Metric { name: name.into(), unit: "x".into(), value };
        let iterations = [
            vec![m("pcie_gen", 4.0), m("pcie_width", 4.0), m("pcie_gen_d1", 4.0), m("pcie_gen_d2", 4.0)],
            vec![
                m("pcie_gen", 3.0),
                m("pcie_width", 4.0),
                m("pcie_gen_d1", 3.0),
                m("pcie_width_d1", 4.0),
                m("pcie_gen_d2", 3.0),
                m("pcie_width_d2", 4.0),
                m("pcie_gen_dx", 9.0),
                m("pcie_width_d", 9.0),
            ],
        ];
        for (i, extra) in iterations.into_iter().enumerate() {
            live.on_event(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: 0,
                index: i as u64,
                t_start_ns: 0,
                duration_ns: 1,
                ops: 1,
                bytes: 0,
                extra,
                lp: None,
            }));
        }
        assert_eq!(live.extra_max.get("pcie_gen_d1"), Some(&4.0));
        assert_eq!(live.extra_max.get("pcie_gen_d2"), Some(&4.0));
        assert_eq!(live.extra_max.get("pcie_width_d1"), Some(&4.0));
        assert!(!live.extra_max.contains_key("pcie_gen_dx") && !live.extra_max.contains_key("pcie_width_d"));
        // The maximum over the run is judged, so each drive that reached its own maximum at any point is At.
        let h = live.link_health().expect("link health");
        assert_eq!(h.verdict, store::LinkVerdict::AtCapability);
        assert_eq!(h.drives.len(), 2);

        // A run where both drives only ever ran Gen3 x4: drive 1 (maximum Gen4 x4) is degraded.
        let mut live = super::Live::default();
        live.on_event(&RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: serde_json::json!({"kind": "storage", "nvme": {"drives": [drive(1, 4), drive(2, 3)]}}),
        });
        live.on_event(&RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker: 0,
            index: 0,
            t_start_ns: 0,
            duration_ns: 1,
            ops: 1,
            bytes: 0,
            extra: vec![
                m("pcie_gen", 3.0),
                m("pcie_width", 4.0),
                m("pcie_gen_d1", 3.0),
                m("pcie_width_d1", 4.0),
                m("pcie_gen_d2", 3.0),
                m("pcie_width_d2", 4.0),
            ],
            lp: None,
        }));
        let h = live.link_health().expect("link health");
        // The cross-drive check (Gen3 x4 against the lowest maximum Gen3 x4) would say At.
        assert_eq!(h.verdict, store::LinkVerdict::BelowCapability);
        assert_eq!(h.drives[0].verdict, store::LinkVerdict::BelowCapability);
        assert_eq!(h.drives[1].verdict, store::LinkVerdict::AtCapability);
        assert!(h.warning().unwrap().contains("PhysicalDrive1 (M1) Gen3 x4 vs Gen4 x4"), "{:?}", h.warning());
    }

    fn cli_cmd(args: &[&str]) -> Cmd {
        let mut v = vec!["stressbench"];
        v.extend_from_slice(args);
        Cli::try_parse_from(v).unwrap_or_else(|e| panic!("{args:?}: {e}")).cmd
    }

    fn cli_err(args: &[&str]) -> bool {
        let mut v = vec!["stressbench"];
        v.extend_from_slice(args);
        Cli::try_parse_from(v).is_err()
    }

    #[test]
    fn compare_takes_run_numbers_and_a_baseline_run() {
        let Cmd::Compare(a) = cli_cmd(&["compare", "3", "4", "--baseline-run", "4"]) else { panic!("not compare") };
        assert_eq!((a.run_ids, a.baseline_run, a.baseline), (vec![3, 4], Some(4), None));
        let Cmd::Compare(a) = cli_cmd(&["compare", "#3", "4"]) else { panic!("not compare") };
        assert_eq!(a.run_ids, vec![3, 4]);
        let Cmd::Compare(a) = cli_cmd(&["compare", "--baseline-run", "#7", "--label", "x"]) else {
            panic!("not compare")
        };
        assert_eq!((a.run_ids.is_empty(), a.baseline_run), (true, Some(7)));
        let Cmd::Compare(a) = cli_cmd(&["compare", "--baseline", "x"]) else { panic!("not compare") };
        assert_eq!((a.baseline.as_deref(), a.baseline_run), (Some("x"), None));
        assert!(cli_err(&["compare", "--baseline", "x", "--baseline-run", "3"]));
        assert!(cli_err(&["compare", "x"]));
        assert!(cli_err(&["compare", "0"]));
        assert!(cli_err(&["compare", "3", "--baseline-run", "zero"]));
        let Cmd::Regress(a) = cli_cmd(&["regress", "#1", "2"]) else { panic!("not regress") };
        assert_eq!(a.run_ids, vec![1, 2]);
        assert!(cli_err(&["regress", "abc"]));
        assert!(cli_err(&["report", "compare", "abc"]));
        assert!(cli_err(&["report", "compare", "--baseline", "x", "--baseline-run", "3"]));
    }

    #[test]
    fn label_command_takes_runs_and_exactly_one_action() {
        let Cmd::Label(a) = cli_cmd(&["label", "3", "4", "--set", "x"]) else { panic!("not label") };
        assert_eq!((a.runs, a.set.as_deref(), a.clear), (vec![3, 4], Some("x"), false));
        let Cmd::Label(a) = cli_cmd(&["label", "3", "--clear"]) else { panic!("not label") };
        assert_eq!((a.runs, a.set, a.clear), (vec![3], None, true));
        let Cmd::Label(a) = cli_cmd(&["label", "#3", "--set", "  "]) else { panic!("not label") };
        assert_eq!((a.runs, a.set.as_deref()), (vec![3], Some("  ")));
        assert!(cli_err(&["label", "3"]));
        assert!(cli_err(&["label", "3", "--set", "a", "--clear"]));
        assert!(cli_err(&["label", "--set", "a"]));
        assert!(cli_err(&["label", "x", "--clear"]));
    }

    #[test]
    fn run_label_is_checked_by_the_shared_rule() {
        assert_eq!(super::checked_label(None), Ok(None));
        assert_eq!(super::checked_label(Some("  stock ")), Ok(Some("stock".to_string())));
        assert_eq!(super::checked_label(Some("   ")), Ok(None));
        let e = super::checked_label(Some("#7")).unwrap_err();
        assert!(e.starts_with("invalid --label: ") && e.contains("'#7'"), "{e}");
        assert!(super::checked_label(Some(&"x".repeat(65))).unwrap_err().contains("too long"));
        assert!(super::checked_label(Some("a\tb")).unwrap_err().contains("control characters"));
        // suite run: the override is checked like `run`, the suite file's own label by name.
        use super::suite_cmd::effective_label;
        assert_eq!(effective_label(Some(" a "), Some("#9"), "s"), Ok(Some("a".to_string())));
        assert_eq!(effective_label(None, Some("b"), "s"), Ok(Some("b".to_string())));
        assert_eq!(effective_label(Some(""), Some("b"), "s"), Ok(None));
        assert_eq!(effective_label(None, None, "s"), Ok(None));
        assert!(effective_label(Some("#7"), None, "s").unwrap_err().starts_with("invalid --label: "));
        let e = effective_label(None, Some("#9"), "Quick").unwrap_err();
        assert!(e.starts_with("invalid label in suite Quick: "), "{e}");
    }

    #[test]
    fn a_bundle_db_refuses_commands_that_would_record_into_it() {
        for db in ["x.sbrun", "X.SBRUN", "dir/run.SbRun"] {
            let refuse = |what: &str, args: &[&str]| {
                let mut v = vec!["--db", db];
                v.extend_from_slice(args);
                let msg = super::bundle_db_refusal(&cli_cmd(&v), std::path::Path::new(db)).unwrap_or_else(|| panic!("{args:?}"));
                assert_eq!(
                    msg,
                    format!(
                        "--db {db} is a run bundle (.sbrun), which opens read-only: {what} cannot write to it; \
                         import it into a database first with `stressbench bundle import {db}`"
                    )
                );
            };
            refuse("run", &["run", "cpu.int"]);
            refuse("bench", &["bench", "cpu"]);
            refuse("bench", &["bench", "gpu", "--device", "1"]);
            refuse("bench", &["bench", "storage"]);
            refuse("suite run", &["suite", "run", "quick"]);
            refuse("suite run", &["suite", "run", "quick", "--no-store"]);
            refuse("bundle import", &["bundle", "import", "other.sbrun"]);
            refuse("label", &["label", "1", "--set", "x"]);
            refuse("label", &["label", "1", "--clear"]);
            let free = |args: &[&str]| {
                let mut v = vec!["--db", db];
                v.extend_from_slice(args);
                assert_eq!(super::bundle_db_refusal(&cli_cmd(&v), std::path::Path::new(db)), None, "{args:?}");
            };
            free(&["run", "cpu.int", "--no-store"]);
            free(&["bench", "cpu", "--no-store"]);
            free(&["bench", "memory", "--no-store"]);
            free(&["bench", "gpu", "--no-store"]);
            free(&["bench", "storage", "--no-store"]);
            free(&["compare", "1", "2"]);
            free(&["history"]);
            free(&["bundle", "export", "1", "--out", "o.sbrun"]);
            free(&["bundle", "info", "other.sbrun"]);
        }
        for db in ["x.db", "x.sbrun.db", "sbrun", "x.sbrunx", "noext"] {
            let args = ["--db", db, "run", "cpu.int"];
            assert_eq!(super::bundle_db_refusal(&cli_cmd(&args), std::path::Path::new(db)), None, "{db}");
            let args = ["--db", db, "suite", "run", "quick"];
            assert_eq!(super::bundle_db_refusal(&cli_cmd(&args), std::path::Path::new(db)), None, "{db}");
        }
    }

    #[test]
    fn open_store_on_a_bundle_leaves_the_file_untouched() {
        use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
        use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};
        let dir = std::env::temp_dir().join(format!("stressbench-cli-bundle-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let (db, bundle) = (dir.join("a.db"), dir.join("a.sbrun"));
        {
            let mut a = store::Store::open(&db).unwrap();
            let mut rec = a.recorder();
            let id = rec
                .record(&RunEvent::Started {
                    run_id: uuid::Uuid::new_v4(),
                    started_at: chrono::Utc::now(),
                    spec: RunSpec::new("t.mem", Mode::Bench),
                    descriptor: Descriptor {
                        id: "t.mem".into(),
                        version: "1".into(),
                        class: WorkloadClass::Memory,
                        name: "m".into(),
                        description: "m".into(),
                        stresses: Vec::new(),
                        params_schema: serde_json::json!({"type": "object"}),
                        default_params: serde_json::json!({}),
                        ops_unit: "op".into(),
                        requirements: Requirements::default(),
                        contract_version: CONTRACT_VERSION,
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
            rec.record(&RunEvent::Finished(RunSummary {
                status: RunStatus::Completed,
                wall_ns: 1,
                iterations: 1,
                errors: 0,
                repeats: vec![RepeatSummary {
                    repeat: 0,
                    wall_ns: 1,
                    busy_ns: 1,
                    ops: 1,
                    bytes: 0,
                    ops_per_sec: 1.0,
                    iterations: 1,
                    errors: 0,
                    parts: Vec::new(),
                    skipped_parts: Vec::new(),
                }],
                failure: None,
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: Vec::new(),
                abort: None,
                abandoned_workers: 0,
            }))
            .unwrap();
            rec.finish().unwrap();
            a.export_bundle(&[id], &bundle, store::BundleOptions::default()).unwrap();
        }
        let before = std::fs::read(&bundle).unwrap();
        {
            let s = super::open_store(&bundle).unwrap();
            assert_eq!(s.list_runs(10).unwrap().len(), 1);
        }
        assert_eq!(std::fs::read(&bundle).unwrap(), before);
        let names: Vec<String> =
            std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert!(!names.iter().any(|n| n.starts_with("a.sbrun-")), "{names:?}");
        // A missing bundle is an error and creates nothing.
        let missing = dir.join("nope.sbrun");
        assert!(super::open_store(&missing).is_err());
        assert!(!missing.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_scores_the_run_it_saw_start() {
        use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
        use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};
        let r = analysis::score::reference("cpu.heat", "1.0.0").unwrap();
        let descriptor = Descriptor {
            id: "cpu.heat".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "FFT".into(),
            description: "d".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "FLOP".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        };
        let summary = |ops: f64| RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 1,
            errors: 0,
            repeats: vec![RepeatSummary {
                repeat: 0,
                wall_ns: 1,
                busy_ns: 1,
                ops: 1,
                bytes: 0,
                ops_per_sec: ops,
                iterations: 1,
                errors: 0,
                parts: Vec::new(),
                skipped_parts: Vec::new(),
            }],
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        };
        let mut live = super::Live::default();
        assert!(live.score(&summary(r.ops_per_sec)).is_none(), "no Started event seen");
        live.on_event(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("cpu.heat", Mode::Bench),
            descriptor,
            resolved_params: serde_json::from_str(r.params_json).unwrap(),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        });
        let sc = live.score(&summary(r.ops_per_sec * 2.0)).expect("score");
        assert!((sc.value().unwrap() - 20_000.0).abs() < 1e-6, "{sc:?}");
        assert_eq!(live.unit, "FLOP");
        let mut bad = summary(r.ops_per_sec);
        bad.errors = 1;
        let marked = live.score(&bad).unwrap();
        assert!((marked.value().unwrap() - 10_000.0).abs() < 1e-6, "errors are a caveat, not a blocker");
        assert_eq!(marked.caveats(), [store::score::Caveat::Errors]);
    }

    #[test]
    fn role_drift_lines_name_the_role_and_its_workload() {
        use engine::{RepeatSummary, RunStatus, RunSummary};
        let ys = [100.0, 100.5, 99.5, 100.0, 100.2];
        let summary = RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 1,
            errors: 0,
            repeats: ys
                .iter()
                .enumerate()
                .map(|(i, y)| RepeatSummary {
                    repeat: i as u32,
                    wall_ns: 1,
                    busy_ns: 1,
                    ops: 1,
                    bytes: 0,
                    ops_per_sec: *y,
                    iterations: 1,
                    errors: 0,
                    parts: Vec::new(),
                    skipped_parts: Vec::new(),
                })
                .collect(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        };
        let role = |name: &str, workload: &str, ops: &[f64]| store::RoleThroughput {
            role: name.into(),
            workload: workload.into(),
            first_worker: 0,
            workers: 1,
            ops_unit: "op".into(),
            repeats: ops
                .iter()
                .enumerate()
                .map(|(i, o)| store::RoleRepeat { repeat: i as u32, ops_per_sec: *o, ops: 1, iterations: 1 })
                .collect(),
        };
        let roles = [
            role("cpu", "cpu.heat", &[100.0, 97.0, 96.0, 95.7, 95.6]),
            role("mem", "mem.stability", &[100.0, 100.5, 99.5, 100.0, 100.2]),
        ];
        let ds = store::drift::role_drifts(&summary, &roles, None, &analysis::drift::DriftParams::default());
        let lines = super::role_lines(&ds, summary.repeats.len());
        assert_eq!(lines.len(), 2, "{lines:?}");
        // The falling cpu role only warns; the steady mem role only has the neutral summary line.
        assert_eq!(lines[0].summary, None);
        let w = lines[0].warning.as_deref().expect("cpu warning");
        assert!(w.starts_with("cpu role (cpu.heat): Throughput fell"), "{w}");
        assert_eq!(lines[1].warning, None);
        let l = lines[1].summary.as_deref().expect("mem summary");
        assert!(l.starts_with("mem role (mem.stability): No drift across 5 repeats"), "{l}");
        // No roles, no lines.
        assert!(super::role_lines(&[], 5).is_empty());
    }

    #[test]
    fn frame_times_missing_only_for_a_scene_run_that_iterated() {
        let note = |iters, id| super::frame_times_missing(iters, id);
        assert_eq!(note(3, "gpu.raster").as_deref(), Some(store::FRAME_TIMES_UNAVAILABLE));
        assert_eq!(note(3, "gpu.ray").as_deref(), Some(store::FRAME_TIMES_UNAVAILABLE));
        assert_eq!(note(0, "gpu.raster"), None);
        assert_eq!(note(3, "cpu.heat"), None);
    }

    /// A `Live` that saw `Started` for `id` (unit `unit`) with the given resolved params.
    fn live_started(id: &str, unit: &str, params: serde_json::Value) -> super::Live {
        use engine::{RunEvent, RunSpec};
        use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};
        let mut live = super::Live::default();
        live.on_event(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new(id, Mode::Bench),
            descriptor: Descriptor {
                id: id.into(),
                version: "1.0.0".into(),
                class: WorkloadClass::Gpu,
                name: "N".into(),
                description: "d".into(),
                stresses: Vec::new(),
                params_schema: serde_json::json!({"type": "object"}),
                default_params: serde_json::json!({}),
                ops_unit: unit.into(),
                requirements: Requirements::default(),
                contract_version: CONTRACT_VERSION,
            },
            resolved_params: params,
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        });
        live
    }

    #[test]
    fn a_started_benchmark_sets_the_live_bench_flag_and_its_line_has_no_rate() {
        for id in ["bench.cpu", "bench.memory", "bench.gpu", "bench.storage"] {
            let mut live = live_started(id, "mixed", serde_json::json!({}));
            assert!(live.bench, "{id}");
            // The summed ops of different units are not shown as "ops": no unit text, no rate.
            live.repeats_total = 3;
            live.iterations = 12;
            assert_eq!(live.progress_line(2.0, 5_000_000), "[t=2.0s rep 1/3] iters 12  errors 0", "{id}");
        }
        // Any other workload, a plugin "bench.x" included, keeps its rate.
        for id in ["cpu.heat", "bench.x"] {
            let mut live = live_started(id, "FLOP", serde_json::json!({}));
            assert!(!live.bench, "{id}");
            live.repeats_total = 3;
            live.iterations = 12;
            assert!(live.progress_line(2.0, 5_000_000).contains(&analysis::units::fmt_rate(5_000_000.0, "FLOP")), "{id}");
        }
    }

    #[test]
    fn rate_text_adds_the_derived_fps_of_a_scene_run() {
        let raster = live_started("gpu.raster", "pixel", serde_json::json!({"api": "vulkan", "width": 100, "height": 10}));
        let t = raster.rate_text("gpu.raster", 2.0e6);
        assert!(t.starts_with(&analysis::units::fmt_rate(2.0e6, &raster.unit)), "{t}");
        assert!(t.contains("2000 FPS (wall clock)"), "{t}");
        let ray = live_started("gpu.ray", "ray", serde_json::json!({"api": "vulkan", "width": 100, "height": 10, "rays": 4}));
        let t = ray.rate_text("gpu.ray", 8.0e6);
        assert!(t.contains("2000 FPS (wall clock)"), "{t}");
        // A ray run without a usable `rays` param shows no FPS.
        let no_rays = live_started("gpu.ray", "ray", serde_json::json!({"width": 100, "height": 10}));
        assert!(!no_rays.rate_text("gpu.ray", 8.0e6).contains("FPS"));
    }

    #[test]
    fn rate_text_has_no_fps_for_other_workloads() {
        let cpu = live_started("cpu.heat", "FLOP", serde_json::json!({"width": 100, "height": 10, "rays": 4}));
        let t = cpu.rate_text("cpu.heat", 2.0e6);
        assert!(!t.contains("FPS"), "{t}");
        assert_eq!(t, analysis::units::fmt_rate(2.0e6, &cpu.unit));
        // Before `Started` nothing is known.
        assert!(!super::Live::default().rate_text("gpu.raster", 2.0e6).contains("FPS"));
    }

    #[test]
    fn scene_defaults_give_a_frame_size() {
        let mut seen = 0;
        for f in workloads_gpu::factories() {
            let d = f.descriptor();
            if d.id == "gpu.raster" || d.id == "gpu.ray" {
                assert!(analysis::fps::ops_per_frame(&d.id, &d.default_params).is_some(), "{}: {:?}", d.id, d.default_params);
                seen += 1;
            }
        }
        assert_eq!(seen, 2, "gpu.raster and gpu.ray are built-in");
    }
}
