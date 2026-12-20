//! SQLite run store: consumes `RunEvent`s and answers history queries.
#![forbid(unsafe_code)]

mod bundle;
pub mod compare;
mod core_map;
pub use core_map::{
    CORE_TICK_COVER, ChannelStats, CoreMap, CoreQuality, CoreVerdict, MIN_CORE_SAMPLES, STRETCH_FLAG_PCT, Unattributed,
    core_suspect_text, core_verdict_text,
};
mod crash;
pub mod devices;
pub mod drift;
mod frametime;
pub use frametime::{FRAME_TIMES_NOTE, FRAME_TIMES_UNAVAILABLE, FrameTimes, is_scene_workload, runs_scene};
pub mod link_health;
mod label;
pub use label::{LabelError, MAX_LABEL_CHARS, group_name, normalize_label, parse_run_ref};
mod idle_failures;
pub use idle_failures::{
    FailureKind, FailureMark, IdleFailureRow, IdleFailures, IdleMark, idle_failures, idle_label, parse_idle_suffix,
};
mod longitudinal;
mod max_temp;
pub use max_temp::MaxTemp;
mod power;
pub use power::{
    POWER_GPU_NOT_MATCHED, POWER_NO_GPU, POWER_NO_SENSOR, POWER_NO_WORK, POWER_READ_FAILED, POWER_TOO_FEW, PowerSubject,
    RunPower, WorkTracker, power_subjects, work_average,
};
mod regression;
mod results;
pub use results::{RepeatResults, ResultValue, merge_iteration_results, results_from_latest};
mod roles;
pub mod score;
mod suites;
mod thermal;
pub use thermal::{THERMAL_NOTE, ThermalSubject};
pub use bundle::{
    BUNDLE_EXTENSION, BUNDLE_FORMAT, BUNDLE_VERSION, BundleInfo, BundleOptions, BundleRun, ImportOutcome, REDACTED,
    default_bundles_dir, read_bundle_info, scrub_profile_paths, unique_bundle_path,
};
pub use crash::{
    CrashProbe, CrashReport, INTERRUPTED, InterruptCause, InterruptedRun, InterruptedSuite, OsProbe, PostMortem,
    PostMortemEvent,
};
pub use suites::{NewSuite, SuiteId, SuiteRow};
pub use link_health::{
    DriveLink, DriveLoaded, LinkCaps, LinkHealth, LinkSubject, LinkThroughput, LinkVerdict, NotRecordedReason,
    PCIE_GEN_DRIVE_PREFIX, PCIE_WIDTH_DRIVE_PREFIX, assess_with_drives,
};
pub use devices::{RoleInfo, StressedGpu, is_gpu_workload, roles_of, roles_of_json, stressed_gpu, stressed_gpu_json};
pub use roles::{RolePoints, RoleRepeat, RoleThroughput};
pub use longitudinal::{
    DEFAULT_TRACK_LABEL, HardwareKey, HeadlineTrend, LeftOutRun, Series, SeriesHeadline, SeriesRole, SeriesRun,
    ThermalSeries, TrackReport, TrackRequest, series_headlines_cell,
};
pub use regression::*;
mod schema;

pub(crate) const TELEMETRY_READ_SQL: &str = "SELECT t_ns, channel, value FROM telemetry WHERE run_id = ?1 ORDER BY t_ns, channel";
pub(crate) const ITERATION_READ_SQL: &str = "SELECT repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, lp_group, lp_number FROM iterations WHERE run_id = ?1 ORDER BY repeat, worker, idx";
pub(crate) const ITERATION_SCAN_SQL: &str = "SELECT repeat, worker, t_start_ns, duration_ns, ops, lp_group, lp_number FROM iterations WHERE run_id = ?1 ORDER BY repeat, worker, idx";

/// Lean iteration row for the derived scans (no idx/bytes/extra_json).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScanIter {
    pub repeat: i64,
    pub worker: i64,
    pub t_start_ns: i64,
    pub duration_ns: i64,
    pub ops: i64,
    pub lp_group: Option<i64>,
    pub lp_number: Option<i64>,
}

use engine::RunEvent;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Primary key of a stored run.
pub type RunId = i64;

/// Store errors.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// SQLite failure.
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// JSON failure.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// Schema problem (e.g. database newer than this build).
    #[error("schema: {0}")]
    Schema(String),
    /// Run not found.
    #[error("run {0} not found")]
    NotFound(i64),
    /// Suite not found.
    #[error("suite {0} not found")]
    SuiteNotFound(i64),
    /// Events arrived in an invalid order.
    #[error("protocol: {0}")]
    Protocol(String),
    /// Compare request is invalid (no runs left, several workloads, unknown baseline, ids + filters).
    #[error("{0}")]
    Compare(String),
    /// Selected runs have differing configurations; the String says which runs differ in what.
    #[error("{0}")]
    MixedConfigs(String),
    /// Portable bundle problem (invalid, corrupt or unsupported bundle, or an export that cannot be written).
    #[error("bundle: {0}")]
    Bundle(String),
    /// A label the label rule does not allow (see [`normalize_label`]).
    #[error("{0}")]
    InvalidLabel(#[from] LabelError),
}

/// Name of the per-iteration page-kind metric; must match workloads-mem common.rs `large_pages_metric`.
const LARGE_PAGES_METRIC: &str = "large_pages";

/// Top-level `devices_json` key holding the persisted effective page kind (see [`Store::effective_page_kind`]).
const PAGE_KIND_KEY: &str = "page_kind";

/// Shared label rule of the SQL scan ([`Store::run_page_kind`]) and the [`Recorder`] accumulator: "large" if every
/// sample is >= 0.5, "normal" if every sample is < 0.5, "mixed {large_workers}/{workers}" if both occur, None if
/// there is no finite sample.
fn page_kind_label(min: Option<f64>, max: Option<f64>, large_workers: i64, workers: i64) -> Option<String> {
    match (min, max) {
        (Some(min), Some(max)) => Some(if min >= 0.5 {
            "large".to_string()
        } else if max < 0.5 {
            "normal".to_string()
        } else {
            format!("mixed {large_workers}/{workers}")
        }),
        _ => None,
    }
}

/// Process-wide memo of scanned page kinds of terminal runs, keyed by run uuid. The GUI opens a new [`Store`] per
/// recompute, so a per-store cache would never hit. A uuid is globally unique and a terminal run's iterations are
/// immutable (no run is ever deleted; bundle import dedupes by uuid), so an entry can never go stale.
static PAGE_KIND_MEMO: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();

/// Mirrors the SQL scan of `run_page_kind` while a run is recorded.
#[derive(Default)]
struct PageKindAcc {
    min: Option<f64>,
    max: Option<f64>,
    workers: BTreeSet<u32>,
    large: BTreeSet<u32>,
}

impl PageKindAcc {
    fn add(&mut self, worker: u32, value: f64) {
        self.workers.insert(worker);
        // A non-finite value is stored as JSON null (SQL NULL): it counts the worker only.
        if value.is_finite() {
            self.min = Some(self.min.map_or(value, |m| m.min(value)));
            self.max = Some(self.max.map_or(value, |m| m.max(value)));
            if value >= 0.5 {
                self.large.insert(worker);
            }
        }
    }

    fn label(&self) -> Option<String> {
        page_kind_label(self.min, self.max, self.large.len() as i64, self.workers.len() as i64)
    }
}

/// Cast u64 to i64 for SQLite; values above `i64::MAX` are clamped to `i64::MAX`.
fn clamp(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

/// Serialize a unit-like enum to its serde string.
fn enum_str<T: Serialize>(v: &T) -> Result<String, StoreError> {
    match serde_json::to_value(v)? {
        serde_json::Value::String(s) => Ok(s),
        other => Ok(other.to_string()),
    }
}

/// Switch to WAL; SQLite skips the busy handler for this lock upgrade, so this is the one bounded retry.
fn enable_wal(conn: &Connection) -> Result<(), StoreError> {
    let start = Instant::now();
    loop {
        match conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get::<_, String>(0)) {
            Ok(mode) => {
                if mode.eq_ignore_ascii_case("wal") {
                    return Ok(());
                }
                return Err(StoreError::Schema(format!("cannot enable WAL journal mode (got {mode})")));
            }
            Err(rusqlite::Error::SqliteFailure(e, _))
                if matches!(e.code, rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
                    && start.elapsed() < std::time::Duration::from_secs(5) =>
            {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// A SQLite-backed run store.
pub struct Store {
    conn: Connection,
    owner: Option<platform::ProcessIdentity>,
    /// Private copy a bundle opened with `open_bundle` reads from; deleted on drop.
    /// Declared AFTER `conn` so the connection closes first. Only held for its Drop (read by tests).
    #[allow(dead_code)]
    scratch: Option<bundle::TempCopy>,
    /// Opened by `open_bundle`: reads only.
    read_only: bool,
}

impl Store {
    /// Open (creating parent directories), enable WAL and foreign keys, and migrate.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| StoreError::Schema(format!("cannot create {}: {e}", parent.display())))?;
        }
        let mut conn = Connection::open(path)?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let mode: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            enable_wal(&conn)?;
        }
        conn.pragma_update(None, "foreign_keys", true)?;
        schema::migrate(&mut conn)?;
        Ok(Self { conn, owner: platform::current_process_identity(), scratch: None, read_only: false })
    }

    /// Open a run bundle (.sbrun) for reading. The user's file is only ever opened for reading (a read-only file opens
    /// too). Its bytes are copied to a private temp file, together with a `<path>-wal` sibling when one exists. The copy
    /// is validated like `read_bundle_info` (format, quick_check, bundle/schema version) and migrated when its schema is
    /// older than the current one. All reads are served from the copy, which is deleted when the Store drops. No WAL
    /// switch, no interrupted-run sweeps.
    pub fn open_bundle(path: &Path) -> Result<Self, StoreError> {
        let copy = bundle::TempCopy::new(path, false)?;
        let mut conn = Connection::open(copy.path())?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.query_row("SELECT COUNT(*) FROM sqlite_master", [], |r| r.get::<_, i64>(0)).map_err(|e| match e {
            rusqlite::Error::SqliteFailure(f, _) if f.code == rusqlite::ErrorCode::NotADatabase => {
                StoreError::Bundle("not a Stressbench bundle".into())
            }
            other => other.into(),
        })?;
        let info = bundle::validate_bundle(&conn)?;
        if info.schema_version < schema::SCHEMA_VERSION {
            schema::migrate(&mut conn)?;
        }
        conn.pragma_update(None, "foreign_keys", true)?;
        Ok(Self { conn, owner: platform::current_process_identity(), scratch: Some(copy), read_only: true })
    }

    /// Open a private in-memory database.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let mut conn = Connection::open_in_memory()?;
        conn.pragma_update(None, "foreign_keys", true)?;
        schema::migrate(&mut conn)?;
        Ok(Self { conn, owner: platform::current_process_identity(), scratch: None, read_only: false })
    }

    /// Override the owner identity written into new runs (tests).
    pub fn set_owner(&mut self, owner: Option<platform::ProcessIdentity>) {
        self.owner = owner;
    }

    /// Create a recorder that consumes one run's events.
    pub fn recorder(&mut self) -> Recorder<'_> {
        self.recorder_with(None)
    }

    /// A recorder whose run row optionally links to a suite step.
    fn recorder_with(&mut self, suite: Option<(SuiteId, u32)>) -> Recorder<'_> {
        Recorder {
            suite,
            owner: self.owner,
            store: self,
            closed: false,
            run_id: None,
            iters: Vec::new(),
            tele: Vec::new(),
            events: Vec::new(),
            rows: 0,
            last_flush: Instant::now(),
            last_t_ns: 0,
            devices: serde_json::Map::new(),
            page_kind: PageKindAcc::default(),
        }
    }

    /// Most recent runs first.
    pub fn list_runs(&self, limit: u32) -> Result<Vec<RunRow>, StoreError> {
        self.list_runs_filtered(&RunFilter { limit, ..RunFilter::default() })
    }

    /// Runs matching `f`, most recent first.
    pub fn list_runs_filtered(&self, f: &RunFilter) -> Result<Vec<RunRow>, StoreError> {
        let mut sql = format!("SELECT {RUN_ROW_COLS} FROM runs WHERE 1=1");
        let mut args: Vec<rusqlite::types::Value> = Vec::new();
        for (col, v) in [("label", &f.label), ("workload_id", &f.workload_id), ("mode", &f.mode)] {
            if let Some(v) = v {
                args.push(v.clone().into());
                sql.push_str(&format!(" AND {col} = ?{}", args.len()));
            }
        }
        if f.finished_only {
            sql.push_str(" AND status IS NOT NULL AND status <> 'interrupted'");
        }
        let statuses: Vec<&String> = f.exclude_statuses.iter().flatten().collect();
        let null_out = f.exclude_statuses.iter().any(Option::is_none);
        let status_list = if statuses.is_empty() {
            String::new()
        } else {
            let marks: Vec<String> = statuses
                .iter()
                .map(|s| {
                    args.push((*s).clone().into());
                    format!("?{}", args.len())
                })
                .collect();
            format!("status NOT IN ({})", marks.join(", "))
        };
        match (statuses.is_empty(), null_out) {
            (true, true) => sql.push_str(" AND status IS NOT NULL"),
            (false, true) => sql.push_str(&format!(" AND status IS NOT NULL AND {status_list}")),
            (false, false) => sql.push_str(&format!(" AND (status IS NULL OR {status_list})")),
            (true, false) => {}
        }
        if !f.exclude_workloads.is_empty() {
            let marks: Vec<String> = f
                .exclude_workloads
                .iter()
                .map(|w| {
                    args.push(w.clone().into());
                    format!("?{}", args.len())
                })
                .collect();
            sql.push_str(&format!(" AND workload_id NOT IN ({})", marks.join(", ")));
        }
        sql.push_str(" ORDER BY id DESC");
        if f.limit > 0 {
            args.push(i64::from(f.limit).into());
            sql.push_str(&format!(" LIMIT ?{}", args.len()));
        }
        let mut st = self.conn.prepare(&sql)?;
        let rows = st.query_map(rusqlite::params_from_iter(args), row_to_run)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Number of runs in the database.
    pub fn count_runs(&self) -> Result<u64, StoreError> {
        let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM runs", [], |r| r.get(0))?;
        Ok(u64::try_from(n).unwrap_or(0))
    }

    /// Distinct workload ids of all runs, sorted.
    pub fn workload_ids(&self) -> Result<Vec<String>, StoreError> {
        let mut st = self.conn.prepare("SELECT DISTINCT workload_id FROM runs ORDER BY 1")?;
        let rows = st.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// The given runs in input order; `NotFound` for the first missing id.
    pub fn get_runs(&self, ids: &[RunId]) -> Result<Vec<RunRow>, StoreError> {
        let mut st = self.conn.prepare(&format!("SELECT {RUN_ROW_COLS} FROM runs WHERE id = ?1"))?;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            out.push(st.query_row(params![id], row_to_run).optional()?.ok_or(StoreError::NotFound(id))?);
        }
        Ok(out)
    }

    /// Sets (`Some`) or clears (`None` or blank) the label of every run in `ids` in one transaction: all or nothing.
    /// `label` goes through [`normalize_label`] first (`InvalidLabel`, nothing written). An unknown id gives
    /// `NotFound(id)` and nothing is written; duplicate ids are fine and empty `ids` is a no-op. The `"label"` key of
    /// each run's `spec_json` follows (a cleared label is stored as `null`, as `RunSpec` serialises `None`); every
    /// other key keeps its value, and a `spec_json` that is not a JSON object is left as is. A store opened with
    /// `open_bundle` refuses. Returns the label written.
    pub fn set_labels(&self, ids: &[RunId], label: Option<&str>) -> Result<Option<String>, StoreError> {
        if self.read_only {
            return Err(StoreError::Bundle("a run bundle opens read-only; import it into a database first".into()));
        }
        let norm = label.map(normalize_label).transpose()?.flatten();
        if ids.is_empty() {
            return Ok(norm);
        }
        let tx = rusqlite::Transaction::new_unchecked(&self.conn, rusqlite::TransactionBehavior::Immediate)?;
        let mut specs: Vec<(RunId, String)> = Vec::new();
        for &id in ids {
            if specs.iter().any(|(i, _)| *i == id) {
                continue;
            }
            let spec: Option<String> =
                tx.query_row("SELECT spec_json FROM runs WHERE id = ?1", params![id], |r| r.get(0)).optional()?;
            specs.push((id, spec.ok_or(StoreError::NotFound(id))?));
        }
        for (id, spec) in specs {
            let spec_json = match serde_json::from_str::<serde_json::Value>(&spec) {
                Ok(serde_json::Value::Object(mut m)) => {
                    m.insert("label".into(), norm.clone().map_or(serde_json::Value::Null, serde_json::Value::String));
                    serde_json::to_string(&serde_json::Value::Object(m))?
                }
                _ => spec,
            };
            tx.execute("UPDATE runs SET label = ?1, spec_json = ?2 WHERE id = ?3", params![norm, spec_json, id])?;
        }
        tx.commit()?;
        Ok(norm)
    }

    /// Parsed summary of a run: `NotFound` if there is no such run, `None` while it is unfinished.
    pub fn summary(&self, id: RunId) -> Result<Option<engine::RunSummary>, StoreError> {
        let found: Option<Option<String>> =
            self.conn.query_row("SELECT summary_json FROM runs WHERE id = ?1", params![id], |r| r.get(0)).optional()?;
        match found {
            None => Err(StoreError::NotFound(id)),
            Some(None) => Ok(None),
            Some(Some(j)) => Ok(Some(serde_json::from_str(&j)?)),
        }
    }

    fn ensure_run(&self, id: RunId) -> Result<(), StoreError> {
        let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM runs WHERE id = ?1", params![id], |r| r.get(0))?;
        if n == 0 { Err(StoreError::NotFound(id)) } else { Ok(()) }
    }

    /// Streams the iterations of a run ordered by (repeat, worker, idx); stops at the first error from `f`.
    pub fn for_each_iteration<E: From<StoreError>>(
        &self,
        id: RunId,
        mut f: impl FnMut(IterationRow) -> Result<(), E>,
    ) -> Result<(), E> {
        self.ensure_run(id)?;
        let mut st = self
            .conn
            .prepare(ITERATION_READ_SQL)
            .map_err(StoreError::from)?;
        let rows = st
            .query_map(params![id], |r| {
                Ok(IterationRow {
                    repeat: r.get(0)?,
                    worker: r.get(1)?,
                    idx: r.get(2)?,
                    t_start_ns: r.get(3)?,
                    duration_ns: r.get(4)?,
                    ops: r.get(5)?,
                    bytes: r.get(6)?,
                    extra_json: r.get(7)?,
                    lp_group: r.get(8)?,
                    lp_number: r.get(9)?,
                })
            })
            .map_err(StoreError::from)?;
        for row in rows {
            f(row.map_err(StoreError::from)?)?;
        }
        Ok(())
    }

    /// Same order and error behaviour as `for_each_iteration`, but reads only the columns the derived scans need.
    pub(crate) fn for_each_iteration_scan<E: From<StoreError>>(
        &self,
        id: RunId,
        mut f: impl FnMut(&ScanIter) -> Result<(), E>,
    ) -> Result<(), E> {
        self.ensure_run(id)?;
        let mut st = self.conn.prepare(ITERATION_SCAN_SQL).map_err(StoreError::from)?;
        let rows = st
            .query_map(params![id], |r| {
                Ok(ScanIter {
                    repeat: r.get(0)?,
                    worker: r.get(1)?,
                    t_start_ns: r.get(2)?,
                    duration_ns: r.get(3)?,
                    ops: r.get(4)?,
                    lp_group: r.get(5)?,
                    lp_number: r.get(6)?,
                })
            })
            .map_err(StoreError::from)?;
        for row in rows {
            f(&row.map_err(StoreError::from)?)?;
        }
        Ok(())
    }

    /// Streams the telemetry of a run ordered by (t_ns, channel); stops at the first error from `f`.
    pub fn for_each_telemetry<E: From<StoreError>>(
        &self,
        id: RunId,
        mut f: impl FnMut(TelemetryRow) -> Result<(), E>,
    ) -> Result<(), E> {
        self.ensure_run(id)?;
        let mut st = self
            .conn
            .prepare(TELEMETRY_READ_SQL)
            .map_err(StoreError::from)?;
        let rows = st
            .query_map(params![id], |r| Ok(TelemetryRow { t_ns: r.get(0)?, channel: r.get(1)?, value: r.get(2)? }))
            .map_err(StoreError::from)?;
        for row in rows {
            f(row.map_err(StoreError::from)?)?;
        }
        Ok(())
    }

    /// All events of a run in insertion order.
    pub fn events(&self, id: RunId) -> Result<Vec<EventRow>, StoreError> {
        self.ensure_run(id)?;
        let mut st = self.conn.prepare("SELECT t_ns, kind, detail_json FROM events WHERE run_id = ?1 ORDER BY rowid")?;
        let rows = st.query_map(params![id], |r| Ok(EventRow { t_ns: r.get(0)?, kind: r.get(1)?, detail_json: r.get(2)? }))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// `(spec_json, resolved_params_json)` of one run; `NotFound` if missing.
    pub(crate) fn run_config(&self, id: RunId) -> Result<(String, String), StoreError> {
        self.conn
            .query_row("SELECT spec_json, resolved_params_json FROM runs WHERE id = ?1", params![id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .optional()?
            .ok_or(StoreError::NotFound(id))
    }

    /// `system_json.cpu.hypervisor` of one run: Some(bool) when recorded, None when system_json is NULL/unparseable or
    /// lacks the field (runs before M4c1b). `NotFound` if the run is missing.
    pub(crate) fn run_hypervisor(&self, id: RunId) -> Result<Option<bool>, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row("SELECT system_json FROM runs WHERE id = ?1", params![id], |r| r.get(0))
            .optional()?
            .ok_or(StoreError::NotFound(id))?;
        Ok(hypervisor_of(json.as_deref()))
    }

    /// `devices_json` of one run (None when NULL); `NotFound` if the run is missing.
    pub(crate) fn run_devices_json(&self, id: RunId) -> Result<Option<String>, StoreError> {
        self.conn
            .query_row("SELECT devices_json FROM runs WHERE id = ?1", params![id], |r| r.get(0))
            .optional()?
            .ok_or(StoreError::NotFound(id))
    }

    /// Effective page kind of a run from its iterations' `large_pages` extra:
    /// Some("large") if every sample is 1, Some("normal") if every sample is 0,
    /// Some("mixed {large_workers}/{workers}") if both occur, None if no iteration carries the metric.
    pub(crate) fn run_page_kind(&self, id: RunId) -> Result<Option<String>, StoreError> {
        let (min, max, workers, large): (Option<f64>, Option<f64>, i64, i64) = self.conn.query_row(
            "SELECT MIN(json_extract(j.value, '$.value')), MAX(json_extract(j.value, '$.value')), \
             COUNT(DISTINCT i.worker), \
             COUNT(DISTINCT CASE WHEN json_extract(j.value, '$.value') >= 0.5 THEN i.worker END) \
             FROM iterations i, json_each(i.extra_json) j \
             WHERE i.run_id = ?1 AND i.extra_json IS NOT NULL AND json_extract(j.value, '$.name') = ?2",
            params![id, LARGE_PAGES_METRIC],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )?;
        Ok(page_kind_label(min, max, large, workers))
    }

    /// Effective page kind of a run: the persisted `devices_json` `page_kind` if present, else the scan of
    /// [`Store::run_page_kind`], memoized process-wide by run uuid for terminal runs (status Some). A running run may
    /// still gain iterations, so it is never memoized. A poisoned memo lock counts as a miss.
    pub(crate) fn effective_page_kind(&self, r: &RunRow) -> Result<Option<String>, StoreError> {
        let persisted = self
            .run_devices_json(r.id)?
            .and_then(|j| serde_json::from_str::<serde_json::Value>(&j).ok())
            .and_then(|v| v.get(PAGE_KIND_KEY).and_then(serde_json::Value::as_str).map(str::to_string));
        if persisted.is_some() {
            return Ok(persisted);
        }
        let memo = PAGE_KIND_MEMO.get_or_init(Default::default);
        if let Some(hit) = memo.lock().ok().and_then(|m| m.get(&r.uuid).cloned()) {
            return Ok(hit);
        }
        let kind = self.run_page_kind(r.id)?;
        if r.status.is_some()
            && let Ok(mut m) = memo.lock()
        {
            m.insert(r.uuid.clone(), kind.clone());
        }
        Ok(kind)
    }

    /// Full detail of one run.
    pub fn get_run(&self, id: RunId) -> Result<RunDetail, StoreError> {
        let found = self
            .conn
            .query_row(
                &format!(
                    concat!(
                        "SELECT {}, system_json, affinity_json, channels_json, devices_json, crash_json, ",
                        "derived_json FROM runs WHERE id = ?1"
                    ),
                    RUN_ROW_COLS
                ),
                params![id],
                |r| {
                    Ok((
                        row_to_run(r)?,
                        r.get::<_, String>(9)?,
                        r.get::<_, String>(10)?,
                        r.get::<_, Option<String>>(7)?,
                        r.get::<_, Option<String>>(12)?,
                        r.get::<_, Option<String>>(13)?,
                        r.get::<_, String>(14)?,
                        r.get::<_, Option<String>>(15)?,
                        r.get::<_, Option<String>>(16)?,
                        r.get::<_, Option<String>>(17)?,
                    ))
                },
            )
            .optional()?;
        let Some((row, spec_json, resolved_params_json, summary_json, system_json, affinity_json, channels_json, devices_json, crash_json, derived_json)) = found else {
            return Err(StoreError::NotFound(id));
        };
        Ok(RunDetail {
            row,
            spec_json,
            resolved_params_json,
            summary_json,
            system_json,
            affinity_json,
            channels_json,
            devices_json,
            crash: crash_json.as_deref().and_then(|j| serde_json::from_str(j).ok()),
            derived_json,
        })
    }

    /// Row counts of one run; O(rows), so call it only where the counts are displayed.
    pub fn run_counts(&self, id: RunId) -> Result<RunCounts, StoreError> {
        let count = |sql: &str| -> Result<i64, StoreError> { Ok(self.conn.query_row(sql, params![id], |r| r.get(0))?) };
        Ok(RunCounts {
            iterations: count("SELECT COUNT(*) FROM iterations WHERE run_id = ?1")?,
            telemetry: count("SELECT COUNT(*) FROM telemetry WHERE run_id = ?1")?,
            events: count("SELECT COUNT(*) FROM events WHERE run_id = ?1")?,
        })
    }
}

/// Columns `row_to_run` reads, in this order (indices 0-11); queries may append more after them.
pub(crate) const RUN_ROW_COLS: &str = concat!(
    "id, uuid, workload_id, mode, label, started_at, status, summary_json, ",
    "workload_version, spec_json, resolved_params_json, ops_unit"
);

fn row_to_run(r: &rusqlite::Row<'_>) -> rusqlite::Result<RunRow> {
    let summary: Option<String> = r.get(7)?;
    let parsed = summary.as_deref().and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
    let errors = parsed.as_ref().and_then(|v| v.get("errors")).and_then(serde_json::Value::as_i64);
    let repeat_ops_per_sec: Vec<f64> = parsed
        .as_ref()
        .and_then(|v| v.get("repeats"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.get("ops_per_sec").and_then(serde_json::Value::as_f64)).collect())
        .unwrap_or_default();
    let ops_per_sec_mean = if repeat_ops_per_sec.is_empty() {
        None
    } else {
        Some(repeat_ops_per_sec.iter().sum::<f64>() / repeat_ops_per_sec.len() as f64)
    };
    let workload_id: String = r.get(2)?;
    let workload_version: String = r.get(8)?;
    let spec_json: Option<String> = r.get(9)?;
    let resolved_params_json: Option<String> = r.get(10)?;
    let score = score::evaluate_json(
        &workload_id,
        &workload_version,
        spec_json.as_deref(),
        resolved_params_json.as_deref(),
        summary.as_deref(),
    );
    let headlines = score::headlines_json(
        &workload_id,
        &workload_version,
        spec_json.as_deref(),
        resolved_params_json.as_deref(),
        summary.as_deref(),
    );
    let ops_per_frame = ops_per_frame_of(&workload_id, resolved_params_json.as_deref());
    Ok(RunRow {
        id: r.get(0)?,
        uuid: r.get(1)?,
        workload_id,
        workload_version,
        mode: r.get(3)?,
        label: r.get(4)?,
        started_at: r.get(5)?,
        status: r.get(6)?,
        ops_per_sec_mean,
        repeat_ops_per_sec,
        errors,
        score,
        headlines,
        ops_unit: r.get(11)?,
        ops_per_frame,
    })
}

/// Ops of one full frame of a scene run from its stored resolved params JSON (`analysis::fps::ops_per_frame`);
/// None for other workloads, missing or unparseable params.
pub(crate) fn ops_per_frame_of(workload_id: &str, resolved_params_json: Option<&str>) -> Option<u64> {
    let params = serde_json::from_str::<serde_json::Value>(resolved_params_json?).ok()?;
    analysis::fps::ops_per_frame(workload_id, &params)
}

/// Filter for [`Store::list_runs_filtered`].
#[derive(Debug, Clone, Default)]
pub struct RunFilter {
    /// Exact label match.
    pub label: Option<String>,
    /// Exact workload id match.
    pub workload_id: Option<String>,
    /// "stress" or "bench".
    pub mode: Option<String>,
    /// Only runs that have a final status (interrupted runs have none).
    pub finished_only: bool,
    /// Maximum rows; 0 = no limit.
    pub limit: u32,
    /// Statuses to leave out; `None` in the list leaves out unfinished runs (no status). A status not listed,
    /// including one this build does not know, is kept.
    pub exclude_statuses: Vec<Option<String>>,
    /// Workload ids to leave out (exact match).
    pub exclude_workloads: Vec<String>,
}

/// One stored iteration.
#[derive(Debug, Clone, Serialize)]
pub struct IterationRow {
    /// Repeat index.
    pub repeat: i64,
    /// Worker index.
    pub worker: i64,
    /// Iteration index within worker and repeat.
    pub idx: i64,
    /// Nanoseconds since run start.
    pub t_start_ns: i64,
    /// Duration of the iteration.
    pub duration_ns: i64,
    /// Operations performed.
    pub ops: i64,
    /// Bytes processed.
    pub bytes: i64,
    /// Serialized extra metrics.
    pub extra_json: Option<String>,
    /// Processor group of the logical processor, if pinned.
    pub lp_group: Option<i64>,
    /// Number of the logical processor, if pinned.
    pub lp_number: Option<i64>,
}

/// One stored telemetry reading.
#[derive(Debug, Clone, Serialize)]
pub struct TelemetryRow {
    /// Nanoseconds since run start.
    pub t_ns: i64,
    /// Channel id.
    pub channel: String,
    /// Reading.
    pub value: f64,
}

/// One stored run event.
#[derive(Debug, Clone, Serialize)]
pub struct EventRow {
    /// Nanoseconds since run start.
    pub t_ns: i64,
    /// Event kind.
    pub kind: String,
    /// Serialized event.
    pub detail_json: String,
}

/// Summary row of a stored run.
#[derive(Debug, Clone)]
pub struct RunRow {
    /// Row id.
    pub id: RunId,
    /// Run uuid.
    pub uuid: String,
    /// Workload id.
    pub workload_id: String,
    /// `Descriptor.version` the run was recorded with.
    pub workload_version: String,
    /// "stress" or "bench".
    pub mode: String,
    /// User label.
    pub label: Option<String>,
    /// RFC3339 start time.
    pub started_at: String,
    /// Final status (None while unfinished).
    pub status: Option<String>,
    /// Mean of repeats[].ops_per_sec, computed in Rust from summary_json.
    pub ops_per_sec_mean: Option<f64>,
    /// repeats[].ops_per_sec from summary_json (empty if unfinished or unparseable).
    pub repeat_ops_per_sec: Vec<f64>,
    /// Total verify errors.
    pub errors: Option<i64>,
    /// Score against the reference system, computed on read (see [`score`]).
    pub score: score::RunScore,
    /// Headline scores of a benchmark run in group order (see [`score::headlines`]); empty for any other workload.
    pub headlines: Vec<score::Headline>,
    /// `Descriptor.ops_unit`, resolved per variant at insert (`Descriptor::ops_unit_for`); None for runs recorded
    /// before schema v10.
    pub ops_unit: Option<String>,
    /// Ops of one full frame of a scene run (`gpu.raster`, `gpu.ray`) from its resolved params
    /// (`analysis::fps::ops_per_frame`), for the derived FPS; None for other workloads or unusable params.
    pub ops_per_frame: Option<u64>,
}

impl RunRow {
    /// Derived wall-clock FPS at `ops_per_sec` (see `analysis::fps`); None unless this is a scene run.
    pub fn fps(&self, ops_per_sec: f64) -> Option<f64> {
        analysis::fps::fps_of(self.ops_per_frame, ops_per_sec)
    }

    /// ops_unit for display: the stored unit, or "ops" when unknown.
    pub fn unit(&self) -> &str {
        self.ops_unit.as_deref().unwrap_or("ops")
    }
}

/// Full detail of a stored run.
#[derive(Debug, Clone)]
pub struct RunDetail {
    /// Summary row.
    pub row: RunRow,
    /// Serialized RunSpec.
    pub spec_json: String,
    /// Serialized resolved params.
    pub resolved_params_json: String,
    /// Serialized RunSummary, if finished.
    pub summary_json: Option<String>,
    /// Serialized SystemInfo captured at run start (None for runs recorded before schema v2).
    pub system_json: Option<String>,
    /// Serialized worker affinity, a JSON array (None for runs recorded before schema v2).
    pub affinity_json: Option<String>,
    /// Serialized telemetry channel descriptors.
    pub channels_json: String,
    /// Devices the run used: {"telemetry": [TelemetryDevice..], "workload": {..}} (None for runs recorded before schema v4).
    pub devices_json: Option<String>,
    /// Why the run was interrupted (None for runs that finished; invalid stored JSON also gives None).
    pub crash: Option<CrashReport>,
    /// Persisted analysis results (see DERIVED_VERSION); None for legacy, interrupted or still-running runs.
    pub derived_json: Option<String>,
}

/// Row counts of one run; O(rows), so call it only where the counts are displayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunCounts {
    /// Stored iteration rows.
    pub iterations: i64,
    /// Stored telemetry rows.
    pub telemetry: i64,
    /// Stored event rows.
    pub events: i64,
}

/// Version of the algorithms behind `runs.derived_json`. Bump it whenever repeat_points' clock extraction or
/// core_map or the per-role throughput or per-role clocks or the thermal analysis or the frame-time analysis change
/// their output: stored results with another version are then ignored, and the reader rescans.
pub(crate) const DERIVED_VERSION: u32 = 6;

/// Analysis results computed once when a run finishes. If this struct (or `RepeatClock`, `ClockStats`, `CoreMap`,
/// `ThermalFit` and their parts) gains f64 fields, extend `derived_is_finite`.
#[derive(Serialize, Deserialize)]
pub(crate) struct Derived {
    pub v: u32,
    /// One entry per `summary.repeats` element, in summary order, exactly as repeat_points computes them.
    pub repeat_clocks: Vec<RepeatClock>,
    /// `Store::core_map` result. None = "no map for this run" (not "not computed").
    pub core_map: Option<CoreMap>,
    /// Per-role throughput of a composite run; None = the run has no roles.
    #[serde(default)]
    pub roles: Option<Vec<RoleThroughput>>,
    /// Per-role clocks of a composite run; None = the run has no roles.
    #[serde(default)]
    pub role_clocks: Option<Vec<RoleClocks>>,
    /// Thermal subjects; None = no subject (at v5 this means "computed, nothing to show").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<Vec<ThermalSubject>>,
    /// Frame-time analysis; None = no histogram (at v6 this means "computed, nothing to show").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_times: Option<FrameTimes>,
}

/// Per-repeat reference clock of one clock-applicable role (cpu.* / gpu.* sub-workload) of a composite run.
/// If this gains f64 fields, extend `derived_is_finite`.
#[derive(Serialize, Deserialize)]
pub(crate) struct RoleClocks {
    /// RoleInfo.role ("cpu" | "gpu").
    pub role: String,
    /// One entry per `summary.repeats` element, in summary order.
    pub repeat_clocks: Vec<RepeatClock>,
}

/// Clock of one repeat. If this gains f64 fields, extend `derived_is_finite`.
#[derive(Serialize, Deserialize)]
pub(crate) struct RepeatClock {
    pub repeat: u32,
    pub clock: Result<ClockStats, NoClockReason>,
}

/// Parse a stored `derived_json`; None for NULL, garbage or another `DERIVED_VERSION`. Never errors.
pub(crate) fn parse_derived(json: Option<&str>) -> Option<Derived> {
    let d: Derived = serde_json::from_str(json?).ok()?;
    (d.v == DERIVED_VERSION).then_some(d)
}

/// True iff every f64 in `d` is finite (serde_json writes a non-finite f64 as null, which would not read back).
/// If `Derived`, `RepeatClock` or any type below them gains f64 fields, this function must be extended.
pub(crate) fn derived_is_finite(d: &Derived) -> bool {
    let stats_ok = |s: &Option<ChannelStats>| s.as_ref().is_none_or(|s| s.mean.is_finite() && s.min.is_finite() && s.max.is_finite());
    let clock_ok = |c: &RepeatClock| match &c.clock {
        Ok(k) => k.mean_mhz.is_finite() && k.min_mhz.is_finite() && k.max_mhz.is_finite(),
        Err(_) => true,
    };
    let clocks_ok = d.repeat_clocks.iter().all(clock_ok)
        && d.role_clocks.as_ref().is_none_or(|rs| rs.iter().all(|r| r.repeat_clocks.iter().all(clock_ok)));
    let map_ok = d.core_map.as_ref().is_none_or(|m| {
        m.cores.iter().all(|q| {
            q.ops_per_sec.is_none_or(f64::is_finite)
                && q.stretch_pct.is_none_or(f64::is_finite)
                && stats_ok(&q.active_clock)
                && stats_ok(&q.req_clock)
                && stats_ok(&q.vid)
                && stats_ok(&q.power)
        })
    });
    let roles_ok = d.roles.as_ref().is_none_or(|rs| rs.iter().all(|r| r.repeats.iter().all(|p| p.ops_per_sec.is_finite())));
    let fit_ok = |f: &analysis::thermal::ThermalFit| {
        let opt = |v: Option<f64>| v.is_none_or(f64::is_finite);
        [
            f.baseline_temp_c,
            f.load_s,
            f.peak_temp_c,
            f.steady_window_s,
            f.steady_temp_c,
            f.rise_c,
        ]
        .iter()
        .all(|v| v.is_finite())
            && opt(f.baseline_power_w)
            && opt(f.steady_power_w)
            && opt(f.slope_c_per_min)
            && opt(f.time_to_steady_s)
            && opt(f.c_per_w)
            && opt(f.ambient_c)
            && opt(f.over_ambient_c)
            && f.cooldown.as_ref().is_none_or(|c| {
                c.window_s.is_finite() && c.end_temp_c.is_finite() && c.recovered_s.is_none_or(f64::is_finite)
            })
    };
    let thermal_ok = d.thermal.as_ref().is_none_or(|ts| ts.iter().all(|t| fit_ok(&t.fit)));
    let stats_finite = |s: &analysis::frametime::FrameTimeStats| {
        [s.min_ms, s.max_ms, s.mean_ms, s.p1_ms, s.p50_ms, s.p95_ms, s.p99_ms, s.avg_fps, s.low_1pct_fps, s.stutter_threshold_ms]
            .iter()
            .all(|v| v.is_finite())
    };
    let frame_times_ok = d.frame_times.as_ref().is_none_or(|f| {
        stats_finite(&f.stats)
            && f.with_first.as_ref().is_none_or(stats_finite)
            && f.first_median_ms.is_none_or(f64::is_finite)
    });
    clocks_ok && map_ok && roles_ok && thermal_ok && frame_times_ok
}

const FLUSH_ROWS: usize = 500;
const FLUSH_INTERVAL: Duration = Duration::from_millis(250);

struct IterRow {
    repeat: u32,
    worker: u32,
    idx: u64,
    t_start_ns: u64,
    duration_ns: u64,
    ops: u64,
    bytes: u64,
    extra_json: Option<String>,
    lp_group: Option<u16>,
    lp_number: Option<u8>,
}

/// Consumes RunEvents in order. Buffers iteration/telemetry/event rows and flushes in one transaction
/// every 500 rows or 250 ms, and always on RepeatFinished/Finished.
pub struct Recorder<'a> {
    store: &'a mut Store,
    owner: Option<platform::ProcessIdentity>,
    /// Suite id and 1-based step for the run row.
    suite: Option<(SuiteId, u32)>,
    /// True once Finished was recorded or the run was finalized (finish/abandon/drop).
    closed: bool,
    run_id: Option<RunId>,
    iters: Vec<IterRow>,
    tele: Vec<(u64, String, f64)>,
    events: Vec<(u64, &'static str, String)>,
    rows: usize,
    last_flush: Instant,
    last_t_ns: u64,
    devices: serde_json::Map<String, serde_json::Value>,
    /// Running page-kind accumulator over the `large_pages` metric of every iteration.
    page_kind: PageKindAcc,
}

impl Recorder<'_> {
    /// Record one event; returns `Some(id)` after `Started`.
    pub fn record(&mut self, ev: &RunEvent) -> Result<Option<RunId>, StoreError> {
        if let RunEvent::Started { run_id, started_at, spec, descriptor, resolved_params, threads, channels, system, affinity, .. } = ev {
            if self.run_id.is_some() {
                return Err(StoreError::Protocol("duplicate Started event".into()));
            }
            let ops_unit = descriptor.ops_unit_for(resolved_params);
            self.store.conn.execute(
                "INSERT INTO runs(uuid, workload_id, workload_version, contract_version, mode, label, threads, spec_json, resolved_params_json, channels_json, started_at, system_json, affinity_json, owner_pid, owner_created, heartbeat_at, suite_id, suite_step, ops_unit)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?11, ?16, ?17, ?18)",
                params![
                    run_id.to_string(),
                    descriptor.id,
                    descriptor.version,
                    descriptor.contract_version,
                    enum_str(&spec.mode)?,
                    spec.label,
                    threads,
                    serde_json::to_string(spec)?,
                    serde_json::to_string(resolved_params)?,
                    serde_json::to_string(channels)?,
                    started_at.to_rfc3339(),
                    serde_json::to_string(system)?,
                    serde_json::to_string(affinity)?,
                    self.owner.map(|o| i64::from(o.pid)),
                    self.owner.map(|o| o.created as i64),
                    self.suite.map(|s| s.0),
                    self.suite.map(|s| i64::from(s.1)),
                    ops_unit,
                ],
            )?;
            let id = self.store.conn.last_insert_rowid();
            self.run_id = Some(id);
            return Ok(Some(id));
        }
        let Some(run_id) = self.run_id else {
            return Err(StoreError::Protocol("event received before Started".into()));
        };
        let mut force = false;
        match ev {
            RunEvent::Started { .. } => {}
            RunEvent::Iteration(it) => {
                for m in it.extra.iter().filter(|m| m.name == LARGE_PAGES_METRIC) {
                    self.page_kind.add(it.worker, m.value);
                }
                self.iters.push(IterRow {
                    repeat: it.repeat,
                    worker: it.worker,
                    idx: it.index,
                    t_start_ns: it.t_start_ns,
                    duration_ns: it.duration_ns,
                    ops: it.ops,
                    bytes: it.bytes,
                    extra_json: if it.extra.is_empty() { None } else { Some(serde_json::to_string(&it.extra)?) },
                    lp_group: it.lp.map(|l| l.group),
                    lp_number: it.lp.map(|l| l.number),
                });
                self.rows += 1;
                self.last_t_ns = self.last_t_ns.max(it.t_start_ns.saturating_add(it.duration_ns));
            }
            RunEvent::Telemetry { t_ns, readings } => {
                self.last_t_ns = self.last_t_ns.max(*t_ns);
                for r in readings {
                    self.tele.push((*t_ns, r.channel.clone(), r.value));
                }
                self.rows += readings.len();
            }
            RunEvent::TelemetryDevices { devices, .. } => {
                self.devices.insert("telemetry".into(), serde_json::to_value(devices)?);
                self.write_devices(run_id)?;
            }
            RunEvent::WorkloadInfo { info, .. } => {
                // Only the first worker's description is kept.
                if !self.devices.contains_key("workload") {
                    self.devices.insert("workload".into(), info.clone());
                    self.write_devices(run_id)?;
                }
            }
            RunEvent::VerifyFailed { t_ns, .. } => self.push_event(*t_ns, "verify_failed", ev)?,
            RunEvent::WorkloadError { t_ns, .. } => self.push_event(*t_ns, "workload_error", ev)?,
            RunEvent::HardwareError { t_ns, .. } => self.push_event(*t_ns, "hardware_error", ev)?,
            RunEvent::AbortLimit { t_ns, .. } => self.push_event(*t_ns, "abort_limit", ev)?,
            RunEvent::SoakPhase { t_ns, .. } => {
                self.push_event(*t_ns, "soak_phase", ev)?;
                force = true;
            }
            RunEvent::RepeatStarted { t_ns, .. } => {
                // Flush now: shrinks the window in which a crash loses the marker (and the previous repeat's tail).
                self.push_event(*t_ns, "repeat_started", ev)?;
                force = true;
            }
            RunEvent::RepeatFinished(_) => {
                self.push_event(self.last_t_ns, "repeat_finished", ev)?;
                force = true;
            }
            RunEvent::Finished(summary) => {
                self.flush()?;
                // Persisted atomically with the status; a run with no samples keeps devices_json untouched.
                let kind = self.page_kind.label();
                if let Some(k) = &kind {
                    self.devices.insert(PAGE_KIND_KEY.into(), serde_json::Value::String(k.clone()));
                }
                self.store.conn.execute(
                    "UPDATE runs SET finished_at = ?1, status = ?2, summary_json = ?3, crash_json = NULL, \
                     devices_json = CASE WHEN ?5 IS NULL THEN devices_json \
                     ELSE json_set(COALESCE(devices_json, '{}'), '$.page_kind', ?5) END WHERE id = ?4",
                    params![
                        chrono::Utc::now().to_rfc3339(),
                        enum_str(&summary.status)?,
                        serde_json::to_string(summary)?,
                        run_id,
                        kind
                    ],
                )?;
                // The run is already durably finished: a persist failure is swallowed on purpose and leaves
                // `derived_json` NULL, so readers fall back to the scan.
                let _ = self.persist_derived(run_id);
                self.closed = true;
                return Ok(None);
            }
        }
        if force || self.rows >= FLUSH_ROWS || self.last_flush.elapsed() >= FLUSH_INTERVAL {
            self.flush()?;
        }
        Ok(None)
    }

    /// Compute the repeat clocks and the core map once and store them in `runs.derived_json`.
    fn persist_derived(&mut self, run_id: RunId) -> Result<(), StoreError> {
        let detail = self.store.get_run(run_id)?;
        let summary = self.store.summary(run_id)?;
        let DerivedScan { repeat_clocks, core_map, role_clocks } =
            self.store.scan_derived(run_id, &detail, summary.as_ref(), true)?;
        let roles = match &summary {
            Some(s) => self.store.scan_role_throughput(run_id, &detail, s)?,
            None => None,
        };
        let thermal = match &summary {
            Some(s) => self.store.scan_thermal(run_id, &detail, s)?,
            None => None,
        };
        let frame_times = self.store.scan_frame_times(run_id, &detail)?;
        let d = Derived { v: DERIVED_VERSION, repeat_clocks, core_map, roles, role_clocks, thermal, frame_times };
        if !derived_is_finite(&d) {
            return Ok(());
        }
        self.store.conn.execute(
            "UPDATE runs SET derived_json = ?1 WHERE id = ?2",
            params![serde_json::to_string(&d)?, run_id],
        )?;
        Ok(())
    }

    fn write_devices(&mut self, run_id: RunId) -> Result<(), StoreError> {
        self.store.conn.execute(
            "UPDATE runs SET devices_json = ?1 WHERE id = ?2",
            params![serde_json::to_string(&self.devices)?, run_id],
        )?;
        Ok(())
    }

    fn push_event(&mut self, t_ns: u64, kind: &'static str, ev: &RunEvent) -> Result<(), StoreError> {
        self.last_t_ns = self.last_t_ns.max(t_ns);
        self.events.push((t_ns, kind, serde_json::to_string(ev)?));
        self.rows += 1;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), StoreError> {
        self.last_flush = Instant::now();
        let Some(run_id) = self.run_id else { return Ok(()) };
        if self.rows == 0 {
            return Ok(());
        }
        let tx = self.store.conn.transaction()?;
        {
            let mut ins = tx.prepare_cached(
                "INSERT INTO iterations(run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, lp_group, lp_number) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            )?;
            for r in &self.iters {
                ins.execute(params![run_id, r.repeat, r.worker, clamp(r.idx), clamp(r.t_start_ns), clamp(r.duration_ns), clamp(r.ops), clamp(r.bytes), r.extra_json, r.lp_group, r.lp_number])?;
            }
            let mut ins = tx.prepare_cached("INSERT INTO telemetry(run_id, t_ns, channel, value) VALUES (?1,?2,?3,?4)")?;
            for (t, c, v) in &self.tele {
                ins.execute(params![run_id, clamp(*t), c, v])?;
            }
            let mut ins = tx.prepare_cached("INSERT INTO events(run_id, t_ns, kind, detail_json) VALUES (?1,?2,?3,?4)")?;
            for (t, k, d) in &self.events {
                ins.execute(params![run_id, clamp(*t), k, d])?;
            }
        }
        tx.execute("UPDATE runs SET heartbeat_at = ?1 WHERE id = ?2", params![chrono::Utc::now().to_rfc3339(), run_id])?;
        tx.commit()?;
        self.iters.clear();
        self.tele.clear();
        self.events.clear();
        self.rows = 0;
        Ok(())
    }

    /// Mark the run interrupted unless it already has a status; no-op without a stored run or once closed.
    fn mark_interrupted(&mut self, cause: InterruptCause, detail: Option<String>) -> Result<(), StoreError> {
        let Some(run_id) = self.run_id else { return Ok(()) };
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        crash::mark_row(&self.store.conn, run_id, cause, detail).map(|_| ())
    }

    /// Flush any buffered rows; a run that was Started but never Finished is marked interrupted
    /// (cause `RecorderClosed`).
    pub fn finish(mut self) -> Result<(), StoreError> {
        let r = self.flush();
        let m = self.mark_interrupted(InterruptCause::RecorderClosed, None);
        r.and(m)
    }

    /// Best-effort: flush, then mark the run interrupted with cause `StorageError` and `reason` as detail.
    pub fn abandon(mut self, reason: &str) {
        let _ = self.flush();
        let _ = self.mark_interrupted(InterruptCause::StorageError, Some(reason.to_string()));
    }
}

impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        if self.closed || self.run_id.is_none() {
            return;
        }
        let _ = self.flush();
        if std::thread::panicking() {
            let _ = self.mark_interrupted(InterruptCause::Panic, engine::panic_log::last_panic());
        } else {
            let _ = self.mark_interrupted(InterruptCause::RecorderDropped, None);
        }
    }
}

/// Pure parser used by `run_hypervisor`: None for None/invalid JSON/`schema` missing or 0 (a default, never-collected
/// SystemInfo)/missing or non-bool `cpu.hypervisor`; else Some(value). Deliberately not a `SystemInfo` deserialize:
/// `serde(default)` would turn a missing field into false, and old runs must stay unknown.
fn hypervisor_of(system_json: Option<&str>) -> Option<bool> {
    let v = serde_json::from_str::<serde_json::Value>(system_json?).ok()?;
    match v.get("schema").and_then(serde_json::Value::as_u64) {
        Some(n) if n > 0 => {}
        _ => return None,
    }
    v.pointer("/cpu/hypervisor").and_then(serde_json::Value::as_bool)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::{IterationRecord, LogicalProcessor, RunSpec};
    use workload_api::{Descriptor, Mode, Requirements, WorkloadClass};

    fn plan(store: &Store, sql: &str, two_params: bool) -> Vec<String> {
        let mut st = store.conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
        let map = |r: &rusqlite::Row<'_>| r.get::<_, String>(3);
        let rows = if two_params { st.query_map(params![1, "x"], map) } else { st.query_map(params![1], map) };
        rows.unwrap().map(Result::unwrap).collect()
    }

    #[test]
    fn read_queries_use_intended_indexes() {
        let store = Store::open_in_memory().unwrap();
        let tel = plan(&store, TELEMETRY_READ_SQL, false);
        let it = plan(&store, ITERATION_READ_SQL, false);
        let link = plan(&store, link_health::LINK_MAX_SQL, true);
        let lean = plan(&store, ITERATION_SCAN_SQL, false);
        println!("telemetry plan: {tel:?}\niteration plan: {it:?}\nlean plan: {lean:?}\nlink plan: {link:?}");
        assert!(tel.iter().any(|l| l.contains("telemetry_by_time")), "{tel:?}");
        assert!(!tel.iter().any(|l| l.contains("USE TEMP B-TREE FOR ORDER BY")), "{tel:?}");
        assert!(it.iter().any(|l| l.contains("iterations_by_run")), "{it:?}");
        assert!(!it.iter().any(|l| l.contains("TEMP B-TREE")), "{it:?}");
        assert!(lean.iter().any(|l| l.contains("COVERING INDEX iterations_by_run")), "{lean:?}");
        assert!(!lean.iter().any(|l| l.contains("TEMP B-TREE")), "{lean:?}");
        assert!(link.iter().any(|l| l.contains("telemetry_by_run")), "{link:?}");
    }

    #[test]
    fn derived_is_finite_rejects_non_finite_floats() {
        let clock = |mean_mhz: f64| RepeatClock {
            repeat: 0,
            clock: Ok(ClockStats { mean_mhz, min_mhz: 1.0, max_mhz: 2.0, samples: 3 }),
        };
        let derived = |c: RepeatClock| Derived {
            v: DERIVED_VERSION,
            repeat_clocks: vec![c],
            core_map: None,
            roles: None,
            role_clocks: None,
            thermal: None,
            frame_times: None,
        };
        assert!(derived_is_finite(&derived(clock(1.5))));
        assert!(!derived_is_finite(&derived(clock(f64::NAN))));
        assert!(!derived_is_finite(&derived(clock(f64::INFINITY))));
        let no_clock = RepeatClock { repeat: 1, clock: Err(NoClockReason::Unpinned) };
        assert!(derived_is_finite(&derived(no_clock)));
    }

    #[test]
    fn hypervisor_of_parses_only_real_blobs() {
        assert_eq!(hypervisor_of(Some(r#"{"schema":1,"cpu":{"hypervisor":true}}"#)), Some(true));
        assert_eq!(hypervisor_of(Some(r#"{"schema":1,"cpu":{"hypervisor":false}}"#)), Some(false));
        assert_eq!(hypervisor_of(Some(r#"{"schema":1,"cpu":{}}"#)), None);
        assert_eq!(hypervisor_of(Some(r#"{"schema":1,"cpu":{"hypervisor":"yes"}}"#)), None);
        assert_eq!(hypervisor_of(Some(r#"{"schema":0,"cpu":{"hypervisor":true}}"#)), None);
        assert_eq!(hypervisor_of(Some(r#"{"cpu":{"hypervisor":true}}"#)), None);
        assert_eq!(hypervisor_of(None), None);
        assert_eq!(hypervisor_of(Some("not json")), None);
        let mut s = engine::SystemInfo { schema: 1, ..engine::SystemInfo::default() };
        s.cpu.hypervisor = true;
        assert_eq!(hypervisor_of(Some(&serde_json::to_string(&s).unwrap())), Some(true));
    }

    #[test]
    fn run_hypervisor_missing_run_is_not_found() {
        let store = Store::open_in_memory().unwrap();
        assert!(matches!(store.run_hypervisor(42), Err(StoreError::NotFound(42))));
    }

    fn iter(index: u64, lp: Option<LogicalProcessor>) -> RunEvent {
        RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker: 0,
            index,
            t_start_ns: index,
            duration_ns: 1,
            ops: 1,
            bytes: 0,
            extra: Vec::new(),
            lp,
        })
    }

    #[test]
    fn iteration_lp_is_stored() {
        let mut store = Store::open_in_memory().unwrap();
        let mut rec = store.recorder();
        let descriptor = Descriptor {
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
        };
        rec.record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("t.x", Mode::Stress),
            descriptor,
            resolved_params: serde_json::json!({}),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .unwrap();
        rec.record(&iter(
            0,
            Some(LogicalProcessor {
                group: 0,
                number: 3,
            }),
        ))
        .unwrap();
        rec.record(&iter(1, None)).unwrap();
        rec.finish().unwrap();
        let mut st = store
            .conn
            .prepare("SELECT lp_group, lp_number FROM iterations ORDER BY idx")
            .unwrap();
        let rows: Vec<(Option<i64>, Option<i64>)> = st
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(rows, vec![(Some(0), Some(3)), (None, None)]);
    }

    #[test]
    fn ops_per_frame_of_reads_scene_params_only() {
        let p = Some(r#"{"width":100,"height":10}"#);
        assert_eq!(ops_per_frame_of("gpu.raster", p), Some(1000));
        assert_eq!(ops_per_frame_of("gpu.ray", Some(r#"{"width":100,"height":10,"rays":2}"#)), Some(2000));
        assert_eq!(ops_per_frame_of("cpu.heat", p), None);
        assert_eq!(ops_per_frame_of("gpu.raster", None), None);
        assert_eq!(ops_per_frame_of("gpu.raster", Some("not json")), None);
        assert_eq!(ops_per_frame_of("gpu.raster", Some(r#"{"width":100}"#)), None);
    }

    #[test]
    fn listed_runs_carry_ops_per_frame_for_scene_runs_only() {
        let mut store = Store::open_in_memory().unwrap();
        for id in ["gpu.raster", "cpu.heat"] {
            let mut rec = store.recorder();
            let mut descriptor = pk_descriptor();
            descriptor.id = id.into();
            rec.record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec: RunSpec::new(id, Mode::Bench),
                descriptor,
                resolved_params: serde_json::json!({"width": 100, "height": 10}),
                threads: 1,
                channels: Vec::new(),
                system: engine::SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap();
            rec.finish().unwrap();
        }
        let rows = store.list_runs(0).unwrap();
        assert_eq!(rows.len(), 2);
        for r in &rows {
            let want = (r.workload_id == "gpu.raster").then_some(1000);
            assert_eq!(r.ops_per_frame, want, "{}", r.workload_id);
            assert_eq!(r.fps(2.0e6), want.map(|_| 2000.0), "{}", r.workload_id);
        }
    }

    fn pk_descriptor() -> Descriptor {
        Descriptor {
            id: "t.pk".into(),
            version: "1".into(),
            class: WorkloadClass::Memory,
            name: "pk".into(),
            description: "pk".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "op".into(),
            requirements: Requirements::default(),
            contract_version: 1,
        }
    }

    fn pk_started() -> RunEvent {
        RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("t.pk", Mode::Bench),
            descriptor: pk_descriptor(),
            resolved_params: serde_json::json!({"pages": "auto"}),
            threads: 2,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        }
    }

    /// Iteration of `worker` carrying a `large_pages` sample (any f64, NaN included).
    fn pk_iter(worker: u32, index: u64, large: f64) -> RunEvent {
        RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker,
            index,
            t_start_ns: index,
            duration_ns: 1,
            ops: 1,
            bytes: 0,
            extra: vec![
                workload_api::Metric { name: "other".into(), unit: "x".into(), value: 7.0 },
                workload_api::Metric { name: LARGE_PAGES_METRIC.into(), unit: "bool".into(), value: large },
            ],
            lp: None,
        })
    }

    fn pk_finished() -> RunEvent {
        RunEvent::Finished(engine::RunSummary {
            status: engine::RunStatus::Completed,
            wall_ns: 1,
            iterations: 1,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        })
    }

    fn persisted_kind(store: &Store, id: RunId) -> Option<String> {
        let j = store.get_run(id).unwrap().devices_json?;
        let v: serde_json::Value = serde_json::from_str(&j).unwrap();
        v.get(PAGE_KIND_KEY).map(|k| k.as_str().expect("page_kind is a JSON string").to_string())
    }

    #[test]
    fn persisted_page_kind_equals_the_scan() {
        let nan = f64::NAN;
        // (worker, large_pages value) samples per fixture.
        let fixtures: Vec<Vec<(u32, f64)>> = vec![
            vec![(0, 1.0), (1, 1.0)],
            vec![(0, 0.0), (1, 0.0)],
            vec![(0, 1.0), (1, 0.0)],
            vec![(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.0), (0, 1.0)],
            vec![(0, 1.0), (1, nan)],
            vec![(0, 0.0), (1, nan), (1, nan)],
            vec![(0, nan), (1, nan)],
            vec![(0, 0.5), (1, 0.49)],
            vec![(0, 1.0), (0, 0.0)],
            vec![],
        ];
        for (n, fx) in fixtures.iter().enumerate() {
            let mut store = Store::open_in_memory().unwrap();
            let mut rec = store.recorder();
            let id = rec.record(&pk_started()).unwrap().unwrap();
            for (i, (w, v)) in fx.iter().enumerate() {
                rec.record(&pk_iter(*w, i as u64, *v)).unwrap();
            }
            rec.record(&pk_finished()).unwrap();
            rec.finish().unwrap();
            let scan = store.run_page_kind(id).unwrap();
            assert_eq!(persisted_kind(&store, id), scan, "fixture {n}: {fx:?}");
            let row = store.get_run(id).unwrap().row;
            assert_eq!(store.effective_page_kind(&row).unwrap(), scan, "fixture {n}");
        }
    }

    #[test]
    fn interrupted_run_falls_back_to_the_scan() {
        let mut store = Store::open_in_memory().unwrap();
        let mut rec = store.recorder();
        let id = rec.record(&pk_started()).unwrap().unwrap();
        rec.record(&pk_iter(0, 0, 1.0)).unwrap();
        rec.record(&pk_iter(1, 1, 0.0)).unwrap();
        rec.finish().unwrap(); // no Finished: interrupted
        let row = store.get_run(id).unwrap().row;
        assert_eq!(row.status.as_deref(), Some("interrupted"));
        assert_eq!(persisted_kind(&store, id), None);
        assert_eq!(store.effective_page_kind(&row).unwrap().as_deref(), Some("mixed 1/2"));
    }

    #[test]
    fn running_run_is_not_memoized() {
        let path = std::env::temp_dir().join(format!("stressbench-pk-running-{}.db", uuid::Uuid::new_v4()));
        let mut store = Store::open(&path).unwrap();
        let mut rec = store.recorder();
        let id = rec.record(&pk_started()).unwrap().unwrap();
        rec.record(&pk_iter(0, 0, 1.0)).unwrap();
        rec.record(&RunEvent::RepeatFinished(engine::RepeatSummary {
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
        }))
        .unwrap(); // forces a flush
        // A second connection sees the still-running run.
        let reader = Store::open(&path).unwrap();
        let row = reader.get_run(id).unwrap().row;
        assert!(row.status.is_none());
        assert_eq!(reader.effective_page_kind(&row).unwrap().as_deref(), Some("large"));
        assert!(!PAGE_KIND_MEMO.get().is_some_and(|m| m.lock().unwrap().contains_key(&row.uuid)));
        drop(reader);
        drop(rec);
        drop(store);
        for ext in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{ext}", path.display()));
        }
    }

    #[test]
    fn open_bundle_reads_a_private_copy_that_goes_away_with_the_store() {
        let dir = std::env::temp_dir();
        let bundle = dir.join(format!("stressbench-scratch-test-{}.{BUNDLE_EXTENSION}", uuid::Uuid::new_v4()));
        let mut a = Store::open_in_memory().unwrap();
        let mut rec = a.recorder();
        let id = rec.record(&pk_started()).unwrap().unwrap();
        rec.record(&pk_finished()).unwrap();
        rec.finish().unwrap();
        a.export_bundle(&[id], &bundle, BundleOptions::default()).unwrap();
        let store = Store::open_bundle(&bundle).unwrap();
        assert_eq!(store.list_runs(10).unwrap().len(), 1);
        let copy = store.scratch.as_ref().unwrap().path().to_owned();
        assert!(copy.exists());
        assert_ne!(copy, bundle);
        drop(store);
        for ext in ["", "-wal", "-shm", "-journal"] {
            let mut p = copy.clone().into_os_string();
            p.push(ext);
            assert!(!std::path::Path::new(&p).exists(), "{} left behind", std::path::Path::new(&p).display());
        }
        assert!(bundle.exists());
        let _ = std::fs::remove_file(&bundle);
    }
}
