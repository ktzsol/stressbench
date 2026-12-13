//! Portable run bundles: a single-file SQLite database (`.sbrun`) with the normal store schema plus a `bundle_meta`
//! table. Export copies runs (redacted by default) into a fresh file; import validates the untrusted file and copies
//! its runs into the local store in one transaction.
use crate::schema::{self, SCHEMA_VERSION};
use crate::{RunId, Store, StoreError};
use rusqlite::{Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior, params};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// `bundle_meta.format` of every bundle.
pub const BUNDLE_FORMAT: &str = "stressbench-bundle";
/// Bundle layout version written by this build.
pub const BUNDLE_VERSION: i64 = 1;
/// File extension of a bundle (without the dot).
pub const BUNDLE_EXTENSION: &str = "sbrun";
/// Replacement for redacted values.
pub const REDACTED: &str = "<redacted>";

const PROFILE_TOKEN: &str = "%USERPROFILE%";

/// Export options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleOptions {
    /// Strip storage directories, the PawnIO library path and user-profile path prefixes.
    pub redact: bool,
}

impl Default for BundleOptions {
    fn default() -> Self {
        Self { redact: true }
    }
}

/// One run listed in a bundle.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BundleRun {
    /// Id inside the bundle (the id in the exporting store).
    pub id: RunId,
    /// Run uuid.
    pub uuid: String,
    /// Workload id.
    pub workload_id: String,
    /// "stress" or "bench".
    pub mode: String,
    /// User label.
    pub label: Option<String>,
    /// RFC3339 start time.
    pub started_at: String,
    /// Final status (None while unfinished).
    pub status: Option<String>,
}

/// What a bundle holds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BundleInfo {
    /// Bundle layout version.
    pub bundle_version: i64,
    /// `PRAGMA user_version` of the bundle file.
    pub schema_version: i64,
    /// RFC3339 time of the export.
    pub created_at: String,
    /// Version of the store crate that wrote the bundle.
    pub app_version: String,
    /// Whether the export redacted paths.
    pub redacted: bool,
    /// Runs ordered by bundle id.
    pub runs: Vec<BundleRun>,
}

/// Result of [`Store::import_bundle`].
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ImportOutcome {
    /// (uuid, new local id) in bundle id order.
    pub imported: Vec<(String, RunId)>,
    /// Uuids already in the store.
    pub skipped_existing: Vec<String>,
    /// Uuids with no final status in the bundle.
    pub skipped_unfinished: Vec<String>,
}

fn bundle_err(msg: impl Into<String>) -> StoreError {
    StoreError::Bundle(msg.into())
}

fn corrupt(msg: impl std::fmt::Display) -> StoreError {
    StoreError::Bundle(format!("corrupt bundle: {msg}"))
}

/// Type mismatches while reading an untrusted file mean a corrupt bundle; other errors pass through.
fn corrupt_on_conversion(e: StoreError, ctx: &str) -> StoreError {
    match e {
        StoreError::Sqlite(
            rusqlite::Error::InvalidColumnType(..)
            | rusqlite::Error::FromSqlConversionFailure(..)
            | rusqlite::Error::IntegralValueOutOfRange(..),
        ) => corrupt(format!("{ctx}: {e}")),
        other => other,
    }
}

fn utf8_path(path: &Path) -> Result<&str, StoreError> {
    path.to_str().ok_or_else(|| bundle_err(format!("path {} is not valid UTF-8", path.display())))
}

/// `%LOCALAPPDATA%\Stressbench\bundles`, else `./bundles`.
pub fn default_bundles_dir() -> PathBuf {
    match std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        Some(base) => PathBuf::from(base).join("Stressbench").join("bundles"),
        None => PathBuf::from("bundles"),
    }
}

/// First non-existing `dir/stem.sbrun`, `dir/stem-2.sbrun`, ... `stem-1000`; creates `dir`.
pub fn unique_bundle_path(dir: &Path, stem: &str) -> Result<PathBuf, StoreError> {
    std::fs::create_dir_all(dir).map_err(|e| bundle_err(format!("cannot create {}: {e}", dir.display())))?;
    for n in 1..=1000 {
        let name = if n == 1 { format!("{stem}.{BUNDLE_EXTENSION}") } else { format!("{stem}-{n}.{BUNDLE_EXTENSION}") };
        let path = dir.join(name);
        if !path.exists() {
            return Ok(path);
        }
    }
    Err(bundle_err(format!("no free bundle file name for {stem} in {}", dir.display())))
}

// ---------------------------------------------------------------------------------------------------------------
// Redaction

/// ASCII case-insensitive replace of every occurrence of `needle`.
fn replace_ci(text: &str, needle: &str, repl: &str) -> String {
    let (t, n) = (text.as_bytes(), needle.as_bytes());
    if n.is_empty() || t.len() < n.len() {
        return text.to_string();
    }
    let mut out = Vec::with_capacity(t.len());
    let mut i = 0;
    while i < t.len() {
        if i + n.len() <= t.len() && t[i..i + n.len()].eq_ignore_ascii_case(n) {
            out.extend_from_slice(repl.as_bytes());
            i += n.len();
        } else {
            out.push(t[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// Length of the `:\\Users\\` / `:\Users\` / `:/Users/` separator at the start of `rest`, if present.
fn users_separator(rest: &[u8]) -> Option<usize> {
    let pats: [&[u8]; 3] = [br":\\Users\\", br":\Users\", b":/Users/"];
    pats.iter().find(|p| rest.len() >= p.len() && rest[..p.len()].eq_ignore_ascii_case(p)).map(|p| p.len())
}

/// Replace `<drive>:\Users\<name>` (in the three spellings) with the profile token.
fn scrub_users_paths(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_alphabetic()
            && let Some(sep) = users_separator(&b[i + 1..])
        {
            let name_start = i + 1 + sep;
            let mut j = name_start;
            while j < b.len() && !matches!(b[j], b'\\' | b'/' | b'"') {
                j += 1;
            }
            if j > name_start {
                out.extend_from_slice(PROFILE_TOKEN.as_bytes());
                i = j;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// Replace user-profile path prefixes in `text` with "%USERPROFILE%": first the given profile directory (JSON-escaped
/// and raw form, ASCII case-insensitive), then any `<drive>:\Users\<name>` prefix. JSON text stays valid JSON.
pub fn scrub_profile_paths(text: &str, profile: Option<&str>) -> String {
    let mut s = text.to_string();
    if let Some(p) = profile.filter(|p| !p.is_empty()) {
        s = replace_ci(&s, &p.replace('\\', "\\\\"), PROFILE_TOKEN);
        s = replace_ci(&s, p, PROFILE_TOKEN);
    }
    scrub_users_paths(&s)
}

/// Apply `f` to the parsed JSON; re-serialise only when it changed something. Unparseable text is kept.
fn rewrite_json(text: &str, f: impl FnOnce(&mut Value) -> bool) -> String {
    let Ok(mut v) = serde_json::from_str::<Value>(text) else { return text.to_string() };
    if f(&mut v) { serde_json::to_string(&v).unwrap_or_else(|_| text.to_string()) } else { text.to_string() }
}

/// Replace the value of every object key named "dir" (non-empty string) with [`REDACTED`].
fn redact_dirs(v: &mut Value) -> bool {
    let mut changed = false;
    match v {
        Value::Object(m) => {
            for (k, val) in m.iter_mut() {
                match val {
                    Value::String(s) if k == "dir" => {
                        if !s.is_empty() && s != REDACTED {
                            *s = REDACTED.to_string();
                            changed = true;
                        }
                    }
                    _ => changed |= redact_dirs(val),
                }
            }
        }
        Value::Array(a) => {
            for val in a.iter_mut() {
                changed |= redact_dirs(val);
            }
        }
        _ => {}
    }
    changed
}

/// Replace `/pawnio/lib_path` with [`REDACTED`] when it is a string.
fn redact_lib_path(v: &mut Value) -> bool {
    match v.pointer_mut("/pawnio/lib_path") {
        Some(Value::String(s)) if s != REDACTED => {
            *s = REDACTED.to_string();
            true
        }
        _ => false,
    }
}

/// Mark a crash report's post-mortem as done so this machine never searches its own event log for a foreign run.
fn neutralise_crash(crash_json: Option<String>) -> Option<String> {
    let text = crash_json?;
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(mut m)) => {
            if m.get("post_mortem_checked") == Some(&Value::Bool(true)) {
                return Some(text);
            }
            m.insert("post_mortem_checked".to_string(), Value::Bool(true));
            Some(serde_json::to_string(&Value::Object(m)).unwrap_or(text))
        }
        _ => Some(text),
    }
}

fn redact_run(r: &mut RunRec, profile: Option<&str>) {
    let scrub = |s: &str| scrub_profile_paths(s, profile);
    r.spec_json = scrub(&rewrite_json(&r.spec_json, redact_dirs));
    r.resolved_params_json = scrub(&rewrite_json(&r.resolved_params_json, redact_dirs));
    r.channels_json = scrub(&r.channels_json);
    r.summary_json = r.summary_json.as_deref().map(scrub);
    r.system_json = r.system_json.as_deref().map(|s| scrub(&rewrite_json(s, redact_lib_path)));
    r.affinity_json = r.affinity_json.as_deref().map(scrub);
    r.devices_json = r.devices_json.as_deref().map(|s| scrub(&rewrite_json(s, redact_dirs)));
    r.crash_json = r.crash_json.as_deref().map(scrub);
}

// ---------------------------------------------------------------------------------------------------------------
// Row copies

/// One `runs` row without its id.
struct RunRec {
    uuid: String,
    workload_id: String,
    workload_version: String,
    contract_version: i64,
    mode: String,
    label: Option<String>,
    threads: i64,
    spec_json: String,
    resolved_params_json: String,
    channels_json: String,
    started_at: String,
    finished_at: Option<String>,
    status: Option<String>,
    summary_json: Option<String>,
    system_json: Option<String>,
    affinity_json: Option<String>,
    devices_json: Option<String>,
    owner_pid: Option<i64>,
    owner_created: Option<i64>,
    heartbeat_at: Option<String>,
    crash_json: Option<String>,
    derived_json: Option<String>,
    ops_unit: Option<String>,
}

const RUN_COLS: &str = "uuid, workload_id, workload_version, contract_version, mode, label, threads, spec_json, \
     resolved_params_json, channels_json, started_at, finished_at, status, summary_json, system_json, affinity_json, \
     devices_json, owner_pid, owner_created, heartbeat_at, crash_json, derived_json, ops_unit";

fn read_run(conn: &Connection, schema: &str, id: RunId) -> Result<Option<RunRec>, StoreError> {
    let sql = format!("SELECT {RUN_COLS} FROM {schema}.runs WHERE id = ?1");
    Ok(conn
        .query_row(&sql, params![id], |r| {
            Ok(RunRec {
                uuid: r.get(0)?,
                workload_id: r.get(1)?,
                workload_version: r.get(2)?,
                contract_version: r.get(3)?,
                mode: r.get(4)?,
                label: r.get(5)?,
                threads: r.get(6)?,
                spec_json: r.get(7)?,
                resolved_params_json: r.get(8)?,
                channels_json: r.get(9)?,
                started_at: r.get(10)?,
                finished_at: r.get(11)?,
                status: r.get(12)?,
                summary_json: r.get(13)?,
                system_json: r.get(14)?,
                affinity_json: r.get(15)?,
                devices_json: r.get(16)?,
                owner_pid: r.get(17)?,
                owner_created: r.get(18)?,
                heartbeat_at: r.get(19)?,
                crash_json: r.get(20)?,
                derived_json: r.get(21)?,
                ops_unit: r.get(22)?,
            })
        })
        .optional()?)
}

/// Insert a run; `id` None lets SQLite assign one. Returns the row id.
fn insert_run(conn: &Connection, schema: &str, id: Option<RunId>, r: &RunRec) -> Result<RunId, StoreError> {
    let sql = format!(
        "INSERT INTO {schema}.runs(id, {RUN_COLS}) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, \
         ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24)"
    );
    conn.execute(
        &sql,
        params![
            id,
            r.uuid,
            r.workload_id,
            r.workload_version,
            r.contract_version,
            r.mode,
            r.label,
            r.threads,
            r.spec_json,
            r.resolved_params_json,
            r.channels_json,
            r.started_at,
            r.finished_at,
            r.status,
            r.summary_json,
            r.system_json,
            r.affinity_json,
            r.devices_json,
            r.owner_pid,
            r.owner_created,
            r.heartbeat_at,
            r.crash_json,
            r.derived_json,
            r.ops_unit,
        ],
    )?;
    Ok(conn.last_insert_rowid())
}

/// Copy a run's events in insertion order through Rust, transforming each detail text with `f`.
fn copy_events(
    conn: &Connection,
    from: &str,
    to: &str,
    old: RunId,
    new: RunId,
    f: &dyn Fn(String) -> Result<String, StoreError>,
) -> Result<(), StoreError> {
    let mut sel = conn.prepare(&format!("SELECT t_ns, kind, detail_json FROM {from}.events WHERE run_id = ?1 ORDER BY rowid"))?;
    let mut ins = conn.prepare(&format!("INSERT INTO {to}.events(run_id, t_ns, kind, detail_json) VALUES (?1, ?2, ?3, ?4)"))?;
    let mut rows = sel.query(params![old])?;
    while let Some(r) = rows.next()? {
        let t_ns: i64 = r.get(0)?;
        let kind: String = r.get(1)?;
        let detail: String = r.get(2)?;
        ins.execute(params![new, t_ns, kind, f(detail)?])?;
    }
    Ok(())
}

/// Copy a run's iterations through Rust so `extra_json` can be scrubbed.
fn copy_iterations_scrubbed(conn: &Connection, old: RunId, profile: Option<&str>) -> Result<(), StoreError> {
    let mut sel = conn.prepare(
        "SELECT repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, lp_group, lp_number \
         FROM main.iterations WHERE run_id = ?1 ORDER BY rowid",
    )?;
    let mut ins = conn.prepare(
        "INSERT INTO bundle.iterations(run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, \
         lp_group, lp_number) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?;
    let mut rows = sel.query(params![old])?;
    while let Some(r) = rows.next()? {
        let extra: Option<String> = r.get(7)?;
        let extra = extra.map(|e| scrub_profile_paths(&e, profile));
        ins.execute(params![
            old,
            r.get::<_, i64>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, i64>(4)?,
            r.get::<_, i64>(5)?,
            r.get::<_, i64>(6)?,
            extra,
            r.get::<_, Option<i64>>(8)?,
            r.get::<_, Option<i64>>(9)?,
        ])?;
    }
    Ok(())
}

/// Detaches the `bundle` database on drop. Declare it before any transaction on the connection so the transaction
/// ends first (DETACH fails while a transaction is open).
struct Attached<'a>(&'a Connection);

impl Drop for Attached<'_> {
    fn drop(&mut self) {
        let _ = self.0.execute_batch("DETACH DATABASE bundle");
    }
}

fn remove_with_siblings(path: &Path, suffixes: &[&str]) {
    for s in suffixes {
        let mut p = path.as_os_str().to_owned();
        p.push(s);
        let _ = std::fs::remove_file(PathBuf::from(p));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Reading a bundle

/// Open `path` read-only; if that or the first query fails retry read-write (WAL-mode files may need it). Never creates.
fn open_for_read(path: &Path) -> Result<Connection, StoreError> {
    let probe = |flags: OpenFlags| -> rusqlite::Result<Connection> {
        let c = Connection::open_with_flags(path, flags)?;
        c.query_row("SELECT COUNT(*) FROM sqlite_master", [], |r| r.get::<_, i64>(0))?;
        Ok(c)
    };
    match probe(OpenFlags::SQLITE_OPEN_READ_ONLY) {
        Ok(c) => Ok(c),
        Err(_) => probe(OpenFlags::SQLITE_OPEN_READ_WRITE).map_err(|e| match e {
            rusqlite::Error::SqliteFailure(f, _) if f.code == rusqlite::ErrorCode::NotADatabase => {
                bundle_err("not a Stressbench bundle")
            }
            other => bundle_err(format!("cannot open {}: {other}", path.display())),
        }),
    }
}

fn info_from(conn: &Connection) -> Result<BundleInfo, StoreError> {
    let not_bundle = || bundle_err("not a Stressbench bundle");
    let objects: Vec<(String, String)> = {
        let mut st = conn.prepare("SELECT type, name FROM sqlite_master")?;
        let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        rows.collect::<Result<_, _>>()?
    };
    let has_table = |n: &str| objects.iter().any(|(t, name)| t == "table" && name == n);
    if !has_table("bundle_meta") {
        return Err(not_bundle());
    }
    if objects.iter().any(|(t, _)| t == "trigger" || t == "view") {
        return Err(bundle_err("corrupt bundle: unexpected trigger/view"));
    }
    for t in ["runs", "iterations", "telemetry", "events"] {
        if !has_table(t) {
            return Err(corrupt(format!("missing table {t}")));
        }
    }
    let meta: HashMap<String, String> = {
        let mut st = conn.prepare("SELECT key, value FROM bundle_meta")?;
        let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        rows.collect::<Result<_, _>>()?
    };
    if meta.get("format").map(String::as_str) != Some(BUNDLE_FORMAT) {
        return Err(not_bundle());
    }
    let check: Vec<String> = {
        let mut st = conn.prepare("PRAGMA quick_check")?;
        let rows = st.query_map([], |r| r.get::<_, String>(0))?;
        rows.collect::<Result<_, _>>()?
    };
    if check.len() != 1 || check[0] != "ok" {
        return Err(corrupt(format!("quick_check {}", check.join("; "))));
    }
    let bundle_version = meta.get("bundle_version").and_then(|v| v.trim().parse::<i64>().ok()).ok_or_else(not_bundle)?;
    if bundle_version > BUNDLE_VERSION {
        return Err(bundle_err(format!("bundle version {bundle_version} is newer than supported {BUNDLE_VERSION}")));
    }
    let schema_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if schema_version > SCHEMA_VERSION {
        return Err(StoreError::Schema(format!(
            "bundle schema version {schema_version} is newer than supported {SCHEMA_VERSION}"
        )));
    }
    if schema_version < 1 {
        return Err(corrupt(format!("schema version {schema_version}")));
    }
    let created_at = meta.get("created_at").cloned().ok_or_else(|| corrupt("missing created_at"))?;
    let app_version = meta.get("app_version").cloned().ok_or_else(|| corrupt("missing app_version"))?;
    let redacted = meta.get("redacted").is_some_and(|v| v == "true");
    let mut st = conn.prepare("SELECT id, uuid, workload_id, mode, label, started_at, status FROM runs ORDER BY id")?;
    let rows = st.query_map([], |r| {
        Ok(BundleRun {
            id: r.get(0)?,
            uuid: r.get(1)?,
            workload_id: r.get(2)?,
            mode: r.get(3)?,
            label: r.get(4)?,
            started_at: r.get(5)?,
            status: r.get(6)?,
        })
    })?;
    let runs: Vec<BundleRun> = rows.collect::<Result<_, _>>()?;
    Ok(BundleInfo { bundle_version, schema_version, created_at, app_version, redacted, runs })
}

/// Validate a bundle file and list its runs. Never writes to it.
pub fn read_bundle_info(path: &Path) -> Result<BundleInfo, StoreError> {
    utf8_path(path)?;
    match std::fs::metadata(path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(bundle_err(format!("{} not found", path.display()))),
        Err(e) => return Err(bundle_err(format!("cannot read {}: {e}", path.display()))),
    }
    let conn = open_for_read(path)?;
    validate_bundle(&conn)
}

/// Validate an open bundle connection (format, quick_check, bundle and schema version) and list its runs; a SQLite
/// error while reading it means a corrupt bundle.
pub(crate) fn validate_bundle(conn: &Connection) -> Result<BundleInfo, StoreError> {
    info_from(conn).map_err(|e| match e {
        StoreError::Sqlite(e) => corrupt(e),
        other => other,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Export and import

/// Writable temporary copy of a bundle, deleted on drop. Imports and `Store::open_bundle` read from this copy so the
/// user's file is never opened for writing (a read-only bundle must open, and no lock is taken on it).
pub(crate) struct TempCopy(PathBuf);

impl TempCopy {
    /// Copy `src` byte-for-byte (not `fs::copy`, which would carry a read-only attribute over), together with a
    /// `<src>-wal` sibling when one exists, and migrate the copy to the current schema when `migrate` is set.
    pub(crate) fn new(src: &Path, migrate: bool) -> Result<Self, StoreError> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("stressbench-import-{}-{nanos}-{n}.{BUNDLE_EXTENSION}", std::process::id()));
        let copy = Self(path);
        {
            let cerr = |e: std::io::Error| bundle_err(format!("cannot copy {}: {e}", src.display()));
            let mut from = std::fs::File::open(src).map_err(cerr)?;
            let mut to = std::fs::OpenOptions::new().write(true).create_new(true).open(&copy.0).map_err(cerr)?;
            std::io::copy(&mut from, &mut to).map_err(cerr)?;
            let sibling = |p: &Path| {
                let mut w = p.as_os_str().to_owned();
                w.push("-wal");
                PathBuf::from(w)
            };
            let wal = sibling(src);
            if wal.exists() {
                let mut from = std::fs::File::open(&wal).map_err(cerr)?;
                let mut to =
                    std::fs::OpenOptions::new().write(true).create_new(true).open(sibling(&copy.0)).map_err(cerr)?;
                std::io::copy(&mut from, &mut to).map_err(cerr)?;
            }
        }
        if migrate {
            let mut conn = Connection::open(&copy.0)?;
            schema::migrate(&mut conn)?;
            drop(conn);
        }
        Ok(copy)
    }
}

impl TempCopy {
    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempCopy {
    fn drop(&mut self) {
        remove_with_siblings(&self.0, &["", "-wal", "-shm", "-journal"]);
    }
}

const ITER_TYPES: &str = "typeof(repeat) = 'integer' AND typeof(worker) = 'integer' AND typeof(idx) = 'integer' \
     AND typeof(t_start_ns) = 'integer' AND typeof(duration_ns) = 'integer' AND typeof(ops) = 'integer' \
     AND typeof(bytes) = 'integer' AND typeof(extra_json) IN ('text', 'null') \
     AND typeof(lp_group) IN ('integer', 'null') AND typeof(lp_number) IN ('integer', 'null')";
const TELE_TYPES: &str = "typeof(t_ns) = 'integer' AND typeof(channel) = 'text' AND typeof(value) IN ('real', 'integer')";

/// Reject bundle rows of run `old` whose SQLite storage class does not match the declared column type.
fn check_child_types(conn: &Connection, old: RunId) -> Result<(), StoreError> {
    for (table, types) in [("iterations", ITER_TYPES), ("telemetry", TELE_TYPES)] {
        let bad: i64 = conn.query_row(
            &format!("SELECT COUNT(*) FROM bundle.{table} WHERE run_id = ?1 AND NOT ({types})"),
            params![old],
            |r| r.get(0),
        )?;
        if bad > 0 {
            return Err(corrupt(format!("run {old} {table}")));
        }
    }
    Ok(())
}

fn check_json(text: &str, what: &str, old: RunId, object: bool) -> Result<(), StoreError> {
    match serde_json::from_str::<Value>(text) {
        Ok(v) if !object || v.is_object() => Ok(()),
        Ok(_) => Err(corrupt(format!("run {old}: {what} is not a JSON object"))),
        Err(e) => Err(corrupt(format!("run {old}: {what}: {e}"))),
    }
}

impl Store {
    /// Write `ids` (deduped) to a new bundle at `path`. Refuses an existing path. Never writes `main.*`.
    pub fn export_bundle(&self, ids: &[RunId], path: &Path, opts: BundleOptions) -> Result<BundleInfo, StoreError> {
        let mut uniq: Vec<RunId> = Vec::new();
        for &id in ids {
            if !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.is_empty() {
            return Err(bundle_err("no runs given"));
        }
        for &id in &uniq {
            let status: Option<Option<String>> =
                self.conn.query_row("SELECT status FROM runs WHERE id = ?1", params![id], |r| r.get(0)).optional()?;
            match status {
                None => return Err(StoreError::NotFound(id)),
                Some(None) => return Err(bundle_err(format!("run {id} has not finished (still running or not yet checked)"))),
                Some(Some(_)) => {}
            }
        }
        if path.exists() {
            return Err(bundle_err(format!("{} already exists", path.display())));
        }
        utf8_path(path)?;
        let mut tmp_os = path.as_os_str().to_owned();
        tmp_os.push(".partial");
        let tmp = PathBuf::from(tmp_os);
        let tmp_str = utf8_path(&tmp)?;
        remove_with_siblings(&tmp, &["", "-journal"]);
        let res = self.write_bundle(&uniq, &tmp, tmp_str, opts).and_then(|()| {
            std::fs::rename(&tmp, path).map_err(|e| bundle_err(format!("cannot write {}: {e}", path.display())))
        });
        if let Err(e) = res {
            remove_with_siblings(&tmp, &["", "-journal"]);
            return Err(e);
        }
        read_bundle_info(path)
    }

    /// Build the bundle file at `tmp` (the attach is gone again when this returns).
    fn write_bundle(&self, ids: &[RunId], tmp: &Path, tmp_str: &str, opts: BundleOptions) -> Result<(), StoreError> {
        {
            let mut conn = Connection::open(tmp)?;
            schema::migrate(&mut conn)?;
            conn.execute_batch("CREATE TABLE bundle_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")?;
            let meta = [
                ("format", BUNDLE_FORMAT.to_string()),
                ("bundle_version", BUNDLE_VERSION.to_string()),
                ("created_at", chrono::Utc::now().to_rfc3339()),
                ("app_version", env!("CARGO_PKG_VERSION").to_string()),
                ("redacted", opts.redact.to_string()),
            ];
            for (k, v) in meta {
                conn.execute("INSERT INTO bundle_meta(key, value) VALUES (?1, ?2)", params![k, v])?;
            }
        }
        self.conn.execute("ATTACH DATABASE ?1 AS bundle", params![tmp_str])?;
        let _attached = Attached(&self.conn);
        self.conn.pragma_update(Some("bundle"), "secure_delete", true)?;
        let profile = std::env::var("USERPROFILE").ok();
        let profile = profile.as_deref();
        let tx = self.conn.unchecked_transaction()?;
        for &id in ids {
            let mut run = read_run(&self.conn, "main", id)?.ok_or(StoreError::NotFound(id))?;
            run.owner_pid = None;
            run.owner_created = None;
            run.crash_json = neutralise_crash(run.crash_json.take());
            if opts.redact {
                redact_run(&mut run, profile);
            }
            insert_run(&self.conn, "bundle", Some(id), &run)?;
            if opts.redact {
                copy_events(&self.conn, "main", "bundle", id, id, &|d| Ok(scrub_profile_paths(&d, profile)))?;
                copy_iterations_scrubbed(&self.conn, id, profile)?;
            } else {
                copy_events(&self.conn, "main", "bundle", id, id, &Ok)?;
                self.conn.execute(
                    "INSERT INTO bundle.iterations(run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, \
                     extra_json, lp_group, lp_number) SELECT run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, \
                     bytes, extra_json, lp_group, lp_number FROM main.iterations WHERE run_id = ?1 ORDER BY rowid",
                    params![id],
                )?;
            }
            self.conn.execute(
                "INSERT INTO bundle.telemetry(run_id, t_ns, channel, value) SELECT run_id, t_ns, channel, value \
                 FROM main.telemetry WHERE run_id = ?1 ORDER BY rowid",
                params![id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Validate and copy a bundle's runs into this store in one transaction. Runs whose uuid is already stored and
    /// runs without a final status are skipped. The bundle is validated on the original, then always imported from a
    /// temporary copy (migrated first when its schema is older), so the user's file is never written or locked.
    pub fn import_bundle(&mut self, path: &Path) -> Result<ImportOutcome, StoreError> {
        let info = read_bundle_info(path)?;
        let copy = TempCopy::new(path, info.schema_version < SCHEMA_VERSION)?;
        self.import_from(&copy.0, &info)
    }

    fn import_from(&self, src: &Path, info: &BundleInfo) -> Result<ImportOutcome, StoreError> {
        self.conn.execute("ATTACH DATABASE ?1 AS bundle", params![utf8_path(src)?])?;
        let _attached = Attached(&self.conn);
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let mut out = ImportOutcome::default();
        for br in &info.runs {
            let old = br.id;
            if br.status.is_none() {
                out.skipped_unfinished.push(br.uuid.clone());
                continue;
            }
            let exists: Option<i64> =
                self.conn.query_row("SELECT 1 FROM main.runs WHERE uuid = ?1", params![br.uuid], |r| r.get(0)).optional()?;
            if exists.is_some() {
                out.skipped_existing.push(br.uuid.clone());
                continue;
            }
            let ctx = format!("run {old}");
            let mut run = read_run(&self.conn, "bundle", old)
                .map_err(|e| corrupt_on_conversion(e, &ctx))?
                .ok_or_else(|| corrupt(format!("run {old} vanished")))?;
            check_json(&run.spec_json, "spec_json", old, true)?;
            check_json(&run.resolved_params_json, "resolved_params_json", old, true)?;
            check_json(&run.channels_json, "channels_json", old, false)?;
            for (what, text) in [
                ("summary_json", &run.summary_json),
                ("system_json", &run.system_json),
                ("affinity_json", &run.affinity_json),
                ("devices_json", &run.devices_json),
                ("crash_json", &run.crash_json),
            ] {
                if let Some(t) = text {
                    check_json(t, what, old, false)?;
                }
            }
            run.owner_pid = None;
            run.owner_created = None;
            run.crash_json = neutralise_crash(run.crash_json.take());
            let new = insert_run(&self.conn, "main", None, &run)?;
            copy_events(&self.conn, "bundle", "main", old, new, &|d| {
                check_json(&d, "event detail_json", old, false)?;
                Ok(d)
            })
            .map_err(|e| corrupt_on_conversion(e, &ctx))?;
            check_child_types(&self.conn, old)?;
            self.conn.execute(
                "INSERT INTO main.iterations(run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, \
                 lp_group, lp_number) SELECT ?1, repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, \
                 lp_group, lp_number FROM bundle.iterations WHERE run_id = ?2 ORDER BY rowid",
                params![new, old],
            )?;
            self.conn.execute(
                "INSERT INTO main.telemetry(run_id, t_ns, channel, value) SELECT ?1, t_ns, channel, value \
                 FROM bundle.telemetry WHERE run_id = ?2 ORDER BY rowid",
                params![new, old],
            )?;
            self.read_back(new).map_err(|e| corrupt(format!("run {old}: {e}")))?;
            out.imported.push((br.uuid.clone(), new));
        }
        tx.commit()?;
        Ok(out)
    }

    /// Read a freshly imported run through the normal readers.
    fn read_back(&self, id: RunId) -> Result<(), StoreError> {
        self.get_run(id)?;
        self.for_each_iteration(id, |_| -> Result<(), StoreError> { Ok(()) })?;
        self.for_each_telemetry(id, |_| -> Result<(), StoreError> { Ok(()) })?;
        self.events(id)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "%USERPROFILE%";

    #[test]
    fn scrub_escaped_raw_and_forward_slash_forms() {
        assert_eq!(scrub_profile_paths(r#"{"p":"C:\\Users\\bob\\stress"}"#, None), r#"{"p":"%USERPROFILE%\\stress"}"#);
        assert_eq!(scrub_profile_paths(r"C:\Users\bob\stress", None), format!(r"{TOKEN}\stress"));
        assert_eq!(scrub_profile_paths("C:/Users/bob/stress", None), format!("{TOKEN}/stress"));
        assert_eq!(scrub_profile_paths(r"see C:\Users\bob", None), format!("see {TOKEN}"));
    }

    #[test]
    fn scrub_is_case_insensitive_for_users() {
        assert_eq!(scrub_profile_paths(r"d:\USERS\Bob\x", None), format!(r"{TOKEN}\x"));
        assert_eq!(scrub_profile_paths("E:/users/bob/x", None), format!("{TOKEN}/x"));
    }

    #[test]
    fn scrub_explicit_profile_in_both_forms() {
        let p = r"D:\Profiles\alice";
        assert_eq!(scrub_profile_paths(r"d:\profiles\ALICE\x", Some(p)), format!(r"{TOKEN}\x"));
        assert_eq!(scrub_profile_paths(r#"{"p":"D:\\Profiles\\alice\\x"}"#, Some(p)), r#"{"p":"%USERPROFILE%\\x"}"#);
        assert_eq!(scrub_profile_paths("nothing here", Some("")), "nothing here");
    }

    #[test]
    fn scrub_other_users_name_and_leaves_bare_users_alone() {
        assert_eq!(scrub_profile_paths(r"C:\Users\carol\a", Some(r"C:\Users\bob")), format!(r"{TOKEN}\a"));
        assert_eq!(scrub_profile_paths(r"\Users\bob\a", None), r"\Users\bob\a");
        assert_eq!(scrub_profile_paths("Users", None), "Users");
        assert_eq!(scrub_profile_paths(r"C:\Users\", None), r"C:\Users\");
        assert_eq!(scrub_profile_paths(r"C:\Users\\x", None), r"C:\Users\\x");
    }

    #[test]
    fn scrub_keeps_json_valid() {
        let text = r#"{"a":"C:\\Users\\zq\\x\\y","b":["C:/Users/zq","plain"],"c":"C:\\Users\\zq"}"#;
        let out = scrub_profile_paths(text, Some(r"C:\Users\zq"));
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["a"], "%USERPROFILE%\\x\\y");
        assert_eq!(v["b"][0], "%USERPROFILE%");
        assert_eq!(v["c"], "%USERPROFILE%");
        assert!(!out.contains("zq"));
    }

    #[test]
    fn bundle_redact_dirs_only_touches_non_empty_dir_strings() {
        let mut v: Value = serde_json::from_str(r#"{"dir":"C:\\x","n":{"dir":""},"l":[{"dir":"d"}],"o":{"dir":3}}"#).unwrap();
        assert!(redact_dirs(&mut v));
        assert_eq!(v["dir"], REDACTED);
        assert_eq!(v["n"]["dir"], "");
        assert_eq!(v["l"][0]["dir"], REDACTED);
        assert_eq!(v["o"]["dir"], 3);
        assert!(!redact_dirs(&mut v));
    }

    #[test]
    fn bundle_neutralise_crash_marks_checked_and_keeps_other_text() {
        let out = neutralise_crash(Some(r#"{"cause":"system_restart","post_mortem_checked":false}"#.into())).unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["post_mortem_checked"], true);
        assert_eq!(v["cause"], "system_restart");
        assert_eq!(neutralise_crash(Some("not json".into())).as_deref(), Some("not json"));
        assert_eq!(neutralise_crash(None), None);
    }
}
