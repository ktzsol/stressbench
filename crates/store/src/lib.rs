//! SQLite run store: consumes `RunEvent`s and answers history queries.
#![forbid(unsafe_code)]

mod schema;

use engine::RunEvent;
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::path::Path;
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
    /// Events arrived in an invalid order.
    #[error("protocol: {0}")]
    Protocol(String),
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

/// A SQLite-backed run store.
pub struct Store {
    conn: Connection,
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
        conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get::<_, String>(0))?;
        conn.pragma_update(None, "foreign_keys", true)?;
        schema::migrate(&mut conn)?;
        Ok(Self { conn })
    }

    /// Open a private in-memory database.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let mut conn = Connection::open_in_memory()?;
        conn.pragma_update(None, "foreign_keys", true)?;
        schema::migrate(&mut conn)?;
        Ok(Self { conn })
    }

    /// Create a recorder that consumes one run's events.
    pub fn recorder(&mut self) -> Recorder<'_> {
        Recorder {
            conn: &mut self.conn,
            run_id: None,
            iters: Vec::new(),
            tele: Vec::new(),
            events: Vec::new(),
            rows: 0,
            last_flush: Instant::now(),
            last_t_ns: 0,
        }
    }

    /// Most recent runs first.
    pub fn list_runs(&self, limit: u32) -> Result<Vec<RunRow>, StoreError> {
        let mut st = self.conn.prepare(
            "SELECT id, uuid, workload_id, mode, label, started_at, status, summary_json FROM runs ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = st.query_map(params![limit], row_to_run)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Full detail of one run.
    pub fn get_run(&self, id: RunId) -> Result<RunDetail, StoreError> {
        let found = self
            .conn
            .query_row(
                "SELECT id, uuid, workload_id, mode, label, started_at, status, summary_json, spec_json, resolved_params_json, system_json, affinity_json FROM runs WHERE id = ?1",
                params![id],
                |r| {
                    Ok((
                        row_to_run(r)?,
                        r.get::<_, String>(8)?,
                        r.get::<_, String>(9)?,
                        r.get::<_, Option<String>>(7)?,
                        r.get::<_, Option<String>>(10)?,
                        r.get::<_, Option<String>>(11)?,
                    ))
                },
            )
            .optional()?;
        let Some((row, spec_json, resolved_params_json, summary_json, system_json, affinity_json)) = found else {
            return Err(StoreError::NotFound(id));
        };
        let count = |sql: &str| -> Result<i64, StoreError> { Ok(self.conn.query_row(sql, params![id], |r| r.get(0))?) };
        Ok(RunDetail {
            row,
            spec_json,
            resolved_params_json,
            summary_json,
            system_json,
            affinity_json,
            iteration_count: count("SELECT COUNT(*) FROM iterations WHERE run_id = ?1")?,
            telemetry_count: count("SELECT COUNT(*) FROM telemetry WHERE run_id = ?1")?,
            event_count: count("SELECT COUNT(*) FROM events WHERE run_id = ?1")?,
        })
    }
}

fn row_to_run(r: &rusqlite::Row<'_>) -> rusqlite::Result<RunRow> {
    let summary: Option<String> = r.get(7)?;
    let parsed = summary.as_deref().and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
    let errors = parsed.as_ref().and_then(|v| v.get("errors")).and_then(serde_json::Value::as_i64);
    let ops_per_sec_mean = parsed.as_ref().and_then(|v| v.get("repeats")).and_then(|v| v.as_array()).and_then(|a| {
        let xs: Vec<f64> = a.iter().filter_map(|x| x.get("ops_per_sec").and_then(serde_json::Value::as_f64)).collect();
        if xs.is_empty() { None } else { Some(xs.iter().sum::<f64>() / xs.len() as f64) }
    });
    Ok(RunRow {
        id: r.get(0)?,
        uuid: r.get(1)?,
        workload_id: r.get(2)?,
        mode: r.get(3)?,
        label: r.get(4)?,
        started_at: r.get(5)?,
        status: r.get(6)?,
        ops_per_sec_mean,
        errors,
    })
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
    /// Total verify errors.
    pub errors: Option<i64>,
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
    /// Stored iteration rows.
    pub iteration_count: i64,
    /// Stored telemetry rows.
    pub telemetry_count: i64,
    /// Stored event rows.
    pub event_count: i64,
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
    conn: &'a mut Connection,
    run_id: Option<RunId>,
    iters: Vec<IterRow>,
    tele: Vec<(u64, String, f64)>,
    events: Vec<(u64, &'static str, String)>,
    rows: usize,
    last_flush: Instant,
    last_t_ns: u64,
}

impl Recorder<'_> {
    /// Record one event; returns `Some(id)` after `Started`.
    pub fn record(&mut self, ev: &RunEvent) -> Result<Option<RunId>, StoreError> {
        if let RunEvent::Started { run_id, started_at, spec, descriptor, resolved_params, threads, channels, system, affinity, .. } = ev {
            if self.run_id.is_some() {
                return Err(StoreError::Protocol("duplicate Started event".into()));
            }
            self.conn.execute(
                "INSERT INTO runs(uuid, workload_id, workload_version, contract_version, mode, label, threads, spec_json, resolved_params_json, channels_json, started_at, system_json, affinity_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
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
                ],
            )?;
            let id = self.conn.last_insert_rowid();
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
            RunEvent::VerifyFailed { t_ns, .. } => self.push_event(*t_ns, "verify_failed", ev)?,
            RunEvent::WorkloadError { t_ns, .. } => self.push_event(*t_ns, "workload_error", ev)?,
            RunEvent::HardwareError { t_ns, .. } => self.push_event(*t_ns, "hardware_error", ev)?,
            RunEvent::RepeatStarted { t_ns, .. } => self.push_event(*t_ns, "repeat_started", ev)?,
            RunEvent::RepeatFinished(_) => {
                self.push_event(self.last_t_ns, "repeat_finished", ev)?;
                force = true;
            }
            RunEvent::Finished(summary) => {
                self.flush()?;
                self.conn.execute(
                    "UPDATE runs SET finished_at = ?1, status = ?2, summary_json = ?3 WHERE id = ?4",
                    params![chrono::Utc::now().to_rfc3339(), enum_str(&summary.status)?, serde_json::to_string(summary)?, run_id],
                )?;
                return Ok(None);
            }
        }
        if force || self.rows >= FLUSH_ROWS || self.last_flush.elapsed() >= FLUSH_INTERVAL {
            self.flush()?;
        }
        Ok(None)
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
        let tx = self.conn.transaction()?;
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
        tx.commit()?;
        self.iters.clear();
        self.tele.clear();
        self.events.clear();
        self.rows = 0;
        Ok(())
    }

    /// Flush any buffered rows.
    pub fn finish(mut self) -> Result<(), StoreError> {
        self.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::{IterationRecord, LogicalProcessor, RunSpec};
    use workload_api::{Descriptor, Mode, Requirements, WorkloadClass};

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
}
