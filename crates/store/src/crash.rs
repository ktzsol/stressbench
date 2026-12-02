//! Interrupted-run bookkeeping: crash reports, process probes and the startup sweep.
use crate::{RunId, Store, StoreError, SuiteId};
use chrono::{DateTime, Utc};
use rusqlite::params;
use serde::{Deserialize, Serialize};

/// Status string of a run that never reached `Finished`.
pub const INTERRUPTED: &str = "interrupted";

/// Why a run ended up interrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptCause {
    /// A panic unwound through the recorder.
    Panic,
    /// Storing the run failed.
    StorageError,
    /// The recorder was finished without a `Finished` event.
    RecorderClosed,
    /// The recorder was dropped without a `Finished` event.
    RecorderDropped,
    /// The owning process is gone.
    ProcessExit,
    /// The system restarted since the run started.
    SystemRestart,
    /// Unknown cause (written by a newer build).
    #[serde(other)]
    Unknown,
}

/// One event-log finding (filled by the post-mortem step; empty for now).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PostMortemEvent {
    /// Event id.
    #[serde(default)]
    pub event_id: u32,
    /// Creation time as reported by the log.
    #[serde(default)]
    pub time_created: Option<String>,
    /// Rendered detail.
    #[serde(default)]
    pub detail: String,
}

/// Structured reason stored in `runs.crash_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrashReport {
    /// Why the run was interrupted.
    pub cause: InterruptCause,
    /// Panic message or storage error text.
    #[serde(default)]
    pub detail: Option<String>,
    /// RFC3339 time the interruption was detected.
    pub detected_at: String,
    /// `runs.heartbeat_at` at marking time.
    #[serde(default)]
    pub last_activity_at: Option<String>,
    /// RFC3339 approximate boot time (sweep only).
    #[serde(default)]
    pub boot_time: Option<String>,
    /// WHEA fatal events (post-mortem; empty for now).
    #[serde(default)]
    pub whea_fatal: Vec<PostMortemEvent>,
    /// Kernel-Power 41 events (post-mortem).
    #[serde(default)]
    pub kernel_power_41: Vec<PostMortemEvent>,
    /// Unexpected-shutdown events (post-mortem).
    #[serde(default)]
    pub unexpected_shutdown: Vec<PostMortemEvent>,
    /// Event-log query error (post-mortem).
    #[serde(default)]
    pub event_log_error: Option<String>,
    /// The post-mortem step ran for this report (the fields above are final). Additive.
    #[serde(default)]
    pub post_mortem_checked: bool,
}

/// Post-mortem findings from a probe.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PostMortem {
    /// Fatal WHEA events.
    pub whea_fatal: Vec<PostMortemEvent>,
    /// Kernel-Power 41 events.
    pub kernel_power_41: Vec<PostMortemEvent>,
    /// Unexpected-shutdown (6008) events.
    pub unexpected_shutdown: Vec<PostMortemEvent>,
    /// Query failures, joined.
    pub error: Option<String>,
}

impl CrashReport {
    fn new(cause: InterruptCause, detail: Option<String>, last_activity_at: Option<String>) -> Self {
        Self {
            cause,
            detail,
            detected_at: Utc::now().to_rfc3339(),
            last_activity_at,
            boot_time: None,
            whea_fatal: Vec::new(),
            kernel_power_41: Vec::new(),
            unexpected_shutdown: Vec::new(),
            event_log_error: None,
            post_mortem_checked: false,
        }
    }

    /// One line for CLI/GUI.
    pub fn summary_line(&self) -> String {
        let d = self.detail.as_deref().unwrap_or("unknown");
        let mut s = match self.cause {
            InterruptCause::Panic => format!("panic: {d}"),
            InterruptCause::StorageError => format!("storage error: {d}"),
            InterruptCause::RecorderClosed => "run recorder closed before the run finished".to_string(),
            InterruptCause::RecorderDropped => "run recorder dropped before the run finished".to_string(),
            InterruptCause::ProcessExit => "process ended without finishing the run".to_string(),
            InterruptCause::SystemRestart => "did not finish; the system has restarted since".to_string(),
            InterruptCause::Unknown => "interrupted for an unknown reason".to_string(),
        };
        if let Some(t) = &self.last_activity_at {
            s.push_str(&format!(" (last data {t})"));
        }
        if let Some(first) = self.whea_fatal.first() {
            let n = self.whea_fatal.len();
            s.push_str(&format!("; {n} fatal WHEA error{}: {}", if n > 1 { "s" } else { "" }, first.detail));
        }
        if let Some(first) = self.kernel_power_41.first() {
            s.push_str(&format!("; Kernel-Power 41: {}", first.detail));
            if self.kernel_power_41.len() > 1 {
                s.push_str(&format!(" (+{} more)", self.kernel_power_41.len() - 1));
            }
        } else if !self.unexpected_shutdown.is_empty() {
            s.push_str("; unexpected shutdown logged");
        }
        let none_found = self.whea_fatal.is_empty() && self.kernel_power_41.is_empty() && self.unexpected_shutdown.is_empty();
        if self.post_mortem_checked && none_found && self.event_log_error.is_none() {
            s.push_str("; no crash events in the System log");
        }
        if let Some(e) = &self.event_log_error {
            s.push_str(&format!("; event log: {e}"));
        }
        s
    }
}

/// OS queries the sweep needs; fakeable in tests.
pub trait CrashProbe {
    /// Liveness of the process that owns a run.
    fn liveness(&self, owner: &platform::ProcessIdentity) -> platform::Liveness;
    /// Approximate boot time of the machine.
    fn boot_time(&self) -> Option<DateTime<Utc>>;
    /// Crash evidence logged in [since, until]. None = this probe cannot look (the row stays unchecked).
    fn post_mortem(&self, _since: DateTime<Utc>, _until: DateTime<Utc>) -> Option<PostMortem> {
        None
    }
}

/// Real probe backed by the platform layer.
pub struct OsProbe;

impl CrashProbe for OsProbe {
    fn liveness(&self, owner: &platform::ProcessIdentity) -> platform::Liveness {
        platform::process_liveness(owner)
    }

    fn boot_time(&self) -> Option<DateTime<Utc>> {
        platform::boot_time_filetime().and_then(filetime_to_utc)
    }

    #[cfg(windows)]
    fn post_mortem(&self, since: DateTime<Utc>, until: DateTime<Utc>) -> Option<PostMortem> {
        use telemetry::hwerr::postmortem::{PostMortemKind, query};
        let fmt = |t: DateTime<Utc>| t.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string();
        let q = query(&fmt(since), &fmt(until), 8);
        let mut pm = PostMortem::default();
        for r in q.records {
            let ev = PostMortemEvent { event_id: r.event_id, time_created: r.time_created, detail: r.detail };
            match r.kind {
                PostMortemKind::WheaFatal => pm.whea_fatal.push(ev),
                PostMortemKind::KernelPower41 => pm.kernel_power_41.push(ev),
                PostMortemKind::UnexpectedShutdown => pm.unexpected_shutdown.push(ev),
            }
        }
        if !q.errors.is_empty() {
            pm.error = Some(q.errors.join("; "));
        }
        Some(pm)
    }
}

/// FILETIME (100 ns since 1601-01-01 UTC) to UTC; None if out of chrono range.
pub fn filetime_to_utc(ft: u64) -> Option<DateTime<Utc>> {
    let secs = i64::try_from(ft / 10_000_000).ok()?.checked_sub(11_644_473_600)?;
    let nanos = u32::try_from(ft % 10_000_000).ok()? * 100;
    DateTime::from_timestamp(secs, nanos)
}

/// A run the sweep marked interrupted.
#[derive(Debug, Clone, PartialEq)]
pub struct InterruptedRun {
    /// Row id.
    pub id: RunId,
    /// Workload id.
    pub workload_id: String,
    /// RFC3339 start time.
    pub started_at: String,
    /// What was stored.
    pub report: CrashReport,
}

/// A suite the sweep marked interrupted.
#[derive(Debug, Clone, PartialEq)]
pub struct InterruptedSuite {
    /// Row id.
    pub id: SuiteId,
    /// Suite name.
    pub name: String,
    /// RFC3339 start time.
    pub started_at: String,
    /// What was stored.
    pub report: CrashReport,
}

/// Mark run `id` interrupted unless it already has a status; returns whether a row changed.
pub(crate) fn mark_row(
    conn: &rusqlite::Connection,
    id: RunId,
    cause: InterruptCause,
    detail: Option<String>,
) -> Result<bool, StoreError> {
    let last: Option<String> =
        conn.query_row("SELECT heartbeat_at FROM runs WHERE id = ?1", params![id], |r| r.get(0)).unwrap_or(None);
    let report = CrashReport::new(cause, detail, last);
    mark_with_report(conn, id, &report)
}

fn mark_with_report(conn: &rusqlite::Connection, id: RunId, report: &CrashReport) -> Result<bool, StoreError> {
    let n = conn.execute(
        "UPDATE runs SET status = ?1, crash_json = ?2 WHERE id = ?3 AND status IS NULL",
        params![INTERRUPTED, serde_json::to_string(report)?, id],
    )?;
    Ok(n == 1)
}

impl Store {
    /// Startup sweep: mark unfinished runs whose owning process is provably gone as interrupted. Idempotent and safe
    /// to run from two processes at once; each row is reported by exactly one sweep.
    pub fn reconcile_interrupted(&mut self, probe: &dyn CrashProbe) -> Result<Vec<InterruptedRun>, StoreError> {
        let boot = probe.boot_time();
        type Row = (RunId, String, String, Option<i64>, Option<i64>, Option<String>);
        let rows: Vec<Row> = {
            let mut st = self.conn.prepare(
                "SELECT id, workload_id, started_at, owner_pid, owner_created, heartbeat_at FROM runs WHERE status IS NULL",
            )?;
            let it = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)))?;
            it.collect::<Result<_, _>>()?
        };
        let mut out = Vec::new();
        for (id, workload_id, started_at, pid, created, heartbeat) in rows {
            let Some(cause) = self.interrupt_cause(probe, boot, pid, created, &started_at) else { continue };
            let mut report = CrashReport::new(cause, None, heartbeat);
            report.boot_time = boot.map(|b| b.to_rfc3339());
            if mark_with_report(&self.conn, id, &report)? {
                out.push(InterruptedRun { id, workload_id, started_at, report });
            }
        }
        Ok(out)
    }

    /// Cause to mark an unfinished row interrupted, or None to leave it alone (owner is this process or alive, or
    /// there is no proof it is gone).
    fn interrupt_cause(
        &self,
        probe: &dyn CrashProbe,
        boot: Option<DateTime<Utc>>,
        pid: Option<i64>,
        created: Option<i64>,
        started_at: &str,
    ) -> Option<InterruptCause> {
        // Boot time = now - uptime shifts when the wall clock is stepped, so it only picks a cause or breaks an
        // Unknown tie; it never overrides Alive.
        let predates_boot = |t: Option<DateTime<Utc>>| match (boot, t) {
            (Some(b), Some(t)) => t < b - chrono::Duration::seconds(2),
            _ => false,
        };
        let owner = match (pid.and_then(|p| u32::try_from(p).ok()), created) {
            (Some(pid), Some(c)) => Some(platform::ProcessIdentity { pid, created: c as u64 }),
            _ => None,
        };
        match owner {
            Some(o) => {
                if Some(o) == self.owner {
                    return None;
                }
                let created_utc = filetime_to_utc(o.created);
                match probe.liveness(&o) {
                    platform::Liveness::Alive => None,
                    platform::Liveness::Dead if predates_boot(created_utc) => Some(InterruptCause::SystemRestart),
                    platform::Liveness::Dead => Some(InterruptCause::ProcessExit),
                    platform::Liveness::Unknown if predates_boot(created_utc) => Some(InterruptCause::SystemRestart),
                    platform::Liveness::Unknown => None,
                }
            }
            None => {
                let started = DateTime::parse_from_rfc3339(started_at).ok().map(|d| d.with_timezone(&Utc));
                if predates_boot(started) { Some(InterruptCause::SystemRestart) } else { None }
            }
        }
    }

    /// Startup sweep for suites, same owner-liveness rules as [`Store::reconcile_interrupted`]: mark unfinished
    /// suites whose owning process is provably gone as interrupted. `last_activity_at` is the newest heartbeat of the
    /// suite's runs.
    pub fn reconcile_interrupted_suites(&mut self, probe: &dyn CrashProbe) -> Result<Vec<InterruptedSuite>, StoreError> {
        let boot = probe.boot_time();
        type Row = (SuiteId, String, String, Option<i64>, Option<i64>);
        let rows: Vec<Row> = {
            let mut st = self
                .conn
                .prepare("SELECT id, name, started_at, owner_pid, owner_created FROM suites WHERE status IS NULL")?;
            let it = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?;
            it.collect::<Result<_, _>>()?
        };
        let mut out = Vec::new();
        for (id, name, started_at, pid, created) in rows {
            let Some(cause) = self.interrupt_cause(probe, boot, pid, created, &started_at) else { continue };
            let last: Option<String> = self.conn.query_row(
                "SELECT MAX(heartbeat_at) FROM runs WHERE suite_id = ?1",
                params![id],
                |r| r.get(0),
            )?;
            let mut report = CrashReport::new(cause, None, last);
            report.boot_time = boot.map(|b| b.to_rfc3339());
            let n = self.conn.execute(
                "UPDATE suites SET status = ?1, crash_json = ?2 WHERE id = ?3 AND status IS NULL",
                params![INTERRUPTED, serde_json::to_string(&report)?, id],
            )?;
            if n == 1 {
                out.push(InterruptedSuite { id, name, started_at, report });
            }
        }
        Ok(out)
    }

    /// Fill post-mortem fields of up to `max_rows` (newest first) interrupted SystemRestart runs not yet checked.
    /// Returns the reports this call wrote. Does event-log I/O: never call inside a run or on a UI thread.
    pub fn fill_post_mortem(
        &mut self,
        probe: &dyn CrashProbe,
        max_rows: usize,
    ) -> Result<Vec<(RunId, CrashReport)>, StoreError> {
        let rows: Vec<(RunId, String, String)> = {
            let mut st = self.conn.prepare(
                "SELECT id, started_at, crash_json FROM runs WHERE status = ?1 AND crash_json IS NOT NULL ORDER BY id DESC",
            )?;
            let it = st.query_map(params![INTERRUPTED], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            it.collect::<Result<_, _>>()?
        };
        let rfc = |t: Option<&str>| t.and_then(|t| DateTime::parse_from_rfc3339(t).ok()).map(|d| d.with_timezone(&Utc));
        let mut out = Vec::new();
        let mut seen = 0;
        for (id, started_at, json) in rows {
            if seen >= max_rows {
                break;
            }
            let Some(mut report) = serde_json::from_str::<CrashReport>(&json).ok() else { continue };
            if report.cause != InterruptCause::SystemRestart || report.post_mortem_checked {
                continue;
            }
            seen += 1;
            // Crash events are written early in the next boot.
            let until = rfc(report.boot_time.as_deref()).map(|b| b + chrono::Duration::minutes(15));
            let since = rfc(report.last_activity_at.as_deref())
                .or_else(|| rfc(Some(&started_at)))
                .map(|s| s - chrono::Duration::seconds(2));
            let found = match (until, &report.last_activity_at, since) {
                (None, _, _) => Err("boot time unknown"),
                (_, None, _) => Err("no heartbeat recorded; event log not searched"),
                (_, _, None) => Err("run start time unknown"),
                (Some(u), _, Some(s)) => match probe.post_mortem(s, u) {
                    None => break,
                    Some(pm) => Ok(pm),
                },
            };
            match found {
                Ok(pm) => {
                    report.whea_fatal = pm.whea_fatal;
                    report.kernel_power_41 = pm.kernel_power_41;
                    report.unexpected_shutdown = pm.unexpected_shutdown;
                    report.event_log_error = pm.error;
                }
                Err(msg) => report.event_log_error = Some(msg.to_string()),
            }
            report.post_mortem_checked = true;
            let n = self.conn.execute(
                "UPDATE runs SET crash_json = ?1 WHERE id = ?2 AND status = ?3 AND crash_json = ?4",
                params![serde_json::to_string(&report)?, id, INTERRUPTED, json],
            )?;
            if n == 1 {
                out.push((id, report));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(cause: InterruptCause, detail: Option<&str>, last: Option<&str>) -> CrashReport {
        CrashReport::new(cause, detail.map(str::to_string), last.map(str::to_string))
    }

    #[test]
    fn serde_round_trip_and_unknown_cause() {
        let r = report(InterruptCause::StorageError, Some("disk full"), Some("2026-11-29T10:11:12Z"));
        let back: CrashReport = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(back, r);
        let j = r#"{"cause":"from_the_future","detected_at":"x"}"#;
        let u: CrashReport = serde_json::from_str(j).unwrap();
        assert_eq!(u.cause, InterruptCause::Unknown);
        assert!(u.whea_fatal.is_empty() && u.detail.is_none() && !u.post_mortem_checked);
    }

    fn ev(detail: &str) -> PostMortemEvent {
        PostMortemEvent { event_id: 1, time_created: None, detail: detail.to_string() }
    }

    #[test]
    fn summary_line_post_mortem() {
        let base = "did not finish; the system has restarted since";
        let mut r = report(InterruptCause::SystemRestart, None, None);
        r.post_mortem_checked = true;
        assert_eq!(r.summary_line(), format!("{base}; no crash events in the System log"));
        r.event_log_error = Some("boom".into());
        assert_eq!(r.summary_line(), format!("{base}; event log: boom"));
        r.event_log_error = None;
        r.unexpected_shutdown = vec![ev("u")];
        assert_eq!(r.summary_line(), format!("{base}; unexpected shutdown logged"));
        r.whea_fatal = vec![ev("w1"), ev("w2")];
        r.kernel_power_41 = vec![ev("k1"), ev("k2")];
        assert_eq!(r.summary_line(), format!("{base}; 2 fatal WHEA errors: w1; Kernel-Power 41: k1 (+1 more)"));
        r.whea_fatal.truncate(1);
        r.kernel_power_41.truncate(1);
        assert_eq!(r.summary_line(), format!("{base}; 1 fatal WHEA error: w1; Kernel-Power 41: k1"));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "queries the live System event log"]
    fn live_os_probe_post_mortem() {
        let now = Utc::now();
        let pm = OsProbe.post_mortem(now - chrono::Duration::days(30), now).expect("windows probe looks");
        assert_eq!(pm.error, None);
    }

    #[test]
    fn filetime_known_value() {
        let t = filetime_to_utc(116_444_736_000_000_000).unwrap();
        assert_eq!(t.to_rfc3339(), "1970-01-01T00:00:00+00:00");
    }

    #[test]
    fn summary_lines() {
        let l = Some("2026-11-29T10:11:12Z");
        let cases = [
            (InterruptCause::Panic, Some("boom"), "panic: boom"),
            (InterruptCause::StorageError, Some("disk full"), "storage error: disk full"),
            (InterruptCause::RecorderClosed, None, "run recorder closed before the run finished"),
            (InterruptCause::RecorderDropped, None, "run recorder dropped before the run finished"),
            (InterruptCause::ProcessExit, None, "process ended without finishing the run"),
            (InterruptCause::SystemRestart, None, "did not finish; the system has restarted since"),
        ];
        for (c, d, want) in cases {
            assert_eq!(report(c, d, None).summary_line(), want);
            assert_eq!(report(c, d, l).summary_line(), format!("{want} (last data 2026-11-29T10:11:12Z)"));
        }
    }
}
