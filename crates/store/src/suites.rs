//! Suites: a named group of runs recorded and reported as one unit.
use crate::{CrashReport, Recorder, RunRow, Store, StoreError, enum_str, row_to_run};
use rusqlite::params;

/// Row id of a suite.
pub type SuiteId = i64;

/// A suite about to start.
#[derive(Debug, Clone)]
pub struct NewSuite {
    /// Suite uuid.
    pub uuid: String,
    /// Suite name.
    pub name: String,
    /// User label.
    pub label: Option<String>,
    /// The suite definition as JSON (opaque to the store).
    pub definition_json: String,
    /// Number of steps the suite plans to run.
    pub planned_steps: u32,
}

/// A stored suite.
#[derive(Debug, Clone)]
pub struct SuiteRow {
    /// Row id.
    pub id: SuiteId,
    /// Suite uuid.
    pub uuid: String,
    /// Suite name.
    pub name: String,
    /// User label.
    pub label: Option<String>,
    /// The suite definition as JSON.
    pub definition_json: String,
    /// Number of steps the suite planned to run.
    pub planned_steps: u32,
    /// RFC3339 start time.
    pub started_at: String,
    /// RFC3339 finish time (None while running or if interrupted).
    pub finished_at: Option<String>,
    /// None while running.
    pub status: Option<String>,
    /// Suite summary JSON (opaque to the store).
    pub summary_json: Option<String>,
    /// Why the suite was interrupted (None otherwise or on invalid stored JSON).
    pub crash: Option<CrashReport>,
}

const SUITE_COLS: &str = "id, uuid, name, label, definition_json, planned_steps, started_at, finished_at, status, \
                          summary_json, crash_json";

fn row_to_suite(r: &rusqlite::Row<'_>) -> rusqlite::Result<SuiteRow> {
    let crash_json: Option<String> = r.get(10)?;
    Ok(SuiteRow {
        id: r.get(0)?,
        uuid: r.get(1)?,
        name: r.get(2)?,
        label: r.get(3)?,
        definition_json: r.get(4)?,
        planned_steps: u32::try_from(r.get::<_, i64>(5)?).unwrap_or(0),
        started_at: r.get(6)?,
        finished_at: r.get(7)?,
        status: r.get(8)?,
        summary_json: r.get(9)?,
        crash: crash_json.and_then(|j| serde_json::from_str(&j).ok()),
    })
}

impl Store {
    /// Insert a running suite (status NULL, started_at = now RFC3339, owner = this store's owner identity).
    pub fn begin_suite(&mut self, s: &NewSuite) -> Result<SuiteId, StoreError> {
        self.conn.execute(
            "INSERT INTO suites(uuid, name, label, definition_json, planned_steps, started_at, owner_pid, owner_created)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                s.uuid,
                s.name,
                s.label,
                s.definition_json,
                i64::from(s.planned_steps),
                chrono::Utc::now().to_rfc3339(),
                self.owner.map(|o| i64::from(o.pid)),
                self.owner.map(|o| o.created as i64),
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Set status (enum_str of RunStatus), summary_json and finished_at = now, only while status IS NULL.
    /// Returns whether a row changed (false: unknown id or already finished/interrupted).
    pub fn finish_suite(
        &mut self,
        id: SuiteId,
        status: engine::RunStatus,
        summary_json: &str,
    ) -> Result<bool, StoreError> {
        let n = self.conn.execute(
            "UPDATE suites SET status = ?1, summary_json = ?2, finished_at = ?3 WHERE id = ?4 AND status IS NULL",
            params![enum_str(&status)?, summary_json, chrono::Utc::now().to_rfc3339(), id],
        )?;
        Ok(n == 1)
    }

    /// A recorder whose run row gets suite_id = suite, suite_step = step (1-based).
    pub fn recorder_for_suite(&mut self, suite: SuiteId, step: u32) -> Recorder<'_> {
        self.recorder_with(Some((suite, step)))
    }

    /// One suite; `StoreError::SuiteNotFound(id)` if absent.
    pub fn get_suite(&self, id: SuiteId) -> Result<SuiteRow, StoreError> {
        use rusqlite::OptionalExtension;
        self.conn
            .query_row(&format!("SELECT {SUITE_COLS} FROM suites WHERE id = ?1"), params![id], row_to_suite)
            .optional()?
            .ok_or(StoreError::SuiteNotFound(id))
    }

    /// Most recent first (ORDER BY id DESC LIMIT ?).
    pub fn list_suites(&self, limit: u32) -> Result<Vec<SuiteRow>, StoreError> {
        let mut st =
            self.conn.prepare(&format!("SELECT {SUITE_COLS} FROM suites ORDER BY id DESC LIMIT ?1"))?;
        let rows = st.query_map(params![i64::from(limit)], row_to_suite)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// The suite's runs as (suite_step, row), ORDER BY suite_step, id. Same RunRow mapping as `list_runs`.
    pub fn suite_runs(&self, id: SuiteId) -> Result<Vec<(u32, RunRow)>, StoreError> {
        let mut st = self.conn.prepare(
            "SELECT id, uuid, workload_id, mode, label, started_at, status, summary_json, suite_step FROM runs \
             WHERE suite_id = ?1 ORDER BY suite_step, id",
        )?;
        let rows = st.query_map(params![id], |r| {
            let row = row_to_run(r)?;
            let step = u32::try_from(r.get::<_, i64>(8)?).unwrap_or(0);
            Ok((step, row))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_suite_missing_is_suite_not_found() {
        let store = Store::open_in_memory().unwrap();
        let err = store.get_suite(999).unwrap_err();
        assert!(matches!(err, StoreError::SuiteNotFound(999)));
        assert_eq!(err.to_string(), "suite 999 not found");
        // A missing run keeps its own wording.
        assert_eq!(store.summary(999).unwrap_err().to_string(), "run 999 not found");
    }
}
