//! "Failures by preceding idle": verify failures and workload errors counted per scheduled idle length of an
//! idle <-> load run, built once so the CLI, exported reports and the GUI print the same text.
//!
//! The engine appends " (load window after N ms idle)" (N = the measured idle) to the detail of a failure in any load
//! window after the first idle of a repeat, and marks the first successful iteration after each idle with the extra
//! metric `idle_before`. The measured idle is never shorter than the scheduled one and can be much longer, so it is
//! not bucketed by value: the window index is rebuilt by counting the idles of each (repeat, worker).

use crate::{RunId, Store, StoreError};
use engine::RunEvent;
use rusqlite::params;
use std::collections::BTreeMap;

/// Text before the measured idle in the failure suffix.
const SUFFIX_OPEN: &str = "(load window after ";
/// Text after the measured idle in the failure suffix.
const SUFFIX_CLOSE: &str = " ms idle)";

/// One `idle_before` value: the first successful iteration of `worker` after an idle.
#[derive(Clone, Debug, PartialEq)]
pub struct IdleMark {
    pub repeat: u32,
    pub worker: u32,
    /// Start of the iteration, nanoseconds since run start.
    pub t_ns: u64,
    /// Measured idle of that worker, milliseconds.
    pub ms: f64,
}

/// Kind of a counted failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    Verify,
    Workload,
}

/// One verify failure or workload error. `idle_ms` = the number parsed from its "(load window after N ms idle)" suffix.
#[derive(Clone, Debug, PartialEq)]
pub struct FailureMark {
    pub repeat: u32,
    pub worker: u32,
    pub t_ns: u64,
    pub kind: FailureKind,
    pub idle_ms: Option<f64>,
}

/// Counts of one scheduled idle length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdleFailureRow {
    /// Scheduled idle length, milliseconds.
    pub idle_ms: u64,
    /// Load windows that followed this idle length, summed over the repeats.
    pub windows: u64,
    pub verify: u64,
    pub workload: u64,
}

/// The "Failures by preceding idle" section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdleFailures {
    /// One row per distinct scheduled idle length, ascending by idle_ms.
    pub rows: Vec<IdleFailureRow>,
    /// Failures without an idle suffix (first load window of a repeat, setup errors, verify crashes).
    pub without_idle: u64,
    /// The run has at least one non-preexisting hardware error.
    pub hardware_errors: bool,
}

/// "1 failure" / "3 failures".
fn counted(n: u64, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

impl IdleFailures {
    /// Section heading, shown by every renderer.
    pub const HEADING: &'static str = "Failures by preceding idle";

    /// Section lines, no indentation, no heading.
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.rows.len() + 2);
        for r in &self.rows {
            let d = idle_label(r.idle_ms);
            let w = counted(r.windows, "load window", "load windows");
            let n = r.verify + r.workload;
            if n == 0 {
                out.push(format!("after {d} idle: no failures in {w}"));
                continue;
            }
            let mut parts: Vec<String> = Vec::new();
            if r.verify > 0 {
                parts.push(format!("{} verify", r.verify));
            }
            if r.workload > 0 {
                parts.push(counted(r.workload, "workload error", "workload errors"));
            }
            out.push(format!("after {d} idle: {} in {w} ({})", counted(n, "failure", "failures"), parts.join(", ")));
        }
        if self.without_idle > 0 {
            let n = counted(self.without_idle, "failure", "failures");
            out.push(format!("no idle before (first load window or setup): {n}"));
        }
        if self.hardware_errors {
            out.push(
                "Hardware errors are not split by idle: Windows reports them too late to tell the load window.".into(),
            );
        }
        out
    }
}

/// "2 ms", "2 s", "1.5 s": v < 1000 gives "{v} ms"; a multiple of 1000 gives "{v/1000} s"; else "{v/1000.0} s".
pub fn idle_label(v: u64) -> String {
    if v < 1000 {
        format!("{v} ms")
    } else if v.is_multiple_of(1000) {
        format!("{} s", v / 1000)
    } else {
        format!("{} s", v as f64 / 1000.0)
    }
}

/// Number N of the LAST " (load window after N ms idle)" in `text`; None when absent or N does not parse as f64.
pub fn parse_idle_suffix(text: &str) -> Option<f64> {
    let at = text.rfind(SUFFIX_OPEN)?;
    let rest = &text[at + SUFFIX_OPEN.len()..];
    let end = rest.find(SUFFIX_CLOSE)?;
    rest[..end].trim().parse::<f64>().ok()
}

/// Pure computation. None when `schedule_idle_ms` is empty or no failure has `idle_ms: Some(_)`.
///
/// A failure with a suffix is placed in the window of the worker's latest `idle_before` mark at or before it when the
/// suffix equals that mark (rounded to whole ms); otherwise the worker failed before its first successful iteration
/// after the next idle, so the window is the one after the marks seen so far.
pub fn idle_failures(
    schedule_idle_ms: &[u64],
    idles: &[IdleMark],
    failures: &[FailureMark],
    hardware_errors: bool,
) -> Option<IdleFailures> {
    let len = schedule_idle_ms.len();
    if len == 0 || !failures.iter().any(|f| f.idle_ms.is_some()) {
        return None;
    }
    let mut distinct = schedule_idle_ms.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let mut rows: Vec<IdleFailureRow> =
        distinct.iter().map(|&idle_ms| IdleFailureRow { idle_ms, windows: 0, verify: 0, workload: 0 }).collect();
    let row_of = |k: usize| distinct.binary_search(&schedule_idle_ms[k % len]).unwrap_or_default();

    // (repeat, worker) -> (t_ns, ms) ascending by t_ns.
    let mut groups: BTreeMap<(u32, u32), Vec<(u64, f64)>> = BTreeMap::new();
    for m in idles {
        groups.entry((m.repeat, m.worker)).or_default().push((m.t_ns, m.ms));
    }
    // Load windows seen per repeat: the most any worker reached.
    let mut windows: BTreeMap<u32, usize> = BTreeMap::new();
    for (&(repeat, _), marks) in &mut groups {
        marks.sort_by_key(|m| m.0);
        let k = windows.entry(repeat).or_default();
        *k = (*k).max(marks.len());
    }

    let mut without_idle = 0u64;
    for f in failures {
        let Some(s) = f.idle_ms else {
            without_idle += 1;
            windows.entry(f.repeat).or_default();
            continue;
        };
        let marks = groups.get(&(f.repeat, f.worker)).map_or(&[][..], Vec::as_slice);
        let n = marks.partition_point(|m| m.0 <= f.t_ns);
        let same_window = n > 0 && format!("{:.0}", marks[n - 1].1) == format!("{s:.0}");
        let k = if same_window { n - 1 } else { n };
        let row = &mut rows[row_of(k)];
        match f.kind {
            FailureKind::Verify => row.verify += 1,
            FailureKind::Workload => row.workload += 1,
        }
        let reached = windows.entry(f.repeat).or_default();
        *reached = (*reached).max(k + 1);
    }

    for &k_r in windows.values() {
        for k in 0..k_r {
            rows[row_of(k)].windows += 1;
        }
    }
    Some(IdleFailures { rows, without_idle, hardware_errors })
}

/// The `idle_before` value of one stored `extra_json`, if it is a JSON array holding that metric with a number.
fn idle_before_of(json: &str) -> Option<f64> {
    let serde_json::Value::Array(items) = serde_json::from_str::<serde_json::Value>(json).ok()? else { return None };
    items
        .iter()
        .find(|it| it.get("name").and_then(|n| n.as_str()) == Some(engine::IDLE_BEFORE_METRIC))?
        .get("value")?
        .as_f64()
}

impl Store {
    /// The run's "Failures by preceding idle" section. Reads the schedule from the stored spec, the failure events and
    /// the `idle_before` values. `Ok(None)` when the run has no `load_schedule` or no failure carries an idle suffix
    /// (then the iterations are not scanned).
    /// Cost: scans the run's iteration rows (SQL-prefiltered) — call off the UI thread, once per run.
    pub fn idle_failures(&self, id: RunId) -> Result<Option<IdleFailures>, StoreError> {
        let (spec_json, _) = self.run_config(id)?;
        let Ok(spec) = serde_json::from_str::<serde_json::Value>(&spec_json) else { return Ok(None) };
        let schedule: Vec<u64> = spec["load_schedule"]["idle_ms"]
            .as_array()
            .map(|a| a.iter().filter_map(serde_json::Value::as_u64).collect())
            .unwrap_or_default();
        if schedule.is_empty() {
            return Ok(None);
        }

        let mut failures: Vec<FailureMark> = Vec::new();
        let mut hardware_errors = false;
        for ev in self.events(id)? {
            if !matches!(ev.kind.as_str(), "verify_failed" | "workload_error" | "hardware_error") {
                continue;
            }
            let Ok(parsed) = serde_json::from_str::<RunEvent>(&ev.detail_json) else { continue };
            match parsed {
                RunEvent::VerifyFailed { repeat, worker, t_ns, detail, .. } => failures.push(FailureMark {
                    repeat,
                    worker,
                    t_ns,
                    kind: FailureKind::Verify,
                    idle_ms: parse_idle_suffix(&detail),
                }),
                RunEvent::WorkloadError { repeat, worker, t_ns, error, .. } => failures.push(FailureMark {
                    repeat,
                    worker,
                    t_ns,
                    kind: FailureKind::Workload,
                    idle_ms: parse_idle_suffix(&error.message),
                }),
                RunEvent::HardwareError { error, .. } => hardware_errors |= !error.preexisting,
                _ => {}
            }
        }
        if !failures.iter().any(|f| f.idle_ms.is_some()) {
            return Ok(None);
        }

        let mut st = self.conn.prepare(
            "SELECT repeat, worker, t_start_ns, extra_json FROM iterations \
             WHERE run_id = ?1 AND extra_json IS NOT NULL AND extra_json LIKE '%\"idle_before\"%' \
             ORDER BY repeat, worker, idx",
        )?;
        let rows = st.query_map(params![id], |r| {
            Ok((r.get::<_, u32>(0)?, r.get::<_, u32>(1)?, r.get::<_, i64>(2)?, r.get::<_, String>(3)?))
        })?;
        let mut idles: Vec<IdleMark> = Vec::new();
        for row in rows {
            let (repeat, worker, t_start_ns, json) = row?;
            let Some(ms) = idle_before_of(&json) else { continue };
            idles.push(IdleMark { repeat, worker, t_ns: u64::try_from(t_start_ns).unwrap_or(0), ms });
        }
        Ok(idle_failures(&schedule, &idles, &failures, hardware_errors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCHEDULE: [u64; 4] = [2, 20, 200, 2000];

    /// `n` idles of one worker: marks at t = 1000, 2000, ... with measured idles that never match the schedule.
    fn marks(repeat: u32, worker: u32, n: usize) -> Vec<IdleMark> {
        (0..n)
            .map(|i| IdleMark { repeat, worker, t_ns: (i as u64 + 1) * 1000, ms: 45.0 + i as f64 * 3.0 })
            .collect()
    }

    fn fail(repeat: u32, worker: u32, t_ns: u64, kind: FailureKind, idle_ms: Option<f64>) -> FailureMark {
        FailureMark { repeat, worker, t_ns, kind, idle_ms }
    }

    fn row(idle_ms: u64, windows: u64, verify: u64, workload: u64) -> IdleFailureRow {
        IdleFailureRow { idle_ms, windows, verify, workload }
    }

    #[test]
    fn no_failures_gives_none() {
        assert_eq!(idle_failures(&SCHEDULE, &marks(0, 0, 4), &[], false), None);
    }

    #[test]
    fn failures_without_suffix_only_give_none() {
        let f = [fail(0, 0, 1500, FailureKind::Verify, None), fail(0, 1, 1500, FailureKind::Workload, None)];
        assert_eq!(idle_failures(&SCHEDULE, &marks(0, 0, 4), &f, true), None);
    }

    #[test]
    fn empty_schedule_gives_none() {
        let f = [fail(0, 0, 1500, FailureKind::Verify, Some(45.0))];
        assert_eq!(idle_failures(&[], &marks(0, 0, 4), &f, false), None);
    }

    #[test]
    fn verify_failure_in_the_window_of_its_last_mark() {
        let mut idles = marks(0, 0, 8);
        idles.extend(marks(0, 1, 8));
        // Worker 1 failed in the window of its 8th idle (k = 7 -> 2000 ms); the suffix equals that mark.
        let last = idles.iter().rfind(|m| m.worker == 1).cloned().expect("mark");
        let f = [fail(0, 1, last.t_ns + 10, FailureKind::Verify, Some(last.ms))];
        let r = idle_failures(&SCHEDULE, &idles, &f, false).expect("section");
        assert_eq!(r.rows, vec![row(2, 2, 0, 0), row(20, 2, 0, 0), row(200, 2, 0, 0), row(2000, 2, 1, 0)]);
        assert_eq!(r.without_idle, 0);
        assert!(!r.hardware_errors);
    }

    #[test]
    fn failure_on_the_first_iteration_after_an_idle_counts_in_the_next_window() {
        let mut idles = marks(0, 0, 3);
        idles.extend(marks(0, 1, 3));
        // Worker 0 failed in the window after its 3rd mark's window, before any iteration: suffix 999 matches no mark.
        let f = [fail(0, 0, 3500, FailureKind::Workload, Some(999.0))];
        let r = idle_failures(&SCHEDULE, &idles, &f, false).expect("section");
        // k = 3 -> 2000 ms, and the repeat has 4 windows now (one per length).
        assert_eq!(r.rows, vec![row(2, 1, 0, 0), row(20, 1, 0, 0), row(200, 1, 0, 0), row(2000, 1, 0, 1)]);
    }

    #[test]
    fn suffix_not_matching_the_last_mark_counts_in_the_next_window() {
        // The core-cycle hop verify runs right after an idle, before that window's first iteration.
        let idles = marks(0, 0, 2);
        let f = [fail(0, 0, 2500, FailureKind::Verify, Some(777.0))];
        let r = idle_failures(&SCHEDULE, &idles, &f, false).expect("section");
        // n = 2 marks seen, none matches: k = 2 -> 200 ms; 3 windows reached.
        assert_eq!(r.rows, vec![row(2, 1, 0, 0), row(20, 1, 0, 0), row(200, 1, 1, 0), row(2000, 0, 0, 0)]);
    }

    #[test]
    fn failure_before_any_mark_counts_in_the_first_window_after_an_idle() {
        let f = [fail(0, 0, 500, FailureKind::Workload, Some(30.0))];
        let r = idle_failures(&SCHEDULE, &marks(0, 0, 2), &f, false).expect("section");
        assert_eq!(r.rows[0], row(2, 1, 0, 1));
    }

    #[test]
    fn repeats_restart_the_cycle_and_add_up_windows() {
        let mut idles = marks(0, 0, 4);
        idles.extend(marks(1, 0, 5));
        let f = [fail(1, 0, 5500, FailureKind::Verify, Some(57.0))];
        let r = idle_failures(&SCHEDULE, &idles, &f, false).expect("section");
        // 5th mark of repeat 1 is 45 + 12 = 57 ms: k = 4 -> 2 ms. Windows: repeat 0 has 4, repeat 1 has 5.
        assert_eq!(r.rows, vec![row(2, 3, 1, 0), row(20, 2, 0, 0), row(200, 2, 0, 0), row(2000, 2, 0, 0)]);
    }

    #[test]
    fn duplicate_schedule_entries_merge_into_one_row() {
        let idles = marks(0, 0, 3);
        let f = [fail(0, 0, 3500, FailureKind::Verify, Some(51.0))];
        let r = idle_failures(&[200, 200], &idles, &f, false).expect("section");
        assert_eq!(r.rows, vec![row(200, 3, 1, 0)]);
    }

    #[test]
    fn unsorted_schedule_gives_ascending_rows_but_keeps_the_cycle_order() {
        let idles = marks(0, 0, 2);
        let f = [fail(0, 0, 2500, FailureKind::Verify, Some(48.0))];
        // Cycle order 2000, 2: k = 1 -> 2 ms.
        let r = idle_failures(&[2000, 2], &idles, &f, false).expect("section");
        assert_eq!(r.rows, vec![row(2, 1, 1, 0), row(2000, 1, 0, 0)]);
    }

    #[test]
    fn without_idle_and_hardware_lines() {
        let f = [
            fail(0, 0, 500, FailureKind::Verify, None),
            fail(0, 1, 600, FailureKind::Workload, None),
            fail(0, 0, 1500, FailureKind::Verify, Some(45.0)),
        ];
        let r = idle_failures(&[2], &marks(0, 0, 1), &f, true).expect("section");
        assert_eq!(r.without_idle, 2);
        assert!(r.hardware_errors);
        assert_eq!(
            r.lines(),
            vec![
                "after 2 ms idle: 1 failure in 1 load window (1 verify)",
                "no idle before (first load window or setup): 2 failures",
                "Hardware errors are not split by idle: Windows reports them too late to tell the load window.",
            ]
        );
        let one = IdleFailures { rows: vec![row(2, 1, 0, 0)], without_idle: 1, hardware_errors: false };
        assert_eq!(
            one.lines(),
            vec![
                "after 2 ms idle: no failures in 1 load window",
                "no idle before (first load window or setup): 1 failure",
            ]
        );
    }

    #[test]
    fn lines_text_with_plurals() {
        let r = IdleFailures {
            rows: vec![
                row(2, 120, 0, 0),
                row(20, 1, 1, 0),
                row(1500, 5, 0, 1),
                row(2000, 120, 2, 1),
                row(3000, 0, 0, 2),
            ],
            without_idle: 0,
            hardware_errors: false,
        };
        assert_eq!(
            r.lines(),
            vec![
                "after 2 ms idle: no failures in 120 load windows",
                "after 20 ms idle: 1 failure in 1 load window (1 verify)",
                "after 1.5 s idle: 1 failure in 5 load windows (1 workload error)",
                "after 2 s idle: 3 failures in 120 load windows (2 verify, 1 workload error)",
                "after 3 s idle: 2 failures in 0 load windows (2 workload errors)",
            ]
        );
        assert_eq!(IdleFailures::HEADING, "Failures by preceding idle");
    }

    #[test]
    fn idle_labels() {
        assert_eq!(idle_label(2), "2 ms");
        assert_eq!(idle_label(999), "999 ms");
        assert_eq!(idle_label(1000), "1 s");
        assert_eq!(idle_label(2000), "2 s");
        assert_eq!(idle_label(1500), "1.5 s");
    }

    #[test]
    fn parse_suffix_cases() {
        assert_eq!(parse_idle_suffix("3 errors"), None);
        assert_eq!(parse_idle_suffix("x (load window after 123 ms idle)"), Some(123.0));
        assert_eq!(parse_idle_suffix("x (load window after 1234 ms idle)"), Some(1234.0));
        assert_eq!(parse_idle_suffix("a (load window after 5 ms idle) b (load window after 9 ms idle)"), Some(9.0));
        assert_eq!(parse_idle_suffix("worker panicked: x (load window after 7 ms idle)"), Some(7.0));
        assert_eq!(parse_idle_suffix("x (load window after many ms idle)"), None);
        assert_eq!(parse_idle_suffix("x (load window after 5"), None);
    }
}
