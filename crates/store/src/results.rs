//! The `result.*` value lines of a run (storage.sustained plateau/cliff, gpu.pcie transfer rates, ...), built once so
//! the CLI, exported run reports and the GUI print the same text.

use crate::{RunId, Store, StoreError};
use rusqlite::params;
use std::collections::BTreeMap;
use workload_api::Metric;

/// Metric name prefix that marks a value as a run result.
const RESULT_PREFIX: &str = "result.";

/// One `result.*` value of one worker, the last one that worker reported in its repeat.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultValue {
    pub worker: u32,
    /// Metric name without the "result." prefix, e.g. "plateau_mibs".
    pub name: String,
    pub value: f64,
    /// Unit as emitted; may be empty.
    pub unit: String,
}

/// The `result.*` values of one repeat: per worker, the latest iteration's `result.*` values in emitted order, plus
/// the earlier names that iteration lacks (a later iteration that lacks a name does not erase it). Workers
/// ascending.
#[derive(Debug, Clone, PartialEq)]
pub struct RepeatResults {
    /// 0-based repeat index.
    pub repeat: u32,
    pub values: Vec<ResultValue>,
}

impl ResultValue {
    /// "{name} = {value:.2}" plus " {unit}" when the unit is non-empty, e.g. "plateau_mibs = 3120.50 MiB/s".
    pub fn text(&self) -> String {
        if self.unit.is_empty() {
            format!("{} = {:.2}", self.name, self.value)
        } else {
            format!("{} = {:.2} {}", self.name, self.value, self.unit)
        }
    }
}

impl RepeatResults {
    /// Shared display heading "Repeat {repeat+1}" (reports, GUI). The CLI keeps its own "results (repeat N):".
    pub fn heading(&self) -> String {
        format!("Repeat {}", self.repeat + 1)
    }

    /// One line per value: "worker {w} " + text() when more than one distinct worker has values in this repeat,
    /// otherwise text() alone. No leading indentation.
    pub fn lines(&self) -> Vec<String> {
        let first = self.values.first().map(|v| v.worker);
        let several = self.values.iter().any(|v| Some(v.worker) != first);
        self.values
            .iter()
            .map(|v| if several { format!("worker {} {}", v.worker, v.text()) } else { v.text() })
            .collect()
    }
}

/// Build from the result metrics per (repeat, worker), as the CLI collects them live (see
/// [`merge_iteration_results`]: the latest iteration's values in emitted order, plus earlier names it lacks).
/// Metrics whose name does not start with "result." are ignored; an entry left empty is skipped; repeats with no
/// values are omitted.
pub fn results_from_latest(latest: &BTreeMap<(u32, u32), Vec<Metric>>) -> Vec<RepeatResults> {
    let mut out: Vec<RepeatResults> = Vec::new();
    for (&(repeat, worker), metrics) in latest {
        let values = metrics.iter().filter_map(|m| {
            let name = m.name.strip_prefix(RESULT_PREFIX)?;
            Some(ResultValue { worker, name: name.to_string(), value: m.value, unit: m.unit.clone() })
        });
        match out.last_mut() {
            Some(r) if r.repeat == repeat => r.values.extend(values),
            _ => {
                let values: Vec<ResultValue> = values.collect();
                if !values.is_empty() {
                    out.push(RepeatResults { repeat, values });
                }
            }
        }
    }
    out
}

/// Folds one iteration's metrics into the per-worker list of a repeat: the new list is the iteration's `result.*`
/// metrics in emitted order, followed by the earlier names this iteration lacks in their previous order. An iteration
/// without a `result.*` metric leaves the list untouched.
pub fn merge_iteration_results(list: &mut Vec<Metric>, extra: &[Metric]) {
    let mut merged: Vec<Metric> = Vec::new();
    for m in extra.iter().filter(|m| m.name.starts_with(RESULT_PREFIX)) {
        match merged.iter_mut().find(|e| e.name == m.name) {
            Some(e) => *e = m.clone(),
            None => merged.push(m.clone()),
        }
    }
    if merged.is_empty() {
        return;
    }
    let earlier = std::mem::take(list);
    let kept: Vec<Metric> = earlier.into_iter().filter(|e| !merged.iter().any(|m| m.name == e.name)).collect();
    merged.extend(kept);
    *list = merged;
}

/// The metrics of one stored `extra_json`, or None when it is not a JSON array. Elements without a string name are
/// dropped; a missing or null value reads as NaN (serde_json stores non-finite floats as null), a missing unit as "".
fn parse_extra(json: &str) -> Option<Vec<Metric>> {
    let serde_json::Value::Array(items) = serde_json::from_str::<serde_json::Value>(json).ok()? else { return None };
    Some(
        items
            .iter()
            .filter_map(|it| {
                let name = it.get("name")?.as_str()?.to_string();
                let unit = it.get("unit").and_then(|u| u.as_str()).unwrap_or_default().to_string();
                let value = it.get("value").and_then(serde_json::Value::as_f64).unwrap_or(f64::NAN);
                Some(Metric { name, unit, value })
            })
            .collect(),
    )
}

impl Store {
    /// The run's `result.*` values per repeat, read from the stored iterations' extra metrics: per (repeat, worker)
    /// the latest iteration's result values in emitted order, plus earlier names it lacks. Empty when the run has
    /// none. Streams rows; never loads all iterations.
    /// Cost: scans the run's iteration rows (SQL-prefiltered) — call off the UI thread, once per run.
    pub fn run_results(&self, id: RunId) -> Result<Vec<RepeatResults>, StoreError> {
        self.ensure_run(id)?;
        let mut st = self.conn.prepare(
            "SELECT repeat, worker, extra_json FROM iterations \
             WHERE run_id = ?1 AND extra_json IS NOT NULL AND extra_json LIKE '%\"result.%' \
             ORDER BY repeat, worker, idx",
        )?;
        let rows = st.query_map(params![id], |r| Ok((r.get::<_, u32>(0)?, r.get::<_, u32>(1)?, r.get::<_, String>(2)?)))?;
        let mut latest: BTreeMap<(u32, u32), Vec<Metric>> = BTreeMap::new();
        for row in rows {
            let (repeat, worker, json) = row?;
            let Some(metrics) = parse_extra(&json) else { continue };
            if metrics.iter().any(|m| m.name.starts_with(RESULT_PREFIX)) {
                merge_iteration_results(latest.entry((repeat, worker)).or_default(), &metrics);
            }
        }
        Ok(results_from_latest(&latest))
    }

    /// Largest finite value of the iteration extra metric `name` (full name, e.g. "result.nvme_temp_c") over the
    /// whole run, all repeats and workers; `None` when no iteration carries it. Reads iteration rows: call it off the
    /// UI thread.
    pub fn iteration_metric_max(&self, id: RunId, name: &str) -> Result<Option<f64>, StoreError> {
        self.ensure_run(id)?;
        // The LIKE only narrows the rows (`_` and `%` in the name match loosely); the name is matched exactly below.
        let mut st = self.conn.prepare(
            "SELECT extra_json FROM iterations WHERE run_id = ?1 AND extra_json IS NOT NULL AND extra_json LIKE ?2",
        )?;
        let rows = st.query_map(params![id, format!("%\"{name}\"%")], |r| r.get::<_, String>(0))?;
        let mut max: Option<f64> = None;
        for row in rows {
            let Some(metrics) = parse_extra(&row?) else { continue };
            for m in metrics.iter().filter(|m| m.name == name && m.value.is_finite()) {
                max = Some(max.map_or(m.value, |c| c.max(m.value)));
            }
        }
        Ok(max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::{IterationRecord, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
    use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

    fn m(name: &str, value: f64, unit: &str) -> Metric {
        Metric { name: name.into(), unit: unit.into(), value }
    }

    #[test]
    fn single_worker_has_no_prefix() {
        let mut map = BTreeMap::new();
        map.insert((0, 0), vec![m("result.plateau_mibs", 3120.5, "MiB/s"), m("result.cliff_pct", 12.0, "%")]);
        let r = results_from_latest(&map);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].heading(), "Repeat 1");
        assert_eq!(r[0].lines(), vec!["plateau_mibs = 3120.50 MiB/s", "cliff_pct = 12.00 %"]);
    }

    #[test]
    fn two_workers_get_worker_prefix() {
        let mut map = BTreeMap::new();
        map.insert((1, 0), vec![m("result.a", 1.0, "x")]);
        map.insert((1, 3), vec![m("result.a", 2.0, "x")]);
        let r = results_from_latest(&map);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].heading(), "Repeat 2");
        assert_eq!(r[0].lines(), vec!["worker 0 a = 1.00 x", "worker 3 a = 2.00 x"]);
    }

    #[test]
    fn prefix_decided_per_repeat() {
        let mut map = BTreeMap::new();
        map.insert((0, 0), vec![m("result.a", 1.0, "")]);
        map.insert((0, 1), vec![m("result.a", 2.0, "")]);
        map.insert((1, 1), vec![m("result.a", 3.0, "")]);
        let r = results_from_latest(&map);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].lines(), vec!["worker 0 a = 1.00", "worker 1 a = 2.00"]);
        assert_eq!(r[1].lines(), vec!["a = 3.00"]);
    }

    #[test]
    fn non_result_metrics_ignored_and_empty_entries_skipped() {
        let mut map = BTreeMap::new();
        map.insert((0, 0), vec![m("large_pages", 1.0, ""), m("result.a", 1.0, "")]);
        map.insert((0, 1), vec![m("large_pages", 1.0, "")]);
        map.insert((1, 0), Vec::new());
        map.insert((2, 0), vec![m("temp", 40.0, "C")]);
        let r = results_from_latest(&map);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].repeat, 0);
        assert_eq!(r[0].lines(), vec!["a = 1.00"]);
    }

    #[test]
    fn empty_unit_has_no_trailing_space() {
        let v = ResultValue { worker: 0, name: "n".into(), value: 1.0, unit: String::new() };
        assert_eq!(v.text(), "n = 1.00");
        let v = ResultValue { unit: "MiB/s".into(), ..v };
        assert_eq!(v.text(), "n = 1.00 MiB/s");
    }

    fn names(list: &[Metric]) -> Vec<&str> {
        list.iter().map(|e| e.name.as_str()).collect()
    }

    #[test]
    fn merge_follows_the_latest_iterations_order() {
        let mut list = Vec::new();
        let first = [m("result.plateau_mibs", 1.0, "x"), m("result.cliff_detected", 0.0, ""), m("result.write_pass_complete", 0.0, "")];
        merge_iteration_results(&mut list, &first);
        let second = [
            m("large_pages", 1.0, ""),
            m("result.plateau_mibs", 2.0, "x"),
            m("result.cliff_detected", 1.0, ""),
            m("result.cliff_gib", 3.0, "GiB"),
            m("result.post_cliff_mibs", 4.0, "x"),
            m("result.write_pass_complete", 0.0, ""),
        ];
        merge_iteration_results(&mut list, &second);
        assert_eq!(
            names(&list),
            [
                "result.plateau_mibs",
                "result.cliff_detected",
                "result.cliff_gib",
                "result.post_cliff_mibs",
                "result.write_pass_complete"
            ]
        );
        assert_eq!(list[0].value, 2.0);
    }

    #[test]
    fn merge_puts_the_latest_iterations_names_first_and_keeps_the_rest() {
        let mut list = vec![
            m("result.plateau_mibs", 1.0, "x"),
            m("result.cliff_detected", 0.0, ""),
            m("result.write_pass_complete", 0.0, ""),
        ];
        merge_iteration_results(&mut list, &[m("result.nvme_temp_c", 41.0, "C")]);
        assert_eq!(
            names(&list),
            ["result.nvme_temp_c", "result.plateau_mibs", "result.cliff_detected", "result.write_pass_complete"]
        );
        // No result metric: untouched.
        merge_iteration_results(&mut list, &[m("large_pages", 1.0, "")]);
        assert_eq!(list.len(), 4);
    }

    fn start(store: &mut Store) -> (RunId, crate::Recorder<'_>) {
        let descriptor = Descriptor {
            id: "t.res".into(),
            version: "1".into(),
            class: WorkloadClass::Cpu,
            name: "res".into(),
            description: "res".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "op".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        };
        let mut rec = store.recorder();
        let id = rec
            .record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec: RunSpec::new("t.res", Mode::Bench),
                descriptor,
                resolved_params: serde_json::json!({}),
                threads: 2,
                channels: Vec::new(),
                system: SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        (id, rec)
    }

    fn it(repeat: u32, worker: u32, index: u64, extra: Vec<Metric>) -> RunEvent {
        RunEvent::Iteration(IterationRecord {
            repeat,
            worker,
            index,
            t_start_ns: index,
            duration_ns: 1,
            ops: 1,
            bytes: 0,
            extra,
            lp: None,
        })
    }

    fn finish(mut rec: crate::Recorder<'_>) {
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 10,
            iterations: 0,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
    }

    #[test]
    fn run_results_returns_latest_value_per_name() {
        let mut store = Store::open_in_memory().unwrap();
        let (id, mut rec) = start(&mut store);
        rec.record(&it(0, 0, 0, vec![m("result.plateau_mibs", 100.0, "MiB/s"), m("large_pages", 1.0, "")])).unwrap();
        rec.record(&it(0, 0, 1, vec![m("result.plateau_mibs", 3120.5, "MiB/s")])).unwrap();
        // A later iteration with only another result name keeps the earlier plateau and adds the new name.
        rec.record(&it(0, 0, 2, vec![m("result.nvme_temp_c", 41.0, "C")])).unwrap();
        finish(rec);
        let r = store.run_results(id).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].lines(), vec!["nvme_temp_c = 41.00 C", "plateau_mibs = 3120.50 MiB/s"]);
    }

    #[test]
    fn run_results_keeps_the_cliff_metrics_in_emitted_order() {
        let mut store = Store::open_in_memory().unwrap();
        let (id, mut rec) = start(&mut store);
        rec.record(&it(0, 0, 0, vec![m("result.plateau_mibs", 100.0, "MiB/s"), m("result.cliff_detected", 0.0, ""), m("result.write_pass_complete", 0.0, "")])).unwrap();
        rec.record(&it(0, 0, 1, vec![
            m("result.plateau_mibs", 110.0, "MiB/s"),
            m("result.cliff_detected", 1.0, ""),
            m("result.cliff_gib", 12.0, "GiB"),
            m("result.post_cliff_mibs", 50.0, "MiB/s"),
            m("result.write_pass_complete", 0.0, ""),
        ])).unwrap();
        finish(rec);
        let r = store.run_results(id).unwrap();
        assert_eq!(
            r[0].lines(),
            vec![
                "plateau_mibs = 110.00 MiB/s",
                "cliff_detected = 1.00",
                "cliff_gib = 12.00 GiB",
                "post_cliff_mibs = 50.00 MiB/s",
                "write_pass_complete = 0.00"
            ]
        );
    }

    #[test]
    fn run_results_two_workers_and_repeats() {
        let mut store = Store::open_in_memory().unwrap();
        let (id, mut rec) = start(&mut store);
        rec.record(&it(0, 1, 0, vec![m("result.a", 2.0, "")])).unwrap();
        rec.record(&it(0, 0, 0, vec![m("result.a", 1.0, "")])).unwrap();
        rec.record(&it(1, 0, 0, vec![m("result.a", 3.0, "")])).unwrap();
        finish(rec);
        let r = store.run_results(id).unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].lines(), vec!["worker 0 a = 1.00", "worker 1 a = 2.00"]);
        assert_eq!(r[1].heading(), "Repeat 2");
        assert_eq!(r[1].lines(), vec!["a = 3.00"]);
    }

    #[test]
    fn run_results_empty_without_result_metrics() {
        let mut store = Store::open_in_memory().unwrap();
        let (id, mut rec) = start(&mut store);
        rec.record(&it(0, 0, 0, vec![m("large_pages", 1.0, "")])).unwrap();
        rec.record(&it(0, 0, 1, Vec::new())).unwrap();
        finish(rec);
        assert!(store.run_results(id).unwrap().is_empty());
        assert!(matches!(store.run_results(id + 100), Err(StoreError::NotFound(_))));
    }

    #[test]
    fn run_results_skips_unparsable_rows() {
        let mut store = Store::open_in_memory().unwrap();
        let (id, mut rec) = start(&mut store);
        rec.record(&it(0, 0, 0, vec![m("result.a", 1.0, "")])).unwrap();
        rec.record(&it(0, 0, 1, vec![m("result.a", 9.0, "")])).unwrap();
        finish(rec);
        store
            .conn
            .execute(
                "UPDATE iterations SET extra_json = '[{\"name\":\"result.a\",' WHERE run_id = ?1 AND idx = 1",
                params![id],
            )
            .unwrap();
        let r = store.run_results(id).unwrap();
        assert_eq!(r[0].lines(), vec!["a = 1.00"]);
    }
}
