//! Suites: begin/finish/list/read, run <-> suite step link, suite crash sweep.
use chrono::{DateTime, Duration, TimeZone, Utc};
use engine::{RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use platform::{Liveness, ProcessIdentity};
use serde_json::json;
use std::collections::HashMap;
use store::{CrashProbe, InterruptCause, NewSuite, Store, StoreError};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

fn descriptor() -> Descriptor {
    Descriptor {
        id: "test.mem".into(),
        version: "1".into(),
        class: WorkloadClass::Memory,
        name: "mock".into(),
        description: "mock".into(),
        stresses: Vec::new(),
        params_schema: json!({"type": "object"}),
        default_params: json!({}),
        ops_unit: "ops".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

fn started(label: &str, at: DateTime<Utc>) -> RunEvent {
    let mut spec = RunSpec::new("test.mem", Mode::Bench);
    spec.label = Some(label.into());
    RunEvent::Started {
        run_id: uuid::Uuid::new_v4(),
        started_at: at,
        spec,
        descriptor: descriptor(),
        resolved_params: json!({}),
        threads: 1,
        channels: Vec::new(),
        system: SystemInfo::default(),
        affinity: Vec::new(),
        cycle: Vec::new(),
    }
}

fn finished() -> RunEvent {
    RunEvent::Finished(RunSummary {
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
    })
}

struct FakeProbe {
    boot: Option<DateTime<Utc>>,
    live: HashMap<u32, Liveness>,
}

impl CrashProbe for FakeProbe {
    fn liveness(&self, owner: &ProcessIdentity) -> Liveness {
        self.live.get(&owner.pid).copied().unwrap_or(Liveness::Unknown)
    }
    fn boot_time(&self) -> Option<DateTime<Utc>> {
        self.boot
    }
}

fn new_suite(name: &str, label: Option<&str>, steps: u32) -> NewSuite {
    NewSuite {
        uuid: uuid::Uuid::new_v4().to_string(),
        name: name.into(),
        label: label.map(str::to_string),
        definition_json: format!("{{\"name\":\"{name}\"}}"),
        planned_steps: steps,
    }
}

fn record_step(store: &mut Store, suite: i64, step: u32, label: &str) -> i64 {
    let mut rec = store.recorder_for_suite(suite, step);
    let id = rec.record(&started(label, Utc::now())).unwrap().unwrap();
    rec.record(&finished()).unwrap();
    rec.finish().unwrap();
    id
}

#[test]
fn begin_suite_round_trips() {
    let mut store = Store::open_in_memory().unwrap();
    let a = store.begin_suite(&new_suite("burn", None, 3)).unwrap();
    let new = new_suite("soak", Some("lab"), 5);
    let b = store.begin_suite(&new).unwrap();
    assert_ne!(a, b);
    let row = store.get_suite(a).unwrap();
    assert_eq!((row.id, row.name.as_str(), row.label.clone(), row.planned_steps), (a, "burn", None, 3));
    assert!(row.status.is_none() && row.finished_at.is_none() && row.summary_json.is_none() && row.crash.is_none());
    assert!(DateTime::parse_from_rfc3339(&row.started_at).is_ok());
    let row = store.get_suite(b).unwrap();
    assert_eq!(row.uuid, new.uuid);
    assert_eq!(row.label.as_deref(), Some("lab"));
    assert_eq!(row.definition_json, new.definition_json);
    assert_eq!(row.planned_steps, 5);
}

#[test]
fn finish_suite_sets_status_once() {
    let mut store = Store::open_in_memory().unwrap();
    let a = store.begin_suite(&new_suite("a", None, 1)).unwrap();
    let b = store.begin_suite(&new_suite("b", None, 1)).unwrap();
    assert!(store.finish_suite(a, RunStatus::Completed, "{\"ok\":1}").unwrap());
    let row = store.get_suite(a).unwrap();
    assert_eq!(row.status.as_deref(), Some("completed"));
    assert_eq!(row.summary_json.as_deref(), Some("{\"ok\":1}"));
    let at = row.finished_at.clone();
    assert!(at.is_some());
    assert!(!store.finish_suite(a, RunStatus::Aborted, "{\"ok\":2}").unwrap());
    let row = store.get_suite(a).unwrap();
    assert_eq!((row.status.as_deref(), row.summary_json.as_deref()), (Some("completed"), Some("{\"ok\":1}")));
    assert_eq!(row.finished_at, at);
    assert!(store.finish_suite(b, RunStatus::Aborted, "{}").unwrap());
    assert_eq!(store.get_suite(b).unwrap().status.as_deref(), Some("aborted"));
    assert!(!store.finish_suite(999, RunStatus::Completed, "{}").unwrap());
}

#[test]
fn suite_runs_are_linked_and_ordered() {
    let mut store = Store::open_in_memory().unwrap();
    let suite = store.begin_suite(&new_suite("s", None, 2)).unwrap();
    let other = store.begin_suite(&new_suite("o", None, 1)).unwrap();
    // Recorded out of step order on purpose.
    let second = record_step(&mut store, suite, 2, "step2");
    let first = record_step(&mut store, suite, 1, "step1");
    let plain = {
        let mut rec = store.recorder();
        let id = rec.record(&started("plain", Utc::now())).unwrap().unwrap();
        rec.record(&finished()).unwrap();
        id
    };
    let elsewhere = record_step(&mut store, other, 1, "elsewhere");
    let runs = store.suite_runs(suite).unwrap();
    let got: Vec<(u32, i64, Option<String>)> = runs.iter().map(|(s, r)| (*s, r.id, r.label.clone())).collect();
    assert_eq!(got, vec![(1, first, Some("step1".into())), (2, second, Some("step2".into()))]);
    assert!(runs.iter().all(|(_, r)| r.id != plain && r.id != elsewhere));
    assert_eq!(store.suite_runs(other).unwrap().len(), 1);
    assert!(store.suite_runs(999).unwrap().is_empty());
    assert_eq!(store.list_runs(10).unwrap().len(), 4);
}

#[test]
fn list_suites_newest_first_and_limited() {
    let mut store = Store::open_in_memory().unwrap();
    let ids: Vec<i64> = (0..3).map(|i| store.begin_suite(&new_suite(&format!("s{i}"), None, 1)).unwrap()).collect();
    let all = store.list_suites(10).unwrap();
    assert_eq!(all.iter().map(|s| s.id).collect::<Vec<_>>(), vec![ids[2], ids[1], ids[0]]);
    let two = store.list_suites(2).unwrap();
    assert_eq!(two.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), vec!["s2", "s1"]);
}

#[test]
fn get_suite_missing_is_suite_not_found() {
    let store = Store::open_in_memory().unwrap();
    let err = store.get_suite(999).unwrap_err();
    assert!(matches!(err, StoreError::SuiteNotFound(999)));
    assert_eq!(err.to_string(), "suite 999 not found");
}

const B: ProcessIdentity = ProcessIdentity { pid: 12, created: 12 };

fn boot() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).unwrap()
}

/// Owner A started an hour after boot (FILETIME), so a Dead A means ProcessExit, not SystemRestart.
fn owner_a() -> ProcessIdentity {
    let t = boot() + Duration::hours(1);
    ProcessIdentity { pid: 11, created: ((t.timestamp() + 11_644_473_600) as u64) * 10_000_000 }
}

/// A suite owned by A with one unfinished step run started at `at`; the store is then process B. Returns the suite id.
fn suite_left_by_a(store: &mut Store, at: DateTime<Utc>) -> i64 {
    store.set_owner(Some(owner_a()));
    let suite = store.begin_suite(&new_suite("s", None, 2)).unwrap();
    let mut rec = store.recorder_for_suite(suite, 1);
    rec.record(&started("step", at)).unwrap().unwrap();
    std::mem::forget(rec);
    store.set_owner(Some(B));
    suite
}

#[test]
fn sweep_marks_suite_of_dead_owner_interrupted() {
    let mut store = Store::open_in_memory().unwrap();
    let at = boot() + Duration::hours(1);
    let suite = suite_left_by_a(&mut store, at);
    let probe = FakeProbe { boot: Some(boot()), live: HashMap::from([(owner_a().pid, Liveness::Dead)]) };
    let found = store.reconcile_interrupted_suites(&probe).unwrap();
    assert_eq!(found.len(), 1);
    let f = &found[0];
    assert_eq!((f.id, f.name.as_str()), (suite, "s"));
    assert_eq!(f.report.cause, InterruptCause::ProcessExit);
    assert_eq!(f.report.last_activity_at, Some(at.to_rfc3339()));
    assert!(f.report.boot_time.is_some());
    let row = store.get_suite(suite).unwrap();
    assert_eq!(row.status.as_deref(), Some("interrupted"));
    assert_eq!(row.crash.as_ref(), Some(&f.report));
    assert_eq!(f.started_at, row.started_at);
    // Idempotent: nothing left to mark, and finishing an interrupted suite is refused.
    assert!(store.reconcile_interrupted_suites(&probe).unwrap().is_empty());
    assert!(!store.finish_suite(suite, RunStatus::Completed, "{}").unwrap());
}

#[test]
fn sweep_leaves_other_suites_alone() {
    let at = boot() + Duration::hours(1);
    let dead = |pid| FakeProbe { boot: Some(boot()), live: HashMap::from([(pid, Liveness::Dead)]) };
    // Alive owner.
    let mut store = Store::open_in_memory().unwrap();
    let alive = suite_left_by_a(&mut store, at);
    let probe = FakeProbe { boot: Some(boot()), live: HashMap::from([(owner_a().pid, Liveness::Alive)]) };
    assert!(store.reconcile_interrupted_suites(&probe).unwrap().is_empty());
    assert_eq!(store.get_suite(alive).unwrap().status, None);
    // The sweeping process's own suite, even if the probe says dead.
    let mut store = Store::open_in_memory().unwrap();
    store.set_owner(Some(owner_a()));
    let mine = store.begin_suite(&new_suite("mine", None, 1)).unwrap();
    assert!(store.reconcile_interrupted_suites(&dead(owner_a().pid)).unwrap().is_empty());
    assert_eq!(store.get_suite(mine).unwrap().status, None);
    // A finished suite.
    let mut store = Store::open_in_memory().unwrap();
    let done = suite_left_by_a(&mut store, at);
    assert!(store.finish_suite(done, RunStatus::Completed, "{}").unwrap());
    assert!(store.reconcile_interrupted_suites(&dead(owner_a().pid)).unwrap().is_empty());
    assert_eq!(store.get_suite(done).unwrap().status.as_deref(), Some("completed"));
}

#[test]
fn run_with_unknown_suite_is_rejected() {
    let mut store = Store::open_in_memory().unwrap();
    let mut rec = store.recorder_for_suite(999, 1);
    assert!(rec.record(&started("orphan", Utc::now())).is_err());
}
