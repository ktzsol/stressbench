//! Interrupted-run marking: recorder finalization, startup sweep, status semantics.
use chrono::{DateTime, Duration, TimeZone, Utc};
use engine::{RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use platform::{Liveness, ProcessIdentity};
use serde_json::json;
use std::collections::HashMap;
use store::compare::{CompareNote, CompareRequest};
use std::sync::Mutex;
use store::{CrashProbe, InterruptCause, PostMortem, PostMortemEvent, RunFilter, Store};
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

fn iteration(index: u64) -> RunEvent {
    RunEvent::Iteration(engine::IterationRecord {
        repeat: 0,
        worker: 0,
        index,
        t_start_ns: index,
        duration_ns: 1,
        ops: 1,
        bytes: 0,
        extra: Vec::new(),
        lp: None,
    })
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

fn status(store: &Store, id: i64) -> Option<String> {
    store.get_run(id).unwrap().row.status
}

fn cause(store: &Store, id: i64) -> InterruptCause {
    store.get_run(id).unwrap().crash.expect("crash report").cause
}

#[test]
fn finish_without_finished_marks_interrupted() {
    let mut store = Store::open_in_memory().unwrap();
    let mut rec = store.recorder();
    let id = rec.record(&started("a", Utc::now())).unwrap().unwrap();
    rec.record(&iteration(0)).unwrap();
    rec.record(&iteration(1)).unwrap();
    rec.finish().unwrap();
    let d = store.get_run(id).unwrap();
    assert_eq!(d.row.status.as_deref(), Some("interrupted"));
    let c = d.crash.as_ref().unwrap();
    assert_eq!(c.cause, InterruptCause::RecorderClosed);
    assert!(c.last_activity_at.is_some()); // heartbeat_at, read at marking time
    assert!(d.summary_json.is_none());
    assert_eq!(store.run_counts(id).unwrap().iterations, 2);
}

#[test]
fn drop_marks_recorder_dropped() {
    let mut store = Store::open_in_memory().unwrap();
    let id = {
        let mut rec = store.recorder();
        rec.record(&started("a", Utc::now())).unwrap().unwrap()
    };
    assert_eq!(status(&store, id).as_deref(), Some("interrupted"));
    assert_eq!(cause(&store, id), InterruptCause::RecorderDropped);
}

#[test]
fn panic_marks_panic() {
    let mut store = Store::open_in_memory().unwrap();
    let mut id = 0;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut rec = store.recorder();
        id = rec.record(&started("a", Utc::now())).unwrap().unwrap();
        panic!("boom");
    }));
    assert!(r.is_err());
    assert_eq!(status(&store, id).as_deref(), Some("interrupted"));
    assert_eq!(cause(&store, id), InterruptCause::Panic);
}

#[test]
fn abandon_records_storage_error() {
    let mut store = Store::open_in_memory().unwrap();
    let mut rec = store.recorder();
    let id = rec.record(&started("a", Utc::now())).unwrap().unwrap();
    rec.abandon("disk full");
    let c = store.get_run(id).unwrap().crash.unwrap();
    assert_eq!(c.cause, InterruptCause::StorageError);
    assert_eq!(c.detail.as_deref(), Some("disk full"));
}

#[test]
fn finished_run_is_not_touched_by_finish_or_drop() {
    let mut store = Store::open_in_memory().unwrap();
    let mut rec = store.recorder();
    let a = rec.record(&started("a", Utc::now())).unwrap().unwrap();
    rec.record(&finished()).unwrap();
    rec.finish().unwrap();
    let b = {
        let mut rec = store.recorder();
        let b = rec.record(&started("b", Utc::now())).unwrap().unwrap();
        rec.record(&finished()).unwrap();
        b
    };
    for id in [a, b] {
        let d = store.get_run(id).unwrap();
        assert_eq!(d.row.status.as_deref(), Some("completed"));
        assert!(d.crash.is_none());
    }
}

struct FakeProbe {
    boot: Option<DateTime<Utc>>,
    live: HashMap<u32, Liveness>,
    pm: Option<PostMortem>,
    pm_calls: Mutex<Vec<(DateTime<Utc>, DateTime<Utc>)>>,
}

impl FakeProbe {
    fn new(boot: Option<DateTime<Utc>>, live: HashMap<u32, Liveness>) -> Self {
        Self { boot, live, pm: None, pm_calls: Mutex::new(Vec::new()) }
    }

    fn calls(&self) -> Vec<(DateTime<Utc>, DateTime<Utc>)> {
        self.pm_calls.lock().unwrap().clone()
    }
}

impl CrashProbe for FakeProbe {
    fn liveness(&self, owner: &ProcessIdentity) -> Liveness {
        self.live.get(&owner.pid).copied().unwrap_or(Liveness::Unknown)
    }
    fn boot_time(&self) -> Option<DateTime<Utc>> {
        self.boot
    }
    fn post_mortem(&self, since: DateTime<Utc>, until: DateTime<Utc>) -> Option<PostMortem> {
        self.pm_calls.lock().unwrap().push((since, until));
        self.pm.clone()
    }
}

fn boot() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).unwrap()
}

fn ft(t: DateTime<Utc>) -> u64 {
    ((t.timestamp() + 11_644_473_600) as u64) * 10_000_000
}

const SWEEPER: ProcessIdentity = ProcessIdentity { pid: 1, created: 1 };

/// Stores a run left unfinished (as after a hard kill) with the given owner; the store is then made a different process.
fn leave_unfinished(store: &mut Store, owner: Option<ProcessIdentity>, started_at: DateTime<Utc>) -> i64 {
    store.set_owner(owner);
    let mut rec = store.recorder();
    let id = rec.record(&started("a", started_at)).unwrap().unwrap();
    std::mem::forget(rec);
    store.set_owner(Some(SWEEPER));
    id
}

fn sweep_one(
    owner: Option<ProcessIdentity>,
    started_at: DateTime<Utc>,
    live: Liveness,
    boot: Option<DateTime<Utc>>,
) -> Option<InterruptCause> {
    let mut store = Store::open_in_memory().unwrap();
    let id = leave_unfinished(&mut store, owner, started_at);
    let live = owner.map(|o| (o.pid, live)).into_iter().collect();
    let found = store.reconcile_interrupted(&FakeProbe::new(boot, live)).unwrap();
    let st = status(&store, id);
    match found.as_slice() {
        [] => {
            assert_eq!(st, None);
            None
        }
        [r] => {
            assert_eq!(r.id, id);
            assert_eq!(st.as_deref(), Some("interrupted"));
            assert_eq!(r.report, store.get_run(id).unwrap().crash.unwrap());
            assert!(r.report.boot_time.is_some() == boot.is_some());
            Some(r.report.cause)
        }
        _ => panic!("more than one run reported"),
    }
}

#[test]
fn sweep_decisions() {
    let after = boot() + Duration::hours(1);
    let before = boot() - Duration::hours(1);
    let o = |t: DateTime<Utc>| Some(ProcessIdentity { pid: 77, created: ft(t) });
    let b = Some(boot());
    // Hard-kill path: only the sweep can mark this row.
    assert_eq!(sweep_one(o(after), after, Liveness::Dead, b), Some(InterruptCause::ProcessExit));
    assert_eq!(sweep_one(o(after), after, Liveness::Alive, b), None);
    assert_eq!(sweep_one(o(after), after, Liveness::Unknown, b), None);
    // Clock-step safety: an Alive owner is never overridden by the boot rule.
    assert_eq!(sweep_one(o(before), after, Liveness::Alive, b), None);
    assert_eq!(sweep_one(o(before), after, Liveness::Dead, b), Some(InterruptCause::SystemRestart));
    assert_eq!(sweep_one(o(before), after, Liveness::Unknown, b), Some(InterruptCause::SystemRestart));
    // Legacy rows without an owner.
    assert_eq!(sweep_one(None, before, Liveness::Unknown, b), Some(InterruptCause::SystemRestart));
    assert_eq!(sweep_one(None, after, Liveness::Unknown, b), None);
    assert_eq!(sweep_one(None, before, Liveness::Unknown, None), None);
    // No boot time: Dead still marks, Unknown does not.
    assert_eq!(sweep_one(o(after), after, Liveness::Dead, None), Some(InterruptCause::ProcessExit));
    assert_eq!(sweep_one(o(after), after, Liveness::Unknown, None), None);
}

#[test]
fn sweep_skips_own_runs_and_is_idempotent() {
    let mut store = Store::open_in_memory().unwrap();
    let own = ProcessIdentity { pid: 5, created: 5 };
    let mine = leave_unfinished(&mut store, Some(own), Utc::now());
    store.set_owner(Some(own));
    let theirs = leave_unfinished(&mut store, Some(ProcessIdentity { pid: 6, created: 6 }), Utc::now());
    store.set_owner(Some(own));
    let probe = FakeProbe::new(Some(boot()), HashMap::from([(5, Liveness::Dead), (6, Liveness::Dead)]));
    let found = store.reconcile_interrupted(&probe).unwrap();
    assert_eq!(found.iter().map(|r| r.id).collect::<Vec<_>>(), vec![theirs]);
    assert_eq!(status(&store, mine), None);
    assert!(store.reconcile_interrupted(&probe).unwrap().is_empty());
}

#[test]
fn finished_only_and_compare_exclude_interrupted() {
    let mut store = Store::open_in_memory().unwrap();
    let mut rec = store.recorder();
    let ok = rec.record(&started("a", Utc::now())).unwrap().unwrap();
    rec.record(&finished()).unwrap();
    rec.finish().unwrap();
    let mut rec = store.recorder();
    let bad = rec.record(&started("a", Utc::now())).unwrap().unwrap();
    rec.finish().unwrap();
    let all = store.list_runs_filtered(&RunFilter::default()).unwrap();
    assert_eq!(all.len(), 2);
    let fin = store.list_runs_filtered(&RunFilter { finished_only: true, ..RunFilter::default() }).unwrap();
    assert_eq!(fin.iter().map(|r| r.id).collect::<Vec<_>>(), vec![ok]);
    for include_failed in [false, true] {
        let req = CompareRequest { run_ids: vec![ok, bad], include_failed, ..CompareRequest::default() };
        let rep = store.compare(&req);
        let notes = match rep {
            Ok(r) => r.notes,
            Err(e) => e.notes,
        };
        assert!(notes.contains(&CompareNote::Unfinished(bad)), "include_failed={include_failed} {notes:?}");
    }
}

#[test]
fn crash_json_is_parsed_leniently() {
    let path = std::env::temp_dir().join(format!("stressbench-crash-{}.db", uuid::Uuid::new_v4()));
    let mut store = Store::open(&path).unwrap();
    let mut rec = store.recorder();
    let id = rec.record(&started("a", Utc::now())).unwrap().unwrap();
    rec.abandon("x");
    assert!(store.get_run(id).unwrap().crash.is_some());
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute("UPDATE runs SET crash_json = 'not json' WHERE id = ?1", [id]).unwrap();
    assert!(store.get_run(id).unwrap().crash.is_none());
    drop(raw);
    drop(store);
    cleanup(&path);
}

#[test]
fn owner_finished_overrides_a_wrong_mark() {
    let path = std::env::temp_dir().join(format!("stressbench-heal-{}.db", uuid::Uuid::new_v4()));
    let mut a = Store::open(&path).unwrap();
    let mut b = Store::open(&path).unwrap();
    b.set_owner(Some(ProcessIdentity { pid: 424_242, created: 42 }));
    let mut rec = a.recorder();
    let id = rec.record(&started("a", Utc::now())).unwrap().unwrap();
    let probe = FakeProbe::new(None, HashMap::from([(std::process::id(), Liveness::Dead)]));
    let found = b.reconcile_interrupted(&probe).unwrap();
    assert_eq!(found.len(), 1, "sweep from the foreign store must mark A's run");
    assert_eq!(status(&b, id).as_deref(), Some("interrupted"));
    rec.record(&finished()).unwrap();
    rec.finish().unwrap();
    let d = b.get_run(id).unwrap();
    assert_eq!(d.row.status.as_deref(), Some("completed"));
    assert!(d.crash.is_none());
    drop((a, b));
    cleanup(&path);
}

const DEAD_PID: u32 = 77;

fn pm_event(detail: &str) -> PostMortemEvent {
    PostMortemEvent { event_id: 41, time_created: Some("2026-06-01T12:00:05Z".into()), detail: detail.into() }
}

fn found_pm() -> PostMortem {
    PostMortem { kernel_power_41: vec![pm_event("bugcheck 0x124 (WHEA_UNCORRECTABLE_ERROR)")], ..PostMortem::default() }
}

/// Leaves a run owned by a process that predates the boot and marks it SystemRestart through the sweep.
fn restart_row(store: &mut Store) -> i64 {
    let started_at = boot() - Duration::hours(1);
    let owner = ProcessIdentity { pid: DEAD_PID, created: ft(started_at) };
    let id = leave_unfinished(store, Some(owner), started_at);
    let probe = FakeProbe::new(Some(boot()), HashMap::from([(DEAD_PID, Liveness::Dead)]));
    let found = store.reconcile_interrupted(&probe).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].report.cause, InterruptCause::SystemRestart);
    id
}

#[test]
fn post_mortem_fills_a_system_restart_row() {
    let mut store = Store::open_in_memory().unwrap();
    let id = restart_row(&mut store);
    let mut probe = FakeProbe::new(Some(boot()), HashMap::new());
    probe.pm = Some(found_pm());
    let filled = store.fill_post_mortem(&probe, 20).unwrap();
    assert_eq!(filled.len(), 1);
    assert_eq!(filled[0].0, id);
    let stored = store.get_run(id).unwrap().crash.unwrap();
    assert_eq!(filled[0].1, stored);
    assert!(stored.post_mortem_checked && stored.event_log_error.is_none());
    assert_eq!(stored.kernel_power_41, found_pm().kernel_power_41);
    assert!(stored.summary_line().contains("Kernel-Power 41: bugcheck 0x124"));
    let beat = DateTime::parse_from_rfc3339(stored.last_activity_at.as_deref().unwrap()).unwrap().with_timezone(&Utc);
    assert_eq!(probe.calls(), vec![(beat - Duration::seconds(2), boot() + Duration::minutes(15))]);
    // A second fill is a no-op and never calls the probe.
    assert!(store.fill_post_mortem(&probe, 20).unwrap().is_empty());
    assert_eq!(probe.calls().len(), 1);
}

#[test]
fn post_mortem_ignores_other_causes() {
    let mut store = Store::open_in_memory().unwrap();
    let id = leave_unfinished(&mut store, Some(ProcessIdentity { pid: DEAD_PID, created: ft(Utc::now()) }), Utc::now());
    let probe = FakeProbe::new(Some(boot()), HashMap::from([(DEAD_PID, Liveness::Dead)]));
    assert_eq!(store.reconcile_interrupted(&probe).unwrap()[0].report.cause, InterruptCause::ProcessExit);
    let mut probe = FakeProbe::new(Some(boot()), HashMap::new());
    probe.pm = Some(found_pm());
    assert!(store.fill_post_mortem(&probe, 20).unwrap().is_empty());
    assert!(probe.calls().is_empty());
    assert!(!store.get_run(id).unwrap().crash.unwrap().post_mortem_checked);
}

#[test]
fn post_mortem_probe_that_cannot_look_leaves_the_row() {
    let mut store = Store::open_in_memory().unwrap();
    let id = restart_row(&mut store);
    let probe = FakeProbe::new(Some(boot()), HashMap::new());
    assert!(store.fill_post_mortem(&probe, 20).unwrap().is_empty());
    assert_eq!(probe.calls().len(), 1);
    assert!(!store.get_run(id).unwrap().crash.unwrap().post_mortem_checked);
}

#[test]
fn post_mortem_respects_max_rows_newest_first() {
    let mut store = Store::open_in_memory().unwrap();
    let older = restart_row(&mut store);
    let newer = restart_row(&mut store);
    assert!(newer > older);
    let mut probe = FakeProbe::new(Some(boot()), HashMap::new());
    probe.pm = Some(PostMortem::default());
    let filled = store.fill_post_mortem(&probe, 1).unwrap();
    assert_eq!(filled.iter().map(|f| f.0).collect::<Vec<_>>(), vec![newer]);
    assert!(filled[0].1.summary_line().ends_with("; no crash events in the System log"));
    assert!(!store.get_run(older).unwrap().crash.unwrap().post_mortem_checked);
}

#[test]
fn post_mortem_without_boot_time_or_heartbeat_skips_the_probe() {
    let path = std::env::temp_dir().join(format!("stressbench-pm-{}.db", uuid::Uuid::new_v4()));
    let mut store = Store::open(&path).unwrap();
    let no_boot = restart_row(&mut store);
    let no_beat = restart_row(&mut store);
    let raw = rusqlite::Connection::open(&path).unwrap();
    let set = |id: i64, json: &str| raw.execute("UPDATE runs SET crash_json = ?1 WHERE id = ?2", rusqlite::params![json, id]).unwrap();
    set(no_boot, r#"{"cause":"system_restart","detected_at":"x","last_activity_at":"2026-06-01T11:00:00+00:00"}"#);
    set(no_beat, r#"{"cause":"system_restart","detected_at":"x","boot_time":"2026-06-01T12:00:00+00:00"}"#);
    let mut probe = FakeProbe::new(Some(boot()), HashMap::new());
    probe.pm = Some(found_pm());
    let filled = store.fill_post_mortem(&probe, 20).unwrap();
    assert_eq!(filled.len(), 2);
    assert!(probe.calls().is_empty());
    let a = store.get_run(no_boot).unwrap().crash.unwrap();
    assert!(a.post_mortem_checked);
    assert_eq!(a.event_log_error.as_deref(), Some("boot time unknown"));
    let b = store.get_run(no_beat).unwrap().crash.unwrap();
    assert!(b.post_mortem_checked);
    assert_eq!(b.event_log_error.as_deref(), Some("no heartbeat recorded; event log not searched"));
    drop((raw, store));
    cleanup(&path);
}

#[test]
fn post_mortem_does_not_overwrite_a_finished_run() {
    let path = std::env::temp_dir().join(format!("stressbench-pmfin-{}.db", uuid::Uuid::new_v4()));
    let mut a = Store::open(&path).unwrap();
    let mut b = Store::open(&path).unwrap();
    let started_at = boot() - Duration::hours(1);
    a.set_owner(Some(ProcessIdentity { pid: DEAD_PID, created: ft(started_at) }));
    b.set_owner(Some(SWEEPER));
    let mut rec = a.recorder();
    let id = rec.record(&started("a", started_at)).unwrap().unwrap();
    let probe = FakeProbe::new(Some(boot()), HashMap::from([(DEAD_PID, Liveness::Dead)]));
    assert_eq!(b.reconcile_interrupted(&probe).unwrap().len(), 1);
    rec.record(&finished()).unwrap();
    rec.finish().unwrap();
    let mut probe = FakeProbe::new(Some(boot()), HashMap::new());
    probe.pm = Some(found_pm());
    assert!(b.fill_post_mortem(&probe, 20).unwrap().is_empty());
    let d = b.get_run(id).unwrap();
    assert_eq!(d.row.status.as_deref(), Some("completed"));
    assert!(d.crash.is_none());
    drop((a, b));
    cleanup(&path);
}

#[test]
fn old_json_without_checked_flag_still_parses() {
    let j = r#"{"cause":"system_restart","detected_at":"x","whea_fatal":[],"event_log_error":null}"#;
    let c: store::CrashReport = serde_json::from_str(j).unwrap();
    assert!(!c.post_mortem_checked);
}

fn cleanup(path: &std::path::Path) {
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.to_path_buf().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}
