use engine::{Engine, Pinning, Registry, RunEvent, RunSpec};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use store::compare::{CompareNote, CompareRequest};
use store::{NoClockReason, RunFilter, Store, StoreError};
use telemetry::synthetic::SyntheticProvider;
use workload_api::*;

struct Mock;

impl WorkloadFactory for Mock {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "test.mock".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "mock".into(),
            description: "mock".into(),
            stresses: Vec::new(),
            params_schema: json!({"type":"object","additionalProperties":false,"properties":{}}),
            default_params: json!({}),
            ops_unit: "ops".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }
    fn create(&self) -> Box<dyn Workload> {
        Box::new(MockWl)
    }
}

struct MockWl;

impl Workload for MockWl {
    fn prepare(&mut self, _c: &WorkerCtx, _p: &serde_json::Value) -> Result<(), WlError> {
        Ok(())
    }
    fn run_iteration(&mut self, _c: &WorkerCtx) -> Result<IterationResult, WlError> {
        std::thread::sleep(Duration::from_millis(2));
        Ok(IterationResult { ops: 10, bytes: 80, extra: vec![Metric { name: "m".into(), unit: "u".into(), value: 1.0 }] })
    }
    fn verify(&mut self, _c: &WorkerCtx, _l: VerifyLevel) -> VerifyOutcome {
        VerifyOutcome::Pass
    }
}

#[test]
fn engine_run_roundtrips_through_store() {
    let mut reg = Registry::new();
    reg.register(Arc::new(Mock)).expect("register");
    let engine = Engine::new(reg);
    let mut spec = RunSpec::new("test.mock", Mode::Bench);
    spec.threads = 2;
    spec.repeats = 2;
    spec.duration = Duration::from_millis(250);
    spec.telemetry_interval = Duration::from_millis(50);
    spec.label = Some("lbl".into());
    let handle = engine.start(spec, vec![Box::new(SyntheticProvider::new(1, 2))]).expect("start");

    let mut store = Store::open_in_memory().expect("open");
    let mut rec = store.recorder();
    let mut id = None;
    let mut summary = None;
    let mut started = None;
    for ev in handle.events().iter() {
        if let RunEvent::Started { system, affinity, .. } = &ev {
            started = Some((system.clone(), affinity.clone()));
        }
        if let Some(i) = rec.record(&ev).expect("record") {
            id = Some(i);
        }
        if let RunEvent::Finished(s) = ev {
            summary = Some(s);
            break;
        }
    }
    rec.finish().expect("finish");
    handle.join();
    let summary = summary.expect("finished");
    let id = id.expect("id");

    let runs = store.list_runs(10).expect("list");
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].status.as_deref(), Some("completed"));
    assert_eq!(runs[0].label.as_deref(), Some("lbl"));
    assert_eq!(runs[0].mode, "bench");
    assert!(runs[0].ops_per_sec_mean.expect("mean") > 0.0);
    let d = store.get_run(id).expect("detail");
    assert_eq!(store.run_counts(id).expect("counts").iterations as u64, summary.iterations);
    assert!(store.run_counts(id).expect("counts").telemetry > 0);
    assert!(store.run_counts(id).expect("counts").events >= 4); // 2 x (repeat_started + repeat_finished)
    assert!(d.summary_json.is_some());
    let (sys, aff) = started.expect("started");
    let stored: engine::SystemInfo = serde_json::from_str(d.system_json.as_deref().expect("system_json")).expect("parse system");
    assert_eq!(stored, sys);
    let stored_aff: Vec<engine::LogicalProcessor> =
        serde_json::from_str(d.affinity_json.as_deref().expect("affinity_json")).expect("parse affinity");
    assert_eq!(stored_aff, aff);
    assert!(stored_aff.is_empty());
    assert!(matches!(store.get_run(999), Err(store::StoreError::NotFound(999))));
}

#[test]
fn event_before_started_is_protocol_error() {
    let mut store = Store::open_in_memory().expect("open");
    let mut rec = store.recorder();
    let ev = RunEvent::RepeatStarted { repeat: 0, t_ns: 0 };
    assert!(matches!(rec.record(&ev), Err(store::StoreError::Protocol(_))));
}

#[test]
fn reopening_file_db_keeps_current_schema() {
    let path = std::env::temp_dir().join(format!("stressbench-test-{}.db", uuid::Uuid::new_v4()));
    for _ in 0..2 {
        drop(Store::open(&path).expect("open"));
        let c = rusqlite::Connection::open(&path).expect("raw open");
        let v: i64 = c.query_row("PRAGMA user_version", [], |r| r.get(0)).expect("version");
        assert_eq!(v, 10);
        let cols: Vec<String> = c
            .prepare("PRAGMA table_info(runs)")
            .expect("prepare")
            .query_map([], |r| r.get::<_, String>(1))
            .expect("cols")
            .map(|c| c.expect("col"))
            .collect();
        for want in ["owner_pid", "owner_created", "heartbeat_at", "crash_json"] {
            assert!(cols.iter().any(|c| c == want), "missing column {want}");
        }
    }
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.clone().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn v1_database_migrates_to_current() {
    let path = std::env::temp_dir().join(format!("stressbench-test-{}.db", uuid::Uuid::new_v4()));
    {
        let c = rusqlite::Connection::open(&path).expect("raw open");
        c.execute_batch(
            "CREATE TABLE runs(id INTEGER PRIMARY KEY, uuid TEXT UNIQUE NOT NULL, workload_id TEXT NOT NULL,
                workload_version TEXT NOT NULL, contract_version INTEGER NOT NULL, mode TEXT NOT NULL, label TEXT,
                threads INTEGER NOT NULL, spec_json TEXT NOT NULL, resolved_params_json TEXT NOT NULL,
                channels_json TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, status TEXT, summary_json TEXT);
             CREATE TABLE iterations(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, repeat INTEGER NOT NULL,
                worker INTEGER NOT NULL, idx INTEGER NOT NULL, t_start_ns INTEGER NOT NULL, duration_ns INTEGER NOT NULL,
                ops INTEGER NOT NULL, bytes INTEGER NOT NULL, extra_json TEXT);
             CREATE TABLE telemetry(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, t_ns INTEGER NOT NULL,
                channel TEXT NOT NULL, value REAL NOT NULL);
             CREATE TABLE events(run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, t_ns INTEGER NOT NULL,
                kind TEXT NOT NULL, detail_json TEXT NOT NULL);
             INSERT INTO runs(uuid, workload_id, workload_version, contract_version, mode, threads, spec_json,
                resolved_params_json, channels_json, started_at)
                VALUES ('u1', 'test.mock', '1.0.0', 1, 'stress', 1, '{}', '{}', '[]', '2026-01-01T00:00:00+00:00');
             PRAGMA user_version = 1;",
        )
        .expect("build v1");
    }
    let store = Store::open(&path).expect("open + migrate");
    let d = store.get_run(1).expect("old row readable");
    assert!(d.system_json.is_none());
    assert!(d.affinity_json.is_none());
    assert_eq!((d.row.ops_unit.as_deref(), d.row.unit()), (None, "ops"));
    drop(store);
    let c = rusqlite::Connection::open(&path).expect("raw open");
    let v: i64 = c.query_row("PRAGMA user_version", [], |r| r.get(0)).expect("version");
    assert_eq!(v, 10);
    drop(c);
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.clone().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}

struct OneHw(Option<telemetry::hwerr::HwError>);

impl telemetry::hwerr::HwErrorSource for OneHw {
    fn name(&self) -> &str {
        "fake"
    }
    fn poll(&mut self) -> Vec<telemetry::hwerr::HwError> {
        self.0.take().into_iter().collect()
    }
}

#[test]
fn hardware_error_event_is_stored() {
    use telemetry::hwerr::{HwComponent, HwError, HwErrorOrigin, HwSeverity};
    let mut reg = Registry::new();
    reg.register(Arc::new(Mock)).expect("register");
    let engine = Engine::new(reg);
    let mut spec = RunSpec::new("test.mock", Mode::Bench);
    spec.threads = 1;
    spec.repeats = 1;
    spec.duration = Duration::from_millis(300);
    spec.telemetry_interval = Duration::from_millis(50);
    let hw = HwError {
        origin: HwErrorOrigin::Mca,
        severity: HwSeverity::Corrected,
        component: HwComponent::ProcessorCore,
        event_id: None,
        record_id: None,
        time_created: None,
        apic_id: Some(4),
        lp: None,
        bank: Some(3),
        mci_status: Some(0x8000_0000_0000_0001),
        mci_addr: None,
        mci_misc: None,
        error_type: None,
        mca_ipid: None,
        mci_synd: None,
        entry_id: None,
        preexisting: false,
        detail: "x".into(),
    };
    let handle = engine.start_with(spec, vec![], vec![Box::new(OneHw(Some(hw.clone())))]).expect("start");
    let mut store = Store::open_in_memory().expect("open");
    let mut rec = store.recorder();
    let mut id = None;
    let mut saw = None;
    for ev in handle.events().iter() {
        if let RunEvent::HardwareError { error, .. } = &ev {
            saw = Some(error.clone());
        }
        if let Some(i) = rec.record(&ev).expect("record") {
            id = Some(i);
        }
        if matches!(ev, RunEvent::Finished(_)) {
            break;
        }
    }
    rec.finish().expect("finish");
    handle.join();
    assert_eq!(saw, Some(hw));
    assert_eq!(store.run_counts(id.expect("id")).expect("counts").events, 3); // repeat_started + hardware_error + repeat_finished
    assert_eq!(store.list_runs(1).expect("list")[0].status.as_deref(), Some("completed_with_errors"));
}

/// Runs the mock workload through the engine and records it; returns the stored run id.
fn record_mock(store: &mut Store, label: Option<&str>, mode: Mode) -> i64 {
    record_mock_threads(store, label, mode, 2)
}

fn record_mock_threads(store: &mut Store, label: Option<&str>, mode: Mode, threads: u32) -> i64 {
    record_mock_pinned(store, label, mode, threads, Pinning::None)
}

fn record_mock_pinned(store: &mut Store, label: Option<&str>, mode: Mode, threads: u32, pinning: Pinning) -> i64 {
    let mut reg = Registry::new();
    reg.register(Arc::new(Mock)).expect("register");
    let engine = Engine::new(reg);
    let mut spec = RunSpec::new("test.mock", mode);
    spec.threads = threads;
    spec.repeats = 2;
    spec.pinning = pinning;
    spec.duration = Duration::from_millis(150);
    spec.telemetry_interval = Duration::from_millis(50);
    spec.label = label.map(str::to_string);
    let handle = engine.start(spec, vec![Box::new(SyntheticProvider::new(1, 2))]).expect("start");
    let mut rec = store.recorder();
    let mut id = None;
    for ev in handle.events().iter() {
        if let Some(i) = rec.record(&ev).expect("record") {
            id = Some(i);
        }
        if matches!(ev, RunEvent::Finished(_)) {
            break;
        }
    }
    rec.finish().expect("finish");
    handle.join();
    id.expect("id")
}

#[test]
fn filtered_list_get_runs_and_summary() {
    let mut store = Store::open_in_memory().expect("open");
    let a = record_mock(&mut store, Some("a"), Mode::Bench);
    let b = record_mock(&mut store, Some("b"), Mode::Bench);
    let c = record_mock(&mut store, Some("a"), Mode::Stress);

    let all = store.list_runs_filtered(&RunFilter::default()).expect("all");
    assert_eq!(all.iter().map(|r| r.id).collect::<Vec<_>>(), vec![c, b, a]);
    let by_label = store.list_runs_filtered(&RunFilter { label: Some("a".into()), ..RunFilter::default() }).expect("label");
    assert_eq!(by_label.iter().map(|r| r.id).collect::<Vec<_>>(), vec![c, a]);
    let by_mode = store.list_runs_filtered(&RunFilter { mode: Some("stress".into()), ..RunFilter::default() }).expect("mode");
    assert_eq!(by_mode.iter().map(|r| r.id).collect::<Vec<_>>(), vec![c]);
    let both = store
        .list_runs_filtered(&RunFilter { label: Some("a".into()), mode: Some("bench".into()), ..RunFilter::default() })
        .expect("both");
    assert_eq!(both.iter().map(|r| r.id).collect::<Vec<_>>(), vec![a]);
    let wl = RunFilter { workload_id: Some("test.mock".into()), ..RunFilter::default() };
    assert_eq!(store.list_runs_filtered(&wl).expect("wl").len(), 3);
    let none = RunFilter { workload_id: Some("nope".into()), ..RunFilter::default() };
    assert!(store.list_runs_filtered(&none).expect("none").is_empty());
    let limited = store.list_runs_filtered(&RunFilter { limit: 2, ..RunFilter::default() }).expect("limit");
    assert_eq!(limited.len(), 2);
    assert_eq!(store.list_runs(1).expect("list").len(), 1);
    assert_eq!(store.list_runs_filtered(&RunFilter { finished_only: true, ..RunFilter::default() }).expect("fin").len(), 3);

    // a started-but-unfinished run is excluded by finished_only
    {
        let mut rec = store.recorder();
        rec.record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("test.mock", Mode::Bench),
            descriptor: Mock.descriptor(),
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started");
        rec.finish().expect("finish");
    }
    assert_eq!(store.list_runs_filtered(&RunFilter::default()).expect("all").len(), 4);
    assert_eq!(store.list_runs_filtered(&RunFilter { finished_only: true, ..RunFilter::default() }).expect("fin").len(), 3);
    assert!(store.summary(4).expect("unfinished").is_none());

    let rows = store.get_runs(&[b, a]).expect("get_runs");
    assert_eq!(rows.iter().map(|r| r.id).collect::<Vec<_>>(), vec![b, a]);
    assert_eq!(rows[0].repeat_ops_per_sec.len(), 2);
    let mean = rows[0].repeat_ops_per_sec.iter().sum::<f64>() / 2.0;
    assert_eq!(rows[0].ops_per_sec_mean, Some(mean));
    assert!(matches!(store.get_runs(&[a, 999, 998]), Err(store::StoreError::NotFound(999))));

    let s = store.summary(a).expect("summary").expect("finished");
    assert_eq!(s.repeats.len(), 2);
    assert!(matches!(store.summary(999), Err(store::StoreError::NotFound(999))));
    assert!(!store.get_run(a).expect("detail").channels_json.is_empty());
}

#[test]
fn streaming_reads() {
    let mut store = Store::open_in_memory().expect("open");
    let id = record_mock(&mut store, None, Mode::Bench);

    let mut keys = Vec::new();
    store
        .for_each_iteration(id, |r| {
            keys.push((r.repeat, r.worker, r.idx));
            Ok::<(), store::StoreError>(())
        })
        .expect("iterations");
    assert_eq!(keys.len() as i64, store.run_counts(id).expect("counts").iterations);
    assert!(keys.windows(2).all(|w| w[0] <= w[1]));

    let mut ts = Vec::new();
    store
        .for_each_telemetry(id, |r| {
            ts.push(r.t_ns);
            Ok::<(), store::StoreError>(())
        })
        .expect("telemetry");
    assert_eq!(ts.len() as i64, store.run_counts(id).expect("counts").telemetry);
    assert!(ts.windows(2).all(|w| w[0] <= w[1]));

    let mut seen = 0;
    let err = store.for_each_iteration(id, |_| {
        seen += 1;
        if seen == 3 { Err(store::StoreError::Protocol("stop".into())) } else { Ok(()) }
    });
    assert!(matches!(err, Err(store::StoreError::Protocol(_))));
    assert_eq!(seen, 3);

    assert!(matches!(
        store.for_each_iteration(999, |_| Ok::<(), store::StoreError>(())),
        Err(store::StoreError::NotFound(999))
    ));
    assert!(matches!(
        store.for_each_telemetry(999, |_| Ok::<(), store::StoreError>(())),
        Err(store::StoreError::NotFound(999))
    ));
    let events = store.events(id).expect("events");
    assert_eq!(events.len() as i64, store.run_counts(id).expect("counts").events);
    assert!(!events.is_empty());
    assert!(matches!(store.events(999), Err(store::StoreError::NotFound(999))));
}

/// Records a Started event only, leaving the run unfinished (status NULL, as after a hard kill); returns its id.
fn record_unfinished(store: &mut Store) -> i64 {
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec: RunSpec::new("test.mock", Mode::Bench),
            descriptor: Mock.descriptor(),
            resolved_params: json!({}),
            threads: 1,
            channels: Vec::new(),
            system: engine::SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started");
    // finish() or drop would mark the row interrupted; a killed process runs neither.
    std::mem::forget(rec);
    id.expect("id")
}

#[test]
fn store_compare_groups_and_config_checks() {
    let mut store = Store::open_in_memory().expect("open");
    let a = record_mock(&mut store, Some("a"), Mode::Bench);
    let b = record_mock(&mut store, Some("b"), Mode::Bench);
    let c = record_mock_threads(&mut store, Some("c"), Mode::Bench, 1);
    let u = record_unfinished(&mut store);
    let ids = |v: &[i64]| CompareRequest { run_ids: v.to_vec(), ..CompareRequest::default() };

    let r = store.compare(&ids(&[a, b, u])).expect("compare");
    assert_eq!(r.groups.len(), 2);
    assert_eq!(r.baseline, 0);
    assert_eq!(r.groups[0].group.label.as_deref(), Some("a"));
    assert_eq!(r.groups[0].group.run_ids, vec![a]);
    assert!(r.mixed.is_none());
    assert_eq!(r.notes, vec![CompareNote::Unfinished(u)]);
    assert_eq!(r.workload_id, "test.mock");
    let req = CompareRequest { baseline: Some("b".into()), ..ids(&[a, b]) };
    assert_eq!(store.compare(&req).expect("baseline b").baseline, 1);
    // duplicate ids: first wins
    assert_eq!(store.compare(&ids(&[b, a, b])).expect("dedup").groups.len(), 2);

    // threads differ -> MixedConfigs, drop notes preserved
    let err = store.compare(&ids(&[a, b, c, u])).expect_err("mixed");
    assert!(matches!(&err.error, StoreError::MixedConfigs(d) if d.contains(&format!("runs {c}: differs in threads"))));
    assert_eq!(err.notes, vec![CompareNote::Unfinished(u)]);
    let req = CompareRequest { allow_mixed: true, ..ids(&[a, b, c, u]) };
    let r = store.compare(&req).expect("allow mixed");
    assert!(r.mixed.is_some());
    assert_eq!(r.groups.len(), 3);

    // nothing usable left -> notes preserved
    let err = store.compare(&ids(&[u])).expect_err("empty");
    assert!(matches!(&err.error, StoreError::Compare(m) if m == "no matching finished runs"));
    assert_eq!(err.notes, vec![CompareNote::Unfinished(u)]);

    // ids + filters, unknown id, unknown baseline
    let req = CompareRequest { workload_id: Some("test.mock".into()), ..ids(&[a, b]) };
    let err = store.compare(&req).expect_err("ids + filters");
    assert!(matches!(&err.error, StoreError::Compare(_)) && err.notes.is_empty());
    assert!(matches!(store.compare(&ids(&[a, 999])).expect_err("unknown").error, StoreError::NotFound(999)));
    let req = CompareRequest { baseline: Some("zzz".into()), ..ids(&[a, b]) };
    assert!(matches!(store.compare(&req).expect_err("baseline").error, StoreError::Compare(_)));

    // filters
    let req = CompareRequest { labels: vec!["b".into(), "a".into(), "q".into()], ..CompareRequest::default() };
    let r = store.compare(&req).expect("filters");
    assert_eq!(r.groups[0].group.label.as_deref(), Some("b"));
    assert_eq!(r.notes, vec![CompareNote::NoRunsForLabel("q".into())]);
}

#[test]
fn regression_on_synthetic_runs_has_no_reference_clock() {
    use analysis::{RegressionKind, RegressionParams, Verdict};
    let mut store = Store::open_in_memory().expect("open");
    let a = record_mock(&mut store, Some("a"), Mode::Bench);
    let b = record_mock(&mut store, Some("b"), Mode::Bench);
    let req = CompareRequest { run_ids: vec![a, b], ..CompareRequest::default() };
    let r = store.regression(&req, &RegressionParams::default()).expect("regression");
    assert_eq!(r.progression.configs.len(), 2);
    assert_eq!(r.runs.len(), 2);
    for run in &r.runs {
        assert_eq!(run.repeats.len(), 2);
        // synthetic telemetry has no amd.core*_active_clock channel (and the runs are unpinned)
        assert!(run.repeats.iter().all(|p| p.clock == Err(NoClockReason::Unpinned) && p.ops_per_mhz.is_none()));
    }
    assert!(r.progression.configs.iter().all(|c| c.clock_coverage.0 == 0 && c.clock.is_none()));
    assert!(r.progression.configs.iter().all(|c| c.verdict != Verdict::Regression(RegressionKind::SameClock)));
}

#[test]
fn regression_on_pinned_synthetic_runs_reaches_clock_channel_check() {
    use analysis::RegressionParams;
    let mut store = Store::open_in_memory().expect("open");
    let a = record_mock_pinned(&mut store, Some("a"), Mode::Bench, 1, Pinning::PhysicalFirst);
    let b = record_mock_pinned(&mut store, Some("b"), Mode::Bench, 1, Pinning::PhysicalFirst);
    let req = CompareRequest { run_ids: vec![a, b], ..CompareRequest::default() };
    let r = store.regression(&req, &RegressionParams::default()).expect("regression");
    assert_eq!(r.runs.len(), 2);
    for run in &r.runs {
        assert_eq!(run.repeats.len(), 2);
        for p in &run.repeats {
            // iterations are pinned and map into the stored topology; only the clock channel is missing
            assert_eq!(p.clock, Err(NoClockReason::NoClockChannel));
        }
    }
}
