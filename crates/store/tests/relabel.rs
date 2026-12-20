//! Relabelling stored runs (`Store::set_labels`), the label rule, and compare groups of unlabelled runs.
use chrono::Utc;
use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
use rusqlite::Connection;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use store::compare::{BASELINE_RUN_NOT_FOUND, CompareRequest};
use store::{BundleOptions, LabelError, Store, StoreError};
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

/// Temp database files removed on drop.
struct TempDb(PathBuf);

impl TempDb {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("stressbench-relabel-test-{}.db", uuid::Uuid::new_v4())))
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        for suffix in ["", "-wal", "-shm", "-journal"] {
            let mut s = self.0.clone().into_os_string();
            s.push(suffix);
            let _ = std::fs::remove_file(PathBuf::from(s));
        }
    }
}

fn descriptor() -> Descriptor {
    Descriptor {
        id: "test.mock".into(),
        version: "1.0.0".into(),
        class: WorkloadClass::Cpu,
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

fn repeat(i: u32, ops_per_sec: f64) -> RepeatSummary {
    RepeatSummary {
        repeat: i,
        wall_ns: 1_000_000_000,
        busy_ns: 1_000_000_000,
        ops: 100,
        bytes: 0,
        ops_per_sec,
        iterations: 10,
        errors: 0,
        parts: Vec::new(),
        skipped_parts: Vec::new(),
    }
}

/// Records a finished run with two repeats around `ops`; returns its id.
fn record(store: &mut Store, label: Option<&str>, ops: f64) -> i64 {
    let mut spec = RunSpec::new("test.mock", Mode::Bench);
    spec.label = label.map(str::to_string);
    spec.seed = 7;
    let mut rec = store.recorder();
    let id = rec
        .record(&RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: Utc::now(),
            spec,
            descriptor: descriptor(),
            resolved_params: json!({}),
            threads: 2,
            channels: Vec::new(),
            system: SystemInfo::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        })
        .expect("started")
        .expect("id");
    rec.record(&RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 2_000_000_000,
        iterations: 20,
        errors: 0,
        repeats: vec![repeat(0, ops), repeat(1, ops + 1.0)],
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    }))
    .expect("finished");
    rec.finish().expect("finish");
    id
}

fn label_of(store: &Store, id: i64) -> Option<String> {
    store.get_runs(&[id]).expect("run").remove(0).label
}

fn spec_of(store: &Store, id: i64) -> Value {
    serde_json::from_str(&store.get_run(id).expect("detail").spec_json).expect("spec json")
}

fn user_version(path: &Path) -> i64 {
    Connection::open(path).expect("raw").query_row("PRAGMA user_version", [], |r| r.get(0)).expect("version")
}

fn invalid(r: Result<Option<String>, StoreError>) -> LabelError {
    match r {
        Err(StoreError::InvalidLabel(e)) => e,
        other => panic!("expected InvalidLabel, got {other:?}"),
    }
}

#[test]
fn set_change_and_read_back_survives_reopen() {
    let db = TempDb::new();
    let (a, b);
    {
        let mut store = Store::open(&db.0).unwrap();
        a = record(&mut store, None, 100.0);
        b = record(&mut store, Some("old"), 100.0);
        assert_eq!(user_version(&db.0), 10);
        assert_eq!(store.set_labels(&[a], Some("  stock ")).unwrap().as_deref(), Some("stock"));
        assert_eq!(label_of(&store, a).as_deref(), Some("stock"));
        assert_eq!(store.set_labels(&[a, b], Some("tuned")).unwrap().as_deref(), Some("tuned"));
        assert_eq!((label_of(&store, a).as_deref(), label_of(&store, b).as_deref()), (Some("tuned"), Some("tuned")));
        // The label filter sees the change as well.
        let f = store::RunFilter { label: Some("tuned".into()), ..store::RunFilter::default() };
        assert_eq!(store.list_runs_filtered(&f).unwrap().len(), 2);
        // Setting nothing (empty ids) is a no-op.
        assert_eq!(store.set_labels(&[], Some("zzz")).unwrap().as_deref(), Some("zzz"));
        assert_eq!(label_of(&store, a).as_deref(), Some("tuned"));
    }
    let store = Store::open(&db.0).unwrap();
    assert_eq!(label_of(&store, a).as_deref(), Some("tuned"));
    assert_eq!(label_of(&store, b).as_deref(), Some("tuned"));
    assert_eq!(user_version(&db.0), 10);
}

#[test]
fn spec_json_label_follows_and_other_keys_stay() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, Some("old"), 100.0);
    let before = spec_of(&store, a);
    assert_eq!(before["label"], json!("old"));
    store.set_labels(&[a], Some("new")).unwrap();
    let after = spec_of(&store, a);
    assert_eq!(after["label"], json!("new"));
    let (mut b, mut c) = (before.as_object().unwrap().clone(), after.as_object().unwrap().clone());
    b.remove("label");
    c.remove("label");
    assert_eq!(b, c);
    // Still a valid RunSpec, with the new label.
    let spec: RunSpec = serde_json::from_str(&store.get_run(a).unwrap().spec_json).unwrap();
    assert_eq!(spec.label.as_deref(), Some("new"));
    assert_eq!(spec.seed, 7);
    // Clearing mirrors a None label: the key is null.
    store.set_labels(&[a], None).unwrap();
    assert_eq!(spec_of(&store, a)["label"], Value::Null);
    let spec: RunSpec = serde_json::from_str(&store.get_run(a).unwrap().spec_json).unwrap();
    assert_eq!(spec.label, None);
}

#[test]
fn clear_with_none_or_blank_stores_null() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, Some("x"), 100.0);
    let b = record(&mut store, Some("y"), 100.0);
    assert_eq!(store.set_labels(&[a], None).unwrap(), None);
    assert_eq!(store.set_labels(&[b], Some("   ")).unwrap(), None);
    assert_eq!((label_of(&store, a), label_of(&store, b)), (None, None));
    assert_eq!((spec_of(&store, a)["label"].clone(), spec_of(&store, b)["label"].clone()), (Value::Null, Value::Null));
}

#[test]
fn rejected_labels_write_nothing() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, Some("keep"), 100.0);
    let spec = store.get_run(a).unwrap().spec_json;
    assert!(matches!(invalid(store.set_labels(&[a], Some("#12"))), LabelError::RunNumber(_)));
    assert!(matches!(invalid(store.set_labels(&[a], Some(&"x".repeat(65)))), LabelError::TooLong(65)));
    assert_eq!(invalid(store.set_labels(&[a], Some("a\nb"))), LabelError::ControlChar);
    assert_eq!(label_of(&store, a).as_deref(), Some("keep"));
    assert_eq!(store.get_run(a).unwrap().spec_json, spec);
    let e = store.set_labels(&[a], Some("#12")).unwrap_err();
    assert!(e.to_string().contains("run numbers"), "{e}");
}

#[test]
fn an_unknown_id_makes_the_whole_call_fail() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, Some("keep"), 100.0);
    let b = record(&mut store, None, 100.0);
    let spec = store.get_run(a).unwrap().spec_json;
    assert!(matches!(store.set_labels(&[a, 999, b], Some("new")), Err(StoreError::NotFound(999))));
    assert_eq!((label_of(&store, a).as_deref(), label_of(&store, b)), (Some("keep"), None));
    assert_eq!(store.get_run(a).unwrap().spec_json, spec);
}

#[test]
fn duplicate_ids_are_fine() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, None, 100.0);
    store.set_labels(&[a, a, a], Some("dup")).unwrap();
    assert_eq!(label_of(&store, a).as_deref(), Some("dup"));
}

#[test]
fn a_bundle_store_is_read_only() {
    let (db, bundle) = (TempDb::new(), TempDb::new());
    let mut store = Store::open(&db.0).unwrap();
    let a = record(&mut store, Some("x"), 100.0);
    let bundle_path = bundle.0.with_extension("sbrun");
    store.export_bundle(&[a], &bundle_path, BundleOptions::default()).unwrap();
    let opened = Store::open_bundle(&bundle_path).unwrap();
    match opened.set_labels(&[1], Some("y")) {
        Err(StoreError::Bundle(m)) => assert_eq!(m, "a run bundle opens read-only; import it into a database first"),
        other => panic!("expected Bundle error, got {other:?}"),
    }
    drop(opened);
    let _ = std::fs::remove_file(bundle_path);
}

#[test]
fn unlabelled_runs_compare_one_by_one_and_mix_with_labelled() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, None, 100.0);
    let b = record(&mut store, None, 110.0);
    let r = store.compare(&CompareRequest { run_ids: vec![a, b], ..CompareRequest::default() }).unwrap();
    let names: Vec<_> = r.groups.iter().map(|g| g.group.name.clone()).collect();
    assert_eq!(names, [format!("#{a}"), format!("#{b}")]);
    assert!(r.groups.iter().all(|g| g.group.label.is_none() && g.group.run_ids.len() == 1));

    let x1 = record(&mut store, Some("x"), 100.0);
    let x2 = record(&mut store, Some("x"), 101.0);
    let c = record(&mut store, None, 120.0);
    let r = store.compare(&CompareRequest { run_ids: vec![x1, x2, c], ..CompareRequest::default() }).unwrap();
    let names: Vec<_> = r.groups.iter().map(|g| g.group.name.clone()).collect();
    assert_eq!(names, ["x".to_string(), format!("#{c}")]);
    assert_eq!(r.groups[0].group.run_ids, vec![x1, x2]);
    // baseline_run: the group holding the run, labelled or not.
    let req = |baseline_run| CompareRequest { run_ids: vec![x1, x2, c], baseline_run, ..CompareRequest::default() };
    assert_eq!(store.compare(&req(Some(c))).unwrap().baseline, 1);
    assert_eq!(store.compare(&req(Some(x2))).unwrap().baseline, 0);
    // Relabelling makes the unlabelled run join a group.
    store.set_labels(&[c], Some("x")).unwrap();
    let r = store.compare(&CompareRequest { run_ids: vec![x1, x2, c], ..CompareRequest::default() }).unwrap();
    assert_eq!(r.groups.len(), 1);
    assert_eq!(r.groups[0].group.run_ids, vec![x1, x2, c]);
}

#[test]
fn baseline_label_and_baseline_run_are_told_apart() {
    let mut store = Store::open_in_memory().unwrap();
    let a = record(&mut store, Some("12"), 100.0);
    assert_eq!(a, 1);
    let mut last = a;
    for _ in 0..10 {
        last = record(&mut store, Some("filler"), 100.0);
    }
    assert_eq!(last, 11);
    let twelve = record(&mut store, None, 110.0);
    assert_eq!(twelve, 12);
    let req = CompareRequest { run_ids: vec![a, twelve], ..CompareRequest::default() };
    let base_name = |r: &store::compare::CompareReport| r.groups[r.baseline].group.name.clone();
    // The label "12" is run 1's group; the run number 12 is the unlabelled run's group.
    let by_label = store.compare(&CompareRequest { baseline: Some("12".into()), ..req.clone() }).unwrap();
    assert_eq!((by_label.baseline, base_name(&by_label)), (0, "12".to_string()));
    let by_run = store.compare(&CompareRequest { baseline_run: Some(12), ..req.clone() }).unwrap();
    assert_eq!((by_run.baseline, base_name(&by_run)), (1, "#12".to_string()));
    // Both: refused. A run that is not compared: refused with its number.
    let both = CompareRequest { baseline: Some("12".into()), baseline_run: Some(12), ..req.clone() };
    match store.compare(&both) {
        Err(e) => assert!(
            matches!(e.error, StoreError::Compare(ref m) if m == "pass either a baseline label or a baseline run"),
            "{:?}",
            e.error
        ),
        Ok(_) => panic!("both baselines must be refused"),
    }
    match store.compare(&CompareRequest { baseline_run: Some(999), ..req }) {
        Err(e) => assert!(
            matches!(e.error, StoreError::Compare(ref m) if m.starts_with(BASELINE_RUN_NOT_FOUND)
                && m == "baseline run 999 not found among the compared runs"),
            "{:?}",
            e.error
        ),
        Ok(_) => panic!("unknown baseline run must be refused"),
    }
}

/// A database made by this build's `Store::open` and recorder is a 0.3.0-format store (neither the schema nor the
/// recorder changed): the labels the 0.3.0 CLI could store are read, grouped and relabelled correctly.
#[test]
fn legacy_030_labels_group_and_relabel() {
    let db = TempDb::new();
    let long = "L".repeat(70);
    let ids: Vec<i64>;
    {
        let mut store = Store::open(&db.0).unwrap();
        ids = (0..7).map(|i| record(&mut store, Some("seed"), 100.0 + f64::from(i))).collect();
    }
    {
        // Raw labels as a 0.3.0 `--label` could leave them: blank, padded, run-number shaped, over-long, shared, NULL.
        let raw = Connection::open(&db.0).unwrap();
        let legacy: [Option<&str>; 7] =
            [Some(""), Some("  padded "), Some("#5"), Some(long.as_str()), Some("x"), Some("x"), None];
        for (id, label) in ids.iter().zip(legacy) {
            raw.execute("UPDATE runs SET label = ?1 WHERE id = ?2", rusqlite::params![label, id]).unwrap();
        }
    }
    let store = Store::open(&db.0).unwrap();
    assert_eq!(user_version(&db.0), 10);
    let read: Vec<Option<String>> = ids.iter().map(|&i| label_of(&store, i)).collect();
    let want: Vec<Option<String>> =
        [Some(""), Some("  padded "), Some("#5"), Some(long.as_str()), Some("x"), Some("x"), None]
            .map(|l| l.map(str::to_string))
            .to_vec();
    assert_eq!(read, want);

    // Filtering by the shared label pools its two runs into one group.
    let r = store.compare(&CompareRequest { labels: vec!["x".into()], ..CompareRequest::default() }).unwrap();
    assert_eq!(r.groups.len(), 1);
    assert_eq!((r.groups[0].group.name.as_str(), r.groups[0].group.run_ids.clone()), ("x", vec![ids[4], ids[5]]));

    // A full compare: the blank and the NULL run are their own `#id` groups, the odd labels are named verbatim.
    let r = store.compare(&CompareRequest { run_ids: ids.clone(), ..CompareRequest::default() }).unwrap();
    let names: Vec<_> = r.groups.iter().map(|g| g.group.name.clone()).collect();
    let want_names = [
        format!("#{}", ids[0]),
        "  padded ".to_string(),
        "#5".to_string(),
        long.clone(),
        "x".to_string(),
        format!("#{}", ids[6]),
    ];
    assert_eq!(names, want_names);
    assert_eq!(r.groups[0].group.label.as_deref(), Some(""));
    assert_eq!(r.groups[5].group.label, None);
    assert_eq!(r.groups[4].group.run_ids, vec![ids[4], ids[5]]);

    // The over-long legacy label can be replaced by a valid one.
    store.set_labels(&[ids[3]], Some("short")).unwrap();
    assert_eq!(label_of(&store, ids[3]).as_deref(), Some("short"));
    assert_eq!(spec_of(&store, ids[3])["label"], json!("short"));
    assert_eq!(user_version(&db.0), 10);
}
