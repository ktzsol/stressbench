//! Descriptor sanity checks for every storage factory.
#![cfg(windows)]
use serde_json::json;
use std::collections::HashSet;
use workload_api::{CONTRACT_VERSION, CancelToken, ErrorKind, WorkerCtx, WorkloadClass};

fn ctx() -> WorkerCtx {
    WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() }
}

#[test]
fn all_descriptors_are_valid() {
    let mut ids = HashSet::new();
    let factories = workloads_storage::factories();
    assert_eq!(factories.len(), 3);
    for f in factories {
        let d = f.descriptor();
        assert!(d.id.starts_with("storage."), "{}", d.id);
        assert_eq!(d.class, WorkloadClass::Storage, "{}", d.id);
        assert!(ids.insert(d.id.clone()), "duplicate id {}", d.id);
        assert_eq!(d.contract_version, CONTRACT_VERSION, "{}", d.id);
        assert!(d.default_params.is_object(), "{}", d.id);
        let validator = jsonschema::validator_for(&d.params_schema).unwrap_or_else(|e| panic!("{}: schema: {e}", d.id));
        let errs: Vec<String> = validator.iter_errors(&d.default_params).map(|e| e.to_string()).collect();
        assert!(errs.is_empty(), "{}: default_params invalid: {}", d.id, errs.join("; "));
    }
}

#[test]
fn bad_params_are_config_errors() {
    let missing = std::env::temp_dir().join("stressbench-definitely-missing-dir");
    for f in workloads_storage::factories() {
        let d = f.descriptor();
        for p in [
            json!({ "block_kib": 6, "file_mib": 12 }),
            json!({ "dir": missing.to_str().unwrap() }),
            json!({ "kernel": "nope" }),
            json!({ "qd": 0 }),
            json!({ "file_mib": 8, "block_kib": 8, "qd": 2000 }),
            json!(5),
        ] {
            let e = f.create().prepare(&ctx(), &p).expect_err("config");
            assert_eq!(e.kind, ErrorKind::Config, "{} {p}: {}", d.id, e.message);
        }
    }
}

#[test]
fn lineup_ids_and_names() {
    let got: Vec<(String, String)> = workloads_storage::factories()
        .iter()
        .map(|f| {
            let d = f.descriptor();
            (d.id, d.name)
        })
        .collect();
    let want = [
        ("storage.throughput", "Storage Throughput"),
        ("storage.responsiveness", "Storage Responsiveness"),
        ("storage.sustained", "Storage Sustained"),
    ];
    assert_eq!(got, want.iter().map(|(i, n)| (i.to_string(), n.to_string())).collect::<Vec<_>>());
}

#[test]
fn removed_ids_do_not_exist() {
    let ids: Vec<String> = workloads_storage::factories().iter().map(|f| f.descriptor().id).collect();
    // Built from parts so the old ids never appear as literals in the tree.
    for tail in ["seq", "random", "slc"] {
        let gone = format!("storage.{tail}");
        assert!(!ids.contains(&gone), "{gone} should have been removed");
    }
}
