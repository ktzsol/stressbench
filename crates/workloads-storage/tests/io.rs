//! End-to-end storage workloads against real files in the temp directory (small sizes).
#![cfg(windows)]
use serde_json::{Value, json};
use workload_api::{CancelToken, ErrorKind, VerifyLevel, VerifyOutcome, Workload, WorkerCtx};

fn ctx(index: u32) -> WorkerCtx {
    WorkerCtx { worker_index: index, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() }
}

fn make(id: &str) -> Box<dyn Workload> {
    workloads_storage::factories().into_iter().find(|f| f.descriptor().id == id).expect(id).create()
}

fn file_path(index: u32) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("stressbench-{}-{index}.tmp", std::process::id()))
}

fn small(extra: Value) -> Value {
    let mut p = json!({ "file_mib": 8, "block_kib": 64, "qd": 4, "ops": 200 });
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    p
}

fn run_case(id: &str, index: u32, params: Value, ops_unit_check: impl Fn(u64, u64)) {
    let c = ctx(index);
    let mut w = make(id);
    w.prepare(&c, &params).unwrap_or_else(|e| panic!("{id} {params}: {e}"));
    let d = w.describe().expect("describe");
    assert_eq!(d["kind"], "storage");
    assert!(d.get("gpu").is_none());
    assert!(!d.to_string().contains("stressbench-"), "no file path in describe");
    for _ in 0..3 {
        let r = w.run_iteration(&c).unwrap_or_else(|e| panic!("{id} {params}: {e}"));
        assert!(r.bytes > 0, "{id} {params}");
        ops_unit_check(r.ops, r.bytes);
        for name in ["iops", "lat_p50_us", "lat_p99_us", "lat_max_us", "qd"] {
            assert!(r.extra.iter().any(|m| m.name == name), "{name}");
        }
        let p50 = r.extra.iter().find(|m| m.name == "lat_p50_us").unwrap().value;
        let max = r.extra.iter().find(|m| m.name == "lat_max_us").unwrap().value;
        assert!(p50 <= max);
    }
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{id} {params}");
    assert_eq!(w.verify(&c, VerifyLevel::Quick), VerifyOutcome::Pass, "{id} {params}");
    assert!(file_path(index).exists());
    w.teardown();
    assert!(!file_path(index).exists(), "file removed after teardown");
}

#[test]
fn seq_read() {
    run_case("storage.seq", 100, small(json!({})), |ops, bytes| {
        assert_eq!(ops, 8);
        assert_eq!(bytes, 8 << 20);
    });
}

#[test]
fn seq_write() {
    run_case("storage.seq", 101, small(json!({ "kernel": "write" })), |ops, bytes| {
        assert_eq!(ops, 8);
        assert_eq!(bytes, 8 << 20);
    });
}

#[test]
fn seq_write_header_check_quick() {
    run_case("storage.seq", 102, small(json!({ "kernel": "write", "check": "header", "block_kib": 1024 })), |_, _| {});
}

#[test]
fn random_read() {
    run_case("storage.random", 103, small(json!({ "block_kib": 4 })), |ops, bytes| {
        assert_eq!(ops, 200);
        assert_eq!(bytes, 200 * 4096);
    });
}

#[test]
fn random_write() {
    run_case("storage.random", 104, small(json!({ "kernel": "write", "block_kib": 4 })), |ops, bytes| {
        assert_eq!(ops, 200);
        assert_eq!(bytes, 200 * 4096);
    });
}

#[test]
fn random_mixed() {
    run_case("storage.random", 105, small(json!({ "kernel": "mixed", "block_kib": 8, "read_pct": 50 })), |ops, bytes| {
        assert!(ops > 0 && ops <= 200);
        assert_eq!(bytes, ops * 8192);
    });
}

#[test]
fn write_through_runs() {
    run_case("storage.random", 106, small(json!({ "kernel": "write", "write_through": true })), |_, _| {});
}

#[test]
fn cancel_during_iteration_returns_quickly() {
    for (id, kernel) in [("storage.seq", "read"), ("storage.random", "write")] {
        let c = ctx(107);
        let mut w = make(id);
        w.prepare(&c, &small(json!({ "kernel": kernel, "ops": 1_000_000 }))).expect("prepare");
        c.cancel.cancel();
        let t = std::time::Instant::now();
        let r = w.run_iteration(&c).expect("cancelled iteration is not an error");
        assert!(t.elapsed().as_secs() < 5);
        assert_eq!(r.ops, 0, "cancel before first submit");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }
}

#[test]
fn cancel_during_prepare_is_not_an_error() {
    let c = ctx(108);
    c.cancel.cancel();
    let mut w = make("storage.seq");
    w.prepare(&c, &small(json!({}))).expect("prepare ok when cancelled");
    let r = w.run_iteration(&c).expect("iteration");
    assert_eq!((r.ops, r.bytes), (0, 0));
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    w.teardown();
    assert!(!file_path(108).exists());
}

#[test]
fn size_rules_are_config_errors() {
    let c = ctx(109);
    for (id, p) in [
        // 8 MiB is not a multiple of 3 MiB.
        ("storage.seq", json!({ "file_mib": 8, "block_kib": 3072 })),
        // Fewer blocks than qd.
        ("storage.seq", json!({ "file_mib": 8, "block_kib": 4096, "qd": 4 })),
        // 2 GiB of I/O buffers.
        ("storage.seq", json!({ "file_mib": 65536, "block_kib": 65536, "qd": 32 })),
        // Random needs only one block, but the file must still be a multiple of the block.
        ("storage.random", json!({ "file_mib": 8, "block_kib": 1000 })),
    ] {
        let e = make(id).prepare(&c, &p).expect_err("config");
        assert_eq!(e.kind, ErrorKind::Config, "{p}: {}", e.message);
    }
}
