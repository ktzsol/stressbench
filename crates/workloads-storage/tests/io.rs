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
    run_case("storage.throughput", 100, small(json!({})), |ops, bytes| {
        assert_eq!(ops, 8);
        assert_eq!(bytes, 8 << 20);
    });
}

#[test]
fn seq_write() {
    run_case("storage.throughput", 101, small(json!({ "kernel": "write" })), |ops, bytes| {
        assert_eq!(ops, 8);
        assert_eq!(bytes, 8 << 20);
    });
}

#[test]
fn seq_write_header_check_quick() {
    run_case("storage.throughput", 102, small(json!({ "kernel": "write", "check": "header", "block_kib": 1024 })), |_, _| {});
}

#[test]
fn random_read() {
    run_case("storage.responsiveness", 103, small(json!({ "block_kib": 4 })), |ops, bytes| {
        assert_eq!(ops, 200);
        assert_eq!(bytes, 200 * 4096);
    });
}

#[test]
fn random_write() {
    run_case("storage.responsiveness", 104, small(json!({ "kernel": "write", "block_kib": 4 })), |ops, bytes| {
        assert_eq!(ops, 200);
        assert_eq!(bytes, 200 * 4096);
    });
}

#[test]
fn random_mixed() {
    run_case("storage.responsiveness", 105, small(json!({ "kernel": "mixed", "block_kib": 8, "read_pct": 50 })), |ops, bytes| {
        assert!(ops > 0 && ops <= 200);
        assert_eq!(bytes, ops * 8192);
    });
}

#[test]
fn write_through_runs() {
    run_case("storage.responsiveness", 106, small(json!({ "kernel": "write", "write_through": true })), |_, _| {});
}

#[test]
fn cancel_during_iteration_returns_quickly() {
    for (id, kernel) in [("storage.throughput", "read"), ("storage.responsiveness", "write")] {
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
    let mut w = make("storage.throughput");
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
        ("storage.throughput", json!({ "file_mib": 8, "block_kib": 3072 })),
        // Fewer blocks than qd.
        ("storage.throughput", json!({ "file_mib": 8, "block_kib": 4096, "qd": 4 })),
        // 2 GiB of I/O buffers.
        ("storage.throughput", json!({ "file_mib": 65536, "block_kib": 65536, "qd": 32 })),
        // Random needs only one block, but the file must still be a multiple of the block.
        ("storage.responsiveness", json!({ "file_mib": 8, "block_kib": 1000 })),
    ] {
        let e = make(id).prepare(&c, &p).expect_err("config");
        assert_eq!(e.kind, ErrorKind::Config, "{p}: {}", e.message);
    }
}

fn slc_params() -> Value {
    json!({ "file_mib": 64, "window_mib": 16, "block_kib": 1024, "qd": 4 })
}

fn metric(r: &workload_api::IterationResult, name: &str) -> f64 {
    r.extra.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("missing metric {name}")).value
}

#[test]
fn slc_write_pass_then_full_check() {
    let c = ctx(120);
    let mut w = make("storage.sustained");
    w.prepare(&c, &slc_params()).expect("prepare");
    let d = w.describe().expect("describe");
    println!("valid_data_preset = {}", d["valid_data_preset"]);
    assert!(d["valid_data_preset"].is_boolean());
    let preset = d["valid_data_preset"].as_bool().expect("bool");
    let mut i = 0;
    while !w.finished() {
        assert!(i < 10, "the workload must finish after its write pass");
        let r = w.run_iteration(&c).expect("iteration");
        assert_eq!(r.bytes, 16 << 20, "iteration {i}");
        assert_eq!(r.ops, 16, "iteration {i}");
        assert_eq!(metric(&r, "result.valid_data_preset"), f64::from(u8::from(preset)), "iteration {i}");
        for gone in ["phase", "pass"] {
            assert!(!r.extra.iter().any(|m| m.name == gone), "iteration {i}: extra {gone}");
        }
        let gib = 16.0 * (i + 1) as f64 / 1024.0;
        assert!((metric(&r, "written_gib") - gib).abs() < 1e-9, "iteration {i}: {}", metric(&r, "written_gib"));
        assert!((metric(&r, "result.first_pass_gib") - metric(&r, "written_gib")).abs() < 1e-9);
        assert_eq!(metric(&r, "result.write_pass_complete"), if i == 3 { 1.0 } else { 0.0 }, "iteration {i}");
        assert!(r.extra.iter().any(|m| m.name == "result.cliff_detected"), "iteration {i}");
        assert!(metric(&r, "window_mibs").is_finite());
        // After the last window this is the full read-back check of the whole file.
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "iteration {i}");
        i += 1;
    }
    assert_eq!(i, 4, "four windows of 16 MiB");
    w.teardown();
    assert!(!file_path(120).exists());
}

#[test]
fn slc_cut_short_reports_what_it_wrote() {
    let c = ctx(124);
    let mut w = make("storage.sustained");
    w.prepare(&c, &slc_params()).expect("prepare");
    let mut last = None;
    for _ in 0..2 {
        last = Some(w.run_iteration(&c).expect("iteration"));
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }
    let r = last.expect("two iterations");
    assert!(!w.finished());
    assert_eq!(metric(&r, "result.write_pass_complete"), 0.0);
    assert!((metric(&r, "written_gib") - 32.0 / 1024.0).abs() < 1e-9, "{}", metric(&r, "written_gib"));
    w.teardown();
    assert!(!file_path(124).exists());
}

#[test]
fn storage_descriptor_versions() {
    for (id, version) in [("storage.sustained", "0.2.0"), ("storage.throughput", "0.1.0"), ("storage.responsiveness", "0.1.0")] {
        let f = workloads_storage::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
        assert_eq!(f.descriptor().version, version, "{id}");
    }
}

#[test]
fn slc_config_errors() {
    let c = ctx(122);
    let two = WorkerCtx { worker_count: 2, ..ctx(122) };
    let e = make("storage.sustained").prepare(&two, &slc_params()).expect_err("two workers");
    assert_eq!(e.kind, ErrorKind::Config);
    assert!(e.message.contains("one worker"), "{}", e.message);
    for (p, needle) in [
        (json!({ "file_mib": 64, "window_mib": 48, "block_kib": 1024, "qd": 4 }), "multiple of window_mib"),
        (json!({ "file_mib": 192, "window_mib": 64, "block_kib": 3072, "qd": 4 }), "multiple of block_kib"),
        (json!({ "kernel": "read" }), "kernel"),
    ] {
        let e = make("storage.sustained").prepare(&c, &p).expect_err("config");
        assert_eq!(e.kind, ErrorKind::Config, "{p}: {}", e.message);
        assert!(e.message.contains(needle), "{p}: {}", e.message);
    }
    assert!(!file_path(122).exists());
}

#[test]
fn slc_cancel_returns_quickly_and_verify_passes() {
    let c = ctx(123);
    let mut w = make("storage.sustained");
    w.prepare(&c, &json!({ "file_mib": 4096, "window_mib": 2048, "block_kib": 1024, "qd": 4 })).expect("prepare");
    c.cancel.cancel();
    let t = std::time::Instant::now();
    let r = w.run_iteration(&c).expect("cancelled iteration is not an error");
    assert!(t.elapsed().as_secs() < 5);
    assert_eq!(r.bytes, 0);
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    w.teardown();
}

#[test]
fn nvme_health_monitoring_live() {
    let c = ctx(130);
    let mut w = make("storage.throughput");
    w.prepare(&c, &small(json!({}))).expect("prepare");
    let d = w.describe().expect("describe");
    let nvme = &d["nvme"];
    println!("describe()[\"nvme\"] = {nvme}");
    assert!(nvme.is_object());
    assert!(nvme["drives"].is_array());
    assert!(nvme["notes"].is_array());
    let monitored = !nvme["drives"].as_array().unwrap().is_empty();
    let r = w.run_iteration(&c).expect("iteration");
    if monitored {
        assert!(r.extra.iter().any(|m| m.name == "result.nvme_media_errors_delta"));
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }
    w.teardown();
}
