#![cfg(feature = "dynamic")]

use engine::{Engine, Registry, RunEvent, RunSpec, RunStatus};
use plugin_host::{LoadedPlugin, PluginError, load_plugin};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use workload_api::{CancelToken, ErrorKind, Mode, VerifyLevel, VerifyOutcome, WorkerCtx, Workload};

const ID: &str = "cpu.sample.xorshift";

fn sample_dll() -> PathBuf {
    static ONCE: OnceLock<PathBuf> = OnceLock::new();
    ONCE.get_or_init(|| {
        let root = std::path::absolute(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).expect("workspace root");
        let target = root.join("target").join("plugin-sample-test");
        let out = std::process::Command::new(env!("CARGO"))
            .args(["build", "-p", "plugin-sample", "--target-dir"])
            .arg(&target)
            .current_dir(&root)
            .output()
            .expect("spawn cargo");
        assert!(out.status.success(), "building plugin-sample failed:\n{}", String::from_utf8_lossy(&out.stderr));
        std::path::absolute(target.join("debug").join("plugin_sample.dll")).expect("dll path")
    })
    .clone()
}

fn load() -> LoadedPlugin {
    load_plugin(&sample_dll()).expect("load sample plugin")
}

fn ctx(cancel: CancelToken) -> WorkerCtx {
    WorkerCtx { worker_index: 0, worker_count: 1, seed: 42, cancel }
}

fn instance(params: Value) -> (Box<dyn Workload>, WorkerCtx, Result<(), workload_api::WlError>) {
    let p = load();
    let mut w = p.factories()[0].create();
    let c = ctx(CancelToken::new());
    let r = w.prepare(&c, &params);
    (w, c, r)
}

#[test]
fn t01_load_info() {
    let p = load();
    assert!(!p.info.name.is_empty());
    assert!(!p.info.version.is_empty());
    assert_eq!(p.info.workload_ids, vec![ID.to_string()]);
    assert_eq!(p.info.file_name, "plugin_sample.dll");
}

#[test]
fn t02_registers_in_engine() {
    let p = load();
    let mut r = Registry::new();
    for f in p.factories() {
        r.register(f).expect("register plugin workload");
    }
}

#[test]
fn t03_direct_calls() {
    let (mut w, c, r) = instance(json!({"words": 65536, "inject_errors": 0, "fail_prepare": false}));
    r.expect("prepare");
    let it = w.run_iteration(&c).expect("iteration");
    assert_eq!(it.ops, 65536);
    assert_eq!(it.bytes, 524_288);
    assert!(it.extra.iter().any(|m| m.name == "sample.checksum_low"));
    assert_eq!(w.verify(&c, VerifyLevel::Quick), VerifyOutcome::Pass);
    w.teardown();
}

#[test]
fn t04_inject_errors_and_reset() {
    let (mut w, c, r) = instance(json!({"words": 1024, "inject_errors": 3}));
    r.expect("prepare");
    w.run_iteration(&c).expect("it 1");
    w.run_iteration(&c).expect("it 2");
    assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors: 6, .. }));
    w.run_iteration(&c).expect("it 3");
    assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors: 3, .. }));
}

#[test]
fn t05_fail_prepare() {
    let (_w, _c, r) = instance(json!({"fail_prepare": true}));
    let e = r.expect_err("prepare must fail");
    assert_eq!(e.kind, ErrorKind::Config);
    assert!(e.message.contains("fail_prepare"), "{}", e.message);
}

#[test]
fn t06_describe_and_cancel_callback() {
    let p = load();
    let f = &p.factories()[0];

    let mut w = f.create();
    w.prepare(&ctx(CancelToken::new()), &json!({"words": 1024})).expect("prepare");
    let d = w.describe().expect("describe");
    assert_eq!(d["sample"], json!(true));
    assert_eq!(d["cancelled_at_prepare"], json!(false));
    assert_eq!(d["plugin"]["name"], json!(p.info.name));
    assert_eq!(d["plugin"]["version"], json!(p.info.version));
    assert_eq!(d["plugin"]["file"], json!("plugin_sample.dll"));

    let mut w = f.create();
    let t = CancelToken::new();
    t.cancel();
    w.prepare(&ctx(t), &json!({"words": 1024})).expect("prepare");
    assert_eq!(w.describe().expect("describe")["cancelled_at_prepare"], json!(true));
}

#[test]
fn t07_engine_end_to_end() {
    let p = load();
    let mut r = Registry::new();
    for f in p.factories() {
        r.register(f).expect("register");
    }
    let mut s = RunSpec::new(ID, Mode::Stress);
    s.threads = 1;
    s.max_iterations = Some(3);
    s.duration = Duration::from_secs(20);
    s.telemetry_interval = Duration::from_millis(50);
    let h = Engine::new(r).start(s, vec![]).expect("start");
    let mut evs = Vec::new();
    loop {
        let ev = h.events().recv_timeout(Duration::from_secs(20)).expect("event");
        let fin = matches!(ev, RunEvent::Finished(_));
        evs.push(ev);
        if fin {
            break;
        }
    }
    let sum = h.join();
    assert_eq!(sum.status, RunStatus::Completed);
    assert!(evs.iter().any(|e| matches!(e, RunEvent::Iteration(it) if it.ops > 0)));
    assert!(evs.iter().any(|e| matches!(e, RunEvent::WorkloadInfo { info, .. } if info.get("plugin").is_some())));
}

#[test]
fn t08_load_errors() {
    assert!(matches!(load_plugin(Path::new("relative/plugin.dll")), Err(PluginError::NotAbsolute(_))));
    let missing = std::path::absolute("C:\\definitely\\not\\here\\nope.dll").expect("abs");
    assert!(matches!(load_plugin(&missing), Err(PluginError::Load { .. })));
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    let k32 = Path::new(&root).join("System32").join("kernel32.dll");
    assert!(matches!(load_plugin(&k32), Err(PluginError::MissingEntry { .. })));
}

#[test]
fn t09_load_twice() {
    let a = load();
    let b = load();
    assert_eq!(a.info, b.info);
    let (mut w, c, r) = instance(json!({"words": 1024}));
    r.expect("prepare");
    w.run_iteration(&c).expect("iteration");
    let _ = Arc::strong_count(&a.factories()[0]);
}

#[test]
fn t10_contract_versions_match() {
    assert_eq!(plugin_abi::CONTRACT_VERSION, workload_api::CONTRACT_VERSION);
}

#[test]
fn t11_duplicate_registration_rejected() {
    let p = load();
    let mut r = Registry::new();
    let f = p.factories()[0].clone();
    r.register(f.clone()).expect("first");
    assert!(matches!(r.register(f), Err(engine::EngineError::DuplicateId(_))));
}
