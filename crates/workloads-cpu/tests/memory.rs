//! `cpu.memory` through the public API only.
use serde_json::json;
use workload_api::{CancelToken, VerifyLevel, VerifyOutcome, WorkerCtx, WorkloadFactory};

fn factory() -> std::sync::Arc<dyn WorkloadFactory> {
    workloads_cpu::factories().into_iter().find(|f| f.descriptor().id == "cpu.memory").expect("cpu.memory is registered")
}

#[test]
fn default_params_pass_the_schema() {
    let d = factory().descriptor();
    let validator = jsonschema::validator_for(&d.params_schema).expect("schema");
    let errs: Vec<String> = validator.iter_errors(&d.default_params).map(|e| e.to_string()).collect();
    assert!(errs.is_empty(), "{}", errs.join("; "));
    assert!(validator.is_valid(&json!({ "size_mib": 16, "records": 1024 })));
    assert!(!validator.is_valid(&json!({ "size_mib": 8 })));
    assert!(!validator.is_valid(&json!({ "records": 1_048_577 })));
    assert!(!validator.is_valid(&json!({ "other": 1 })));
}

#[test]
fn two_workers_run_and_verify() {
    let f = factory();
    let cancel = CancelToken::new();
    std::thread::scope(|s| {
        for worker in 0..2u32 {
            let f = f.clone();
            let cancel = cancel.clone();
            s.spawn(move || {
                let ctx = WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel };
                let mut w = f.create();
                w.prepare(&ctx, &json!({ "size_mib": 16, "records": 1024 })).expect("prepare");
                for n in 0..20 {
                    let r = w.run_iteration(&ctx).expect("iteration");
                    assert_eq!(r.ops, 1024);
                    assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass, "worker {worker} iteration {n}");
                }
                w.teardown();
            });
        }
    });
}
