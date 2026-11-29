//! Live D3D12 tests, run through the public factories. All are ignored; run with
//! `-- --ignored --nocapture --test-threads=1` (parallel live tests share one GPU).
#![cfg(windows)]
use std::time::Instant;
use workload_api::{CancelToken, VerifyLevel, VerifyOutcome, WorkerCtx};

fn ctx() -> WorkerCtx {
    WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
}

fn run_five(id: &str) -> u64 {
    run_five_with(id, &serde_json::json!({}))
}

/// Like run_five, with `overrides` (a JSON object) merged over the default params.
fn run_five_with(id: &str, overrides: &serde_json::Value) -> u64 {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
    let d = f.descriptor();
    let mut params = d.default_params.clone();
    for (k, v) in overrides.as_object().expect("object") {
        params[k] = v.clone();
    }
    let mut w = f.create();
    let c = ctx();
    let t0 = Instant::now();
    w.prepare(&c, &params).expect("prepare");
    println!("{id} prepare: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    println!("device: {:?}", w.describe());
    let mut last_ops = 0;
    for i in 0..5 {
        let r = w.run_iteration(&c).expect("iteration");
        let metric = |n: &str| r.extra.iter().find(|m| m.name == n).map(|m| m.value);
        let gpu_ms = metric("gpu_ms");
        let rate = gpu_ms.map(|ms| r.ops as f64 / (ms / 1e3) / 1e9);
        println!("{id} iter {i}: frames {:?} gpu_ms {gpu_ms:?} ops {} G{}/s {rate:?}", metric("frames"), r.ops, d.ops_unit);
        assert!(r.ops > 0);
        last_ops = r.ops;
    }
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    w.teardown();
    last_ops
}

#[test]
#[ignore = "needs a D3D12 GPU"]
fn raster_d3d12_runs_and_verifies() {
    assert!(run_five("gpu.raster.d3d12") > 0);
}

#[test]
#[ignore = "needs a D3D12 GPU"]
fn rt_d3d12_runs_and_verifies() {
    assert!(run_five("gpu.rt.d3d12") > 0);
}
