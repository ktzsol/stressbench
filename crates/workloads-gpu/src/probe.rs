//! Dev-only probe for tuning default scenes: runs one GPU workload with JSON param overrides taken from the
//! STRESSBENCH_PROBE env var and prints the GPU-time FPS per iteration plus the process's measured VRAM usage. It is
//! #[ignore]d, so cc-verify never runs it.
use crate::d3d12::process_vram_bytes;
use serde_json::{Map, Value};
use std::time::Instant;
use workload_api::{CancelToken, VerifyLevel, VerifyOutcome, WorkerCtx};

const USAGE: &str = "set STRESSBENCH_PROBE to a JSON object, e.g. \
    {\"id\":\"gpu.raster\",\"api\":\"d3d12\",\"width\":1920,\"height\":1080,\"shade_iters\":160,\"iters\":6}";

const MB: f64 = 1_048_576.0;

fn ctx() -> WorkerCtx {
    WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
}

#[test]
#[ignore = "dev probe: set STRESSBENCH_PROBE"]
fn probe_from_env() {
    let raw = std::env::var("STRESSBENCH_PROBE").unwrap_or_else(|_| panic!("{USAGE}"));
    let mut over: Map<String, Value> = match serde_json::from_str(&raw) {
        Ok(Value::Object(m)) => m,
        _ => panic!("STRESSBENCH_PROBE is not a JSON object; {USAGE}"),
    };
    let id = match over.remove("id") {
        Some(Value::String(s)) => s,
        _ => panic!("STRESSBENCH_PROBE needs a string \"id\"; {USAGE}"),
    };
    let iters = over.remove("iters").map_or(6, |v| v.as_u64().expect("\"iters\" must be an unsigned integer")).max(2);

    let factory = crate::factories()
        .into_iter()
        .find(|f| f.descriptor().id == id)
        .unwrap_or_else(|| panic!("no GPU workload with id {id}"));
    let mut params = factory.descriptor().default_params;
    let obj = params.as_object_mut().expect("default_params is an object");
    for (k, v) in over {
        obj.insert(k, v);
    }
    let pj = serde_json::to_string(&params).expect("params serialise");
    let idx = params.get("device").and_then(Value::as_i64).filter(|&d| d >= 0).unwrap_or(0) as usize;

    let vram_before = process_vram_bytes(idx).expect("process_vram_bytes before prepare");
    let ctx = ctx();
    let mut w = factory.create();
    let t0 = Instant::now();
    let prep = w.prepare(&ctx, &params);
    let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Err(e) = prep {
        println!("PROBE prepare_error id={id} params={pj} kind={:?} message={}", e.kind, e.message);
        return;
    }
    let vram_prepared = process_vram_bytes(idx).expect("process_vram_bytes after prepare");

    let (mut sum_frames, mut sum_s) = (0.0f64, 0.0f64);
    let (mut fps_min, mut fps_max) = (f64::INFINITY, 0.0f64);
    for i in 0..iters {
        let r = w.run_iteration(&ctx).expect("run_iteration");
        let metric = |n: &str| {
            r.extra.iter().find(|m| m.name == n).unwrap_or_else(|| panic!("missing metric {n}")).value
        };
        let (f, ms) = (metric("frames"), metric("gpu_ms"));
        let fps = f / (ms / 1000.0);
        println!("probe iter {i}: frames {f} gpu_ms {ms:.3} fps {fps:.1}");
        if i > 0 {
            sum_frames += f;
            sum_s += ms / 1000.0;
            fps_min = fps_min.min(fps);
            fps_max = fps_max.max(fps);
        }
    }
    assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass);
    let vram_peak = process_vram_bytes(idx).expect("process_vram_bytes after run");
    println!(
        "PROBE id={id} params={pj} prepare_ms={prepare_ms:.0} fps_mean={:.1} fps_min={fps_min:.1} fps_max={fps_max:.1} \
         vram_before_mb={:.1} vram_prepared_mb={:.1} vram_delta_mb={:.1} vram_after_run_mb={:.1}",
        sum_frames / sum_s,
        vram_before as f64 / MB,
        vram_prepared as f64 / MB,
        (vram_prepared as f64 - vram_before as f64) / MB,
        vram_peak as f64 / MB,
    );
    w.teardown();
}
