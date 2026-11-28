//! Live GPU evidence for the M5b spike. All tests are ignored; run with `-- --ignored --nocapture`.
use std::time::Instant;
use workload_api::{CancelToken, VerifyLevel, VerifyOutcome, WorkerCtx};

fn ctx() -> WorkerCtx {
    WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn fp32_runs_and_verifies() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.fp32").expect("gpu.fp32");
    let d = f.descriptor();
    let mut w = f.create();
    let c = ctx();
    let t0 = Instant::now();
    w.prepare(&c, &d.default_params).expect("prepare");
    println!("prepare: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    for i in 0..5 {
        let t = Instant::now();
        let r = w.run_iteration(&c).expect("iteration");
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let metric = |n: &str| r.extra.iter().find(|m| m.name == n).map(|m| m.value);
        let gpu_ms = metric("gpu_ms");
        let tflops = gpu_ms.map(|ms| r.ops as f64 / (ms / 1e3) / 1e12);
        println!(
            "iter {i}: dispatches {:?} gpu_ms {:?} wall_ms {wall:.2} ops {} TFLOPS {:?}",
            metric("dispatches"),
            gpu_ms,
            r.ops,
            tflops
        );
    }
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    w.teardown();
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn fp32_cpu_model_comparison() {
    const R: f32 = 3.99;
    println!("{:>10} {:>8} {:>9} {:>8}", "inner_iters", "fused", "separate", "neither");
    for iters in [1u32, 16, 1024] {
        let (input, gpu) = workloads_gpu::spike_fp32_once(0x5EED_1234_ABCD_0001, 4096, iters).expect("gpu pass");
        let (mut fused_n, mut sep_n, mut neither) = (0, 0, 0);
        for (x0, g) in input.iter().zip(&gpu) {
            let (mut f, mut s) = (*x0, *x0);
            for _ in 0..iters {
                let t = R * f;
                f = (-t).mul_add(f, t);
                let t = R * s;
                s = (-t * s) + t;
            }
            let (mf, ms) = (f.to_bits() == g.to_bits(), s.to_bits() == g.to_bits());
            fused_n += usize::from(mf);
            sep_n += usize::from(ms);
            neither += usize::from(!mf && !ms);
        }
        println!("{iters:>10} {fused_n:>8} {sep_n:>9} {neither:>8}   (of {})", gpu.len());
    }
}
