//! Live GPU tests for the gpu.* workloads. All are ignored; run with `-- --ignored --nocapture --test-threads=1`
//! (parallel live tests share one GPU, so printed throughput is meaningless: fp32 showed 16 vs 42 TFLOPS serial).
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

#[test]
#[ignore = "needs a Vulkan GPU"]
fn fp32_describe_and_device_param() {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.fp32").expect("gpu.fp32");
    let d = f.descriptor();
    let mut w = f.create();
    assert!(w.describe().is_none(), "describe before prepare");
    w.prepare(&ctx(), &d.default_params).expect("prepare");
    let info = w.describe().expect("describe");
    println!("describe: {info}");
    assert_eq!(info["kind"], "gpu");
    assert_eq!(info["api"], "vulkan");
    assert!(info["vulkan_index"].as_u64().is_some_and(|i| i < 16));
    let pci = info["pci_bus_id"].as_str().expect("pci_bus_id");
    let b = pci.as_bytes();
    assert!(pci.len() == 16 && b[8] == b':' && b[11] == b':' && b[14] == b'.', "{pci}");
    assert!(pci.bytes().all(|c| matches!(c, b':' | b'.') || c.is_ascii_hexdigit()), "{pci}");
    let luid = info["luid"].as_str().expect("luid");
    assert!(luid.len() == 16 && luid.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()), "{luid}");
    w.teardown();

    let mut bad = f.create();
    let mut p = d.default_params.clone();
    p["device"] = serde_json::json!(15);
    let e = bad.prepare(&ctx(), &p).expect_err("device 15 must fail");
    assert_eq!(e.kind, workload_api::ErrorKind::Config, "{e}");
}

fn run_five(id: &str) -> u64 {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
    let d = f.descriptor();
    let mut w = f.create();
    let c = ctx();
    w.prepare(&c, &d.default_params).expect("prepare");
    let mut last_ops = 0;
    for i in 0..5 {
        let r = w.run_iteration(&c).expect("iteration");
        let metric = |n: &str| r.extra.iter().find(|m| m.name == n).map(|m| m.value);
        let gpu_ms = metric("gpu_ms");
        let tops = gpu_ms.map(|ms| r.ops as f64 / (ms / 1e3) / 1e12);
        println!("{id} iter {i}: dispatches {:?} gpu_ms {gpu_ms:?} ops {} Tops/s {tops:?}", metric("dispatches"), r.ops);
        assert!(r.ops > 0);
        last_ops = r.ops;
    }
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    w.teardown();
    last_ops
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn fp16_runs_and_verifies() {
    assert!(run_five("gpu.fp16") > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn int_runs_and_verifies() {
    assert!(run_five("gpu.int") > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn int_matches_cpu_reference() {
    let (input, out) = workloads_gpu::spike_int_once(7, 4096, 16).expect("gpu pass");
    assert_eq!(input.len(), 4096);
    assert_eq!(out.len(), 4096);
    for (i, (x, g)) in input.iter().zip(&out).enumerate() {
        assert_eq!(*g, workloads_gpu::int_hash_cpu(*x, 16), "word {i}");
    }
}

/// Decode a normal half (exponent field 1..=30) to f32; panics on zero/denormal/inf/nan.
fn half_to_f32(h: u32) -> f32 {
    let (e, m) = ((h >> 10) & 0x1f, h & 0x3ff);
    assert!(h >> 15 == 0 && e != 0 && e != 31, "unexpected half {h:#06x}");
    (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15)
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn fp16_values_stay_in_unit_interval() {
    let (_, out) = workloads_gpu::spike_fp16_once(7, 8192, 1024).expect("gpu pass");
    assert_eq!(out.len(), 4096);
    for w in out {
        for h in [w & 0xffff, w >> 16] {
            let v = half_to_f32(h);
            assert!(v > 0.0 && v < 1.0, "{v}");
        }
    }
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn fp16_coupling_spreads_errors() {
    let (input, a) = workloads_gpu::spike_fp16_once(7, 8192, 1024).expect("gpu pass");
    let mut perturbed = input.clone();
    perturbed[0] ^= 1;
    let b = workloads_gpu::spike_fp16_words(&perturbed, 8192, 1024).expect("gpu pass 2");
    assert_eq!((a.len(), b.len()), (4096, 4096));
    for i in 0..4 {
        assert_ne!(a[i], b[i], "thread 0 word {i} should differ");
    }
    assert!(a[4..] == b[4..], "other threads must be unaffected");
}
