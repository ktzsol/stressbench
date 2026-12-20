//! Live GPU tests for the gpu.* workloads. All are ignored; run with `-- --ignored --nocapture --test-threads=1`
//! (parallel live tests share one GPU, so printed throughput is meaningless: fp32 showed 16 vs 42 TFLOPS serial).
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use workload_api::{CancelToken, VerifyLevel, VerifyOutcome, WorkerCtx};

fn ctx() -> WorkerCtx {
    WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn compute_fp32_runs_and_verifies() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.compute").expect("gpu.compute");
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
fn compute_describe_and_device_param() {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.compute").expect("gpu.compute");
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

/// Runs `id` five iterations with `overrides` (a JSON object) merged over the default params.
fn run_five_with(id: &str, overrides: &serde_json::Value) -> u64 {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
    let d = f.descriptor();
    let mut params = d.default_params.clone();
    for (k, v) in overrides.as_object().expect("object") {
        params[k] = v.clone();
    }
    let mut w = f.create();
    let c = ctx();
    w.prepare(&c, &params).expect("prepare");
    let mut last_ops = 0;
    for i in 0..5 {
        let r = w.run_iteration(&c).expect("iteration");
        let metric = |n: &str| r.extra.iter().find(|m| m.name == n).map(|m| m.value);
        let gpu_ms = metric("gpu_ms");
        let tops = gpu_ms.map(|ms| r.ops as f64 / (ms / 1e3) / 1e12);
        println!("{id} iter {i}: dispatches {:?} gpu_ms {gpu_ms:?} ops {} Tops/s {tops:?}", metric("dispatches"), r.ops);
        assert!(r.ops > 0);
        if id == "gpu.raster" || id == "gpu.ray" {
            let get = |n: &str| metric(n).unwrap_or_else(|| panic!("{id}: missing metric {n}"));
            let (min, max, first) = (get("ft_min_ms"), get("ft_max_ms"), get("ft_first_ms"));
            assert!(0.0 < min && min <= max, "{id}: ft min {min} max {max}");
            assert!(first > 0.0, "{id}: ft_first_ms {first}");
            let sum: f64 = r
                .extra
                .iter()
                .filter(|m| m.name.starts_with(workload_api::frametime::HIST_PREFIX))
                .map(|m| m.value)
                .sum();
            let frames = get("frames");
            assert!(sum > 0.0 && sum == frames, "{id}: hist frames {sum} vs frames metric {frames}");
            println!("{id} iter {i}: ft min {min:.3} max {max:.3} first {first:.3} ms, hist frames {sum}");
        }
        last_ops = r.ops;
    }
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    w.teardown();
    last_ops
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn compute_fp16_runs_and_verifies() {
    assert!(run_five_with("gpu.compute", &serde_json::json!({ "math": "fp16" })) > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn compute_int32_runs_and_verifies() {
    assert!(run_five_with("gpu.compute", &serde_json::json!({ "math": "int32" })) > 0);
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

#[test]
#[ignore = "needs a Vulkan GPU"]
fn heat_runs_and_verifies() {
    let params = serde_json::json!({ "lanes": 262_144, "vram_mib": 64, "target_ms": 50 });
    assert!(run_five_with("gpu.heat", &params) > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn raster_runs_and_verifies() {
    assert!(run_five_with("gpu.raster", &serde_json::json!({ "api": "vulkan" })) > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn ray_runs_and_verifies() {
    assert!(run_five_with("gpu.ray", &serde_json::json!({ "api": "vulkan" })) > 0);
}

/// `visible` opens a window on its own thread and presents one untimed frame per batch; the timed, checked work is
/// unchanged, so the same five iterations and the golden check must pass.
#[test]
#[ignore = "needs a Vulkan GPU and a desktop"]
fn raster_visible_runs_and_verifies() {
    let o = serde_json::json!({ "api": "vulkan", "visible": true, "width": 640, "height": 360, "target_ms": 20 });
    assert!(run_five_with("gpu.raster", &o) > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU and a desktop"]
fn ray_visible_runs_and_verifies() {
    let o = serde_json::json!({
        "api": "vulkan", "visible": true, "width": 640, "height": 360, "rays": 4, "target_ms": 20
    });
    assert!(run_five_with("gpu.ray", &o) > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn vram_runs_and_verifies() {
    assert!(run_five_with("gpu.vram", &serde_json::json!({ "size_mib": 256 })) > 0);
}

/// Defaults (production prepare): iterates until a full cycle (10 passes) has completed.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn vram_defaults_cycle() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.vram").expect("gpu.vram");
    let d = f.descriptor();
    let mut w = f.create();
    let c = ctx();
    let t0 = Instant::now();
    w.prepare(&c, &d.default_params).expect("prepare");
    println!("prepare: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let (mut last, mut passes, mut iters) = (None, 0u32, 0u32);
    while passes < 10 && iters < 2000 {
        let t = Instant::now();
        let r = w.run_iteration(&c).expect("iteration");
        let wall = t.elapsed().as_secs_f64();
        let metric = |n: &str| r.extra.iter().find(|m| m.name == n).map(|m| m.value);
        if iters == 0 {
            println!("tested_mib {:?} chunks {:?} vram_free_mib {:?}", metric("tested_mib"), metric("chunks"), metric("vram_free_mib"));
        }
        let key = (metric("pattern_test").expect("pattern_test") as u32, metric("phase").expect("phase") as u32);
        if last.is_some_and(|l| l != key) {
            passes += 1;
        }
        last = Some(key);
        println!(
            "iter {iters}: test {} phase {} ms {:.2} chunks_swept {:?} GB/s {:.1}",
            key.0,
            key.1,
            wall * 1e3,
            metric("chunks_swept"),
            r.bytes as f64 / wall / 1e9
        );
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "iteration {iters}");
        iters += 1;
    }
    assert!(passes >= 10, "cycle not completed in {iters} iterations");
    w.teardown();
}

fn epoch_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).expect("clock").as_millis()
}

/// Runs `id` with `overrides` for about `secs` seconds and prints one summary line (dispatches, ms per dispatch,
/// TFLOPS, load GB/s, epoch-ms window); returns false if prepare failed with a Config error (the point is skipped).
fn sweep_point(label: &str, id: &str, overrides: &serde_json::Value, secs: f64) -> bool {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
    let d = f.descriptor();
    let mut params = d.default_params.clone();
    for (k, v) in overrides.as_object().expect("object") {
        params[k] = v.clone();
    }
    let mut w = f.create();
    let c = ctx();
    if let Err(e) = w.prepare(&c, &params) {
        assert_eq!(e.kind, workload_api::ErrorKind::Config, "{label}: {e}");
        println!("{label}: skipped: {e}");
        return false;
    }
    let (start_ms, t0) = (epoch_ms(), Instant::now());
    let (mut ops, mut bytes, mut gpu_ms, mut disp, mut iters) = (0u128, 0u128, 0f64, 0u128, 0u128);
    while t0.elapsed().as_secs_f64() < secs {
        let r = w.run_iteration(&c).expect("iteration");
        ops += u128::from(r.ops);
        bytes += u128::from(r.bytes);
        gpu_ms += r.extra.iter().find(|m| m.name == "gpu_ms").map_or(0.0, |m| m.value);
        disp = r.extra.iter().find(|m| m.name == "dispatches").map_or(0, |m| m.value as u128);
        iters += 1;
    }
    let end_ms = epoch_ms();
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{label}");
    w.teardown();
    let s = gpu_ms / 1e3;
    println!(
        "{label}: dispatches {disp} ms/dispatch {:.3} start_ms {start_ms} end_ms {end_ms} TFLOPS {:.2} load GB/s {:.1}",
        gpu_ms / (iters.max(1) * disp.max(1)) as f64,
        ops as f64 / s / 1e12,
        bytes as f64 / s / 1e9
    );
    true
}

/// Informational sweep for choosing the default alu_steps; log GPU power externally while it runs.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn heat_sweep() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    for alu in [256u64, 512, 768, 1024, 1536, 2048, 4096] {
        let inner = (16_384 / alu).max(1);
        sweep_point(
            &format!("alu {alu} inner {inner}"),
            "gpu.heat",
            &serde_json::json!({ "alu_steps": alu, "inner_iters": inner }),
            8.0,
        );
    }
    // Control: rev1's exact configuration (alu 256, inner 256), to show the effect of hoisting the loads.
    sweep_point(
        "control alu 256 inner 256",
        "gpu.heat",
        &serde_json::json!({ "alu_steps": 256, "inner_iters": 256 }),
        8.0,
    );
    sweep_point("fp32 baseline", "gpu.compute", &serde_json::json!({ "math": "fp32" }), 8.0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn bandwidth_runs_and_verifies() {
    assert!(run_five_with("gpu.bandwidth", &serde_json::json!({ "size_mib": 256 })) > 0);
}

/// What one timed loop of `measure` saw: sums over its iterations.
struct Measured {
    ops: u128,
    bytes: u128,
    /// Sum of the wall time of every `run_iteration` call, in seconds (what the engine divides by).
    wall: f64,
    /// Sum of the `gpu_ms` extras in seconds; None when an iteration had no timestamps.
    gpu: Option<f64>,
    /// The `passes` extra of the last iteration (0 when the workload has none).
    passes: f64,
    /// The `set_mib` extra (0 when the workload has none).
    set_mib: f64,
    /// Bytes moved by the timed stress pass alone (`bytes` less the untimed check read), for the GPU-time rate.
    gpu_bytes: f64,
}

impl Measured {
    fn ops_per_s(&self) -> f64 {
        self.ops as f64 / self.wall
    }

    fn gib_per_s_wall(&self) -> f64 {
        self.bytes as f64 / self.wall / (1u64 << 30) as f64
    }

    fn gib_per_s_gpu(&self) -> Option<f64> {
        self.gpu.map(|g| self.gpu_bytes / g / (1u64 << 30) as f64)
    }
}

/// Prepares `id` with `overrides` over its defaults, runs iterations for about `secs` seconds (prepare excluded),
/// checks that verify passes and tears down. Err = the prepare error (the point is skipped).
fn measure(id: &str, overrides: &serde_json::Value, secs: f64) -> Result<Measured, workload_api::WlError> {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
    let mut params = f.descriptor().default_params;
    for (k, v) in overrides.as_object().expect("object") {
        params[k] = v.clone();
    }
    let mut w = f.create();
    let c = ctx();
    w.prepare(&c, &params)?;
    let mut m = Measured { ops: 0, bytes: 0, wall: 0.0, gpu: Some(0.0), passes: 0.0, set_mib: 0.0, gpu_bytes: 0.0 };
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        let t = Instant::now();
        let r = w.run_iteration(&c).expect("iteration");
        m.wall += t.elapsed().as_secs_f64();
        m.ops += u128::from(r.ops);
        m.bytes += u128::from(r.bytes);
        let metric = |n: &str| r.extra.iter().find(|x| x.name == n).map(|x| x.value);
        m.gpu = m.gpu.zip(metric("gpu_ms")).map(|(a, b)| a + b / 1e3);
        m.passes = metric("passes").unwrap_or(0.0);
        m.set_mib = metric("set_mib").unwrap_or(0.0);
        // gpu.bandwidth: 2 * passes of the set in the timed pass, plus one check read; others time all of their bytes.
        let share = if m.passes > 0.0 { 2.0 * m.passes / (2.0 * m.passes + 1.0) } else { 1.0 };
        m.gpu_bytes += r.bytes as f64 * share;
    }
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{id} {overrides}");
    w.teardown();
    Ok(m)
}

/// Informational: how the rate of gpu.bandwidth depends on the working set (against gpu.compute for scale).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn bandwidth_measure_sweep() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    println!("{:>9} {:>7} {:>12} {:>12}   (GiB/s gpu counts the timed stream passes only)", "size_mib", "passes", "GiB/s wall", "GiB/s gpu");
    for size in [1u64, 4, 16, 64, 256, 1024] {
        match measure("gpu.bandwidth", &serde_json::json!({ "size_mib": size }), 2.0) {
            Ok(m) => println!(
                "{size:>9} {:>7} {:>12.1} {:>12}",
                m.passes,
                m.gib_per_s_wall(),
                m.gib_per_s_gpu().map_or("-".to_string(), |g| format!("{g:.1}"))
            ),
            Err(e) => println!("{size:>9}: skipped: {e}"),
        }
    }
    let d = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.compute").expect("compute");
    let max = d.descriptor().params_schema["properties"]["elements"]["maximum"].as_u64().unwrap_or(0);
    let mut cases = vec![("gpu.compute defaults".to_string(), serde_json::json!({}))];
    if max >= 67_108_864 {
        cases.push(("gpu.compute elements 67108864 (256 MiB)".to_string(), serde_json::json!({ "elements": 67_108_864u64 })));
    } else {
        println!("gpu.compute elements 67108864 (256 MiB): skipped: the parameter allows at most {max}");
    }
    for (label, o) in cases {
        match measure("gpu.compute", &o, 2.0) {
            Ok(m) => println!("{label}: {:.4e} ops/s by wall clock", m.ops_per_s()),
            Err(e) => println!("{label}: skipped: {e}"),
        }
    }
}

/// The reference measurement: three repeats of 20 s, each a fresh prepare; MiB/s = sum(ops) / sum(wall seconds), the
/// engine's formula for a benchmark part.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn bandwidth_measure_repeats() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    let mut rates = Vec::new();
    for i in 0..3 {
        let m = measure("gpu.bandwidth", &serde_json::json!({}), 20.0).expect("measure");
        let rate = m.ops_per_s();
        println!(
            "repeat {i}: {rate:.1} MiB/s (set {} MiB, passes {}, {:.1} GiB/s wall)",
            m.set_mib,
            m.passes,
            m.gib_per_s_wall()
        );
        rates.push(rate);
    }
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    let (min, max) = rates.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &r| (lo.min(r), hi.max(r)));
    println!("values {rates:?} MiB/s");
    println!("mean {mean:.1} MiB/s, spread {:.2} %", (max - min) / mean * 100.0);
}
