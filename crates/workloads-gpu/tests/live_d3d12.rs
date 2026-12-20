//! Live D3D12 and cross-API tests, run through the public factories. All are ignored; run with
//! `-- --ignored --nocapture --test-threads=1` (parallel live tests share one GPU).
#![cfg(windows)]
use std::time::Instant;
use workload_api::{CancelToken, VerifyLevel, VerifyOutcome, WorkerCtx};

fn ctx() -> WorkerCtx {
    WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
}

/// Runs `id` five iterations with `overrides` (a JSON object) merged over the default params.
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
#[ignore = "needs a D3D12 GPU"]
fn raster_d3d12_runs_and_verifies() {
    assert!(run_five_with("gpu.raster", &serde_json::json!({ "api": "d3d12" })) > 0);
}

#[test]
#[ignore = "needs a D3D12 GPU"]
fn ray_d3d12_runs_and_verifies() {
    assert!(run_five_with("gpu.ray", &serde_json::json!({ "api": "d3d12" })) > 0);
}

/// `visible` opens a window on its own thread and presents one untimed frame per batch; the timed, checked work is
/// unchanged, so the same five iterations and the golden check must pass.
#[test]
#[ignore = "needs a D3D12 GPU and a desktop"]
fn raster_visible_runs_and_verifies() {
    let o = serde_json::json!({ "api": "d3d12", "visible": true, "width": 640, "height": 360, "target_ms": 20 });
    assert!(run_five_with("gpu.raster", &o) > 0);
}

#[test]
#[ignore = "needs a D3D12 GPU and a desktop"]
fn ray_visible_runs_and_verifies() {
    let o = serde_json::json!({
        "api": "d3d12", "visible": true, "width": 640, "height": 360, "rays": 4, "target_ms": 20
    });
    assert!(run_five_with("gpu.ray", &o) > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn raster_vulkan_runs_and_verifies() {
    assert!(run_five_with("gpu.raster", &serde_json::json!({ "api": "vulkan" })) > 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn ray_vulkan_runs_and_verifies() {
    assert!(run_five_with("gpu.ray", &serde_json::json!({ "api": "vulkan" })) > 0);
}

/// Prepares `id` with `overrides` merged over its defaults and returns (describe JSON, the params used).
fn describe_of(id: &str, overrides: serde_json::Value) -> serde_json::Value {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == id).expect(id);
    let mut params = f.descriptor().default_params;
    for (k, v) in overrides.as_object().expect("object") {
        params[k] = v.clone();
    }
    let mut w = f.create();
    w.prepare(&ctx(), &params).unwrap_or_else(|e| panic!("{id} {overrides}: prepare: {e}"));
    let info = w.describe().expect("describe");
    w.teardown();
    info
}

/// One `device` index names the same physical GPU in both APIs and in the Vulkan-only workloads.
#[test]
#[ignore = "needs a D3D12 GPU and a Vulkan GPU"]
fn device_index_names_the_same_gpu_in_both_apis() {
    for device in [-1i64, 0] {
        let small = |api: &str| serde_json::json!({ "api": api, "device": device, "width": 640, "height": 360, "target_ms": 20 });
        let dx = describe_of("gpu.raster", small("d3d12"));
        let vk = describe_of("gpu.raster", small("vulkan"));
        let compute = describe_of("gpu.compute", serde_json::json!({ "device": device, "elements": 4096 }));
        println!("device {device}: d3d12 {dx}
  vulkan {vk}
  compute {compute}");
        assert_eq!(dx["api"], "d3d12");
        assert_eq!(vk["api"], "vulkan");
        assert_eq!(compute["api"], "vulkan");
        let luid = dx["luid"].as_str().expect("d3d12 luid");
        assert_eq!(vk["luid"].as_str(), Some(luid), "device {device}: raster vulkan LUID");
        assert_eq!(compute["luid"].as_str(), Some(luid), "device {device}: compute LUID");
        let pci = dx["pci_bus_id"].as_str().expect("d3d12 pci_bus_id");
        assert_eq!(vk["pci_bus_id"].as_str(), Some(pci), "device {device}: raster vulkan PCI");
        assert_eq!(compute["pci_bus_id"].as_str(), Some(pci), "device {device}: compute PCI");
        // The unified index is the DXGI index; -1 is the first usable GPU, which is index 0 on a one-GPU machine.
        assert_eq!(vk["vulkan_index"], dx["d3d12_index"], "device {device}");
        assert_eq!(compute["vulkan_index"], dx["d3d12_index"], "device {device}");
        if device == 0 {
            assert_eq!(dx["d3d12_index"], 0);
        }
    }
}

/// An index past the last GPU is a Config error in both APIs.
#[test]
#[ignore = "needs a D3D12 GPU and a Vulkan GPU"]
fn device_out_of_range_is_config_in_both_apis() {
    for api in ["d3d12", "vulkan"] {
        let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.raster").expect("gpu.raster");
        let mut params = f.descriptor().default_params;
        params["api"] = serde_json::json!(api);
        params["device"] = serde_json::json!(15);
        let e = f.create().prepare(&ctx(), &params).expect_err("device 15 must fail");
        assert_eq!(e.kind, workload_api::ErrorKind::Config, "{api}: {e}");
        assert!(e.message.contains("no GPU at index 15"), "{api}: {e}");
    }
}

/// What one measured `gpu.mixed` run produced.
struct MixedMeasured {
    ops: u128,
    /// Sum of the wall time of every `run_iteration` call, in seconds (what the engine divides by).
    wall: f64,
    prepare_s: f64,
    frames: f64,
    gpu_ms_per_frame: f64,
    triangles: f64,
    vram_mib: f64,
}

impl MixedMeasured {
    fn rate(&self) -> f64 {
        self.ops as f64 / self.wall
    }
}

/// Prepares `gpu.mixed` with `overrides` over its defaults, runs iterations for about `secs` seconds (prepare
/// excluded), checks that verify passes and tears down. Err = the prepare error (the point is skipped).
fn measure_mixed(overrides: &serde_json::Value, secs: f64) -> Result<MixedMeasured, workload_api::WlError> {
    let f = workloads_gpu::factories().into_iter().find(|f| f.descriptor().id == "gpu.mixed").expect("gpu.mixed");
    let mut params = f.descriptor().default_params;
    for (k, v) in overrides.as_object().expect("object") {
        params[k] = v.clone();
    }
    let mut w = f.create();
    let c = ctx();
    let t0 = Instant::now();
    w.prepare(&c, &params)?;
    let prepare_s = t0.elapsed().as_secs_f64();
    let mut m = MixedMeasured {
        ops: 0,
        wall: 0.0,
        prepare_s,
        frames: 0.0,
        gpu_ms_per_frame: 0.0,
        triangles: 0.0,
        vram_mib: 0.0,
    };
    let (mut gpu_ms, mut frames) = (0.0, 0.0);
    let t1 = Instant::now();
    while t1.elapsed().as_secs_f64() < secs {
        let t = Instant::now();
        let r = w.run_iteration(&c).expect("iteration");
        m.wall += t.elapsed().as_secs_f64();
        m.ops += u128::from(r.ops);
        let metric = |n: &str| r.extra.iter().find(|x| x.name == n).map(|x| x.value);
        gpu_ms += metric("gpu_ms").unwrap_or(0.0);
        frames += metric("frames").unwrap_or(0.0);
        m.frames = metric("frames").unwrap_or(0.0);
        m.triangles = metric("triangles").unwrap_or(0.0);
        m.vram_mib = metric("vram_mib").unwrap_or(0.0);
    }
    m.gpu_ms_per_frame = if frames > 0.0 { gpu_ms / frames } else { 0.0 };
    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "gpu.mixed {overrides}");
    w.teardown();
    Ok(m)
}

fn print_mixed_point(label: &str, m: &MixedMeasured) {
    println!(
        "{label:>14} {:>12.4e} {:>9.3} {:>7} {:>8.1} {:>9.2} {:>11.0} {:>9.0}",
        m.rate(),
        m.gpu_ms_per_frame,
        m.frames,
        m.prepare_s,
        m.triangles / 1e6,
        m.vram_mib,
        m.wall
    );
}

fn print_mixed_header(what: &str) {
    println!(
        "{what:>14} {:>12} {:>9} {:>7} {:>8} {:>9} {:>11} {:>9}",
        "pixel/s", "ms/frame", "frames", "prep s", "Mtri", "vram MiB", "wall s"
    );
}

/// Informational: how the rate of gpu.mixed depends on the texture size (the data that only fits in VRAM). The
/// texture share of the rate is 1 - rate(1024 MiB) / rate(1 MiB).
#[test]
#[ignore = "needs a D3D12 GPU with DXR 1.1"]
fn mixed_measure_texture_sweep() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    print_mixed_header("texture_mib");
    let mut rates = Vec::new();
    for mib in [1u64, 16, 64, 256, 1024] {
        match measure_mixed(&serde_json::json!({ "texture_mib": mib }), 5.0) {
            Ok(m) => {
                print_mixed_point(&mib.to_string(), &m);
                rates.push((mib, m.rate()));
            }
            Err(e) => println!("{mib:>14}: skipped: {e}"),
        }
    }
    if let (Some(first), Some(last)) = (rates.first(), rates.last()) {
        println!(
            "texture share of the rate: {:.1} % (1 - rate({} MiB) / rate({} MiB))",
            (1.0 - last.1 / first.1) * 100.0,
            last.0,
            first.0
        );
    }
}

/// Informational: the rate against the mesh detail (the BLAS size) with the default rays, at 1 MiB and at the
/// default texture size.
#[test]
#[ignore = "needs a D3D12 GPU with DXR 1.1"]
fn mixed_measure_geometry_sweep() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    for tex in [1u64, 1024] {
        print_mixed_header(&format!("detail @{tex} MiB"));
        for detail in [128u64, 256, 512, 1024, 1536] {
            match measure_mixed(&serde_json::json!({ "detail": detail, "texture_mib": tex }), 4.0) {
                Ok(m) => print_mixed_point(&detail.to_string(), &m),
                Err(e) => println!("{detail:>14}: skipped: {e}"),
            }
        }
    }
}

/// Informational: the same detail sweep without rays (raster, texture and shading only).
#[test]
#[ignore = "needs a D3D12 GPU with DXR 1.1"]
fn mixed_measure_geometry_sweep_without_rays() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    for tex in [1u64, 1024] {
        print_mixed_header(&format!("detail @{tex} MiB"));
        for detail in [128u64, 512, 1536] {
            match measure_mixed(&serde_json::json!({ "detail": detail, "texture_mib": tex, "rays": 0 }), 4.0) {
                Ok(m) => print_mixed_point(&detail.to_string(), &m),
                Err(e) => println!("{detail:>14}: skipped: {e}"),
            }
        }
    }
}

/// The reference rate: 3 fresh prepares of the default params, 20 s each, rate = sum(ops) / sum(wall) (the engine's
/// formula); prints the three rates, their mean and the spread.
#[test]
#[ignore = "needs a D3D12 GPU with DXR 1.1"]
fn mixed_measure_repeats() {
    println!("device: {}", workloads_gpu::spike_device_info().expect("device info"));
    let mut rates = Vec::new();
    for i in 0..3 {
        let m = measure_mixed(&serde_json::json!({}), 20.0).expect("measure");
        println!(
            "repeat {i}: {:.4e} pixel/s ({:.3} ms/frame, {} frames/submit, prepare {:.1} s, {:.2} Mtri, \
             {:.0} MiB VRAM)",
            m.rate(),
            m.gpu_ms_per_frame,
            m.frames,
            m.prepare_s,
            m.triangles / 1e6,
            m.vram_mib
        );
        rates.push(m.rate());
    }
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    let (min, max) = rates.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &r| (lo.min(r), hi.max(r)));
    println!("values {rates:?} pixel/s");
    println!("mean {mean:.4e} pixel/s, spread {:.2} %", (max - min) / mean * 100.0);
}
