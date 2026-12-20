//! GPU workloads: compute, heat, raster, ray, VRAM, VRAM bandwidth, mixed and PCIe tests over Vulkan (ash) and, for
//! raster and ray, Direct3D 12 (the mixed raster plus ray-traced scene is Direct3D 12 only).
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod api;
mod backend;
mod bandwidth;
mod chain;
mod check;
#[cfg(windows)]
#[allow(unsafe_code)]
mod d3d12;
mod fp16;
mod fp32;
mod int;
mod mixed;
mod pcie;
mod power;
#[cfg(all(test, windows))]
mod probe;
mod raster;
mod rt;
mod visible;
#[allow(unsafe_code)]
mod vk;
mod vram;

use bandwidth::BandwidthFactory;
use chain::ComputeFactory;
use mixed::MixedFactory;
use pcie::PcieFactory;
use power::PowerFactory;
use raster::RasterFactory;
use rt::RtFactory;
use std::sync::Arc;
use vram::VramFactory;
use workload_api::{WlError, WorkloadFactory};

/// The `device` parameter text of every GPU workload: one order, the same GPU in both APIs.
pub(crate) const DEVICE_TEXT: &str =
    "GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use)";

/// All GPU workload factories, in the same order on every platform. They register without a GPU; only `prepare`
/// touches the GPU.
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![
        Arc::new(ComputeFactory),
        Arc::new(PowerFactory),
        Arc::new(RasterFactory),
        Arc::new(RtFactory),
        Arc::new(VramFactory),
        Arc::new(BandwidthFactory),
        Arc::new(MixedFactory),
        Arc::new(PcieFactory),
    ]
}

/// Hardware GPU names in `device` order (Windows high-performance DXGI order, software adapters skipped); the Vec
/// position is the `device` param. Empty on error or off Windows. Cheap: no device is created.
pub fn gpu_names() -> Vec<String> {
    #[cfg(windows)]
    {
        d3d12::hw_adapters()
            .map(|a| a.iter().map(|(_, d)| d3d12::adapter_name(d)).collect())
            .unwrap_or_default()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// The device-info JSON a `gpu.raster` / `gpu.ray` (Direct3D 12) run on GPU `device` reports from its `describe()`
/// (kind, api, name, vendor/device id, driver version, `d3d12_index`, PCI address, LUID), without preparing a workload:
/// DXGI is queried and no device is created. `device` is the `device` param; -1 is the first GPU. None off Windows, with
/// no GPU, or for an index with no GPU.
pub fn device_info(device: i64) -> Option<serde_json::Value> {
    #[cfg(windows)]
    {
        d3d12::device_info(device)
    }
    #[cfg(not(windows))]
    {
        let _ = device;
        None
    }
}

/// The embedded FP32 kernel (SPIR-V), for sanity tests.
#[doc(hidden)]
pub fn fp32_spirv() -> &'static [u8] {
    fp32::SPIRV
}

/// Every embedded kernel as (name, SPIR-V), for sanity tests.
#[doc(hidden)]
pub fn all_spirv() -> Vec<(&'static str, &'static [u8])> {
    vec![
        ("fp32", fp32::SPIRV),
        ("fp16", fp16::SPIRV),
        ("int", int::SPIRV),
        ("check_eq_u32", check::CHECK_EQ_SPIRV),
        ("power_mix", power::SPIRV),
        ("fill_hash", power::FILL_SPIRV),
        ("vram_pattern", vram::SPIRV),
        ("bandwidth_stream", bandwidth::STREAM_SPIRV),
        ("bandwidth_check", bandwidth::CHECK_SPIRV),
        ("raster_vs", raster::VS_SPIRV),
        ("raster_ps", raster::PS_SPIRV),
        ("rt_trace", rt::SPIRV),
    ]
}

/// Spike helper: one GPU pass of the INT kernel with one dispatch. Returns (input words, output words).
#[doc(hidden)]
pub fn spike_int_once(seed: u64, elements: u32, inner_iters: u32) -> Result<(Vec<u32>, Vec<u32>), WlError> {
    chain::run_once(&int::INT, seed, elements, inner_iters)
}

/// Spike helper: one GPU pass of the FP16 kernel with one dispatch. Returns (input words, output words); each word
/// holds two halves, the first in the low 16 bits.
#[doc(hidden)]
pub fn spike_fp16_once(seed: u64, elements: u32, inner_iters: u32) -> Result<(Vec<u32>, Vec<u32>), WlError> {
    chain::run_once(&fp16::FP16, seed, elements, inner_iters)
}

/// Spike helper: one GPU pass of the FP16 kernel over explicit input words (elements / 2 of them).
#[doc(hidden)]
pub fn spike_fp16_words(input: &[u32], elements: u32, inner_iters: u32) -> Result<Vec<u32>, WlError> {
    chain::run_words(&fp16::FP16, input, elements, inner_iters)
}

/// CPU reference of the INT kernel step, applied `iters` times.
#[doc(hidden)]
pub fn int_hash_cpu(x: u32, iters: u32) -> u32 {
    int::hash_cpu(x, iters)
}

/// Spike helper: one GPU pass of the FP32 kernel with one dispatch. Returns (input floats, GPU output floats).
#[doc(hidden)]
pub fn spike_fp32_once(seed: u64, elements: u32, inner_iters: u32) -> Result<(Vec<f32>, Vec<f32>), WlError> {
    fp32::spike_once(seed, elements, inner_iters)
}

/// Spike helper: one-line description of the Vulkan device the workloads would use.
#[doc(hidden)]
pub fn spike_device_info() -> Result<String, WlError> {
    let gpu = vk::Gpu::open(None)?;
    let i = gpu.info();
    Ok(format!(
        "{} (vendor {:#06x} device {:#06x}) driver_version {:#010x} api {}.{}.{} discrete {} timestamps {} \
         (valid bits {}, period {} ns) shader_float16 {}",
        i.name,
        i.vendor_id,
        i.device_id,
        i.driver_version,
        i.api_version >> 22,
        (i.api_version >> 12) & 0x3ff,
        i.api_version & 0xfff,
        i.discrete,
        gpu.has_timestamps(),
        i.timestamp_valid_bits,
        i.timestamp_period_ns,
        i.shader_float16
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpu_names_does_not_panic() {
        // Content is hardware-dependent; only the call itself is checked.
        let _ = super::gpu_names();
    }

    #[test]
    fn device_info_has_the_shape_of_a_d3d12_description_and_names_the_listed_gpu() {
        let names = super::gpu_names();
        assert!(super::device_info(1_000_000).is_none());
        let Some(first) = names.first() else {
            assert!(super::device_info(-1).is_none());
            return;
        };
        let v = super::device_info(-1).expect("a GPU is listed");
        assert_eq!(v, super::device_info(0).expect("index 0"));
        assert_eq!(v["kind"], "gpu");
        assert_eq!(v["api"], "d3d12");
        assert_eq!(v["name"].as_str(), Some(first.as_str()));
        assert_eq!(v["d3d12_index"], 0);
        for key in ["vendor_id", "device_id", "umd_version", "pci_bus_id", "luid"] {
            assert!(v.get(key).is_some(), "{key} missing");
        }
    }
}
