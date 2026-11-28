//! GPU compute workloads (Vulkan via ash).
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod check;
mod fp32;
#[allow(unsafe_code)]
mod vk;

use std::sync::Arc;
use workload_api::{WlError, WorkloadFactory};

/// All GPU workload factories. They register without a GPU; only `prepare` touches Vulkan.
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![Arc::new(fp32::Fp32Factory)]
}

/// The embedded FP32 kernel (SPIR-V), for sanity tests.
#[doc(hidden)]
pub fn fp32_spirv() -> &'static [u8] {
    fp32::SPIRV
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
         (valid bits {}, period {} ns)",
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
        i.timestamp_period_ns
    ))
}
