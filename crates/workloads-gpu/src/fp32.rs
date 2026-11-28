//! `gpu.fp32`: logistic-map FMA chains on the GPU, verified against a golden captured in prepare.
use crate::chain::{self, ChainKind, xorshift64star};
use workload_api::WlError;

pub(crate) const SPIRV: &[u8] = include_bytes!("../shaders/fp32_logistic.spv");
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const PUSH_BYTES: u32 = chain::PUSH_BYTES;

/// Logistic map parameter (chaotic regime).
const R: f32 = 3.99;

pub(crate) static FP32: ChainKind = ChainKind {
    id: "gpu.fp32",
    version: "0.2.0",
    name: "GPU FP32 FMA",
    description: "Chaotic logistic-map FP32 multiply/FMA chains on the GPU (Vulkan compute). The result of every iteration is read back and compared bit-for-bit with a golden captured at prepare, which also checks that two identical runs agree. GPU workloads always run one worker.",
    ops_unit: "FLOP",
    spirv: SPIRV,
    min_elements: 4096,
    max_elements: 33_554_432,
    default_elements: 4_194_304,
    elements_per_group: 1024,
    elements_doc: "Total floats (a multiple of 1024)",
    iters_doc: "Logistic-map steps per dispatch",
    words: |elements| elements,
    ops_per_element_iter: 3,
    seed: seed_words,
    push: push_bytes,
    needs_float16: false,
};

/// Floats uniform in [0.05, 0.95] from 24 random bits each, as raw bits.
fn seed_words(seed: u64, elements: u32) -> Vec<u32> {
    let mut st = if seed == 0 { 0xD1B5_4A32_D192_ED03 } else { seed };
    (0..elements)
        .map(|_| {
            let bits = (xorshift64star(&mut st) >> 40) as u32;
            (0.05 + 0.9 * (bits as f32 / 16_777_216.0)).to_bits()
        })
        .collect()
}

pub(crate) fn push_bytes(elements: u32, iters: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&elements.to_le_bytes());
    p[4..8].copy_from_slice(&iters.to_le_bytes());
    p[8..12].copy_from_slice(&R.to_le_bytes());
    p
}

/// Spike: one GPU pass (one dispatch) over seeded input.
pub(crate) fn spike_once(seed: u64, elements: u32, inner_iters: u32) -> Result<(Vec<f32>, Vec<f32>), WlError> {
    if elements == 0 || !elements.is_multiple_of(1024) {
        return Err(WlError::new(workload_api::ErrorKind::Config, "elements must be a non-zero multiple of 1024"));
    }
    let (input, out) = chain::run_once(&FP32, seed, elements, inner_iters)?;
    let to_f32 = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
    Ok((to_f32(input), to_f32(out)))
}
