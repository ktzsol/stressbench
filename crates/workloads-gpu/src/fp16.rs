//! `gpu.fp16`: coupled packed-half logistic chains (see shaders/fp16_logistic.hlsl for why they are coupled).
use crate::chain::{ChainKind, xorshift64star};

pub(crate) const SPIRV: &[u8] = include_bytes!("../shaders/fp16_logistic.spv");

/// Logistic map parameter; with the coupling, r_eff = R - K * neighbour is in (3.74, 3.99): chaotic, x stays in (0,1).
const R: f32 = 3.99;
const K: f32 = 0.25;

pub(crate) static FP16: ChainKind = ChainKind {
    id: "gpu.fp16",
    version: "0.1.0",
    name: "GPU FP16 FMA",
    description: "Coupled logistic-map FP16 (packed half2) multiply/FMA chains on the GPU (Vulkan compute, needs shaderFloat16). Every iteration's result is read back and compared bit-for-bit with a golden captured at prepare, which also checks that two identical runs agree. GPU workloads always run one worker.",
    ops_unit: "FLOP",
    spirv: SPIRV,
    min_elements: 8192,
    max_elements: 67_108_864,
    default_elements: 8_388_608,
    elements_per_group: 2048,
    elements_doc: "Total half-precision values (a multiple of 2048)",
    iters_doc: "Coupled logistic-map steps per dispatch",
    words: |elements| elements / 2,
    ops_per_element_iter: 5,
    seed: seed_words,
    push: push_bytes,
    needs_float16: true,
};

/// A half in [0.05, 0.95] (truncated) from 24 random bits, as raw half bits. Every such value is a normal half.
fn seed_half(st: &mut u64) -> u32 {
    let bits = (xorshift64star(st) >> 40) as u32;
    let b = (0.05 + 0.9 * (bits as f32 / 16_777_216.0)).to_bits();
    let e = ((b >> 23) & 0xff) as i32 - 127;
    (((e + 15) as u32) << 10) | ((b >> 13) & 0x3ff)
}

/// Two halves per word (first draw in the low 16 bits).
fn seed_words(seed: u64, elements: u32) -> Vec<u32> {
    let mut st = if seed == 0 { 0xD1B5_4A32_D192_ED03 } else { seed };
    (0..elements / 2)
        .map(|_| {
            let lo = seed_half(&mut st);
            let hi = seed_half(&mut st);
            lo | (hi << 16)
        })
        .collect()
}

fn push_bytes(elements: u32, iters: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&(elements / 2).to_le_bytes());
    p[4..8].copy_from_slice(&iters.to_le_bytes());
    p[8..12].copy_from_slice(&R.to_le_bytes());
    p[12..16].copy_from_slice(&K.to_le_bytes());
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode normal half bits (exponent field 1..=30) to f32.
    fn decode(h: u32) -> f32 {
        let (e, m) = ((h >> 10) & 0x1f, h & 0x3ff);
        assert!(e != 0 && e != 31, "exponent field {e} in {h:#06x}");
        (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15)
    }

    #[test]
    fn seed_halves_decode_in_range() {
        for seed in [0u64, 1, 7, 0x5EED_1234_ABCD_0001] {
            let words = seed_words(seed, 8192);
            assert_eq!(words.len(), 4096);
            for w in words {
                for h in [w & 0xffff, w >> 16] {
                    let v = decode(h);
                    assert!((0.0499..=0.95).contains(&v), "{v}");
                }
            }
        }
    }

    #[test]
    fn push_layout() {
        let p = push_bytes(8192, 77);
        assert_eq!(u32::from_le_bytes([p[0], p[1], p[2], p[3]]), 4096);
        assert_eq!(u32::from_le_bytes([p[4], p[5], p[6], p[7]]), 77);
        assert_eq!(f32::from_le_bytes([p[8], p[9], p[10], p[11]]), 3.99);
        assert_eq!(f32::from_le_bytes([p[12], p[13], p[14], p[15]]), 0.25);
    }
}
