//! `gpu.int`: bijective u32 hash chains (lowbias32), so no error can ever be masked.
use crate::chain::{ChainKind, xorshift64star};

pub(crate) const SPIRV: &[u8] = include_bytes!("../shaders/int_hash.spv");

pub(crate) static INT: ChainKind = ChainKind {
    id: "gpu.int",
    version: "0.1.0",
    name: "GPU INT32 hash",
    description: "Bijective 32-bit integer hash chains (shift/xor/multiply) on the GPU (Vulkan compute). Every iteration's result is read back and compared bit-for-bit with a golden captured at prepare, which also checks that two identical runs agree. GPU workloads always run one worker.",
    ops_unit: "IOP",
    spirv: SPIRV,
    min_elements: 4096,
    max_elements: 33_554_432,
    default_elements: 4_194_304,
    elements_per_group: 1024,
    elements_doc: "Total 32-bit words (a multiple of 1024)",
    iters_doc: "Hash steps per dispatch",
    words: |elements| elements,
    ops_per_element_iter: 8,
    seed: seed_words,
    push: push_bytes,
    needs_float16: false,
};

fn seed_words(seed: u64, elements: u32) -> Vec<u32> {
    let mut st = if seed == 0 { 0xD1B5_4A32_D192_ED03 } else { seed };
    (0..elements).map(|_| (xorshift64star(&mut st) >> 32) as u32).collect()
}

fn push_bytes(elements: u32, iters: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&elements.to_le_bytes());
    p[4..8].copy_from_slice(&iters.to_le_bytes());
    p
}

/// CPU reference of one kernel step (lowbias32).
fn step(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// The step applied `iters` times.
pub(crate) fn hash_cpu(x: u32, iters: u32) -> u32 {
    (0..iters).fold(x, |x, _| step(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PINNED_1: u32 = 1_753_845_952;

    #[test]
    fn hash_known_vectors() {
        assert_eq!(hash_cpu(0, 1), 0);
        assert_eq!(hash_cpu(5, 0), 5);
        assert_eq!(hash_cpu(1, 1), PINNED_1);
        for x in [1u32, 2, 0xdead_beef, u32::MAX] {
            assert_eq!(hash_cpu(x, 2), hash_cpu(hash_cpu(x, 1), 1));
        }
    }

    #[test]
    fn push_layout() {
        let p = push_bytes(4096, 9);
        assert_eq!(u32::from_le_bytes([p[0], p[1], p[2], p[3]]), 4096);
        assert_eq!(u32::from_le_bytes([p[4], p[5], p[6], p[7]]), 9);
        assert_eq!(&p[8..], &[0u8; 8]);
    }
}
