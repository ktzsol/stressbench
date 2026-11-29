//! Self-describing block content: every 4 KiB chunk carries its own file offset, generation and seed, so misdirected,
//! lost and stale writes are all detected on read-back.

/// A header every 4 KiB inside a block.
pub(crate) const CHUNK: usize = 4096;
/// "STRESSBN".
pub(crate) const MAGIC: u64 = 0x5354_5245_5353_424E;
const WORDS: usize = CHUNK / 8;

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn base(seed: u64, c: u64, generation: u64) -> u64 {
    splitmix64(seed ^ c ^ generation.rotate_left(32))
}

/// Fill `buf` (length a multiple of [`CHUNK`]) as the content of file offset `offset`.
pub(crate) fn fill_block(buf: &mut [u8], offset: u64, generation: u64, seed: u64) {
    debug_assert!(buf.len().is_multiple_of(CHUNK));
    for (k, chunk) in buf.as_chunks_mut::<CHUNK>().0.iter_mut().enumerate() {
        let c = offset + (k * CHUNK) as u64;
        let b = base(seed, c, generation);
        let header = [MAGIC, c, generation, seed];
        for (i, w) in chunk.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            *w = header.get(i).copied().unwrap_or_else(|| splitmix64(b ^ i as u64)).to_le_bytes();
        }
    }
}

/// What differed in a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mismatch {
    Magic,
    Offset { got: u64 },
    Generation { got: u64 },
    Seed,
    Payload { word: usize },
}

impl Mismatch {
    /// Human text; `generation` is the expected generation.
    pub(crate) fn describe(&self, generation: u64) -> String {
        match self {
            Mismatch::Magic => "bad magic".into(),
            Mismatch::Offset { got } => format!("header offset {got:#x} (misdirected write or read)"),
            Mismatch::Generation { got } => format!("generation {got} != expected {generation}"),
            Mismatch::Seed => "seed mismatch".into(),
            Mismatch::Payload { word } => format!("payload word {word} corrupt"),
        }
    }
}

fn word(chunk: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(chunk[i * 8..i * 8 + 8].try_into().expect("8 bytes"))
}

fn check_chunk(chunk: &[u8], c: u64, generation: u64, seed: u64, full: bool) -> Option<Mismatch> {
    if word(chunk, 0) != MAGIC {
        return Some(Mismatch::Magic);
    }
    let got = word(chunk, 1);
    if got != c {
        return Some(Mismatch::Offset { got });
    }
    let got = word(chunk, 2);
    if got != generation {
        return Some(Mismatch::Generation { got });
    }
    if word(chunk, 3) != seed {
        return Some(Mismatch::Seed);
    }
    if full {
        let b = base(seed, c, generation);
        for i in 4..WORDS {
            if word(chunk, i) != splitmix64(b ^ i as u64) {
                return Some(Mismatch::Payload { word: i });
            }
        }
    }
    None
}

/// Check `buf` against what [`fill_block`] wrote for `offset`/`generation`/`seed`. Returns the number of bad chunks and
/// the first bad chunk (file offset, first mismatch in it). `full == false` checks headers only.
pub(crate) fn check_block(
    buf: &[u8],
    offset: u64,
    generation: u64,
    seed: u64,
    full: bool,
) -> (u64, Option<(u64, Mismatch)>) {
    let mut bad = 0;
    let mut first = None;
    for (k, chunk) in buf.as_chunks::<CHUNK>().0.iter().enumerate() {
        let c = offset + (k * CHUNK) as u64;
        if let Some(m) = check_chunk(chunk, c, generation, seed, full) {
            bad += 1;
            first.get_or_insert((c, m));
        }
    }
    (bad, first)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 0xABCD_1234;

    fn block(offset: u64, generation: u64) -> Vec<u8> {
        let mut b = vec![0u8; 3 * CHUNK];
        fill_block(&mut b, offset, generation, SEED);
        b
    }

    #[test]
    fn round_trip_passes() {
        let b = block(0x10_0000, 7);
        assert_eq!(check_block(&b, 0x10_0000, 7, SEED, true), (0, None));
        assert_eq!(check_block(&b, 0x10_0000, 7, SEED, false), (0, None));
    }

    #[test]
    fn chunks_differ_by_offset() {
        let b = block(0, 1);
        assert_ne!(b[..CHUNK], b[CHUNK..2 * CHUNK]);
    }

    #[test]
    fn payload_flip_detected() {
        let mut b = block(0, 3);
        b[CHUNK + 1000] ^= 1;
        let (bad, first) = check_block(&b, 0, 3, SEED, true);
        assert_eq!(bad, 1);
        assert_eq!(first, Some((CHUNK as u64, Mismatch::Payload { word: 125 })));
    }

    #[test]
    fn header_only_ignores_payload_flip() {
        let mut b = block(0, 3);
        b[CHUNK + 1000] ^= 1;
        assert_eq!(check_block(&b, 0, 3, SEED, false), (0, None));
    }

    #[test]
    fn swapped_offset_detected() {
        let b = block(0x1000, 2);
        let (bad, first) = check_block(&b, 0x8000, 2, SEED, false);
        assert_eq!(bad, 3);
        assert_eq!(first, Some((0x8000, Mismatch::Offset { got: 0x1000 })));
    }

    #[test]
    fn stale_generation_detected() {
        let b = block(0, 2);
        let (bad, first) = check_block(&b, 0, 3, SEED, true);
        assert_eq!(bad, 3);
        assert_eq!(first, Some((0, Mismatch::Generation { got: 2 })));
    }

    #[test]
    fn magic_and_seed_detected() {
        let mut b = block(0, 2);
        b[0] ^= 1;
        assert_eq!(check_block(&b, 0, 2, SEED, false).1, Some((0, Mismatch::Magic)));
        assert_eq!(check_block(&block(0, 2), 0, 2, SEED + 1, false).1, Some((0, Mismatch::Seed)));
    }

    #[test]
    fn fill_block_format_unchanged() {
        let (offset, generation) = (8192u64, 7u64);
        let mut got = vec![0u8; 2 * CHUNK];
        fill_block(&mut got, offset, generation, SEED);
        let mut want = Vec::new();
        for k in 0..2 {
            let c = offset + (k * CHUNK) as u64;
            let b = base(SEED, c, generation);
            let header = [MAGIC, c, generation, SEED];
            for i in 0..WORDS {
                let w = header.get(i).copied().unwrap_or_else(|| splitmix64(b ^ i as u64));
                want.extend_from_slice(&w.to_le_bytes());
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn perf_fill_and_check() {
        let mut buf = vec![0u8; 256 << 20];
        let gb = buf.len() as f64 / 1e9;
        let t = std::time::Instant::now();
        fill_block(&mut buf, 0, 1, SEED);
        let fill = gb / t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let r = check_block(&buf, 0, 1, SEED, true);
        let check = gb / t.elapsed().as_secs_f64();
        assert_eq!(r.0, 0);
        // The first fill of a fresh (demand-zero) allocation also pays one page fault per 4 KiB page; time a second,
        // warm fill so it is comparable with check, and a cache-resident 1 MiB block like a reused IoQueue buffer.
        let t = std::time::Instant::now();
        fill_block(&mut buf, 0, 2, SEED);
        let warm = gb / t.elapsed().as_secs_f64();
        let small = &mut buf[..1 << 20];
        let t = std::time::Instant::now();
        for g in 0..256 {
            fill_block(small, 0, g, SEED);
        }
        let hot = gb / t.elapsed().as_secs_f64();
        eprintln!("perf: fill_block cold {fill:.2} warm {warm:.2} 1MiB-hot {hot:.2} GB/s, check_block(full) {check:.2} GB/s");
    }
}
