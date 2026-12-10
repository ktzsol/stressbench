//! A small LZ77 byte codec for `cpu.memory`: greedy matching through a hash of the next four bytes.
//!
//! Stream layout, a run of sequences. Each sequence is `lit_len` (LEB128, at most 5 bytes), `lit_len` literal bytes and,
//! unless the output is already complete, `match_len - 4` (LEB128) and `offset` (u16 little endian, 1..=65535, the
//! distance back from the current end of the output). The last sequence of a stream has no match.
//!
//! Worst-case size: incompressible input becomes one literal run, `src.len()` plus a header of at most 5 bytes. A match
//! always covers at least 4 bytes and costs at least 3, plus the 1-byte (up to 127 literals) length of the literal run
//! before it, so a sequence can only expand the data when that run is 128 bytes or longer, and then by one byte per 128
//! literals. The output therefore never exceeds `src.len() + src.len() / 128 + 8` bytes.

/// log2 of the number of entries in the match finder's hash table.
pub(crate) const HASH_BITS: u32 = 15;

const MIN_MATCH: usize = 4;
const MAX_OFFSET: usize = 65535;

fn put_varint(dst: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        dst.push((v & 0x7F) as u8 | 0x80);
        v >>= 7;
    }
    dst.push(v as u8);
}

fn get_varint(src: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    let mut value = 0u32;
    for shift in [0u32, 7, 14, 21, 28] {
        let byte = *src.get(*pos).ok_or("truncated stream")?;
        *pos += 1;
        // The fifth byte may carry only the top 4 bits of a u32 and must end the number.
        if shift == 28 && byte > 0x0F {
            return Err("malformed length");
        }
        value |= u32::from(byte & 0x7F) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err("malformed length")
}

/// Clears `dst`, compresses all of `src` into it. `table` has `1 << HASH_BITS` entries and is zeroed here.
///
/// `src` must be shorter than 4 GiB (lengths are 32-bit).
pub(crate) fn compress(src: &[u8], dst: &mut Vec<u8>, table: &mut [u32]) {
    dst.clear();
    table.fill(0);
    let n = src.len();
    let mut p = 0usize;
    let mut lit_start = 0usize;
    while p + MIN_MATCH <= n {
        let word = u32::from_le_bytes([src[p], src[p + 1], src[p + 2], src[p + 3]]);
        let h = (word.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize;
        let cand = table[h] as usize;
        table[h] = (p + 1) as u32;
        if cand != 0 {
            let c = cand - 1;
            if let Some(dist) = p.checked_sub(c)
                && (1..=MAX_OFFSET).contains(&dist)
                && src[c..c + MIN_MATCH] == src[p..p + MIN_MATCH]
            {
                let mut len = MIN_MATCH;
                while p + len < n && src[c + len] == src[p + len] {
                    len += 1;
                }
                put_varint(dst, (p - lit_start) as u32);
                dst.extend_from_slice(&src[lit_start..p]);
                put_varint(dst, (len - MIN_MATCH) as u32);
                dst.extend_from_slice(&(dist as u16).to_le_bytes());
                p += len;
                lit_start = p;
                continue;
            }
        }
        p += 1;
    }
    if lit_start < n {
        put_varint(dst, (n - lit_start) as u32);
        dst.extend_from_slice(&src[lit_start..]);
    }
}

/// Clears `dst`, decodes exactly `raw_len` bytes. Err on any malformed input; never panics, never reads or writes out of
/// range.
pub(crate) fn decompress(src: &[u8], dst: &mut Vec<u8>, raw_len: usize) -> Result<(), &'static str> {
    dst.clear();
    let mut pos = 0usize;
    while dst.len() < raw_len {
        let lit = get_varint(src, &mut pos)? as usize;
        if lit > src.len() - pos {
            return Err("truncated stream");
        }
        if lit > raw_len - dst.len() {
            return Err("output longer than expected");
        }
        dst.extend_from_slice(&src[pos..pos + lit]);
        pos += lit;
        if dst.len() == raw_len {
            break;
        }
        let len = get_varint(src, &mut pos)? as usize + MIN_MATCH;
        let off = src.get(pos..pos + 2).ok_or("truncated stream")?;
        let offset = usize::from(u16::from_le_bytes([off[0], off[1]]));
        pos += 2;
        if offset == 0 || offset > dst.len() {
            return Err("match offset out of range");
        }
        if len > raw_len - dst.len() {
            return Err("output longer than expected");
        }
        let start = dst.len() - offset;
        if offset >= len {
            dst.extend_from_within(start..start + len);
        } else {
            for k in 0..len {
                let b = dst[start + k];
                dst.push(b);
            }
        }
    }
    if pos != src.len() {
        return Err("trailing bytes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Vec<u32> {
        vec![0; 1 << HASH_BITS]
    }

    fn pack(src: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        compress(src, &mut out, &mut table());
        out
    }

    fn roundtrip(src: &[u8]) -> Vec<u8> {
        let comp = pack(src);
        let mut out = Vec::new();
        decompress(&comp, &mut out, src.len()).expect("decode");
        assert_eq!(out, src);
        comp
    }

    fn noise(len: usize, mut s: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn tiny_inputs_round_trip() {
        assert!(roundtrip(&[]).is_empty());
        roundtrip(&[7]);
        roundtrip(&[1, 2, 3]);
        roundtrip(&[1, 2, 3, 4]);
    }

    #[test]
    fn zeros_shrink_a_lot_with_overlapping_matches() {
        let comp = roundtrip(&vec![0u8; 100_000]);
        assert!(comp.len() < 100, "{}", comp.len());
    }

    #[test]
    fn random_bytes_stay_within_the_bound() {
        for len in [1usize, 5, 127, 128, 129, 1000, 70_000, 300_000] {
            let src = noise(len, 0x1234_5678_9ABC_DEF1 ^ len as u64);
            let comp = roundtrip(&src);
            assert!(comp.len() <= len + len / 128 + 8, "len {len}: {}", comp.len());
        }
    }

    #[test]
    fn distant_repeats_use_valid_offsets() {
        // A block repeated at distances beyond 65535 can only match through nearer copies or not at all.
        let block = noise(5000, 99);
        let mut src = Vec::new();
        for k in 0..40 {
            src.extend_from_slice(&block);
            src.extend_from_slice(&noise(20_000, 1000 + k));
        }
        roundtrip(&src);
        let mut src = block.clone();
        src.extend_from_slice(&noise(70_000, 5));
        src.extend_from_slice(&block);
        roundtrip(&src);
    }

    #[test]
    fn match_ending_exactly_at_the_end() {
        let mut src = noise(100, 3);
        let head = src.clone();
        src.extend_from_slice(&head);
        let comp = roundtrip(&src);
        assert!(comp.len() < 110, "{}", comp.len());
        // A repeat that stops short of the end leaves literals after the match.
        let mut src = head.clone();
        src.extend_from_slice(&head[..50]);
        src.extend_from_slice(&[1, 2, 3]);
        roundtrip(&src);
    }

    fn sample() -> Vec<u8> {
        let mut src = noise(600, 11);
        let again = src[100..400].to_vec();
        src.extend_from_slice(&again);
        src.extend_from_slice(&[0u8; 300]);
        src
    }

    #[test]
    fn decoder_rejects_truncated_streams() {
        let src = sample();
        let comp = pack(&src);
        let mut out = Vec::new();
        for cut in [0, 1, comp.len() / 2, comp.len() - 1] {
            assert!(decompress(&comp[..cut], &mut out, src.len()).is_err(), "cut {cut}");
        }
    }

    #[test]
    fn decoder_rejects_bad_offsets() {
        let mut out = Vec::new();
        // 2 literals, match of 4 at offset 0.
        assert!(decompress(&[2, 9, 9, 0, 0, 0], &mut out, 6).is_err());
        // 2 literals, match of 4 at offset 3 (only 2 bytes of output so far).
        assert!(decompress(&[2, 9, 9, 0, 3, 0], &mut out, 6).is_err());
        // The same stream with offset 2 is fine and overlaps itself.
        decompress(&[2, 9, 9, 0, 2, 0], &mut out, 6).expect("valid");
        assert_eq!(out, [9; 6]);
    }

    #[test]
    fn decoder_rejects_trailing_bytes_and_wrong_lengths() {
        let src = sample();
        let comp = pack(&src);
        let mut out = Vec::new();
        let mut longer = comp.clone();
        longer.push(0);
        assert!(decompress(&longer, &mut out, src.len()).is_err());
        assert!(decompress(&comp, &mut out, src.len() - 1).is_err());
        assert!(decompress(&comp, &mut out, src.len() + 1).is_err());
        assert!(decompress(&comp, &mut out, 0).is_err());
        decompress(&comp, &mut out, src.len()).expect("exact length");
    }

    #[test]
    fn decoder_rejects_malformed_lengths() {
        let mut out = Vec::new();
        assert!(decompress(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x01], &mut out, 10).is_err());
        assert!(decompress(&[0xFF, 0xFF, 0xFF, 0xFF, 0x1F], &mut out, 10).is_err());
        assert!(decompress(&[0x80], &mut out, 10).is_err());
    }

    #[test]
    fn single_bit_flips_never_panic() {
        let src = sample();
        let comp = pack(&src);
        let mut out = Vec::new();
        for k in 0..400usize {
            let mut bad = comp.clone();
            let at = (k * 7919) % bad.len();
            bad[at] ^= 1 << (k % 8);
            let _ = decompress(&bad, &mut out, src.len());
        }
    }
}
