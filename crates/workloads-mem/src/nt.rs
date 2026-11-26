//! Non-temporal (streaming) store kernels. The only module of this crate allowed to use `unsafe`.
//!
//! Non-temporal stores bypass the cache and avoid the write-allocate read, so DRAM traffic matches the bytes written.

#[cfg(target_arch = "x86_64")]
mod imp {
    use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_set1_epi64x, _mm_sfence, _mm_stream_si128, _mm_stream_si64};

    /// Words per unrolled iteration: 4 x 128-bit stores = 64 bytes = one cache line.
    const BLOCK: usize = 8;

    /// Scalar non-temporal store of `v` to `p`.
    ///
    /// # Safety
    /// `p` must be valid for an 8-byte write and 8-byte aligned.
    #[inline(always)]
    unsafe fn stream_word(p: *mut u64, v: u64) {
        // SAFETY: the caller guarantees `p` is valid and 8-byte aligned; SSE2 is baseline on x86_64.
        unsafe { _mm_stream_si64(p.cast::<i64>(), v as i64) }
    }

    pub(crate) fn fill_nt_splat(words: &mut [u64], v: u64) {
        let len = words.len();
        let p = words.as_mut_ptr();
        let mut i = 0;
        // Scalar head until the destination is 16-byte aligned (at most one word: u64 is 8-byte aligned).
        while i < len && !(p as usize + i * 8).is_multiple_of(16) {
            // SAFETY: `i < len` and `p` comes from the `&mut` slice, so the word is valid and 8-byte aligned.
            unsafe { stream_word(p.add(i), v) };
            i += 1;
        }
        // SAFETY: SSE2 is baseline on x86_64; the intrinsic has no pointer arguments.
        let x = unsafe { _mm_set1_epi64x(v as i64) };
        while i + BLOCK <= len {
            // SAFETY: `i + 8 <= len` keeps all four 16-byte stores inside the slice; `p + i * 8` is 16-byte aligned
            // because the head loop aligned it and every step advances by 64 bytes; SSE2 is baseline on x86_64.
            unsafe {
                let q = p.add(i).cast::<__m128i>();
                _mm_stream_si128(q, x);
                _mm_stream_si128(q.add(1), x);
                _mm_stream_si128(q.add(2), x);
                _mm_stream_si128(q.add(3), x);
            }
            i += BLOCK;
        }
        while i < len {
            // SAFETY: `i < len`, pointer from the `&mut` slice, 8-byte aligned.
            unsafe { stream_word(p.add(i), v) };
            i += 1;
        }
        // SAFETY: SSE2 is baseline on x86_64; the fence has no memory-safety preconditions.
        unsafe { _mm_sfence() };
    }

    pub(crate) fn copy_nt(dst: &mut [u64], src: &[u64]) {
        assert_eq!(dst.len(), src.len());
        let len = dst.len();
        let d = dst.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0;
        while i < len && !(d as usize + i * 8).is_multiple_of(16) {
            // SAFETY: `i < len` for both slices; `d` comes from the `&mut` slice, 8-byte aligned.
            unsafe { stream_word(d.add(i), *s.add(i)) };
            i += 1;
        }
        while i + BLOCK <= len {
            // SAFETY: `i + 8 <= len` keeps all loads and stores inside their slices; `d + i * 8` is 16-byte aligned
            // (aligned head, 64-byte steps) so the stores are aligned; the loads are unaligned-tolerant; SSE2 is
            // baseline on x86_64.
            unsafe {
                let q = d.add(i).cast::<__m128i>();
                let r = s.add(i).cast::<__m128i>();
                let a = _mm_loadu_si128(r);
                let b = _mm_loadu_si128(r.add(1));
                let c = _mm_loadu_si128(r.add(2));
                let e = _mm_loadu_si128(r.add(3));
                _mm_stream_si128(q, a);
                _mm_stream_si128(q.add(1), b);
                _mm_stream_si128(q.add(2), c);
                _mm_stream_si128(q.add(3), e);
            }
            i += BLOCK;
        }
        while i < len {
            // SAFETY: `i < len` for both slices; `d` comes from the `&mut` slice, 8-byte aligned.
            unsafe { stream_word(d.add(i), *s.add(i)) };
            i += 1;
        }
        // SAFETY: SSE2 is baseline on x86_64; the fence has no memory-safety preconditions.
        unsafe { _mm_sfence() };
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    pub(crate) fn fill_nt_splat(words: &mut [u64], v: u64) {
        words.fill(v);
    }

    pub(crate) fn copy_nt(dst: &mut [u64], src: &[u64]) {
        dst.copy_from_slice(src);
    }
}

/// Fill `words` with `v` using non-temporal stores, then fence.
pub(crate) fn fill_nt_splat(words: &mut [u64], v: u64) {
    imp::fill_nt_splat(words, v);
}

/// Copy `src` to `dst` (equal lengths) using non-temporal stores, then fence.
pub(crate) fn copy_nt(dst: &mut [u64], src: &[u64]) {
    imp::copy_nt(dst, src);
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENS: [usize; 6] = [0, 1, 2, 3, 17, 1024];

    #[test]
    fn fill_matches_scalar() {
        for &n in &LENS {
            for off in [0usize, 1] {
                let mut buf = vec![0xAAu64; n + off];
                fill_nt_splat(&mut buf[off..], 0x1234_5678_9ABC_DEF0);
                assert!(buf[..off].iter().all(|&w| w == 0xAA), "n={n} off={off}");
                assert!(buf[off..].iter().all(|&w| w == 0x1234_5678_9ABC_DEF0), "n={n} off={off}");
            }
        }
    }

    #[test]
    fn copy_matches_scalar() {
        for &n in &LENS {
            for (doff, soff) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                let src: Vec<u64> = (0..(n + soff) as u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 7).collect();
                let mut dst = vec![0xAAu64; n + doff];
                copy_nt(&mut dst[doff..], &src[soff..]);
                assert_eq!(&dst[doff..], &src[soff..], "n={n} doff={doff} soff={soff}");
                assert!(dst[..doff].iter().all(|&w| w == 0xAA));
            }
        }
    }
}
