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

    pub(crate) fn fill_nt(words: &mut [u64], mut f: impl FnMut(usize) -> u64) {
        let p = words.as_mut_ptr();
        for i in 0..words.len() {
            // SAFETY: `i < len`, pointer from the `&mut` slice, 8-byte aligned.
            unsafe { stream_word(p.add(i), f(i)) };
        }
        // SAFETY: SSE2 is baseline on x86_64; the fence has no memory-safety preconditions.
        unsafe { _mm_sfence() };
    }

    /// Check word `i` against `expect(i)`, report a mismatch, then stream `next(i)` into it.
    ///
    /// # Safety
    /// `p.add(i)` must be valid for an 8-byte read and write and 8-byte aligned.
    #[inline(always)]
    unsafe fn check_word(
        p: *mut u64,
        i: usize,
        expect: &impl Fn(usize) -> u64,
        next: &impl Fn(usize) -> u64,
        on_err: &mut impl FnMut(usize, u64, u64),
    ) {
        let e = expect(i);
        // SAFETY: the caller guarantees the word is valid and aligned.
        let got = unsafe { p.add(i).read() };
        if got != e {
            on_err(i, e, got);
        }
        // SAFETY: as above.
        unsafe { stream_word(p.add(i), next(i)) };
    }

    /// Check one 64-byte block starting at word `i`: load all 8 words, report mismatches, then stream the 8 stores.
    ///
    /// # Safety
    /// `p.add(i)..p.add(i + 8)` must be valid for reads and writes and 8-byte aligned.
    #[inline(always)]
    unsafe fn check_block(
        p: *mut u64,
        i: usize,
        descending: bool,
        expect: &impl Fn(usize) -> u64,
        next: &impl Fn(usize) -> u64,
        on_err: &mut impl FnMut(usize, u64, u64),
    ) {
        let mut got = [0u64; BLOCK];
        for (j, g) in got.iter_mut().enumerate() {
            // SAFETY: `j < 8`, inside the block the caller guarantees valid.
            *g = unsafe { p.add(i + j).read() };
        }
        for k in 0..BLOCK {
            let j = if descending { BLOCK - 1 - k } else { k };
            let e = expect(i + j);
            if got[j] != e {
                on_err(i + j, e, got[j]);
            }
        }
        for j in 0..BLOCK {
            // SAFETY: `j < 8`, inside the block the caller guarantees valid and aligned.
            unsafe { stream_word(p.add(i + j), next(i + j)) };
        }
    }

    pub(crate) fn check_store_nt(
        words: &mut [u64],
        descending: bool,
        expect: impl Fn(usize) -> u64,
        next: impl Fn(usize) -> u64,
        mut on_err: impl FnMut(usize, u64, u64),
    ) {
        let len = words.len();
        let p = words.as_mut_ptr();
        // Scalar head up to the next 64-byte boundary (at most 7 words), then whole blocks, then the scalar tail.
        let head = (((64 - (p as usize & 63)) & 63) / 8).min(len);
        let blocks = (len - head) / BLOCK;
        let tail = head + blocks * BLOCK;
        if descending {
            for i in (tail..len).rev() {
                // SAFETY: `i < len`, pointer from the `&mut` slice, 8-byte aligned.
                unsafe { check_word(p, i, &expect, &next, &mut on_err) };
            }
            for b in (0..blocks).rev() {
                // SAFETY: the block lies within `head..tail`, inside the slice; 8-byte aligned.
                unsafe { check_block(p, head + b * BLOCK, true, &expect, &next, &mut on_err) };
            }
            for i in (0..head).rev() {
                // SAFETY: `i < len`, pointer from the `&mut` slice, 8-byte aligned.
                unsafe { check_word(p, i, &expect, &next, &mut on_err) };
            }
        } else {
            for i in 0..head {
                // SAFETY: `i < len`, pointer from the `&mut` slice, 8-byte aligned.
                unsafe { check_word(p, i, &expect, &next, &mut on_err) };
            }
            for b in 0..blocks {
                // SAFETY: the block lies within `head..tail`, inside the slice; 8-byte aligned.
                unsafe { check_block(p, head + b * BLOCK, false, &expect, &next, &mut on_err) };
            }
            for i in tail..len {
                // SAFETY: `i < len`, pointer from the `&mut` slice, 8-byte aligned.
                unsafe { check_word(p, i, &expect, &next, &mut on_err) };
            }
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

    pub(crate) fn fill_nt(words: &mut [u64], mut f: impl FnMut(usize) -> u64) {
        for (i, w) in words.iter_mut().enumerate() {
            *w = f(i);
        }
    }

    pub(crate) fn check_store_nt(
        words: &mut [u64],
        descending: bool,
        expect: impl Fn(usize) -> u64,
        next: impl Fn(usize) -> u64,
        mut on_err: impl FnMut(usize, u64, u64),
    ) {
        let mut step = |i: usize, w: &mut u64| {
            let e = expect(i);
            if *w != e {
                on_err(i, e, *w);
            }
            *w = next(i);
        };
        if descending {
            for (i, w) in words.iter_mut().enumerate().rev() {
                step(i, w);
            }
        } else {
            for (i, w) in words.iter_mut().enumerate() {
                step(i, w);
            }
        }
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

/// Set `words[i] = f(i)` for ascending `i` using non-temporal stores, then fence.
pub(crate) fn fill_nt(words: &mut [u64], f: impl FnMut(usize) -> u64) {
    imp::fill_nt(words, f);
}

/// Visit every index once (ascending or descending): compare `words[i]` with `expect(i)` (evaluated once per index),
/// call `on_err(i, expected, got)` on a mismatch, then store `next(i)` with a non-temporal store. Fences at the end.
pub(crate) fn check_store_nt(
    words: &mut [u64],
    descending: bool,
    expect: impl Fn(usize) -> u64,
    next: impl Fn(usize) -> u64,
    on_err: impl FnMut(usize, u64, u64),
) {
    imp::check_store_nt(words, descending, expect, next, on_err);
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

    const LENS2: [usize; 9] = [0, 1, 2, 3, 7, 8, 9, 17, 1024];

    fn exp(i: usize) -> u64 {
        (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x55
    }

    fn nxt(i: usize) -> u64 {
        !exp(i) ^ 3
    }

    #[test]
    fn fill_nt_matches_scalar() {
        for &n in &LENS2 {
            for off in [0usize, 1, 3] {
                let mut buf = vec![0xAAu64; n + off];
                let mut order = Vec::new();
                fill_nt(&mut buf[off..], |i| {
                    order.push(i);
                    exp(i)
                });
                assert!(buf[..off].iter().all(|&w| w == 0xAA), "n={n} off={off}");
                assert!(buf[off..].iter().enumerate().all(|(i, &w)| w == exp(i)), "n={n} off={off}");
                assert!(order.iter().copied().eq(0..n), "n={n} off={off}");
            }
        }
    }

    #[test]
    fn check_store_nt_reports_and_rewrites() {
        for &n in &LENS2 {
            for off in [0usize, 1, 3] {
                for desc in [false, true] {
                    let mut buf = vec![0xAAu64; n + off];
                    for (i, w) in buf[off..].iter_mut().enumerate() {
                        *w = exp(i);
                    }
                    let mut bad: Vec<usize> = if n == 0 { vec![] } else { vec![0, n / 2, n - 1] };
                    bad.sort_unstable();
                    bad.dedup();
                    for &i in &bad {
                        buf[off + i] ^= 1 << (i % 64);
                    }
                    let calls = std::cell::Cell::new(0usize);
                    let mut seen = Vec::new();
                    check_store_nt(
                        &mut buf[off..],
                        desc,
                        |i| {
                            calls.set(calls.get() + 1);
                            exp(i)
                        },
                        nxt,
                        |i, e, g| seen.push((i, e, g)),
                    );
                    let ctx = format!("n={n} off={off} desc={desc}");
                    assert_eq!(calls.get(), n, "{ctx}");
                    let mut want: Vec<(usize, u64, u64)> = bad.iter().map(|&i| (i, exp(i), exp(i) ^ (1 << (i % 64)))).collect();
                    if desc {
                        want.reverse();
                    }
                    assert_eq!(seen, want, "{ctx}");
                    assert!(buf[off..].iter().enumerate().all(|(i, &w)| w == nxt(i)), "{ctx}");
                    assert!(buf[..off].iter().all(|&w| w == 0xAA), "{ctx}");
                }
            }
        }
    }
}
