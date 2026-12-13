//! `cpu.heat`: split-format radix-2 FFT round-trip with runtime SSE2/AVX2/AVX-512 dispatch.
//!
//! Every ISA path runs the same `#[inline(always)]` generic code compiled under a different
//! `target_feature` set, with no FMA contraction, so the results are bit-identical across ISAs.
use crate::common::{param_str, param_u64, worker_state, xorshift64star};
use crate::isa::{Isa, Supported};
use serde_json::{Value, json};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const DEFAULT_SIZE_LOG2: u64 = 13;
const DEFAULT_ROUNDS: u64 = 1400;
const MAX_ROUNDS: u64 = 65536;

/// Factory for the FFT workload.
pub struct FftFactory;

impl WorkloadFactory for FftFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "cpu.heat".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "CPU Heat".into(),
            description: "Heavy floating point operations to maximize heat.".into(),
            stresses: vec!["CPU cores".to_string(), "floating-point SIMD (SSE2/AVX2/AVX-512)".to_string(), "L2 cache".to_string(), "maximum heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["isa", "size_log2", "rounds"],
                "properties": {
                    "size_log2": { "type": "integer", "minimum": 4, "maximum": 22, "default": DEFAULT_SIZE_LOG2 },
                    "rounds": { "type": "integer", "minimum": 1, "maximum": MAX_ROUNDS, "default": DEFAULT_ROUNDS },
                    "isa": { "type": "string", "enum": ["auto", "sse2", "avx2", "avx512"], "default": "auto" }
                }
            }),
            default_params: json!({ "size_log2": DEFAULT_SIZE_LOG2, "rounds": DEFAULT_ROUNDS, "isa": "auto" }),
            ops_unit: "flop".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Fft::default())
    }
}

#[derive(Default)]
struct FftBufs {
    src_re: Vec<f64>,
    src_im: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
    gold_re: Vec<f64>,
    gold_im: Vec<f64>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    /// `(h, offset)` per stage, h = n/2 down to 1.
    stages: Vec<(usize, usize)>,
}

/// Lanes per butterfly group in the wide stages (one 512-bit f64 vector).
const LANES: usize = 8;

/// One forward (DIF) butterfly block of length `2h` (`h` a multiple of [`LANES`]).
///
/// Works on fixed-size lane groups that are loaded in full before any store, so the compiler can
/// vectorise each group without runtime alias checks (which fail across blocks and force scalar code).
#[inline(always)]
fn fwd_block(re: &mut [f64], im: &mut [f64], wr: &[f64], wi: &[f64]) {
    let h = wr.len();
    let (a_re, b_re) = re.split_at_mut(h);
    let (a_im, b_im) = im.split_at_mut(h);
    let (a_re, b_re) = (a_re.as_chunks_mut::<LANES>().0, b_re.as_chunks_mut::<LANES>().0);
    let (a_im, b_im) = (a_im.as_chunks_mut::<LANES>().0, b_im.as_chunks_mut::<LANES>().0);
    let (wr, wi) = (wr.as_chunks::<LANES>().0, wi.as_chunks::<LANES>().0);
    for (((((ar, ai), br), bi), wr), wi) in
        a_re.iter_mut().zip(a_im.iter_mut()).zip(b_re.iter_mut()).zip(b_im.iter_mut()).zip(wr).zip(wi)
    {
        let (xr, xi, yr, yi) = (*ar, *ai, *br, *bi);
        let (mut nar, mut nai, mut nbr, mut nbi) = ([0.0; LANES], [0.0; LANES], [0.0; LANES], [0.0; LANES]);
        for k in 0..LANES {
            nar[k] = xr[k] + yr[k];
            nai[k] = xi[k] + yi[k];
            let tr = xr[k] - yr[k];
            let ti = xi[k] - yi[k];
            nbr[k] = tr * wr[k] - ti * wi[k];
            nbi[k] = tr * wi[k] + ti * wr[k];
        }
        (*ar, *ai, *br, *bi) = (nar, nai, nbr, nbi);
    }
}

/// One inverse (DIT) butterfly block of length `2h`, conjugate twiddles (`h` a multiple of [`LANES`]).
#[inline(always)]
fn inv_block(re: &mut [f64], im: &mut [f64], wr: &[f64], wi: &[f64]) {
    let h = wr.len();
    let (a_re, b_re) = re.split_at_mut(h);
    let (a_im, b_im) = im.split_at_mut(h);
    let (a_re, b_re) = (a_re.as_chunks_mut::<LANES>().0, b_re.as_chunks_mut::<LANES>().0);
    let (a_im, b_im) = (a_im.as_chunks_mut::<LANES>().0, b_im.as_chunks_mut::<LANES>().0);
    let (wr, wi) = (wr.as_chunks::<LANES>().0, wi.as_chunks::<LANES>().0);
    for (((((ar, ai), br), bi), wr), wi) in
        a_re.iter_mut().zip(a_im.iter_mut()).zip(b_re.iter_mut()).zip(b_im.iter_mut()).zip(wr).zip(wi)
    {
        let (xr, xi, yr, yi) = (*ar, *ai, *br, *bi);
        let (mut nar, mut nai, mut nbr, mut nbi) = ([0.0; LANES], [0.0; LANES], [0.0; LANES], [0.0; LANES]);
        for k in 0..LANES {
            let tr = yr[k] * wr[k] + yi[k] * wi[k];
            let ti = yi[k] * wr[k] - yr[k] * wi[k];
            nbr[k] = xr[k] - tr;
            nbi[k] = xi[k] - ti;
            nar[k] = xr[k] + tr;
            nai[k] = xi[k] + ti;
        }
        (*ar, *ai, *br, *bi) = (nar, nai, nbr, nbi);
    }
}

/// Per-group optimisation barrier for the narrow stages. For `H >= 4`, opaque pointers keep LLVM from vectorising
/// across groups with strided shuffles/gathers (measured 5x slower under AVX-512); `H < 4` profits from the
/// cross-group vectorisation, so it gets the plain references.
///
/// `black_box` is best-effort by documentation, not a guarantee. The ignored test `h4_stage_not_cross_vectorised`
/// detects a compiler that sees through it.
#[inline(always)]
fn group_barrier<'a, const H: usize, const L: usize>(
    r: &'a mut [f64; L],
    i: &'a mut [f64; L],
) -> (&'a mut [f64; L], &'a mut [f64; L]) {
    if H >= 4 { (std::hint::black_box(r), std::hint::black_box(i)) } else { (r, i) }
}

/// Forward butterflies for stages narrower than [`LANES`] (`L == 2 * H`).
#[inline(always)]
fn fwd_small<const H: usize, const L: usize>(re: &mut [f64], im: &mut [f64], wr: &[f64], wi: &[f64]) {
    const { assert!(L == 2 * H && H < LANES) };
    let wr: [f64; H] = wr.try_into().unwrap_or_else(|_| unreachable!());
    let wi: [f64; H] = wi.try_into().unwrap_or_else(|_| unreachable!());
    for (r, i) in re.as_chunks_mut::<L>().0.iter_mut().zip(im.as_chunks_mut::<L>().0.iter_mut()) {
        let (r, i) = group_barrier::<H, L>(r, i);
        let (a_r, b_r) = r.split_at_mut(H);
        let (a_i, b_i) = i.split_at_mut(H);
        let (a_r, b_r): (&mut [f64; H], &mut [f64; H]) =
            (a_r.try_into().unwrap_or_else(|_| unreachable!()), b_r.try_into().unwrap_or_else(|_| unreachable!()));
        let (a_i, b_i): (&mut [f64; H], &mut [f64; H]) =
            (a_i.try_into().unwrap_or_else(|_| unreachable!()), b_i.try_into().unwrap_or_else(|_| unreachable!()));
        let (xr, xi, yr, yi) = (*a_r, *a_i, *b_r, *b_i);
        let (mut nar, mut nai, mut nbr, mut nbi) = ([0.0; H], [0.0; H], [0.0; H], [0.0; H]);
        for k in 0..H {
            nar[k] = xr[k] + yr[k];
            nai[k] = xi[k] + yi[k];
            let tr = xr[k] - yr[k];
            let ti = xi[k] - yi[k];
            nbr[k] = tr * wr[k] - ti * wi[k];
            nbi[k] = tr * wi[k] + ti * wr[k];
        }
        (*a_r, *a_i, *b_r, *b_i) = (nar, nai, nbr, nbi);
    }
}

/// Inverse butterflies for stages narrower than [`LANES`] (`L == 2 * H`).
#[inline(always)]
fn inv_small<const H: usize, const L: usize>(re: &mut [f64], im: &mut [f64], wr: &[f64], wi: &[f64]) {
    const { assert!(L == 2 * H && H < LANES) };
    let wr: [f64; H] = wr.try_into().unwrap_or_else(|_| unreachable!());
    let wi: [f64; H] = wi.try_into().unwrap_or_else(|_| unreachable!());
    for (r, i) in re.as_chunks_mut::<L>().0.iter_mut().zip(im.as_chunks_mut::<L>().0.iter_mut()) {
        let (r, i) = group_barrier::<H, L>(r, i);
        let (a_r, b_r) = r.split_at_mut(H);
        let (a_i, b_i) = i.split_at_mut(H);
        let (a_r, b_r): (&mut [f64; H], &mut [f64; H]) =
            (a_r.try_into().unwrap_or_else(|_| unreachable!()), b_r.try_into().unwrap_or_else(|_| unreachable!()));
        let (a_i, b_i): (&mut [f64; H], &mut [f64; H]) =
            (a_i.try_into().unwrap_or_else(|_| unreachable!()), b_i.try_into().unwrap_or_else(|_| unreachable!()));
        let (xr, xi, yr, yi) = (*a_r, *a_i, *b_r, *b_i);
        let (mut nar, mut nai, mut nbr, mut nbi) = ([0.0; H], [0.0; H], [0.0; H], [0.0; H]);
        for k in 0..H {
            let tr = yr[k] * wr[k] + yi[k] * wi[k];
            let ti = yi[k] * wr[k] - yr[k] * wi[k];
            nbr[k] = xr[k] - tr;
            nbi[k] = xi[k] - ti;
            nar[k] = xr[k] + tr;
            nai[k] = xi[k] + ti;
        }
        (*a_r, *a_i, *b_r, *b_i) = (nar, nai, nbr, nbi);
    }
}

#[inline(always)]
fn forward(re: &mut [f64], im: &mut [f64], tw_re: &[f64], tw_im: &[f64], stages: &[(usize, usize)]) {
    for &(h, off) in stages {
        let (wr, wi) = (&tw_re[off..off + h], &tw_im[off..off + h]);
        match h {
            1 => fwd_small::<1, 2>(re, im, wr, wi),
            2 => fwd_small::<2, 4>(re, im, wr, wi),
            4 => fwd_small::<4, 8>(re, im, wr, wi),
            _ => {
                for (r, i) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                    fwd_block(r, i, wr, wi);
                }
            }
        }
    }
}

#[inline(always)]
fn inverse(re: &mut [f64], im: &mut [f64], tw_re: &[f64], tw_im: &[f64], stages: &[(usize, usize)]) {
    for &(h, off) in stages.iter().rev() {
        let (wr, wi) = (&tw_re[off..off + h], &tw_im[off..off + h]);
        match h {
            1 => inv_small::<1, 2>(re, im, wr, wi),
            2 => inv_small::<2, 4>(re, im, wr, wi),
            4 => inv_small::<4, 8>(re, im, wr, wi),
            _ => {
                for (r, i) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                    inv_block(r, i, wr, wi);
                }
            }
        }
    }
}

#[inline(always)]
fn count_mismatch(re: &[f64], im: &[f64], gold_re: &[f64], gold_im: &[f64]) -> u64 {
    re.iter()
        .zip(gold_re)
        .zip(im)
        .zip(gold_im)
        .map(|(((a, b), c), d)| u64::from((a.to_bits() != b.to_bits()) | (c.to_bits() != d.to_bits())))
        .sum()
}

#[inline(always)]
fn roundtrip_generic(st: &mut FftBufs, rounds: u32) -> (u64, Option<usize>) {
    let FftBufs { src_re, src_im, re, im, gold_re, gold_im, tw_re, tw_im, stages } = st;
    let mut bad = 0u64;
    let mut first = None;
    for _ in 0..rounds {
        re.copy_from_slice(src_re);
        im.copy_from_slice(src_im);
        forward(re, im, tw_re, tw_im, stages);
        inverse(re, im, tw_re, tw_im, stages);
        let c = count_mismatch(re, im, gold_re, gold_im);
        if c > 0 {
            bad += c;
            if first.is_none() {
                first = (0..re.len()).find(|&i| {
                    re[i].to_bits() != gold_re[i].to_bits() || im[i].to_bits() != gold_im[i].to_bits()
                });
            }
        }
    }
    (bad, first)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn roundtrip_avx2(st: &mut FftBufs, rounds: u32) -> (u64, Option<usize>) {
    roundtrip_generic(st, rounds)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")]
fn roundtrip_avx512(st: &mut FftBufs, rounds: u32) -> (u64, Option<usize>) {
    roundtrip_generic(st, rounds)
}

#[allow(unsafe_code)]
#[inline(never)]
fn roundtrip_dispatch(isa: Supported, st: &mut FftBufs, rounds: u32) -> (u64, Option<usize>) {
    match isa.isa() {
        Isa::Sse2 => roundtrip_generic(st, rounds),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => {
            // SAFETY: `isa` is a `Supported`, which `Supported::select`/`all_detected` construct only after runtime detection of every feature enabled on this function.
            unsafe { roundtrip_avx2(st, rounds) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => {
            // SAFETY: `isa` is a `Supported`, which `Supported::select`/`all_detected` construct only after runtime detection of every feature enabled on this function.
            unsafe { roundtrip_avx512(st, rounds) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        _ => roundtrip_generic(st, rounds),
    }
}

fn alloc_f64(len: usize, what: &str) -> Result<Vec<f64>, WlError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| WlError::new(ErrorKind::Resource, format!("{what} allocation failed: {e}")))?;
    v.resize(len, 0.0);
    Ok(v)
}

#[derive(Default)]
struct Fft {
    st: FftBufs,
    isa: Option<Supported>,
    rounds: u32,
    n: usize,
    m: u32,
    pending_errors: u64,
    first_bad: Option<usize>,
}

impl Fft {
    #[cfg(test)]
    fn gold_hash(&self) -> u64 {
        use crate::common::{FOLD_INIT, fold};
        let mut acc = FOLD_INIT;
        for v in self.st.gold_re.iter().chain(self.st.gold_im.iter()) {
            acc = fold(acc, v.to_bits());
        }
        acc
    }
}

impl Workload for Fft {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let m = param_u64(params, "size_log2", DEFAULT_SIZE_LOG2, 4, 22)? as u32;
        let rounds = param_u64(params, "rounds", DEFAULT_ROUNDS, 1, MAX_ROUNDS)? as u32;
        let isa = Supported::select(param_str(params, "isa", "auto", &["auto", "sse2", "avx2", "avx512"])?)?;
        let n = 1usize << m;

        let mut st = FftBufs {
            src_re: alloc_f64(n, "fft buffer")?,
            src_im: alloc_f64(n, "fft buffer")?,
            re: alloc_f64(n, "fft buffer")?,
            im: alloc_f64(n, "fft buffer")?,
            gold_re: alloc_f64(n, "fft buffer")?,
            gold_im: alloc_f64(n, "fft buffer")?,
            tw_re: alloc_f64(n - 1, "fft twiddles")?,
            tw_im: alloc_f64(n - 1, "fft twiddles")?,
            stages: Vec::new(),
        };
        let mut state = worker_state(ctx, 0xF0F0_F0F0_0000_0001);
        let scale = 1.0 / (1u64 << 53) as f64;
        for v in st.src_re.iter_mut().chain(st.src_im.iter_mut()) {
            *v = ((xorshift64star(&mut state) >> 11) as f64) * scale * 2.0 - 1.0;
        }
        let mut off = 0usize;
        let mut h = n / 2;
        while h >= 1 {
            for k in 0..h {
                let theta = 2.0 * std::f64::consts::PI * (k as f64) / ((2 * h) as f64);
                st.tw_re[off + k] = theta.cos();
                st.tw_im[off + k] = -theta.sin();
            }
            st.stages.push((h, off));
            off += h;
            h /= 2;
        }

        roundtrip_dispatch(isa, &mut st, 1);
        st.gold_re.copy_from_slice(&st.re);
        st.gold_im.copy_from_slice(&st.im);
        let (bad, _) = roundtrip_dispatch(isa, &mut st, rounds);
        if bad != 0 {
            return Err(WlError::new(ErrorKind::HardwareFault, "fft non-deterministic during prepare"));
        }
        let nf = n as f64;
        let err = st
            .gold_re
            .iter()
            .zip(&st.src_re)
            .chain(st.gold_im.iter().zip(&st.src_im))
            .map(|(g, s)| (g / nf - s).abs())
            .fold(0.0f64, f64::max);
        if err >= 1e-9 || err.is_nan() {
            return Err(WlError::new(ErrorKind::Internal, format!("fft roundtrip error {err}")));
        }

        self.st = st;
        self.isa = Some(isa);
        self.rounds = rounds;
        self.n = n;
        self.m = m;
        self.pending_errors = 0;
        self.first_bad = None;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let isa = self
            .isa
            .ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let (bad, first) = roundtrip_dispatch(isa, &mut self.st, self.rounds);
        if bad > 0 {
            self.pending_errors += bad;
            if self.first_bad.is_none() {
                self.first_bad = first;
            }
        }
        let ops = u64::from(self.rounds) * 2 * 5 * self.n as u64 * u64::from(self.m);
        Ok(IterationResult {
            ops,
            bytes: 0,
            extra: vec![Metric { name: "isa_width".into(), unit: "bits".into(), value: f64::from(isa.isa().width_bits()) }],
        })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let out = if self.pending_errors == 0 {
            VerifyOutcome::Pass
        } else {
            VerifyOutcome::Fail {
                errors: self.pending_errors,
                detail: format!(
                    "fft mismatch: {} mismatched element(s), first bad index {}",
                    self.pending_errors,
                    self.first_bad.unwrap_or(0)
                ),
            }
        };
        self.pending_errors = 0;
        self.first_bad = None;
        out
    }

    fn teardown(&mut self) {
        self.st = FftBufs::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn small() -> Value {
        json!({ "size_log2": 6, "rounds": 2, "isa": "sse2" })
    }

    fn make(worker: u32) -> Fft {
        let mut w = Fft::default();
        w.prepare(&ctx(worker), &small()).expect("prepare");
        w
    }

    impl Fft {
        fn corrupt(&mut self) {
            let b = self.st.src_re[0].to_bits() ^ (1 << 51);
            self.st.src_re[0] = f64::from_bits(b);
        }
    }

    #[test]
    fn same_seed_same_golden() {
        assert_eq!(make(0).gold_hash(), make(0).gold_hash());
    }

    #[test]
    fn different_worker_different_golden() {
        assert_ne!(make(0).gold_hash(), make(1).gold_hash());
    }

    #[test]
    fn iteration_then_verify_passes() {
        let mut w = make(0);
        let c = ctx(0);
        let r = w.run_iteration(&c).expect("iter");
        assert_eq!(r.ops, 2 * 2 * 5 * 64 * 6);
        assert_eq!(r.bytes, 0);
        assert_eq!(r.extra[0].value, 128.0);
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn corruption_fails_verify() {
        let mut w = make(0);
        let c = ctx(0);
        w.corrupt();
        w.run_iteration(&c).expect("iter");
        assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors, .. } if errors >= 1));
    }

    #[test]
    fn errors_are_sticky_until_verify() {
        let mut w = make(0);
        let c = ctx(0);
        w.run_iteration(&c).expect("iter 1");
        w.corrupt();
        w.run_iteration(&c).expect("iter 2");
        w.corrupt(); // restore
        w.run_iteration(&c).expect("iter 3");
        w.run_iteration(&c).expect("iter 4");
        assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors, .. } if errors >= 1));
        w.run_iteration(&c).expect("iter 5");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn kat_v1_golden() {
        // Changing this value requires bumping the descriptor version.
        // Twiddles use the platform CRT sin/cos, so this KAT is tied to the Windows UCRT.
        assert_eq!(make(0).gold_hash(), 3_229_460_447_307_431_502);
    }

    #[test]
    fn isa_paths_bit_identical() {
        let reference = make(0).gold_hash();
        for isa in Supported::all_detected() {
            let mut w = Fft::default();
            w.prepare(&ctx(0), &json!({ "size_log2": 6, "rounds": 2, "isa": isa.isa().name() })).expect("prepare");
            assert_eq!(w.gold_hash(), reference, "isa {}", isa.isa().name());
        }
    }

    #[test]
    fn auto_selects_widest() {
        assert_eq!(Supported::select("auto").expect("auto"), *Supported::all_detected().last().expect("some"));
    }

    #[test]
    fn unknown_isa_is_config() {
        let mut w = Fft::default();
        let e = w.prepare(&ctx(0), &json!({ "isa": "avx9" })).expect_err("isa");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    #[test]
    fn bad_params_rejected() {
        let mut w = Fft::default();
        let e = w.prepare(&ctx(0), &json!({ "rounds": "x" })).expect_err("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!({ "size_log2": 3 })).expect_err("range");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!({ "isa": 5 })).expect_err("isa type");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Per-stage timing, generic body compiled under each ISA's target features. Returns ns per call:
    /// `(label, ns)` for every forward/inverse stage, the copy, and count_mismatch.
    #[inline(always)]
    fn profile_generic(st: &mut FftBufs, reps: u32) -> Vec<(String, f64)> {
        use std::hint::black_box;
        use std::time::Instant;
        let FftBufs { src_re, src_im, re, im, gold_re, gold_im, tw_re, tw_im, stages } = st;
        let mut out = Vec::new();
        let per = |t: Instant| t.elapsed().as_secs_f64() * 1e9 / f64::from(reps);
        for &(h, off) in stages.iter() {
            re.copy_from_slice(src_re);
            im.copy_from_slice(src_im);
            let one = [(h, off)];
            let t = Instant::now();
            for _ in 0..reps {
                forward(re, im, tw_re, tw_im, black_box(&one));
            }
            out.push((format!("fwd h={h}"), per(t)));
            re.copy_from_slice(src_re);
            im.copy_from_slice(src_im);
            let t = Instant::now();
            for _ in 0..reps {
                inverse(re, im, tw_re, tw_im, black_box(&one));
            }
            out.push((format!("inv h={h}"), per(t)));
        }
        let t = Instant::now();
        for _ in 0..reps {
            re.copy_from_slice(black_box(src_re));
            im.copy_from_slice(black_box(src_im));
        }
        out.push(("copy".into(), per(t)));
        let t = Instant::now();
        let mut s = 0u64;
        for _ in 0..reps {
            s += count_mismatch(black_box(re), black_box(im), gold_re, gold_im);
        }
        black_box(s);
        out.push(("count_mismatch".into(), per(t)));
        out
    }

    #[target_feature(enable = "avx2,fma")]
    fn profile_avx2(st: &mut FftBufs, reps: u32) -> Vec<(String, f64)> {
        profile_generic(st, reps)
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")]
    fn profile_avx512(st: &mut FftBufs, reps: u32) -> Vec<(String, f64)> {
        profile_generic(st, reps)
    }

    #[allow(unsafe_code)]
    fn profile_dispatch(isa: Supported, st: &mut FftBufs, reps: u32) -> Vec<(String, f64)> {
        match isa.isa() {
            Isa::Sse2 => profile_generic(st, reps),
            Isa::Avx2 => {
                // SAFETY: `isa` is a `Supported`, constructed only after runtime detection of every feature enabled on this function.
                unsafe { profile_avx2(st, reps) }
            }
            Isa::Avx512 => {
                // SAFETY: `isa` is a `Supported`, constructed only after runtime detection of every feature enabled on this function.
                unsafe { profile_avx512(st, reps) }
            }
        }
    }

    /// Stage profile: `cargo test -p workloads-cpu --release stage_profile -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn stage_profile() {
        for size in [9u64, 13] {
            let isas = Supported::all_detected();
            let mut cols = Vec::new();
            for isa in &isas {
                let mut w = Fft::default();
                w.prepare(&ctx(0), &json!({ "size_log2": size, "rounds": 1, "isa": isa.isa().name() })).expect("prepare");
                let reps = if size == 9 { 300 } else { 100 };
                let mut best: Vec<(String, f64)> = Vec::new();
                for _ in 0..5 {
                    let r = profile_dispatch(*isa, &mut w.st, reps);
                    if best.is_empty() {
                        best = r;
                    } else {
                        for (b, n) in best.iter_mut().zip(r) {
                            b.1 = b.1.min(n.1);
                        }
                    }
                }
                cols.push(best);
            }
            println!("size_log2={size}  (ns/call, min of 5)");
            print!("{:<16}", "piece");
            for isa in &isas {
                print!("{:>10}", isa.isa().name());
            }
            println!();
            for (i, (label, _)) in cols[0].iter().enumerate() {
                print!("{label:<16}");
                for c in &cols {
                    print!("{:>10.0}", c[i].1);
                }
                println!();
            }
        }
    }

    /// Detects a compiler that sees through the `group_barrier` black_box: without it the H=4 stages vectorise across
    /// groups and run 2.2-2.4x (AVX2) or 5.6x (AVX-512) slower than the H=8 stages, with it 0.8-1.0x (measured at
    /// size_log2 13). `K` sits at the geometric mean of the two, per ISA; SSE2 does not separate (1.2x vs 0.7-0.85x
    /// without/with) and is print-only.
    /// Run: `cargo test -p workloads-cpu --release h4_stage -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn h4_stage_not_cross_vectorised() {
        let mut failures = Vec::new();
        for isa in Supported::all_detected() {
            let mut w = Fft::default();
            w.prepare(&ctx(0), &json!({ "size_log2": 13, "rounds": 1, "isa": isa.isa().name() })).expect("prepare");
            let mut best: Vec<(String, f64)> = Vec::new();
            for _ in 0..5 {
                let r = profile_dispatch(isa, &mut w.st, 100);
                if best.is_empty() {
                    best = r;
                } else {
                    for (b, n) in best.iter_mut().zip(r) {
                        b.1 = b.1.min(n.1);
                    }
                }
            }
            let k = match isa.isa() {
                Isa::Sse2 => None,
                Isa::Avx2 => Some(1.4),
                Isa::Avx512 => Some(2.4),
            };
            let get = |label: &str| best.iter().find(|(l, _)| l == label).map(|(_, n)| *n).expect(label);
            for dir in ["fwd", "inv"] {
                let ratio = get(&format!("{dir} h=4")) / get(&format!("{dir} h=8"));
                println!("{:<7} {dir} h=4 / h=8 = {ratio:.2}  (limit {k:?})", isa.isa().name());
                if let Some(k) = k
                    && ratio > k
                {
                    failures.push(format!("{} {dir}: h=4/h=8 = {ratio:.2} > {k}", isa.isa().name()));
                }
            }
        }
        assert!(failures.is_empty(), "H=4 stage looks cross-vectorised: {failures:?}");
    }

    /// Throwaway calibration: `ROUNDS=.. ISA=.. cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let rounds: u64 = std::env::var("ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_ROUNDS);
        let isa = std::env::var("ISA").unwrap_or_else(|_| "auto".into());
        let size: u64 = std::env::var("SIZE").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_SIZE_LOG2);
        let mut w = Fft::default();
        w.prepare(&ctx(0), &json!({ "size_log2": size, "rounds": rounds, "isa": isa })).expect("prepare");
        let c = ctx(0);
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            w.run_iteration(&c).expect("iter");
        }
        println!("fft isa={isa} size_log2={size} rounds={rounds} ms/iter={:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(n));
    }
}
