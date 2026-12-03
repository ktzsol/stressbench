//! GPU-side check pass: a generic "got == expected" u32 compare kernel with an error-report buffer. Safe code only;
//! the Vulkan plumbing lives in `vk`. First production user: `gpu.power`.
use crate::backend::{Bind, BufCopy, BufKind, GpuBackend, GpuBuffer, Pass, Shader};
use crate::vk;
use workload_api::{ErrorKind, WlError};

pub(crate) const CHECK_EQ_SPIRV: &[u8] = include_bytes!("../shaders/check_eq_u32.spv");
pub(crate) const CHECK_EQ_DXIL: &[u8] = include_bytes!("../shaders/check_eq_u32.dxil");
/// check_eq_u32: got/expected are StructuredBuffers (read), report is a RWStructuredBuffer.
pub(crate) const CHECK_EQ: Shader =
    Shader { spirv: CHECK_EQ_SPIRV, dxil: CHECK_EQ_DXIL, bindings: &[Bind::Read, Bind::Read, Bind::ReadWrite] };
/// Report header: [0] = mismatch count, [1..4] reserved (written 0 by the zero fill).
pub(crate) const HEADER_WORDS: u32 = 4;
/// One record: {index, got, expected}.
pub(crate) const RECORD_WORDS: u32 = 3;
pub(crate) const CHECK_PUSH_BYTES: u32 = 16;
pub(crate) const MAX_CHECK_WORDS: u32 = 1 << 30;
const LOCAL_SIZE: u32 = 256;
const MAX_RECORDS: u32 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mismatch {
    pub index: u32,
    pub got: u32,
    pub expected: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Report {
    /// Total mismatches (exact, not capped).
    pub count: u32,
    /// min(count, max_records) records, sorted by index ascending.
    pub records: Vec<Mismatch>,
}

/// Words in a report buffer holding up to `max_records` records.
pub(crate) fn report_words(max_records: u32) -> u32 {
    HEADER_WORDS + RECORD_WORDS * max_records
}

fn inconsistent(what: String) -> WlError {
    WlError::new(ErrorKind::HardwareFault, format!("GPU check report inconsistent: {what}"))
}

/// Parses and validates a report read back from the GPU (a faulty GPU can corrupt its own report).
pub(crate) fn parse_report(words: &[u32], n: u32, max_records: u32) -> Result<Report, WlError> {
    let need = report_words(max_records) as usize;
    if words.len() < need {
        return Err(WlError::new(
            ErrorKind::Internal,
            format!("report buffer has {} words, need {need}", words.len()),
        ));
    }
    let count = words[0];
    if count > n {
        return Err(inconsistent(format!("count {count} exceeds the {n} words checked")));
    }
    let k = count.min(max_records) as usize;
    let mut records = Vec::with_capacity(k);
    for slot in 0..k {
        let b = HEADER_WORDS as usize + RECORD_WORDS as usize * slot;
        let m = Mismatch { index: words[b], got: words[b + 1], expected: words[b + 2] };
        if m.index >= n {
            return Err(inconsistent(format!("record {slot} has index {} >= {n}", m.index)));
        }
        if m.got == m.expected {
            return Err(inconsistent(format!("record {slot} (index {}) has got == expected", m.index)));
        }
        records.push(m);
    }
    records.sort_by_key(|m| m.index);
    if let Some(w) = records.windows(2).find(|w| w[0].index == w[1].index) {
        return Err(inconsistent(format!("index {} recorded twice", w[0].index)));
    }
    Ok(Report { count, records })
}

/// Detail text for a `VerifyOutcome::Fail`. Records arrive in atomic order, so this is the lowest of the recorded ones,
/// not necessarily the first mismatch overall.
pub(crate) fn describe_report(r: &Report) -> String {
    match r.records.first() {
        Some(m) => format!(
            "{} mismatching words; lowest recorded index {}: got 0x{:08x}, expected 0x{:08x}",
            r.count, m.index, m.got, m.expected
        ),
        None => format!("{} mismatching words", r.count),
    }
}

/// The buffers of one check pass in shader order [got, expected, report]; only `EqCheck::bindings` builds it, so
/// `pass` can never be handed an unchecked slice.
pub(crate) struct EqBindings<'a, B: GpuBackend = vk::Gpu>([&'a B::Buffer; 3]);

/// Generic "got == expected" word compare over n u32 words, result in a device-local report buffer.
pub(crate) struct EqCheck<B: GpuBackend = vk::Gpu> {
    kernel: B::Kernel,
    report: B::Buffer,
    readback: B::Buffer,
    n: u32,
    max_records: u32,
    groups_x: u32,
    push: [u8; 16],
    scratch: Vec<u32>,
}

impl<B: GpuBackend> EqCheck<B> {
    /// 1 <= n <= MAX_CHECK_WORDS, n*4 <= max_storage_buffer_range, 1 <= max_records <= 4096, else Config.
    pub(crate) fn new(gpu: &B, n: u32, max_records: u32) -> Result<EqCheck<B>, WlError> {
        Self::with_groups_cap(gpu, n, max_records, u32::MAX)
    }

    /// Same, but groups_x additionally capped at `groups_cap` (>= 1). Exists so tests can force the grid-stride loop.
    pub(crate) fn with_groups_cap(
        gpu: &B,
        n: u32,
        max_records: u32,
        groups_cap: u32,
    ) -> Result<EqCheck<B>, WlError> {
        let cfg = |m: String| WlError::new(ErrorKind::Config, m);
        if n == 0 || n > MAX_CHECK_WORDS {
            return Err(cfg(format!("check size {n} words must be in 1..={MAX_CHECK_WORDS}")));
        }
        let info = gpu.caps();
        if u64::from(n) * 4 > u64::from(info.max_storage_buffer_range) {
            return Err(cfg(format!(
                "check size {n} words ({} bytes) exceeds the device maxStorageBufferRange ({})",
                u64::from(n) * 4,
                info.max_storage_buffer_range
            )));
        }
        if max_records == 0 || max_records > MAX_RECORDS {
            return Err(cfg(format!("max_records {max_records} must be in 1..={MAX_RECORDS}")));
        }
        if groups_cap == 0 {
            return Err(cfg("groups_cap must be >= 1".into()));
        }
        let groups_x = n.div_ceil(LOCAL_SIZE).min(info.max_group_count_x).min(groups_cap).max(1);
        let stride = groups_x * LOCAL_SIZE;
        let kernel = gpu.kernel(&CHECK_EQ, CHECK_PUSH_BYTES)?;
        let words = report_words(max_records);
        let bytes = u64::from(words) * 4;
        let report = gpu.buffer(bytes, BufKind::Device)?;
        let readback = gpu.buffer(bytes, BufKind::Readback)?;
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&n.to_le_bytes());
        push[4..8].copy_from_slice(&max_records.to_le_bytes());
        push[8..12].copy_from_slice(&stride.to_le_bytes());
        Ok(EqCheck {
            kernel,
            report,
            readback,
            n,
            max_records,
            groups_x,
            push,
            scratch: vec![0; words as usize],
        })
    }

    /// The three bindings in shader order: [got, expected, report]. Caller keeps the value alive for the Job.
    pub(crate) fn bindings<'a>(
        &'a self,
        got: &'a B::Buffer,
        expected: &'a B::Buffer,
    ) -> Result<EqBindings<'a, B>, WlError> {
        let need = u64::from(self.n) * 4;
        if got.bytes() < need || expected.bytes() < need {
            return Err(WlError::new(
                ErrorKind::Internal,
                format!("check buffers ({}, {} bytes) smaller than {need} bytes", got.bytes(), expected.bytes()),
            ));
        }
        Ok(EqBindings([got, expected, &self.report]))
    }

    /// A single-dispatch Pass over `bindings` (from `bindings()`). MUST stay single-dispatch: with stride
    /// groups_x*256 each index is visited by exactly one thread, which is what makes parse_report's distinct-index
    /// check meaningful.
    pub(crate) fn pass<'a>(&'a self, b: &'a EqBindings<'a, B>) -> Pass<'a, B> {
        Pass {
            kernel: &self.kernel,
            buffers: &b.0,
            push: &self.push,
            groups_x: self.groups_x,
            dispatches: 1,
            frame_times: false,
        }
    }

    /// Buffer the caller must put in Job.zero (every submit that runs this check).
    pub(crate) fn report_buffer(&self) -> &B::Buffer {
        &self.report
    }

    /// Copy the caller must put in Job.copies_out.
    pub(crate) fn readback_copy(&self) -> BufCopy<'_, B> {
        BufCopy { src: &self.report, dst: &self.readback }
    }

    /// After the submit returned Ok: reads the readback buffer and parses it.
    pub(crate) fn read(&mut self, gpu: &B) -> Result<Report, WlError> {
        gpu.read(&self.readback, &mut self.scratch)?;
        parse_report(&self.scratch, self.n, self.max_records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp32;
    use crate::vk::{Buffer, Gpu, Job, Kernel};
    use std::collections::HashMap;
    use std::time::Duration;

    #[test]
    fn check_eq_dxil_is_signed_container() {
        crate::backend::check_dxil(CHECK_EQ.dxil).unwrap();
    }

    const T: Duration = Duration::from_secs(10);

    fn words(count: u32, recs: &[(u32, u32, u32)], max_records: u32) -> Vec<u32> {
        let mut w = vec![0u32; report_words(max_records) as usize];
        w[0] = count;
        for (i, r) in recs.iter().enumerate() {
            let b = 4 + 3 * i;
            w[b] = r.0;
            w[b + 1] = r.1;
            w[b + 2] = r.2;
        }
        w
    }

    fn kind(r: Result<Report, WlError>) -> ErrorKind {
        r.expect_err("expected an error").kind
    }

    #[test]
    fn report_words_layout() {
        assert_eq!(report_words(0), 4);
        assert_eq!(report_words(64), 4 + 3 * 64);
    }

    #[test]
    fn parse_empty() {
        let r = parse_report(&words(0, &[], 8), 100, 8).unwrap();
        assert_eq!(r, Report { count: 0, records: vec![] });
    }

    #[test]
    fn parse_sorts_records() {
        let w = words(2, &[(9, 1, 2), (3, 5, 6)], 8);
        let r = parse_report(&w, 100, 8).unwrap();
        assert_eq!(r.count, 2);
        assert_eq!(
            r.records,
            vec![Mismatch { index: 3, got: 5, expected: 6 }, Mismatch { index: 9, got: 1, expected: 2 }]
        );
    }

    #[test]
    fn parse_overflow_keeps_exact_count() {
        let w = words(1000, &[(10, 1, 2), (20, 3, 4)], 2);
        let r = parse_report(&w, 5000, 2).unwrap();
        assert_eq!(r.count, 1000);
        assert_eq!(r.records.len(), 2);
    }

    #[test]
    fn parse_short_buffer_is_internal() {
        let w = vec![0u32; 5];
        assert_eq!(kind(parse_report(&w, 100, 8)), ErrorKind::Internal);
    }

    #[test]
    fn parse_inconsistent_is_hardware_fault() {
        assert_eq!(kind(parse_report(&words(101, &[], 8), 100, 8)), ErrorKind::HardwareFault);
        assert_eq!(kind(parse_report(&words(1, &[(100, 1, 2)], 8), 100, 8)), ErrorKind::HardwareFault);
        assert_eq!(kind(parse_report(&words(1, &[(5, 7, 7)], 8), 100, 8)), ErrorKind::HardwareFault);
        assert_eq!(kind(parse_report(&words(2, &[(5, 1, 2), (5, 3, 4)], 8), 100, 8)), ErrorKind::HardwareFault);
    }

    #[test]
    fn describe_text() {
        let r = Report { count: 7, records: vec![Mismatch { index: 12, got: 0xAB, expected: 0xCD }] };
        assert_eq!(
            describe_report(&r),
            "7 mismatching words; lowest recorded index 12: got 0x000000ab, expected 0x000000cd"
        );
    }

    #[test]
    fn spirv_header() {
        assert_eq!(CHECK_EQ_SPIRV.len() % 4, 0);
        assert_eq!(u32::from_le_bytes(CHECK_EQ_SPIRV[0..4].try_into().unwrap()), 0x0723_0203);
    }

    // ---- live tests (need a Vulkan GPU) ----

    /// The mandatory stress pass of the live tests: fp32 logistic, 1 iteration, 1 group, over an unrelated scratch.
    struct Stress {
        kernel: Kernel,
        scratch: Buffer,
        push: [u8; 16],
    }

    impl Stress {
        fn new(gpu: &Gpu) -> Stress {
            Stress {
                kernel: gpu.kernel(fp32::SPIRV, 1, fp32::PUSH_BYTES).unwrap(),
                scratch: gpu.buffer(4096, BufKind::Device).unwrap(),
                push: fp32::push_bytes(1024, 1),
            }
        }
    }

    /// Uploads `data` into a new Device buffer via an Upload buffer and `transfer`.
    fn upload(gpu: &mut Gpu, data: &[u32]) -> Buffer {
        let up = gpu.buffer(data.len() as u64 * 4, BufKind::Upload).unwrap();
        gpu.write(&up, data).unwrap();
        let dev = gpu.buffer(data.len() as u64 * 4, BufKind::Device).unwrap();
        gpu.transfer(&[], &[BufCopy { src: &up, dst: &dev }], T).unwrap();
        dev
    }

    /// One submit: zero report + scratch, stress pass, check pass, report copied out; then parse.
    fn run_check(gpu: &mut Gpu, s: &Stress, eq: &mut EqCheck, got: &Buffer, expected: &Buffer) -> Report {
        {
            let bufs = eq.bindings(got, expected).unwrap();
            let stress_bufs = [&s.scratch];
            let zero = [eq.report_buffer(), &s.scratch];
            let outs = [eq.readback_copy()];
            let job = Job {
                zero: &zero,
                copies_in: &[],
                stress: Pass {
                    kernel: &s.kernel,
                    buffers: &stress_bufs,
                    push: &s.push,
                    groups_x: 1,
                    dispatches: 1,
                    frame_times: false,
                },
                check: Some(eq.pass(&bufs)),
                copies_out: &outs,
            };
            gpu.run(&job, T).unwrap();
        }
        eq.read(gpu).unwrap()
    }

    const N: u32 = 1_000_003;

    fn pattern(n: u32) -> Vec<u32> {
        (0..n).map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(12345)).collect()
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn eq_identical() {
        let mut gpu = Gpu::open(None).unwrap();
        let s = Stress::new(&gpu);
        let mut eq = EqCheck::new(&gpu, N, 64).unwrap();
        let data = pattern(N);
        let a = upload(&mut gpu, &data);
        let b = upload(&mut gpu, &data);
        let r = run_check(&mut gpu, &s, &mut eq, &a, &b);
        assert_eq!(r, Report { count: 0, records: vec![] });
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn eq_few_mismatches() {
        let mut gpu = Gpu::open(None).unwrap();
        let s = Stress::new(&gpu);
        let mut eq = EqCheck::new(&gpu, N, 64).unwrap();
        let exp = pattern(N);
        let mut got = exp.clone();
        let idx = [0u32, 7, 255, 256, N - 1];
        for &i in &idx {
            got[i as usize] ^= 0x8000_0001;
        }
        let a = upload(&mut gpu, &got);
        let b = upload(&mut gpu, &exp);
        let r = run_check(&mut gpu, &s, &mut eq, &a, &b);
        assert_eq!(r.count, 5);
        let want: Vec<Mismatch> = idx
            .iter()
            .map(|&i| Mismatch { index: i, got: got[i as usize], expected: exp[i as usize] })
            .collect();
        assert_eq!(r.records, want);
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn eq_overflow() {
        let mut gpu = Gpu::open(None).unwrap();
        let s = Stress::new(&gpu);
        let mut eq = EqCheck::new(&gpu, N, 64).unwrap();
        let exp = pattern(N);
        let mut got = exp.clone();
        let mut injected = HashMap::new();
        for k in 0..10_000u32 {
            let i = k * 99;
            got[i as usize] ^= 0x0000_0100 | k;
            injected.insert(i, (got[i as usize], exp[i as usize]));
        }
        let a = upload(&mut gpu, &got);
        let b = upload(&mut gpu, &exp);
        let r = run_check(&mut gpu, &s, &mut eq, &a, &b);
        assert_eq!(r.count, 10_000);
        assert_eq!(r.records.len(), 64);
        for (i, m) in r.records.iter().enumerate() {
            if i > 0 {
                assert!(r.records[i - 1].index < m.index, "indices must be distinct and sorted");
            }
            assert_eq!(injected.get(&m.index), Some(&(m.got, m.expected)));
        }
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn eq_grid_stride() {
        let mut gpu = Gpu::open(None).unwrap();
        let s = Stress::new(&gpu);
        let mut eq = EqCheck::with_groups_cap(&gpu, 100_000, 16, 3).unwrap();
        let exp = pattern(100_000);
        let mut got = exp.clone();
        let idx = [0u32, 767, 768, 99_999];
        for &i in &idx {
            got[i as usize] ^= 0x4000_0000;
        }
        let a = upload(&mut gpu, &got);
        let b = upload(&mut gpu, &exp);
        let r = run_check(&mut gpu, &s, &mut eq, &a, &b);
        assert_eq!(r.count, 4);
        assert_eq!(r.records.iter().map(|m| m.index).collect::<Vec<_>>(), idx);
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn eq_report_rezeroed() {
        let mut gpu = Gpu::open(None).unwrap();
        let s = Stress::new(&gpu);
        let mut eq = EqCheck::new(&gpu, N, 16).unwrap();
        let exp = pattern(N);
        let mut bad = exp.clone();
        for i in [3usize, 4000, 900_000] {
            bad[i] ^= 1;
        }
        let a_bad = upload(&mut gpu, &bad);
        let a_ok = upload(&mut gpu, &exp);
        let b = upload(&mut gpu, &exp);
        assert_eq!(run_check(&mut gpu, &s, &mut eq, &a_bad, &b).count, 3);
        let r = run_check(&mut gpu, &s, &mut eq, &a_ok, &b);
        assert_eq!(r, Report { count: 0, records: vec![] });
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn two_pass_fp32_then_check() {
        let mut gpu = Gpu::open(None).unwrap();
        let elements = 4096u32;
        let bytes = u64::from(elements) * 4;
        let fp = gpu.kernel(fp32::SPIRV, 1, fp32::PUSH_BYTES).unwrap();
        let push = fp32::push_bytes(elements, 64);
        let seed: Vec<u32> = (0..elements)
            .map(|i| (0.1 + 0.8 * (i.wrapping_mul(2_654_435_761) % 1000) as f32 / 1000.0).to_bits())
            .collect();
        let init = gpu.buffer(bytes, BufKind::Upload).unwrap();
        gpu.write(&init, &seed).unwrap();
        let work = gpu.buffer(bytes, BufKind::Device).unwrap();
        let out = gpu.buffer(bytes, BufKind::Readback).unwrap();

        // Golden: plain fp32 run with copy-out.
        let wb = [&work];
        let ci = [BufCopy { src: &init, dst: &work }];
        let co = [BufCopy { src: &work, dst: &out }];
        let mk_pass = || Pass {
            kernel: &fp,
            buffers: &wb,
            push: &push,
            groups_x: elements / 1024,
            dispatches: 1,
            frame_times: false,
        };
        let job = Job { zero: &[], copies_in: &ci, stress: mk_pass(), check: None, copies_out: &co };
        gpu.run(&job, T).unwrap();
        let mut golden_words = vec![0u32; elements as usize];
        gpu.read(&out, &mut golden_words).unwrap();

        let mut eq = EqCheck::new(&gpu, elements, 16).unwrap();
        let golden = upload(&mut gpu, &golden_words);
        let run_with = |gpu: &mut Gpu, eq: &mut EqCheck, golden: &Buffer| -> (Report, Option<f64>) {
            let ns;
            {
                let bufs = eq.bindings(&work, golden).unwrap();
                let zero = [eq.report_buffer()];
                let outs = [eq.readback_copy()];
                let job = Job {
                    zero: &zero,
                    copies_in: &ci,
                    stress: mk_pass(),
                    check: Some(eq.pass(&bufs)),
                    copies_out: &outs,
                };
                ns = gpu.run(&job, T).unwrap();
            }
            (eq.read(gpu).unwrap(), ns)
        };
        let (r, ns) = run_with(&mut gpu, &mut eq, &golden);
        assert_eq!(r, Report { count: 0, records: vec![] });
        if gpu.has_timestamps() {
            assert!(ns.is_some_and(|n| n > 0.0), "stress pass should report GPU time, got {ns:?}");
        }

        let idx = [5usize, 1000, 4095];
        let mut bad = golden_words.clone();
        for &i in &idx {
            bad[i] ^= 0x0040_0000;
        }
        let golden_bad = upload(&mut gpu, &bad);
        let (r, _) = run_with(&mut gpu, &mut eq, &golden_bad);
        assert_eq!(r.count, 3);
        assert_eq!(r.records.iter().map(|m| m.index as usize).collect::<Vec<_>>(), idx);
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn validation_does_not_poison() {
        let mut gpu = Gpu::open(None).unwrap();
        let s = Stress::new(&gpu);
        let mut eq = EqCheck::new(&gpu, 4096, 8).unwrap();
        let data = pattern(4096);
        let a = upload(&mut gpu, &data);
        let b = upload(&mut gpu, &data);
        // Wrong buffer count for the eq kernel (2 instead of 3).
        {
            let two = [&a, &b];
            let bad = Pass {
                kernel: &eq.kernel,
                buffers: &two,
                push: &eq.push,
                groups_x: eq.groups_x,
                dispatches: 1,
                frame_times: false,
            };
            let job = Job {
                zero: &[],
                copies_in: &[],
                stress: bad,
                check: None,
                copies_out: &[],
            };
            let e = gpu.run(&job, T).map(|_| ()).expect_err("must be rejected");
            assert_eq!(e.kind, ErrorKind::Internal);
        }
        // A too-small `got` buffer.
        let small = gpu.buffer(4096 * 4 - 4, BufKind::Device).unwrap();
        let e = eq.bindings(&small, &b).map(|_| ()).expect_err("must be rejected");
        assert_eq!(e.kind, ErrorKind::Internal);
        // Same Gpu still works.
        assert_eq!(run_check(&mut gpu, &s, &mut eq, &a, &b).count, 0);
    }
}
