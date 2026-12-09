//! `gpu.heat`: a sustained max-power GPU load. One kernel mixes FP32 FMA chains, INT32 hash chains and random reads
//! from a large VRAM buffer of random data. After every iteration the full state is compared on the GPU against a
//! golden that lives in GPU memory (`check::EqCheck`); only the small error report is read back.
use crate::DEVICE_TEXT;
use crate::chain::{self, param_i64, param_u64, xorshift64star};
use crate::check::{EqCheck, describe_report};
use crate::vk::{BufCopy, BufKind, Buffer, Gpu, Job, Kernel, Pass};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

pub(crate) const SPIRV: &[u8] = include_bytes!("../shaders/power_mix.spv");
pub(crate) const FILL_SPIRV: &[u8] = include_bytes!("../shaders/fill_hash.spv");

const PUSH_BYTES: u32 = 16;
/// Logistic map parameter (chaotic regime), same as gpu.compute math=fp32.
const R: f32 = 3.99;
/// State words owned by one lane (invocation): 4 FP32 chains, then 4 u32 chains.
const LANE_WORDS: u32 = 8;
const LOCAL_SIZE: u32 = 256;
/// Slots in the GPU check report.
const MAX_RECORDS: u32 = 64;
const MIN_LANES: u64 = 16_384;
const MAX_LANES: u64 = 16_777_216;
const DEFAULT_LANES: u64 = 1_048_576;
const MAX_ITERS: u64 = 65_536;
const DEFAULT_ITERS: u64 = 8;
const MAX_ALU: u64 = 4096;
const DEFAULT_ALU: u64 = 1536;
const MIN_VRAM_MIB: u64 = 16;
const MAX_VRAM_MIB: u64 = 2048;
const DEFAULT_VRAM_MIB: u64 = 512;
const DEFAULT_TARGET_MS: u64 = 100;
/// Nominal integer ops per (chain, round) step as written in power_mix.hlsl:
/// address mix: `v ^ gi` (1), `^ k*C` (1), `* 0x9E3779B1` (1), `>> shift` (1) = 4;
/// `h ^ v` (1); lowbias32: 3 xor-shifts (3 shifts + 3 xors = 6) + 2 multiplies = 8; `+ big[a]` (1).
/// Total 4 + 1 + 8 + 1 = 14. Nominal: the per-round `g ^ (i * C)` (2 ops shared by the 4 chains) and the loop counters
/// are not counted, and the compiler may fold the `k * C` term for k = 0.
const INT_OPS_PER_STEP: u64 = 14;
/// FLOP credited per FP32 chain step: multiply, fused multiply-add (counted as 2).
const FLOP_PER_ALU_STEP: u64 = 3;

pub(crate) struct PowerFactory;

impl WorkloadFactory for PowerFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.heat".into(),
            version: "0.2.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU Heat".into(),
            description: "Use it to check that cooling and power delivery hold the GPU at maximum power. Errors mean \
                          the GPU is unstable at full power: back off the overclock or undervolt, or check the power \
                          supply. Clocks that fall as temperatures rise point to cooling or the power limit. Mixes \
                          FP32 multiply-add chains, INT32 hash chains and random VRAM reads in one kernel and checks \
                          the results on the GPU every pass."
                .into(),
            stresses: vec!["GPU power delivery".to_string(), "GPU cooling".to_string(), "GPU shader cores".to_string(), "maximum GPU heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["vram_mib", "lanes", "alu_steps", "inner_iters", "device", "target_ms"],
                "properties": {
                    "lanes": {
                        "type": "integer", "minimum": MIN_LANES, "maximum": MAX_LANES, "default": DEFAULT_LANES,
                        "description": "GPU threads (a multiple of 256)"
                    },
                    "inner_iters": {
                        "type": "integer", "minimum": 1, "maximum": MAX_ITERS, "default": DEFAULT_ITERS,
                        "description": "Memory rounds per dispatch"
                    },
                    "alu_steps": {
                        "type": "integer", "minimum": 1, "maximum": MAX_ALU, "default": DEFAULT_ALU,
                        "description": "Math steps per memory round"
                    },
                    "vram_mib": {
                        "type": "integer", "minimum": MIN_VRAM_MIB, "maximum": MAX_VRAM_MIB,
                        "default": DEFAULT_VRAM_MIB,
                        "description": "Size of the VRAM read buffer in MiB (a power of two)"
                    },
                    "target_ms": {
                        "type": "integer", "minimum": 10, "maximum": 250, "default": DEFAULT_TARGET_MS,
                        "description": "Target GPU time per batch, in ms"
                    },
                    "device": {
                        "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                        "description": DEVICE_TEXT
                    }
                }
            }),
            default_params: json!({
                "lanes": DEFAULT_LANES, "inner_iters": DEFAULT_ITERS, "alu_steps": DEFAULT_ALU,
                "vram_mib": DEFAULT_VRAM_MIB, "target_ms": DEFAULT_TARGET_MS, "device": -1
            }),
            ops_unit: "FLOP".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Power { state: None })
    }
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    lanes: u32,
    inner: u32,
    alu: u32,
    vram_mib: u32,
    target_ms: u64,
    device: i64,
}

fn parse(params: &Value) -> Result<Params, WlError> {
    let lanes = param_u64(params, "lanes", DEFAULT_LANES, MIN_LANES, MAX_LANES)?;
    if !lanes.is_multiple_of(u64::from(LOCAL_SIZE)) {
        return Err(WlError::new(ErrorKind::Config, format!("lanes must be a multiple of {LOCAL_SIZE}")));
    }
    let inner = param_u64(params, "inner_iters", DEFAULT_ITERS, 1, MAX_ITERS)?;
    let alu = param_u64(params, "alu_steps", DEFAULT_ALU, 1, MAX_ALU)?;
    let vram_mib = param_u64(params, "vram_mib", DEFAULT_VRAM_MIB, MIN_VRAM_MIB, MAX_VRAM_MIB)?;
    if !vram_mib.is_power_of_two() {
        return Err(WlError::new(ErrorKind::Config, "vram_mib must be a power of two"));
    }
    let target_ms = param_u64(params, "target_ms", DEFAULT_TARGET_MS, 10, 250)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    // Bounded by the schema limits above.
    Ok(Params {
        lanes: lanes as u32,
        inner: inner as u32,
        alu: alu as u32,
        vram_mib: vram_mib as u32,
        target_ms,
        device,
    })
}

/// u32 words in `vram_mib` MiB (2^18 words per MiB).
fn big_words(vram_mib: u32) -> u32 {
    vram_mib << 18
}

/// Right-shift that maps a 32-bit address hash onto the `big` buffer: 32 - log2(words).
fn shift_for(vram_mib: u32) -> u32 {
    32 - big_words(vram_mib).trailing_zeros()
}

/// Initial state: per lane 4 floats uniform in [0.05, 0.95] (same rule as gpu.compute math=fp32) then 4 random u32.
fn seed_state(seed: u64, lanes: u32) -> Vec<u32> {
    let mut st = if seed == 0 { 0xD1B5_4A32_D192_ED03 } else { seed };
    let mut v = Vec::with_capacity(lanes as usize * LANE_WORDS as usize);
    for _ in 0..lanes {
        for _ in 0..4 {
            let bits = (xorshift64star(&mut st) >> 40) as u32;
            v.push((0.05 + 0.9 * (bits as f32 / 16_777_216.0)).to_bits());
        }
        for _ in 0..4 {
            v.push((xorshift64star(&mut st) >> 32) as u32);
        }
    }
    v
}

fn push_bytes(iters: u32, alu: u32, shift: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&iters.to_le_bytes());
    p[4..8].copy_from_slice(&alu.to_le_bytes());
    p[8..12].copy_from_slice(&shift.to_le_bytes());
    p[12..16].copy_from_slice(&R.to_le_bytes());
    p
}

/// Fills `big` (`words` u32) with lowbias32(i ^ seed). `groups_cap` caps the grid (tests force the grid-stride loop).
fn fill(
    gpu: &mut Gpu,
    kernel: &Kernel,
    big: &Buffer,
    words: u32,
    seed: u32,
    groups_cap: u32,
    timeout: Duration,
) -> Result<(), WlError> {
    let groups_x = words.div_ceil(LOCAL_SIZE).min(gpu.info().max_group_count_x).min(65_535).min(groups_cap).max(1);
    let stride = groups_x * LOCAL_SIZE;
    let mut push = [0u8; 16];
    push[0..4].copy_from_slice(&words.to_le_bytes());
    push[4..8].copy_from_slice(&seed.to_le_bytes());
    push[8..12].copy_from_slice(&stride.to_le_bytes());
    let bufs = [big];
    let job = Job {
        zero: &[],
        copies_in: &[],
        stress: Pass { kernel, buffers: &bufs, push: &push, groups_x, dispatches: 1, frame_times: false },
        check: None,
        copies_out: &[],
    };
    gpu.run(&job, timeout)?;
    Ok(())
}

/// Number of differing words.
fn count_diff(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Stress pass only.
    Calibrate,
    /// Stress pass, then the work buffer copied to `out`.
    CopyOut,
    /// Stress pass, then the GPU check pass against the golden; the report is copied to its readback buffer.
    Check,
}

/// Everything prepare creates. `gpu` is declared first so it drops (and idles the device) before the buffers.
struct Prepared {
    gpu: Gpu,
    kernel: Kernel,
    eq: EqCheck,
    init: Buffer,
    work: Buffer,
    golden: Buffer,
    out: Buffer,
    big: Buffer,
    lanes: u32,
    inner: u32,
    alu: u32,
    shift: u32,
    dispatches: u32,
    timeout: Duration,
    pending_errors: u64,
    first: Option<String>,
}

impl Prepared {
    /// One submit; returns the GPU ns of the stress pass if timestamps exist.
    fn submit(&mut self, iters: u32, dispatches: u32, mode: Mode) -> Result<Option<f64>, WlError> {
        let push = push_bytes(iters, self.alu, self.shift);
        let bufs = [&self.work, &self.big];
        let copies_in = [BufCopy { src: &self.init, dst: &self.work }];
        let stress = Pass {
            kernel: &self.kernel,
            buffers: &bufs,
            push: &push,
            groups_x: self.lanes / LOCAL_SIZE,
            dispatches,
            frame_times: false,
        };
        match mode {
            Mode::Calibrate => {
                let job = Job { zero: &[], copies_in: &copies_in, stress, check: None, copies_out: &[] };
                self.gpu.run(&job, self.timeout)
            }
            Mode::CopyOut => {
                let outs = [BufCopy { src: &self.work, dst: &self.out }];
                let job = Job { zero: &[], copies_in: &copies_in, stress, check: None, copies_out: &outs };
                self.gpu.run(&job, self.timeout)
            }
            Mode::Check => {
                let eqb = self.eq.bindings(&self.work, &self.golden)?;
                let zero = [self.eq.report_buffer()];
                let outs = [self.eq.readback_copy()];
                let job = Job {
                    zero: &zero,
                    copies_in: &copies_in,
                    stress,
                    check: Some(self.eq.pass(&eqb)),
                    copies_out: &outs,
                };
                self.gpu.run(&job, self.timeout)
            }
        }
    }

    /// Milliseconds for a calibration submit: GPU time when available, else wall clock.
    fn calibrate_ms(&mut self, iters: u32) -> Result<f64, WlError> {
        let t0 = Instant::now();
        let ns = self.submit(iters, 1, Mode::Calibrate)?;
        Ok(ns.map_or(t0.elapsed().as_secs_f64() * 1e3, |n| n / 1e6))
    }

    /// Replaces the device-resident golden with `words` (via a temporary Upload buffer).
    /// Test-only: used by the fault-injection test; production copies Device->Device.
    #[cfg(test)]
    fn set_golden(&mut self, words: &[u32]) -> Result<(), WlError> {
        let tmp = self.gpu.buffer(std::mem::size_of_val(words) as u64, BufKind::Upload)?;
        self.gpu.write(&tmp, words)?;
        self.gpu.transfer(&[], &[BufCopy { src: &tmp, dst: &self.golden }], self.timeout)
    }
}

struct Power {
    state: Option<Prepared>,
}

impl Workload for Power {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let Params { lanes, inner, alu, vram_mib, target_ms, device } = parse(params)?;
        let timeout = Duration::from_millis((20 * target_ms).max(2000));
        let mut gpu = Gpu::open(u32::try_from(device).ok())?;

        let words_big = big_words(vram_mib);
        let big_bytes = u64::from(words_big) * 4;
        let state_words = lanes * LANE_WORDS;
        let state_bytes = u64::from(state_words) * 4;
        let info = gpu.info();
        let cfg = |m: String| WlError::new(ErrorKind::Config, m);
        if big_bytes > u64::from(info.max_storage_buffer_range) {
            return Err(cfg(format!(
                "vram_mib={vram_mib} ({big_bytes} bytes) exceeds the device maxStorageBufferRange ({})",
                info.max_storage_buffer_range
            )));
        }
        if lanes / LOCAL_SIZE > info.max_group_count_x {
            return Err(cfg(format!(
                "{} workgroups exceed the device maxComputeWorkGroupCount[0] ({})",
                lanes / LOCAL_SIZE,
                info.max_group_count_x
            )));
        }
        if state_bytes > u64::from(info.max_storage_buffer_range) {
            return Err(cfg(format!(
                "state buffer of {state_bytes} bytes exceeds the device maxStorageBufferRange ({})",
                info.max_storage_buffer_range
            )));
        }

        let big = gpu.buffer(big_bytes, BufKind::Device)?;
        let fill_kernel = gpu.kernel(FILL_SPIRV, 1, PUSH_BYTES)?;
        let fill_seed = (ctx.seed ^ (ctx.seed >> 32)) as u32;
        if let Err(e) = fill(&mut gpu, &fill_kernel, &big, words_big, fill_seed, u32::MAX, timeout) {
            // gpu must drop first so it idles or leaks before the fill buffer and kernel are destroyed.
            drop(gpu);
            return Err(e);
        }

        let kernel = gpu.kernel(SPIRV, 2, PUSH_BYTES)?;
        let init = gpu.buffer(state_bytes, BufKind::Upload)?;
        let work = gpu.buffer(state_bytes, BufKind::Device)?;
        let golden = gpu.buffer(state_bytes, BufKind::Device)?;
        let out = gpu.buffer(state_bytes, BufKind::Readback)?;
        let eq = EqCheck::new(&gpu, state_words, MAX_RECORDS)?;
        gpu.write(&init, &seed_state(ctx.seed, lanes))?;

        let mut p = Prepared {
            gpu,
            kernel,
            eq,
            init,
            work,
            golden,
            out,
            big,
            lanes,
            inner,
            alu,
            shift: shift_for(vram_mib),
            dispatches: 1,
            timeout,
            pending_errors: 0,
            first: None,
        };
        p.dispatches = chain::calibrate(inner, target_ms, |iters| p.calibrate_ms(iters))?;

        // Golden: two identical full runs must agree bit-for-bit; it then lives only in GPU memory.
        let words = state_words as usize;
        let mut a = vec![0u32; words];
        let mut b = vec![0u32; words];
        p.submit(inner, p.dispatches, Mode::CopyOut)?;
        p.gpu.read(&p.out, &mut a)?;
        p.submit(inner, p.dispatches, Mode::CopyOut)?;
        p.gpu.read(&p.out, &mut b)?;
        let k = count_diff(&a, &b);
        if k > 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("GPU result not deterministic in prepare: {k} of {words} words differ"),
            ));
        }
        // Device->Device copy of the second run's result (`work` == `a`): no temp buffer whose drop
        // could precede Gpu::drop if this submit times out, and no CPU copy of the golden.
        p.gpu.transfer(&[], &[BufCopy { src: &p.work, dst: &p.golden }], p.timeout)?;
        drop((a, b));

        // Self-test: the check pass must find no mismatch against the fresh golden.
        p.submit(inner, p.dispatches, Mode::Check)?;
        let r = p.eq.read(&p.gpu)?;
        if r.count != 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("power check self-test failed: {}", describe_report(&r)),
            ));
        }
        self.state = Some(p);
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let p = self.state.as_mut().ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let ns = p.submit(p.inner, p.dispatches, Mode::Check)?;
        let report = p.eq.read(&p.gpu)?;
        if report.count > 0 {
            p.pending_errors = p.pending_errors.saturating_add(u64::from(report.count));
            if p.first.is_none() {
                p.first = Some(describe_report(&report));
            }
        }
        let steps = u64::from(p.lanes).saturating_mul(u64::from(p.inner)).saturating_mul(u64::from(p.dispatches));
        let ops = steps.saturating_mul(u64::from(p.alu)).saturating_mul(4 * FLOP_PER_ALU_STEP);
        // Bytes of loads requested (4 four-byte loads per lane per round); DRAM traffic is higher because memory is
        // fetched in sectors/cache lines of at least 32 bytes.
        let bytes = steps.saturating_mul(4 * 4);
        let int_ops = steps.saturating_mul(4 * INT_OPS_PER_STEP) as f64;
        let mut extra = Vec::new();
        if let Some(ns) = ns {
            extra.push(Metric { name: "gpu_ms".into(), unit: "ms".into(), value: ns / 1e6 });
        }
        extra.push(Metric { name: "dispatches".into(), unit: "count".into(), value: f64::from(p.dispatches) });
        extra.push(Metric { name: "int_ops".into(), unit: "IOP".into(), value: int_ops });
        Ok(IterationResult { ops, bytes, extra })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let Some(p) = self.state.as_mut() else { return VerifyOutcome::Pass };
        if p.pending_errors == 0 {
            return VerifyOutcome::Pass;
        }
        let errors = std::mem::take(&mut p.pending_errors);
        let first = p.first.take().unwrap_or_default();
        VerifyOutcome::Fail {
            errors,
            detail: format!("{errors} mismatching state words vs GPU-resident golden; {first}"),
        }
    }

    fn teardown(&mut self) {
        self.state = None;
    }

    fn describe(&self) -> Option<Value> {
        Some(chain::describe_gpu(self.state.as_ref()?.gpu.info()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    const T: Duration = Duration::from_secs(10);

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
    }

    /// CPU lowbias32, the same step as the shaders.
    fn lowbias32(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x
    }

    #[test]
    fn parse_defaults() {
        let p = parse(&json!({})).unwrap();
        assert_eq!(
            p,
            Params { lanes: 1_048_576, inner: 8, alu: 1536, vram_mib: 512, target_ms: 100, device: -1 }
        );
        let d = PowerFactory.descriptor();
        assert_eq!(parse(&d.default_params).unwrap(), p);
    }

    #[test]
    fn parse_rejects_bad_values() {
        for bad in [
            json!({ "vram_mib": 48 }),
            json!({ "vram_mib": 8 }),
            json!({ "vram_mib": 4096 }),
            json!({ "lanes": 16_500 }),
            json!({ "lanes": 256 }),
            json!({ "alu_steps": 0 }),
            json!({ "inner_iters": 65_537 }),
            json!({ "target_ms": 5 }),
            json!({ "device": 16 }),
        ] {
            assert_eq!(parse(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
        assert!(parse(&json!({ "lanes": 16_384, "vram_mib": 2048 })).is_ok());
    }

    #[test]
    fn shift_matches_buffer_size() {
        assert_eq!(shift_for(512), 5);
        assert_eq!(shift_for(16), 32 - 22);
        assert_eq!(shift_for(2048), 3);
        for mib in [16u32, 64, 512, 2048] {
            assert_eq!(1u64 << (32 - shift_for(mib)), u64::from(big_words(mib)));
        }
    }

    #[test]
    fn state_seed_layout() {
        let a = seed_state(7, 512);
        assert_eq!(a.len(), 512 * 8);
        assert_eq!(a, seed_state(7, 512));
        assert_ne!(a, seed_state(8, 512));
        assert_eq!(seed_state(0, 256).len(), 256 * 8);
        for lane in a.chunks(8) {
            for &w in &lane[..4] {
                let f = f32::from_bits(w);
                assert!((0.05..=0.95).contains(&f), "{f}");
            }
        }
    }

    fn small_params() -> Value {
        json!({ "lanes": 16_384, "vram_mib": 16, "inner_iters": 16, "target_ms": 10 })
    }

    fn prepared(w: &mut Power) -> &mut Prepared {
        w.state.as_mut().expect("prepared")
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn fault_injection_detected_on_gpu() {
        let c = ctx();
        let mut w = Power { state: None };
        w.prepare(&c, &small_params()).expect("prepare");
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);

        // Read the true golden back (there is no CPU copy).
        let p = prepared(&mut w);
        let n = p.lanes as usize * 8;
        p.gpu.transfer(&[], &[BufCopy { src: &p.golden, dst: &p.out }], T).unwrap();
        let mut truth = vec![0u32; n];
        p.gpu.read(&p.out, &mut truth).unwrap();
        let mut bad = truth.clone();
        bad[3] ^= 0x0040_0000;
        bad[100_000] ^= 1;
        p.set_golden(&bad).unwrap();

        w.run_iteration(&c).expect("iteration");
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 2, "{detail}");
                assert!(detail.contains("GPU-resident golden"), "{detail}");
            }
            VerifyOutcome::Pass => panic!("expected Fail"),
        }

        prepared(&mut w).set_golden(&truth).unwrap();
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn fill_covers_every_word() {
        let mut gpu = Gpu::open(None).unwrap();
        let words = big_words(16);
        let big = gpu.buffer(u64::from(words) * 4, BufKind::Device).unwrap();
        let kernel = gpu.kernel(FILL_SPIRV, 1, PUSH_BYTES).unwrap();
        let seed = 0xA5A5_1234;
        // 3 groups only: the grid-stride loop must cover everything.
        fill(&mut gpu, &kernel, &big, words, seed, 3, T).unwrap();
        let rb = gpu.buffer(u64::from(words) * 4, BufKind::Readback).unwrap();
        gpu.transfer(&[], &[BufCopy { src: &big, dst: &rb }], T).unwrap();
        let mut got = vec![0u32; words as usize];
        gpu.read(&rb, &mut got).unwrap();
        for (i, &g) in got.iter().enumerate() {
            assert_eq!(g, lowbias32(i as u32 ^ seed), "word {i}");
        }
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn vram_loads_reach_state() {
        let c = ctx();
        let mut w = Power { state: None };
        w.prepare(&c, &small_params()).expect("prepare");
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        let p = prepared(&mut w);
        p.gpu.transfer(&[&p.big], &[], T).unwrap();
        w.run_iteration(&c).expect("iteration");
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, .. } => assert!(errors > 0),
            VerifyOutcome::Pass => panic!("zeroing the VRAM buffer must change the state"),
        }
        w.teardown();
    }
}
