//! `gpu.vram`: a clean-room VRAM pattern test (Vulkan compute). Most of the free VRAM budget is filled with chunked
//! Device buffers; solid, checkerboard, walking-one, random and own-address patterns are written, each followed by its
//! inversion. One fused kernel checks every word against the analytically computed expected value of the previous
//! pattern and writes the next one in place, so a pass reads and writes all tested VRAM exactly once. Mismatches are
//! counted exactly on the GPU; only a small report (the `check.rs` layout) is read back. There is no golden copy: it
//! would halve the VRAM under test and would itself sit in the memory being tested.
//!
//! Pass sequence per test (a cycle is 10 passes): phase A checks the previous test's inverted pattern and writes the
//! test's pattern; phase B checks that pattern and writes its inversion. Only the very first pass of a run is
//! write-only; prepare runs a discarded warm-up submit (the first pass's write on chunk 0, rewritten by iteration 0)
//! so the one-off first-submit driver stall stays out of iteration 0. The final inverted pattern is checked by the
//! next test's phase A; the last pass of a run is not checked again. One iteration sweeps chunks of the current pass
//! until about `ITER_BUDGET` of wall time has passed, then resumes at the next chunk on the following iteration; the
//! pass (and the pattern state machine) advances only after its last chunk. No parity with OCCT, MemTestG80 or
//! memtest_vulkan is claimed.
use crate::DEVICE_TEXT;
use crate::chain::{self, param_i64, param_u64, xorshift64star};
use crate::check::{Report, parse_report, report_words};
use crate::vk::{BufCopy, BufKind, Buffer, Gpu, GpuInfo, Job, Kernel, Pass};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

pub(crate) const SPIRV: &[u8] = include_bytes!("../shaders/vram_pattern.spv");

const CHUNK_CAP_BYTES: u64 = 1 << 30;
const MIN_AUTO_MIB: u64 = 16;
const MAX_SIZE_MIB: u64 = 262_144;
const DEFAULT_PCT: u64 = 80;
const MAX_RECORDS: u32 = 256;
const LOCAL_SIZE: u32 = 256;
const PUSH_BYTES: u32 = 48;
const SUBMIT_TIMEOUT: Duration = Duration::from_secs(5);
/// Wall-time budget per iteration (contract: about 20-100 ms).
const ITER_BUDGET: Duration = Duration::from_millis(50);
/// Fallback xorshift state for seed 0 (same constant as the other GPU workloads).
const ZERO_SEED_STATE: u64 = 0xD1B5_4A32_D192_ED03;
const TEST_NAMES: [&str; 5] = ["solid", "checker", "walking", "random", "address"];

pub(crate) struct VramFactory;

impl WorkloadFactory for VramFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.vram".into(),
            version: "0.1.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU VRAM Stability".into(),
            description: "Pattern writes and checks to expose VRAM bit errors.".into(),
            stresses: vec!["VRAM stability".to_string(), "GPU memory controller".to_string(), "moderate GPU heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["test", "vram_pct", "size_mib", "device"],
                "properties": {
                    "test": {
                        "type": "string", "enum": ["cycle", "solid", "checker", "walking", "random", "address"],
                        "default": "cycle",
                        "description": "Test pattern",
                        "enumDescriptions": [
                            "Default. All five patterns in turn; the general check.",
                            "All zeros, then all ones. Finds bits stuck at 0 or 1.",
                            "Alternating bits. Finds neighbouring bits that disturb each other.",
                            "One set bit that moves each round. Finds faulty data lines; 32 rounds for all.",
                            "Fresh random data each round. Best for rare overclock or undervolt errors.",
                            "Each word holds its own index. Finds data landing in the wrong place."
                        ]
                    },
                    "vram_pct": {
                        "type": "integer", "minimum": 1, "maximum": 95, "default": DEFAULT_PCT,
                        "description": "Share of free VRAM to test, in percent; ignored if size_mib > 0"
                    },
                    "size_mib": {
                        "type": "integer", "minimum": 0, "maximum": MAX_SIZE_MIB, "default": 0,
                        "description": "VRAM to test, in MiB; 0 = use vram_pct"
                    },
                    "device": {
                        "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                        "description": DEVICE_TEXT
                    }
                }
            }),
            default_params: json!({ "test": "cycle", "vram_pct": DEFAULT_PCT, "size_mib": 0, "device": -1 }),
            ops_unit: "MiB".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Vram { state: None })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Test {
    Solid,
    Checker,
    Walking,
    Random,
    Address,
}

impl Test {
    const ALL: [Test; 5] = [Test::Solid, Test::Checker, Test::Walking, Test::Random, Test::Address];

    fn index(self) -> usize {
        Self::ALL.iter().position(|&t| t == self).unwrap_or(0)
    }

    /// Shader mode code (0..4).
    fn code(self) -> u32 {
        self.index() as u32
    }

    fn name(self) -> &'static str {
        TEST_NAMES[self.index()]
    }

    /// Cycle order: Solid, Checker, Walking, Random, Address, Solid, ...
    fn next(self) -> Test {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }
}

/// One pattern: shader mode, its parameter and an XOR mask (`!0` = the inverted pattern).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spec {
    mode: u32,
    param: u32,
    xor: u32,
}

fn inv(s: Spec) -> Spec {
    Spec { xor: !0, ..s }
}

/// The spec for chunk `chunk`: Random mixes the chunk index into its parameter so data never repeats across chunks.
/// Used for both the write and the check direction.
fn chunk_spec(s: Spec, chunk: usize) -> Spec {
    if s.mode == Test::Random.code() {
        Spec { param: s.param ^ (chunk as u32).wrapping_mul(0x9E37_79B9), ..s }
    } else {
        s
    }
}

/// The pattern a test writes in round `round` (the number of times that test has completed). Random draws its
/// parameter from `rng`, once per test start.
fn spec_for(test: Test, round: u32, rng: &mut u64) -> Spec {
    let (param, xor) = match test {
        Test::Solid => (0, 0),
        Test::Checker => (0x5555_5555, 0),
        Test::Walking => (round % 32, 0),
        Test::Random => ((xorshift64star(rng) >> 32) as u32, 0),
        Test::Address => (0, 0),
    };
    Spec { mode: test.code(), param, xor }
}

/// CPU mirror of `value()` in vram_pattern.hlsl; `gi` is the global word index (wrapping u32).
#[cfg(test)]
fn expected(s: Spec, gi: u32) -> u32 {
    let v = match s.mode {
        0 => s.param,
        1 => {
            if gi & 1 != 0 {
                !s.param
            } else {
                s.param
            }
        }
        2 => 1u32 << (s.param.wrapping_add(gi) & 31),
        3 => {
            let mut x = gi ^ s.param;
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb_352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846c_a68b);
            x ^ (x >> 16)
        }
        _ => gi,
    };
    v ^ s.xor
}

/// Sizes of the chunks covering `total_bytes`: full `cap_bytes` chunks, then a non-empty remainder.
fn chunk_plan(total_bytes: u64, cap_bytes: u64) -> Vec<u64> {
    let mut v = vec![cap_bytes; (total_bytes / cap_bytes) as usize];
    if !total_bytes.is_multiple_of(cap_bytes) {
        v.push(total_bytes % cap_bytes);
    }
    v
}

/// min(cap, maxStorageBufferRange, maxMemoryAllocationSize) rounded down to a MiB multiple.
fn chunk_cap(info: &GpuInfo, cap: u64) -> Result<u64, WlError> {
    let c = cap.min(u64::from(info.max_storage_buffer_range)).min(info.max_memory_allocation_size) & !((1 << 20) - 1);
    if c < 1 << 20 {
        return Err(WlError::new(
            ErrorKind::Unsupported,
            format!(
                "device limits leave no usable buffer size (maxStorageBufferRange {}, maxMemoryAllocationSize {})",
                info.max_storage_buffer_range, info.max_memory_allocation_size
            ),
        ));
    }
    Ok(c)
}

fn auto_mib(free_bytes: u64, pct: u64) -> Result<u64, WlError> {
    let mib = (free_bytes >> 20) * pct / 100;
    if mib < MIN_AUTO_MIB {
        return Err(WlError::new(
            ErrorKind::Resource,
            format!("only {} MiB of VRAM budget free", free_bytes >> 20),
        ));
    }
    Ok(mib)
}

fn resolve_mib(free: Option<u64>, size_mib: u64, vram_pct: u64) -> Result<u64, WlError> {
    let cfg = |m: String| WlError::new(ErrorKind::Config, m);
    match (size_mib, free) {
        (0, None) => Err(cfg("VRAM budget unknown (VK_EXT_memory_budget unsupported); set size_mib".into())),
        (0, Some(f)) => auto_mib(f, vram_pct),
        (s, Some(f)) if (s << 20) > f => {
            Err(cfg(format!("size_mib {s} exceeds the free VRAM budget of {} MiB", f >> 20)))
        }
        (s, _) => Ok(s),
    }
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    /// None = cycle through all tests.
    fixed: Option<Test>,
    vram_pct: u64,
    size_mib: u64,
    device: i64,
}

fn parse(params: &Value) -> Result<Params, WlError> {
    if !params.is_object() {
        return Err(WlError::new(ErrorKind::Config, "params must be a JSON object"));
    }
    let fixed = match params.get("test") {
        None => None,
        Some(Value::String(s)) if s == "cycle" => None,
        Some(Value::String(s)) => match Test::ALL.into_iter().find(|t| t.name() == s) {
            Some(t) => Some(t),
            None => {
                return Err(WlError::new(
                    ErrorKind::Config,
                    format!("unknown test {s:?}; allowed: cycle, {}", TEST_NAMES.join(", ")),
                ));
            }
        },
        Some(_) => {
            return Err(WlError::new(
                ErrorKind::Config,
                format!("test must be a string: cycle, {}", TEST_NAMES.join(", ")),
            ));
        }
    };
    let vram_pct = param_u64(params, "vram_pct", DEFAULT_PCT, 1, 95)?;
    let size_mib = param_u64(params, "size_mib", 0, 0, MAX_SIZE_MIB)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    Ok(Params { fixed, vram_pct, size_mib, device })
}

/// What a pass checks: the expectation, the test it belongs to and whether it is the inverted stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CheckPlan {
    test: Test,
    spec: Spec,
    stage: &'static str,
}

/// One full pass over all chunks: optional check of the old pattern, write of the new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PassPlan {
    /// The test whose phase this is.
    test: Test,
    phase_b: bool,
    check: Option<CheckPlan>,
    write: Spec,
}

/// The pattern state machine (pure host logic).
struct Machine {
    fixed: Option<Test>,
    cur: Test,
    cur_spec: Spec,
    phase_b: bool,
    prev: Option<(Test, Spec)>,
    /// Completed rounds per test (index = `Test::index`).
    rounds: [u32; 5],
    rng: u64,
}

impl Machine {
    fn new(fixed: Option<Test>, mut rng: u64) -> Machine {
        let cur = fixed.unwrap_or(Test::Solid);
        let cur_spec = spec_for(cur, 0, &mut rng);
        Machine { fixed, cur, cur_spec, phase_b: false, prev: None, rounds: [0; 5], rng }
    }

    fn plan(&self) -> PassPlan {
        if self.phase_b {
            PassPlan {
                test: self.cur,
                phase_b: true,
                check: Some(CheckPlan { test: self.cur, spec: self.cur_spec, stage: "pattern" }),
                write: inv(self.cur_spec),
            }
        } else {
            PassPlan {
                test: self.cur,
                phase_b: false,
                check: self.prev.map(|(t, s)| CheckPlan { test: t, spec: inv(s), stage: "inverted" }),
                write: self.cur_spec,
            }
        }
    }

    /// Moves to the next pass; after phase B also to the next test.
    fn advance(&mut self) {
        if !self.phase_b {
            self.phase_b = true;
            return;
        }
        self.prev = Some((self.cur, self.cur_spec));
        self.rounds[self.cur.index()] += 1;
        self.cur = self.fixed.unwrap_or(self.cur.next());
        self.cur_spec = spec_for(self.cur, self.rounds[self.cur.index()], &mut self.rng);
        self.phase_b = false;
    }
}

fn push_bytes(n: u32, stride: u32, base: u32, flags: u32, old: Spec, new: Spec) -> [u8; PUSH_BYTES as usize] {
    let words = [
        n, stride, base, MAX_RECORDS, flags, old.mode, old.param, old.xor, new.mode, new.param, new.xor, 0,
    ];
    let mut p = [0u8; PUSH_BYTES as usize];
    for (i, w) in words.iter().enumerate() {
        p[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    p
}

/// The lowest-offset recorded mismatch of a verify window.
#[derive(Clone, Debug)]
struct First {
    test: &'static str,
    stage: &'static str,
    offset: u64,
    expected: u32,
    got: u32,
}

/// Everything prepare creates. `gpu` is declared first so it drops (and idles the device) before the buffers.
struct Prepared {
    gpu: Gpu,
    kernel: Kernel,
    report: Buffer,
    readback: Buffer,
    chunks: Vec<Buffer>,
    /// Words per chunk.
    words: Vec<u32>,
    /// Global word offset of each chunk (u64; the shader push wraps it to u32 on purpose).
    bases: Vec<u64>,
    machine: Machine,
    /// Next chunk of the current pass.
    cursor: usize,
    budget: Duration,
    extra_base: Vec<Metric>,
    scratch: Vec<u32>,
    errors: u64,
    flipped_bits: u64,
    bit_mask: u32,
    recorded: u64,
    first: Option<First>,
}

fn metric(name: &str, unit: &str, value: f64) -> Metric {
    Metric { name: name.into(), unit: unit.into(), value }
}

impl Prepared {
    /// Discarded warm-up: the first submit of a run pays a one-off driver stall (~80 ms measured on an RTX 5080 with
    /// <1 ms of GPU time) that would otherwise land in iteration 0. It runs the first pass's write on chunk 0, which
    /// iteration 0 rewrites identically, so the pattern state machine, cursor and verify counters are untouched and
    /// the report is ignored.
    fn warm_up(&mut self) -> Result<(), WlError> {
        let plan = self.machine.plan();
        debug_assert!(plan.check.is_none(), "the first pass of a run is write-only");
        self.sweep_chunk(0, &plan)?;
        Ok(())
    }

    /// Runs the fused check/write kernel on chunk `c` for the pass `plan`; returns the stress GPU ns and the report.
    fn sweep_chunk(&mut self, c: usize, plan: &PassPlan) -> Result<(Option<f64>, Report), WlError> {
        let n = self.words[c];
        let groups_x = n.div_ceil(LOCAL_SIZE).min(self.gpu.info().max_group_count_x).clamp(1, 65_535);
        let stride = groups_x * LOCAL_SIZE;
        let zeros = Spec { mode: 0, param: 0, xor: 0 };
        let (flags, old) = match plan.check {
            Some(k) => (3, chunk_spec(k.spec, c)),
            None => (2, zeros),
        };
        let new = chunk_spec(plan.write, c);
        // The base word wraps above 2^32 words on purpose (the shader wraps `base + i` the same way).
        let push = push_bytes(n, stride, self.bases[c] as u32, flags, old, new);
        let bufs = [&self.chunks[c], &self.report];
        let outs = [BufCopy { src: &self.report, dst: &self.readback }];
        let zero = [&self.report];
        let job = Job {
            zero: &zero,
            copies_in: &[],
            stress: Pass {
                kernel: &self.kernel,
                buffers: &bufs,
                push: &push,
                groups_x,
                dispatches: 1,
                frame_times: false,
            },
            check: None,
            copies_out: &outs,
        };
        let ns = self.gpu.run(&job, SUBMIT_TIMEOUT)?;
        self.gpu.read(&self.readback, &mut self.scratch)?;
        let r = parse_report(&self.scratch, n, MAX_RECORDS)?;
        Ok((ns, r))
    }

    /// Folds one chunk's report into the verify window.
    fn absorb(&mut self, c: usize, check: &CheckPlan, r: &Report) {
        if r.count == 0 {
            return;
        }
        self.errors += u64::from(r.count);
        for m in &r.records {
            let x = m.got ^ m.expected;
            self.flipped_bits += u64::from(x.count_ones());
            self.bit_mask |= x;
            self.recorded += 1;
            let offset = (self.bases[c] + u64::from(m.index)) * 4;
            if self.first.as_ref().is_none_or(|f| offset < f.offset) {
                self.first = Some(First {
                    test: check.test.name(),
                    stage: check.stage,
                    offset,
                    expected: m.expected,
                    got: m.got,
                });
            }
        }
    }
}

struct Vram {
    state: Option<Prepared>,
}

impl Vram {
    fn prepare_with(
        &mut self,
        ctx: &WorkerCtx,
        params: &Value,
        cap_bytes: u64,
        budget: Duration,
    ) -> Result<(), WlError> {
        let Params { fixed, vram_pct, size_mib, device } = parse(params)?;
        let gpu = Gpu::open(u32::try_from(device).ok())?;
        let vb = gpu.vram_budget();
        let free = vb.map(|b| b.budget_bytes.saturating_sub(b.usage_bytes));
        let mib = resolve_mib(free, size_mib, vram_pct)?;
        let cap = chunk_cap(gpu.info(), cap_bytes)?;
        let plan = chunk_plan(mib << 20, cap);
        // Early returns before the warm-up are safe: they submit nothing, so no buffer can still be in use by the GPU.
        // An error in the warm-up drops `p` with `gpu` first (it idles the device or leaks per Gpu::drop), so no
        // buffer is destroyed while in use.
        let mut chunks: Vec<Buffer> = Vec::with_capacity(plan.len());
        for (k, &bytes) in plan.iter().enumerate() {
            match gpu.buffer(bytes, BufKind::Device) {
                Ok(b) => chunks.push(b),
                Err(e) => {
                    let got: u64 = plan[..k].iter().sum::<u64>() >> 20;
                    return Err(WlError::new(
                        ErrorKind::Resource,
                        format!(
                            "allocated {k} of {} VRAM chunks ({got} MiB) before: {e}; lower vram_pct or size_mib",
                            plan.len()
                        ),
                    ));
                }
            }
        }
        let kernel = gpu.kernel(SPIRV, 2, PUSH_BYTES)?;
        let report_bytes = u64::from(report_words(MAX_RECORDS)) * 4;
        let report = gpu.buffer(report_bytes, BufKind::Device)?;
        let readback = gpu.buffer(report_bytes, BufKind::Readback)?;
        let mut base = 0u64;
        let bases: Vec<u64> = plan
            .iter()
            .map(|b| {
                let at = base;
                base += b / 4;
                at
            })
            .collect();
        let words: Vec<u32> = plan.iter().map(|b| (b / 4) as u32).collect();
        let mut extra_base = vec![metric("tested_mib", "MiB", mib as f64), metric("chunks", "count", plan.len() as f64)];
        if let (Some(f), Some(b)) = (free, vb) {
            extra_base.push(metric("vram_free_mib", "MiB", (f >> 20) as f64));
            extra_base.push(metric("vram_heap_mib", "MiB", (b.heap_bytes >> 20) as f64));
        }
        let mut rng = if ctx.seed == 0 { ZERO_SEED_STATE } else { ctx.seed };
        xorshift64star(&mut rng);
        let mut p = Prepared {
            gpu,
            kernel,
            report,
            readback,
            chunks,
            words,
            bases,
            machine: Machine::new(fixed, rng),
            cursor: 0,
            budget,
            extra_base,
            scratch: vec![0; report_words(MAX_RECORDS) as usize],
            errors: 0,
            flipped_bits: 0,
            bit_mask: 0,
            recorded: 0,
            first: None,
        };
        p.warm_up()?;
        self.state = Some(p);
        Ok(())
    }
}

impl Workload for Vram {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        self.prepare_with(ctx, params, CHUNK_CAP_BYTES, ITER_BUDGET)
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let p = self.state.as_mut().ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let plan = p.machine.plan();
        let t0 = Instant::now();
        let last = p.chunks.len() - 1;
        let mut c = p.cursor;
        let mut swept = 0u32;
        let mut gpu_ns = Some(0.0f64);
        let mut bytes = 0u64;
        loop {
            let (ns, r) = p.sweep_chunk(c, &plan)?;
            gpu_ns = gpu_ns.zip(ns).map(|(a, b)| a + b);
            bytes += u64::from(p.words[c]) * 4 * (u64::from(plan.check.is_some()) + 1);
            if let Some(k) = &plan.check {
                p.absorb(c, k, &r);
            }
            swept += 1;
            if c == last || t0.elapsed() >= p.budget {
                break;
            }
            c += 1;
        }
        if c == last {
            p.cursor = 0;
            p.machine.advance();
        } else {
            p.cursor = c + 1;
        }
        let mut extra = vec![
            metric("pattern_test", "id", f64::from(plan.test.code())),
            metric("phase", "id", if plan.phase_b { 1.0 } else { 0.0 }),
            metric("chunks_swept", "count", f64::from(swept)),
        ];
        if let Some(ns) = gpu_ns {
            extra.push(metric("gpu_ms", "ms", ns / 1e6));
        }
        extra.extend(p.extra_base.iter().cloned());
        Ok(IterationResult { ops: bytes >> 20, bytes, extra })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let Some(p) = self.state.as_mut() else { return VerifyOutcome::Pass };
        if p.errors == 0 {
            return VerifyOutcome::Pass;
        }
        let errors = std::mem::take(&mut p.errors);
        let flipped_bits = std::mem::take(&mut p.flipped_bits);
        let bit_mask = std::mem::take(&mut p.bit_mask);
        let recorded = std::mem::take(&mut p.recorded);
        let detail = match p.first.take() {
            Some(f) => format!(
                "{errors} word error(s); {flipped_bits} flipped bit(s), bit mask {bit_mask:#010x} over {recorded} \
                 recorded; first recorded in {} {} check at VRAM offset {:#x}: expected {:#010x}, got {:#010x}",
                f.test, f.stage, f.offset, f.expected, f.got
            ),
            None => format!("{errors} word error(s); none recorded"),
        };
        VerifyOutcome::Fail { errors, detail }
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
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
    }

    fn info(max_storage: u32, max_alloc: u64) -> GpuInfo {
        GpuInfo {
            index: 0,
            pci: None,
            luid: None,
            name: "test".into(),
            vendor_id: 0,
            device_id: 0,
            driver_version: 0,
            api_version: 0,
            discrete: true,
            timestamp_period_ns: 1.0,
            timestamp_valid_bits: 64,
            max_storage_buffer_range: max_storage,
            max_group_count_x: 65_535,
            shader_float16: false,
            max_memory_allocation_size: max_alloc,
            memory_budget: true,
            graphics_queue: false,
            dynamic_rendering: false,
            max_image_dimension_2d: 16_384,
            max_framebuffer_width: 16_384,
            max_framebuffer_height: 16_384,
            ray_query: false,
            accel_scratch_align: 0,
            max_instance_count: 0,
            max_primitive_count: 0,
        }
    }

    #[test]
    fn test_option_hints_match_the_enum() {
        let schema = VramFactory.descriptor().params_schema;
        let test = &schema["properties"]["test"];
        let opts = test["enum"].as_array().unwrap();
        let hints = test["enumDescriptions"].as_array().unwrap();
        assert_eq!(hints.len(), opts.len());
        assert!(hints.iter().all(|h| h.as_str().is_some_and(|s| !s.is_empty())));
    }

    #[test]
    fn parse_defaults() {
        let p = parse(&json!({})).unwrap();
        assert_eq!(p, Params { fixed: None, vram_pct: 80, size_mib: 0, device: -1 });
        assert_eq!(parse(&VramFactory.descriptor().default_params).unwrap(), p);
        assert_eq!(parse(&json!({ "test": "walking" })).unwrap().fixed, Some(Test::Walking));
    }

    #[test]
    fn parse_rejects_bad_values() {
        for bad in [
            json!({ "vram_pct": 0 }),
            json!({ "vram_pct": 96 }),
            json!({ "size_mib": 262_145 }),
            json!({ "test": "foo" }),
            json!({ "test": 3 }),
            json!({ "device": 16 }),
            json!(5),
            json!([]),
        ] {
            assert_eq!(parse(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
        assert!(parse(&json!({ "vram_pct": 95, "size_mib": 262_144 })).is_ok());
    }

    #[test]
    fn expected_values() {
        let s = |mode, param, xor| Spec { mode, param, xor };
        assert_eq!(expected(s(0, 0, 0), 12_345), 0);
        assert_eq!(expected(s(0, 0, !0), 12_345), !0);
        assert_eq!(expected(s(1, 0x5555_5555, 0), 0), 0x5555_5555);
        assert_eq!(expected(s(1, 0x5555_5555, 0), 1), 0xAAAA_AAAA);
        assert_eq!(expected(s(1, 0x5555_5555, !0), 0), 0xAAAA_AAAA);
        assert_eq!(expected(s(2, 31, 0), 1), 1);
        assert_eq!(expected(s(2, 0, 0), 5), 32);
        assert_eq!(expected(s(4, 0, 0), 0xDEAD_BEEF), 0xDEAD_BEEF);
        assert_eq!(expected(s(4, 0, !0), 7), !7);
        // Random is lowbias32(gi ^ param); fill_hash.hlsl uses the same step.
        let lowbias32 = |mut x: u32| {
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb_352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846c_a68b);
            x ^ (x >> 16)
        };
        assert_eq!(expected(s(3, 0xABCD, 0), 99), lowbias32(99 ^ 0xABCD));
        // Walking inverse: exactly one zero bit.
        assert_eq!(expected(s(2, 3, !0), 4).count_zeros(), 1);
    }

    #[test]
    fn chunk_spec_only_changes_random() {
        let r = Spec { mode: 3, param: 0x1234, xor: 0 };
        assert_eq!(chunk_spec(r, 0), r);
        assert_ne!(chunk_spec(r, 1), r);
        assert_ne!(chunk_spec(r, 1), chunk_spec(r, 2));
        assert_eq!(chunk_spec(inv(r), 1).xor, !0);
        let s = Spec { mode: 1, param: 5, xor: 0 };
        assert_eq!(chunk_spec(s, 9), s);
    }

    #[test]
    fn chunk_plans() {
        assert_eq!(chunk_plan(5 * GIB / 2, GIB), [GIB, GIB, GIB / 2]);
        assert_eq!(chunk_plan(GIB, GIB), [GIB]);
        assert_eq!(chunk_plan(5 * MIB, 2 * MIB), [2 * MIB, 2 * MIB, MIB]);
    }

    #[test]
    fn auto_and_resolve_mib() {
        assert_eq!(auto_mib(10 * GIB, 80).unwrap(), 8192);
        assert_eq!(auto_mib(15 * MIB, 100).unwrap_err().kind, ErrorKind::Resource);
        assert_eq!(resolve_mib(None, 0, 80).unwrap_err().kind, ErrorKind::Config);
        assert_eq!(resolve_mib(Some(10 * GIB), 0, 80).unwrap(), 8192);
        assert_eq!(resolve_mib(Some(GIB), 2048, 80).unwrap_err().kind, ErrorKind::Config);
        assert_eq!(resolve_mib(None, 2048, 80).unwrap(), 2048);
        assert_eq!(resolve_mib(Some(4 * GIB), 2048, 80).unwrap(), 2048);
    }

    #[test]
    fn chunk_cap_takes_min_and_rounds_down() {
        assert_eq!(chunk_cap(&info(u32::MAX, u64::MAX), GIB).unwrap(), GIB);
        assert_eq!(chunk_cap(&info(512 * MIB as u32 + 12_345, u64::MAX), GIB).unwrap(), 512 * MIB);
        assert_eq!(chunk_cap(&info(u32::MAX, 300 * MIB + 7), GIB).unwrap(), 300 * MIB);
        assert_eq!(chunk_cap(&info(u32::MAX, u64::MAX), 5 * MIB + 3).unwrap(), 5 * MIB);
        assert_eq!(chunk_cap(&info(1000, u64::MAX), GIB).unwrap_err().kind, ErrorKind::Unsupported);
    }

    type Step = (Option<(u32, u32)>, (u32, u32));

    fn step_of(p: &PassPlan) -> Step {
        (p.check.map(|k| (k.spec.mode, k.spec.xor)), (p.write.mode, p.write.xor))
    }

    #[test]
    fn machine_cycle_sequence() {
        let mut m = Machine::new(None, 99);
        let n = !0u32;
        let want: [Step; 12] = [
            (None, (0, 0)),
            (Some((0, 0)), (0, n)),
            (Some((0, n)), (1, 0)),
            (Some((1, 0)), (1, n)),
            (Some((1, n)), (2, 0)),
            (Some((2, 0)), (2, n)),
            (Some((2, n)), (3, 0)),
            (Some((3, 0)), (3, n)),
            (Some((3, n)), (4, 0)),
            (Some((4, 0)), (4, n)),
            (Some((4, n)), (0, 0)),
            (Some((0, 0)), (0, n)),
        ];
        for (i, w) in want.iter().enumerate() {
            let p = m.plan();
            assert_eq!(step_of(&p), *w, "step {i}");
            assert_eq!(p.phase_b, i % 2 == 1, "step {i}");
            if let Some(k) = p.check {
                assert_eq!(k.stage, if i % 2 == 1 { "pattern" } else { "inverted" }, "step {i}");
            }
            m.advance();
        }
    }

    #[test]
    fn machine_fixed_random_redraws_and_walking_advances() {
        let mut m = Machine::new(Some(Test::Random), 7);
        let mut params = vec![m.cur_spec.param];
        for _ in 0..3 {
            m.advance();
            m.advance();
            params.push(m.cur_spec.param);
            assert_eq!(m.cur, Test::Random);
        }
        for w in params.windows(2) {
            assert_ne!(w[0], w[1]);
        }
        // The next test's phase A checks the inverse of the previous (not the new) random pattern.
        let mut m = Machine::new(Some(Test::Random), 7);
        let first = m.cur_spec;
        m.advance();
        m.advance();
        let k = m.plan().check.unwrap();
        assert_eq!(k.spec, inv(first));
        assert_ne!(k.spec.param, m.cur_spec.param);

        let mut m = Machine::new(Some(Test::Walking), 7);
        for round in 0..3u32 {
            assert_eq!(m.cur_spec.param, round);
            m.advance();
            m.advance();
        }
    }

    // ---- live tests (serial: --test-threads=1) ----

    fn prepared(w: &mut Vram) -> &mut Prepared {
        w.state.as_mut().expect("prepared")
    }

    fn start(test: &str, size_mib: u64, cap_mib: u64, budget: Duration) -> Vram {
        let mut w = Vram { state: None };
        let params = json!({ "test": test, "size_mib": size_mib });
        w.prepare_with(&ctx(), &params, cap_mib * MIB, budget).expect("prepare");
        w
    }

    fn metric_of(r: &IterationResult, name: &str) -> f64 {
        r.extra.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("metric {name}")).value
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn clean_cycle_passes() {
        let c = ctx();
        let mut w = start("cycle", 40, 16, Duration::MAX);
        assert_eq!(prepared(&mut w).chunks.len(), 3);
        // The warm-up left the state machine at the write-only first pass.
        assert_eq!(prepared(&mut w).cursor, 0);
        assert!(prepared(&mut w).machine.plan().check.is_none());
        for i in 0..12 {
            let r = w.run_iteration(&c).expect("iteration");
            assert!(r.ops > 0, "iteration {i}");
            assert_eq!(metric_of(&r, "chunks_swept"), 3.0);
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "iteration {i}");
        }
        w.teardown();
    }

    /// Copies chunk `c` back and compares every word with the CPU reference for `spec`.
    fn compare_chunk(p: &mut Prepared, c: usize, spec: Spec, what: &str) {
        let n = p.words[c] as usize;
        let rb = p.gpu.buffer(n as u64 * 4, BufKind::Readback).unwrap();
        p.gpu.transfer(&[], &[BufCopy { src: &p.chunks[c], dst: &rb }], T).unwrap();
        let mut got = vec![0u32; n];
        p.gpu.read(&rb, &mut got).unwrap();
        let cs = chunk_spec(spec, c);
        for (i, &g) in got.iter().enumerate() {
            let gi = (p.bases[c] as u32).wrapping_add(i as u32);
            assert_eq!(g, expected(cs, gi), "{what}: chunk {c} word {i}");
        }
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn kernel_matches_cpu_reference() {
        let c = ctx();
        for t in TEST_NAMES {
            let mut w = start(t, 8, 4, Duration::MAX);
            let spec = prepared(&mut w).machine.cur_spec;
            let chunks = prepared(&mut w).chunks.len();
            w.run_iteration(&c).expect("phase A");
            for ch in 0..chunks {
                compare_chunk(prepared(&mut w), ch, spec, &format!("{t} phase A"));
            }
            w.run_iteration(&c).expect("phase B");
            for ch in 0..chunks {
                compare_chunk(prepared(&mut w), ch, inv(spec), &format!("{t} phase B"));
            }
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{t}");
            w.teardown();
        }
    }

    /// Overwrites word 0 of chunk `ch` with `value` (4-byte Upload copy: the copy size is min(src, dst)).
    fn poke(p: &mut Prepared, ch: usize, value: u32) {
        let up = p.gpu.buffer(4, BufKind::Upload).unwrap();
        p.gpu.write(&up, &[value]).unwrap();
        p.gpu.transfer(&[], &[BufCopy { src: &up, dst: &p.chunks[ch] }], T).unwrap();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn injected_words_detected() {
        let c = ctx();
        let mut w = start("checker", 4, 1, Duration::MAX);
        w.run_iteration(&c).expect("phase A");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        let spec = prepared(&mut w).machine.cur_spec;
        for ch in [0usize, 2] {
            let p = prepared(&mut w);
            let base = p.bases[ch] as u32;
            poke(p, ch, expected(chunk_spec(spec, ch), base) ^ 0x10);
        }
        w.run_iteration(&c).expect("phase B");
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 2, "{detail}");
                assert!(detail.contains("offset 0x0"), "{detail}");
                assert!(detail.contains("bit mask 0x00000010"), "{detail}");
            }
            VerifyOutcome::Pass => panic!("expected Fail"),
        }
        w.run_iteration(&c).expect("next phase A");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn zeroed_chunk_detected() {
        let c = ctx();
        let mut w = start("checker", 4, 1, Duration::MAX);
        w.run_iteration(&c).expect("phase A");
        let p = prepared(&mut w);
        p.gpu.transfer(&[&p.chunks[1]], &[], T).unwrap();
        w.run_iteration(&c).expect("phase B");
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => assert_eq!(errors, 262_144, "{detail}"),
            VerifyOutcome::Pass => panic!("expected Fail"),
        }
        w.teardown();

        // Negative control: the solid pattern is all zeros, so zeroing changes nothing.
        let mut w = start("solid", 4, 1, Duration::MAX);
        w.run_iteration(&c).expect("phase A");
        let p = prepared(&mut w);
        p.gpu.transfer(&[&p.chunks[1]], &[], T).unwrap();
        w.run_iteration(&c).expect("phase B");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn cursor_one_chunk_per_iteration() {
        let c = ctx();
        let mut w = start("cycle", 4, 1, Duration::ZERO);
        let mut phases = Vec::new();
        for i in 0..40 {
            let r = w.run_iteration(&c).expect("iteration");
            assert_eq!(metric_of(&r, "chunks_swept"), 1.0, "iteration {i}");
            phases.push(metric_of(&r, "phase"));
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "iteration {i}");
        }
        for i in 1..phases.len() {
            assert_eq!(phases[i] != phases[i - 1], i % 4 == 0, "iteration {i}: {phases:?}");
        }
        w.teardown();
    }
}
