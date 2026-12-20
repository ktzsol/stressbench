//! `gpu.bandwidth`: VRAM bandwidth (Vulkan compute). One large Device buffer (up to 1 GiB, at most half of the free
//! VRAM budget) is streamed in place: every pass reads and writes each 16-byte element once (`data[i] += STEP` per
//! 32-bit component), so the MiB/s rate is set by the VRAM, not by the shader. Word `w` (`4 * element + component`)
//! starts as `w * MUL + seed` and holds `w * MUL + seed + passes_done * STEP` after `passes_done` passes (wrapping
//! u32), so a closed-form check needs no golden copy. One iteration is a single submit: `passes` stream dispatches
//! (about `TARGET_SUBMIT_MS` of GPU time, calibrated in prepare), then one untimed check pass that reads the set once
//! more, counts every wrong word exactly on the GPU, records the first `MAX_RECORDS` of them and rewrites a wrong word
//! with its expected value (heal), so one bad word is counted once. Only the small report is read back. `gpu.vram`
//! remains the stability test; this one measures speed and flags instability as a side effect.
//!
//! Sizing: at most half of the free VRAM and at most 1 GiB, so the desktop keeps its VRAM; 256 MiB is still several
//! times the largest GPU cache. `Unsupported` = the hardware can never run it (a benchmark skips the part), `Resource`
//! = not now (close programs that use the GPU).
use crate::DEVICE_TEXT;
use crate::chain::{self, param_i64, param_u64, xorshift64star};
use crate::check::{Report, parse_report, report_words};
use crate::vk::{BufCopy, BufKind, Buffer, Gpu, Job, Kernel, Pass};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

pub(crate) const STREAM_SPIRV: &[u8] = include_bytes!("../shaders/bandwidth_stream.spv");
pub(crate) const CHECK_SPIRV: &[u8] = include_bytes!("../shaders/bandwidth_check.spv");

/// Working-set sizes the automatic mode tries, largest first.
const AUTO_SIZES_MIB: [u64; 3] = [1024, 512, 256];
const MIN_SET_MIB: u64 = 256;
const MAX_SIZE_MIB: u64 = 2048;
/// GPU time one iteration's stream dispatches should take (contract: about 20-100 ms per iteration).
const TARGET_SUBMIT_MS: f64 = 100.0;
const MAX_PASSES: u32 = 4096;
const MAX_RECORDS: u32 = 256;
const LOCAL_SIZE: u32 = 256;
/// Upper bound of the thread groups per dispatch (the grid-stride loop covers the rest); measured, see the tuning test.
const GROUPS_CAP: u32 = 65_535;
/// Added to every word per pass.
const STEP: u32 = 0x6D2B_79F5;
/// Per-word multiplier of the value model (the shader has its own copy; the CPU mirror is test-only).
#[cfg(test)]
const MUL: u32 = 0x9E37_79B1;
const SUBMIT_TIMEOUT: Duration = Duration::from_secs(10);
const STREAM_PUSH_BYTES: u32 = 16;
const CHECK_PUSH_BYTES: u32 = 32;
/// Check-kernel flag bits.
const FLAG_CHECK: u32 = 1;
const FLAG_FILL: u32 = 2;
/// Fallback xorshift state for seed 0 (same constant as the other GPU workloads).
const ZERO_SEED_STATE: u64 = 0xD1B5_4A32_D192_ED03;

pub(crate) struct BandwidthFactory;

impl WorkloadFactory for BandwidthFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.bandwidth".into(),
            version: "0.1.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU VRAM Bandwidth".into(),
            description: "Streams a large block of VRAM in place to measure memory bandwidth.".into(),
            stresses: vec!["VRAM bandwidth".to_string(), "GPU memory controller".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["size_mib", "device"],
                "properties": {
                    "size_mib": {
                        "type": "integer", "minimum": 0, "maximum": MAX_SIZE_MIB, "default": 0,
                        "description": "Working set in MiB; 0 = automatic (up to 1024, at most half of the free VRAM)"
                    },
                    "device": {
                        "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                        "description": DEVICE_TEXT
                    }
                }
            }),
            default_params: json!({ "size_mib": 0, "device": -1 }),
            ops_unit: "MiB".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Bandwidth { state: None })
    }
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    size_mib: u64,
    device: i64,
}

fn parse(params: &Value) -> Result<Params, WlError> {
    let Some(obj) = params.as_object() else {
        return Err(WlError::new(ErrorKind::Config, "params must be a JSON object"));
    };
    if let Some(k) = obj.keys().find(|k| !matches!(k.as_str(), "size_mib" | "device")) {
        return Err(WlError::new(ErrorKind::Config, format!("unknown parameter {k:?}; allowed: size_mib, device")));
    }
    let size_mib = param_u64(params, "size_mib", 0, 0, MAX_SIZE_MIB)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    Ok(Params { size_mib, device })
}

/// The value of word `w` (`4 * element + component`) after `passes_done` passes; wrapping u32 on purpose, mirrored in
/// bandwidth_check.hlsl (`w * MUL + (seed + offset)` with `offset = passes_done * STEP`).
#[cfg(test)]
fn expected_word(seed: u32, passes_done: u32, w: u32) -> u32 {
    w.wrapping_mul(MUL).wrapping_add(seed).wrapping_add(passes_done.wrapping_mul(STEP))
}

/// Working-set sizes (MiB) to try, in order. `free_bytes` / `heap_bytes` are None without VK_EXT_memory_budget;
/// `limit_bytes` = min(maxStorageBufferRange, maxMemoryAllocationSize).
///
/// Automatic mode takes at most half of the free budget and at most 1 GiB, so the desktop keeps its VRAM; 256 MiB is
/// still several times the largest GPU cache. `Unsupported` = the hardware can never run it (a benchmark skips the
/// part), `Resource` = not now.
fn set_candidates(
    free_bytes: Option<u64>,
    heap_bytes: Option<u64>,
    limit_bytes: u64,
    size_mib: u64,
) -> Result<Vec<u64>, WlError> {
    let err = |kind, m: String| Err(WlError::new(kind, m));
    if size_mib > 0 {
        let bytes = size_mib << 20;
        if bytes > limit_bytes {
            return err(
                ErrorKind::Config,
                format!(
                    "size_mib {size_mib} exceeds the largest buffer this GPU allows ({} MiB)",
                    limit_bytes >> 20
                ),
            );
        }
        if let Some(f) = free_bytes
            && bytes > f
        {
            return err(
                ErrorKind::Config,
                format!("size_mib {size_mib} exceeds the free VRAM budget of {} MiB", f >> 20),
            );
        }
        return Ok(vec![size_mib]);
    }
    if limit_bytes < MIN_SET_MIB << 20 {
        return err(
            ErrorKind::Unsupported,
            format!(
                "device limits allow no 256 MiB buffer (maxStorageBufferRange / maxMemoryAllocationSize {} MiB)",
                limit_bytes >> 20
            ),
        );
    }
    if let Some(h) = heap_bytes
        && h / 2 < MIN_SET_MIB << 20
    {
        return err(
            ErrorKind::Unsupported,
            format!("VRAM bandwidth needs a GPU with at least 512 MiB of VRAM; this one has {} MiB", h >> 20),
        );
    }
    let Some(free) = free_bytes else { return Ok(vec![MIN_SET_MIB]) };
    let allowed = (free / 2).min(limit_bytes);
    let v: Vec<u64> = AUTO_SIZES_MIB.into_iter().filter(|s| s << 20 <= allowed).collect();
    if v.is_empty() {
        return err(
            ErrorKind::Resource,
            format!(
                "only {} MiB of VRAM free; VRAM bandwidth needs 512 MiB free (close programs that use the GPU)",
                free >> 20
            ),
        );
    }
    Ok(v)
}

/// Stream dispatches per submit for a measured single-dispatch time of `ms`.
fn passes_for(ms: f64) -> u32 {
    (TARGET_SUBMIT_MS / ms.max(1e-6)).round().clamp(1.0, f64::from(MAX_PASSES)) as u32
}

/// `words` as little-endian bytes; `B` must be `4 * words.len()` (checked by the fixed-size callers' tests).
fn push_words<const B: usize>(words: &[u32]) -> [u8; B] {
    let mut p = [0u8; B];
    for (i, w) in words.iter().enumerate() {
        p[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    p
}

/// Push constants of the stream kernel (`struct P` in bandwidth_stream.hlsl): n, stride, add, pad.
fn stream_push(n: u32, stride: u32, add: u32) -> [u8; STREAM_PUSH_BYTES as usize] {
    push_words(&[n, stride, add, 0])
}

/// Push constants of the check kernel (`struct P` in bandwidth_check.hlsl).
fn check_push(n: u32, stride: u32, offset: u32, seed: u32, flags: u32) -> [u8; CHECK_PUSH_BYTES as usize] {
    push_words(&[n, stride, offset, seed, MAX_RECORDS, flags, 0, 0])
}

fn metric(name: &str, unit: &str, value: f64) -> Metric {
    Metric { name: name.into(), unit: unit.into(), value }
}

/// The lowest-offset recorded mismatch of a verify window.
#[derive(Clone, Debug)]
struct First {
    offset: u64,
    expected: u32,
    got: u32,
}

/// Everything prepare creates. `gpu` is declared first so it drops (and idles the device) before the buffers.
struct Prepared {
    gpu: Gpu,
    stream: Kernel,
    check: Kernel,
    data: Buffer,
    report: Buffer,
    readback: Buffer,
    set_bytes: u64,
    /// Elements (uint4) in the set.
    n: u32,
    groups_x: u32,
    stride: u32,
    seed: u32,
    /// Stream dispatches per iteration (fixed by the calibration in prepare).
    passes: u32,
    /// Stream passes applied to the data so far (wrapping, like the value model).
    passes_done: u32,
    extra_base: Vec<Metric>,
    scratch: Vec<u32>,
    errors: u64,
    flipped_bits: u64,
    bit_mask: u32,
    recorded: u64,
    first: Option<First>,
}

impl Prepared {
    /// Writes the initial pattern (`expected_word(seed, 0, w)`) with the check kernel's fill mode. The first submit of a
    /// run pays a one-off driver stall; it lands here, not in iteration 0.
    fn fill(&mut self) -> Result<(), WlError> {
        let push = check_push(self.n, self.stride, 0, self.seed, FLAG_FILL);
        let bufs = [&self.data, &self.report];
        let zero = [&self.report];
        let job = Job {
            zero: &zero,
            copies_in: &[],
            stress: Pass {
                kernel: &self.check,
                buffers: &bufs,
                push: &push,
                groups_x: self.groups_x,
                dispatches: 1,
                frame_times: false,
            },
            check: None,
            copies_out: &[],
        };
        self.gpu.run(&job, SUBMIT_TIMEOUT)?;
        Ok(())
    }

    /// Times two single-pass stream submits (GPU time when timestamps work, else wall time), keeps the smaller and
    /// derives `passes`. Both passes change the data, so `passes_done` advances by 2. No refusal for a slow GPU
    /// (passes = 1 then); SUBMIT_TIMEOUT covers a hang.
    fn calibrate(&mut self) -> Result<(), WlError> {
        let push = stream_push(self.n, self.stride, STEP);
        let bufs = [&self.data];
        let mut best = f64::INFINITY;
        for _ in 0..2 {
            let job = Job {
                zero: &[],
                copies_in: &[],
                stress: Pass {
                    kernel: &self.stream,
                    buffers: &bufs,
                    push: &push,
                    groups_x: self.groups_x,
                    dispatches: 1,
                    frame_times: false,
                },
                check: None,
                copies_out: &[],
            };
            let t = Instant::now();
            let ns = self.gpu.run(&job, SUBMIT_TIMEOUT)?;
            let ms = ns.map_or_else(|| t.elapsed().as_secs_f64() * 1e3, |n| n / 1e6);
            best = best.min(ms);
            self.passes_done = self.passes_done.wrapping_add(1);
        }
        self.passes = passes_for(best);
        Ok(())
    }

    /// Folds one report into the verify window. Word index `w` is at byte offset `w * 4` of the working set.
    fn absorb(&mut self, r: &Report) {
        if r.count == 0 {
            return;
        }
        self.errors += u64::from(r.count);
        for m in &r.records {
            let x = m.got ^ m.expected;
            self.flipped_bits += u64::from(x.count_ones());
            self.bit_mask |= x;
            self.recorded += 1;
            let offset = u64::from(m.index) * 4;
            if self.first.as_ref().is_none_or(|f| offset < f.offset) {
                self.first = Some(First { offset, expected: m.expected, got: m.got });
            }
        }
    }
}

struct Bandwidth {
    state: Option<Prepared>,
}

impl Bandwidth {
    /// `groups_cap` is `GROUPS_CAP` in production; the tuning test passes others.
    fn prepare_with(&mut self, ctx: &WorkerCtx, params: &Value, groups_cap: u32) -> Result<(), WlError> {
        let Params { size_mib, device } = parse(params)?;
        let gpu = Gpu::open(u32::try_from(device).ok())?;
        let vb = gpu.vram_budget();
        let free = vb.map(|b| b.budget_bytes.saturating_sub(b.usage_bytes));
        let heap = vb.map(|b| b.heap_bytes);
        let info = gpu.info();
        let limit = u64::from(info.max_storage_buffer_range).min(info.max_memory_allocation_size);
        let candidates = set_candidates(free, heap, limit, size_mib)?;
        // A failed `Gpu::buffer` releases what it created (the half-built Buffer drops) and never poisons the Gpu, so
        // the next, smaller candidate can be tried on the same device.
        let mut last = None;
        let mut got = None;
        for &mib in &candidates {
            match gpu.buffer(mib << 20, BufKind::Device) {
                Ok(b) => {
                    got = Some((mib, b));
                    break;
                }
                Err(e) => last = Some((mib, e)),
            }
        }
        let Some((mib, data)) = got else {
            let (mib, e) = last.ok_or_else(|| WlError::new(ErrorKind::Internal, "no working-set candidate"))?;
            return Err(WlError::new(
                ErrorKind::Resource,
                format!("could not allocate a {mib} MiB VRAM working set: {e}"),
            ));
        };
        let set_bytes = mib << 20;
        let stream = gpu.kernel(STREAM_SPIRV, 1, STREAM_PUSH_BYTES)?;
        let check = gpu.kernel(CHECK_SPIRV, 2, CHECK_PUSH_BYTES)?;
        let report_bytes = u64::from(report_words(MAX_RECORDS)) * 4;
        let report = gpu.buffer(report_bytes, BufKind::Device)?;
        let readback = gpu.buffer(report_bytes, BufKind::Readback)?;
        let n = u32::try_from(set_bytes / 16)
            .map_err(|_| WlError::new(ErrorKind::Internal, format!("working set of {mib} MiB has too many elements")))?;
        let groups_x = n.div_ceil(LOCAL_SIZE).min(gpu.info().max_group_count_x).clamp(1, groups_cap.max(1));
        let stride = groups_x * LOCAL_SIZE;
        let mut rng = if ctx.seed == 0 { ZERO_SEED_STATE } else { ctx.seed };
        let seed = (xorshift64star(&mut rng) >> 32) as u32;
        let mut extra_base = vec![metric("set_mib", "MiB", mib as f64)];
        if let (Some(f), Some(h)) = (free, heap) {
            extra_base.push(metric("vram_free_mib", "MiB", (f >> 20) as f64));
            extra_base.push(metric("vram_heap_mib", "MiB", (h >> 20) as f64));
        }
        // Early returns before this point are safe: they submit nothing, so no buffer can still be in use by the GPU.
        // From here on an error drops `p` with `gpu` first (it idles the device or leaks per Gpu::drop), so no buffer
        // is destroyed while in use.
        let mut p = Prepared {
            gpu,
            stream,
            check,
            data,
            report,
            readback,
            set_bytes,
            n,
            groups_x,
            stride,
            seed,
            passes: 1,
            passes_done: 0,
            extra_base,
            scratch: vec![0; report_words(MAX_RECORDS) as usize],
            errors: 0,
            flipped_bits: 0,
            bit_mask: 0,
            recorded: 0,
            first: None,
        };
        p.fill()?;
        p.calibrate()?;
        self.state = Some(p);
        Ok(())
    }
}

impl Workload for Bandwidth {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        self.prepare_with(ctx, params, GROUPS_CAP)
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let p = self.state.as_mut().ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let passes = p.passes;
        let stream_pc = stream_push(p.n, p.stride, STEP);
        let offset = p.passes_done.wrapping_add(passes).wrapping_mul(STEP);
        let check_pc = check_push(p.n, p.stride, offset, p.seed, FLAG_CHECK);
        let stream_bufs = [&p.data];
        let check_bufs = [&p.data, &p.report];
        let zero = [&p.report];
        let outs = [BufCopy { src: &p.report, dst: &p.readback }];
        let job = Job {
            zero: &zero,
            copies_in: &[],
            stress: Pass {
                kernel: &p.stream,
                buffers: &stream_bufs,
                push: &stream_pc,
                groups_x: p.groups_x,
                dispatches: passes,
                frame_times: false,
            },
            check: Some(Pass {
                kernel: &p.check,
                buffers: &check_bufs,
                push: &check_pc,
                groups_x: p.groups_x,
                dispatches: 1,
                frame_times: false,
            }),
            copies_out: &outs,
        };
        // Nothing is counted for a submit that failed.
        let ns = p.gpu.run(&job, SUBMIT_TIMEOUT)?;
        p.passes_done = p.passes_done.wrapping_add(passes);
        p.gpu.read(&p.readback, &mut p.scratch)?;
        let r = parse_report(&p.scratch, 4 * p.n, MAX_RECORDS)?;
        p.absorb(&r);
        // Each stream pass reads and writes the set once; the check pass reads it once more.
        let bytes = p.set_bytes * (2 * u64::from(passes) + 1);
        let mut extra = Vec::new();
        if let Some(ns) = ns {
            extra.push(metric("gpu_ms", "ms", ns / 1e6));
        }
        extra.push(metric("passes", "count", f64::from(passes)));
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
                 recorded; first recorded at VRAM offset {:#x}: expected {:#010x}, got {:#010x}",
                f.offset, f.expected, f.got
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
    /// A limit no test GPU case reaches (maxStorageBufferRange of a typical desktop GPU is 4 GiB - 1).
    const BIG: u64 = 4 * GIB;

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
    }

    fn kind<T: std::fmt::Debug>(r: Result<T, WlError>) -> ErrorKind {
        r.expect_err("expected an error").kind
    }

    #[test]
    fn candidates_automatic() {
        // Plenty of room: every size, largest first.
        assert_eq!(set_candidates(Some(16 * GIB), Some(16 * GIB), BIG, 0).unwrap(), [1024, 512, 256]);
        // At most half of the free budget: 1.5 GiB free allows 768 MiB.
        assert_eq!(set_candidates(Some(3 * GIB / 2), Some(8 * GIB), BIG, 0).unwrap(), [512, 256]);
        assert_eq!(set_candidates(Some(600 * MIB), Some(8 * GIB), BIG, 0).unwrap(), [256]);
        // 400 MiB free: not now.
        assert_eq!(kind(set_candidates(Some(400 * MIB), Some(8 * GIB), BIG, 0)), ErrorKind::Resource);
        // The card itself is too small: never.
        assert_eq!(kind(set_candidates(Some(200 * MIB), Some(256 * MIB), BIG, 0)), ErrorKind::Unsupported);
        assert_eq!(kind(set_candidates(None, Some(256 * MIB), BIG, 0)), ErrorKind::Unsupported);
        // Buffer limits: below 256 MiB never; 512 MiB caps the sizes.
        assert_eq!(kind(set_candidates(Some(16 * GIB), Some(16 * GIB), 128 * MIB, 0)), ErrorKind::Unsupported);
        assert_eq!(set_candidates(Some(16 * GIB), Some(16 * GIB), 512 * MIB, 0).unwrap(), [512, 256]);
        // No VK_EXT_memory_budget: the smallest set.
        assert_eq!(set_candidates(None, None, BIG, 0).unwrap(), [256]);
        // The Unsupported text names the heap; the Resource text says what to do.
        let e = set_candidates(None, Some(256 * MIB), BIG, 0).unwrap_err();
        assert!(e.message.contains("256 MiB"), "{e}");
        let e = set_candidates(Some(400 * MIB), Some(8 * GIB), BIG, 0).unwrap_err();
        assert!(e.message.contains("only 400 MiB of VRAM free"), "{e}");
    }

    #[test]
    fn candidates_explicit() {
        assert_eq!(set_candidates(Some(16 * GIB), Some(16 * GIB), BIG, 64).unwrap(), [64]);
        assert_eq!(set_candidates(None, None, BIG, 64).unwrap(), [64]);
        // An explicit size is honoured even on a small card, as long as it fits.
        assert_eq!(set_candidates(Some(100 * MIB), Some(256 * MIB), BIG, 64).unwrap(), [64]);
        let e = set_candidates(Some(GIB), Some(8 * GIB), BIG, 2048).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Config);
        assert_eq!(e.message, "size_mib 2048 exceeds the free VRAM budget of 1024 MiB");
        let e = set_candidates(Some(16 * GIB), Some(16 * GIB), 512 * MIB, 1024).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Config);
        assert_eq!(e.message, "size_mib 1024 exceeds the largest buffer this GPU allows (512 MiB)");
        // The limit is checked first.
        assert_eq!(kind(set_candidates(Some(100 * MIB), None, 50 * MIB, 64)), ErrorKind::Config);
    }

    #[test]
    fn passes_follow_the_target() {
        assert_eq!(passes_for(1.0), 100);
        assert_eq!(passes_for(0.25), 400);
        assert_eq!(passes_for(100.0), 1);
        assert_eq!(passes_for(5000.0), 1);
        assert_eq!(passes_for(0.0), MAX_PASSES);
        assert_eq!(passes_for(1e-9), MAX_PASSES);
    }

    #[test]
    fn parse_defaults_and_ranges() {
        let p = parse(&json!({})).unwrap();
        assert_eq!(p, Params { size_mib: 0, device: -1 });
        let d = BandwidthFactory.descriptor();
        assert_eq!(parse(&d.default_params).unwrap(), p);
        assert_eq!(parse(&json!({ "size_mib": 2048, "device": 15 })).unwrap(), Params { size_mib: 2048, device: 15 });
        assert_eq!(parse(&json!({ "device": -1, "size_mib": 0 })).unwrap(), p);
        for bad in [
            json!({ "size_mib": 2049 }),
            json!({ "size_mib": -1 }),
            json!({ "size_mib": "big" }),
            json!({ "device": 16 }),
            json!({ "device": -2 }),
            json!({ "device": 0.5 }),
            json!({ "threads": 4 }),
            json!({ "size_mib": 16, "vram_pct": 80 }),
            json!(5),
            json!([]),
        ] {
            assert_eq!(kind(parse(&bad)), ErrorKind::Config, "{bad}");
        }
    }

    #[test]
    fn descriptor_matches_its_schema() {
        let d = BandwidthFactory.descriptor();
        assert_eq!((d.id.as_str(), d.version.as_str(), d.ops_unit.as_str()), ("gpu.bandwidth", "0.1.0", "MiB"));
        assert_eq!(d.name, "GPU VRAM Bandwidth");
        assert_eq!(d.stresses, ["VRAM bandwidth", "GPU memory controller"]);
        assert_eq!(d.params_schema["x-order"], json!(["size_mib", "device"]));
        assert_eq!(d.default_params, json!({ "size_mib": 0, "device": -1 }));
        let props = &d.params_schema["properties"];
        assert_eq!(props["size_mib"]["maximum"], 2048);
        assert_eq!(props["size_mib"]["default"], 0);
        assert_eq!(props["device"]["description"], DEVICE_TEXT);
        let v = jsonschema::validator_for(&d.params_schema).expect("schema");
        assert!(v.is_valid(&d.default_params));
        assert!(v.is_valid(&json!({ "size_mib": 2048 })));
        assert!(!v.is_valid(&json!({ "size_mib": 2049 })));
        assert!(!v.is_valid(&json!({ "device": 16 })));
        // Unknown keys: the schema rejects them, and so does parse (see parse_defaults_and_ranges).
        assert!(!v.is_valid(&json!({ "threads": 4 })));
        // prepare rejects a bad param before touching a GPU.
        let mut w = BandwidthFactory.create();
        assert_eq!(kind(w.prepare(&ctx(), &json!({ "size_mib": 4096 }))), ErrorKind::Config);
    }

    #[test]
    fn push_layouts() {
        let words = |p: &[u8]| -> Vec<u32> { p.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        let s = stream_push(1, 2, 3);
        assert_eq!(s.len(), STREAM_PUSH_BYTES as usize);
        assert_eq!(words(&s), [1, 2, 3, 0]);
        let c = check_push(1, 2, 3, 4, FLAG_FILL);
        assert_eq!(c.len(), CHECK_PUSH_BYTES as usize);
        assert_eq!(words(&c), [1, 2, 3, 4, 256, 2, 0, 0]);
        assert_eq!(words(&check_push(9, 8, 7, 6, FLAG_CHECK))[5], 1);
        // Little endian, no padding between fields.
        assert_eq!(&stream_push(0x0102_0304, 0, 0)[..4], [4, 3, 2, 1]);
    }

    #[test]
    fn expected_word_wraps_like_the_shader() {
        assert_eq!(expected_word(0, 0, 0), 0);
        assert_eq!(expected_word(7, 0, 0), 7);
        assert_eq!(expected_word(0, 0, 1), MUL);
        assert_eq!(expected_word(0, 1, 0), STEP);
        // Wrapping at the top of u32.
        assert_eq!(expected_word(u32::MAX, 1, 0), STEP - 1);
        assert_eq!(expected_word(0, 2, 0), 2 * STEP);
        // 2^32 passes wrap to none, and `passes * STEP` wraps (the host mirrors the shader's u32 arithmetic).
        assert_eq!(expected_word(5, 0, 9), expected_word(5, u32::MAX, 9).wrapping_add(STEP));
        let big_w = (1u32 << 29) - 1;
        let want = (u64::from(big_w) * u64::from(MUL) + 3 + 12_345 * u64::from(STEP)) as u32;
        assert_eq!(expected_word(3, 12_345, big_w), want);
        // One stream pass adds STEP to every word.
        for w in [0, 1, 77, big_w] {
            assert_eq!(expected_word(9, 5, w), expected_word(9, 4, w).wrapping_add(STEP));
        }
    }

    // ---- live tests (serial: --test-threads=1) ----

    fn start(size_mib: u64, groups_cap: u32) -> Bandwidth {
        let mut w = Bandwidth { state: None };
        w.prepare_with(&ctx(), &json!({ "size_mib": size_mib }), groups_cap).expect("prepare");
        w
    }

    fn prepared(w: &mut Bandwidth) -> &mut Prepared {
        w.state.as_mut().expect("prepared")
    }

    fn metric_of(r: &IterationResult, name: &str) -> f64 {
        r.extra.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("metric {name}")).value
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn clean_run_passes() {
        let c = ctx();
        let mut w = Bandwidth { state: None };
        w.prepare(&c, &BandwidthFactory.descriptor().default_params).expect("prepare");
        let (set_bytes, passes) = (prepared(&mut w).set_bytes, prepared(&mut w).passes);
        println!("set {} MiB, passes {passes}", set_bytes >> 20);
        for i in 0..5 {
            let r = w.run_iteration(&c).expect("iteration");
            assert!(r.ops > 0, "iteration {i}");
            assert_eq!(r.bytes, set_bytes * (2 * u64::from(passes) + 1), "iteration {i}");
            assert_eq!(metric_of(&r, "passes"), f64::from(passes), "iteration {i}");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "iteration {i}");
        }
        assert!(w.describe().is_some());
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn kernel_matches_cpu_reference() {
        let c = ctx();
        let mut w = start(1, GROUPS_CAP);
        for _ in 0..3 {
            w.run_iteration(&c).expect("iteration");
        }
        let p = prepared(&mut w);
        let words = (p.set_bytes / 4) as usize;
        let rb = p.gpu.buffer(p.set_bytes, BufKind::Readback).unwrap();
        p.gpu.transfer(&[], &[BufCopy { src: &p.data, dst: &rb }], T).unwrap();
        let mut got = vec![0u32; words];
        p.gpu.read(&rb, &mut got).unwrap();
        for (i, &g) in got.iter().enumerate() {
            assert_eq!(g, expected_word(p.seed, p.passes_done, i as u32), "word {i} after {} passes", p.passes_done);
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    /// Overwrites words 0..4 of the working set with `values` (a 16-byte Upload copy: the copy size is min(src, dst)).
    fn poke(p: &mut Prepared, values: [u32; 4]) {
        let up = p.gpu.buffer(16, BufKind::Upload).unwrap();
        p.gpu.write(&up, &values).unwrap();
        p.gpu.transfer(&[], &[BufCopy { src: &up, dst: &p.data }], T).unwrap();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn injected_word_detected_once_and_healed() {
        let c = ctx();
        let mut w = start(16, GROUPS_CAP);
        w.run_iteration(&c).expect("clean iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        let p = prepared(&mut w);
        let (seed, done, passes) = (p.seed, p.passes_done, p.passes);
        let now = |k: u32| expected_word(seed, done, k);
        // Word 1 (component 1 of element 0) is wrong by one flipped bit; its neighbours are right.
        let bad = now(1) ^ 0x10;
        poke(p, [now(0), bad, now(2), now(3)]);
        w.run_iteration(&c).expect("iteration with the injected word");
        let want = expected_word(seed, done.wrapping_add(passes), 1);
        let got = bad.wrapping_add(passes.wrapping_mul(STEP));
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 1, "{detail}");
                assert!(detail.contains("first recorded at VRAM offset 0x4:"), "{detail}");
                assert!(detail.contains(&format!("expected {want:#010x}, got {got:#010x}")), "{detail}");
                assert!(detail.contains(&format!("bit mask {:#010x}", want ^ got)), "{detail}");
                assert!(detail.contains(&format!("{} flipped bit(s)", (want ^ got).count_ones())), "{detail}");
            }
            VerifyOutcome::Pass => panic!("expected Fail"),
        }
        // Healed: the next iteration is clean.
        w.run_iteration(&c).expect("next iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    /// Step 9 tuning: the 1024 MiB wall-clock rate for three caps on the groups per dispatch (2 s each).
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn groups_cap_tuning() {
        let c = ctx();
        for cap in [65_535u32, 8_192, 1_024] {
            let mut w = start(1024, cap);
            let (mut bytes, mut wall, mut passes) = (0u64, 0f64, 0f64);
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(2) {
                let t = Instant::now();
                let r = w.run_iteration(&c).expect("iteration");
                wall += t.elapsed().as_secs_f64();
                bytes += r.bytes;
                passes = metric_of(&r, "passes");
            }
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "cap {cap}");
            println!(
                "groups_cap {cap:>6}: groups {} passes {passes} {:.1} GiB/s",
                prepared(&mut w).groups_x,
                bytes as f64 / wall / GIB as f64
            );
            w.teardown();
        }
    }
}
