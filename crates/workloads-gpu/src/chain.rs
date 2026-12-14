//! `gpu.compute`: the generic chain-kernel harness behind its three `math` variants (fp32, fp16, int32): one storage
//! buffer of state words, a timed stress pass, and a bit-for-bit comparison of every iteration's result against a golden
//! captured in prepare.
use crate::DEVICE_TEXT;
use crate::vk::{BufCopy, BufKind, Buffer, Gpu, GpuInfo, Job, Kernel, Pass};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

const MAX_ITERS: u64 = 65_536;
const DEFAULT_ITERS: u64 = 1024;
const DEFAULT_TARGET_MS: u64 = 50;
/// `elements` is a count of 32-bit words for every math (fp16 packs two halves into each).
const MIN_WORDS: u64 = 4096;
const MAX_WORDS: u64 = 33_554_432;
const DEFAULT_WORDS: u64 = 4_194_304;
/// Words must be a multiple of this (one workgroup of 256 threads x 4 words).
const WORDS_MULTIPLE: u64 = 1024;
/// No calibration submit may be estimated to run longer than this.
pub(crate) const MAX_SUBMIT_MS: f64 = 250.0;
pub(crate) const PUSH_BYTES: u32 = 16;

/// Static description of one chain kernel (one `math` of `gpu.compute`). Every kernel: numthreads(256,1,1), one
/// storage binding (RWStructuredBuffer<uint|float> at set 0 binding 0), 16-byte push constant, each thread owns 4
/// state words.
pub(crate) struct ChainKind {
    /// The `math` param value; also names the kind in messages.
    pub math: &'static str,
    pub spirv: &'static [u8],
    /// Kind elements must be a multiple of this; also elements per workgroup (groups_x = elements / elements_per_group).
    pub elements_per_group: u32,
    /// Kind elements held by one 32-bit word of the work buffer (fp32/int32 1, fp16 2).
    pub elements_per_word: u32,
    /// Size of the work buffer in u32 words for `elements` (fp32/int: elements; fp16: elements / 2).
    pub words: fn(elements: u32) -> u32,
    /// Ops credited per element per inner iteration (fp32 3, fp16 5, int 8).
    pub ops_per_element_iter: u64,
    /// Full initial contents of the work buffer (length == words(elements)).
    pub seed: fn(seed: u64, elements: u32) -> Vec<u32>,
    pub push: fn(elements: u32, iters: u32) -> [u8; 16],
    /// Device must report shaderFloat16 (GpuInfo::shader_float16), else prepare fails Unsupported.
    pub needs_float16: bool,
}

/// The `math` parameter of `gpu.compute`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Math {
    Fp32,
    Fp16,
    Int32,
}

impl Math {
    fn kind(self) -> &'static ChainKind {
        match self {
            Math::Fp32 => &crate::fp32::FP32,
            Math::Fp16 => &crate::fp16::FP16,
            Math::Int32 => &crate::int::INT,
        }
    }
}

/// The `math` param: absent = fp32 (the default); an unknown or non-string value is a Config error.
fn parse_math(params: &Value) -> Result<Math, WlError> {
    match params.get("math") {
        None => Ok(Math::Fp32),
        Some(Value::String(s)) if s == "fp32" => Ok(Math::Fp32),
        Some(Value::String(s)) if s == "fp16" => Ok(Math::Fp16),
        Some(Value::String(s)) if s == "int32" => Ok(Math::Int32),
        Some(v) => {
            Err(WlError::new(ErrorKind::Config, format!("math must be \"fp32\", \"fp16\" or \"int32\", got {v}")))
        }
    }
}

pub(crate) struct ComputeFactory;

impl WorkloadFactory for ComputeFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.compute".into(),
            version: "0.3.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU Compute".into(),
            description: "Long shader math chains to maximize GPU compute throughput.".into(),
            stresses: ["GPU shader cores", "FP32, FP16 or INT32 math", "moderate GPU heat"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["math", "elements", "inner_iters", "device", "target_ms"],
                "x-variant": { "param": "math", "units": { "fp32": "FLOP", "fp16": "FLOP", "int32": "IOP" } },
                "properties": {
                    "math": {
                        "type": "string", "enum": ["fp32", "fp16", "int32"], "default": "fp32",
                        "description": "Math type",
                        "enumDescriptions": [
                            "32-bit float multiply-add",
                            "Packed half-precision multiply-add (needs shaderFloat16)",
                            "32-bit integer hash"
                        ]
                    },
                    "elements": {
                        "type": "integer", "minimum": MIN_WORDS, "maximum": MAX_WORDS, "default": DEFAULT_WORDS,
                        "description": "Work size in 32-bit values (fp16 packs two halves in each), a multiple of 1024"
                    },
                    "inner_iters": {
                        "type": "integer", "minimum": 1, "maximum": MAX_ITERS, "default": DEFAULT_ITERS,
                        "description": "Math steps per dispatch"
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
                "math": "fp32", "elements": DEFAULT_WORDS, "inner_iters": DEFAULT_ITERS,
                "target_ms": DEFAULT_TARGET_MS, "device": -1
            }),
            ops_unit: "FLOP".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(ChainWorkload { state: None })
    }
}

pub(crate) fn param_u64(params: &Value, key: &str, default: u64, min: u64, max: u64) -> Result<u64, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be a non-negative integer")))?;
            if n < min || n > max {
                return Err(WlError::new(ErrorKind::Config, format!("{key} must be in {min}..={max}")));
            }
            Ok(n)
        }
    }
}

pub(crate) fn param_i64(params: &Value, key: &str, default: i64, min: i64, max: i64) -> Result<i64, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be an integer")))?;
            if n < min || n > max {
                return Err(WlError::new(ErrorKind::Config, format!("{key} must be in {min}..={max}")));
            }
            Ok(n)
        }
    }
}

/// A boolean param: absent = `default`; a JSON bool is taken as is; anything else is a Config error.
pub(crate) fn param_bool(params: &Value, key: &str, default: bool) -> Result<bool, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(WlError::new(ErrorKind::Config, format!("{key} must be true or false"))),
    }
}

pub(crate) fn xorshift64star(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    math: Math,
    /// Work size in 32-bit words (the `elements` param).
    words: u32,
    inner: u32,
    target_ms: u64,
    device: i64,
}

impl Params {
    /// The kind's own element count (fp16: two halves per word).
    fn elements(&self) -> u32 {
        self.words * self.math.kind().elements_per_word
    }
}

fn parse_params(params: &Value) -> Result<Params, WlError> {
    let math = parse_math(params)?;
    let words = param_u64(params, "elements", DEFAULT_WORDS, MIN_WORDS, MAX_WORDS)?;
    if !words.is_multiple_of(WORDS_MULTIPLE) {
        return Err(WlError::new(ErrorKind::Config, format!("elements must be a multiple of {WORDS_MULTIPLE}")));
    }
    let inner = param_u64(params, "inner_iters", DEFAULT_ITERS, 1, MAX_ITERS)?;
    let target_ms = param_u64(params, "target_ms", DEFAULT_TARGET_MS, 10, 250)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    // Bounded by the schema limits above (words <= 33,554,432, so two halves per word still fit u32).
    Ok(Params { math, words: words as u32, inner: inner as u32, target_ms, device })
}

/// Counts differing words; also returns the first mismatch as (index, expected, actual).
fn compare(golden: &[u32], got: &[u32]) -> (u64, Option<(usize, u32, u32)>) {
    let mut errors = 0u64;
    let mut first = None;
    for (i, (&e, &a)) in golden.iter().zip(got).enumerate() {
        if e != a {
            errors += 1;
            first.get_or_insert((i, e, a));
        }
    }
    (errors, first)
}

fn fail_detail(errors: u64, first: Option<(usize, u32, u32)>) -> VerifyOutcome {
    let (i, e, a) = first.unwrap_or((0, 0, 0));
    VerifyOutcome::Fail {
        errors,
        detail: format!("{errors} words differ from golden; first at index {i}: expected {e:#010x} got {a:#010x}"),
    }
}

/// Everything prepare creates. `gpu` is declared first so it drops (and idles the device) before the buffers.
struct Prepared {
    gpu: Gpu,
    kernel: Kernel,
    init: Buffer,
    work: Buffer,
    out: Buffer,
    kind: &'static ChainKind,
    elements: u32,
    inner_iters: u32,
    dispatches: u32,
    timeout: Duration,
    golden: Vec<u32>,
    scratch: Vec<u32>,
    pending_errors: u64,
    first: Option<(usize, u32, u32)>,
}

struct ChainWorkload {
    state: Option<Prepared>,
}

impl Prepared {
    /// One submit; returns (GPU ns if timestamps exist, wall ms).
    fn submit(&mut self, iters: u32, dispatches: u32, copy_out: bool) -> Result<(Option<f64>, f64), WlError> {
        let push = (self.kind.push)(self.elements, iters);
        let bufs = [&self.work];
        let copies_in = [BufCopy { src: &self.init, dst: &self.work }];
        let out = [BufCopy { src: &self.work, dst: &self.out }];
        let job = Job {
            zero: &[],
            copies_in: &copies_in,
            stress: Pass {
                kernel: &self.kernel,
                buffers: &bufs,
                push: &push,
                groups_x: self.elements / self.kind.elements_per_group,
                dispatches,
                frame_times: false,
            },
            check: None,
            copies_out: if copy_out { &out } else { &[] },
        };
        let t0 = Instant::now();
        let ns = self.gpu.run(&job, self.timeout)?;
        Ok((ns, t0.elapsed().as_secs_f64() * 1e3))
    }

    /// Milliseconds for a calibration submit: GPU time when available, else wall clock.
    fn calibrate_ms(&mut self, iters: u32) -> Result<f64, WlError> {
        let (ns, wall) = self.submit(iters, 1, false)?;
        Ok(ns.map_or(wall, |n| n / 1e6))
    }
}

type Setup = (Kernel, Buffer, Buffer, Buffer);

/// Shared by prepare and the spike helpers: device guards, kernel and buffers. `input` overrides the seeded contents.
fn setup(
    kind: &'static ChainKind,
    gpu: &Gpu,
    elements: u32,
    seed: u64,
    input: Option<&[u32]>,
) -> Result<Setup, WlError> {
    let info = gpu.info();
    if kind.needs_float16 && !info.shader_float16 {
        return Err(WlError::new(
            ErrorKind::Unsupported,
            format!("device {} does not support shaderFloat16 (required by math={})", info.name, kind.math),
        ));
    }
    let words = (kind.words)(elements);
    let bytes = u64::from(words) * 4;
    if bytes > u64::from(info.max_storage_buffer_range) {
        return Err(WlError::new(
            ErrorKind::Config,
            format!(
                "work buffer of {bytes} bytes exceeds the device maxStorageBufferRange ({})",
                info.max_storage_buffer_range
            ),
        ));
    }
    let groups = elements / kind.elements_per_group;
    if groups > info.max_group_count_x {
        return Err(WlError::new(
            ErrorKind::Config,
            format!("{groups} workgroups exceed the device maxComputeWorkGroupCount[0] ({})", info.max_group_count_x),
        ));
    }
    let kernel = gpu.kernel(kind.spirv, 1, PUSH_BYTES)?;
    let init = gpu.buffer(bytes, BufKind::Upload)?;
    let work = gpu.buffer(bytes, BufKind::Device)?;
    let out = gpu.buffer(bytes, BufKind::Readback)?;
    let seeded;
    let data = match input {
        Some(d) => d,
        None => {
            seeded = (kind.seed)(seed, elements);
            &seeded
        }
    };
    if data.len() != words as usize {
        return Err(WlError::new(
            ErrorKind::Internal,
            format!("math={}: input has {} words, expected {words}", kind.math, data.len()),
        ));
    }
    gpu.write(&init, data)?;
    Ok((kernel, init, work, out))
}

fn check_elements(kind: &ChainKind, elements: u32) -> Result<(), WlError> {
    if elements == 0 || !elements.is_multiple_of(kind.elements_per_group) {
        return Err(WlError::new(
            ErrorKind::Config,
            format!("elements must be a non-zero multiple of {}", kind.elements_per_group),
        ));
    }
    Ok(())
}

/// Spike: one GPU pass (one dispatch) over explicit input words; returns the output words.
pub(crate) fn run_words(
    kind: &'static ChainKind,
    input: &[u32],
    elements: u32,
    iters: u32,
) -> Result<Vec<u32>, WlError> {
    check_elements(kind, elements)?;
    let words = (kind.words)(elements) as usize;
    if input.len() != words {
        return Err(WlError::new(
            ErrorKind::Internal,
            format!("math={}: input has {} words, expected {words}", kind.math, input.len()),
        ));
    }
    let gpu = Gpu::open(None)?;
    let (kernel, init, work, out) = setup(kind, &gpu, elements, 0, Some(input))?;
    let mut p = Prepared {
        gpu,
        kernel,
        init,
        work,
        out,
        kind,
        elements,
        inner_iters: iters,
        dispatches: 1,
        timeout: Duration::from_secs(10),
        golden: Vec::new(),
        scratch: vec![0; words],
        pending_errors: 0,
        first: None,
    };
    p.submit(iters, 1, true)?;
    p.gpu.read(&p.out, &mut p.scratch)?;
    Ok(std::mem::take(&mut p.scratch))
}

/// Spike: seeded input, one dispatch. Returns (seeded input words, output words).
pub(crate) fn run_once(
    kind: &'static ChainKind,
    seed: u64,
    elements: u32,
    iters: u32,
) -> Result<(Vec<u32>, Vec<u32>), WlError> {
    check_elements(kind, elements)?;
    let input = (kind.seed)(seed, elements);
    let out = run_words(kind, &input, elements, iters)?;
    Ok((input, out))
}

/// Calibration: starts at inner.min(16) iterations, x8 up to `inner`; a Config error if a submit is estimated to run
/// longer than MAX_SUBMIT_MS. The estimate gates each ramp step and the last measurement is checked too, so a
/// single-step calibration (inner <= 16) is guarded as well. Returns the dispatches per submit:
/// (target_ms / ms).round().clamp(1, 4096).
/// A tripped guard re-measures the iteration count that caused it once and keeps the lower value, because the device's
/// first submit can be slow (driver/pipeline warm-up on the wall clock, idle clocks with timestamps); a genuinely
/// too-slow setting trips twice and is refused. The final-guard retry deliberately re-runs a submit already measured
/// over MAX_SUBMIT_MS (one retry only, bounded by the workload's submit timeout), while the estimate guard still blocks
/// every x8 step before it is submitted.
/// `settings` names the workload's own knobs that shorten one dispatch ("lower {settings}" in the error).
/// `measure(iters)` returns the milliseconds of a 1-dispatch submit of `iters` iterations.
pub(crate) fn calibrate(
    inner: u32,
    target_ms: u64,
    settings: &str,
    mut measure: impl FnMut(u32) -> Result<f64, WlError>,
) -> Result<u32, WlError> {
    let mut iters = inner.min(16);
    let mut ms = measure(iters)?;
    while iters < inner {
        let next = inner.min(iters.saturating_mul(8));
        let mut est = ms * f64::from(next) / f64::from(iters);
        if est > MAX_SUBMIT_MS {
            ms = ms.min(measure(iters)?);
            est = ms * f64::from(next) / f64::from(iters);
        }
        if est > MAX_SUBMIT_MS {
            return Err(WlError::new(
                ErrorKind::Config,
                format!(
                    "estimated {est:.0} ms per dispatch at inner_iters={next} exceeds {MAX_SUBMIT_MS} ms; \
                     lower {settings}"
                ),
            ));
        }
        ms = measure(next)?;
        iters = next;
    }
    if ms > MAX_SUBMIT_MS {
        ms = ms.min(measure(iters)?);
    }
    if ms > MAX_SUBMIT_MS {
        return Err(WlError::new(
            ErrorKind::Config,
            format!(
                "measured {ms:.0} ms per dispatch at inner_iters={iters} exceeds {MAX_SUBMIT_MS} ms; \
                 lower {settings}"
            ),
        ));
    }
    Ok((target_ms as f64 / ms.max(1e-6)).round().clamp(1.0, 4096.0) as u32)
}

/// The JSON `Workload::describe` returns for a GPU workload.
pub(crate) fn describe_gpu(i: &GpuInfo) -> Value {
    let pci = i.pci.map(|(d, b, dev, f)| format!("{d:08X}:{b:02X}:{dev:02X}.{f:X}"));
    let luid = i.luid.map(|l| l.iter().map(|b| format!("{b:02x}")).collect::<String>());
    json!({
        "kind": "gpu",
        "api": "vulkan",
        "name": i.name,
        "vendor_id": i.vendor_id,
        "device_id": i.device_id,
        "driver_version": i.driver_version,
        "api_version": format!(
            "{}.{}.{}",
            i.api_version >> 22,
            (i.api_version >> 12) & 0x3ff,
            i.api_version & 0xfff
        ),
        "vulkan_index": i.index,
        "pci_bus_id": pci,
        "luid": luid,
    })
}

impl Workload for ChainWorkload {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let pr = parse_params(params)?;
        let kind = pr.math.kind();
        let (elements, inner, target_ms, device) = (pr.elements(), pr.inner, pr.target_ms, pr.device);
        let timeout = Duration::from_millis((20 * target_ms).max(2000));

        let gpu = Gpu::open(u32::try_from(device).ok())?;
        let (kernel, init, work, out) = setup(kind, &gpu, elements, ctx.seed, None)?;
        let words = (kind.words)(elements) as usize;
        let mut p = Prepared {
            gpu,
            kernel,
            init,
            work,
            out,
            kind,
            elements,
            inner_iters: inner,
            dispatches: 1,
            timeout,
            golden: Vec::new(),
            scratch: vec![0; words],
            pending_errors: 0,
            first: None,
        };

        p.dispatches = calibrate(inner, target_ms, "inner_iters or elements", |iters| p.calibrate_ms(iters))?;

        // Golden: two identical full runs must agree bit-for-bit.
        let mut runs: Vec<Vec<u32>> = Vec::new();
        for _ in 0..2 {
            p.submit(inner, p.dispatches, true)?;
            let mut v = vec![0u32; words];
            p.gpu.read(&p.out, &mut v)?;
            runs.push(v);
        }
        let (k, _) = compare(&runs[0], &runs[1]);
        if k > 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("GPU result not deterministic in prepare: {k} of {words} words differ"),
            ));
        }
        p.golden = runs.swap_remove(0);
        self.state = Some(p);
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let p = self.state.as_mut().ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let (ns, _) = p.submit(p.inner_iters, p.dispatches, true)?;
        p.gpu.read(&p.out, &mut p.scratch)?;
        let (errors, first) = compare(&p.golden, &p.scratch);
        if errors > 0 {
            p.pending_errors = p.pending_errors.saturating_add(errors);
            if p.first.is_none() {
                p.first = first;
            }
        }
        let ops = u64::from(p.elements)
            .saturating_mul(u64::from(p.inner_iters))
            .saturating_mul(u64::from(p.dispatches))
            .saturating_mul(p.kind.ops_per_element_iter);
        let mut extra = Vec::new();
        if let Some(ns) = ns {
            extra.push(Metric { name: "gpu_ms".into(), unit: "ms".into(), value: ns / 1e6 });
        }
        extra.push(Metric { name: "dispatches".into(), unit: "count".into(), value: f64::from(p.dispatches) });
        Ok(IterationResult { ops, bytes: 0, extra })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let Some(p) = self.state.as_mut() else { return VerifyOutcome::Pass };
        if p.pending_errors == 0 {
            return VerifyOutcome::Pass;
        }
        let errors = std::mem::take(&mut p.pending_errors);
        fail_detail(errors, p.first.take())
    }

    fn teardown(&mut self) {
        self.state = None;
    }

    fn describe(&self) -> Option<Value> {
        Some(describe_gpu(self.state.as_ref()?.gpu.info()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn fault_injection_detected() {
        let golden: Vec<u32> = (0..64).map(|i| 0x3f00_0000 + i).collect();
        let mut got = golden.clone();
        assert_eq!(compare(&golden, &got), (0, None));
        got[7] ^= 1;
        got[40] ^= 0x8000_0000;
        got[41] ^= 4;
        let (errors, first) = compare(&golden, &got);
        assert_eq!(errors, 3);
        assert_eq!(first, Some((7, golden[7], got[7])));
        match fail_detail(errors, first) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 3);
                assert!(detail.contains("first at index 7"), "{detail}");
            }
            VerifyOutcome::Pass => panic!("expected Fail"),
        }
    }

    #[test]
    fn param_bool_defaults_and_rejects_non_bools() {
        assert!(!param_bool(&json!({}), "visible", false).unwrap());
        assert!(param_bool(&json!({}), "visible", true).unwrap());
        assert!(param_bool(&json!({ "visible": true }), "visible", false).unwrap());
        assert!(!param_bool(&json!({ "visible": false }), "visible", true).unwrap());
        for bad in [json!(1), json!("yes"), json!(null), json!([true])] {
            let e = param_bool(&json!({ "visible": bad }), "visible", false).expect_err("not a bool");
            assert_eq!(e.kind, ErrorKind::Config, "{bad}");
            assert_eq!(e.message, "visible must be true or false");
        }
    }

    /// Runs `calibrate` with a scripted `ms(iters)`; returns the result and the requested iteration counts.
    fn drive(inner: u32, target_ms: u64, ms: impl Fn(u32) -> f64) -> (Result<u32, WlError>, Vec<u32>) {
        drive_with(inner, target_ms, "inner_iters or elements", ms)
    }

    /// `drive` for a workload with its own `settings` text.
    fn drive_with(
        inner: u32,
        target_ms: u64,
        settings: &str,
        ms: impl Fn(u32) -> f64,
    ) -> (Result<u32, WlError>, Vec<u32>) {
        let mut calls = Vec::new();
        let r = calibrate(inner, target_ms, settings, |iters| {
            calls.push(iters);
            Ok(ms(iters))
        });
        (r, calls)
    }

    #[test]
    fn calibrate_guards_single_step() {
        let (r, calls) = drive(8, 50, |_| 300.0);
        let e = r.expect_err("300 ms exceeds the guard");
        assert_eq!(e.kind, ErrorKind::Config);
        assert!(e.message.contains("measured 300 ms"), "{}", e.message);
        assert!(e.message.contains("inner_iters=8"), "{}", e.message);
        // The tripped guard re-measures once before refusing.
        assert_eq!(calls, [8, 8]);
        // Exactly MAX_SUBMIT_MS passes: (50 / 250).round() = 0, clamped to 1.
        let (r, calls) = drive(8, 50, |_| 250.0);
        assert_eq!(r.expect("250 ms is allowed"), 1);
        assert_eq!(calls, [8]);
    }

    #[test]
    fn calibrate_ok_path_unchanged() {
        let (r, calls) = drive(1024, 50, |iters| 0.01 * f64::from(iters));
        assert_eq!(r.expect("ok"), 5);
        assert_eq!(calls, [16, 128, 1024]);
        let (r, calls) = drive(16, 50, |_| 10.0);
        assert_eq!(r.expect("ok"), 5);
        assert_eq!(calls, [16]);
    }

    #[test]
    fn calibrate_guards_final_measurement() {
        // The estimate for the last step (240 ms) passes; the measurement (300 ms) does not.
        let (r, calls) = drive(1024, 50, |iters| match iters {
            16 => 0.5,
            128 => 30.0,
            _ => 300.0,
        });
        let e = r.expect_err("300 ms exceeds the guard");
        assert_eq!(e.kind, ErrorKind::Config);
        assert!(e.message.contains("measured 300 ms"), "{}", e.message);
        assert!(e.message.contains("inner_iters=1024"), "{}", e.message);
        assert_eq!(calls, [16, 128, 1024, 1024]);
    }

    #[test]
    fn calibrate_estimate_error_unchanged() {
        let (r, calls) = drive(1024, 50, |iters| if iters == 16 { 10.0 } else { 40.0 });
        let e = r.expect_err("estimate exceeds the guard");
        assert_eq!(e.kind, ErrorKind::Config);
        assert!(e.message.contains("estimated 320 ms"), "{}", e.message);
        assert!(e.message.contains("inner_iters=1024"), "{}", e.message);
        assert_eq!(calls, [16, 128, 128]);
    }

    #[test]
    fn calibrate_retries_a_slow_first_submit() {
        // The first submit is inflated by warm-up (300 ms), the second is the real cost (40 ms).
        let n = Cell::new(0u32);
        let (r, calls) = drive_with(8, 100, "inner_iters, alu_steps or lanes", |_| {
            n.set(n.get() + 1);
            if n.get() == 1 { 300.0 } else { 40.0 }
        });
        assert_eq!(r.expect("the retry measures 40 ms"), 3);
        assert_eq!(calls, [8, 8]);
    }

    #[test]
    fn calibrate_retries_a_slow_first_ramp_step() {
        // The first estimate (40 * 8 = 320 ms) trips only because of the inflated first measurement.
        let n = Cell::new(0u32);
        let (r, calls) = drive(1024, 50, |iters| {
            n.set(n.get() + 1);
            match iters {
                16 if n.get() == 1 => 40.0,
                16 => 0.5,
                128 => 4.0,
                _ => 30.0,
            }
        });
        assert_eq!(r.expect("the retry measures 0.5 ms"), 2);
        assert_eq!(calls, [16, 16, 128, 1024]);
    }

    #[test]
    fn calibrate_names_only_the_settings_of_its_workload() {
        // The gpu.heat knobs: it has no `elements`.
        let heat = "inner_iters, alu_steps or lanes";
        let (r, _) = drive_with(8, 50, heat, |_| 300.0);
        let e = r.expect_err("measured guard");
        let m = &e.message;
        assert!(m.starts_with("measured 300 ms per dispatch at inner_iters=8 exceeds 250 ms; "), "{m}");
        assert!(m.ends_with("lower inner_iters, alu_steps or lanes") && !m.contains("elements"), "{m}");
        let (r, _) = drive_with(1024, 50, heat, |iters| if iters == 16 { 10.0 } else { 40.0 });
        let e = r.expect_err("estimate guard");
        let m = &e.message;
        assert!(m.starts_with("estimated 320 ms per dispatch at inner_iters=1024 exceeds 250 ms; "), "{m}");
        assert!(m.ends_with("lower inner_iters, alu_steps or lanes") && !m.contains("elements"), "{m}");
        // gpu.compute keeps its own wording.
        let (r, _) = drive(8, 50, |_| 300.0);
        assert!(r.expect_err("guard").message.ends_with("lower inner_iters or elements"));
    }

    const MATHS: [Math; 3] = [Math::Fp32, Math::Fp16, Math::Int32];

    #[test]
    fn seed_lengths_match_words() {
        for m in MATHS {
            let k = m.kind();
            let n = k.elements_per_group * 2;
            assert_eq!((k.seed)(1, n).len(), (k.words)(n) as usize, "{}", k.math);
            assert_eq!((k.seed)(0, n).len(), (k.words)(n) as usize, "{}", k.math);
        }
    }

    #[test]
    fn words_map_to_the_kinds_own_elements() {
        for m in MATHS {
            let k = m.kind();
            for words in [MIN_WORDS, DEFAULT_WORDS, MAX_WORDS] {
                let p = parse_params(&json!({ "math": k.math, "elements": words })).unwrap();
                assert_eq!(u64::from(p.elements()), words * u64::from(k.elements_per_word), "{}", k.math);
                assert_eq!(u64::from((k.words)(p.elements())), words, "{}: buffer words", k.math);
                assert_eq!(p.elements() % k.elements_per_group, 0, "{}: whole workgroups", k.math);
            }
        }
        // fp16 at the default is the old fp16 default workload: 8,388,608 halves.
        let d = parse_params(&json!({ "math": "fp16" })).unwrap();
        assert_eq!(d.elements(), 8_388_608);
        assert_eq!(parse_params(&json!({})).unwrap().elements(), 4_194_304);
    }

    #[test]
    fn math_parses_and_rejects() {
        assert_eq!(parse_math(&json!({})).unwrap(), Math::Fp32);
        assert_eq!(parse_math(&json!({ "math": "fp32" })).unwrap(), Math::Fp32);
        assert_eq!(parse_math(&json!({ "math": "fp16" })).unwrap(), Math::Fp16);
        assert_eq!(parse_math(&json!({ "math": "int32" })).unwrap(), Math::Int32);
        for bad in [json!({ "math": "fp64" }), json!({ "math": "int" }), json!({ "math": 32 }), json!({ "math": null })] {
            assert_eq!(parse_params(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
    }

    #[test]
    fn params_reject_unaligned_elements() {
        for m in MATHS {
            let math = m.kind().math;
            let bad = json!({ "math": math, "elements": MIN_WORDS + 1 });
            let e = parse_params(&bad).expect_err("unaligned");
            assert_eq!(e.kind, ErrorKind::Config, "{math}");
            let good = json!({ "math": math, "elements": MIN_WORDS + WORDS_MULTIPLE });
            assert!(parse_params(&good).is_ok(), "{math}");
            let d = parse_params(&json!({ "math": math })).expect("defaults");
            assert_eq!((u64::from(d.words), d.inner, d.target_ms, d.device), (DEFAULT_WORDS, 1024, 50, -1), "{math}");
        }
        for bad in [json!({ "elements": MIN_WORDS - 1024 }), json!({ "elements": MAX_WORDS + 1024 })] {
            assert_eq!(parse_params(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
    }

    #[test]
    fn default_params_parse_to_the_defaults() {
        let d = ComputeFactory.descriptor();
        let p = parse_params(&d.default_params).unwrap();
        assert_eq!(p, Params { math: Math::Fp32, words: 4_194_304, inner: 1024, target_ms: 50, device: -1 });
    }

    #[test]
    fn spike_helpers_reject_bad_elements() {
        let k = &crate::int::INT;
        assert_eq!(run_once(k, 1, 0, 1).expect_err("zero").kind, ErrorKind::Config);
        assert_eq!(run_once(k, 1, 1000, 1).expect_err("unaligned").kind, ErrorKind::Config);
        assert_eq!(run_words(k, &[], 1024, 1).expect_err("len").kind, ErrorKind::Internal);
    }
}
