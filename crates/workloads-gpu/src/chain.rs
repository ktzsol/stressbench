//! Generic chain-kernel harness shared by `gpu.fp32`, `gpu.fp16` and `gpu.int`: one storage buffer of state words, a
//! timed stress pass, and a bit-for-bit comparison of every iteration's result against a golden captured in prepare.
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
/// No calibration submit may be estimated to run longer than this.
pub(crate) const MAX_SUBMIT_MS: f64 = 250.0;
pub(crate) const PUSH_BYTES: u32 = 16;

/// Static description of one chain-kernel workload. Every kernel: numthreads(256,1,1), one storage binding
/// (RWStructuredBuffer<uint|float> at set 0 binding 0), 16-byte push constant, each thread owns 4 state words.
pub(crate) struct ChainKind {
    pub id: &'static str,
    pub version: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub(crate) stresses: &'static [&'static str],
    pub ops_unit: &'static str,
    pub spirv: &'static [u8],
    pub min_elements: u64,
    pub max_elements: u64,
    pub default_elements: u64,
    /// elements must be a multiple of this; also elements per workgroup (groups_x = elements / elements_per_group).
    pub elements_per_group: u32,
    /// JSON-schema "description" of the elements param.
    pub elements_doc: &'static str,
    /// JSON-schema "description" of the inner_iters param.
    pub iters_doc: &'static str,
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

pub(crate) struct ChainFactory(pub &'static ChainKind);

impl WorkloadFactory for ChainFactory {
    fn descriptor(&self) -> Descriptor {
        let k = self.0;
        Descriptor {
            id: k.id.into(),
            version: k.version.into(),
            class: WorkloadClass::Gpu,
            name: k.name.into(),
            description: k.description.into(),
            stresses: k.stresses.iter().map(|s| s.to_string()).collect(),
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["elements", "inner_iters", "device", "target_ms"],
                "properties": {
                    "elements": {
                        "type": "integer", "minimum": k.min_elements, "maximum": k.max_elements,
                        "default": k.default_elements, "description": k.elements_doc
                    },
                    "inner_iters": {
                        "type": "integer", "minimum": 1, "maximum": MAX_ITERS, "default": DEFAULT_ITERS,
                        "description": k.iters_doc
                    },
                    "target_ms": {
                        "type": "integer", "minimum": 10, "maximum": 250, "default": DEFAULT_TARGET_MS,
                        "description": "GPU time per submit, set by calibration"
                    },
                    "device": {
                        "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                        "description": "Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device)"
                    }
                }
            }),
            default_params: json!({
                "elements": k.default_elements, "inner_iters": DEFAULT_ITERS, "target_ms": DEFAULT_TARGET_MS,
                "device": -1
            }),
            ops_unit: k.ops_unit.into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(ChainWorkload { kind: self.0, state: None })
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
    elements: u32,
    inner: u32,
    target_ms: u64,
    device: i64,
}

fn parse_params(kind: &ChainKind, params: &Value) -> Result<Params, WlError> {
    let elements = param_u64(params, "elements", kind.default_elements, kind.min_elements, kind.max_elements)?;
    if !elements.is_multiple_of(u64::from(kind.elements_per_group)) {
        return Err(WlError::new(
            ErrorKind::Config,
            format!("elements must be a multiple of {}", kind.elements_per_group),
        ));
    }
    let inner = param_u64(params, "inner_iters", DEFAULT_ITERS, 1, MAX_ITERS)?;
    let target_ms = param_u64(params, "target_ms", DEFAULT_TARGET_MS, 10, 250)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    // Bounded by the schema limits above.
    Ok(Params { elements: elements as u32, inner: inner as u32, target_ms, device })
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
    kind: &'static ChainKind,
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
            format!("device {} does not support shaderFloat16 (required by {})", info.name, kind.id),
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
            format!("{}: input has {} words, expected {words}", kind.id, data.len()),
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
            format!("{}: input has {} words, expected {words}", kind.id, input.len()),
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
/// longer than MAX_SUBMIT_MS. Returns the dispatches per submit: (target_ms / ms).round().clamp(1, 4096).
/// `measure(iters)` returns the milliseconds of a 1-dispatch submit of `iters` iterations.
pub(crate) fn calibrate(
    inner: u32,
    target_ms: u64,
    mut measure: impl FnMut(u32) -> Result<f64, WlError>,
) -> Result<u32, WlError> {
    let mut iters = inner.min(16);
    let mut ms = measure(iters)?;
    while iters < inner {
        let next = inner.min(iters.saturating_mul(8));
        let est = ms * f64::from(next) / f64::from(iters);
        if est > MAX_SUBMIT_MS {
            return Err(WlError::new(
                ErrorKind::Config,
                format!(
                    "estimated {est:.0} ms per dispatch at inner_iters={next} exceeds {MAX_SUBMIT_MS} ms; \
                     lower inner_iters or elements"
                ),
            ));
        }
        ms = measure(next)?;
        iters = next;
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
        let kind = self.kind;
        let Params { elements, inner, target_ms, device } = parse_params(kind, params)?;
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

        p.dispatches = calibrate(inner, target_ms, |iters| p.calibrate_ms(iters))?;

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
    fn seed_lengths_match_words() {
        for k in [&crate::fp32::FP32, &crate::fp16::FP16, &crate::int::INT] {
            let n = k.elements_per_group * 2;
            assert_eq!((k.seed)(1, n).len(), (k.words)(n) as usize, "{}", k.id);
            assert_eq!((k.seed)(0, n).len(), (k.words)(n) as usize, "{}", k.id);
        }
    }

    #[test]
    fn params_reject_unaligned_elements() {
        for k in [&crate::fp32::FP32, &crate::fp16::FP16, &crate::int::INT] {
            let bad = json!({ "elements": k.min_elements + 1 });
            let e = parse_params(k, &bad).expect_err("unaligned");
            assert_eq!(e.kind, ErrorKind::Config, "{}", k.id);
            let good = json!({ "elements": k.min_elements + u64::from(k.elements_per_group) });
            assert!(parse_params(k, &good).is_ok(), "{}", k.id);
            let d = parse_params(k, &json!({})).expect("defaults");
            assert_eq!((u64::from(d.elements), d.inner, d.target_ms, d.device), (k.default_elements, 1024, 50, -1));
        }
    }

    #[test]
    fn spike_helpers_reject_bad_elements() {
        let k = &crate::int::INT;
        assert_eq!(run_once(k, 1, 0, 1).expect_err("zero").kind, ErrorKind::Config);
        assert_eq!(run_once(k, 1, 1000, 1).expect_err("unaligned").kind, ErrorKind::Config);
        assert_eq!(run_words(k, &[], 1024, 1).expect_err("len").kind, ErrorKind::Internal);
    }
}
