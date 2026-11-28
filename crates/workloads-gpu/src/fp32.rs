//! `gpu.fp32`: logistic-map FMA chains on the GPU, verified against a golden captured in prepare.
use crate::vk::{BufCopy, BufKind, Buffer, Gpu, Job, Kernel, Pass};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

pub(crate) const SPIRV: &[u8] = include_bytes!("../shaders/fp32_logistic.spv");

const MIN_ELEMENTS: u64 = 4096;
const MAX_ELEMENTS: u64 = 33_554_432;
const DEFAULT_ELEMENTS: u64 = 4_194_304;
const MAX_ITERS: u64 = 65_536;
const DEFAULT_ITERS: u64 = 1024;
const DEFAULT_TARGET_MS: u64 = 50;
/// Logistic map parameter (chaotic regime).
const R: f32 = 3.99;
/// No calibration submit may be estimated to run longer than this.
const MAX_SUBMIT_MS: f64 = 250.0;
pub(crate) const PUSH_BYTES: u32 = 16;

pub(crate) struct Fp32Factory;

impl WorkloadFactory for Fp32Factory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.fp32".into(),
            version: "0.2.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU FP32 FMA".into(),
            description: "Chaotic logistic-map FP32 multiply/FMA chains on the GPU (Vulkan compute). The result of every iteration is read back and compared bit-for-bit with a golden captured at prepare, which also checks that two identical runs agree. GPU workloads always run one worker.".into(),
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "elements": {
                        "type": "integer", "minimum": MIN_ELEMENTS, "maximum": MAX_ELEMENTS, "default": DEFAULT_ELEMENTS,
                        "description": "Total floats (a multiple of 1024)"
                    },
                    "inner_iters": {
                        "type": "integer", "minimum": 1, "maximum": MAX_ITERS, "default": DEFAULT_ITERS,
                        "description": "Logistic-map steps per dispatch"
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
                "elements": DEFAULT_ELEMENTS, "inner_iters": DEFAULT_ITERS, "target_ms": DEFAULT_TARGET_MS,
                "device": -1
            }),
            ops_unit: "FLOP".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Fp32 { state: None })
    }
}

fn param_u64(params: &Value, key: &str, default: u64, min: u64, max: u64) -> Result<u64, WlError> {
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

fn param_i64(params: &Value, key: &str, default: i64, min: i64, max: i64) -> Result<i64, WlError> {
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

fn xorshift64star(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Floats uniform in [0.05, 0.95] from 24 random bits each.
fn seed_floats(seed: u64, n: usize) -> Vec<f32> {
    let mut st = if seed == 0 { 0xD1B5_4A32_D192_ED03 } else { seed };
    (0..n)
        .map(|_| {
            let bits = (xorshift64star(&mut st) >> 40) as u32;
            0.05 + 0.9 * (bits as f32 / 16_777_216.0)
        })
        .collect()
}

pub(crate) fn push_bytes(elements: u32, iters: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&elements.to_le_bytes());
    p[4..8].copy_from_slice(&iters.to_le_bytes());
    p[8..12].copy_from_slice(&R.to_le_bytes());
    p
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
    elements: u32,
    inner_iters: u32,
    dispatches: u32,
    timeout: Duration,
    golden: Vec<u32>,
    scratch: Vec<u32>,
    pending_errors: u64,
    first: Option<(usize, u32, u32)>,
}

struct Fp32 {
    state: Option<Prepared>,
}

impl Prepared {
    /// One submit; returns (GPU ns if timestamps exist, wall ms).
    fn submit(&mut self, iters: u32, dispatches: u32, copy_out: bool) -> Result<(Option<f64>, f64), WlError> {
        let push = push_bytes(self.elements, iters);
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
                groups_x: self.elements / 1024,
                dispatches,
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

type Setup = (Kernel, Buffer, Buffer, Buffer, Vec<f32>);

fn setup(gpu: &Gpu, elements: u32, seed: u64) -> Result<Setup, WlError> {
    let info = gpu.info();
    let bytes = u64::from(elements) * 4;
    if bytes > u64::from(info.max_storage_buffer_range) {
        return Err(WlError::new(
            ErrorKind::Config,
            format!(
                "elements * 4 = {bytes} bytes exceeds the device maxStorageBufferRange ({})",
                info.max_storage_buffer_range
            ),
        ));
    }
    let groups = elements / 1024;
    if groups > info.max_group_count_x {
        return Err(WlError::new(
            ErrorKind::Config,
            format!("{groups} workgroups exceed the device maxComputeWorkGroupCount[0] ({})", info.max_group_count_x),
        ));
    }
    let kernel = gpu.kernel(SPIRV, 1, PUSH_BYTES)?;
    let init = gpu.buffer(bytes, BufKind::Upload)?;
    let work = gpu.buffer(bytes, BufKind::Device)?;
    let out = gpu.buffer(bytes, BufKind::Readback)?;
    let input = seed_floats(seed, elements as usize);
    let bits: Vec<u32> = input.iter().map(|x| x.to_bits()).collect();
    gpu.write(&init, &bits)?;
    Ok((kernel, init, work, out, input))
}

/// Spike: one GPU pass (one dispatch) over seeded input.
pub(crate) fn spike_once(seed: u64, elements: u32, inner_iters: u32) -> Result<(Vec<f32>, Vec<f32>), WlError> {
    if elements == 0 || !elements.is_multiple_of(1024) {
        return Err(WlError::new(ErrorKind::Config, "elements must be a non-zero multiple of 1024"));
    }
    let gpu = Gpu::open(None)?;
    let (kernel, init, work, out, input) = setup(&gpu, elements, seed)?;
    let mut p = Prepared {
        gpu,
        kernel,
        init,
        work,
        out,
        elements,
        inner_iters,
        dispatches: 1,
        timeout: Duration::from_secs(10),
        golden: Vec::new(),
        scratch: vec![0; elements as usize],
        pending_errors: 0,
        first: None,
    };
    p.submit(inner_iters, 1, true)?;
    p.gpu.read(&p.out, &mut p.scratch)?;
    Ok((input, p.scratch.iter().map(|b| f32::from_bits(*b)).collect()))
}

impl Workload for Fp32 {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let elements = param_u64(params, "elements", DEFAULT_ELEMENTS, MIN_ELEMENTS, MAX_ELEMENTS)?;
        if !elements.is_multiple_of(1024) {
            return Err(WlError::new(ErrorKind::Config, "elements must be a multiple of 1024"));
        }
        let inner = param_u64(params, "inner_iters", DEFAULT_ITERS, 1, MAX_ITERS)?;
        let target_ms = param_u64(params, "target_ms", DEFAULT_TARGET_MS, 10, 250)?;
        let device = param_i64(params, "device", -1, -1, 15)?;
        // Bounded by the schema limits above.
        let (elements, inner) = (elements as u32, inner as u32);
        let timeout = Duration::from_millis((20 * target_ms).max(2000));

        let gpu = Gpu::open(u32::try_from(device).ok())?;
        let (kernel, init, work, out, _) = setup(&gpu, elements, ctx.seed)?;
        let mut p = Prepared {
            gpu,
            kernel,
            init,
            work,
            out,
            elements,
            inner_iters: inner,
            dispatches: 1,
            timeout,
            golden: Vec::new(),
            scratch: vec![0; elements as usize],
            pending_errors: 0,
            first: None,
        };

        // Calibration: no submit is ever estimated to run longer than MAX_SUBMIT_MS.
        let mut iters = inner.min(16);
        let mut ms = p.calibrate_ms(iters)?;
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
            ms = p.calibrate_ms(next)?;
            iters = next;
        }
        p.dispatches = (target_ms as f64 / ms.max(1e-6)).round().clamp(1.0, 4096.0) as u32;

        // Golden: two identical full runs must agree bit-for-bit.
        let mut runs: Vec<Vec<u32>> = Vec::new();
        for _ in 0..2 {
            p.submit(inner, p.dispatches, true)?;
            let mut v = vec![0u32; elements as usize];
            p.gpu.read(&p.out, &mut v)?;
            runs.push(v);
        }
        let (k, _) = compare(&runs[0], &runs[1]);
        if k > 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("GPU result not deterministic in prepare: {k} of {elements} words differ"),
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
            .saturating_mul(3);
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
        let i = self.state.as_ref()?.gpu.info();
        let pci = i.pci.map(|(d, b, dev, f)| format!("{d:08X}:{b:02X}:{dev:02X}.{f:X}"));
        let luid = i.luid.map(|l| l.iter().map(|b| format!("{b:02x}")).collect::<String>());
        Some(json!({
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
        }))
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
}
