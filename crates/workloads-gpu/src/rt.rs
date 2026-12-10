//! `gpu.ray`: an offscreen compute-shader ray-query benchmark (VK_KHR_ray_query on Vulkan, DXR 1.1 inline ray queries
//! on D3D12, chosen by the `api` param; the same generic `Rt<B>`). A device-built TLAS of instanced procedural tori is traced
//! by a grid-stride loop over the pixels (one thread per pixel unless the device caps the workgroup count) with an
//! orthographic camera and a chain of secondary rays; every hit is folded into a per-pixel hash word. The GPU time of
//! the dispatches is measured with timestamps. Each frame chains from the previous one inside a submit, and after each
//! iteration a GPU check pass (`check::EqCheck`) compares the final words with a golden that lives in GPU memory; only
//! the small error report is read back.
use crate::DEVICE_TEXT;
use crate::api::ApiSwitch;
use crate::chain::{MAX_SUBMIT_MS, param_bool, param_i64, param_u64, xorshift64star};
use crate::check::{EqCheck, describe_report};
use crate::diag;
use crate::backend::{
    AccelInstance, Bind, BufCopy, BufKind, DisplayFrame, GpuAccel, GpuBackend, Job, MAX_TIMED_FRAMES, Mesh, Pass,
    QueueNeed, Shader,
};
use crate::visible::{FpsMeter, ray_title};
use crate::vk;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, CancelToken, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel,
    VerifyOutcome, WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

pub(crate) const SPIRV: &[u8] = include_bytes!("../shaders/rt_trace.spv");
/// rt_trace: frame and stats are RWStructuredBuffers; the TLAS is binding 2 (= `bindings.len()`).
pub(crate) const DXIL: &[u8] = include_bytes!("../shaders/rt_trace.dxil");
pub(crate) const TRACE: Shader = Shader { spirv: SPIRV, dxil: DXIL, bindings: &[Bind::ReadWrite, Bind::ReadWrite] };

/// rt_display (visible mode): shades the primary hit of every pixel (plus one shadow ray) into an RGBA8 pixel buffer
/// (binding 0); the TLAS is binding 1 (= `bindings.len()`).
pub(crate) const DISPLAY_SPIRV: &[u8] = include_bytes!("../shaders/rt_display.spv");
pub(crate) const DISPLAY_DXIL: &[u8] = include_bytes!("../shaders/rt_display.dxil");
pub(crate) const DISPLAY: Shader =
    Shader { spirv: DISPLAY_SPIRV, dxil: DISPLAY_DXIL, bindings: &[Bind::ReadWrite] };
/// rt_display push constants: width, height, pitch, threads, ext_x, ext_y, frame, pad (8 u32 words).
const DISPLAY_PUSH_BYTES: u32 = 32;

/// Push constants: 8 u32 words, the same layout as `Push` in rt_trace.hlsl.
pub(crate) const PUSH_BYTES: u32 = 32;
/// Threads per group (numthreads in rt_trace.hlsl).
const GROUP: u64 = 64;
/// Slots in the GPU check report (same as gpu.heat / gpu.raster).
const MAX_RECORDS: u32 = 64;
const DEFAULT_TARGET_MS: u64 = 100;
const MIN_WIDTH: u64 = 64;
const MAX_WIDTH: u64 = 7680;
const DEFAULT_WIDTH: u64 = 1920;
const MIN_HEIGHT: u64 = 64;
const MAX_HEIGHT: u64 = 4320;
const DEFAULT_HEIGHT: u64 = 1080;
const MAX_OBJECTS: u64 = 262_144;
const DEFAULT_OBJECTS: u64 = 4096;
const MIN_DETAIL: u64 = 3;
const MAX_DETAIL: u64 = 512;
const DEFAULT_DETAIL: u64 = 64;
const MAX_RAYS: u64 = 64;
const DEFAULT_RAYS: u64 = 15;
const MAX_TARGET_MS: u64 = 2000;
const MAX_FRAMES: f64 = 4096.0;
/// Pixel strides of the calibration ramp, coarsest first.
const RAMP_STRIDES: [u32; 5] = [4096, 512, 64, 8, 1];
/// Settle loop of the frame calibration: max submits, relative agreement of two consecutive per-frame readings,
/// and the (target-independent) size of each settle submit in ms.
const SETTLE_MAX: usize = 5;
const SETTLE_TOL: f64 = 0.03;
const SETTLE_SUBMIT_MS: u64 = 100;
/// Warm-up of devices that start slow (`GpuBackend::rt_needs_warmup`): the measured job itself runs until the
/// per-frame cost drops. Baseline = median of the first WARMUP_BASE_N samples; switched when each of the last
/// WARMUP_RECENT_N samples is below WARMUP_DROP x baseline; cap = WARMUP_CAP_FIXED + WARMUP_CAP_SUBMITS x target_ms
/// (one deadline for the whole prepare warm-up: first warm-up, golden rebuild, confirm submits, second warm-up).
const WARMUP_BASE_N: usize = 3;
const WARMUP_RECENT_N: usize = 4;
const WARMUP_DROP: f64 = 0.85;
const WARMUP_CAP_FIXED: Duration = Duration::from_secs(12);
const WARMUP_CAP_SUBMITS: u32 = 50;
/// Check submits run after the frames per submit are re-sized on the fast cost, to confirm the device is still fast.
const RESIZE_CONFIRM_N: usize = 3;
/// Torus radii and grid spacing (world units).
const MAJOR_R: f64 = 1.0;
const MINOR_R: f64 = 0.35;
const SPACING: f64 = 3.0;
const INSTANCE_SEED: u64 = 0x5EED_7007;

/// `gpu.ray`: one descriptor over both APIs (see `api`).
///
/// On RTX 5080 / NVIDIA 32.0.16.2140 the D3D12 inline ray-query path sustains ~1.25x the Vulkan per-ray cost
/// (0.742 vs 0.592 ms/frame at the old 1080p defaults) with identical flags, shader and scene; not clocks (P0, same
/// SM/mem clocks). Measured facts only: submits started within ~12 ms after the first trace PSO in the process is
/// created run at Vulkan speed (and stay fast to their end), later PSOs in the same process are slow immediately, and
/// rebuilding the AS does not restore it. Cause unconfirmed (consistent with the driver swapping shader variants);
/// the D3D12 background-processing switch is untested (SetBackgroundProcessingMode -> 0x887A002D, Developer Mode
/// off). At the then-default 2560x1440, 26-ray scene (2026-12-08, same GPU) D3D12 measured faster instead: 133 vs 98 FPS.
///
/// NVIDIA Vulkan device traces ~1.5x slower until several seconds of ray-query work have run (needs GPU work, not
/// time; per device). A speed-up reached with trace-only submits did not carry over to the checked job (it fell back
/// and stayed slow), while one reached with the checked job held through later trace-only, copy-out and calibration
/// submits; so prepare ends with the measured job itself until the per-frame cost drops (cap 12 s + 50 submits).
/// F was sized on the slow cost, so after the switch it is re-sized on the fast cost (the golden is rebuilt for the new
/// F, and one more warm-up runs if the device falls back to slow); only without a window, and only when at least as
/// much of the warm-up budget is left as the speed-up took. Measured 2026-12-09, RTX 5080.
pub(crate) struct RtFactory;

impl WorkloadFactory for RtFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.ray".into(),
            version: "0.2.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU Ray".into(),
            description: "Use it to check that the ray-tracing units are stable and fast. They can fail before the \
                          shader cores on an overclock or undervolt, so errors here mean back off even when other GPU \
                          tests pass. A low score points to throttling or the power limit. Traces several rays per \
                          pixel through a scene of objects with inline ray queries and checks the image on the GPU \
                          against a golden. Runs on DirectX 12 or Vulkan (api)."
                .into(),
            stresses: vec!["GPU ray-tracing units".to_string(), "VRAM access".to_string(), "high GPU heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["api", "width", "height", "rays", "objects", "detail", "device", "target_ms", "visible"],
                "x-variant": { "param": "api", "units": { "d3d12": "ray", "vulkan": "ray" } },
                "properties": {
                    "api": {
                        "type": "string", "enum": ["d3d12", "vulkan"], "default": "d3d12",
                        "description": "Graphics API",
                        "enumDescriptions": ["DirectX 12", "Vulkan"]
                    },
                    "width": {
                        "type": "integer", "minimum": MIN_WIDTH, "maximum": MAX_WIDTH, "default": DEFAULT_WIDTH,
                        "description": "Image width in pixels"
                    },
                    "height": {
                        "type": "integer", "minimum": MIN_HEIGHT, "maximum": MAX_HEIGHT, "default": DEFAULT_HEIGHT,
                        "description": "Image height in pixels"
                    },
                    "objects": {
                        "type": "integer", "minimum": 1, "maximum": MAX_OBJECTS, "default": DEFAULT_OBJECTS,
                        "description": "Objects in the scene"
                    },
                    "detail": {
                        "type": "integer", "minimum": MIN_DETAIL, "maximum": MAX_DETAIL, "default": DEFAULT_DETAIL,
                        "description": "Mesh detail (2 × detail² triangles per object)"
                    },
                    "rays": {
                        "type": "integer", "minimum": 1, "maximum": MAX_RAYS, "default": DEFAULT_RAYS,
                        "description": "Rays per pixel per frame"
                    },
                    "target_ms": {
                        "type": "integer", "minimum": 10, "maximum": MAX_TARGET_MS, "default": DEFAULT_TARGET_MS,
                        "description": "Target GPU time per batch, in ms"
                    },
                    "device": {
                        "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                        "description": DEVICE_TEXT
                    },
                    "visible": {
                        "type": "boolean", "default": false,
                        "description": "Show the scene in a window while it runs (slower; the score gets a caveat)"
                    }
                }
            }),
            default_params: json!({
                "api": "d3d12", "width": DEFAULT_WIDTH, "height": DEFAULT_HEIGHT, "objects": DEFAULT_OBJECTS,
                "detail": DEFAULT_DETAIL, "rays": DEFAULT_RAYS, "target_ms": DEFAULT_TARGET_MS, "device": -1,
                "visible": false
            }),
            ops_unit: "ray".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        #[cfg(windows)]
        let dx: Option<fn() -> Box<dyn Workload>> = Some(|| Box::new(Rt::<crate::d3d12::Dx> { state: None }));
        #[cfg(not(windows))]
        let dx: Option<fn() -> Box<dyn Workload>> = None;
        Box::new(ApiSwitch::new(|| Box::new(Rt::<vk::Gpu> { state: None }), dx))
    }
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    width: u64,
    height: u64,
    objects: u64,
    detail: u64,
    rays: u64,
    target_ms: u64,
    device: i64,
    visible: bool,
}

fn parse(params: &Value) -> Result<Params, WlError> {
    Ok(Params {
        width: param_u64(params, "width", DEFAULT_WIDTH, MIN_WIDTH, MAX_WIDTH)?,
        height: param_u64(params, "height", DEFAULT_HEIGHT, MIN_HEIGHT, MAX_HEIGHT)?,
        objects: param_u64(params, "objects", DEFAULT_OBJECTS, 1, MAX_OBJECTS)?,
        detail: param_u64(params, "detail", DEFAULT_DETAIL, MIN_DETAIL, MAX_DETAIL)?,
        rays: param_u64(params, "rays", DEFAULT_RAYS, 1, MAX_RAYS)?,
        target_ms: param_u64(params, "target_ms", DEFAULT_TARGET_MS, 10, MAX_TARGET_MS)?,
        device: param_i64(params, "device", -1, -1, 15)?,
        visible: param_bool(params, "visible", false)?,
    })
}

/// The 32-byte push block: width, height, rays, threads (= groups_x * 64 of the dispatch; the shader's grid-stride
/// step), ext_x, ext_y (f32 bits), stride, flags (bit0 = count primary hits into stats[0]).
fn push_block(p: &Params, threads: u32, ext_x: f32, ext_y: f32, stride: u32, flags: u32) -> [u8; PUSH_BYTES as usize] {
    debug_assert!(threads > 0, "a zero thread count would make the shader step 0");
    debug_assert!(stride > 0, "a zero pixel stride would make the shader step 0");
    // Every param is bounded by the limits above.
    let words = [p.width as u32, p.height as u32, p.rays as u32, threads, ext_x.to_bits(), ext_y.to_bits(), stride, flags];
    let mut b = [0u8; PUSH_BYTES as usize];
    for (i, w) in words.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    b
}

/// A torus in the XY plane (hole axis Z): `detail` major x `detail` minor segments, wrap-around indices.
/// Returns (xyz vertices, triangle indices); `detail * detail` vertices and `2 * detail * detail` triangles.
fn torus(detail: u32) -> (Vec<f32>, Vec<u32>) {
    let d = detail;
    let mut verts = Vec::with_capacity((d * d * 3) as usize);
    for i in 0..d {
        let u = std::f64::consts::TAU * f64::from(i) / f64::from(d);
        for j in 0..d {
            let v = std::f64::consts::TAU * f64::from(j) / f64::from(d);
            let ring = MAJOR_R + MINOR_R * v.cos();
            verts.extend([(ring * u.cos()) as f32, (ring * u.sin()) as f32, (MINOR_R * v.sin()) as f32]);
        }
    }
    let at = |i: u32, j: u32| (i % d) * d + (j % d);
    let mut idx = Vec::with_capacity((d * d * 6) as usize);
    for i in 0..d {
        for j in 0..d {
            let (a, b, c, e) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            idx.extend([a, b, c, a, c, e]);
        }
    }
    (verts, idx)
}

/// `objects` instances on a `grid` x `grid` square grid (row-major, spacing 3), each with a pseudo-random rotation
/// Rx(a) * Ry(b); `custom_index` = instance number.
fn instances(objects: u32, grid: u32) -> Vec<AccelInstance> {
    let mut state = INSTANCE_SEED;
    let mut angle = || (xorshift64star(&mut state) >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU;
    let half = f64::from(grid - 1) * SPACING / 2.0;
    (0..objects)
        .map(|i| {
            let (gx, gy) = (i % grid, i / grid);
            let (a, b) = (angle(), angle());
            let (sa, ca, sb, cb) = (a.sin(), a.cos(), b.sin(), b.cos());
            let t = [f64::from(gx) * SPACING - half, f64::from(gy) * SPACING - half, 0.0];
            let rows = [[cb, 0.0, sb], [sa * sb, ca, -sa * cb], [-ca * sb, sa, ca * cb]];
            let mut transform = [0f32; 12];
            for (r, row) in rows.iter().enumerate() {
                transform[r * 4..r * 4 + 3].copy_from_slice(&row.map(|v| v as f32));
                transform[r * 4 + 3] = t[r] as f32;
            }
            AccelInstance { transform, custom_index: i }
        })
        .collect()
}

/// Pixels a calibration step with pixel stride `stride` processes.
fn sampled_pixels(total: u64, stride: u32) -> u64 {
    total.div_ceil(u64::from(stride))
}

/// Workgroups for `pixels` threads.
fn groups_for(pixels: u64) -> u64 {
    pixels.div_ceil(GROUP)
}

/// Predicted milliseconds of the next calibration step from the measured one (cost proportional to pixels).
fn predict_next_ms(ms: f64, pixels_cur: u64, pixels_next: u64) -> f64 {
    ms * pixels_next as f64 / pixels_cur.max(1) as f64
}

/// Frames that fill `target_ms` at `per_frame_ms` each, clamped to 1..=MAX_FRAMES.
fn frames_for(target_ms: u64, per_frame_ms: f64) -> u32 {
    (target_ms as f64 / per_frame_ms.max(1e-6)).round().clamp(1.0, MAX_FRAMES) as u32
}

/// Median of `v` (mean of the two middle values for an even count); `v` is not empty.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Whether the device has switched to its fast state. `samples` are per-frame ms in order. False until there are
/// WARMUP_BASE_N + WARMUP_RECENT_N of them; then true iff each of the last WARMUP_RECENT_N is below WARMUP_DROP x the
/// median of the first WARMUP_BASE_N.
fn warmup_switched(samples: &[f64]) -> bool {
    if samples.len() < WARMUP_BASE_N + WARMUP_RECENT_N {
        return false;
    }
    let base = median(samples[..WARMUP_BASE_N].to_vec());
    samples[samples.len() - WARMUP_RECENT_N..].iter().all(|&s| s < WARMUP_DROP * base)
}

/// Whether a warm-up is done: `warmup_switched`, or (with a `fast_bound`) each of the last WARMUP_RECENT_N samples is
/// below it, so a device that is already fast ends the second warm-up without a slow baseline to drop from.
fn warmup_done(samples: &[f64], fast_bound: Option<f64>) -> bool {
    warmup_switched(samples)
        || fast_bound.is_some_and(|b| {
            samples.len() >= WARMUP_RECENT_N && samples[samples.len() - WARMUP_RECENT_N..].iter().all(|&s| s < b)
        })
}

/// The re-sized frames per submit after the speed-up: `frames_for(target_ms, fast_ms)` when that is above `current`
/// (F never shrinks).
fn resized_frames(current: u32, target_ms: u64, fast_ms: f64) -> Option<u32> {
    let f = frames_for(target_ms, fast_ms);
    (f > current).then_some(f)
}

/// Longest warm-up for a `target_ms`-sized submit.
fn warmup_cap(target_ms: u64) -> Duration {
    WARMUP_CAP_FIXED + Duration::from_millis(target_ms.saturating_mul(u64::from(WARMUP_CAP_SUBMITS)))
}

/// Result of one `warm_up` call: whether the device switched, the seconds spent, and the median per-frame ms of the
/// last WARMUP_RECENT_N samples (Some only when switched).
#[derive(Debug, Clone, Copy)]
struct WarmUp {
    switched: bool,
    secs: f64,
    fast_ms: Option<f64>,
}

/// What prepare's warm-up did (tests and diagnostics): the first warm-up, the re-size (old F, new F) with the median
/// per-frame ms of its confirm submits, and the second warm-up when the device fell back.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
struct WarmUpLog {
    first: WarmUp,
    resize: Option<(u32, u32)>,
    confirm_ms: Option<f64>,
    second: Option<WarmUp>,
}

/// Number of differing words.
fn count_diff(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Trace only.
    Calibrate,
    /// Trace, then the frame (and the stats words) copied to the readback buffers.
    CopyOut,
    /// Trace, then the GPU check pass against the golden; the report is copied to its readback buffer.
    Check,
}

/// The window and the resources of the untimed display frame (visible mode): its own kernel over the same TLAS and its
/// own pixel buffer, so the checked stress pass is never touched.
struct Visible<B: GpuBackend> {
    display: B::Display,
    kernel: B::Kernel,
    /// RGBA8 pixels, `pitch` words per row (device-local).
    pixels: B::Buffer,
    pitch: u32,
    /// Animation frame (the light angle), one per displayed batch.
    frame: u32,
    /// Dispatch size of the display pass (capped like the stress pass).
    groups_x: u32,
    meter: FpsMeter,
    /// Display frames actually presented (not skipped because the window was closed or minimized).
    shown: u64,
}

/// Everything prepare creates. `gpu` is declared first so it drops (and idles the device) before the rest; the
/// acceleration structure is owned by `kernel` (and, in visible mode, also by `visible.kernel`).
struct Prepared<B: GpuBackend> {
    gpu: B,
    /// Declared right after `gpu`, so the window goes down after the device is idle.
    visible: Option<Visible<B>>,
    kernel: B::Kernel,
    eq: EqCheck<B>,
    out: B::Buffer,
    golden: B::Buffer,
    stats: B::Buffer,
    readback: B::Buffer,
    stats_rb: B::Buffer,
    params: Params,
    /// The device's workgroup-count limit (dispatches are capped to it; the shader grid-strides the rest).
    max_groups: u32,
    ext_x: f32,
    ext_y: f32,
    pixels: u64,
    frames: u32,
    /// Triangles in the scene (per-torus count x objects).
    triangles: u64,
    timeout: Duration,
    pending_errors: u64,
    first: Option<String>,
    /// Percentage of primary rays that hit the scene (prepare's empty-scene guard).
    hit_pct: f64,
    /// What prepare's warm-up did; None when no warm-up ran (the device does not need one).
    #[cfg_attr(not(test), allow(dead_code))]
    warmup: Option<WarmUpLog>,
    /// Check submits so far (STRESSBENCH_RAY_DIAG log/dump numbering).
    diag_seq: u64,
    /// Failure dumps written so far (STRESSBENCH_RAY_DIAG=dump, capped).
    diag_dumps: u32,
}

/// STRESSBENCH_RAY_DIAG=dump: write `words` as raw little-endian u32; a failure is logged, never propagated.
fn diag_write(path: &std::path::Path, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Err(e) = std::fs::write(path, bytes) {
        eprintln!("RAYDIAG dump failed: {e}");
    }
}

impl<B: GpuBackend> Prepared<B> {
    /// One submit of `frames` frames; `stride` > 1 samples every stride-th pixel (calibration only). Returns the GPU
    /// ns of the dispatches if timestamps exist.
    fn submit(&mut self, frames: u32, mode: Mode, flags: u32, stride: u32) -> Result<Option<f64>, WlError> {
        // Capped at the device limit; the shader's grid-stride loop covers the remaining pixels. groups_x >= 1 since
        // pixels >= 64 * 64 and max_groups >= 1; threads <= max_groups * 64 or <= pixels + 63, so it fits u32.
        let groups_x = u32::try_from(groups_for(sampled_pixels(self.pixels, stride)).min(u64::from(self.max_groups)))
            .map_err(|_| WlError::new(ErrorKind::Internal, "group count exceeds u32"))?;
        let threads = groups_x * GROUP as u32;
        let push = push_block(&self.params, threads, self.ext_x, self.ext_y, stride, flags);
        let bufs = [&self.out, &self.stats];
        let stress = Pass {
            kernel: &self.kernel,
            buffers: &bufs,
            push: &push,
            groups_x,
            dispatches: frames,
            frame_times: matches!(mode, Mode::Check) && frames <= MAX_TIMED_FRAMES,
        };
        match mode {
            Mode::Calibrate => {
                let job = Job { zero: &bufs, copies_in: &[], stress, check: None, copies_out: &[] };
                self.gpu.run(&job, self.timeout)
            }
            Mode::CopyOut => {
                let outs = [
                    BufCopy { src: &self.out, dst: &self.readback },
                    BufCopy { src: &self.stats, dst: &self.stats_rb },
                ];
                let job = Job { zero: &bufs, copies_in: &[], stress, check: None, copies_out: &outs };
                self.gpu.run(&job, self.timeout)
            }
            Mode::Check => {
                let eqb = self.eq.bindings(&self.out, &self.golden)?;
                let zero = [&self.out, &self.stats, self.eq.report_buffer()];
                let outs = [self.eq.readback_copy()];
                let job = Job {
                    zero: &zero,
                    copies_in: &[],
                    stress,
                    check: Some(self.eq.pass(&eqb)),
                    copies_out: &outs,
                };
                self.gpu.run(&job, self.timeout)
            }
        }
    }

    /// Milliseconds for a calibration submit: GPU time when available, else wall clock.
    fn ms(&mut self, frames: u32, stride: u32) -> Result<f64, WlError> {
        let t0 = Instant::now();
        let ns = self.submit(frames, Mode::Calibrate, 0, stride)?;
        Ok(ns.map_or(t0.elapsed().as_secs_f64() * 1e3, |n| n / 1e6))
    }

    /// Frames per submit. Ramps the sampled pixel count x8 per step so legal-but-huge parameters give a Config error,
    /// never a GPU hang: no submit is run when the prediction from the previous step (or a measurement) exceeds
    /// MAX_SUBMIT_MS per frame.
    ///
    /// The 4-frame estimate under-reads sustained per-frame cost (the first frame is cheap, and on NVIDIA D3D12
    /// submits started within ~12 ms of the process's first trace-PSO creation run ~25% faster and stay fast to
    /// their end). So ~SETTLE_SUBMIT_MS submits are repeated until two consecutive per-frame readings agree within
    /// SETTLE_TOL (at most SETTLE_MAX), then F is scaled to target_ms.
    fn calibrate_frames(&mut self, target_ms: u64) -> Result<u32, WlError> {
        let (w, h, rays) = (self.params.width, self.params.height, self.params.rays);
        let too_slow = |est: f64| {
            WlError::new(
                ErrorKind::Config,
                format!(
                "estimated {est:.0} ms per frame at {w}x{h} x {rays} rays; lower width/height, objects, detail or rays"
            ),
            )
        };
        // Cold first submits are slow on some drivers: a discarded warm-up.
        self.submit(1, Mode::Calibrate, 0, RAMP_STRIDES[0])?;
        let mut ms = 0.0;
        for (k, &s) in RAMP_STRIDES.iter().enumerate() {
            ms = self.ms(1, s)?;
            if let Some(&next) = RAMP_STRIDES.get(k + 1) {
                let est = predict_next_ms(ms, sampled_pixels(self.pixels, s), sampled_pixels(self.pixels, next));
                if est > MAX_SUBMIT_MS {
                    return Err(too_slow(est));
                }
            }
        }
        // The prediction assumes uniform per-pixel cost, which is not true: check what was measured.
        if ms > MAX_SUBMIT_MS {
            return Err(too_slow(ms));
        }
        let ms4 = self.ms(4, 1)? / 4.0;
        if ms4 > MAX_SUBMIT_MS {
            return Err(too_slow(ms4));
        }
        let mut per_est = ms4;
        let mut prev: Option<f64> = None;
        for _ in 0..SETTLE_MAX {
            let n = frames_for(SETTLE_SUBMIT_MS, per_est);
            if n <= 4 {
                break;
            }
            let per = self.ms(n, 1)? / f64::from(n);
            if let Some(p) = prev
                && ((per - p) / p).abs() <= SETTLE_TOL
            {
                return Ok(frames_for(target_ms, per));
            }
            prev = Some(per);
            per_est = per;
        }
        Ok(frames_for(target_ms, per_est))
    }

    /// run_iteration's job: one Check submit at `self.frames`, then the EqCheck read. Mismatches go to `pending_errors`
    /// / `first`. Returns the submit's GPU ns (None without timestamps).
    fn check_submit(&mut self) -> Result<Option<f64>, WlError> {
        let ns = self.submit(self.frames, Mode::Check, 0, 1)?;
        let report = self.eq.read(&self.gpu)?;
        self.diag_seq += 1;
        if diag::on("log") {
            let ms = ns.map_or_else(|| "na".to_string(), |n| format!("{:.4}", n / 1e6 / f64::from(self.frames)));
            eprintln!("RAYDIAG seq={} F={} ms_per_frame={} count={}", self.diag_seq, self.frames, ms, report.count);
        }
        if report.count > 0 {
            self.pending_errors = self.pending_errors.saturating_add(u64::from(report.count));
            if self.first.is_none() {
                self.first = Some(describe_report(&report));
            }
            if diag::on("dump") && self.diag_dumps < 3 {
                self.diag_dump(report.count)?;
            }
        }
        Ok(ns)
    }

    /// STRESSBENCH_RAY_DIAG=dump: write the failing frame (`out`, still intact: the check pass only reads it) and, for
    /// the first dump, the golden frame as raw little-endian u32 files. File errors are logged, GPU errors propagate.
    fn diag_dump(&mut self, count: u32) -> Result<(), WlError> {
        let dir = diag::dir();
        let mut words = vec![0u32; self.pixels as usize];
        self.gpu.transfer(&[], &[BufCopy { src: &self.out, dst: &self.readback }], self.timeout)?;
        self.gpu.read(&self.readback, &mut words)?;
        let path = dir.join(format!("ray_got_{}.bin", self.diag_seq));
        diag_write(&path, &words);
        if self.diag_dumps == 0 {
            self.gpu.transfer(&[], &[BufCopy { src: &self.golden, dst: &self.readback }], self.timeout)?;
            self.gpu.read(&self.readback, &mut words)?;
            diag_write(&dir.join("ray_golden.bin"), &words);
        }
        self.diag_dumps += 1;
        eprintln!("RAYDIAG dump seq={} count={} file={}", self.diag_seq, count, path.display());
        if diag::on("dump1") {
            // Overwrites `out` (the got dump is already taken; the next check submit zero-fills it again).
            self.diag_one_frame(&dir.join(format!("ray_b1_{}.bin", self.diag_seq)))?;
            eprintln!("RAYDIAG dump1 seq={}", self.diag_seq);
        }
        Ok(())
    }

    /// STRESSBENCH_RAY_DIAG=dump1: a 1-frame CopyOut submit (no check pass), its pixels written to `path`.
    fn diag_one_frame(&mut self, path: &std::path::Path) -> Result<(), WlError> {
        self.submit(1, Mode::CopyOut, 0, 1)?;
        let mut words = vec![0u32; self.pixels as usize];
        self.gpu.read(&self.readback, &mut words)?;
        diag_write(path, &words);
        Ok(())
    }

    /// One `check_submit` and its per-frame ms: GPU time when available, else wall clock.
    fn timed_check_submit(&mut self) -> Result<f64, WlError> {
        let t0 = Instant::now();
        let ns = self.check_submit()?;
        Ok(ns.map_or(t0.elapsed().as_secs_f64() * 1e3, |n| n / 1e6) / f64::from(self.frames))
    }

    /// Warm-up (see `GpuBackend::rt_needs_warmup`): runs `check_submit` (the measured job itself, unmeasured) until the
    /// per-frame cost drops (`warmup_done`, with `fast_bound`) or `deadline` passes. Stops early with switched = false
    /// when `cancel` is cancelled. Mismatches stay in `pending_errors` for the first verify; a device error or timeout
    /// propagates.
    fn warm_up(&mut self, deadline: Instant, fast_bound: Option<f64>, cancel: &CancelToken) -> Result<WarmUp, WlError> {
        let start = Instant::now();
        let mut samples: Vec<f64> = Vec::with_capacity(1024);
        loop {
            if Instant::now() >= deadline || cancel.is_cancelled() {
                return Ok(WarmUp { switched: false, secs: start.elapsed().as_secs_f64(), fast_ms: None });
            }
            samples.push(self.timed_check_submit()?);
            if warmup_done(&samples, fast_bound) {
                let fast_ms = median(samples[samples.len() - WARMUP_RECENT_N..].to_vec());
                return Ok(WarmUp { switched: true, secs: start.elapsed().as_secs_f64(), fast_ms: Some(fast_ms) });
            }
        }
    }

    /// Golden: two identical full runs must agree bit-for-bit; it then lives only in GPU memory. Depends on
    /// `self.frames` (the trace shader chains frames), so it is rebuilt whenever F changes.
    fn build_golden(&mut self) -> Result<(), WlError> {
        let n = self.pixels as u32 as usize;
        let mut a = vec![0u32; n];
        let mut b = vec![0u32; n];
        self.submit(self.frames, Mode::CopyOut, 0, 1)?;
        self.gpu.read(&self.readback, &mut a)?;
        self.submit(self.frames, Mode::CopyOut, 0, 1)?;
        self.gpu.read(&self.readback, &mut b)?;
        let k = count_diff(&a, &b);
        if k > 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("GPU ray-query frame not deterministic in prepare: {k} of {n} pixels differ"),
            ));
        }
        // Device->Device copy of the second run's frame (`out` still holds it): no CPU copy of the golden.
        self.gpu.transfer(&[], &[BufCopy { src: &self.out, dst: &self.golden }], self.timeout)?;
        drop((a, b));

        // Self-test: the check pass must find no mismatch against the fresh golden.
        self.submit(self.frames, Mode::Check, 0, 1)?;
        let r = self.eq.read(&self.gpu)?;
        if r.count != 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("rt check self-test failed: {}", describe_report(&r)),
            ));
        }
        Ok(())
    }

    /// Visible mode: builds the display kernel, the pixel buffer and the window, and presents one frame (a smoke test:
    /// any error fails prepare). `accel` is the scene's TLAS.
    fn open_visible(&mut self, accel: Arc<B::Accel>) -> Result<Visible<B>, WlError> {
        let (w, h) = (self.params.width as u32, self.params.height as u32);
        // Rows are padded to 64 words so the row pitch in bytes is a multiple of 256 (D3D12 copy alignment).
        let pitch = w.div_ceil(64) * 64;
        let bytes = u64::from(pitch) * u64::from(h) * 4;
        let limit = self.gpu.caps().max_storage_buffer_range;
        if bytes > u64::from(limit) {
            return Err(WlError::new(
                ErrorKind::Config,
                format!("visible mode: the {w}x{h} display buffer ({bytes} bytes) exceeds maxStorageBufferRange ({limit})"),
            ));
        }
        let groups_x = u32::try_from(groups_for(self.pixels).min(u64::from(self.max_groups)))
            .map_err(|_| WlError::new(ErrorKind::Internal, "group count exceeds u32"))?;
        let kernel = self.gpu.rt_kernel(&DISPLAY, DISPLAY_PUSH_BYTES, accel)?;
        let pixels = self.gpu.buffer(bytes, BufKind::Device)?;
        let title = ray_title(B::API_NAME, w, h, self.params.rays as u32, None);
        let display = self.gpu.display(&title, w, h)?;
        let mut v = Visible { display, kernel, pixels, pitch, frame: 0, groups_x, meter: FpsMeter::new(), shown: 0 };
        self.show(&mut v)?;
        Ok(v)
    }

    /// Presents one display frame of `v` (one dispatch of rt_display, then the pixels to the window).
    fn show(&mut self, v: &mut Visible<B>) -> Result<(), WlError> {
        let (w, h) = (self.params.width as u32, self.params.height as u32);
        let words = [
            w,
            h,
            v.pitch,
            v.groups_x * GROUP as u32,
            self.ext_x.to_bits(),
            self.ext_y.to_bits(),
            v.frame,
            0,
        ];
        let mut push = [0u8; DISPLAY_PUSH_BYTES as usize];
        for (i, word) in words.iter().enumerate() {
            push[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let bufs = [&v.pixels];
        let pass = Pass {
            kernel: &v.kernel,
            buffers: &bufs,
            push: &push,
            groups_x: v.groups_x,
            dispatches: 1,
            frame_times: false,
        };
        if diag::on("dispjob") {
            // STRESSBENCH_RAY_DIAG=dispjob: the display kernel as a plain job; no acquire, copy, blit or present.
            let job = Job { zero: &[], copies_in: &[], stress: pass, check: None, copies_out: &[] };
            self.gpu.run(&job, self.timeout)?;
            v.frame = v.frame.wrapping_add(1);
            return Ok(());
        }
        let frame = DisplayFrame::Compute { pass, pixels: &v.pixels, pitch: v.pitch, width: w, height: h };
        if self.gpu.present(&mut v.display, &frame, self.timeout)? {
            v.shown += 1;
        }
        v.frame = v.frame.wrapping_add(1);
        Ok(())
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

struct Rt<B: GpuBackend> {
    state: Option<Prepared<B>>,
}

impl<B: GpuBackend> Workload for Rt<B> {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let pr = parse(params)?;
        let timeout = Duration::from_millis((20 * pr.target_ms).max(2000));
        let dev = u32::try_from(pr.device).ok();
        let mut gpu = if pr.visible {
            B::open_present(dev, QueueNeed::RayQuery)?
        } else {
            B::open_with(dev, QueueNeed::RayQuery)?
        };
        let cfg = |m: String| WlError::new(ErrorKind::Config, m);
        let pixels = pr.width * pr.height;
        let info = gpu.caps();
        let bytes = pixels * 4;
        if bytes > u64::from(info.max_storage_buffer_range) {
            return Err(cfg(format!(
                "{}x{} image ({bytes} bytes) exceeds the device maxStorageBufferRange ({})",
                pr.width, pr.height, info.max_storage_buffer_range
            )));
        }

        // Every value is bounded by the parameter limits.
        let (objects, detail) = (pr.objects as u32, pr.detail as u32);
        let grid = (f64::from(objects).sqrt().ceil() as u32).max(1);
        let ext_x = grid as f32 * SPACING as f32;
        let ext_y = ext_x * pr.height as f32 / pr.width as f32;
        let (verts, idx) = torus(detail);
        let accel = gpu.build_accel(
            &Mesh { vertices: &verts, indices: &idx },
            &instances(objects, grid),
            timeout,
        )?;
        let triangles = accel.triangles() * u64::from(objects);
        drop((verts, idx));
        let words = pixels as u32;
        // Visible mode keeps a second reference for the display kernel; otherwise nothing is kept.
        let display_accel = pr.visible.then(|| Arc::clone(&accel));
        let kernel = gpu.rt_kernel(&TRACE, PUSH_BYTES, accel)?;
        let out = gpu.buffer(bytes, BufKind::Device)?;
        let golden = gpu.buffer(bytes, BufKind::Device)?;
        let stats = gpu.buffer(16, BufKind::Device)?;
        let readback = gpu.buffer(bytes, BufKind::Readback)?;
        let stats_rb = gpu.buffer(16, BufKind::Readback)?;
        let eq = EqCheck::new(&gpu, words, MAX_RECORDS)?;

        let target_ms = pr.target_ms;
        let mut p = Prepared {
            gpu,
            visible: None,
            kernel,
            eq,
            out,
            golden,
            stats,
            readback,
            stats_rb,
            params: pr,
            max_groups: info.max_group_count_x,
            ext_x,
            ext_y,
            pixels,
            frames: 1,
            triangles,
            timeout,
            pending_errors: 0,
            first: None,
            hit_pct: 0.0,
            warmup: None,
            diag_seq: 0,
            diag_dumps: 0,
        };
        p.frames = p.calibrate_frames(target_ms)?;

        // Empty-scene guard: one full-resolution frame counting primary hits.
        p.submit(1, Mode::CopyOut, 1, 1)?;
        let mut st = [0u32; 4];
        p.gpu.read(&p.stats_rb, &mut st)?;
        if st[0] == 0 {
            return Err(cfg(
                "rt scene missed every primary ray at these width/height/objects; raise objects or use a squarer \
                 aspect"
                    .into(),
            ));
        }
        p.hit_pct = f64::from(st[0]) * 100.0 / pixels as f64;

        p.build_golden()?;
        if diag::on("dump1") {
            p.diag_one_frame(&diag::dir().join("ray_a1.bin"))?;
        }
        if let Some(accel) = display_accel {
            let v = p.open_visible(accel)?;
            p.visible = Some(v);
        }
        if diag::on("log") {
            eprintln!(
                "RAYDIAG phase=golden-built F={} hit_pct={:.3} visible={}",
                p.frames,
                p.hit_pct,
                p.visible.is_some()
            );
        }
        // Devices that start slow (NVIDIA Vulkan): the last GPU work is the measured job itself (see RtFactory). The
        // visible window has its own message-pump thread, so it stays responsive meanwhile. frame_ns is cleared by
        // every submit, so the first iteration's frame times carry no warm-up frames. F was sized on the slow cost, so
        // once the device is fast it is re-sized on the fast cost (golden rebuilt, RESIZE_CONFIRM_N check submits to
        // confirm the device stayed fast; if it fell back, one more warm-up). One deadline covers all of it. Not in
        // visible mode: there the larger F made a pre-existing visible-mode verify failure far more frequent.
        if p.gpu.rt_needs_warmup() && !diag::on("nowarm") {
            let deadline = Instant::now() + warmup_cap(target_ms);
            let first = p.warm_up(deadline, None, &ctx.cancel)?;
            let mut log = WarmUpLog { first, resize: None, confirm_ms: None, second: None };
            let time_left = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
            if let Some(fast_ms) = first.fast_ms
                && first.switched
                && p.visible.is_none()
                && !diag::on("noresize")
                && !ctx.cancel.is_cancelled()
                && time_left >= first.secs
                && let Some(f) = resized_frames(p.frames, target_ms, fast_ms)
            {
                let old = p.frames;
                p.frames = f;
                p.build_golden()?;
                let mut confirm = Vec::with_capacity(RESIZE_CONFIRM_N);
                while confirm.len() < RESIZE_CONFIRM_N && !ctx.cancel.is_cancelled() {
                    confirm.push(p.timed_check_submit()?);
                }
                log.resize = Some((old, f));
                if !confirm.is_empty() {
                    let m = median(confirm);
                    log.confirm_ms = Some(m);
                    if m >= fast_ms / WARMUP_DROP && !ctx.cancel.is_cancelled() {
                        log.second = Some(p.warm_up(deadline, Some(fast_ms / WARMUP_DROP), &ctx.cancel)?);
                    }
                }
            }
            if diag::on("regolden") && p.visible.is_some() {
                p.build_golden()?;
            }
            p.warmup = Some(log);
            #[cfg(test)]
            eprintln!("gpu.ray prepare: F {} (warm-up log {:?})", p.frames, log);
        }
        if diag::on("log") {
            eprintln!("RAYDIAG phase=prepare-done F={} seq={}", p.frames, p.diag_seq);
        }
        self.state = Some(p);
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let start = Instant::now();
        let p = self.state.as_mut().ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let ns = p.check_submit()?;
        let ops = p.pixels.saturating_mul(p.params.rays).saturating_mul(u64::from(p.frames));
        let mut extra = Vec::new();
        if let Some(ns) = ns {
            extra.push(Metric { name: "gpu_ms".into(), unit: "ms".into(), value: ns / 1e6 });
        }
        extra.push(Metric { name: "frames".into(), unit: "count".into(), value: f64::from(p.frames) });
        extra.push(Metric { name: "triangles".into(), unit: "count".into(), value: p.triangles as f64 });
        extra.push(Metric { name: "hit_pct".into(), unit: "%".into(), value: p.hit_pct });
        extra.extend(workload_api::frametime::encode(p.gpu.frame_ns()));
        // Visible mode: one untimed display frame after the measured and checked pass (frame_ns was read above).
        if let Some(mut v) = p.visible.take() {
            let shown = if diag::on("noshow") { Ok(()) } else { p.show(&mut v) };
            // STRESSBENCH_RAY_DIAG=prime: one unchecked single-frame trace submit after the display frame.
            let primed = if diag::on("prime") { p.submit(1, Mode::Calibrate, 0, 1).map(|_| ()) } else { Ok(()) };
            let fps = v.meter.tick(start, p.frames);
            let (w, h, rays) = (p.params.width as u32, p.params.height as u32, p.params.rays as u32);
            let title = ray_title(B::API_NAME, w, h, rays, Some(fps));
            B::set_display_title(&v.display, &title);
            p.visible = Some(v);
            shown?;
            primed?;
        }
        Ok(IterationResult { ops, bytes: 0, extra })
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
            detail: format!("{errors} mismatching pixels vs GPU-resident golden frame; {first}"),
        }
    }

    fn teardown(&mut self) {
        self.state = None;
    }

    fn describe(&self) -> Option<Value> {
        Some(self.state.as_ref()?.gpu.describe())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Duration = Duration::from_secs(10);

    #[test]
    fn trace_dxil_is_signed_container() {
        crate::backend::check_dxil(TRACE.dxil).unwrap();
    }

    #[test]
    fn display_dxil_is_signed_container() {
        crate::backend::check_dxil(DISPLAY.dxil).unwrap();
    }

    #[test]
    fn max_frames_fits_timed_frames() {
        assert!(MAX_FRAMES as u32 <= MAX_TIMED_FRAMES);
    }

    #[test]
    fn frames_for_rounds_and_clamps() {
        assert_eq!(frames_for(100, 0.742), 135);
        assert_eq!(frames_for(100, 0.592), 169);
        assert_eq!(frames_for(100, 100.0), 1);
        assert_eq!(frames_for(10, 1000.0), 1);
        assert_eq!(frames_for(2000, 0.0001), 4096);
        assert_eq!(frames_for(100, 0.0), 4096);
        assert_eq!(frames_for(100, -1.0), 4096);
    }

    /// `slow` samples of 2.85 ms, then `fast` samples of 1.90 ms.
    fn step(slow: usize, fast: usize) -> Vec<f64> {
        let mut v = vec![2.85; slow];
        v.extend(std::iter::repeat_n(1.90, fast));
        v
    }

    #[test]
    fn warmup_switched_false_on_flat_series() {
        assert!(!warmup_switched(&vec![2.85; 500]));
    }

    #[test]
    fn warmup_switched_true_only_once_the_recent_window_is_fast() {
        assert!(!warmup_switched(&step(50, WARMUP_RECENT_N - 1)));
        assert!(warmup_switched(&step(50, WARMUP_RECENT_N)));
        assert!(warmup_switched(&step(50, 60)));
    }

    #[test]
    fn warmup_switched_false_with_fewer_than_base_plus_recent_samples() {
        assert!(!warmup_switched(&[]));
        assert!(!warmup_switched(&step(WARMUP_BASE_N, WARMUP_RECENT_N - 1)));
        assert!(warmup_switched(&step(WARMUP_BASE_N, WARMUP_RECENT_N)));
    }

    #[test]
    fn warmup_switched_false_on_a_ten_percent_dip() {
        let mut v = vec![2.85; 50];
        v.extend(vec![2.6; 50]);
        assert!(!warmup_switched(&v));
    }

    #[test]
    fn warmup_switched_false_on_one_fast_outlier() {
        let mut v = vec![2.85; 50];
        v[40] = 1.0;
        v.push(1.0);
        assert!(!warmup_switched(&v));
    }

    #[test]
    fn warmup_cap_scales_with_target_ms() {
        assert_eq!(warmup_cap(100), Duration::from_secs(17));
        assert_eq!(warmup_cap(400), Duration::from_secs(32));
    }

    #[test]
    fn resized_frames_only_grows() {
        assert_eq!(resized_frames(53, 100, 1.90), None);
        assert_eq!(resized_frames(60, 100, 2.85), None);
        assert_eq!(resized_frames(35, 100, 1.90), Some(53));
    }

    #[test]
    fn warmup_done_with_fast_bound_accepts_an_already_fast_series() {
        let fast = vec![1.90; WARMUP_RECENT_N];
        assert!(warmup_done(&fast, Some(2.3)));
        assert!(!warmup_done(&fast[..WARMUP_RECENT_N - 1], Some(2.3)));
        assert!(!warmup_done(&vec![1.90; 50], None));
        assert!(!warmup_done(&vec![2.85; 50], Some(2.3)));
        assert!(warmup_done(&step(50, WARMUP_RECENT_N), None));
    }

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
    }

    fn prepared<B: GpuBackend>(w: &mut Rt<B>) -> &mut Prepared<B> {
        w.state.as_mut().expect("prepared")
    }

    const SMALL: fn() -> Value = || json!({ "width": 256, "height": 256, "objects": 16, "detail": 16, "target_ms": 20 });

    /// One full-resolution CopyOut frame (frames 1, stride 1) read back from the device.
    fn one_frame<B: GpuBackend>(p: &mut Prepared<B>) -> Vec<u32> {
        let mut out = vec![0u32; p.pixels as usize];
        p.submit(1, Mode::CopyOut, 0, 1).expect("submit");
        p.gpu.read(&p.readback, &mut out).expect("read");
        out
    }

    /// Capped-path equivalence: the frame with the device's real group limit must be bit-identical to the frame
    /// with a tiny cap (5 groups = 320 threads), which makes the shader grid-stride ~205 times (catches missed AND
    /// double-processed pixels). Returns the (uncapped) frame and its hit_pct.
    fn capped_equivalence<B: GpuBackend>() -> (Vec<u32>, f64) {
        let c = ctx();
        let mut w = Rt::<B> { state: None };
        w.prepare(&c, &SMALL()).expect("prepare");
        let p = prepared(&mut w);
        let full = one_frame(p);
        let real_cap = p.max_groups;
        p.max_groups = 5;
        let capped = one_frame(p);
        p.max_groups = real_cap;
        assert_eq!(count_diff(&full, &capped), 0, "capped frame differs from the uncapped frame");
        let pct = p.hit_pct;
        w.teardown();
        (full, pct)
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn capped_frame_equals_uncapped_vulkan() {
        let (_, pct) = capped_equivalence::<vk::Gpu>();
        println!("vulkan 256x256 small: hit_pct {pct:.1}");
    }

    #[test]
    fn parse_defaults() {
        let p = parse(&json!({})).unwrap();
        assert_eq!(
            p,
            Params {
                width: 1920,
                height: 1080,
                objects: 4096,
                detail: 64,
                rays: 15,
                target_ms: 100,
                device: -1,
                visible: false
            }
        );
        let d = RtFactory.descriptor();
        assert_eq!(parse(&d.default_params).unwrap(), p);
    }

    #[test]
    fn parse_rejects_bad_values() {
        for bad in [
            json!({ "width": 63 }),
            json!({ "width": 7681 }),
            json!({ "height": 63 }),
            json!({ "height": 4321 }),
            json!({ "objects": 0 }),
            json!({ "objects": 262_145 }),
            json!({ "detail": 2 }),
            json!({ "detail": 513 }),
            json!({ "rays": 0 }),
            json!({ "rays": 65 }),
            json!({ "target_ms": 9 }),
            json!({ "target_ms": 2001 }),
            json!({ "device": -2 }),
            json!({ "device": 16 }),
            json!({ "visible": 1 }),
            json!({ "visible": "yes" }),
            json!({ "bogus": 1 }),
        ] {
            let r = parse(&bad);
            // Unknown keys are rejected by the engine's schema validation; parse itself ignores them.
            if bad.get("bogus").is_some() {
                assert!(r.is_ok());
                let d = RtFactory.descriptor();
                let v = jsonschema::validator_for(&d.params_schema).expect("schema");
                assert!(!v.is_valid(&bad));
            } else {
                assert_eq!(r.expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
            }
        }
        let max = json!({
            "width": 7680, "height": 4320, "objects": 262_144, "detail": 512, "rays": 64, "target_ms": 2000,
            "device": 15
        });
        assert!(parse(&max).is_ok());
        assert!(
            parse(&json!({
                "width": 64, "height": 64, "objects": 1, "detail": 3, "rays": 1, "target_ms": 10, "device": -1
            }))
            .is_ok()
        );
    }

    #[test]
    fn push_block_layout() {
        let p = parse(&json!({ "width": 640, "height": 360, "rays": 5 })).unwrap();
        let b = push_block(&p, 9 * 64, 27.0, 15.75, 64, 1);
        let word = |i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
        assert_eq!(
            [word(0), word(1), word(2), word(3), word(4), word(5), word(6), word(7)],
            [640, 360, 5, 576, 27.0f32.to_bits(), 15.75f32.to_bits(), 64, 1]
        );
    }

    #[test]
    fn calibration_ramp_arithmetic() {
        assert_eq!(RAMP_STRIDES, [4096, 512, 64, 8, 1]);
        let total = 1920u64 * 1080;
        assert_eq!(sampled_pixels(total, 1), total);
        assert_eq!(sampled_pixels(total, 4096), 507);
        assert_eq!(sampled_pixels(64 * 64, 4096), 1);
        assert_eq!(sampled_pixels(64 * 64, 1), 4096);
        assert_eq!(groups_for(1), 1);
        assert_eq!(groups_for(64), 1);
        assert_eq!(groups_for(65), 2);
        // Each step is at most ~x8 more pixels (ceil can add a hair), and the prediction scales linearly.
        let mut prev = sampled_pixels(total, RAMP_STRIDES[0]);
        for &s in &RAMP_STRIDES[1..] {
            let cur = sampled_pixels(total, s);
            let ratio = cur as f64 / prev as f64;
            assert!((7.9..=8.1).contains(&ratio), "stride {s}: ratio {ratio}");
            prev = cur;
        }
        assert!((predict_next_ms(2.0, 100, 800) - 16.0).abs() < 1e-12);
        assert!(predict_next_ms(1.0, 0, 5) >= 5.0, "zero pixels must not divide by zero");
        // The estimate gates the next step: 40 ms at 1/8 of the pixels predicts 320 ms > MAX_SUBMIT_MS.
        assert!(predict_next_ms(40.0, 1000, 8000) > MAX_SUBMIT_MS);
        assert!(predict_next_ms(10.0, 1000, 8000) <= MAX_SUBMIT_MS);
    }

    #[test]
    fn torus_counts_and_indices_in_range() {
        for d in [3u32, 64] {
            let (v, i) = torus(d);
            assert_eq!(v.len(), (d * d * 3) as usize);
            assert_eq!(i.len(), (d * d * 6) as usize);
            assert!(i.iter().all(|&x| x < d * d));
            // Every vertex lies on the torus: (sqrt(x^2+y^2) - R)^2 + z^2 == r^2.
            for p in v.as_chunks::<3>().0 {
                let ring = f64::from(p[0]).hypot(f64::from(p[1]));
                let e = (ring - MAJOR_R).powi(2) + f64::from(p[2]).powi(2) - MINOR_R * MINOR_R;
                assert!(e.abs() < 1e-5, "{e}");
            }
            // Wrap-around: every vertex is referenced by some triangle.
            let mut used = vec![false; (d * d) as usize];
            for &x in &i {
                used[x as usize] = true;
            }
            assert!(used.iter().all(|&u| u));
        }
    }

    #[test]
    fn instances_grid_layout() {
        let n = 10u32;
        let grid = 4u32;
        let v = instances(n, grid);
        assert_eq!(v.len(), n as usize);
        for (i, inst) in v.iter().enumerate() {
            assert_eq!(inst.custom_index, i as u32);
            let t = inst.transform;
            let rows = [[t[0], t[1], t[2]], [t[4], t[5], t[6]], [t[8], t[9], t[10]]];
            for a in 0..3 {
                for b in 0..3 {
                    let dot: f32 = (0..3).map(|k| rows[a][k] * rows[b][k]).sum();
                    let want = if a == b { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1e-5, "instance {i} rows {a},{b}: {dot}");
                }
            }
        }
        // grid 4: centres at -4.5, -1.5, 1.5, 4.5.
        let (first, last) = (&v[0].transform, &v[9].transform);
        assert_eq!([first[3], first[7], first[11]], [-4.5, -4.5, 0.0]);
        assert_eq!([last[3], last[7], last[11]], [-1.5, 1.5, 0.0]);
        // Deterministic.
        let w = instances(n, grid);
        assert!(v.iter().zip(&w).all(|(a, b)| a.transform == b.transform));
        let one = instances(1, 1);
        assert_eq!([one[0].transform[3], one[0].transform[7], one[0].transform[11]], [0.0, 0.0, 0.0]);
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn live_frame_times_histogram() {
        let c = ctx();
        let mut w = Rt::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 1280, "height": 720, "objects": 16, "detail": 16, "target_ms": 20 }))
            .expect("prepare");
        let r = w.run_iteration(&c).expect("iteration");
        crate::backend::assert_frame_hist("vulkan", "gpu.ray", &r.extra);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn runs_and_verifies_small() {
        let c = ctx();
        let mut w = Rt::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 256, "height": 256, "objects": 16, "detail": 16, "target_ms": 20 }))
            .expect("prepare");
        assert!(prepared(&mut w).visible.is_none(), "visible=false must not create a window");
        let frames = u64::from(prepared(&mut w).frames);
        for _ in 0..3 {
            let r = w.run_iteration(&c).expect("iteration");
            assert_eq!(r.ops, frames * 256 * 256 * DEFAULT_RAYS);
            assert_eq!(r.bytes, 0);
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    const VISIBLE_SMALL: fn() -> Value =
        || json!({ "width": 640, "height": 360, "rays": 4, "target_ms": 20, "visible": true });

    /// Visible mode: the stress, the check and the ops are as without a window, every display frame is presented, and
    /// the display pixels are a recognisable scene: opaque, with a hit fraction near the stress scene's `hit_pct`.
    ///
    /// Classifier: a pixel is a miss when it is on rt_display's miss gradient (r = 13, g = 15, b = round((0.09 + 0.06 *
    /// row / height) * 255), each within 2), anything else is a hit. (A "channel > 0x30" test alone would miss dark
    /// hits: the miss gradient's channels stay below 0x27, but a shadowed hit can be as dark.)
    fn visible_runs_presents_and_verifies<B: GpuBackend>(api: &str) {
        let c = ctx();
        let mut w = Rt::<B> { state: None };
        w.prepare(&c, &VISIBLE_SMALL()).expect("prepare");
        let frames = u64::from(prepared(&mut w).frames);
        for _ in 0..3 {
            let r = w.run_iteration(&c).expect("iteration");
            assert_eq!(r.ops, frames * 640 * 360 * 4, "{api}");
        }
        assert!(prepared(&mut w).visible.as_ref().expect("visible state").shown >= 3, "{api}: too few display frames");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{api}");
        // Read the last displayed frame back.
        let p = prepared(&mut w);
        let v = p.visible.as_ref().expect("visible state");
        let (pitch, w_px, h_px) = (v.pitch as usize, 640usize, 360usize);
        let rb = p.gpu.buffer(u64::from(v.pitch) * 360 * 4, BufKind::Readback).expect("readback buffer");
        p.gpu.transfer(&[], &[BufCopy { src: &v.pixels, dst: &rb }], p.timeout).expect("copy pixels");
        let mut words = vec![0u32; pitch * h_px];
        p.gpu.read(&rb, &mut words).expect("read pixels");
        let mut hits = 0usize;
        for row in 0..h_px {
            let expect_b = ((0.09 + 0.06 * row as f64 / h_px as f64) * 255.0).round() as i32;
            for &px in &words[row * pitch..row * pitch + w_px] {
                assert_eq!(px >> 24, 0xFF, "{api}: pixel not opaque");
                let (r, g, b) = ((px & 255) as i32, ((px >> 8) & 255) as i32, ((px >> 16) & 255) as i32);
                let miss = (r - 13).abs() <= 2 && (g - 15).abs() <= 2 && (b - expect_b).abs() <= 2;
                hits += usize::from(!miss);
            }
        }
        let pct = hits as f64 * 100.0 / (w_px * h_px) as f64;
        println!("{api}: display hit {pct:.1}% (stress primary hits: {:.1}%)", p.hit_pct);
        assert!(hits > 0, "{api}: display image is empty");
        assert!(
            pct >= p.hit_pct * 0.5 && pct <= p.hit_pct * 1.5,
            "{api}: display hit {pct:.1}% vs stress {:.1}%",
            p.hit_pct
        );
        drop(rb);
        w.teardown();
        #[cfg(windows)]
        assert_eq!(crate::d3d12::window::live_windows(), 0, "{api}: the window outlived teardown");
    }

    #[test]
    #[ignore = "needs a Vulkan GPU and a desktop"]
    fn visible_runs_presents_and_verifies_vulkan() {
        visible_runs_presents_and_verifies::<vk::Gpu>("vulkan");
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn default_hit_pct_is_sane() {
        let c = ctx();
        let mut w = Rt::<vk::Gpu> { state: None };
        let t0 = Instant::now();
        w.prepare(&c, &RtFactory.descriptor().default_params).expect("prepare");
        let prep = t0.elapsed();
        let (pct, frames, tris) = {
            let p = prepared(&mut w);
            (p.hit_pct, p.frames, p.triangles)
        };
        println!("default prepare {prep:?}: frames/submit {frames}, hit_pct {pct:.1}%, triangles {tris}");
        assert!((5.0..=95.0).contains(&pct), "hit_pct {pct}%");
        for i in 0..3 {
            let r = w.run_iteration(&c).expect("iteration");
            let ms = r.extra.iter().find(|m| m.name == "gpu_ms").map(|m| m.value);
            let grays = ms.map(|ms| r.ops as f64 / (ms / 1e3) / 1e9);
            println!("default iter {i}: gpu_ms {ms:?} ops {} Grays/s {grays:?}", r.ops);
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn single_object_prepares() {
        let c = ctx();
        let mut w = Rt::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 256, "height": 256, "objects": 1, "detail": 16, "target_ms": 20 }))
            .expect("prepare");
        assert!(prepared(&mut w).hit_pct > 0.0);
        w.teardown();
    }

    /// After the warm-up in prepare the per-iteration time is steady: for each target_ms, every 1 s bucket of a 20 s
    /// run has a median within 5% of the median over all full buckets (only asserted when the device needs a warm-up
    /// and it switched). Run with --nocapture to see F, the warm-up result and the buckets.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn vk_ray_warmup_steady() {
        for target_ms in [25u64, 100, 400] {
            let c = ctx();
            let mut w = Rt::<vk::Gpu> { state: None };
            w.prepare(&c, &json!({ "target_ms": target_ms })).expect("prepare");
            let (frames, warmup) = {
                let p = prepared(&mut w);
                (p.frames, p.warmup)
            };
            let before = warmup.and_then(|l| l.resize).map_or(frames, |(old, _)| old);
            println!("target_ms {target_ms}: F {before} -> {frames}, warm-up log {warmup:?}");
            let run = Instant::now();
            let mut times: Vec<(f64, f64)> = Vec::new();
            while run.elapsed() < Duration::from_secs(20) {
                let t0 = Instant::now();
                w.run_iteration(&c).expect("iteration");
                times.push((run.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64() * 1e3));
            }
            // One median per 1 s bucket; empty buckets are skipped and the partial last bucket is dropped.
            let mut buckets: Vec<(usize, f64)> = Vec::new();
            for b in 0..19 {
                let v: Vec<f64> = times.iter().filter(|s| s.0 as usize == b).map(|s| s.1).collect();
                if !v.is_empty() {
                    let m = median(v);
                    println!("  s {b:2}: median {m:.2} ms/iteration");
                    buckets.push((b, m));
                }
            }
            let all = median(buckets.iter().map(|b| b.1).collect());
            assert_eq!(prepared(&mut w).pending_errors, 0, "verify errors during target_ms {target_ms}");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            if warmup.is_some_and(|l| l.first.switched) {
                for (b, m) in &buckets {
                    let drift = ((m - all) / all).abs();
                    assert!(drift <= 0.05, "target_ms {target_ms}: second {b} median {m:.2} ms vs overall {all:.2} ms");
                }
            }
            if warmup.is_some_and(|l| l.resize.is_some()) {
                let target = target_ms as f64;
                assert!(
                    ((all - target) / target).abs() <= 0.20,
                    "target_ms {target_ms}: overall median {all:.2} ms/iteration is not within 20% of the target"
                );
            }
            w.teardown();
        }
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn fault_injection_detected_on_gpu() {
        let c = ctx();
        let mut w = Rt::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 256, "height": 256, "objects": 16, "detail": 16, "target_ms": 20 }))
            .expect("prepare");
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);

        // Read the true golden back (there is no CPU copy).
        let p = prepared(&mut w);
        let n = p.pixels as usize;
        p.gpu.transfer(&[], &[BufCopy { src: &p.golden, dst: &p.readback }], T).unwrap();
        let mut truth = vec![0u32; n];
        p.gpu.read(&p.readback, &mut truth).unwrap();
        let mut bad = truth.clone();
        bad[n / 2 + 7] ^= 0x0040_0000;
        p.set_golden(&bad).unwrap();

        w.run_iteration(&c).expect("iteration");
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert!(errors >= 1, "{detail}");
                assert!(detail.contains("GPU-resident golden"), "{detail}");
            }
            VerifyOutcome::Pass => panic!("expected Fail"),
        }

        prepared(&mut w).set_golden(&truth).unwrap();
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    /// The largest legal image either prepares or fails with an error: no panic, no poisoned or hung GPU.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn max_resolution_prepares_or_errors() {
        let c = ctx();
        let mut w = Rt::<vk::Gpu> { state: None };
        match w.prepare(&c, &json!({ "width": 7680, "height": 4320 })) {
            Ok(()) => {
                w.run_iteration(&c).expect("iteration");
                assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            }
            Err(e) => println!("7680x4320: {e}"),
        }
        w.teardown();
        // The GPU is still usable.
        let mut w2 = Rt::<vk::Gpu> { state: None };
        w2.prepare(&c, &json!({ "width": 256, "height": 256, "objects": 16, "detail": 16, "target_ms": 20 }))
            .expect("fresh prepare");
        w2.teardown();
    }

    /// Legal-but-huge parameters are rejected by calibration (or run normally on a fast GPU), never a GPU fault.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn huge_params_are_a_config_error() {
        let c = ctx();
        let mut w = Rt::<vk::Gpu> { state: None };
        match w.prepare(&c, &json!({ "width": 7680, "height": 4320, "rays": 64, "objects": 262_144, "detail": 512 })) {
            Ok(()) => {
                println!("huge params prepared normally");
                w.teardown();
            }
            Err(e) => {
                println!("huge params: {e}");
                assert_eq!(e.kind, ErrorKind::Config, "{e}");
            }
        }
    }

    /// Windows-only live tests of the same generic workload over D3D12.
    #[cfg(windows)]
    mod d3d12 {
        use super::*;
        use crate::d3d12::Dx;

        fn run3_and_verify(w: &mut Rt<Dx>, c: &WorkerCtx) {
            for i in 0..3 {
                let r = w.run_iteration(c).expect("iteration");
                let ms = r.extra.iter().find(|m| m.name == "gpu_ms").map(|m| m.value);
                let grays = ms.map(|ms| r.ops as f64 / (ms / 1e3) / 1e9);
                println!("iter {i}: gpu_ms {ms:?} ops {} Grays/s {grays:?}", r.ops);
            }
            assert_eq!(w.verify(c, VerifyLevel::Full), VerifyOutcome::Pass);
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn default_hit_pct_is_sane() {
            let c = ctx();
            let mut w = Rt::<Dx> { state: None };
            let t0 = Instant::now();
            w.prepare(&c, &RtFactory.descriptor().default_params).expect("prepare");
            let prep = t0.elapsed();
            let (pct, frames, tris, groups) = {
                let p = prepared(&mut w);
                (p.hit_pct, p.frames, p.triangles, groups_for(p.pixels).min(u64::from(p.max_groups)))
            };
            println!("d3d12 default prepare {prep:?}: frames/submit {frames}, hit_pct {pct:.1}%, triangles {tris}, groups_x {groups}");
            assert!((5.0..=95.0).contains(&pct), "hit_pct {pct}%");
            run3_and_verify(&mut w, &c);
            w.teardown();
        }

        #[test]
        #[ignore = "needs a D3D12 GPU and a desktop"]
        fn visible_runs_presents_and_verifies_d3d12() {
            visible_runs_presents_and_verifies::<Dx>("d3d12");
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_frame_times_histogram() {
            let c = ctx();
            let mut w = Rt::<Dx> { state: None };
            w.prepare(&c, &json!({ "width": 1280, "height": 720, "objects": 16, "detail": 16, "target_ms": 20 }))
                .expect("prepare");
            let r = w.run_iteration(&c).expect("iteration");
            crate::backend::assert_frame_hist("d3d12", "gpu.ray", &r.extra);
            w.teardown();
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn runs_and_verifies_small_and_odd_sizes() {
            let c = ctx();
            for (width, height) in [(256u64, 256u64), (100, 65)] {
                let mut w = Rt::<Dx> { state: None };
                w.prepare(&c, &json!({ "width": width, "height": height, "objects": 16, "detail": 16, "target_ms": 20 }))
                    .expect("prepare");
                let frames = u64::from(prepared(&mut w).frames);
                let r = w.run_iteration(&c).expect("iteration");
                assert_eq!(r.ops, frames * width * height * DEFAULT_RAYS);
                run3_and_verify(&mut w, &c);
                w.teardown();
            }
        }

        /// 3840x2160 = 129,600 groups, over D3D12's 65,535 limit: the dispatch is capped and the shader grid-strides.
        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn uhd_4k_grid_stride_covers_every_pixel() {
            let c = ctx();
            let mut w = Rt::<Dx> { state: None };
            w.prepare(&c, &json!({ "width": 3840, "height": 2160, "rays": 1 })).expect("prepare 4K");
            let p = prepared(&mut w);
            let groups = groups_for(p.pixels);
            let groups_x = groups.min(u64::from(p.max_groups));
            println!("4K: {groups} groups wanted, groups_x {groups_x}, threads {}", groups_x * GROUP);
            assert_eq!(groups, 129_600);
            assert_eq!(groups_x, 65_535);
            let frame = one_frame(p);
            let zeros = frame.iter().filter(|&&x| x == 0).count();
            assert_eq!(zeros, 0, "{zeros} of {} pixels were never written", frame.len());
            run3_and_verify(&mut w, &c);
            w.teardown();
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn capped_frame_equals_uncapped_d3d12() {
            let (_, pct) = capped_equivalence::<Dx>();
            println!("d3d12 256x256 small: hit_pct {pct:.1}");
        }

        /// Informational: Vulkan vs D3D12 at the same scene (no assertion; traversal float behaviour may differ).
        #[test]
        #[ignore = "needs a Vulkan GPU and a D3D12 GPU"]
        fn cross_backend_informational() {
            let (vf, vpct) = capped_equivalence::<vk::Gpu>();
            let (df, dpct) = capped_equivalence::<Dx>();
            let equal = vf.iter().zip(&df).filter(|(a, b)| a == b).count();
            println!("256x256 small: hit_pct vulkan {vpct:.2} d3d12 {dpct:.2}; equal pixel words {equal} of {}", vf.len());
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn max_resolution_prepares_or_errors() {
            let c = ctx();
            let mut w = Rt::<Dx> { state: None };
            match w.prepare(&c, &json!({ "width": 7680, "height": 4320 })) {
                Ok(()) => {
                    w.run_iteration(&c).expect("iteration");
                    assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
                }
                Err(e) => println!("7680x4320: {e}"),
            }
            w.teardown();
            let mut w2 = Rt::<Dx> { state: None };
            w2.prepare(&c, &SMALL()).expect("fresh prepare");
            w2.teardown();
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn huge_params_are_a_config_error() {
            let c = ctx();
            let mut w = Rt::<Dx> { state: None };
            match w.prepare(&c, &json!({ "width": 7680, "height": 4320, "rays": 64, "objects": 262_144, "detail": 512 })) {
                Ok(()) => {
                    println!("huge params prepared normally");
                    w.teardown();
                }
                Err(e) => {
                    println!("huge params: {e}");
                    assert_eq!(e.kind, ErrorKind::Config, "{e}");
                }
            }
        }
    }
}
