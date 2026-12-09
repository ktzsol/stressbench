//! `gpu.raster` (Vulkan 1.3 dynamic rendering or Direct3D 12, chosen by the `api` param; D3D12 on Windows only): an
//! offscreen, procedurally generated, animated 3D scene drawn with a graphics pipeline (no window or swapchain unless
//! the `visible` param is on, no assets); one generic `Raster<B>` serves both backends. The GPU time of the rendered
//! frames is measured with timestamps. The color logic op is XOR, so the final image is the XOR accumulation of every
//! fragment of every frame; after each iteration a GPU check pass (`check::EqCheck`) compares that image with a golden
//! frame that lives in GPU memory, and only the small error report is read back. The pixel shader's `shade_iters`
//! rounds feed a chaotic state whose final value is part of every covered pixel's colour, so the check sees every round.
use crate::DEVICE_TEXT;
use crate::api::ApiSwitch;
use crate::chain::{MAX_SUBMIT_MS, param_bool, param_i64, param_u64};
use crate::check::{EqCheck, describe_report};
use crate::backend::{
    BufCopy, BufKind, DisplayFrame, GfxJob, GfxPass, GpuBackend, ImageKind, MAX_TIMED_FRAMES, QueueNeed, Shader,
};
use crate::visible::{FpsMeter, raster_title};
use crate::vk;
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

pub(crate) const VS_SPIRV: &[u8] = include_bytes!("../shaders/raster_vs.spv");
pub(crate) const PS_SPIRV: &[u8] = include_bytes!("../shaders/raster_ps.spv");
#[cfg(windows)]
pub(crate) const VS_DXIL: &[u8] = include_bytes!("../shaders/raster_vs.dxil");
/// The UINT-render-target variant (`-D RASTER_UINT_RT`): D3D12 logic ops need an integer render target.
#[cfg(windows)]
pub(crate) const PS_DXIL: &[u8] = include_bytes!("../shaders/raster_ps.dxil");
/// Both stages take push constants only (no descriptor bindings).
const VS: Shader = Shader {
    spirv: VS_SPIRV,
    #[cfg(windows)]
    dxil: VS_DXIL,
    #[cfg(not(windows))]
    dxil: &[],
    bindings: &[],
};
const PS: Shader = Shader {
    spirv: PS_SPIRV,
    #[cfg(windows)]
    dxil: PS_DXIL,
    #[cfg(not(windows))]
    dxil: &[],
    bindings: &[],
};

/// Push constants: 8 u32 words, the same layout as `Push` in raster_common.hlsli.
const PUSH_BYTES: u32 = 32;
/// Slots in the GPU check report (same as gpu.heat).
const MAX_RECORDS: u32 = 64;
const DEFAULT_TARGET_MS: u64 = 100;
const MIN_WIDTH: u64 = 64;
const MAX_WIDTH: u64 = 7680;
const DEFAULT_WIDTH: u64 = 2560;
const MIN_HEIGHT: u64 = 64;
const MAX_HEIGHT: u64 = 4320;
const DEFAULT_HEIGHT: u64 = 1440;
const MAX_OBJECTS: u64 = 65_536;
const DEFAULT_OBJECTS: u64 = 1024;
const MIN_DETAIL: u64 = 3;
const MAX_DETAIL: u64 = 256;
const DEFAULT_DETAIL: u64 = 48;
const MAX_SHADE: u64 = 1024;
const DEFAULT_SHADE: u64 = 320;
const MAX_FRAMES: f64 = 4096.0;

pub(crate) struct RasterFactory;

impl WorkloadFactory for RasterFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.raster".into(),
            version: "0.2.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU Raster".into(),
            description: "Use it to check that the GPU is stable and fast under a game-like 3D load. Errors mean the \
                          core overclock or undervolt fails under 3D: back off. A low score points to throttling, the \
                          power limit or the driver. A wide frame-time spread shows stutter. Renders a scene of \
                          animated objects off-screen with depth test and lighting, and checks the image on the GPU \
                          against a golden. Runs on DirectX 12 or Vulkan (api)."
                .into(),
            stresses: vec!["GPU 3D pipeline".to_string(), "GPU shader cores".to_string(), "game-like load".to_string(), "high GPU heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["api", "width", "height", "objects", "detail", "shade_iters", "device", "target_ms", "visible"],
                "x-variant": { "param": "api", "units": { "d3d12": "pixel", "vulkan": "pixel" } },
                "properties": {
                    "api": {
                        "type": "string", "enum": ["d3d12", "vulkan"], "default": "d3d12",
                        "description": "Graphics API",
                        "enumDescriptions": ["DirectX 12", "Vulkan"]
                    },
                    "width": {
                        "type": "integer", "minimum": MIN_WIDTH, "maximum": MAX_WIDTH, "default": DEFAULT_WIDTH,
                        "description": "Render width in pixels"
                    },
                    "height": {
                        "type": "integer", "minimum": MIN_HEIGHT, "maximum": MAX_HEIGHT, "default": DEFAULT_HEIGHT,
                        "description": "Render height in pixels"
                    },
                    "objects": {
                        "type": "integer", "minimum": 1, "maximum": MAX_OBJECTS, "default": DEFAULT_OBJECTS,
                        "description": "Objects in the scene"
                    },
                    "detail": {
                        "type": "integer", "minimum": MIN_DETAIL, "maximum": MAX_DETAIL, "default": DEFAULT_DETAIL,
                        "description": "Mesh detail (2 × detail² triangles per object)"
                    },
                    "shade_iters": {
                        "type": "integer", "minimum": 0, "maximum": MAX_SHADE, "default": DEFAULT_SHADE,
                        "description": "Shading work per pixel"
                    },
                    "target_ms": {
                        "type": "integer", "minimum": 10, "maximum": 250, "default": DEFAULT_TARGET_MS,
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
                "detail": DEFAULT_DETAIL, "shade_iters": DEFAULT_SHADE, "target_ms": DEFAULT_TARGET_MS,
                "device": -1, "visible": false
            }),
            ops_unit: "pixel".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        #[cfg(windows)]
        let dx: Option<fn() -> Box<dyn Workload>> = Some(|| Box::new(Raster::<crate::d3d12::Dx> { state: None }));
        #[cfg(not(windows))]
        let dx: Option<fn() -> Box<dyn Workload>> = None;
        Box::new(ApiSwitch::new(|| Box::new(Raster::<vk::Gpu> { state: None }), dx))
    }
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    width: u32,
    height: u32,
    objects: u32,
    detail: u32,
    shade: u32,
    target_ms: u64,
    device: i64,
    visible: bool,
}

fn parse(params: &Value) -> Result<Params, WlError> {
    let width = param_u64(params, "width", DEFAULT_WIDTH, MIN_WIDTH, MAX_WIDTH)?;
    let height = param_u64(params, "height", DEFAULT_HEIGHT, MIN_HEIGHT, MAX_HEIGHT)?;
    let objects = param_u64(params, "objects", DEFAULT_OBJECTS, 1, MAX_OBJECTS)?;
    let detail = param_u64(params, "detail", DEFAULT_DETAIL, MIN_DETAIL, MAX_DETAIL)?;
    let shade = param_u64(params, "shade_iters", DEFAULT_SHADE, 0, MAX_SHADE)?;
    let target_ms = param_u64(params, "target_ms", DEFAULT_TARGET_MS, 10, 250)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    let visible = param_bool(params, "visible", false)?;
    // Every value is bounded by the limits above.
    Ok(Params {
        width: width as u32,
        height: height as u32,
        objects: objects as u32,
        detail: detail as u32,
        shade: shade as u32,
        target_ms,
        device,
        visible,
    })
}

/// The 32-byte push block; word 0 (the frame index) is overwritten per frame by `Gpu::run_gfx`. Word 7 is the shader's
/// test-only `fault_round` hook and is always 0 here.
fn push_block(p: &Params, seed: u32) -> [u8; PUSH_BYTES as usize] {
    let words = [0, p.objects, p.detail, p.shade, p.width, p.height, seed, 0u32];
    let mut b = [0u8; PUSH_BYTES as usize];
    for (i, w) in words.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    b
}

/// Number of differing words.
fn count_diff(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Render only (the final frame is still copied into `readback`).
    Calibrate,
    /// Render, then the final frame copied to `out`.
    CopyOut,
    /// Render, then the GPU check pass against the golden; the report is copied to its readback buffer.
    Check,
}

/// The window and the resources of the untimed display frame (visible mode). The display kernel has the logic op off, so
/// the frame is one opaque image; it has its own images, so the checked stress pass is never touched.
struct Visible<B: GpuBackend> {
    display: B::Display,
    kernel: B::GfxKernel,
    color: B::Image,
    depth: B::Image,
    /// The push block with shade_iters = 0 (a clean, cheap display image); word 0 is the animation frame.
    push: [u8; PUSH_BYTES as usize],
    /// Animation clock: the display frame index is 60 per second since this instant.
    start: Instant,
    meter: FpsMeter,
    /// Display frames actually presented (not skipped because the window was closed or minimized).
    shown: u64,
}

impl<B: GpuBackend> Visible<B> {
    /// Builds the display kernel, images and window and presents one frame (a smoke test: any error fails prepare).
    fn open(gpu: &mut B, pr: &Params, seed: u32, vertex_count: u32, timeout: Duration) -> Result<Self, WlError> {
        let (w, h) = (pr.width, pr.height);
        let kernel = gpu.gfx_kernel(&VS, &PS, PUSH_BYTES, w, h, false)?;
        let color = gpu.image(w, h, ImageKind::Color)?;
        let depth = gpu.image(w, h, ImageKind::Depth)?;
        let mut push = push_block(pr, seed);
        // Word 3 = shade_iters: the display frame skips the shading rounds (the stress pass keeps them).
        push[12..16].copy_from_slice(&0u32.to_le_bytes());
        let display = gpu.display(&raster_title(B::API_NAME, w, h, None), w, h)?;
        let mut v = Visible {
            display,
            kernel,
            color,
            depth,
            push,
            start: Instant::now(),
            meter: FpsMeter::new(),
            shown: 0,
        };
        v.show(gpu, pr.objects, vertex_count, timeout)?;
        Ok(v)
    }

    /// Presents one display frame at the current wall-clock animation time.
    fn show(&mut self, gpu: &mut B, objects: u32, vertex_count: u32, timeout: Duration) -> Result<(), WlError> {
        let frame_index = (self.start.elapsed().as_secs_f64() * 60.0) as u32;
        self.push[0..4].copy_from_slice(&frame_index.to_le_bytes());
        let frame = DisplayFrame::Gfx {
            kernel: &self.kernel,
            color: &self.color,
            depth: &self.depth,
            push: &self.push,
            vertex_count,
            instance_count: objects,
        };
        if gpu.present(&mut self.display, &frame, timeout)? {
            self.shown += 1;
        }
        Ok(())
    }
}

/// Everything prepare creates. `gpu` is declared first so it drops (and idles the device) before the rest.
struct Prepared<B: GpuBackend> {
    gpu: B,
    /// Declared right after `gpu`, so the window goes down after the device is idle.
    visible: Option<Visible<B>>,
    kernel: B::GfxKernel,
    eq: EqCheck<B>,
    color: B::Image,
    depth: B::Image,
    /// Device buffer receiving the final color frame (the check pass compares it with `golden`).
    readback: B::Buffer,
    golden: B::Buffer,
    out: B::Buffer,
    push: [u8; PUSH_BYTES as usize],
    width: u32,
    height: u32,
    vertex_count: u32,
    objects: u32,
    detail: u32,
    frames: u32,
    timeout: Duration,
    pending_errors: u64,
    first: Option<String>,
    /// Percentage of pixels the first frame of the scene covers (prepare's empty-scene guard).
    coverage_pct: f64,
}

impl<B: GpuBackend> Prepared<B> {
    /// One submit of `frames` frames drawing `instances` instances; returns the GPU ns of the frames if timestamps
    /// exist.
    fn submit(&mut self, frames: u32, instances: u32, mode: Mode) -> Result<Option<f64>, WlError> {
        let stress = GfxPass {
            kernel: &self.kernel,
            color: &self.color,
            depth: &self.depth,
            push: &self.push,
            vertex_count: self.vertex_count,
            instance_count: instances,
            frames,
            frame_times: matches!(mode, Mode::Check) && frames <= MAX_TIMED_FRAMES,
        };
        match mode {
            Mode::Calibrate => {
                let job = GfxJob { zero: &[], stress, readback: &self.readback, check: None, copies_out: &[] };
                self.gpu.run_gfx(&job, self.timeout)
            }
            Mode::CopyOut => {
                let outs = [BufCopy { src: &self.readback, dst: &self.out }];
                let job = GfxJob { zero: &[], stress, readback: &self.readback, check: None, copies_out: &outs };
                self.gpu.run_gfx(&job, self.timeout)
            }
            Mode::Check => {
                let eqb = self.eq.bindings(&self.readback, &self.golden)?;
                let zero = [self.eq.report_buffer()];
                let outs = [self.eq.readback_copy()];
                let job = GfxJob {
                    zero: &zero,
                    stress,
                    readback: &self.readback,
                    check: Some(self.eq.pass(&eqb)),
                    copies_out: &outs,
                };
                self.gpu.run_gfx(&job, self.timeout)
            }
        }
    }

    /// Milliseconds for a calibration submit: GPU time when available, else wall clock.
    fn ms(&mut self, frames: u32, instances: u32) -> Result<f64, WlError> {
        let t0 = Instant::now();
        let ns = self.submit(frames, instances, Mode::Calibrate)?;
        Ok(ns.map_or(t0.elapsed().as_secs_f64() * 1e3, |n| n / 1e6))
    }

    /// Frames per submit. Ramps the instance count x8 so legal-but-huge parameters give a Config error, never a GPU
    /// hang: no submit is run when its estimate (or a measurement) exceeds MAX_SUBMIT_MS per frame.
    fn calibrate_frames(&mut self, target_ms: u64) -> Result<u32, WlError> {
        let too_slow = |est: f64, objects: u32| {
            WlError::new(
                ErrorKind::Config,
                format!(
                    "estimated {est:.0} ms per frame at {objects} objects; \
                     lower width/height, objects, detail or shade_iters"
                ),
            )
        };
        let objects = self.objects;
        // Cold first submits are slow on some drivers: a discarded warm-up.
        self.submit(1, 1, Mode::Calibrate)?;
        let mut inst = 1u32;
        let mut m = self.ms(1, 1)?;
        while inst < objects {
            let next = objects.min(inst.saturating_mul(8));
            let est = m * f64::from(next) / f64::from(inst);
            if est > MAX_SUBMIT_MS {
                return Err(too_slow(est, next));
            }
            m = self.ms(1, next)?;
            inst = next;
        }
        // The estimate assumes a uniform per-instance cost, which is not true: check what was measured.
        if m > MAX_SUBMIT_MS {
            return Err(too_slow(m, objects));
        }
        let ms4 = self.ms(4, objects)? / 4.0;
        if ms4 > MAX_SUBMIT_MS {
            return Err(too_slow(ms4, objects));
        }
        Ok((target_ms as f64 / ms4.max(1e-6)).round().clamp(1.0, MAX_FRAMES) as u32)
    }

    /// Test-only fault hook (push word 7): 0 = off; `round` >= 1 perturbs shading round `round` (1-based).
    #[cfg(test)]
    fn set_fault_round(&mut self, round: u32) {
        self.push[28..32].copy_from_slice(&round.to_le_bytes());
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

struct Raster<B: GpuBackend> {
    state: Option<Prepared<B>>,
}

impl<B: GpuBackend> Workload for Raster<B> {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let pr = parse(params)?;
        let timeout = Duration::from_millis((20 * pr.target_ms).max(2000));
        let dev = u32::try_from(pr.device).ok();
        let gpu = if pr.visible {
            B::open_present(dev, QueueNeed::Graphics)?
        } else {
            B::open_with(dev, QueueNeed::Graphics)?
        };
        let (w, h) = (pr.width, pr.height);
        let info = gpu.caps();
        let cfg = |m: String| WlError::new(ErrorKind::Config, m);
        if w > info.max_image_dimension_2d
            || h > info.max_image_dimension_2d
            || w > info.max_framebuffer_width
            || h > info.max_framebuffer_height
        {
            return Err(cfg(format!(
                "{w}x{h} exceeds the device limits (maxImageDimension2D {}, maxFramebuffer {}x{})",
                info.max_image_dimension_2d, info.max_framebuffer_width, info.max_framebuffer_height
            )));
        }

        let color = gpu.image(w, h, ImageKind::Color)?;
        let depth = gpu.image(w, h, ImageKind::Depth)?;
        let kernel = gpu.gfx_kernel(&VS, &PS, PUSH_BYTES, w, h, true)?;
        let words = w * h;
        let bytes = u64::from(words) * 4;
        let readback = gpu.buffer(bytes, BufKind::Device)?;
        let golden = gpu.buffer(bytes, BufKind::Device)?;
        let out = gpu.buffer(bytes, BufKind::Readback)?;
        let eq = EqCheck::new(&gpu, words, MAX_RECORDS)?;
        let seed = (ctx.seed ^ (ctx.seed >> 32)) as u32;

        let mut p = Prepared {
            gpu,
            visible: None,
            kernel,
            eq,
            color,
            depth,
            readback,
            golden,
            out,
            push: push_block(&pr, seed),
            width: w,
            height: h,
            vertex_count: 6 * pr.detail * pr.detail,
            objects: pr.objects,
            detail: pr.detail,
            frames: 1,
            timeout,
            pending_errors: 0,
            first: None,
            coverage_pct: 0.0,
        };
        p.frames = p.calibrate_frames(pr.target_ms)?;

        let n = words as usize;
        let mut a = vec![0u32; n];
        let mut b = vec![0u32; n];

        // Empty-scene guard: frame 0 only (no XOR accumulation); the clear is (0,0,0,1) = 0xFF000000 in RGBA8.
        p.submit(1, p.objects, Mode::CopyOut)?;
        p.gpu.read(&p.out, &mut a)?;
        let covered = a.iter().filter(|&&px| px != 0xFF00_0000).count();
        if covered == 0 {
            return Err(WlError::new(ErrorKind::Internal, "raster scene rendered empty"));
        }
        p.coverage_pct = covered as f64 * 100.0 / n as f64;

        // Golden: two identical full runs must agree bit-for-bit; it then lives only in GPU memory.
        p.submit(p.frames, p.objects, Mode::CopyOut)?;
        p.gpu.read(&p.out, &mut a)?;
        p.submit(p.frames, p.objects, Mode::CopyOut)?;
        p.gpu.read(&p.out, &mut b)?;
        let k = count_diff(&a, &b);
        if k > 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("GPU frame not deterministic in prepare: {k} of {n} pixels differ"),
            ));
        }
        // Device->Device copy of the second run's frame (`readback` == `a`): no CPU copy of the golden.
        p.gpu.transfer(&[], &[BufCopy { src: &p.readback, dst: &p.golden }], p.timeout)?;
        drop((a, b));

        // Self-test: the check pass must find no mismatch against the fresh golden.
        p.submit(p.frames, p.objects, Mode::Check)?;
        let r = p.eq.read(&p.gpu)?;
        if r.count != 0 {
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("raster check self-test failed: {}", describe_report(&r)),
            ));
        }
        if pr.visible {
            let vertex_count = p.vertex_count;
            p.visible = Some(Visible::open(&mut p.gpu, &pr, seed, vertex_count, p.timeout)?);
        }
        self.state = Some(p);
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let start = Instant::now();
        let p = self.state.as_mut().ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let ns = p.submit(p.frames, p.objects, Mode::Check)?;
        let report = p.eq.read(&p.gpu)?;
        if report.count > 0 {
            p.pending_errors = p.pending_errors.saturating_add(u64::from(report.count));
            if p.first.is_none() {
                p.first = Some(describe_report(&report));
            }
        }
        let ops = u64::from(p.frames).saturating_mul(u64::from(p.width)).saturating_mul(u64::from(p.height));
        let triangles = f64::from(p.objects) * 2.0 * f64::from(p.detail) * f64::from(p.detail);
        let mut extra = Vec::new();
        if let Some(ns) = ns {
            extra.push(Metric { name: "gpu_ms".into(), unit: "ms".into(), value: ns / 1e6 });
        }
        extra.push(Metric { name: "frames".into(), unit: "count".into(), value: f64::from(p.frames) });
        extra.push(Metric { name: "triangles".into(), unit: "count".into(), value: triangles });
        extra.extend(workload_api::frametime::encode(p.gpu.frame_ns()));
        // Visible mode: one untimed display frame after the measured and checked pass (frame_ns was read above).
        if let Some(v) = p.visible.as_mut() {
            v.show(&mut p.gpu, p.objects, p.vertex_count, p.timeout)?;
            let fps = v.meter.tick(start, p.frames);
            B::set_display_title(&v.display, &raster_title(B::API_NAME, p.width, p.height, Some(fps)));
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
    use workload_api::CancelToken;

    const T: Duration = Duration::from_secs(10);

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
    }

    fn prepared(w: &mut Raster<vk::Gpu>) -> &mut Prepared<vk::Gpu> {
        w.state.as_mut().expect("prepared")
    }

    #[test]
    fn parse_defaults() {
        let p = parse(&json!({})).unwrap();
        assert_eq!(
            p,
            Params {
                width: 2560,
                height: 1440,
                objects: 1024,
                detail: 48,
                shade: 320,
                target_ms: 100,
                device: -1,
                visible: false
            }
        );
        let d = RasterFactory.descriptor();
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
            json!({ "objects": 65_537 }),
            json!({ "detail": 2 }),
            json!({ "detail": 257 }),
            json!({ "shade_iters": 1025 }),
            json!({ "target_ms": 5 }),
            json!({ "device": 16 }),
            json!({ "visible": 1 }),
            json!({ "visible": "yes" }),
        ] {
            assert_eq!(parse(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
        assert!(parse(&json!({ "width": 7680, "height": 4320, "objects": 65_536, "detail": 256 })).is_ok());
        assert!(parse(&json!({ "shade_iters": 0, "detail": 3, "objects": 1 })).is_ok());
    }

    #[test]
    fn push_block_layout() {
        let p = parse(&json!({ "width": 640, "height": 360, "objects": 7, "detail": 5, "shade_iters": 3 })).unwrap();
        let b = push_block(&p, 0xDEAD_BEEF);
        let word = |i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
        // word 7 = fault_round, test-only, always 0 here
        assert_eq!([word(0), word(1), word(2), word(3), word(4), word(5), word(6), word(7)], [0, 7, 5, 3, 640, 360, 0xDEAD_BEEF, 0]);
    }

    #[test]
    fn max_frames_fits_timed_frames() {
        assert!(MAX_FRAMES as u32 <= MAX_TIMED_FRAMES);
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn live_frame_times_histogram() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 640, "height": 360, "target_ms": 20 })).expect("prepare");
        let r = w.run_iteration(&c).expect("iteration");
        crate::backend::assert_frame_hist("vulkan", "gpu.raster", &r.extra);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn runs_and_verifies_small() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 640, "height": 360, "target_ms": 20 })).expect("prepare");
        assert!(prepared(&mut w).visible.is_none(), "visible=false must not create a window");
        let frames = u64::from(prepared(&mut w).frames);
        for _ in 0..3 {
            let r = w.run_iteration(&c).expect("iteration");
            assert_eq!(r.ops, frames * 640 * 360);
            assert_eq!(r.bytes, 0);
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn default_coverage_is_sane() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        w.prepare(&c, &RasterFactory.descriptor().default_params).expect("prepare");
        let (pct, frames) = {
            let p = prepared(&mut w);
            (p.coverage_pct, p.frames)
        };
        println!("coverage {pct:.1}%, frames/submit {frames}");
        assert!(pct >= 5.0, "coverage {pct}%");
        w.teardown();
    }

    /// A fault injected into shading round 1, the middle round or the last round of the default scene must make the
    /// check fail on most covered pixels: every round reaches the checked image.
    fn fault_rounds_detected<B: GpuBackend>(api: &str) {
        let c = ctx();
        let mut w = Raster::<B> { state: None };
        w.prepare(&c, &RasterFactory.descriptor().default_params).expect("prepare");
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{api}: unfaulted baseline");
        let covered = {
            let p = w.state.as_mut().expect("prepared");
            (p.coverage_pct / 100.0 * f64::from(p.width * p.height)) as u64
        };
        for round in [1, DEFAULT_SHADE as u32 / 2, DEFAULT_SHADE as u32] {
            w.state.as_mut().expect("prepared").set_fault_round(round);
            w.run_iteration(&c).expect("iteration");
            match w.verify(&c, VerifyLevel::Full) {
                VerifyOutcome::Fail { errors, detail } => {
                    println!("{api} round {round}: {errors} mismatching pixels (frame-0 coverage {covered})");
                    assert!(detail.contains("GPU-resident golden"), "{api} round {round}: {detail}");
                    assert!(
                        errors >= covered / 2,
                        "{api} round {round}: only {errors} mismatching pixels, frame-0 coverage {covered}"
                    );
                }
                VerifyOutcome::Pass => panic!("{api} round {round}: fault not detected"),
            }
            w.state.as_mut().expect("prepared").set_fault_round(0);
            w.run_iteration(&c).expect("iteration");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{api} round {round}: not reversible");
        }
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn default_scene_fault_in_any_shading_round_is_detected() {
        fault_rounds_detected::<vk::Gpu>("vulkan");
    }

    const VISIBLE_SMALL: fn() -> Value =
        || json!({ "width": 640, "height": 360, "target_ms": 20, "visible": true });

    /// Visible mode: the stress, the check and the ops are as without a window, every display frame is presented, and
    /// the display source image is a recognisable scene (not noise, not XOR-accumulated).
    fn visible_runs_presents_and_verifies<B: GpuBackend>(api: &str) {
        let c = ctx();
        let mut w = Raster::<B> { state: None };
        w.prepare(&c, &VISIBLE_SMALL()).expect("prepare");
        let frames = u64::from(w.state.as_ref().expect("prepared").frames);
        for _ in 0..3 {
            let r = w.run_iteration(&c).expect("iteration");
            assert_eq!(r.ops, frames * 640 * 360, "{api}");
        }
        {
            let p = w.state.as_ref().expect("prepared");
            let v = p.visible.as_ref().expect("visible state");
            assert!(v.shown >= 3, "{api}: only {} display frames presented", v.shown);
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{api}");
        // Render the display source once more and read it back: opaque (an XOR accumulation would break alpha), with a
        // covered fraction near the stress scene's frame-0 coverage (the same geometry at animation frame 0).
        let p = w.state.as_mut().expect("prepared");
        let v = p.visible.as_ref().expect("visible state");
        let stress = GfxPass {
            kernel: &v.kernel,
            color: &v.color,
            depth: &v.depth,
            push: &v.push,
            vertex_count: p.vertex_count,
            instance_count: p.objects,
            frames: 1,
            frame_times: false,
        };
        let outs = [BufCopy { src: &p.readback, dst: &p.out }];
        let job = GfxJob { zero: &[], stress, readback: &p.readback, check: None, copies_out: &outs };
        p.gpu.run_gfx(&job, p.timeout).expect("display source frame");
        let mut px = vec![0u32; (p.width * p.height) as usize];
        p.gpu.read(&p.out, &mut px).expect("read");
        assert!(px.iter().all(|&v| v >> 24 == 0xFF), "{api}: display image is not opaque");
        let covered = px.iter().filter(|&&v| v != 0xFF00_0000).count();
        let pct = covered as f64 * 100.0 / px.len() as f64;
        println!("{api}: display coverage {pct:.1}% (stress frame 0: {:.1}%)", p.coverage_pct);
        assert!(covered > 0, "{api}: display image is empty");
        assert!(
            pct >= p.coverage_pct * 0.5 && pct <= p.coverage_pct * 1.5,
            "{api}: display coverage {pct:.1}% vs stress {:.1}%",
            p.coverage_pct
        );
        w.teardown();
        #[cfg(windows)]
        assert_eq!(crate::d3d12::window::live_windows(), 0, "{api}: the window outlived teardown");
    }

    /// Closing the window hides it; the workload keeps running (no more display frames, same checks, quick teardown).
    fn visible_window_close_keeps_running<B: GpuBackend>(api: &str) {
        let c = ctx();
        let mut w = Raster::<B> { state: None };
        w.prepare(&c, &VISIBLE_SMALL()).expect("prepare");
        let shown = {
            let v = w.state.as_ref().expect("prepared").visible.as_ref().expect("visible state");
            B::display_request_close(&v.display);
            let t0 = Instant::now();
            while B::display_showing(&v.display) {
                assert!(t0.elapsed() < Duration::from_secs(2), "{api}: the window did not close");
                std::thread::sleep(Duration::from_millis(10));
            }
            v.shown
        };
        for _ in 0..2 {
            w.run_iteration(&c).expect("iteration");
        }
        let after = w.state.as_ref().expect("prepared").visible.as_ref().expect("visible state").shown;
        assert_eq!(after, shown, "{api}: frames were presented to a closed window");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{api}");
        let t0 = Instant::now();
        w.teardown();
        assert!(t0.elapsed() < Duration::from_secs(5), "{api}: teardown took {:?}", t0.elapsed());
        #[cfg(windows)]
        assert_eq!(crate::d3d12::window::live_windows(), 0, "{api}: the window outlived teardown");
    }

    #[test]
    #[ignore = "needs a Vulkan GPU and a desktop"]
    fn visible_runs_presents_and_verifies_vulkan() {
        visible_runs_presents_and_verifies::<vk::Gpu>("vulkan");
    }

    #[test]
    #[ignore = "needs a Vulkan GPU and a desktop"]
    fn visible_window_close_keeps_running_vulkan() {
        visible_window_close_keeps_running::<vk::Gpu>("vulkan");
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn single_object_prepares() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 640, "height": 360, "objects": 1, "target_ms": 20 })).expect("prepare");
        assert!(prepared(&mut w).coverage_pct > 0.0);
        w.teardown();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn fault_injection_detected_on_gpu() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 640, "height": 360, "target_ms": 20 })).expect("prepare");
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);

        // Read the true golden back (there is no CPU copy).
        let p = prepared(&mut w);
        let n = (p.width * p.height) as usize;
        p.gpu.transfer(&[], &[BufCopy { src: &p.golden, dst: &p.out }], T).unwrap();
        let mut truth = vec![0u32; n];
        p.gpu.read(&p.out, &mut truth).unwrap();
        let mut bad = truth.clone();
        bad[n / 2 + 7] ^= 0x0040_0000;
        p.set_golden(&bad).unwrap();

        w.run_iteration(&c).expect("iteration");
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 1, "{detail}");
                assert!(detail.contains("GPU-resident golden"), "{detail}");
            }
            VerifyOutcome::Pass => panic!("expected Fail"),
        }

        prepared(&mut w).set_golden(&truth).unwrap();
        w.run_iteration(&c).expect("iteration");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.teardown();
    }

    /// The XOR logic op is really applied: clear alpha 0xFF XOR fragment alpha 0xFF leaves alpha 0 on covered pixels.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn logic_op_xor_is_applied() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        w.prepare(&c, &json!({ "width": 640, "height": 360, "target_ms": 20 })).expect("prepare");
        let p = prepared(&mut w);
        p.submit(1, p.objects, Mode::CopyOut).expect("submit");
        let mut px = vec![0u32; (p.width * p.height) as usize];
        p.gpu.read(&p.out, &mut px).unwrap();
        assert!(px.iter().any(|&v| v >> 24 == 0), "no pixel has alpha 0: logic op not applied");
        w.teardown();
    }

    /// The largest legal render target either prepares or fails with an error: no panic, no poisoned or hung GPU.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn max_resolution_prepares_or_errors() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        match w.prepare(&c, &json!({ "width": 7680, "height": 4320 })) {
            Ok(()) => {
                w.run_iteration(&c).expect("iteration");
                assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            }
            Err(e) => println!("7680x4320: {e}"),
        }
        w.teardown();
        // The GPU is still usable.
        let mut w2 = Raster::<vk::Gpu> { state: None };
        w2.prepare(&c, &json!({ "width": 640, "height": 360, "target_ms": 20 })).expect("fresh prepare");
        w2.teardown();
    }

    /// Legal-but-huge parameters are rejected by calibration (or run normally on a fast GPU), never a GPU fault.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn huge_params_are_a_config_error() {
        let c = ctx();
        let mut w = Raster::<vk::Gpu> { state: None };
        match w.prepare(&c, &json!({ "objects": 65_536, "detail": 256 })) {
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

    #[cfg(windows)]
    mod dx {
        use super::*;
        use crate::d3d12::Dx;

        fn prepared(w: &mut Raster<Dx>) -> &mut Prepared<Dx> {
            w.state.as_mut().expect("prepared")
        }

        /// Prepare + 3 iterations + verify; returns (frames, last ops, last gpu_ms).
        fn run_size(params: Value) -> (u32, u64, Option<f64>) {
            let c = ctx();
            let mut w = Raster::<Dx> { state: None };
            w.prepare(&c, &params).expect("prepare");
            assert!(prepared(&mut w).visible.is_none(), "visible=false must not create a window");
            let frames = prepared(&mut w).frames;
            let (pw, ph) = (prepared(&mut w).width, prepared(&mut w).height);
            let mut last = (0, None);
            for _ in 0..3 {
                let r = w.run_iteration(&c).expect("iteration");
                assert_eq!(r.ops, u64::from(frames) * u64::from(pw) * u64::from(ph));
                last = (r.ops, r.extra.iter().find(|m| m.name == "gpu_ms").map(|m| m.value));
            }
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            w.teardown();
            (frames, last.0, last.1)
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_default_params() {
            let (frames, ops, ms) = run_size(RasterFactory.descriptor().default_params);
            let ms = ms.expect("timestamps");
            println!("gpu.raster (d3d12) defaults: {frames} frames/submit, {:.3} Gpix/s ({ms:.1} ms)", ops as f64 / (ms * 1e6));
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn default_scene_fault_in_any_shading_round_is_detected() {
            fault_rounds_detected::<Dx>("d3d12");
        }

        #[test]
        #[ignore = "needs a D3D12 GPU and a desktop"]
        fn visible_runs_presents_and_verifies_d3d12() {
            visible_runs_presents_and_verifies::<Dx>("d3d12");
        }

        #[test]
        #[ignore = "needs a D3D12 GPU and a desktop"]
        fn visible_window_close_keeps_running_d3d12() {
            visible_window_close_keeps_running::<Dx>("d3d12");
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_frame_times_histogram() {
            let c = ctx();
            let mut w = Raster::<Dx> { state: None };
            w.prepare(&c, &json!({ "width": 640, "height": 360, "target_ms": 20 })).expect("prepare");
            let r = w.run_iteration(&c).expect("iteration");
            crate::backend::assert_frame_hist("d3d12", "gpu.raster", &r.extra);
            w.teardown();
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_staging_row_pitch_100x64() {
            // 100 px = 400 B rows: the 256-B-pitched staging path.
            let (_, _, ms) = run_size(json!({ "width": 100, "height": 64, "objects": 4, "detail": 12, "target_ms": 20 }));
            assert!(ms.is_some());
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_direct_row_pitch_128x64() {
            // 128 px = 512 B rows: the direct texture-to-readback path.
            let (_, _, ms) = run_size(json!({ "width": 128, "height": 64, "objects": 4, "detail": 12, "target_ms": 20 }));
            assert!(ms.is_some());
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_4k() {
            run_size(json!({ "width": 3840, "height": 2160, "objects": 64, "detail": 24, "shade_iters": 4, "target_ms": 20 }));
        }

        /// 7680x4320 = 129,600 groups uncapped: EqCheck clamps to 65,535 and the shader grid-strides.
        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_8k_grid_stride() {
            run_size(json!({ "width": 7680, "height": 4320, "objects": 16, "detail": 16, "shade_iters": 2, "target_ms": 20 }));
        }

        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_logic_op_xor_is_applied() {
            let c = ctx();
            let mut w = Raster::<Dx> { state: None };
            w.prepare(&c, &json!({ "width": 640, "height": 360, "target_ms": 20 })).expect("prepare");
            let p = prepared(&mut w);
            p.submit(1, p.objects, Mode::CopyOut).expect("submit");
            let mut px = vec![0u32; (p.width * p.height) as usize];
            p.gpu.read(&p.out, &mut px).unwrap();
            assert!(px.iter().any(|&v| v >> 24 == 0), "no pixel has alpha 0: logic op not applied");
            w.teardown();
        }

        /// One frame of a single object: uncovered pixels are exactly the UNORM clear (0,0,0,1) = 0xFF000000.
        #[test]
        #[ignore = "needs a D3D12 GPU"]
        fn live_empty_scene_clear_value() {
            let c = ctx();
            let mut w = Raster::<Dx> { state: None };
            w.prepare(&c, &json!({ "width": 640, "height": 360, "objects": 1, "target_ms": 20 })).expect("prepare");
            let p = prepared(&mut w);
            p.submit(1, 1, Mode::CopyOut).expect("submit");
            let mut px = vec![0u32; (p.width * p.height) as usize];
            p.gpu.read(&p.out, &mut px).unwrap();
            let clear = px.iter().filter(|&&v| v == 0xFF00_0000).count();
            let other = px.len() - clear;
            println!("clear {clear}, covered {other} of {}", px.len());
            assert!(other > 0, "nothing drawn");
            assert!(clear * 2 > px.len(), "one object should leave most pixels uncovered");
            w.teardown();
        }
    }
}
