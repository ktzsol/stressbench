//! `gpu.mixed` (Direct3D 12 only, DXR tier 1.1): ONE 3D scene that is rasterised and, in the same pixel shader, ray
//! traced (inline ray queries) and shaded from geometry, BVH and texture data far larger than the GPU caches, so its
//! score follows both the GPU's work and the speed of VRAM. The scene is procedural (clean-room: no assets, nothing
//! taken from another benchmark): a room (a big lumpy sphere seen from inside) with a few lumpy spheres in it, all the
//! same triangle mesh `shell(detail)`, drawn with vertex pulling from device buffers. The same mesh is the BLAS, the
//! instances are the TLAS, and a texel buffer of `texture_mib` MiB filled with a fixed hash is sampled by every
//! fragment and every ray hit.
//!
//! The check is the one of `gpu.raster`: the colour logic op is XOR, so the final image is the XOR accumulation of
//! every fragment of every frame; after each iteration a GPU pass (`check::EqCheck`) compares it with a golden frame
//! that lives in GPU memory (two full runs in prepare must agree bit for bit first), and only the small error report
//! is read back.
//!
//! Sizing: the scene needs `need_bytes` of VRAM. `Unsupported` = this card can never hold it (a benchmark skips the
//! part); `Resource` = not right now (close programs that use the GPU).
#![cfg_attr(not(windows), allow(dead_code))] // the scene and the sizing are used by the Windows workload and the tests
use crate::DEVICE_TEXT;
use crate::backend::{AccelSizes, Bind, Shader, VramInfo};
use crate::chain::{MAX_SUBMIT_MS, param_i64, param_u64};
use serde_json::{Value, json};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, Requirements, WlError, Workload, WorkloadClass, WorkloadFactory,
};

const DEFAULT_TARGET_MS: u64 = 100;
const MIN_WIDTH: u64 = 64;
const MAX_WIDTH: u64 = 7680;
const DEFAULT_WIDTH: u64 = 1920;
const MIN_HEIGHT: u64 = 64;
const MAX_HEIGHT: u64 = 4320;
const DEFAULT_HEIGHT: u64 = 1080;
const MIN_DETAIL: u64 = 16;
const MAX_DETAIL: u64 = 4096;
const DEFAULT_DETAIL: u64 = 1536;
const MAX_OBJECTS: u64 = 64;
const DEFAULT_OBJECTS: u64 = 2;
const MAX_TEXTURE_MIB: u64 = 1024;
const DEFAULT_TEXTURE_MIB: u64 = 1024;
const MAX_RAYS: u64 = 16;
const DEFAULT_RAYS: u64 = 2;
const MAX_SHADE: u64 = 1024;
const DEFAULT_SHADE: u64 = 64;
const MAX_FRAMES: f64 = 4096.0;
/// Push constants: 10 u32 words, the same layout as `Push` in mixed_common.hlsli.
const PUSH_BYTES: u32 = 40;
/// Slots in the GPU check report (same as gpu.raster).
const MAX_RECORDS: u32 = 64;
/// Kept free on top of what the scene needs: the desktop, the driver and the check buffers.
const VRAM_MARGIN: u64 = 256 << 20;
/// Parameter names `parse` accepts.
const KEYS: [&str; 9] =
    ["width", "height", "detail", "objects", "texture_mib", "rays", "shade_iters", "device", "target_ms"];

/// The buffers every shader of this workload binds: t0 indices, t1 vertices, t2 instances, t3 texels (the TLAS is t4).
#[cfg_attr(not(windows), allow(dead_code))]
const BINDINGS: [Bind; 4] = [Bind::Read; 4];

pub(crate) struct MixedFactory;

impl WorkloadFactory for MixedFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.mixed".into(),
            version: "0.1.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU 3D Mixed".into(),
            description: "A raster and ray-traced 3D scene on data too large for the GPU caches.".into(),
            stresses: vec![
                "GPU 3D pipeline".to_string(),
                "GPU ray-tracing units".to_string(),
                "VRAM speed".to_string(),
                "high GPU heat".to_string(),
            ],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": [
                    "width", "height", "detail", "objects", "texture_mib", "rays", "shade_iters", "device", "target_ms"
                ],
                "properties": {
                    "width": {
                        "type": "integer", "minimum": MIN_WIDTH, "maximum": MAX_WIDTH, "default": DEFAULT_WIDTH,
                        "description": "Render width in pixels"
                    },
                    "height": {
                        "type": "integer", "minimum": MIN_HEIGHT, "maximum": MAX_HEIGHT, "default": DEFAULT_HEIGHT,
                        "description": "Render height in pixels"
                    },
                    "detail": {
                        "type": "integer", "minimum": MIN_DETAIL, "maximum": MAX_DETAIL, "default": DEFAULT_DETAIL,
                        "description": "Mesh detail (about 2 × detail² triangles per object)"
                    },
                    "objects": {
                        "type": "integer", "minimum": 1, "maximum": MAX_OBJECTS, "default": DEFAULT_OBJECTS,
                        "description": "Objects in the scene (the first is the room around the camera)"
                    },
                    "texture_mib": {
                        "type": "integer", "minimum": 1, "maximum": MAX_TEXTURE_MIB, "default": DEFAULT_TEXTURE_MIB,
                        "description": "Texture data in MiB"
                    },
                    "rays": {
                        "type": "integer", "minimum": 0, "maximum": MAX_RAYS, "default": DEFAULT_RAYS,
                        "description": "Ray-traced reflections per pixel"
                    },
                    "shade_iters": {
                        "type": "integer", "minimum": 0, "maximum": MAX_SHADE, "default": DEFAULT_SHADE,
                        "description": "Shading work per pixel"
                    },
                    "device": {
                        "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                        "description": DEVICE_TEXT
                    },
                    "target_ms": {
                        "type": "integer", "minimum": 10, "maximum": 250, "default": DEFAULT_TARGET_MS,
                        "description": "Target GPU time per batch, in ms"
                    }
                }
            }),
            default_params: json!({
                "width": DEFAULT_WIDTH, "height": DEFAULT_HEIGHT, "detail": DEFAULT_DETAIL, "objects": DEFAULT_OBJECTS,
                "texture_mib": DEFAULT_TEXTURE_MIB, "rays": DEFAULT_RAYS, "shade_iters": DEFAULT_SHADE,
                "device": -1, "target_ms": DEFAULT_TARGET_MS
            }),
            ops_unit: "pixel".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        #[cfg(windows)]
        {
            Box::new(dx::Mixed::new())
        }
        #[cfg(not(windows))]
        {
            Box::new(NeedsWindows)
        }
    }
}

/// Everywhere but Windows: registered like on Windows, but `prepare` says it cannot run (a benchmark skips the part).
#[cfg(not(windows))]
struct NeedsWindows;

#[cfg(not(windows))]
impl Workload for NeedsWindows {
    fn prepare(&mut self, _ctx: &workload_api::WorkerCtx, _params: &Value) -> Result<(), WlError> {
        Err(WlError::new(ErrorKind::Unsupported, "gpu.mixed needs Direct3D 12 (Windows)"))
    }

    fn run_iteration(&mut self, _ctx: &workload_api::WorkerCtx) -> Result<workload_api::IterationResult, WlError> {
        Err(WlError::new(ErrorKind::Internal, "run_iteration before prepare"))
    }

    fn verify(
        &mut self,
        _ctx: &workload_api::WorkerCtx,
        _level: workload_api::VerifyLevel,
    ) -> workload_api::VerifyOutcome {
        workload_api::VerifyOutcome::Pass
    }

    fn teardown(&mut self) {}
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    width: u32,
    height: u32,
    detail: u32,
    objects: u32,
    texture_mib: u32,
    rays: u32,
    shade: u32,
    target_ms: u64,
    device: i64,
}

fn parse(params: &Value) -> Result<Params, WlError> {
    let Some(obj) = params.as_object() else {
        return Err(WlError::new(ErrorKind::Config, "params must be a JSON object"));
    };
    if let Some(k) = obj.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(WlError::new(
            ErrorKind::Config,
            format!("unknown parameter {k:?}; allowed: {}", KEYS.join(", ")),
        ));
    }
    let width = param_u64(params, "width", DEFAULT_WIDTH, MIN_WIDTH, MAX_WIDTH)?;
    let height = param_u64(params, "height", DEFAULT_HEIGHT, MIN_HEIGHT, MAX_HEIGHT)?;
    let detail = param_u64(params, "detail", DEFAULT_DETAIL, MIN_DETAIL, MAX_DETAIL)?;
    let objects = param_u64(params, "objects", DEFAULT_OBJECTS, 1, MAX_OBJECTS)?;
    let texture_mib = param_u64(params, "texture_mib", DEFAULT_TEXTURE_MIB, 1, MAX_TEXTURE_MIB)?;
    let rays = param_u64(params, "rays", DEFAULT_RAYS, 0, MAX_RAYS)?;
    let shade = param_u64(params, "shade_iters", DEFAULT_SHADE, 0, MAX_SHADE)?;
    let target_ms = param_u64(params, "target_ms", DEFAULT_TARGET_MS, 10, 250)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    // Every value is bounded by the limits above.
    Ok(Params {
        width: width as u32,
        height: height as u32,
        detail: detail as u32,
        objects: objects as u32,
        texture_mib: texture_mib as u32,
        rays: rays as u32,
        shade: shade as u32,
        target_ms,
        device,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// The scene (CPU side). Everything here is deterministic: no RNG, no seed, no time.
// ---------------------------------------------------------------------------------------------------------------------

/// Radial range of one mesh: 1 +- RADIUS_AMP (the noise and the per-vertex jitter together stay inside it).
const RADIUS_AMP: f32 = 0.08;
/// Scale of the room (instance 0): the camera is inside it.
const ROOM_SCALE: f32 = 10.0;
/// The camera and the light of the shaders (mixed_vs.hlsl EYE, mixed_ps.hlsl LIGHT): kept clear of every object.
#[cfg(test)]
const EYE: [f32; 3] = [0.0, 0.3, 0.0];
#[cfg(test)]
const LIGHT: [f32; 3] = [1.0, 1.5, -0.5];

fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// A hash of an integer lattice point, in [-1, 1).
fn lattice(x: u32, y: u32, octave: u32) -> f32 {
    let h = lowbias32(
        lowbias32(x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77)) ^ octave.wrapping_mul(0xC2B2_AE3D),
    );
    (h >> 8) as f32 / 8_388_608.0 - 1.0
}

fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Value noise at (u, v) in [0, 1) x [0, 1]: `period` lattice cells around the longitude (seamless) and period / 2 from
/// pole to pole. In [-1, 1].
fn value_noise(u: f32, v: f32, period: u32, octave: u32) -> f32 {
    let x = u * period as f32;
    let y = v * (period / 2) as f32;
    let (xf, yf) = (x.floor(), y.floor());
    let (fx, fy) = (smooth(x - xf), smooth(y - yf));
    let x0 = xf as u32 % period;
    let x1 = (x0 + 1) % period;
    let y0 = yf as u32;
    let y1 = y0 + 1;
    let a = lattice(x0, y0, octave) * (1.0 - fx) + lattice(x1, y0, octave) * fx;
    let b = lattice(x0, y1, octave) * (1.0 - fx) + lattice(x1, y1, octave) * fx;
    a * (1.0 - fy) + b * fy
}

/// Triangles of one mesh: the latitude rows stop half a step short of each pole, so there are detail - 1 bands of
/// 2 * detail triangles. (The two tiny pole holes are fine: a ray through one is a miss.)
fn triangle_count(detail: u32) -> u64 {
    2 * u64::from(detail) * u64::from(detail.saturating_sub(1))
}

/// Vertices of one mesh: a detail x detail grid, longitude by latitude.
fn vertex_count(detail: u32) -> u64 {
    u64::from(detail) * u64::from(detail)
}

/// The one mesh of the scene: a sphere of radius about 1 on a detail x detail longitude / latitude grid, radially
/// displaced by smooth multi-octave value noise (seamless around the longitude) plus a per-vertex jitter smaller than
/// the grid step, so every triangle is unique data. Returns (xyz per vertex, u32 triangle indices). The longitude wraps
/// (the last column joins the first); no triangle has zero area.
fn shell(detail: u32) -> (Vec<f32>, Vec<u32>) {
    let d = detail as usize;
    let tau = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    let jitter = (0.3 * pi / detail as f32).min(0.01);
    let cols: Vec<(f32, f32)> = (0..d).map(|i| (tau * i as f32 / detail as f32).sin_cos()).collect();
    let mut vertices = Vec::with_capacity(d * d * 3);
    for j in 0..d {
        let v = (j as f32 + 0.5) / detail as f32;
        let (slat, clat) = (pi * (v - 0.5)).sin_cos();
        for (i, &(slon, clon)) in cols.iter().enumerate() {
            let u = i as f32 / detail as f32;
            let noise =
                0.50 * value_noise(u, v, 6, 0) + 0.30 * value_noise(u, v, 12, 1) + 0.20 * value_noise(u, v, 24, 2);
            let jit = lattice(i as u32, j as u32, 3);
            let r = 1.0 + (RADIUS_AMP - jitter) * noise + jitter * jit;
            vertices.extend_from_slice(&[r * clat * clon, r * slat, r * clat * slon]);
        }
    }
    let mut indices = Vec::with_capacity(6 * d * d.saturating_sub(1));
    for j in 0..d.saturating_sub(1) {
        for i in 0..d {
            let i1 = (i + 1) % d;
            let (a, b, c, e) =
                ((j * d + i) as u32, (j * d + i1) as u32, ((j + 1) * d + i) as u32, ((j + 1) * d + i1) as u32);
            indices.extend_from_slice(&[a, c, b, b, c, e]);
        }
    }
    (vertices, indices)
}

/// Per instance: offset x, y, z and the uniform scale. Instance 0 is the room (scale 10 at the origin; the camera is
/// inside it). Instances 1.. are the same mesh at a smaller scale at fixed positions inside the room, clear of the
/// camera and of each other: three big ones (scale 1.5) 120 degrees apart, then scale-1 ones on a lattice, nearest
/// to the camera first.
fn instances(objects: u32) -> Vec<[f32; 4]> {
    let n = objects.max(1) as usize;
    let mut v = vec![[0.0, 0.0, 0.0, ROOM_SCALE]];
    let big = [[5.5, 0.5, 0.0], [-2.75, 0.5, 4.763], [-2.75, 0.5, -4.763]];
    for p in big {
        v.push([p[0], p[1], p[2], 1.5]);
    }
    if n > v.len() {
        // Scale-1 lattice points between 3.6 and 7.9 from the origin, away from the big ones, nearest first.
        let mut cells: Vec<(i32, [i32; 3])> = Vec::new();
        for a in -4..=4i32 {
            for b in -4..=4i32 {
                for c in -4..=4i32 {
                    let p = [a as f32 * 2.4, b as f32 * 2.4, c as f32 * 2.4];
                    let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                    let far_from_big = big.iter().all(|q| {
                        let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] >= 2.9 * 2.9
                    });
                    if (3.6 * 3.6..=7.9 * 7.9).contains(&r2) && far_from_big {
                        cells.push((a * a + b * b + c * c, [a, b, c]));
                    }
                }
            }
        }
        cells.sort();
        for (_, [a, b, c]) in cells {
            v.push([a as f32 * 2.4, b as f32 * 2.4, c as f32 * 2.4, 1.0]);
        }
    }
    v.truncate(n);
    v
}

/// The texel buffer as a 2D array of RGBA8 words with a power-of-two row length: (row length log2, rows, words). The
/// shaders index `(row << log2) + column`, always below `words`.
fn texel_layout(texture_mib: u32) -> (u32, u32, u64) {
    let words = u64::from(texture_mib.max(1)) << 18;
    let log2 = 63 - words.leading_zeros();
    let row_log2 = log2.div_ceil(2);
    // texture_mib * 2^18 is divisible by 2^row_log2 for every row_log2 <= 18 (<= 14 here).
    (row_log2, (words >> row_log2) as u32, words)
}

/// The 40-byte push block (`Push` in mixed_common.hlsli); word 0 (the frame index) is overwritten per frame by
/// `run_gfx`. Word 7 is the shader's test-only fault hook: 0 = off.
fn push_block(p: &Params, texel_row_log2: u32, texel_rows: u32, fault: u32) -> [u8; PUSH_BYTES as usize] {
    let words = [0, p.objects, p.detail, p.shade, p.width, p.height, p.rays, fault, texel_row_log2, texel_rows];
    let mut b = [0u8; PUSH_BYTES as usize];
    for (i, w) in words.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    b
}

/// VRAM the scene needs: the larger of the build peak (BLAS, TLAS, build scratch and the geometry buffers) and the
/// steady state (BLAS, TLAS, geometry, the texels and the frame buffers), plus the margin.
#[cfg_attr(not(windows), allow(dead_code))]
fn need_bytes(accel: AccelSizes, geometry_bytes: u64, texture_bytes: u64, frame_bytes: u64) -> u64 {
    let built = accel.blas_bytes.saturating_add(accel.tlas_bytes).saturating_add(geometry_bytes);
    let peak = built.saturating_add(accel.scratch_bytes);
    let steady = built.saturating_add(texture_bytes).saturating_add(frame_bytes);
    peak.max(steady).saturating_add(VRAM_MARGIN)
}

fn mib(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

/// Unsupported = this card can never hold the scene; Resource = not right now; Ok(()) also when `vram` is None.
#[cfg_attr(not(windows), allow(dead_code))]
fn vram_verdict(need: u64, vram: Option<VramInfo>) -> Result<(), WlError> {
    let Some(v) = vram else { return Ok(()) };
    // A shared-memory adapter reports little dedicated memory but a large budget.
    let capacity = v.dedicated_bytes.max(v.budget_bytes);
    if need > capacity {
        return Err(WlError::new(
            ErrorKind::Unsupported,
            format!("3D mixed needs about {} MiB of VRAM; this GPU has {} MiB", mib(need), capacity >> 20),
        ));
    }
    let free = v.budget_bytes.saturating_sub(v.usage_bytes);
    if need > free {
        return Err(WlError::new(
            ErrorKind::Resource,
            format!(
                "only {} MiB of VRAM free; 3D mixed needs {} MiB free (close programs that use the GPU)",
                free >> 20,
                mib(need)
            ),
        ));
    }
    Ok(())
}

/// After the scene is loaded: more in use than the budget means the driver would page it out.
#[cfg_attr(not(windows), allow(dead_code))]
fn over_budget(need: u64, vram: Option<VramInfo>) -> Result<(), WlError> {
    match vram {
        Some(v) if v.usage_bytes > v.budget_bytes => Err(WlError::new(
            ErrorKind::Resource,
            format!(
                "only {} MiB of VRAM available; 3D mixed needs {} MiB free (close programs that use the GPU)",
                v.budget_bytes >> 20,
                mib(need)
            ),
        )),
        _ => Ok(()),
    }
}

/// A frame this slow (`ms_per_frame`) is a card that cannot run the scene (a benchmark skips the part).
#[cfg_attr(not(windows), allow(dead_code))]
fn too_slow(ms_per_frame: f64) -> WlError {
    WlError::new(
        ErrorKind::Unsupported,
        format!(
            "this GPU needs about {ms_per_frame:.0} ms per frame of the 3D mixed scene (limit {MAX_SUBMIT_MS:.0} ms); \
             lower width/height, detail, objects or rays"
        ),
    )
}

/// Number of differing words.
#[cfg_attr(not(windows), allow(dead_code))]
fn count_diff(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[cfg(windows)]
mod dx {
    use super::*;
    use crate::backend::{
        AccelInstance, BufCopy, BufKind, GfxJob, GfxPass, GpuBackend, ImageKind, Job, MAX_TIMED_FRAMES, Mesh, Pass,
        QueueNeed,
    };
    use crate::check::{EqCheck, describe_report};
    use crate::d3d12::{Accel, Buffer, Dx, GfxKernel, Image};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use workload_api::{IterationResult, Metric, VerifyLevel, VerifyOutcome, WorkerCtx};

    const VS_DXIL: &[u8] = include_bytes!("../shaders/mixed_vs.dxil");
    const PS_DXIL: &[u8] = include_bytes!("../shaders/mixed_ps.dxil");
    const FILL_DXIL: &[u8] = include_bytes!("../shaders/mixed_fill.dxil");
    const VS: Shader = Shader { spirv: &[], dxil: VS_DXIL, bindings: &BINDINGS };
    const PS: Shader = Shader { spirv: &[], dxil: PS_DXIL, bindings: &BINDINGS };
    /// The texel fill: binding 0 is the texel buffer (u0), push constants n, seed, stride, pad.
    const FILL: Shader = Shader { spirv: &[], dxil: FILL_DXIL, bindings: &[Bind::ReadWrite] };
    const FILL_SEED: u32 = 0x9E37_79B9;
    const FILL_PUSH_BYTES: u32 = 16;
    /// Longest the acceleration-structure build may take.
    const BUILD_TIMEOUT: Duration = Duration::from_secs(120);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        /// Render only (the final frame is still copied into `readback`).
        Calibrate,
        /// Render, then the final frame copied to `out`.
        CopyOut,
        /// Render, then the GPU check pass against the golden; the report is copied to its readback buffer.
        Check,
    }

    /// The device and everything big prepare creates, filled step by step. `gpu` is the first field, so on every path
    /// (also an early `?`) the device is idled before any of the buffers (or the temporaries of a timed-out upload)
    /// goes.
    struct Scene {
        gpu: Dx,
        /// Upload buffers of the transfers in flight; dropped once the transfers are done.
        temps: Vec<Buffer>,
        accel: Option<Arc<Accel>>,
        indices: Option<Buffer>,
        vertices: Option<Buffer>,
        instances: Option<Buffer>,
        texels: Option<Buffer>,
    }

    impl Scene {
        /// A Device buffer holding `words`, filled through an Upload buffer.
        fn upload(&mut self, words: &[u32], timeout: Duration) -> Result<Buffer, WlError> {
            let bytes = std::mem::size_of_val(words) as u64;
            let dst = self.gpu.buffer(bytes, BufKind::Device)?;
            let tmp = self.gpu.buffer(bytes, BufKind::Upload)?;
            self.gpu.write(&tmp, words)?;
            self.temps.push(tmp);
            let src = self.temps.last().ok_or_else(|| WlError::new(ErrorKind::Internal, "upload buffer vanished"))?;
            self.gpu.transfer(&[], &[BufCopy { src, dst: &dst }], timeout)?;
            self.temps.clear();
            Ok(dst)
        }

        /// Fills the texel buffer with the fixed hash, in as many dispatches as needed (one grid-stride pass).
        fn fill_texels(&mut self, words: u64, timeout: Duration) -> Result<Buffer, WlError> {
            let tex = self.gpu.buffer(words * 4, BufKind::Device)?;
            let kernel = self.gpu.kernel(&FILL, FILL_PUSH_BYTES)?;
            let groups_x = u32::try_from(words.div_ceil(256))
                .unwrap_or(u32::MAX)
                .min(self.gpu.caps().max_group_count_x)
                .max(1);
            let n = u32::try_from(words).map_err(|_| WlError::new(ErrorKind::Internal, "texel buffer too large"))?;
            let mut push = [0u8; FILL_PUSH_BYTES as usize];
            for (i, w) in [n, FILL_SEED, groups_x * 256, 0u32].iter().enumerate() {
                push[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let bufs = [&tex];
            let job = Job {
                zero: &[],
                copies_in: &[],
                stress: Pass {
                    kernel: &kernel,
                    buffers: &bufs,
                    push: &push,
                    groups_x,
                    dispatches: 1,
                    frame_times: false,
                },
                check: None,
                copies_out: &[],
            };
            self.gpu.run(&job, timeout)?;
            Ok(tex)
        }
    }

    /// Everything prepare creates. `scene` (device first) is declared first so it drops, and idles the device,
    /// before the rest.
    #[cfg_attr(not(test), allow(dead_code))] // the measured sizes are read by the live tests
    struct Prepared {
        scene: Scene,
        kernel: GfxKernel,
        eq: EqCheck<Dx>,
        color: Image,
        depth: Image,
        /// Device buffer receiving the final color frame (the check pass compares it with `golden`).
        readback: Buffer,
        golden: Buffer,
        out: Buffer,
        push: [u8; PUSH_BYTES as usize],
        width: u32,
        height: u32,
        /// Vertices of one instance's draw (3 per triangle).
        vertex_count: u32,
        objects: u32,
        triangles: u64,
        frames: u32,
        timeout: Duration,
        pending_errors: u64,
        first: Option<String>,
        /// Percentage of pixels the first frame of the scene covers (prepare's empty-scene guard).
        coverage_pct: f64,
        /// BLAS, TLAS, geometry, texels and frame buffers: what stays allocated while it runs.
        scene_bytes: u64,
        /// What prepare measured, for the live tests: driver sizes, the VRAM the scene needed, ms per frame.
        sizes: AccelSizes,
        need: u64,
        geometry_bytes: u64,
        texture_bytes: u64,
        ms_per_frame: f64,
        vram_before: Option<VramInfo>,
        vram_after: Option<VramInfo>,
    }

    impl Prepared {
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
                    self.scene.gpu.run_gfx(&job, self.timeout)
                }
                Mode::CopyOut => {
                    let outs = [BufCopy { src: &self.readback, dst: &self.out }];
                    let job = GfxJob { zero: &[], stress, readback: &self.readback, check: None, copies_out: &outs };
                    self.scene.gpu.run_gfx(&job, self.timeout)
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
                    self.scene.gpu.run_gfx(&job, self.timeout)
                }
            }
        }

        /// Milliseconds for a calibration submit: GPU time when available, else wall clock.
        fn ms(&mut self, frames: u32, instances: u32) -> Result<f64, WlError> {
            let t0 = Instant::now();
            let ns = self.submit(frames, instances, Mode::Calibrate)?;
            Ok(ns.map_or(t0.elapsed().as_secs_f64() * 1e3, |n| n / 1e6))
        }

        /// Frames per submit and the milliseconds one frame takes. Ramps the instance count x8 so a card that is far
        /// too slow gives an Unsupported error, never a GPU hang: no submit is run when its estimate (or a measurement)
        /// exceeds MAX_SUBMIT_MS per frame.
        fn calibrate_frames(&mut self, target_ms: u64) -> Result<(u32, f64), WlError> {
            let objects = self.objects;
            // Cold first submits are slow on some drivers: a discarded warm-up.
            self.submit(1, 1, Mode::Calibrate)?;
            let mut inst = 1u32;
            let mut m = self.ms(1, 1)?;
            while inst < objects {
                let next = objects.min(inst.saturating_mul(8));
                let est = m * f64::from(next) / f64::from(inst);
                if est > MAX_SUBMIT_MS {
                    return Err(too_slow(est));
                }
                m = self.ms(1, next)?;
                inst = next;
            }
            // The estimate assumes a uniform per-instance cost, which is not true: check what was measured.
            if m > MAX_SUBMIT_MS {
                return Err(too_slow(m));
            }
            let ms4 = self.ms(4, objects)? / 4.0;
            if ms4 > MAX_SUBMIT_MS {
                return Err(too_slow(ms4));
            }
            Ok(((target_ms as f64 / ms4.max(1e-6)).round().clamp(1.0, MAX_FRAMES) as u32, ms4))
        }

        /// Test-only fault hook (push word 7): 0 = off; anything else perturbs every covered pixel.
        #[cfg(test)]
        fn set_fault(&mut self, fault: u32) {
            self.push[28..32].copy_from_slice(&fault.to_le_bytes());
        }

        /// Replaces the device-resident golden with `words` (via a temporary Upload buffer).
        #[cfg(test)]
        fn set_golden(&mut self, words: &[u32]) -> Result<(), WlError> {
            let tmp = self.scene.gpu.buffer(std::mem::size_of_val(words) as u64, BufKind::Upload)?;
            self.scene.gpu.write(&tmp, words)?;
            self.scene.gpu.transfer(&[], &[BufCopy { src: &tmp, dst: &self.golden }], self.timeout)
        }
    }

    pub(super) struct Mixed {
        state: Option<Prepared>,
    }

    impl Mixed {
        pub(super) fn new() -> Mixed {
            Mixed { state: None }
        }
    }

    impl Workload for Mixed {
        fn prepare(&mut self, _ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
            // A second prepare without a teardown must not hold two scenes in VRAM at once.
            self.state = None;
            let pr = parse(params)?;
            let timeout = Duration::from_millis((20 * pr.target_ms).max(10_000));
            let dev = u32::try_from(pr.device).ok();
            let gpu = Dx::open_with(dev, QueueNeed::Hybrid)?;
            let (w, h) = (pr.width, pr.height);
            let info = gpu.caps();
            if w > info.max_image_dimension_2d
                || h > info.max_image_dimension_2d
                || w > info.max_framebuffer_width
                || h > info.max_framebuffer_height
            {
                return Err(WlError::new(
                    ErrorKind::Config,
                    format!(
                        "{w}x{h} exceeds the device limits (maxImageDimension2D {}, maxFramebuffer {}x{})",
                        info.max_image_dimension_2d, info.max_framebuffer_width, info.max_framebuffer_height
                    ),
                ));
            }
            let mut scene = Scene {
                gpu,
                temps: Vec::new(),
                accel: None,
                indices: None,
                vertices: None,
                instances: None,
                texels: None,
            };

            // Sizes, before anything big is allocated.
            let vcount = u32::try_from(vertex_count(pr.detail)).map_err(|_| too_big())?;
            let tris = triangle_count(pr.detail);
            let icount = u32::try_from(tris * 3).map_err(|_| too_big())?;
            let sizes = scene.gpu.accel_sizes(vcount, icount, pr.objects)?;
            let geometry_bytes = u64::from(icount) * 4 + u64::from(vcount) * 12 + u64::from(pr.objects) * 16;
            let texture_bytes = u64::from(pr.texture_mib) << 20;
            let frame_bytes = u64::from(w) * u64::from(h) * 4 * 5;
            let need = need_bytes(sizes, geometry_bytes, texture_bytes, frame_bytes);
            let vram_before = scene.gpu.vram_info();
            vram_verdict(need, vram_before)?;

            // Build: the acceleration structure from the CPU mesh, then the geometry buffers, then the texels.
            let (verts, idx) = shell(pr.detail);
            let inst = instances(pr.objects);
            let accel_inst: Vec<AccelInstance> = inst
                .iter()
                .enumerate()
                .map(|(i, &[x, y, z, s])| AccelInstance {
                    transform: [s, 0.0, 0.0, x, 0.0, s, 0.0, y, 0.0, 0.0, s, z],
                    custom_index: i as u32,
                })
                .collect();
            scene.accel =
                Some(scene.gpu.build_accel(&Mesh { vertices: &verts, indices: &idx }, &accel_inst, BUILD_TIMEOUT)?);
            scene.indices = Some(scene.upload(&idx, timeout)?);
            drop(idx);
            let vwords: Vec<u32> = verts.iter().map(|v| v.to_bits()).collect();
            drop(verts);
            scene.vertices = Some(scene.upload(&vwords, timeout)?);
            drop(vwords);
            let iwords: Vec<u32> = inst.iter().flat_map(|p| p.iter().map(|v| v.to_bits())).collect();
            scene.instances = Some(scene.upload(&iwords, timeout)?);
            let (row_log2, rows, words) = texel_layout(pr.texture_mib);
            scene.texels = Some(scene.fill_texels(words, timeout)?);
            // The driver would page a scene that does not fit out, and the score would be meaningless.
            let vram_after = scene.gpu.vram_info();
            over_budget(need, vram_after)?;

            // Images, the pipeline (the buffers and the TLAS are root SRVs) and the check buffers.
            let color = scene.gpu.image(w, h, ImageKind::Color)?;
            let depth = scene.gpu.image(w, h, ImageKind::Depth)?;
            let kernel = {
                let (Some(i), Some(v), Some(n), Some(t)) =
                    (&scene.indices, &scene.vertices, &scene.instances, &scene.texels)
                else {
                    return Err(WlError::new(ErrorKind::Internal, "scene buffers missing"));
                };
                scene.gpu.gfx_kernel_bound(&VS, &PS, PUSH_BYTES, w, h, true, &[i, v, n, t], scene.accel.clone())?
            };
            let n_px = w * h;
            let bytes = u64::from(n_px) * 4;
            let readback = scene.gpu.buffer(bytes, BufKind::Device)?;
            let golden = scene.gpu.buffer(bytes, BufKind::Device)?;
            let out = scene.gpu.buffer(bytes, BufKind::Readback)?;
            let eq = EqCheck::new(&scene.gpu, n_px, MAX_RECORDS)?;

            let mut p = Prepared {
                scene,
                kernel,
                eq,
                color,
                depth,
                readback,
                golden,
                out,
                push: push_block(&pr, row_log2, rows, 0),
                width: w,
                height: h,
                vertex_count: icount,
                objects: pr.objects,
                triangles: tris,
                frames: 1,
                timeout,
                pending_errors: 0,
                first: None,
                coverage_pct: 0.0,
                scene_bytes: sizes
                    .blas_bytes
                    .saturating_add(sizes.tlas_bytes)
                    .saturating_add(geometry_bytes)
                    .saturating_add(texture_bytes)
                    .saturating_add(frame_bytes),
                sizes,
                need,
                geometry_bytes,
                texture_bytes,
                ms_per_frame: 0.0,
                vram_before,
                vram_after,
            };
            let (frames, ms_per_frame) = p.calibrate_frames(pr.target_ms)?;
            p.frames = frames;
            p.ms_per_frame = ms_per_frame;

            let n = n_px as usize;
            let mut a = vec![0u32; n];
            let mut b = vec![0u32; n];

            // Empty-scene guard: frame 0 only (no XOR accumulation); the clear is (0,0,0,1) = 0xFF000000 in RGBA8.
            p.submit(1, p.objects, Mode::CopyOut)?;
            p.scene.gpu.read(&p.out, &mut a)?;
            let covered = a.iter().filter(|&&px| px != 0xFF00_0000).count();
            if covered == 0 {
                return Err(WlError::new(ErrorKind::Internal, "mixed scene rendered empty"));
            }
            p.coverage_pct = covered as f64 * 100.0 / n as f64;

            // Golden: two identical full runs must agree bit-for-bit; it then lives only in GPU memory.
            p.submit(p.frames, p.objects, Mode::CopyOut)?;
            p.scene.gpu.read(&p.out, &mut a)?;
            p.submit(p.frames, p.objects, Mode::CopyOut)?;
            p.scene.gpu.read(&p.out, &mut b)?;
            let k = count_diff(&a, &b);
            if k > 0 {
                return Err(WlError::new(
                    ErrorKind::HardwareFault,
                    format!("GPU frame not deterministic in prepare: {k} of {n} pixels differ"),
                ));
            }
            // Device->Device copy of the second run's frame (`readback` == `a`): no CPU copy of the golden.
            p.scene.gpu.transfer(&[], &[BufCopy { src: &p.readback, dst: &p.golden }], p.timeout)?;
            drop((a, b));

            // Self-test: the check pass must find no mismatch against the fresh golden.
            p.submit(p.frames, p.objects, Mode::Check)?;
            let r = p.eq.read(&p.scene.gpu)?;
            if r.count != 0 {
                return Err(WlError::new(
                    ErrorKind::HardwareFault,
                    format!("mixed check self-test failed: {}", describe_report(&r)),
                ));
            }
            self.state = Some(p);
            Ok(())
        }

        fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
            let p = self
                .state
                .as_mut()
                .ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
            let ns = p.submit(p.frames, p.objects, Mode::Check)?;
            let report = p.eq.read(&p.scene.gpu)?;
            if report.count > 0 {
                p.pending_errors = p.pending_errors.saturating_add(u64::from(report.count));
                if p.first.is_none() {
                    p.first = Some(describe_report(&report));
                }
            }
            let ops = u64::from(p.frames).saturating_mul(u64::from(p.width)).saturating_mul(u64::from(p.height));
            let mut extra = Vec::new();
            if let Some(ns) = ns {
                extra.push(Metric { name: "gpu_ms".into(), unit: "ms".into(), value: ns / 1e6 });
            }
            extra.push(Metric { name: "frames".into(), unit: "count".into(), value: f64::from(p.frames) });
            extra.push(Metric {
                name: "triangles".into(),
                unit: "count".into(),
                value: f64::from(p.objects) * p.triangles as f64,
            });
            extra.push(Metric { name: "vram_mib".into(), unit: "MiB".into(), value: (p.scene_bytes >> 20) as f64 });
            extra.extend(workload_api::frametime::encode(p.scene.gpu.frame_ns()));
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
            Some(self.state.as_ref()?.scene.gpu.describe())
        }
    }

    fn too_big() -> WlError {
        WlError::new(ErrorKind::Config, "detail is too large for 32-bit vertex and index counts")
    }

    #[cfg(test)]
    mod live {
        use super::*;
        use workload_api::CancelToken;

        fn ctx() -> WorkerCtx {
            WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
        }

        fn prepared(w: &mut Mixed) -> &mut Prepared {
            w.state.as_mut().expect("prepared")
        }

        fn small() -> Value {
            json!({ "width": 320, "height": 180, "detail": 64, "texture_mib": 16, "target_ms": 20 })
        }

        /// A small scene prepares, runs 3 iterations and verifies Pass.
        #[test]
        #[ignore = "needs a D3D12 GPU with DXR 1.1"]
        fn mixed_small_scene_runs_and_verifies() {
            let c = ctx();
            let mut w = Mixed::new();
            w.prepare(&c, &small()).expect("prepare");
            let (frames, px) = (u64::from(prepared(&mut w).frames), u64::from(prepared(&mut w).width) * 180);
            for _ in 0..3 {
                let r = w.run_iteration(&c).expect("iteration");
                assert_eq!(r.ops, frames * px);
                assert_eq!(r.bytes, 0);
                let metric = |n: &str| r.extra.iter().find(|m| m.name == n).map(|m| m.value);
                assert!(metric("gpu_ms").is_some() && metric("triangles").is_some() && metric("vram_mib").is_some());
            }
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            let p = prepared(&mut w);
            // Whether STRESSBENCH_D3D12_DEBUG=1 really loaded the layer for this run (run with --nocapture).
            eprintln!("d3d12 debug layer: {}", if p.scene.gpu.debug_layer_active() { "active" } else { "not active" });
            println!(
                "small scene: coverage {:.1} %, frames {}, {:.3} ms/frame",
                p.coverage_pct, p.frames, p.ms_per_frame
            );
            assert!(p.coverage_pct > 5.0, "coverage {}", p.coverage_pct);
            w.teardown();
        }

        /// The test-only fault hook must make the check fail on most covered pixels, and be reversible.
        #[test]
        #[ignore = "needs a D3D12 GPU with DXR 1.1"]
        fn mixed_fault_hook_is_detected() {
            let c = ctx();
            let mut w = Mixed::new();
            w.prepare(&c, &small()).expect("prepare");
            w.run_iteration(&c).expect("iteration");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "unfaulted baseline");
            let covered = {
                let p = prepared(&mut w);
                (p.coverage_pct / 100.0 * f64::from(p.width * p.height)) as u64
            };
            prepared(&mut w).set_fault(1);
            w.run_iteration(&c).expect("iteration");
            match w.verify(&c, VerifyLevel::Full) {
                VerifyOutcome::Fail { errors, detail } => {
                    println!("fault: {errors} mismatching pixels (frame-0 coverage {covered})");
                    assert!(detail.contains("GPU-resident golden"), "{detail}");
                    assert!(errors >= covered / 2, "only {errors} mismatching pixels, frame-0 coverage {covered}");
                }
                VerifyOutcome::Pass => panic!("fault not detected"),
            }
            prepared(&mut w).set_fault(0);
            w.run_iteration(&c).expect("iteration");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "not reversible");
            w.teardown();
        }

        /// One wrong golden word is found exactly once (the check sees every pixel).
        #[test]
        #[ignore = "needs a D3D12 GPU with DXR 1.1"]
        fn mixed_wrong_golden_word_is_detected() {
            let c = ctx();
            let mut w = Mixed::new();
            w.prepare(&c, &small()).expect("prepare");
            let p = prepared(&mut w);
            let n = (p.width * p.height) as usize;
            p.scene.gpu.transfer(&[], &[BufCopy { src: &p.golden, dst: &p.out }], p.timeout).unwrap();
            let mut truth = vec![0u32; n];
            p.scene.gpu.read(&p.out, &mut truth).unwrap();
            let mut bad = truth.clone();
            bad[n / 2 + 7] ^= 0x0040_0000;
            p.set_golden(&bad).unwrap();
            w.run_iteration(&c).expect("iteration");
            match w.verify(&c, VerifyLevel::Full) {
                VerifyOutcome::Fail { errors, .. } => assert_eq!(errors, 1),
                VerifyOutcome::Pass => panic!("expected Fail"),
            }
            prepared(&mut w).set_golden(&truth).unwrap();
            w.run_iteration(&c).expect("iteration");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            w.teardown();
        }

        /// The default scene prepares, runs and verifies; a second prepare after teardown works (the first scene's
        /// VRAM is released) and the numbers of both prepares are printed.
        #[test]
        #[ignore = "needs a D3D12 GPU with DXR 1.1"]
        fn mixed_default_scene_twice() {
            let c = ctx();
            let params = MixedFactory.descriptor().default_params;
            let mut w = Mixed::new();
            for round in 0..2 {
                let t0 = Instant::now();
                w.prepare(&c, &params).expect("prepare");
                let prep = t0.elapsed().as_secs_f64();
                let (frames, px) = {
                    let p = prepared(&mut w);
                    (u64::from(p.frames), u64::from(p.width) * u64::from(p.height))
                };
                let r = w.run_iteration(&c).expect("iteration");
                assert_eq!(r.ops, frames * px);
                assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
                let p = prepared(&mut w);
                let m = |b: u64| b as f64 / f64::from(1 << 20);
                println!(
                    "round {round}: prepare {prep:.1} s, {:.3} ms/frame, {} frames/submit, coverage {:.1} %",
                    p.ms_per_frame, p.frames, p.coverage_pct
                );
                println!(
                    "  BLAS {:.0} MiB, TLAS {:.2} MiB, scratch {:.0} MiB, geometry {:.0} MiB, texels {:.0} MiB, \
                     need {:.0} MiB, scene {:.0} MiB",
                    m(p.sizes.blas_bytes), m(p.sizes.tlas_bytes), m(p.sizes.scratch_bytes), m(p.geometry_bytes),
                    m(p.texture_bytes), m(p.need), m(p.scene_bytes)
                );
                let vr = |v: Option<VramInfo>| {
                    v.map_or("n/a".to_string(), |v| {
                        format!(
                            "usage {:.0} MiB, budget {:.0} MiB, dedicated {:.0} MiB",
                            m(v.usage_bytes),
                            m(v.budget_bytes),
                            m(v.dedicated_bytes)
                        )
                    })
                };
                println!("  vram before: {}; after: {}", vr(p.vram_before), vr(p.vram_after));
                w.teardown();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(width: u32, height: u32, detail: u32, objects: u32, texture_mib: u32, rays: u32, shade: u32) -> Params {
        Params { width, height, detail, objects, texture_mib, rays, shade, target_ms: 100, device: -1 }
    }

    #[test]
    fn parse_defaults() {
        let d = parse(&json!({})).unwrap();
        assert_eq!(
            d,
            Params {
                width: DEFAULT_WIDTH as u32,
                height: DEFAULT_HEIGHT as u32,
                detail: DEFAULT_DETAIL as u32,
                objects: DEFAULT_OBJECTS as u32,
                texture_mib: DEFAULT_TEXTURE_MIB as u32,
                rays: DEFAULT_RAYS as u32,
                shade: DEFAULT_SHADE as u32,
                target_ms: 100,
                device: -1
            }
        );
        let desc = MixedFactory.descriptor();
        assert_eq!(parse(&desc.default_params).unwrap(), d);
        assert_eq!(
            (desc.id.as_str(), desc.version.as_str(), desc.name.as_str(), desc.ops_unit.as_str()),
            ("gpu.mixed", "0.1.0", "GPU 3D Mixed", "pixel")
        );
        // The schema's keys, x-order and the accepted keys agree, in the documented order.
        let order: Vec<&str> =
            desc.params_schema["x-order"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        assert_eq!(order, KEYS);
        let props = desc.params_schema["properties"].as_object().unwrap();
        assert!(KEYS.iter().all(|k| props.contains_key(*k)) && props.len() == KEYS.len());
        assert_eq!(desc.params_schema["additionalProperties"], json!(false));
        assert!(!props.contains_key("api") && !props.contains_key("visible"));
    }

    #[test]
    fn parse_ranges() {
        for bad in [
            json!({ "width": 63 }),
            json!({ "width": 7681 }),
            json!({ "height": 63 }),
            json!({ "height": 4321 }),
            json!({ "detail": 15 }),
            json!({ "detail": 4097 }),
            json!({ "objects": 0 }),
            json!({ "objects": 65 }),
            json!({ "texture_mib": 0 }),
            json!({ "texture_mib": 1025 }),
            json!({ "rays": 17 }),
            json!({ "shade_iters": 1025 }),
            json!({ "target_ms": 9 }),
            json!({ "target_ms": 251 }),
            json!({ "device": 16 }),
            json!({ "device": -2 }),
            json!({ "width": "wide" }),
            json!([1, 2]),
        ] {
            assert_eq!(parse(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
        assert_eq!(
            parse(&json!({
                "width": 64, "height": 64, "detail": 16, "objects": 1, "texture_mib": 1, "rays": 0, "shade_iters": 0,
                "target_ms": 10, "device": -1
            }))
            .unwrap(),
            Params { target_ms: 10, ..p(64, 64, 16, 1, 1, 0, 0) }
        );
        assert_eq!(
            parse(&json!({
                "width": 7680, "height": 4320, "detail": 4096, "objects": 64, "texture_mib": 1024, "rays": 16,
                "shade_iters": 1024, "target_ms": 250, "device": 15
            }))
            .unwrap(),
            Params { target_ms: 250, device: 15, ..p(7680, 4320, 4096, 64, 1024, 16, 1024) }
        );
    }

    #[test]
    fn parse_rejects_unknown_keys() {
        for key in ["api", "visible", "size_mib", "Width"] {
            let e = parse(&json!({ key: 1 })).expect_err(key);
            assert_eq!(e.kind, ErrorKind::Config);
            assert!(e.message.contains(key) && e.message.contains("allowed"), "{e}");
        }
    }

    #[test]
    fn shell_counts_range_and_determinism() {
        for detail in [16u32, 17, 64] {
            let (v, i) = shell(detail);
            assert_eq!(v.len() as u64, vertex_count(detail) * 3, "detail {detail}");
            assert_eq!(i.len() as u64, triangle_count(detail) * 3, "detail {detail}");
            assert_eq!(triangle_count(detail), 2 * u64::from(detail) * u64::from(detail - 1));
            assert!(i.iter().all(|&x| u64::from(x) < vertex_count(detail)), "index out of range");
            assert!(v.iter().all(|x| x.is_finite()), "NaN or inf vertex");
            let (v2, i2) = shell(detail);
            assert!(v == v2 && i == i2, "not deterministic");
        }
    }

    #[test]
    fn shell_has_no_degenerate_triangle_and_stays_in_its_radius() {
        let detail = 64u32;
        let (v, idx) = shell(detail);
        let at = |i: u32| [v[3 * i as usize], v[3 * i as usize + 1], v[3 * i as usize + 2]];
        for t in idx.chunks(3) {
            let (a, b, c) = (at(t[0]), at(t[1]), at(t[2]));
            assert!(t[0] != t[1] && t[1] != t[2] && t[0] != t[2], "repeated index in {t:?}");
            let (e1, e2) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            assert!(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2] > 0.0, "zero-area triangle {t:?}");
        }
        for p in v.chunks(3) {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((1.0 - RADIUS_AMP - 1e-4..=1.0 + RADIUS_AMP + 1e-4).contains(&r), "radius {r}");
        }
        // Every triangle is unique data: no two triangles share all three positions.
        let mut keys: Vec<[u32; 9]> = idx
            .chunks(3)
            .map(|t| {
                let mut k = [0u32; 9];
                for (n, &i) in t.iter().enumerate() {
                    for (m, x) in at(i).iter().enumerate() {
                        k[3 * n + m] = x.to_bits();
                    }
                }
                k
            })
            .collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len() as u64, triangle_count(detail));
    }

    #[test]
    fn shell_longitude_wraps_and_stops_short_of_the_poles() {
        let detail = 16u32;
        let (_, idx) = shell(detail);
        // The last column joins the first: some triangle uses both column 0 and column detail-1 of the same row band.
        assert!(
            idx.chunks(3).any(|t| t.iter().any(|&i| i % detail == 0) && t.iter().any(|&i| i % detail == detail - 1))
        );
        // Triangles only join rows of the grid: no vertex outside it, none of them at a pole (y = +-1 exactly).
        let (v, _) = shell(detail);
        assert!(v.chunks(3).all(|p| p[1].abs() / (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() < 0.999));
    }

    #[test]
    fn instances_room_ring_and_clearance() {
        assert_eq!(instances(1), vec![[0.0, 0.0, 0.0, ROOM_SCALE]]);
        for objects in [1u32, 2, 4, 5, 20, 64] {
            let v = instances(objects);
            assert_eq!(v.len(), objects as usize, "objects {objects}");
            assert_eq!(v[0], [0.0, 0.0, 0.0, 10.0], "instance 0 is the room");
            assert_eq!(v, instances(objects), "deterministic");
            assert_eq!(&v[..], &instances(64)[..v.len()], "the first n instances do not depend on n");
        }
        let v = instances(64);
        let room_wall = ROOM_SCALE * (1.0 - RADIUS_AMP);
        let dist = |a: &[f32; 4], b: &[f32; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        for (i, o) in v.iter().enumerate().skip(1) {
            assert!((1.0..=1.5).contains(&o[3]), "scale {}", o[3]);
            let reach = (1.0 + RADIUS_AMP) * o[3];
            // Inside the room, with a margin to its (lumpy) wall.
            assert!(dist(o, &[0.0; 3]) + reach <= room_wall - 0.1, "object {i} leaves the room");
            // Clear of the camera (EYE) and of the light.
            for (name, pt) in [("camera", EYE), ("light", LIGHT)] {
                assert!(dist(o, &pt) >= reach + 1.0, "object {i} too close to the {name}");
            }
            for (j, q) in v.iter().enumerate().skip(i + 1) {
                let min = reach + (1.0 + RADIUS_AMP) * q[3] + 0.1;
                assert!(dist(o, &[q[0], q[1], q[2]]) >= min, "objects {i} and {j} overlap");
            }
        }
        // The room does not contain the camera or the light outside its wall either.
        for pt in [EYE, LIGHT] {
            assert!(dist(&v[0], &pt) < room_wall);
        }
    }

    #[test]
    fn texel_layout_is_a_power_of_two_row_array_that_covers_the_words() {
        for mib in 1..=1024u32 {
            let (log2, rows, words) = texel_layout(mib);
            assert_eq!(words, u64::from(mib) * 262_144, "mib {mib}");
            assert_eq!(u64::from(rows) << log2, words, "mib {mib}: rows x row length must be the word count");
            assert!((1..=14).contains(&log2), "mib {mib}: row_log2 {log2}");
            assert!(rows >= 1);
            // The highest word the shaders can index is the last one.
            assert_eq!(((u64::from(rows) - 1) << log2) + ((1u64 << log2) - 1), words - 1, "mib {mib}");
        }
        assert_eq!(texel_layout(1), (9, 512, 1 << 18));
        assert_eq!(texel_layout(1024), (14, 16384, 1 << 28));
    }

    fn sizes() -> AccelSizes {
        AccelSizes { blas_bytes: 400 << 20, tlas_bytes: 1 << 20, scratch_bytes: 300 << 20 }
    }

    #[test]
    fn need_bytes_is_the_larger_of_peak_and_steady_plus_margin() {
        let (geometry, texture, frame) = (150u64 << 20, 1024u64 << 20, 50u64 << 20);
        let built = (400 + 1 + 150) << 20;
        let steady = built + (1024 + 50) * (1 << 20);
        assert_eq!(need_bytes(sizes(), geometry, texture, frame), steady + VRAM_MARGIN);
        // A small texture: the build peak (with the scratch buffer) is the larger one.
        let peak = built + (300 << 20);
        assert!(peak > built + (1 << 20) + (50 << 20));
        assert_eq!(need_bytes(sizes(), geometry, 1 << 20, frame), peak + VRAM_MARGIN);
        // No overflow.
        assert_eq!(need_bytes(AccelSizes { blas_bytes: u64::MAX, ..sizes() }, 1, 1, 1), u64::MAX);
    }

    fn vram(dedicated_mib: u64, budget_mib: u64, usage_mib: u64) -> Option<VramInfo> {
        Some(VramInfo {
            budget_bytes: budget_mib << 20,
            usage_bytes: usage_mib << 20,
            dedicated_bytes: dedicated_mib << 20,
        })
    }

    #[test]
    fn vram_verdict_cases() {
        let need = 2000u64 << 20;
        // Fits, also exactly: free == need and capacity == need.
        assert!(vram_verdict(need, vram(16_000, 14_000, 500)).is_ok());
        assert!(vram_verdict(need, vram(2000, 2000, 0)).is_ok());
        // One byte more than the free budget: not right now.
        let e = vram_verdict(need + 1, vram(2000, 2000, 0)).expect_err("1 byte over the capacity");
        assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
        let e = vram_verdict(need, vram(16_000, 14_000, 12_001)).expect_err("busy card");
        assert_eq!(e.kind, ErrorKind::Resource, "{e}");
        assert!(
            e.message.contains("close programs that use the GPU") && e.message.contains("only 1999 MiB of VRAM free"),
            "{e}"
        );
        assert!(vram_verdict(need, vram(16_000, 14_000, 12_000)).is_ok(), "free == need fits");
        // A small card can never hold it, whatever it is doing.
        for usage in [0, 100] {
            let e = vram_verdict(need, vram(1024, 1024, usage)).expect_err("small card");
            assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
            assert!(e.message.contains("2000 MiB of VRAM") && e.message.contains("1024 MiB"), "{e}");
        }
        // A shared-memory adapter: tiny dedicated memory, large budget.
        assert!(vram_verdict(need, vram(128, 8000, 1000)).is_ok());
        // Usage above the budget leaves nothing free.
        assert_eq!(
            vram_verdict(need, vram(16_000, 14_000, 15_000)).expect_err("over budget").kind,
            ErrorKind::Resource
        );
        // No budget information: the build decides.
        assert!(vram_verdict(u64::MAX, None).is_ok());
    }

    #[test]
    fn over_budget_after_the_load_is_a_resource_error() {
        let need = 2000u64 << 20;
        assert!(over_budget(need, None).is_ok());
        assert!(over_budget(need, vram(16_000, 14_000, 14_000)).is_ok());
        let e = over_budget(need, vram(16_000, 14_000, 14_001)).expect_err("paged out");
        assert_eq!(e.kind, ErrorKind::Resource, "{e}");
        assert!(e.message.contains("close programs that use the GPU"), "{e}");
    }

    #[test]
    fn too_slow_is_unsupported_and_names_the_limit() {
        let e = too_slow(312.4);
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert_eq!(
            e.message,
            "this GPU needs about 312 ms per frame of the 3D mixed scene (limit 250 ms); lower width/height, \
             detail, objects or rays"
        );
    }

    #[test]
    fn push_block_layout() {
        let pr = p(640, 360, 64, 7, 16, 3, 5);
        let (log2, rows, _) = texel_layout(16);
        let b = push_block(&pr, log2, rows, 0);
        assert_eq!(b.len() as u32, PUSH_BYTES);
        let word = |i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
        // frame, objects, detail, shade_iters, width, height, rays, fault, row_log2, rows
        assert_eq!(
            [word(0), word(1), word(2), word(3), word(4), word(5), word(6), word(7), word(8), word(9)],
            [0, 7, 64, 5, 640, 360, 3, 0, log2, rows]
        );
        assert_eq!(u32::from_le_bytes(push_block(&pr, log2, rows, 9)[28..32].try_into().unwrap()), 9);
        // 128 bytes is the most a graphics kernel may push (32 root-constant words).
        assert!(PUSH_BYTES <= 128 && PUSH_BYTES % 4 == 0);
    }

    #[test]
    fn max_frames_fits_timed_frames() {
        assert!(MAX_FRAMES as u32 <= crate::backend::MAX_TIMED_FRAMES);
    }

    #[test]
    fn the_scene_fits_the_graphics_limits_at_the_top_of_every_range() {
        // Indices and vertices stay below 2^32 and each device buffer below the 2 GiB bound-buffer limit at the
        // maximum.
        let d = MAX_DETAIL as u32;
        assert!(vertex_count(d) < 1 << 32 && triangle_count(d) * 3 < 1 << 32);
        assert!(triangle_count(d) * 3 * 4 < 1 << 31 && vertex_count(d) * 12 < 1 << 31);
        assert!(MAX_TEXTURE_MIB << 20 <= 1 << 31);
        // 3 vertices per triangle per instance in one draw.
        assert!(triangle_count(d) * 3 <= u64::from(u32::MAX));
    }

    #[test]
    fn the_shader_files_declare_the_layout_this_file_mirrors() {
        let common = include_str!("../shaders/mixed_common.hlsli");
        // Push words in the order of push_block.
        let order =
            ["frame", "objects", "detail", "shade_iters", "width", "height", "rays", "fault", "row_log2", "rows"];
        let mut at = 0;
        for name in order {
            let found = common[at..]
                .find(&format!("uint {name};"))
                .unwrap_or_else(|| panic!("push word {name} missing or out of order"));
            at += found + 1;
        }
        for decl in ["register(t0)", "register(t1)", "register(t2)", "register(t3)", "register(b0)"] {
            assert!(common.contains(decl), "{decl}");
        }
        assert!(include_str!("../shaders/mixed_ps.hlsl").contains("register(t4)"), "the TLAS is t4");
        assert_eq!(BINDINGS.len(), 4);
        assert!(include_str!("../shaders/mixed_ps.hlsl").contains("[earlydepthstencil]"));
        assert!(include_str!("../shaders/mixed_ps.hlsl").contains("RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH"));
    }
}
