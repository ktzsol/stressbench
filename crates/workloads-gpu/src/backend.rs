//! Backend-neutral GPU interface: the job/value types and the `GpuBackend` trait the generic workloads (gpu.raster,
//! gpu.ray, `EqCheck`) are written against. Safe code only; `vk::Gpu` is the Vulkan implementation.
use std::sync::Arc;
use std::time::Duration;
use workload_api::{ErrorKind, WlError};

/// Most frames (dispatches) one timed pass may time individually; the timestamp pool/heap has this + 1 slots.
/// raster/rt MAX_FRAMES (4096) must not exceed it.
pub(crate) const MAX_TIMED_FRAMES: u32 = 4096;

/// Rejects a stress pass that asks for per-frame timestamps on more than MAX_TIMED_FRAMES frames. Never poisons.
pub(crate) fn check_frame_times(frame_times: bool, frames: u32) -> Result<(), WlError> {
    if frame_times && frames > MAX_TIMED_FRAMES {
        return Err(WlError::new(
            ErrorKind::Internal,
            format!("frame_times supports at most {MAX_TIMED_FRAMES} frames per submit"),
        ));
    }
    Ok(())
}

/// What the opened device must offer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum QueueNeed {
    /// A compute queue on Vulkan >= 1.2 (the original behaviour).
    Compute,
    /// A graphics+compute queue, Vulkan >= 1.3, dynamicRendering and logicOp.
    Graphics,
    /// Like `Compute`, plus VK_KHR_acceleration_structure / ray_query / deferred_host_operations and their features.
    RayQuery,
    /// Graphics plus RayQuery on one device (Direct3D 12 only: DXR tier 1.1 and output-merger logic ops). Vulkan:
    /// Unsupported.
    #[cfg_attr(not(windows), allow(dead_code))] // built by the D3D12 workload gpu.mixed only
    Hybrid,
}

impl QueueNeed {
    /// The device must draw (graphics pipelines, color/depth images, the logic op).
    #[cfg_attr(not(windows), allow(dead_code))] // read by d3d12 only
    pub(crate) fn graphics(self) -> bool {
        matches!(self, QueueNeed::Graphics | QueueNeed::Hybrid)
    }

    /// The device must build acceleration structures and run inline ray queries.
    #[cfg_attr(not(windows), allow(dead_code))] // read by d3d12 only
    pub(crate) fn rays(self) -> bool {
        matches!(self, QueueNeed::RayQuery | QueueNeed::Hybrid)
    }
}

/// Local-segment video memory of one adapter as this process sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))] // built by d3d12 only
pub(crate) struct VramInfo {
    /// What this process may use right now (DXGI Budget): it shrinks when other programs use the GPU.
    pub budget_bytes: u64,
    /// What this process uses now (DXGI CurrentUsage).
    pub usage_bytes: u64,
    /// DedicatedVideoMemory of the adapter (0 or small on shared-memory adapters).
    pub dedicated_bytes: u64,
}

/// Driver prebuild sizes for one BLAS + one TLAS (each rounded up the way `build_accel` allocates them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))] // built by d3d12 only
pub(crate) struct AccelSizes {
    pub blas_bytes: u64,
    pub tlas_bytes: u64,
    /// The larger of the two build scratch sizes (`build_accel` allocates one scratch buffer for both builds).
    pub scratch_bytes: u64,
}

/// Which memory a buffer lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BufKind {
    /// Device-local (Vulkan: DEVICE_LOCAL), storage + transfer src/dst.
    Device,
    /// Host-visible and coherent (Vulkan: HOST_VISIBLE | HOST_COHERENT), transfer src.
    Upload,
    /// Host-cached if possible, host-visible and coherent (Vulkan: HOST_VISIBLE | HOST_COHERENT), transfer dst.
    Readback,
}

/// Which attachment image to create.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ImageKind {
    /// R8G8B8A8_UNORM, color attachment + transfer source.
    Color,
    /// D32_SFLOAT, depth attachment.
    Depth,
}

/// Mesh data for one BLAS: `vertices` = xyz triples, `indices` = triangle list into them.
pub(crate) struct Mesh<'a> {
    pub vertices: &'a [f32],
    pub indices: &'a [u32],
}

/// One TLAS instance of the single BLAS; `transform` is a row-major 3x4 matrix.
pub(crate) struct AccelInstance {
    pub transform: [f32; 12],
    /// Must be < 1 << 24; read back in shaders as InstanceID.
    pub custom_index: u32,
}

/// How a shader uses storage binding i (binding i == buffers[i] in a Pass). Vulkan ignores the kind (all are
/// storage-buffer descriptors). D3D12 register convention, enforced in the shaders and in the root signature:
/// binding i -> Read: SRV t<i>, ReadWrite: UAV u<i>, space0 (register number == binding index, NOT compacted per
/// type); the TLAS of an rt kernel -> SRV t<bindings.len()>; push constants -> CBV b0 space0 (root constants).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bind {
    Read,
    ReadWrite,
}

/// A compiled shader for every backend.
pub(crate) struct Shader {
    pub spirv: &'static [u8],
    /// Signed DXIL container (shader model 6.6) with explicit registers per the `Bind` convention; empty if the
    /// shader has no D3D12 variant yet.
    #[cfg_attr(not(windows), allow(dead_code))] // read by d3d12 only
    pub dxil: &'static [u8],
    /// Storage bindings in binding order (NOT counting the TLAS of an rt kernel, which is binding bindings.len()).
    pub bindings: &'static [Bind],
}

/// Validates a DXBC/DXIL container header: len >= 32, bytes[0..4] == b"DXBC", digest bytes[4..20] not all zero
/// (retail D3D12 rejects unsigned DXIL), u32 LE at [24..28] == len.
#[allow(dead_code)] // called by d3d12 (cfg(windows)) and tests
pub(crate) fn check_dxil(code: &[u8]) -> Result<(), WlError> {
    let bad = |why: &str| Err(WlError::new(ErrorKind::Internal, format!("invalid DXIL container: {why}")));
    if code.len() < 32 {
        return bad("shorter than 32 bytes");
    }
    if &code[0..4] != b"DXBC" {
        return bad("missing DXBC magic");
    }
    if code[4..20].iter().all(|&b| b == 0) {
        return bad("unsigned (zero digest)");
    }
    let size = u32::from_le_bytes([code[24], code[25], code[26], code[27]]);
    if size as usize != code.len() {
        return bad("container size field does not match the length");
    }
    Ok(())
}

/// Backend-neutral device limits the generic workloads read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Caps {
    pub max_storage_buffer_range: u32,
    pub max_group_count_x: u32,
    pub max_image_dimension_2d: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
}

pub(crate) trait GpuBuffer {
    /// Size the buffer was created with.
    fn bytes(&self) -> u64;
}

pub(crate) trait GpuAccel {
    /// Triangles in the (single) BLAS.
    fn triangles(&self) -> u64;
}

/// Buffer-to-buffer copy of min(src.bytes, dst.bytes) bytes at offset 0.
pub(crate) struct BufCopy<'a, B: GpuBackend> {
    pub src: &'a B::Buffer,
    pub dst: &'a B::Buffer,
}

// Manual impls: a derive would add `B: Clone` / `B: Copy` bounds.
impl<B: GpuBackend> Clone for BufCopy<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: GpuBackend> Copy for BufCopy<'_, B> {}

/// One kernel bound to `buffers` (buffers[i] -> binding i), dispatched `dispatches` times with a
/// COMPUTE->COMPUTE (SHADER_WRITE -> SHADER_READ|SHADER_WRITE) barrier between consecutive dispatches.
pub(crate) struct Pass<'a, B: GpuBackend> {
    pub kernel: &'a B::Kernel,
    pub buffers: &'a [&'a B::Buffer],
    pub push: &'a [u8],
    pub groups_x: u32,
    pub dispatches: u32,
    /// Write a GPU timestamp after every dispatch so `GpuBackend::frame_ns` returns one time per dispatch (stress pass
    /// only; dispatches <= MAX_TIMED_FRAMES).
    pub frame_times: bool,
}

/// One submit: zero fills, copies in, a timed stress pass, an optional untimed check pass, copies out.
pub(crate) struct Job<'a, B: GpuBackend> {
    /// Zero-filled (whole buffer) before `copies_in`: Vulkan vkCmdFillBuffer, D3D12 CopyBufferRegion from a zeroed
    /// upload chunk.
    pub zero: &'a [&'a B::Buffer],
    pub copies_in: &'a [BufCopy<'a, B>],
    /// Timed: the timestamps bracket exactly this pass.
    pub stress: Pass<'a, B>,
    /// Untimed, after the stress pass.
    pub check: Option<Pass<'a, B>>,
    pub copies_out: &'a [BufCopy<'a, B>],
}

/// `frames` frames rendered back to back into `color`/`depth`. Push-constant word 0 is the frame index: run_gfx pushes
/// `push` (len == kernel.push_bytes) once, then before frame k pushes the 4 bytes `k as u32` at offset 0.
pub(crate) struct GfxPass<'a, B: GpuBackend> {
    pub kernel: &'a B::GfxKernel,
    pub color: &'a B::Image,
    pub depth: &'a B::Image,
    pub push: &'a [u8],
    pub vertex_count: u32,
    pub instance_count: u32,
    pub frames: u32,
    /// Write a GPU timestamp after every frame so `GpuBackend::frame_ns` returns one time per frame (frames <=
    /// MAX_TIMED_FRAMES).
    pub frame_times: bool,
}

/// One graphics submit: zero fills, the timed frames, the final color frame copied into a buffer, an optional untimed
/// compute check pass over that buffer, copies out.
pub(crate) struct GfxJob<'a, B: GpuBackend> {
    /// Zero-filled (whole buffer) before rendering (e.g. the EqCheck report buffer): Vulkan vkCmdFillBuffer, D3D12
    /// CopyBufferRegion from a zeroed upload chunk.
    pub zero: &'a [&'a B::Buffer],
    /// Timed.
    pub stress: GfxPass<'a, B>,
    /// Device buffer >= w*h*4 bytes; receives the final color frame (tight rows, RGBA8 = one u32 per pixel).
    pub readback: &'a B::Buffer,
    /// Untimed compute pass after the image copy (EqCheck over `readback`).
    pub check: Option<Pass<'a, B>>,
    pub copies_out: &'a [BufCopy<'a, B>],
}

/// What the visible-mode window shows once per batch. Never timed, never checked, never touches frame_ns.
#[cfg_attr(not(windows), allow(dead_code))] // the backends read the fields only on Windows
pub(crate) enum DisplayFrame<'a, B: GpuBackend> {
    /// gpu.raster: one frame of `kernel` (built with xor = false) into `color`/`depth`, color cleared to (0,0,0,1) and
    /// depth cleared first; `push` is the full push block (len == kernel push_bytes) pushed as is (no per-frame word-0
    /// rewrite). `color` (w x h) is then shown.
    Gfx {
        kernel: &'a B::GfxKernel,
        color: &'a B::Image,
        depth: &'a B::Image,
        push: &'a [u8],
        vertex_count: u32,
        instance_count: u32,
    },
    /// gpu.ray: `pass` (dispatches == 1, frame_times == false) writes one RGBA8 word per pixel (R = low byte, A = 255)
    /// into `pixels`, row r at word r * pitch; pitch = align_up(w, 64) words, so the row pitch in bytes is a multiple of
    /// 256. Pixels (w x h) are then shown.
    Compute { pass: Pass<'a, B>, pixels: &'a B::Buffer, pitch: u32, width: u32, height: u32 },
}

pub(crate) trait GpuBackend: Sized + Send + 'static {
    type Buffer: GpuBuffer + Send + 'static;
    type Kernel: Send + 'static;
    type Image: Send + 'static;
    type GfxKernel: Send + 'static;
    type Accel: GpuAccel + Send + Sync + 'static;
    /// The visible-mode window and swapchain (see `display`).
    type Display: Send + 'static;

    /// Display name of the API for window titles: "Direct3D 12" / "Vulkan".
    const API_NAME: &'static str;

    /// Visible mode for the ray workload: the window, swapchain, display kernel and presents live on a second instance
    /// of the backend, so the traced (checked) device never does swapchain work. (Vulkan on NVIDIA: swapchain work on
    /// the tracing device drops it into a slow ray-query state that returns different low bits.)
    const DISPLAY_OWN_DEVICE: bool = false;

    /// `device` = backend-specific enumeration index, None = auto.
    fn open_with(device: Option<u32>, need: QueueNeed) -> Result<Self, WlError>;
    /// Like `open_with`, but the device can present to a Win32 window (Vulkan: surface + swapchain extensions and a
    /// graphics+compute queue family with Win32 presentation support, whatever `need` is; D3D12: unchanged).
    /// Errors: ErrorKind::Unsupported, message starting "visible mode: ".
    fn open_present(device: Option<u32>, need: QueueNeed) -> Result<Self, WlError>;
    fn caps(&self) -> Caps;
    /// The adapter index this instance runs on, in the numbering `open_with`/`open_present` accept, when the backend can
    /// report it. Used to open the display instance on the same adapter.
    fn adapter_index(&self) -> Option<u32> {
        None
    }
    /// True when ray-query tracing on this device starts slow and speeds up after a few seconds of GPU work
    /// (seen on NVIDIA Vulkan), so `gpu.ray` warms the device up in prepare.
    fn rt_needs_warmup(&self) -> bool {
        false
    }
    /// Device identity for `Workload::describe`.
    fn describe(&self) -> serde_json::Value;
    fn buffer(&self, bytes: u64, kind: BufKind) -> Result<Self::Buffer, WlError>;
    #[allow(dead_code)] // reached only from tests today (set_golden); used by M6c2
    fn write(&self, buf: &Self::Buffer, words: &[u32]) -> Result<(), WlError>;
    fn read(&self, buf: &Self::Buffer, words: &mut [u32]) -> Result<(), WlError>;
    fn kernel(&self, code: &Shader, push_bytes: u32) -> Result<Self::Kernel, WlError>;
    fn rt_kernel(&self, code: &Shader, push_bytes: u32, accel: Arc<Self::Accel>) -> Result<Self::Kernel, WlError>;
    fn image(&self, w: u32, h: u32, kind: ImageKind) -> Result<Self::Image, WlError>;
    fn gfx_kernel(
        &self,
        vs: &Shader,
        ps: &Shader,
        push_bytes: u32,
        w: u32,
        h: u32,
        xor: bool,
    ) -> Result<Self::GfxKernel, WlError>;
    fn build_accel(
        &mut self,
        mesh: &Mesh<'_>,
        instances: &[AccelInstance],
        timeout: Duration,
    ) -> Result<Arc<Self::Accel>, WlError>;
    fn run(&mut self, job: &Job<'_, Self>, timeout: Duration) -> Result<Option<f64>, WlError>;
    fn run_gfx(&mut self, job: &GfxJob<'_, Self>, timeout: Duration) -> Result<Option<f64>, WlError>;
    fn transfer(&mut self, zero: &[&Self::Buffer], copies: &[BufCopy<'_, Self>], timeout: Duration)
    -> Result<(), WlError>;
    /// GPU ns of each dispatch / frame of the last `run` / `run_gfx` whose stress pass set `frame_times`, in order;
    /// empty when the last run did not ask for them, timestamps are unavailable, or the timestamps were not
    /// monotonic. Cleared at the start of every `run` / `run_gfx`.
    fn frame_ns(&self) -> &[f64];
    /// Opens the window (crate::d3d12::window::Window, title `title`, frames w x h) and a swapchain on it that presents
    /// without waiting for vblank. Fails (ErrorKind::Unsupported, "visible mode: ...") if the Gpu was not opened with
    /// `open_present` or presentation is not possible; no headless fallback.
    fn display(&mut self, title: &str, w: u32, h: u32) -> Result<Self::Display, WlError>;
    /// Records `frame`, copies/scales its image into the next swapchain image, submits, waits (`timeout`, same
    /// hang/poison/debug-layer/validation handling as `run`) and presents. Returns Ok(false) without touching the GPU
    /// when the window was closed by the user or is minimized (or, Vulkan, the surface extent is 0 or acquire timed
    /// out); Ok(true) when a frame was presented. Must not modify frame_ns.
    fn present(
        &mut self,
        display: &mut Self::Display,
        frame: &DisplayFrame<'_, Self>,
        timeout: Duration,
    ) -> Result<bool, WlError>;
    /// Sets the window title without blocking (posted to the window thread).
    fn set_display_title(display: &Self::Display, title: &str);
    /// Test hook forwarding to the Display's window: `Window::request_close`.
    #[cfg(test)]
    fn display_request_close(display: &Self::Display);
    /// Test hook forwarding to the Display's window: `Window::showing`.
    #[cfg(test)]
    fn display_showing(display: &Self::Display) -> bool;
}

/// Live-test helper (M10f1): checks one iteration's metrics carry a sane frame-time histogram and prints the numbers.
/// Needs the "gpu_ms" and "frames" metrics next to the `ft_*` ones, and a batch of at least 4 frames.
#[cfg(test)]
pub(crate) fn assert_frame_hist(backend: &str, scene: &str, extra: &[workload_api::Metric]) {
    use workload_api::frametime::{self, FIRST_METRIC};
    let metric = |n: &str| extra.iter().find(|m| m.name == n).map(|m| m.value);
    let frames = metric("frames").expect("frames metric");
    let gpu_ms = metric("gpu_ms").expect("gpu_ms metric (timestamps)");
    assert!(frames >= 4.0, "{backend} {scene}: only {frames} frames per batch");
    let h = frametime::decode(extra).expect("frame-time histogram");
    assert_eq!(h.frames as f64, frames, "{backend} {scene}: histogram frames vs frames metric");
    assert!(0.0 < h.min_ms && h.min_ms <= h.max_ms, "{backend} {scene}: min {} max {}", h.min_ms, h.max_ms);
    let mean = gpu_ms / frames;
    assert!(h.min_ms >= 0.25 * mean, "{backend} {scene}: min {} ms < 0.25 * mean {mean} ms", h.min_ms);
    let first = metric(FIRST_METRIC).expect("ft_first_ms");
    // Median bucket (cumulative count crossing half the frames), over all frames and over frames 1.. only.
    let median = |buckets: &std::collections::BTreeMap<u32, u64>| {
        let total: u64 = buckets.values().sum();
        let mut cum = 0;
        for (&i, &n) in buckets {
            cum += n;
            if cum * 2 >= total {
                let (lo, hi) = frametime::bucket_bounds_ns(i);
                return (lo / 1e6, hi / 1e6);
            }
        }
        panic!("empty histogram");
    };
    let (lo, hi) = median(&h.buckets);
    assert!(lo >= mean / 2.0 && hi <= mean * 2.0, "{backend} {scene}: median bucket [{lo}, {hi}) ms vs mean {mean} ms");
    let mut rest = h.buckets.clone();
    for &i in h.first.keys() {
        if let Some(n) = rest.get_mut(&i) {
            *n -= 1;
        }
    }
    rest.retain(|_, n| *n > 0);
    let (rlo, rhi) = median(&rest);
    println!(
        "FRAMETIMES {backend} {scene}: frames {frames} min {:.4} mean {mean:.4} max {:.4} first {first:.4} ms; \
         median(1..) bucket [{rlo:.4}, {rhi:.4}) ms; median(all) bucket [{lo:.4}, {hi:.4}) ms",
        h.min_ms, h.max_ms
    );
}

#[cfg(test)]
mod tests {
    use super::check_dxil;

    fn good() -> Vec<u8> {
        let mut v = vec![0u8; 40];
        v[0..4].copy_from_slice(b"DXBC");
        v[4] = 1;
        v[24..28].copy_from_slice(&40u32.to_le_bytes());
        v
    }

    #[test]
    fn check_dxil_accepts_and_rejects() {
        assert!(check_dxil(&good()).is_ok());
        assert!(check_dxil(&good()[..20]).is_err(), "short");
        let mut v = good();
        v[0] = b'X';
        assert!(check_dxil(&v).is_err(), "magic");
        let mut v = good();
        v[4] = 0;
        assert!(check_dxil(&v).is_err(), "zero digest");
        let mut v = good();
        v[24] = 41;
        assert!(check_dxil(&v).is_err(), "size mismatch");
    }
}
