//! Backend-neutral GPU interface: the job/value types and the `GpuBackend` trait the generic workloads (gpu.raster,
//! gpu.rt, `EqCheck`) are written against. Safe code only; `vk::Gpu` is the Vulkan implementation.
use std::sync::Arc;
use std::time::Duration;
use workload_api::WlError;

/// What the opened device must offer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum QueueNeed {
    /// A compute queue on Vulkan >= 1.2 (the original behaviour).
    Compute,
    /// A graphics+compute queue, Vulkan >= 1.3, dynamicRendering and logicOp.
    Graphics,
    /// Like `Compute`, plus VK_KHR_acceleration_structure / ray_query / deferred_host_operations and their features.
    RayQuery,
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

/// How a shader uses storage binding i (binding i == buffers[i] in a Pass). Vulkan ignores the kind
/// (all are storage-buffer descriptors); D3D12 (M6c2) maps Read -> SRV t-register, ReadWrite -> UAV u-register.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bind {
    Read,
    ReadWrite,
}

/// A compiled shader for every backend. M6c2a adds `pub dxil: &'static [u8]` (and a `name` if it needs one).
pub(crate) struct Shader {
    pub spirv: &'static [u8],
    /// Storage bindings in binding order (NOT counting the TLAS of an rt kernel, which is binding bindings.len()).
    pub bindings: &'static [Bind],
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
}

/// One submit: zero fills, copies in, a timed stress pass, an optional untimed check pass, copies out.
pub(crate) struct Job<'a, B: GpuBackend> {
    /// vkCmdFillBuffer(WHOLE_SIZE, 0) on each, before `copies_in`.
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
}

/// One graphics submit: zero fills, the timed frames, the final color frame copied into a buffer, an optional untimed
/// compute check pass over that buffer, copies out.
pub(crate) struct GfxJob<'a, B: GpuBackend> {
    /// vkCmdFillBuffer(WHOLE_SIZE, 0) on each, before rendering (e.g. the EqCheck report buffer).
    pub zero: &'a [&'a B::Buffer],
    /// Timed.
    pub stress: GfxPass<'a, B>,
    /// Device buffer >= w*h*4 bytes; receives the final color frame (tight rows, RGBA8 = one u32 per pixel).
    pub readback: &'a B::Buffer,
    /// Untimed compute pass after the image copy (EqCheck over `readback`).
    pub check: Option<Pass<'a, B>>,
    pub copies_out: &'a [BufCopy<'a, B>],
}

pub(crate) trait GpuBackend: Sized + Send + 'static {
    type Buffer: GpuBuffer + Send + 'static;
    type Kernel: Send + 'static;
    type Image: Send + 'static;
    type GfxKernel: Send + 'static;
    type Accel: GpuAccel + Send + Sync + 'static;

    /// `device` = backend-specific enumeration index, None = auto.
    fn open_with(device: Option<u32>, need: QueueNeed) -> Result<Self, WlError>;
    fn caps(&self) -> Caps;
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
}
