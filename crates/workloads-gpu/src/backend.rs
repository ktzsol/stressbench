//! Backend-neutral GPU interface: the job/value types and the `GpuBackend` trait the generic workloads (gpu.raster,
//! gpu.rt, `EqCheck`) are written against. Safe code only; `vk::Gpu` is the Vulkan implementation.
use std::sync::Arc;
use std::time::Duration;
use workload_api::{ErrorKind, WlError};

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
    #[allow(dead_code)] // read by d3d12 (M6c2b wires the raster shaders)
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
