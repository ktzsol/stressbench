//! Minimal Direct3D 12 layer (windows crate). With `vk`, the only module in this crate allowed to use `unsafe`.
//! M6c2a: device + identity, buffers, root-signature compute kernels, `run` / `transfer`. M6c2b1: images and graphics
//! kernels, `run_gfx`. M6c2b2: DXR 1.1 acceleration structures (`build_accel`) and inline-ray-query compute kernels
//! (`rt_kernel`).
//!
//! Vulkan-parity contracts (what generic code relies on):
//! * Every submit waits for its fence before returning; a timeout, device removal or any failure after
//!   `ExecuteCommandLists` poisons the `Dx` (all later calls return the stored error). Validation errors never poison.
//! * Device buffers rest in COMMON between submits (they decay to it when the queue drains); each recording tracks
//!   transitions itself. Upload (GENERIC_READ) and Readback (COPY_DEST) buffers are never transitioned.
//! * Image resource-state invariant: every `Image` is in COMMON at every submit boundary. Images are created in COMMON
//!   and each `run_gfx` recording transitions them explicitly out of and back to COMMON (non-simultaneous-access
//!   textures do not decay after `ExecuteCommandLists`, and RENDER_TARGET / DEPTH_WRITE cannot be implicitly promoted).
//!   Image transitions are explicit before/after pairs, not tracked in `Rec::states`.
//! * `Job::zero` / `GfxJob::zero` / transfer zero are CopyBufferRegion loops from a zeroed upload chunk.
//! * `run` returns the GPU nanoseconds between the two timestamps that bracket the stress pass only; `None` if
//!   timestamps are unavailable or went backwards.
//! * Register convention (see `backend::Bind`): binding i -> SRV t<i> (Read) / UAV u<i> (ReadWrite), push constants
//!   -> root constants at b0; shader resources are root descriptors; images own small non-shader-visible RTV/DSV
//!   heaps. An rt kernel's TLAS is one more root SRV right after the bindings (register t<bindings.len()>).
//! * Acceleration-structure state rule: the BLAS and TLAS buffers are created in, and never leave,
//!   D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE (never tracked by `Rec`; that state cannot decay or be
//!   transitioned away from). `Accel` follows the Buffer/Kernel lifetime policy (dropped after the `Dx`; no per-object
//!   leak).
use crate::backend::{
    self, AccelInstance, Bind, BufCopy, BufKind, Caps, DisplayFrame, GfxJob, GpuAccel, GpuBackend, GpuBuffer, ImageKind,
    Job, Mesh, Pass, QueueNeed, Shader,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::time::Duration;
use windows::Wdk::Graphics::Direct3D::{
    D3DKMT_ADAPTERADDRESS, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID, D3DKMT_QUERYADAPTERINFO,
    D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo, KMTQAITYPE_ADAPTERADDRESS,
};
use windows::Win32::Foundation::{
    CloseHandle, E_OUTOFMEMORY, GetLastError, HANDLE, RECT, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R8G8B8A8_TYPELESS,
    DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_DEVICE_HUNG,
    DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET, DXGI_ERROR_NOT_FOUND, DXGI_FEATURE_PRESENT_ALLOW_TEARING,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING,
    DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIAdapter1, IDXGIDevice, IDXGIFactory5, IDXGIFactory6, IDXGIOutput, IDXGISwapChain3,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{BOOL, Interface, PCWSTR};
use workload_api::{ErrorKind, WlError};

/// Largest single zero-fill copy; also the size of the zeroed upload chunk.
const ZERO_CHUNK: u64 = 4 << 20;
/// How long `Dx::drop` waits for the queue to drain.
const DROP_WAIT: Duration = Duration::from_secs(10);
/// Mirrors vk::MAX_BINDINGS.
const MAX_BINDINGS: usize = 4;
/// Most buffers `gfx_kernel_bound` binds (root SRVs t0..t7; the TLAS comes after them).
const MAX_GFX_BUFFERS: usize = 8;
/// D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION.
const MAX_GROUPS_X: u32 = 65_535;

fn internal(msg: impl Into<String>) -> WlError {
    WlError::new(ErrorKind::Internal, msg.into())
}

/// Maps an HRESULT failure to the engine's error kinds.
fn hr_err(what: &str, e: &windows::core::Error) -> WlError {
    let c = e.code();
    if c == DXGI_ERROR_DEVICE_REMOVED || c == DXGI_ERROR_DEVICE_HUNG || c == DXGI_ERROR_DEVICE_RESET {
        WlError::new(ErrorKind::HardwareFault, format!("GPU reset ({what}: {e})"))
    } else if c == E_OUTOFMEMORY {
        WlError::new(ErrorKind::Resource, format!("{what}: {e}"))
    } else {
        WlError::new(ErrorKind::Internal, format!("{what}: {e}"))
    }
}

/// A failure while creating or probing the device: a GPU fault or out-of-memory keeps its kind (`hr_err`);
/// anything else means this adapter cannot run the workload (`unsupported` is that message).
fn create_err(what: &str, e: &windows::core::Error, unsupported: String) -> WlError {
    let mapped = hr_err(what, e);
    match mapped.kind {
        ErrorKind::HardwareFault | ErrorKind::Resource => mapped,
        _ => WlError::new(ErrorKind::Unsupported, unsupported),
    }
}

/// Win32 event handle; owned, closed on drop.
struct Event(HANDLE);

// SAFETY: a Win32 event handle is a process-wide kernel object reference with no thread affinity; waiting on / closing
// it from any thread is allowed, and `Dx` hands it to one thread at a time.
unsafe impl Send for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the handle was created by CreateEventW and is closed exactly once, here.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// D3D12_RAYTRACING_MAX_INSTANCES_PER_TOP_LEVEL_ACCELERATION_STRUCTURE.
const MAX_TLAS_INSTANCES: u64 = 1 << 24;
/// D3D12_RAYTRACING_MAX_PRIMITIVES_PER_BOTTOM_LEVEL_ACCELERATION_STRUCTURE.
const MAX_BLAS_PRIMITIVES: u64 = 1 << 29;
/// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT.
const AS_ALIGN: u64 = 256;

/// The build flags of every BLAS and TLAS this layer builds or sizes.
const AS_BUILD_FLAGS: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;

/// The one opaque indexed-triangle geometry of the BLAS (R32_UINT indices, R32G32B32_FLOAT vertices, stride 12).
fn blas_geometry(index_count: u32, vertex_count: u32, index_va: u64, vertex_va: u64) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: DXGI_FORMAT_R32_UINT,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: index_count,
                VertexCount: vertex_count,
                IndexBuffer: index_va,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertex_va, StrideInBytes: 12 },
            },
        },
    }
}

/// BLAS build inputs over `geom`; the result points at `geom`, which must outlive every use of it.
fn blas_inputs(geom: &D3D12_RAYTRACING_GEOMETRY_DESC) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: AS_BUILD_FLAGS,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geom },
    }
}

/// TLAS build inputs over `inst_count` instance descs at `instance_va`.
fn tlas_inputs(inst_count: u32, instance_va: u64) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: AS_BUILD_FLAGS,
        NumDescs: inst_count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instance_va },
    }
}

/// BLAS + TLAS, both committed DEFAULT-heap buffers created in and never leaving
/// D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE (never tracked by Rec, never decays).
/// The TLAS references the BLAS by GPU VA, so both live together. Immutable after build.
pub(crate) struct Accel {
    _blas: ID3D12Resource,
    _tlas: ID3D12Resource,
    tlas_va: u64,
    triangles: u64,
}

impl GpuAccel for Accel {
    fn triangles(&self) -> u64 {
        self.triangles
    }
}

pub(crate) struct Buffer {
    res: ID3D12Resource,
    va: u64,
    bytes: u64,
    kind: BufKind,
}

impl GpuBuffer for Buffer {
    fn bytes(&self) -> u64 {
        self.bytes
    }
}

pub(crate) struct Kernel {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    bindings: Vec<Bind>,
    push_bytes: u32,
    /// Root parameter index of binding 0: 1 if the kernel has root constants (param 0), else 0.
    first_binding_param: u32,
    /// rt kernels only: the TLAS, bound as a root SRV at root param first_binding_param + bindings.len()
    /// (register t<bindings.len()>). Keeps the Accel alive as long as the kernel.
    accel: Option<Arc<Accel>>,
}

pub(crate) struct Image {
    res: ID3D12Resource,
    kind: ImageKind,
    w: u32,
    h: u32,
    /// Non-shader-visible. Color: 2 RTVs, [0] R8G8B8A8_UNORM (clear only), [1] R8G8B8A8_UINT (draw, logic op).
    /// Depth: 1 DSV (D32_FLOAT). Kept alive for the handles below.
    _heap: ID3D12DescriptorHeap,
    /// CPU handles into `_heap`: color = [unorm, uint], depth = [dsv, dsv].
    cpu: [D3D12_CPU_DESCRIPTOR_HANDLE; 2],
    /// Color only, and only when w*4 % 256 != 0: Device buffer of row_pitch*h bytes for the 256-B-pitched texture
    /// copy, repacked row by row into the job's tight-row readback.
    staging: Option<Buffer>,
    /// Color only: align_up(w*4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT); 0 for depth.
    row_pitch: u32,
}

pub(crate) struct GfxKernel {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    push_bytes: u32,
    w: u32,
    h: u32,
    /// Root SRVs after the constants (root parameter 1 + i = `srv_vas[i]`): the bound buffers in order, then the TLAS.
    /// Empty for a kernel from `gfx_kernel`.
    srv_vas: Vec<u64>,
    /// Keep the bound buffers' resources and the accel alive as long as the kernel (`srv_vas` are their addresses).
    _bound: Vec<ID3D12Resource>,
    _accel: Option<Arc<Accel>>,
}

struct Ident {
    index: u32,
    name: String,
    vendor_id: u32,
    device_id: u32,
    luid: [u8; 8],
    umd_version: Option<String>,
    /// (domain, bus, device, function)
    pci: Option<(u32, u32, u32, u32)>,
}

impl Ident {
    /// The identity of hardware adapter `index` (`hw_adapters` order).
    fn of(index: u32, adapter: &IDXGIAdapter1, desc: &DXGI_ADAPTER_DESC1) -> Ident {
        // SAFETY: valid adapter; the GUID pointer lives across the call.
        let umd_version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok().map(|v| {
            let v = v as u64;
            format!("{}.{}.{}.{}", v >> 48, (v >> 32) & 0xffff, (v >> 16) & 0xffff, v & 0xffff)
        });
        Ident {
            index,
            name: adapter_name(desc),
            vendor_id: desc.VendorId,
            device_id: desc.DeviceId,
            luid: luid_bytes(desc.AdapterLuid),
            umd_version,
            pci: pci_address(desc.AdapterLuid),
        }
    }

    /// The JSON `Workload::describe` reports for a D3D12 device on this adapter.
    fn describe(&self) -> serde_json::Value {
        let pci = self.pci.map(|(d, b, dev, f)| format!("{d:08X}:{b:02X}:{dev:02X}.{f:X}"));
        let luid = self.luid.iter().map(|b| format!("{b:02x}")).collect::<String>();
        serde_json::json!({
            "kind": "gpu",
            "api": "d3d12",
            "name": self.name,
            "vendor_id": self.vendor_id,
            "device_id": self.device_id,
            "umd_version": self.umd_version,
            "d3d12_index": self.index,
            "pci_bus_id": pci,
            "luid": luid,
        })
    }
}

/// What a `gpu.raster` / `gpu.ray` run on hardware adapter `device` (`-1` = the first) reports as its device info, from
/// DXGI alone: no D3D12 device is created. None when there is no such adapter or no DXGI.
pub(crate) fn device_info(device: i64) -> Option<serde_json::Value> {
    let index = u32::try_from(device).unwrap_or(0);
    let adapters = hw_adapters().ok()?;
    let (adapter, desc) = adapters.get(index as usize)?;
    Some(Ident::of(index, adapter, desc).describe())
}

pub(crate) struct Dx {
    device: ID3D12Device5,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList4,
    fence: ID3D12Fence,
    fence_value: u64,
    event: Event,
    ts_heap: ID3D12QueryHeap,
    ts_readback: Buffer,
    /// Per-frame GPU ns of the last `run` / `run_gfx` that asked for them (see `GpuBackend::frame_ns`).
    frame_ns: Vec<f64>,
    /// None = timestamps unavailable.
    ts_freq: Option<u64>,
    zero_chunk: Buffer,
    ident: Ident,
    need: QueueNeed,
    debug: bool,
    info_queue: Option<ID3D12InfoQueue>,
    poisoned: Option<WlError>,
    in_flight: bool,
    /// Opened with `open_present`: `display` may create a window and swapchain.
    present: bool,
}

/// The visible-mode window and its flip-model swapchain. Field order: the swapchain and its buffers are released before
/// the window is destroyed.
pub(crate) struct Display {
    swapchain: IDXGISwapChain3,
    buffers: Vec<ID3D12Resource>,
    /// DXGI_FEATURE_PRESENT_ALLOW_TEARING is supported (the swapchain was created with the flag).
    tearing: bool,
    /// Size of the back buffers (= the frames shown).
    w: u32,
    h: u32,
    window: window::Window,
}

const _: fn() = || {
    fn s<T: Send>() {}
    s::<Dx>();
    s::<Buffer>();
    s::<Kernel>();
    s::<Image>();
    s::<GfxKernel>();
    s::<Accel>();
    s::<Display>();
    fn y<T: Sync>() {}
    y::<Accel>();
};

fn heap_props(t: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: t,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

/// A committed buffer resource of `bytes` bytes in the given heap, with the given flags and initial state.
fn committed_buffer(
    device: &ID3D12Device5,
    bytes: u64,
    heap: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, WlError> {
    if bytes == 0 {
        return Err(internal("buffer: zero bytes"));
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };
    let props = heap_props(heap);
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid device; `props`, `desc` and the out pointer live across the call.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res) }
        .map_err(|e| hr_err("CreateCommittedResource", &e))?;
    res.ok_or_else(|| internal("CreateCommittedResource returned no resource"))
}

fn create_buffer(device: &ID3D12Device5, bytes: u64, kind: BufKind) -> Result<Buffer, WlError> {
    let (heap, flags, state) = match kind {
        BufKind::Device => (D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
        BufKind::Upload => (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ),
        BufKind::Readback => (D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST),
    };
    let res = committed_buffer(device, bytes, heap, flags, state)?;
    // SAFETY: valid buffer resource.
    let va = unsafe { res.GetGPUVirtualAddress() };
    Ok(Buffer { res, va, bytes, kind })
}

/// Reads the NUL-terminated UTF-16 adapter name.
pub(crate) fn adapter_name(d: &DXGI_ADAPTER_DESC1) -> String {
    let n = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
    String::from_utf16_lossy(&d.Description[..n])
}

/// The hardware adapters in Windows high-performance order (IDXGIFactory6::EnumAdapterByGpuPreference), software
/// adapters skipped. This order defines the `device` index of every GPU workload, on both APIs. The factory is created
/// without the debug flag, so the order does not depend on STRESSBENCH_D3D12_DEBUG. Any failure here means "no usable
/// DXGI on this machine" and is Unsupported.
pub(crate) fn hw_adapters() -> Result<Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)>, WlError> {
    let unsupported = |what: &str, e: &windows::core::Error| WlError::new(ErrorKind::Unsupported, format!("{what}: {e}"));
    // SAFETY: plain factory creation.
    let factory: IDXGIFactory6 =
        unsafe { CreateDXGIFactory2(windows::Win32::Graphics::Dxgi::DXGI_CREATE_FACTORY_FLAGS(0)) }
            .map_err(|e| unsupported("CreateDXGIFactory2", &e))?;
    let mut adapters: Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = Vec::new();
    for i in 0.. {
        // SAFETY: valid factory; the index is probed until DXGI_ERROR_NOT_FOUND.
        let a = match unsafe {
            factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
        } {
            Ok(a) => a,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => return Err(unsupported("EnumAdapterByGpuPreference", &e)),
        };
        // SAFETY: valid adapter.
        let d = unsafe { a.GetDesc1() }.map_err(|e| unsupported("IDXGIAdapter1::GetDesc1", &e))?;
        if d.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0 {
            adapters.push((a, d));
        }
    }
    Ok(adapters)
}

/// Local (dedicated) video memory currently used by THIS process on hardware adapter `index` (`hw_adapters` order),
/// from IDXGIAdapter3::QueryVideoMemoryInfo(node 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL).CurrentUsage. WDDM accounts every
/// allocation of the process on that adapter, D3D12 and Vulkan alike.
#[cfg(test)]
pub(crate) fn process_vram_bytes(index: usize) -> Result<u64, WlError> {
    use windows::Win32::Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3};
    let adapters = hw_adapters()?;
    let (adapter, _) = adapters
        .get(index)
        .ok_or_else(|| WlError::new(ErrorKind::Config, format!("no hardware adapter {index}")))?;
    let adapter3 = adapter
        .cast::<IDXGIAdapter3>()
        .map_err(|e| WlError::new(ErrorKind::Unsupported, format!("IDXGIAdapter3: {e}")))?;
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: valid adapter; `info` is a valid out struct that lives across the call.
    unsafe { adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }
        .map_err(|e| WlError::new(ErrorKind::Unsupported, format!("QueryVideoMemoryInfo: {e}")))?;
    Ok(info.CurrentUsage)
}

/// An adapter LUID as 8 bytes: LowPart little-endian, then HighPart little-endian (the form `describe` prints).
fn luid_bytes(l: windows::Win32::Foundation::LUID) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0..4].copy_from_slice(&l.LowPart.to_le_bytes());
    b[4..8].copy_from_slice(&l.HighPart.to_le_bytes());
    b
}

/// LUIDs of `hw_adapters()`, in the same order (index = the `device` param). Vulkan matches its devices against them.
pub(crate) fn hw_adapter_luids() -> Result<Vec<[u8; 8]>, WlError> {
    Ok(hw_adapters()?.iter().map(|(_, d)| luid_bytes(d.AdapterLuid)).collect())
}

/// PCI (domain, bus, device, function) of the adapter with this LUID via the kernel-mode thunk; None on any failure.
fn pci_address(luid: windows::Win32::Foundation::LUID) -> Option<(u32, u32, u32, u32)> {
    let mut open = D3DKMT_OPENADAPTERFROMLUID { AdapterLuid: luid, hAdapter: 0 };
    // SAFETY: `open` is a valid, initialised in/out struct.
    let st = unsafe { D3DKMTOpenAdapterFromLuid(&mut open) };
    if st.0 < 0 {
        return None;
    }
    let mut addr = D3DKMT_ADAPTERADDRESS::default();
    let mut q = D3DKMT_QUERYADAPTERINFO {
        hAdapter: open.hAdapter,
        Type: KMTQAITYPE_ADAPTERADDRESS,
        pPrivateDriverData: (&mut addr as *mut D3DKMT_ADAPTERADDRESS).cast::<c_void>(),
        PrivateDriverDataSize: std::mem::size_of::<D3DKMT_ADAPTERADDRESS>() as u32,
    };
    // SAFETY: `q` points at `addr`, which is exactly PrivateDriverDataSize bytes and outlives the call; the handle
    // came from a successful open.
    let st = unsafe { D3DKMTQueryAdapterInfo(&mut q) };
    let close = D3DKMT_CLOSEADAPTER { hAdapter: open.hAdapter };
    // SAFETY: the handle came from the successful open above and is closed exactly once.
    let _ = unsafe { D3DKMTCloseAdapter(&close) };
    if st.0 < 0 {
        return None;
    }
    Some((0, addr.BusNumber, addr.DeviceNumber, addr.FunctionNumber))
}

/// Creates the D3D12 device on `adapter` (feature level 12_0) and checks the features `need` requires. A GPU fault
/// (device removed / hung / reset) or out-of-memory is returned as such; every other failure is Unsupported: this
/// adapter cannot run the workload (the caller moves on to the next one for `device` = -1).
fn create_checked(adapter: &IDXGIAdapter1, index: u32, need: QueueNeed) -> Result<ID3D12Device5, WlError> {
    let unsupported = |m: String| WlError::new(ErrorKind::Unsupported, m);
    let missing = |what: &str| unsupported(format!("D3D12 adapter {index} lacks {what}"));
    let lacks = |what: &str, e: &windows::core::Error| {
        create_err("CheckFeatureSupport", e, format!("D3D12 adapter {index} lacks {what}"))
    };
    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: valid adapter and out pointer.
    unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut dev) }
        .map_err(|e| create_err("D3D12CreateDevice", &e, format!("D3D12CreateDevice (feature level 12_0): {e}")))?;
    let device5: ID3D12Device5 = dev
        .ok_or_else(|| unsupported("D3D12CreateDevice returned no device".into()))?
        .cast()
        .map_err(|e| create_err("ID3D12Device5", &e, format!("ID3D12Device5 unavailable: {e}")))?;

    let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    match check_feature(&device5, D3D12_FEATURE_SHADER_MODEL, &mut sm) {
        Err(e) => return Err(lacks("shader model 6.6", &e)),
        Ok(()) if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 => return Err(missing("shader model 6.6")),
        Ok(()) => {}
    }
    if need.rays() {
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        match check_feature(&device5, D3D12_FEATURE_D3D12_OPTIONS5, &mut o5) {
            Err(e) => return Err(lacks("DXR tier 1.1 (inline ray queries)", &e)),
            Ok(()) if o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 => {
                return Err(missing("DXR tier 1.1 (inline ray queries)"));
            }
            Ok(()) => {}
        }
    }
    if need.graphics() {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        match check_feature(&device5, D3D12_FEATURE_D3D12_OPTIONS, &mut o) {
            Err(e) => return Err(lacks("output-merger logic ops", &e)),
            Ok(()) if !o.OutputMergerLogicOp.as_bool() => return Err(missing("output-merger logic ops")),
            Ok(()) => {}
        }
    }
    Ok(device5)
}

fn check_feature<T>(device: &ID3D12Device5, feature: D3D12_FEATURE, data: &mut T) -> windows::core::Result<()> {
    // SAFETY: `data` is a valid, exclusively borrowed feature struct of exactly the size passed.
    unsafe { device.CheckFeatureSupport(feature, (data as *mut T).cast::<c_void>(), std::mem::size_of::<T>() as u32) }
}

/// Recording-local transition tracker plus the command-list helpers shared by `run` and `transfer`.
struct Rec {
    list: ID3D12GraphicsCommandList4,
    zero_chunk: ID3D12Resource,
    states: HashMap<u64, D3D12_RESOURCE_STATES>,
    pending: Vec<D3D12_RESOURCE_BARRIER>,
    passes: u32,
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }),
        },
    }
}

impl Rec {
    fn new(dx: &Dx) -> Rec {
        Rec {
            list: dx.list.clone(),
            zero_chunk: dx.zero_chunk.res.clone(),
            states: HashMap::new(),
            pending: Vec::new(),
            passes: 0,
        }
    }

    /// Queues a transition of a Device buffer to `state` (no-op if already there or not a Device buffer).
    fn need(&mut self, b: &Buffer, state: D3D12_RESOURCE_STATES) {
        if b.kind != BufKind::Device {
            return;
        }
        let cur = self.states.get(&b.va).copied().unwrap_or(D3D12_RESOURCE_STATE_COMMON);
        if cur == state {
            return;
        }
        self.states.insert(b.va, state);
        self.pending.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(b.res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: cur,
                    StateAfter: state,
                }),
            },
        });
    }

    /// Queues an explicit transition of an image (not tracked in `states`; see the module doc invariant).
    fn image_to(&mut self, img: &Image, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
        self.transition(&img.res, before, after);
    }

    /// Queues an explicit transition of any resource (images, swapchain back buffers); not tracked in `states`.
    fn transition(&mut self, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
        self.pending.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
    }

    /// Emits the queued barriers.
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        // SAFETY: the barrier structs are fully initialised and their resources are alive (cloned into them).
        unsafe { self.list.ResourceBarrier(&self.pending) };
        for b in self.pending.drain(..) {
            if b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                // SAFETY: Type says the Transition member is the active one; each ManuallyDrop is taken exactly
                // once, releasing the COM reference cloned in `need`.
                unsafe {
                    let t = ManuallyDrop::into_inner(b.Anonymous.Transition);
                    drop(ManuallyDrop::into_inner(t.pResource));
                }
            }
        }
    }

    /// Queues a global UAV barrier (carried by the next `flush`).
    fn queue_uav(&mut self) {
        self.pending.push(uav_barrier());
    }

    fn zero(&mut self, bufs: &[&Buffer]) {
        for b in bufs {
            self.need(b, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        self.flush();
        for b in bufs {
            let mut off = 0u64;
            while off < b.bytes {
                let n = ZERO_CHUNK.min(b.bytes - off);
                // SAFETY: dst is a Device buffer in COPY_DEST (transitioned above), src the zero chunk (GENERIC_READ)
                // of ZERO_CHUNK bytes; off + n <= dst size and n <= chunk size.
                unsafe { self.list.CopyBufferRegion(&b.res, off, &self.zero_chunk, 0, n) };
                off += n;
            }
        }
    }

    fn copies(&mut self, copies: &[BufCopy<'_, Dx>]) {
        for c in copies {
            // Per copy: transition, flush, record. A buffer written by one copy and read by the next goes
            // DEST -> SOURCE in between, which orders the write before the read.
            self.need(c.src, D3D12_RESOURCE_STATE_COPY_SOURCE);
            self.need(c.dst, D3D12_RESOURCE_STATE_COPY_DEST);
            self.flush();
            let n = c.src.bytes.min(c.dst.bytes);
            // SAFETY: both resources are alive and were transitioned (and flushed) just above to COPY_SOURCE/
            // GENERIC_READ and COPY_DEST; n <= both sizes; src != dst (validated).
            unsafe { self.list.CopyBufferRegion(&c.dst.res, 0, &c.src.res, 0, n) };
        }
    }

    /// Records one Pass. `ts` = query heap: timestamp slot 0 is written before the first Dispatch and slot 1 after the
    /// last one, or, when `p.frame_times`, slot d + 1 after every Dispatch d (and no slot-1 write after the loop).
    fn pass(&mut self, p: &Pass<'_, Dx>, ts: Option<&ID3D12QueryHeap>) {
        let k = p.kernel;
        for (i, b) in p.buffers.iter().enumerate() {
            let st = match k.bindings[i] {
                Bind::Read => D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                Bind::ReadWrite => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            };
            self.need(b, st);
        }
        if self.passes > 0 {
            self.queue_uav();
        }
        self.passes += 1;
        self.flush();
        // SAFETY: the list is recording; the root signature / PSO belong to this device; the root layout built in
        // `kernel` is [constants if push_bytes > 0][one root descriptor per binding]; every VA is of a live buffer
        // whose state was transitioned above; `words` holds push_bytes/4 <= 32 values. An rt kernel's TLAS root SRV
        // (the parameter after the bindings) points at a TLAS that is in RAYTRACING_ACCELERATION_STRUCTURE for its whole
        // life and outlives the submit through the Kernel's Arc<Accel>.
        unsafe {
            self.list.SetComputeRootSignature(&k.root);
            self.list.SetPipelineState(&k.pso);
            if k.push_bytes > 0 {
                let words = push_words(p.push);
                self.list.SetComputeRoot32BitConstants(0, k.push_bytes / 4, words.as_ptr().cast::<c_void>(), 0);
            }
            for (i, b) in p.buffers.iter().enumerate() {
                let param = k.first_binding_param + i as u32;
                match k.bindings[i] {
                    Bind::Read => self.list.SetComputeRootShaderResourceView(param, b.va),
                    Bind::ReadWrite => self.list.SetComputeRootUnorderedAccessView(param, b.va),
                }
            }
            if let Some(a) = &k.accel {
                self.list.SetComputeRootShaderResourceView(k.first_binding_param + k.bindings.len() as u32, a.tlas_va);
            }
            if let Some(h) = ts {
                self.list.EndQuery(h, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
        }
        for d in 0..p.dispatches {
            if d > 0 {
                // SAFETY: global UAV barrier; carries no resource.
                unsafe { self.list.ResourceBarrier(&[uav_barrier()]) };
            }
            // SAFETY: the list is recording with a compute root signature and PSO bound; groups_x was validated.
            unsafe { self.list.Dispatch(p.groups_x, 1, 1) };
            if let (Some(h), true) = (ts, p.frame_times) {
                // SAFETY: valid query heap with MAX_TIMED_FRAMES + 1 timestamp slots; d < dispatches <=
                // MAX_TIMED_FRAMES (run's check_frame_times), so slot d + 1 is in range.
                unsafe { self.list.EndQuery(h, D3D12_QUERY_TYPE_TIMESTAMP, d + 1) };
            }
        }
        if let (Some(h), false) = (ts, p.frame_times) {
            // SAFETY: valid query heap with MAX_TIMED_FRAMES + 1 (>= 2) timestamp slots.
            unsafe { self.list.EndQuery(h, D3D12_QUERY_TYPE_TIMESTAMP, 1) };
        }
    }
}

/// Push-constant bytes as little-endian root-constant words (at most 32; shorter input leaves the tail zero).
fn push_words(push: &[u8]) -> [u32; 32] {
    let mut words = [0u32; 32];
    for (w, c) in words.iter_mut().zip(push.as_chunks::<4>().0) {
        *w = u32::from_le_bytes(*c);
    }
    words
}

/// Records a whole-texture copy of a Color image (subresource 0, in COPY_SOURCE) into `dst` (in COPY_DEST) at offset 0
/// with the image's 256-B-aligned row pitch.
fn copy_image_to_buffer(list: &ID3D12GraphicsCommandList4, img: &Image, dst: &ID3D12Resource) {
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(dst.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
                    Width: img.w,
                    Height: img.h,
                    Depth: 1,
                    RowPitch: img.row_pitch,
                },
            },
        },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(img.res.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    // SAFETY: both locations live on the stack across the call; the source texture is in COPY_SOURCE and the
    // destination buffer in COPY_DEST (the caller flushed those barriers) and holds row_pitch * h bytes from offset 0.
    unsafe { list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
    // Release the references cloned into the locations (each taken exactly once; the locations are not used again).
    drop(ManuallyDrop::into_inner(dst_loc.pResource));
    drop(ManuallyDrop::into_inner(src_loc.pResource));
}

/// Records a whole-texture copy (subresource 0, `w` x `h`) of the Color image `src` (in COPY_SOURCE, TYPELESS) into the
/// swapchain back buffer `dst` (in COPY_DEST, UNORM: the same format group).
fn copy_image_to_backbuffer(list: &ID3D12GraphicsCommandList4, src: &Image, dst: &ID3D12Resource) {
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(dst.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(src.res.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    // SAFETY: both locations live on the stack across the call; the source texture is in COPY_SOURCE and the back
    // buffer in COPY_DEST (the caller flushed those barriers) and both are `src.w` x `src.h` (validated by `present`).
    unsafe { list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
    // Release the references cloned into the locations (each taken exactly once; the locations are not used again).
    drop(ManuallyDrop::into_inner(dst_loc.pResource));
    drop(ManuallyDrop::into_inner(src_loc.pResource));
}

/// Records a copy of a `w` x `h` image of RGBA8 words (rows `pitch_bytes` apart, from offset 0 of `src`, in
/// COPY_SOURCE) into the swapchain back buffer `dst` (in COPY_DEST, UNORM).
fn copy_buffer_to_backbuffer(
    list: &ID3D12GraphicsCommandList4,
    src: &ID3D12Resource,
    pitch_bytes: u32,
    w: u32,
    h: u32,
    dst: &ID3D12Resource,
) {
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(dst.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(src.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: w,
                    Height: h,
                    Depth: 1,
                    RowPitch: pitch_bytes,
                },
            },
        },
    };
    // SAFETY: both locations live on the stack across the call; the source buffer is in COPY_SOURCE and the back
    // buffer in COPY_DEST (the caller flushed those barriers); `present` validated that the buffer holds
    // pitch_bytes * h bytes, that pitch_bytes is a multiple of 256 and >= w * 4, and that the back buffer is w x h.
    unsafe { list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
    // Release the references cloned into the locations (each taken exactly once; the locations are not used again).
    drop(ManuallyDrop::into_inner(dst_loc.pResource));
    drop(ManuallyDrop::into_inner(src_loc.pResource));
}

/// Binds the graphics pipeline of `k` and sets viewport, scissor, the UINT render target + depth view and the full push
/// block (`words`, push_bytes / 4 of them).
///
/// # Safety
/// `l` must be a command list in the recording state; `k`, `color` and `depth` belong to its device, `k` was built for
/// the images' extent, the images are in RENDER_TARGET / DEPTH_WRITE (flushed), and `words` holds the kernel's
/// push_bytes / 4 (<= 32) values.
unsafe fn set_draw_state(l: &ID3D12GraphicsCommandList4, k: &GfxKernel, color: &Image, depth: &Image, words: &[u32; 32]) {
    let (w, h) = (k.w, k.h);
    let viewport = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: w as f32, Height: h as f32, MinDepth: 0.0, MaxDepth: 1.0 };
    let scissor = RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
    // SAFETY: per the contract the list is recording and everything bound belongs to its device; the UINT RTV (cpu[1])
    // matches the pipeline's RTV format and the depth DSV its DSV format; the root layout is one root-constants
    // parameter of push_bytes / 4 values followed by `k.srv_vas.len()` root SRVs, whose addresses are of buffers and
    // a TLAS that the kernel keeps alive and that are in COMMON (promoted to a read state by this use) at the start
    // of the recording.
    unsafe {
        l.SetPipelineState(&k.pso);
        l.SetGraphicsRootSignature(&k.root);
        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l.RSSetViewports(&[viewport]);
        l.RSSetScissorRects(&[scissor]);
        l.OMSetRenderTargets(1, Some(&color.cpu[1] as *const _), false, Some(&depth.cpu[0] as *const _));
        l.SetGraphicsRoot32BitConstants(0, k.push_bytes / 4, words.as_ptr().cast::<c_void>(), 0);
        for (i, va) in k.srv_vas.iter().enumerate() {
            l.SetGraphicsRootShaderResourceView(1 + i as u32, *va);
        }
    }
}

impl Dx {
    fn check(&self) -> Result<(), WlError> {
        match &self.poisoned {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    fn poison(&mut self, e: WlError) -> WlError {
        self.poisoned = Some(e.clone());
        e
    }

    /// Poisons on a HardwareFault, passes everything else through.
    fn fail(&mut self, e: WlError) -> WlError {
        if e.kind == ErrorKind::HardwareFault { self.poison(e) } else { e }
    }

    /// Debug layer: takes the stored ERROR/CORRUPTION messages (and clears the queue). Empty without the layer.
    fn drain_errors(&self) -> Vec<String> {
        let mut out = Vec::new();
        let Some(q) = &self.info_queue else { return out };
        // SAFETY: valid info queue; every GetMessage call is given a buffer of the size the previous call reported,
        // aligned for D3D12_MESSAGE (u64 backing), and the description pointer is only read inside that buffer's
        // lifetime.
        unsafe {
            for i in 0..q.GetNumStoredMessages() {
                let mut len = 0usize;
                if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if q.GetMessage(i, Some(msg), &mut len).is_err() {
                    continue;
                }
                let m = &*msg;
                if m.Severity == D3D12_MESSAGE_SEVERITY_ERROR || m.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION {
                    let d = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    out.push(String::from_utf8_lossy(d).trim_end_matches('\0').to_string());
                }
            }
            q.ClearStoredMessages();
        }
        out
    }

    fn debug_suffix(&self) -> String {
        let m = self.drain_errors();
        if m.is_empty() { String::new() } else { format!(" [D3D12 debug layer: {}]", m.join(" | ")) }
    }

    /// Appends the debug-layer messages (if any) to an error.
    fn with_debug(&self, e: WlError) -> WlError {
        let s = self.debug_suffix();
        if s.is_empty() { e } else { WlError::new(e.kind, format!("{}{s}", e.message)) }
    }

    /// Serializes (v1.0) and creates a root signature.
    fn root_signature(
        &self,
        params: &[D3D12_ROOT_PARAMETER],
        flags: D3D12_ROOT_SIGNATURE_FLAGS,
    ) -> Result<ID3D12RootSignature, WlError> {
        let rs = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: flags,
        };
        let mut blob: Option<ID3DBlob> = None;
        let mut err_blob: Option<ID3DBlob> = None;
        // SAFETY: `rs` points at `params`, which outlives the call; out pointers are valid.
        let ser = unsafe {
            D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, Some(&mut err_blob as *mut _))
        };
        if let Err(e) = ser {
            let text = err_blob
                .as_ref()
                // SAFETY: the blob owns GetBufferSize() bytes at GetBufferPointer() for its lifetime.
                .map(|b| unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).to_string() })
                .unwrap_or_default();
            return Err(internal(format!("D3D12SerializeRootSignature: {e} {text}")));
        }
        let blob = blob.ok_or_else(|| internal("D3D12SerializeRootSignature returned no blob"))?;
        // SAFETY: the blob owns GetBufferSize() bytes at GetBufferPointer() for its lifetime.
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
        // SAFETY: valid device; `bytes` is a serialized root signature.
        unsafe { self.device.CreateRootSignature(0, bytes) }
            .map_err(|e| self.with_debug(hr_err("CreateRootSignature", &e)))
    }

    /// Pass-level validation of a graphics job; never poisons.
    fn validate_gfx(&self, job: &GfxJob<'_, Dx>) -> Result<(), WlError> {
        if !self.need.graphics() {
            return Err(internal("run_gfx requires a Dx opened with QueueNeed::Graphics"));
        }
        let p = &job.stress;
        if p.color.kind != ImageKind::Color || p.depth.kind != ImageKind::Depth {
            return Err(internal("gfx pass needs a Color image and a Depth image"));
        }
        let (w, h) = (p.kernel.w, p.kernel.h);
        if (p.color.w, p.color.h) != (w, h) || (p.depth.w, p.depth.h) != (w, h) {
            return Err(internal("gfx pass images must match the kernel's width and height"));
        }
        if p.push.len() != p.kernel.push_bytes as usize {
            return Err(internal(format!("push is {} bytes, kernel expects {}", p.push.len(), p.kernel.push_bytes)));
        }
        if p.frames == 0 || p.vertex_count == 0 || p.instance_count == 0 {
            return Err(internal("gfx pass with zero frames, vertices or instances"));
        }
        if job.readback.kind != BufKind::Device || job.readback.bytes < u64::from(w) * u64::from(h) * 4 {
            return Err(internal("gfx readback must be a Device buffer of at least width*height*4 bytes"));
        }
        backend::check_frame_times(p.frame_times, p.frames)?;
        if let Some(c) = &job.check {
            self.validate_pass(c)?;
        }
        Self::validate_transfers(job.zero, &[])?;
        Self::validate_transfers(&[], job.copies_out)?;
        Ok(())
    }

    fn validate_pass(&self, p: &Pass<'_, Dx>) -> Result<(), WlError> {
        if p.push.len() != p.kernel.push_bytes as usize {
            return Err(internal(format!("push is {} bytes, kernel expects {}", p.push.len(), p.kernel.push_bytes)));
        }
        if p.dispatches == 0 || p.groups_x == 0 {
            return Err(internal("pass with zero dispatches or zero groups"));
        }
        if p.groups_x > MAX_GROUPS_X {
            return Err(internal(format!("{} groups exceeds the D3D12 limit of {MAX_GROUPS_X}", p.groups_x)));
        }
        if p.buffers.len() != p.kernel.bindings.len() {
            return Err(internal(format!(
                "{} buffers bound to a kernel with {} bindings",
                p.buffers.len(),
                p.kernel.bindings.len()
            )));
        }
        let max = u64::from(self.caps().max_storage_buffer_range);
        for b in p.buffers {
            if b.kind != BufKind::Device {
                return Err(internal("storage bindings must be Device buffers"));
            }
            if b.bytes > max {
                return Err(internal(format!("bound buffer of {} bytes exceeds the storage buffer range ({max})", b.bytes)));
            }
        }
        for (i, a) in p.buffers.iter().enumerate() {
            for (j, b) in p.buffers.iter().enumerate().skip(i + 1) {
                if a.va == b.va && p.kernel.bindings[i] != p.kernel.bindings[j] {
                    return Err(internal("a pass binds the same buffer as both Read and ReadWrite"));
                }
            }
        }
        Ok(())
    }

    fn validate_transfers(zero: &[&Buffer], copies: &[BufCopy<'_, Dx>]) -> Result<(), WlError> {
        if zero.iter().any(|b| b.kind != BufKind::Device) {
            return Err(internal("zero targets must be Device buffers"));
        }
        for c in copies {
            if c.src.kind == BufKind::Readback || c.dst.kind == BufKind::Upload || std::ptr::eq(c.src, c.dst) {
                return Err(internal("invalid buffer copy (Readback source, Upload destination, or src == dst)"));
            }
        }
        Ok(())
    }

    fn begin(&mut self) -> Result<Rec, WlError> {
        // SAFETY: the previous submit has completed (every submit waits on its fence; a poisoned Dx never gets here),
        // so the allocator and list are idle.
        let r = unsafe { self.alloc.Reset().and_then(|()| self.list.Reset(&self.alloc, None::<&ID3D12PipelineState>)) };
        r.map_err(|e| {
            let e = hr_err("command list reset", &e);
            self.fail(e)
        })?;
        Ok(Rec::new(self))
    }

    /// Closes the list, submits, waits for the fence (bounded by `timeout`), checks for device removal and (debug
    /// layer) validation errors. Any failure after ExecuteCommandLists poisons (the submit may still be running, so
    /// nothing it uses may be reused); a Close failure and debug-layer errors after a completed wait do not.
    fn submit_wait(&mut self, timeout: Duration) -> Result<(), WlError> {
        // SAFETY: the list is in the recording state.
        unsafe { self.list.Close() }.map_err(|e| {
            let e = hr_err("ID3D12GraphicsCommandList::Close", &e);
            self.fail(e)
        })?;
        let lists = match self.list.cast::<ID3D12CommandList>() {
            Ok(l) => [Some(l)],
            Err(e) => return Err(internal(format!("cast to ID3D12CommandList: {e}"))),
        };
        // SAFETY: the list is closed; queue and list belong to this device.
        unsafe { self.queue.ExecuteCommandLists(&lists) };
        self.in_flight = true;
        self.fence_value += 1;
        let value = self.fence_value;
        // SAFETY: valid queue and fence.
        unsafe { self.queue.Signal(&self.fence, value) }.map_err(|e| {
            let e = hr_err("ID3D12CommandQueue::Signal", &e);
            self.poison(e)
        })?;
        self.wait_fence(value, timeout)?;
        self.in_flight = false;
        // SAFETY: valid device.
        if let Err(e) = unsafe { self.device.GetDeviceRemovedReason() } {
            let e = WlError::new(ErrorKind::HardwareFault, format!("D3D12 device removed: {e}"));
            return Err(self.poison(e));
        }
        if self.debug {
            let m = self.drain_errors();
            if !m.is_empty() {
                return Err(internal(format!("D3D12 debug layer errors: {}", m.join(" | "))));
            }
        }
        Ok(())
    }

    /// Compute kernel (root constants + one root descriptor per binding, + the TLAS root SRV when `accel` is set).
    fn build_kernel(&self, code: &Shader, push_bytes: u32, accel: Option<Arc<Accel>>) -> Result<Kernel, WlError> {
        backend::check_dxil(code.dxil)?;
        let n = code.bindings.len();
        if n == 0 || n > MAX_BINDINGS {
            return Err(internal(format!("kernel: {n} bindings, must be 1..={MAX_BINDINGS}")));
        }
        if !push_bytes.is_multiple_of(4) || push_bytes > 128 {
            return Err(internal(format!("kernel: push_bytes {push_bytes} must be a multiple of 4 and <= 128")));
        }
        let with = |e: WlError| {
            let s = self.debug_suffix();
            if s.is_empty() { e } else { WlError::new(e.kind, format!("{}{s}", e.message)) }
        };
        let mut params: Vec<D3D12_ROOT_PARAMETER> = Vec::new();
        if push_bytes > 0 {
            params.push(D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: push_bytes / 4 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        for (i, b) in code.bindings.iter().enumerate() {
            params.push(D3D12_ROOT_PARAMETER {
                ParameterType: match b {
                    Bind::Read => D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Bind::ReadWrite => D3D12_ROOT_PARAMETER_TYPE_UAV,
                },
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: i as u32, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        if accel.is_some() {
            // The TLAS: one root SRV right after the bindings, register t<n>.
            params.push(D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: n as u32, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        let root = self.root_signature(&params, D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.dxil.as_ptr().cast::<c_void>(), BytecodeLength: code.dxil.len() },
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        // SAFETY: valid device; `desc` and the DXIL bytes (static) live across the call.
        let pso = unsafe { self.device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        let pso = pso.map_err(|e| with(hr_err("CreateComputePipelineState", &e)))?;
        Ok(Kernel {
            root,
            pso,
            bindings: code.bindings.to_vec(),
            push_bytes,
            first_binding_param: u32::from(push_bytes > 0),
            accel,
        })
    }

    fn wait_fence(&mut self, value: u64, timeout: Duration) -> Result<(), WlError> {
        // SAFETY: valid fence.
        if unsafe { self.fence.GetCompletedValue() } >= value {
            return Ok(());
        }
        // SAFETY: valid fence and an event handle owned by `self`; the event outlives the wait.
        unsafe { self.fence.SetEventOnCompletion(value, self.event.0) }.map_err(|e| {
            let e = hr_err("SetEventOnCompletion", &e);
            self.poison(e)
        })?;
        let ms = u32::try_from(timeout.as_millis().min(u128::from(u32::MAX - 1))).unwrap_or(u32::MAX - 1);
        // SAFETY: valid event handle owned by `self`.
        let w = unsafe { WaitForSingleObject(self.event.0, ms) };
        if w == WAIT_OBJECT_0 {
            Ok(())
        } else if w == WAIT_TIMEOUT {
            let e = WlError::new(
                ErrorKind::HardwareFault,
                format!("GPU hang: submit did not finish within {timeout:?}"),
            );
            Err(self.poison(e))
        } else {
            let detail = if w == WAIT_FAILED {
                // SAFETY: trivial thread-local query.
                unsafe { GetLastError().to_hresult().message() }.to_string()
            } else {
                format!("wait result {}", w.0)
            };
            let e = WlError::new(ErrorKind::HardwareFault, format!("WaitForSingleObject failed: {detail}"));
            Err(self.poison(e))
        }
    }

    /// GPU nanoseconds between the first and the `n`-th resolved timestamp of the finished submit. With `per_frame` the
    /// `n` consecutive deltas also go to `frame_ns`, unless a timestamp went backwards.
    fn read_timestamps(&mut self, n: u32, per_frame: bool) -> Result<Option<f64>, WlError> {
        let Some(freq) = self.ts_freq else { return Ok(None) };
        let n = n as usize;
        let mut ts = vec![0u64; n + 1];
        let bytes = (n + 1) * 8;
        let range = D3D12_RANGE { Begin: 0, End: bytes };
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: the readback buffer is (MAX_TIMED_FRAMES + 1) * 8 bytes with n <= MAX_TIMED_FRAMES, and the finished
        // submit resolved n + 1 u64s into it; the mapping is read inside [0, (n + 1) * 8) into `ts`, which holds
        // exactly that many bytes, and unmapped with an empty written range.
        unsafe {
            self.ts_readback.res.Map(0, Some(&range as *const D3D12_RANGE), Some(&mut p as *mut *mut c_void)).map_err(|e| {
                let e = hr_err("Map(timestamps)", &e);
                self.fail(e)
            })?;
            if p.is_null() {
                return Err(internal("Map(timestamps) returned null"));
            }
            std::ptr::copy_nonoverlapping(p.cast::<u8>(), ts.as_mut_ptr().cast::<u8>(), bytes);
            self.ts_readback.res.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 } as *const D3D12_RANGE));
        }
        if ts[n] < ts[0] {
            return Ok(None);
        }
        if per_frame && ts.windows(2).all(|w| w[1] >= w[0]) {
            self.frame_ns = ts.windows(2).map(|w| (w[1] - w[0]) as f64 * 1e9 / freq as f64).collect();
        }
        Ok(Some((ts[n] - ts[0]) as f64 * 1e9 / freq as f64))
    }
}

impl Dx {
    /// The argument checks `gfx_kernel` and `gfx_kernel_bound` share.
    fn check_gfx_args(&self, push_bytes: u32, w: u32, h: u32) -> Result<(), WlError> {
        if push_bytes == 0 || !push_bytes.is_multiple_of(4) || push_bytes > 128 {
            return Err(internal(format!("gfx_kernel: push_bytes {push_bytes} must be a multiple of 4 in 4..=128")));
        }
        if w == 0 || h == 0 {
            return Err(internal("gfx_kernel: zero width or height"));
        }
        Ok(())
    }

    /// Like `GpuBackend::gfx_kernel`, plus root SRVs visible to every stage: `buffers[i]` -> SRV t<i> space0 (root
    /// descriptor, untyped or structured buffer), then the TLAS of `accel` -> SRV t<buffers.len()>. Root parameter 0
    /// stays the constants. The kernel keeps the buffer resources and the accel alive.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gfx_kernel_bound(
        &self,
        vs: &Shader,
        ps: &Shader,
        push_bytes: u32,
        w: u32,
        h: u32,
        xor: bool,
        buffers: &[&Buffer],
        accel: Option<Arc<Accel>>,
    ) -> Result<GfxKernel, WlError> {
        self.check()?;
        if !self.need.graphics() {
            return Err(internal("gfx_kernel requires a Dx opened with QueueNeed::Graphics"));
        }
        self.check_gfx_args(push_bytes, w, h)?;
        backend::check_dxil(vs.dxil)?;
        backend::check_dxil(ps.dxil)?;
        if buffers.len() > MAX_GFX_BUFFERS {
            return Err(internal(format!(
                "gfx_kernel_bound: {} buffers exceed the limit of {MAX_GFX_BUFFERS}",
                buffers.len()
            )));
        }
        let want = vec![Bind::Read; buffers.len()];
        if vs.bindings != want.as_slice() || ps.bindings != want.as_slice() {
            return Err(internal("gfx_kernel_bound: both shaders must declare one Read binding per buffer"));
        }
        let max = u64::from(self.caps().max_storage_buffer_range);
        for b in buffers {
            if b.kind != BufKind::Device {
                return Err(internal("gfx_kernel_bound: bound buffers must be Device buffers"));
            }
            if b.bytes > max {
                return Err(internal(format!(
                    "gfx_kernel_bound: bound buffer of {} bytes exceeds the storage buffer range ({max})",
                    b.bytes
                )));
            }
        }
        if accel.is_some() && !self.need.rays() {
            return Err(internal("gfx_kernel_bound: an acceleration structure requires a Dx opened with ray queries"));
        }
        self.build_gfx_kernel(vs, ps, push_bytes, w, h, xor, buffers, accel)
    }

    /// Builds the graphics pipeline: root parameter 0 = the push constants, then one root SRV per buffer and one for
    /// the TLAS. The arguments are validated by the callers.
    #[allow(clippy::too_many_arguments)]
    fn build_gfx_kernel(
        &self,
        vs: &Shader,
        ps: &Shader,
        push_bytes: u32,
        w: u32,
        h: u32,
        xor: bool,
        buffers: &[&Buffer],
        accel: Option<Arc<Accel>>,
    ) -> Result<GfxKernel, WlError> {
        let mut params = vec![D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: push_bytes / 4 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }];
        let mut srv_vas: Vec<u64> = buffers.iter().map(|b| b.va).collect();
        if let Some(a) = &accel {
            srv_vas.push(a.tlas_va);
        }
        for i in 0..srv_vas.len() {
            params.push(D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: i as u32, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
        let root = self.root_signature(
            &params,
            D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
                | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
                | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS,
        )?;
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.dxil.as_ptr().cast::<c_void>(),
                BytecodeLength: vs.dxil.len(),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps.dxil.as_ptr().cast::<c_void>(),
                BytecodeLength: ps.dxil.len(),
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                FrontCounterClockwise: BOOL::from(true),
                DepthBias: 0,
                DepthBiasClamp: 0.0,
                SlopeScaledDepthBias: 0.0,
                DepthClipEnable: BOOL::from(true),
                MultisampleEnable: BOOL::from(false),
                AntialiasedLineEnable: BOOL::from(false),
                ForcedSampleCount: 0,
                ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
            },
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: BOOL::from(true),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilEnable: BOOL::from(false),
                StencilReadMask: 0xFF,
                StencilWriteMask: 0xFF,
                FrontFace: keep,
                BackFace: keep,
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            DSVFormat: DXGI_FORMAT_D32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            NodeMask: 0,
            ..Default::default()
        };
        // The XOR logic op makes the final image the XOR accumulation of every fragment of every frame, so an error in
        // any frame changes the verified image. It needs an integer render target (R8G8B8A8_UINT). Without `xor` (the
        // visible-mode display frame) the logic op is off and the fragments are written as they are.
        desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: BOOL::from(false),
            LogicOpEnable: BOOL::from(xor),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: if xor { D3D12_LOGIC_OP_XOR } else { D3D12_LOGIC_OP_NOOP },
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UINT;
        // SAFETY: valid device; `desc` and the DXIL bytes (static) live across the call; every enum field is set.
        let pso = unsafe { self.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc) };
        drop(ManuallyDrop::into_inner(std::mem::take(&mut desc.pRootSignature)));
        let pso = pso.map_err(|e| self.with_debug(hr_err("CreateGraphicsPipelineState", &e)))?;
        let bound = buffers.iter().map(|b| b.res.clone()).collect();
        Ok(GfxKernel { root, pso, push_bytes, w, h, srv_vas, _bound: bound, _accel: accel })
    }
}

impl Dx {
    /// Whether the D3D12 debug layer is loaded for this device (STRESSBENCH_D3D12_DEBUG=1 and the layer is installed).
    #[cfg(test)]
    pub(crate) fn debug_layer_active(&self) -> bool {
        self.info_queue.is_some()
    }

    /// Budget and CurrentUsage of DXGI_MEMORY_SEGMENT_GROUP_LOCAL (node 0) plus DedicatedVideoMemory of this Dx's
    /// adapter (found again through `hw_adapters()` by the LUID in `ident`). None on any failure.
    pub(crate) fn vram_info(&self) -> Option<backend::VramInfo> {
        use windows::Win32::Graphics::Dxgi::{
            DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3,
        };
        let adapters = hw_adapters().ok()?;
        let (adapter, desc) = adapters.iter().find(|(_, d)| luid_bytes(d.AdapterLuid) == self.ident.luid)?;
        let adapter3 = adapter.cast::<IDXGIAdapter3>().ok()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: valid adapter; `info` is a valid out struct that lives across the call.
        unsafe { adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.ok()?;
        Some(backend::VramInfo {
            budget_bytes: info.Budget,
            usage_bytes: info.CurrentUsage,
            dedicated_bytes: desc.DedicatedVideoMemory as u64,
        })
    }

    /// GetRaytracingAccelerationStructurePrebuildInfo for a BLAS of one indexed triangle geometry (R32_UINT indices,
    /// R32G32B32_FLOAT vertices, stride 12, OPAQUE) and a TLAS of `instances`, with the same build flags and rounding
    /// as `build_accel`. Allocates nothing on the GPU heap that outlives the call.
    pub(crate) fn accel_sizes(
        &self,
        vertex_count: u32,
        index_count: u32,
        instances: u32,
    ) -> Result<backend::AccelSizes, WlError> {
        self.check()?;
        if !self.need.rays() {
            return Err(internal("accel_sizes requires a Dx opened with QueueNeed::RayQuery"));
        }
        let cfg = |m: String| WlError::new(ErrorKind::Config, m);
        if vertex_count == 0 || index_count == 0 || !index_count.is_multiple_of(3) || instances == 0 {
            return Err(internal("accel_sizes: empty mesh or no instances"));
        }
        if u64::from(index_count / 3) > MAX_BLAS_PRIMITIVES {
            return Err(cfg(format!(
                "{} triangles per object exceed the D3D12 limit ({MAX_BLAS_PRIMITIVES})",
                index_count / 3
            )));
        }
        if u64::from(instances) > MAX_TLAS_INSTANCES {
            return Err(cfg(format!("{instances} instances exceed the D3D12 limit ({MAX_TLAS_INSTANCES})")));
        }
        // The prebuild call does not read the inputs but wants non-null addresses: one small upload buffer serves as
        // index, vertex and instance "data" and is dropped before returning.
        let dummy = create_buffer(&self.device, 4096, BufKind::Upload).map_err(|e| self.with_debug(e))?;
        let geom = blas_geometry(index_count, vertex_count, dummy.va, dummy.va);
        let blas_in = blas_inputs(&geom);
        let tlas_in = tlas_inputs(instances, dummy.va);
        let mut blas = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        let mut tlas = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid device (DXR tier 1.1 checked at open); the inputs point at `geom` (alive) and at the address of
        // `dummy` (alive); the call only reads sizes and counts; the out structs are valid.
        unsafe {
            self.device.GetRaytracingAccelerationStructurePrebuildInfo(&blas_in, &mut blas);
            self.device.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_in, &mut tlas);
        }
        drop(dummy);
        if blas.ResultDataMaxSizeInBytes == 0 || tlas.ResultDataMaxSizeInBytes == 0 {
            return Err(internal("acceleration-structure prebuild reported zero result size"));
        }
        Ok(backend::AccelSizes {
            blas_bytes: blas.ResultDataMaxSizeInBytes.next_multiple_of(AS_ALIGN),
            tlas_bytes: tlas.ResultDataMaxSizeInBytes.next_multiple_of(AS_ALIGN),
            scratch_bytes: blas
                .ScratchDataSizeInBytes
                .max(tlas.ScratchDataSizeInBytes)
                .max(1)
                .next_multiple_of(AS_ALIGN),
        })
    }
}

impl GpuBackend for Dx {
    type Buffer = Buffer;
    type Kernel = Kernel;
    type Image = Image;
    type GfxKernel = GfxKernel;
    type Accel = Accel;
    type Display = Display;

    const API_NAME: &'static str = "Direct3D 12";

    fn open_present(device: Option<u32>, need: QueueNeed) -> Result<Dx, WlError> {
        // The queue is DIRECT for every `need`, so every Dx can present once a window exists.
        let mut dx = Dx::open_with(device, need)?;
        dx.present = true;
        Ok(dx)
    }

    fn open_with(device: Option<u32>, need: QueueNeed) -> Result<Dx, WlError> {
        let mut debug = false;
        if std::env::var("STRESSBENCH_D3D12_DEBUG").as_deref() == Ok("1") {
            let mut dbg: Option<ID3D12Debug> = None;
            // SAFETY: valid out pointer; failure (no Graphics Tools) is ignored.
            if unsafe { D3D12GetDebugInterface(&mut dbg) }.is_ok()
                && let Some(d) = &dbg
            {
                // SAFETY: valid debug interface; must run before device creation.
                unsafe { d.EnableDebugLayer() };
                debug = true;
            }
        }
        let adapters = hw_adapters()?;
        if adapters.is_empty() {
            return Err(WlError::new(ErrorKind::Unsupported, "no hardware D3D12 adapter found"));
        }
        let (index, device5) = match device {
            Some(i) => {
                let Some((adapter, _)) = adapters.get(i as usize) else {
                    return Err(WlError::new(
                        ErrorKind::Config,
                        format!("no GPU at index {i} ({} found)", adapters.len()),
                    ));
                };
                (i, create_checked(adapter, i, need)?)
            }
            // The first adapter that creates a device and has the features this workload needs.
            None => {
                let mut first_reason: Option<WlError> = None;
                let mut found = None;
                for (i, (adapter, _)) in adapters.iter().enumerate() {
                    let i = u32::try_from(i).unwrap_or(u32::MAX);
                    match create_checked(adapter, i, need) {
                        Ok(d) => {
                            found = Some((i, d));
                            break;
                        }
                        // A faulted adapter must not be silently replaced by the next one.
                        Err(e) if e.kind != ErrorKind::Unsupported => return Err(e),
                        Err(e) => {
                            first_reason.get_or_insert(e);
                        }
                    }
                }
                match found {
                    Some(f) => f,
                    None => {
                        return Err(first_reason
                            .unwrap_or_else(|| WlError::new(ErrorKind::Unsupported, "no usable D3D12 adapter found")));
                    }
                }
            }
        };
        let (adapter, desc) = &adapters[index as usize];

        let qd = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: 0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: valid device; `qd` lives across the call.
        let queue: ID3D12CommandQueue =
            unsafe { device5.CreateCommandQueue(&qd) }.map_err(|e| hr_err("CreateCommandQueue", &e))?;
        // SAFETY: valid device.
        let alloc: ID3D12CommandAllocator = unsafe { device5.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .map_err(|e| hr_err("CreateCommandAllocator", &e))?;
        // SAFETY: valid device; `alloc` is a DIRECT allocator of the same device.
        let list: ID3D12GraphicsCommandList4 = unsafe {
            device5.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>)
        }
        .map_err(|e| hr_err("CreateCommandList", &e))?;
        // SAFETY: the new list is in the recording state.
        unsafe { list.Close() }.map_err(|e| hr_err("ID3D12GraphicsCommandList::Close", &e))?;
        // SAFETY: valid device.
        let fence: ID3D12Fence =
            unsafe { device5.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| hr_err("CreateFence", &e))?;
        // SAFETY: plain auto-reset, initially unsignaled, unnamed event.
        let event = Event(
            unsafe { CreateEventW(None, false, false, PCWSTR::null()) }
                .map_err(|e| WlError::new(ErrorKind::Resource, format!("CreateEventW: {e}")))?,
        );
        let qh = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: backend::MAX_TIMED_FRAMES + 1,
            NodeMask: 0,
        };
        let mut ts_heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid device; `qh` and the out pointer live across the call.
        unsafe { device5.CreateQueryHeap(&qh, &mut ts_heap) }.map_err(|e| hr_err("CreateQueryHeap", &e))?;
        let ts_heap = ts_heap.ok_or_else(|| internal("CreateQueryHeap returned no heap"))?;
        let ts_readback = create_buffer(&device5, u64::from(backend::MAX_TIMED_FRAMES + 1) * 8, BufKind::Readback)?;
        // SAFETY: valid queue.
        let ts_freq = unsafe { queue.GetTimestampFrequency() }.ok().filter(|&f| f > 0);

        let zero_chunk = create_buffer(&device5, ZERO_CHUNK, BufKind::Upload)?;
        {
            let mut p: *mut c_void = std::ptr::null_mut();
            let none = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: the upload buffer is ZERO_CHUNK bytes and host-mappable; the whole mapping is written (zeroed)
            // and unmapped before use.
            unsafe {
                zero_chunk
                    .res
                    .Map(0, Some(&none as *const D3D12_RANGE), Some(&mut p as *mut *mut c_void))
                    .map_err(|e| hr_err("Map(zero chunk)", &e))?;
                if p.is_null() {
                    return Err(internal("Map(zero chunk) returned null"));
                }
                std::ptr::write_bytes(p.cast::<u8>(), 0, ZERO_CHUNK as usize);
                zero_chunk.res.Unmap(0, None);
            }
        }
        let info_queue = if debug { device5.cast::<ID3D12InfoQueue>().ok() } else { None };

        let ident = Ident::of(index, adapter, desc);
        Ok(Dx {
            device: device5,
            queue,
            alloc,
            list,
            fence,
            fence_value: 0,
            event,
            ts_heap,
            ts_readback,
            frame_ns: Vec::new(),
            ts_freq,
            zero_chunk,
            ident,
            need,
            debug,
            info_queue,
            poisoned: None,
            in_flight: false,
            present: false,
        })
    }

    fn caps(&self) -> Caps {
        Caps {
            // HLSL structured-buffer index math is 32-bit; conservative.
            max_storage_buffer_range: 1 << 31,
            max_group_count_x: MAX_GROUPS_X,
            max_image_dimension_2d: 16_384,
            max_framebuffer_width: 16_384,
            max_framebuffer_height: 16_384,
        }
    }

    fn describe(&self) -> serde_json::Value {
        self.ident.describe()
    }

    fn buffer(&self, bytes: u64, kind: BufKind) -> Result<Buffer, WlError> {
        self.check()?;
        create_buffer(&self.device, bytes, kind)
    }

    fn write(&self, buf: &Buffer, words: &[u32]) -> Result<(), WlError> {
        self.check()?;
        let bytes = std::mem::size_of_val(words);
        if buf.kind != BufKind::Upload || bytes as u64 > buf.bytes {
            return Err(internal("write: not an upload buffer or data too large"));
        }
        let none = D3D12_RANGE { Begin: 0, End: 0 };
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: the upload resource is host-visible and not mapped elsewhere; `bytes` <= its size, the copy stays
        // inside the mapping and does not overlap `words` (GPU memory vs. a Rust slice).
        unsafe {
            buf.res
                .Map(0, Some(&none as *const D3D12_RANGE), Some(&mut p as *mut *mut c_void))
                .map_err(|e| hr_err("Map", &e))?;
            if p.is_null() {
                return Err(internal("Map returned null"));
            }
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), p.cast::<u8>(), bytes);
            buf.res.Unmap(0, None);
        }
        Ok(())
    }

    fn read(&self, buf: &Buffer, words: &mut [u32]) -> Result<(), WlError> {
        self.check()?;
        let bytes = std::mem::size_of_val(words);
        if buf.kind != BufKind::Readback || bytes as u64 > buf.bytes {
            return Err(internal("read: not a readback buffer or output too large"));
        }
        let range = D3D12_RANGE { Begin: 0, End: bytes };
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: the readback resource is host-visible and not mapped elsewhere; the copy of `bytes` <= its size
        // stays inside the mapping and `words` is a distinct Rust allocation; unmapped with an empty written range.
        unsafe {
            buf.res
                .Map(0, Some(&range as *const D3D12_RANGE), Some(&mut p as *mut *mut c_void))
                .map_err(|e| hr_err("Map", &e))?;
            if p.is_null() {
                return Err(internal("Map returned null"));
            }
            std::ptr::copy_nonoverlapping(p.cast::<u8>(), words.as_mut_ptr().cast::<u8>(), bytes);
            buf.res.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 } as *const D3D12_RANGE));
        }
        Ok(())
    }

    fn kernel(&self, code: &Shader, push_bytes: u32) -> Result<Kernel, WlError> {
        self.check()?;
        self.build_kernel(code, push_bytes, None)
    }

    fn rt_kernel(&self, code: &Shader, push_bytes: u32, accel: Arc<Accel>) -> Result<Kernel, WlError> {
        self.check()?;
        if !self.need.rays() {
            return Err(internal("rt_kernel requires a Dx opened with QueueNeed::RayQuery"));
        }
        self.build_kernel(code, push_bytes, Some(accel))
    }

    fn image(&self, w: u32, h: u32, kind: ImageKind) -> Result<Image, WlError> {
        self.check()?;
        if !self.need.graphics() {
            return Err(internal("image requires a Dx opened with QueueNeed::Graphics"));
        }
        let max = self.caps().max_image_dimension_2d;
        if w == 0 || h == 0 || w > max || h > max {
            return Err(WlError::new(
                ErrorKind::Config,
                format!("{w}x{h} is outside the device maximum image dimension ({max})"),
            ));
        }
        let with = |e: WlError| self.with_debug(e);
        let (format, flags) = match kind {
            ImageKind::Color => {
                let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT_R8G8B8A8_UINT, ..Default::default() };
                check_feature(&self.device, D3D12_FEATURE_FORMAT_SUPPORT, &mut fs)
                    .map_err(|e| hr_err("CheckFeatureSupport(FORMAT_SUPPORT)", &e))?;
                if (fs.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                    || (fs.Support2 & D3D12_FORMAT_SUPPORT2_OUTPUT_MERGER_LOGIC_OP)
                        != D3D12_FORMAT_SUPPORT2_OUTPUT_MERGER_LOGIC_OP
                {
                    return Err(WlError::new(
                        ErrorKind::Unsupported,
                        "device cannot use an R8G8B8A8_UINT render target with logic ops",
                    ));
                }
                (DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
            }
            ImageKind::Depth => (
                DXGI_FORMAT_D32_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
            ),
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
        };
        let props = heap_props(D3D12_HEAP_TYPE_DEFAULT);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid device; `props`, `desc` and the out pointer live across the call.
        unsafe {
            self.device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut res,
            )
        }
        .map_err(|e| with(hr_err("CreateCommittedResource(image)", &e)))?;
        let res = res.ok_or_else(|| internal("CreateCommittedResource returned no resource"))?;
        let (ty, count) = match kind {
            ImageKind::Color => (D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2),
            ImageKind::Depth => (D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
        };
        let hd = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: ty,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: valid device; `hd` lives across the call.
        let heap: ID3D12DescriptorHeap = unsafe { self.device.CreateDescriptorHeap(&hd) }
            .map_err(|e| with(hr_err("CreateDescriptorHeap", &e)))?;
        // SAFETY: valid heap and device (plain queries).
        let (start, inc) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart(), self.device.GetDescriptorHandleIncrementSize(ty) as usize)
        };
        let mut cpu = [start, start];
        let mut staging = None;
        let mut row_pitch = 0;
        match kind {
            ImageKind::Color => {
                cpu[1] = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + inc };
                for (i, fmt) in [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UINT].into_iter().enumerate() {
                    let rtv = D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: fmt,
                        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_RTV { MipSlice: 0, PlaneSlice: 0 },
                        },
                    };
                    // SAFETY: valid device and render-target texture; `rtv` lives across the call; the destination
                    // handle is slot `i` of the 2-descriptor RTV heap.
                    unsafe { self.device.CreateRenderTargetView(&res, Some(&rtv as *const _), cpu[i]) };
                }
                let align = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
                row_pitch = (w * 4).div_ceil(align) * align;
                if row_pitch != w * 4 {
                    staging = Some(create_buffer(&self.device, u64::from(row_pitch) * u64::from(h), BufKind::Device)?);
                }
            }
            ImageKind::Depth => {
                let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    Flags: D3D12_DSV_FLAG_NONE,
                    Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 } },
                };
                // SAFETY: valid device and depth texture; `dsv` lives across the call; the destination handle is the
                // only slot of the DSV heap.
                unsafe { self.device.CreateDepthStencilView(&res, Some(&dsv as *const _), cpu[0]) };
            }
        }
        Ok(Image { res, kind, w, h, _heap: heap, cpu, staging, row_pitch })
    }

    fn gfx_kernel(
        &self,
        vs: &Shader,
        ps: &Shader,
        push_bytes: u32,
        w: u32,
        h: u32,
        xor: bool,
    ) -> Result<GfxKernel, WlError> {
        self.check()?;
        if !self.need.graphics() {
            return Err(internal("gfx_kernel requires a Dx opened with QueueNeed::Graphics"));
        }
        self.check_gfx_args(push_bytes, w, h)?;
        backend::check_dxil(vs.dxil)?;
        backend::check_dxil(ps.dxil)?;
        if !vs.bindings.is_empty() || !ps.bindings.is_empty() {
            return Err(internal("graphics kernels take root constants only"));
        }
        self.build_gfx_kernel(vs, ps, push_bytes, w, h, xor, &[], None)
    }

    fn build_accel(
        &mut self,
        mesh: &Mesh<'_>,
        instances: &[AccelInstance],
        timeout: Duration,
    ) -> Result<Arc<Accel>, WlError> {
        self.check()?;
        if !self.need.rays() {
            return Err(internal("build_accel requires a Dx opened with QueueNeed::RayQuery"));
        }
        let cfg = |m: String| WlError::new(ErrorKind::Config, m);
        if mesh.vertices.is_empty() || !mesh.vertices.len().is_multiple_of(3) {
            return Err(internal("build_accel: vertices must be a non-empty list of xyz triples"));
        }
        if mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
            return Err(internal("build_accel: indices must be a non-empty list of triangles"));
        }
        let vcount = mesh.vertices.len() / 3;
        if mesh.indices.iter().any(|&i| i as usize >= vcount) {
            return Err(internal("build_accel: index out of range of the vertex count"));
        }
        if instances.is_empty() {
            return Err(internal("build_accel: no instances"));
        }
        if instances.iter().any(|i| i.custom_index >= 1 << 24) {
            return Err(internal("build_accel: custom_index must be < 1 << 24"));
        }
        let triangles = (mesh.indices.len() / 3) as u64;
        if instances.len() as u64 > MAX_TLAS_INSTANCES {
            return Err(cfg(format!("{} instances exceed the D3D12 limit ({MAX_TLAS_INSTANCES})", instances.len())));
        }
        if triangles > MAX_BLAS_PRIMITIVES {
            return Err(cfg(format!("{triangles} triangles per object exceed the D3D12 limit ({MAX_BLAS_PRIMITIVES})")));
        }
        let index_count = u32::try_from(mesh.indices.len()).map_err(|_| cfg("too many triangles".into()))?;
        let inst_count = u32::try_from(instances.len()).map_err(|_| cfg("too many instances".into()))?;
        let vcount_u32 = u32::try_from(vcount).map_err(|_| cfg("too many vertices".into()))?;

        let dev = self.device.clone();
        // Host-visible build inputs (dropped after a successful wait).
        let vwords: Vec<u32> = mesh.vertices.iter().map(|v| v.to_bits()).collect();
        let vbuf = create_buffer(&dev, vwords.len() as u64 * 4, BufKind::Upload).map_err(|e| self.with_debug(e))?;
        let ibuf = create_buffer(&dev, mesh.indices.len() as u64 * 4, BufKind::Upload).map_err(|e| self.with_debug(e))?;
        self.write(&vbuf, &vwords)?;
        self.write(&ibuf, mesh.indices)?;

        // BLAS prebuild. The geometry desc and inputs stay on the stack across every call that reads them.
        let geom = blas_geometry(index_count, vcount_u32, ibuf.va, vbuf.va);
        let blas_in = blas_inputs(&geom);
        let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid device (DXR tier 1.1 checked at open); `blas_in` points at `geom`, which is alive, and its
        // buffer addresses are of live upload buffers; the out struct is valid.
        unsafe { dev.GetRaytracingAccelerationStructurePrebuildInfo(&blas_in, &mut blas_info) };
        if blas_info.ResultDataMaxSizeInBytes == 0 {
            return Err(internal("BLAS prebuild reported zero result size"));
        }
        let blas_bytes = blas_info.ResultDataMaxSizeInBytes.next_multiple_of(AS_ALIGN);
        let blas = committed_buffer(
            &dev,
            blas_bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .map_err(|e| self.with_debug(e))?;
        // SAFETY: valid buffer resource.
        let blas_va = unsafe { blas.GetGPUVirtualAddress() };

        // Instance descs: 16 u32 words per D3D12_RAYTRACING_INSTANCE_DESC (written raw, avoiding the bitfield members).
        let inst_flags =
            (D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE.0 | D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE.0) as u32;
        let mut iwords: Vec<u32> = Vec::with_capacity(instances.len() * 16);
        for inst in instances {
            iwords.extend(inst.transform.iter().map(|v| v.to_bits()));
            iwords.extend([inst.custom_index | (0xFF << 24), inst_flags << 24, blas_va as u32, (blas_va >> 32) as u32]);
        }
        let instbuf = create_buffer(&dev, iwords.len() as u64 * 4, BufKind::Upload).map_err(|e| self.with_debug(e))?;
        self.write(&instbuf, &iwords)?;
        let tlas_in = tlas_inputs(inst_count, instbuf.va);
        let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid device; `tlas_in` carries only NumDescs and the address of the live instance buffer.
        unsafe { dev.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_in, &mut tlas_info) };
        if tlas_info.ResultDataMaxSizeInBytes == 0 {
            return Err(internal("TLAS prebuild reported zero result size"));
        }
        let tlas_bytes = tlas_info.ResultDataMaxSizeInBytes.next_multiple_of(AS_ALIGN);
        let tlas = committed_buffer(
            &dev,
            tlas_bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .map_err(|e| self.with_debug(e))?;
        // SAFETY: valid buffer resource.
        let tlas_va = unsafe { tlas.GetGPUVirtualAddress() };
        // One scratch buffer serves both builds (the UAV barrier between them orders its reuse); committed resources
        // are 64 KiB aligned, so offset 0 meets the scratch alignment.
        let scratch_bytes =
            blas_info.ScratchDataSizeInBytes.max(tlas_info.ScratchDataSizeInBytes).max(1).next_multiple_of(AS_ALIGN);
        let scratch = committed_buffer(
            &dev,
            scratch_bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .map_err(|e| self.with_debug(e))?;
        // SAFETY: valid buffer resource.
        let scratch_va = unsafe { scratch.GetGPUVirtualAddress() };

        let blas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: blas_va,
            Inputs: blas_in,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_va,
        };
        let tlas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: tlas_va,
            Inputs: tlas_in,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_va,
        };
        let rec = self.begin()?;
        // SAFETY: the list is recording. Every address is of a live committed buffer (inputs, scratch, BLAS, TLAS) that
        // outlives the submit (locals; the wait below completes before they drop, and a failed wait leaks them). The
        // descs and the geometry desc `blas_in` points to are on the stack across the calls. The destination buffers
        // are in RAYTRACING_ACCELERATION_STRUCTURE (BLAS, TLAS) and UNORDERED_ACCESS (scratch) as required; the global
        // UAV barrier makes the BLAS write complete before the TLAS build reads it and orders the scratch reuse; the
        // final one completes the TLAS build before the submit ends.
        unsafe {
            rec.list.BuildRaytracingAccelerationStructure(&blas_desc, None);
            rec.list.ResourceBarrier(&[uav_barrier()]);
            rec.list.BuildRaytracingAccelerationStructure(&tlas_desc, None);
            rec.list.ResourceBarrier(&[uav_barrier()]);
        }
        drop(rec);
        if let Err(e) = self.submit_wait(timeout) {
            if self.in_flight || self.poisoned.is_some() {
                // The GPU may still be using every temporary and both AS: leak them (leak > use-after-free).
                std::mem::forget((vbuf, ibuf, instbuf, scratch, blas, tlas));
            }
            return Err(self.with_debug(e));
        }
        drop((vbuf, ibuf, instbuf, scratch));
        Ok(Arc::new(Accel { _blas: blas, _tlas: tlas, tlas_va, triangles }))
    }

    fn run(&mut self, job: &Job<'_, Dx>, timeout: Duration) -> Result<Option<f64>, WlError> {
        self.frame_ns.clear();
        self.check()?;
        self.validate_pass(&job.stress)?;
        backend::check_frame_times(job.stress.frame_times, job.stress.dispatches)?;
        if let Some(c) = &job.check {
            self.validate_pass(c)?;
            if std::ptr::eq(c.kernel, job.stress.kernel) {
                return Err(internal("check pass must use a different kernel than the stress pass"));
            }
        }
        Self::validate_transfers(job.zero, job.copies_in)?;
        Self::validate_transfers(&[], job.copies_out)?;

        // One timestamp after every dispatch (slots 1..=n) instead of a single one after the pass (slot 1).
        let per_frame = self.ts_freq.is_some() && job.stress.frame_times;
        let n = if per_frame { job.stress.dispatches } else { 1 };
        let mut rec = self.begin()?;
        rec.zero(job.zero);
        if !job.zero.is_empty() && !job.copies_in.is_empty() {
            rec.queue_uav();
            rec.flush();
        }
        rec.copies(job.copies_in);
        let ts = self.ts_freq.map(|_| self.ts_heap.clone());
        rec.pass(&job.stress, ts.as_ref());
        if let Some(c) = &job.check {
            rec.pass(c, None);
        }
        rec.copies(job.copies_out);
        if ts.is_some() {
            // SAFETY: the heap has timestamp slots 0..=n written above (n <= MAX_TIMED_FRAMES, validated); the readback
            // buffer is (MAX_TIMED_FRAMES + 1) * 8 bytes in COPY_DEST.
            unsafe {
                rec.list.ResolveQueryData(
                    &self.ts_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    n + 1,
                    &self.ts_readback.res,
                    0,
                );
            }
        }
        drop(rec);
        self.submit_wait(timeout)?;
        self.read_timestamps(n, per_frame)
    }

    fn run_gfx(&mut self, job: &GfxJob<'_, Dx>, timeout: Duration) -> Result<Option<f64>, WlError> {
        self.frame_ns.clear();
        self.check()?;
        self.validate_gfx(job)?;
        let p = &job.stress;
        let (color, depth) = (p.color, p.depth);
        let (w, h) = (p.kernel.w, p.kernel.h);

        let mut rec = self.begin()?;
        rec.zero(job.zero);
        rec.image_to(color, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
        rec.image_to(depth, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        rec.flush();
        let words = push_words(p.push);
        let use_ts = self.ts_freq.is_some();
        // One timestamp after every frame (slots 1..=n) instead of a single one after the last frame (slot 1).
        let per_frame = use_ts && p.frame_times;
        let n = if per_frame { p.frames } else { 1 };
        // SAFETY: the list is recording; the pipeline, root signature and both images belong to this device and
        // outlive the submit (the caller holds them and `submit_wait` completes before returning). validate_gfx
        // checked that image extents match the pipeline and that push.len() == push_bytes (<= 128, so <= 32 words);
        // the images were transitioned to RENDER_TARGET / DEPTH_WRITE (flushed above), which is what set_draw_state
        // requires. Clears go through the UNORM view of the same resource in the same state. The query heap has
        // MAX_TIMED_FRAMES + 1 slots and validate_gfx bounded `frames` by MAX_TIMED_FRAMES when `frame_times`, so slots
        // 0..=n (n = frames when per_frame, else 1) are in range.
        unsafe {
            let l = &rec.list;
            set_draw_state(l, p.kernel, color, depth, &words);
            if use_ts {
                l.EndQuery(&self.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            for k in 0..p.frames {
                l.SetGraphicsRoot32BitConstant(0, k, 0);
                if k == 0 {
                    l.ClearRenderTargetView(color.cpu[0], &[0.0, 0.0, 0.0, 1.0], None);
                }
                l.ClearDepthStencilView(depth.cpu[0], D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                l.DrawInstanced(p.vertex_count, p.instance_count, 0, 0);
                if per_frame {
                    l.EndQuery(&self.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, k + 1);
                }
            }
            if use_ts && !per_frame {
                l.EndQuery(&self.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            }
        }
        rec.image_to(color, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        rec.image_to(depth, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COMMON);
        let tex_dst = color.staging.as_ref().unwrap_or(job.readback);
        rec.need(tex_dst, D3D12_RESOURCE_STATE_COPY_DEST);
        rec.flush();
        copy_image_to_buffer(&rec.list, color, &tex_dst.res);
        if let Some(s) = &color.staging {
            // Repack the 256-B-pitched rows into the tight-row readback.
            rec.need(s, D3D12_RESOURCE_STATE_COPY_SOURCE);
            rec.need(job.readback, D3D12_RESOURCE_STATE_COPY_DEST);
            rec.flush();
            let (row, pitch) = (u64::from(w) * 4, u64::from(color.row_pitch));
            for y in 0..u64::from(h) {
                // SAFETY: src is the staging buffer (COPY_SOURCE, row_pitch*h bytes; y*pitch + row <= that) and dst
                // the readback (COPY_DEST, >= w*h*4 bytes; y*row + row <= that); both transitioned and flushed.
                unsafe { rec.list.CopyBufferRegion(&job.readback.res, y * row, &s.res, y * pitch, row) };
            }
        }
        rec.image_to(color, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        rec.flush();
        if let Some(c) = &job.check {
            rec.pass(c, None);
        }
        rec.copies(job.copies_out);
        if use_ts {
            // SAFETY: the heap has timestamp slots 0..=n written above (n <= MAX_TIMED_FRAMES, validated); the readback
            // buffer is (MAX_TIMED_FRAMES + 1) * 8 bytes in COPY_DEST.
            unsafe {
                rec.list.ResolveQueryData(
                    &self.ts_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    n + 1,
                    &self.ts_readback.res,
                    0,
                );
            }
        }
        drop(rec);
        self.submit_wait(timeout)?;
        self.read_timestamps(n, per_frame)
    }

    fn transfer(&mut self, zero: &[&Buffer], copies: &[BufCopy<'_, Dx>], timeout: Duration) -> Result<(), WlError> {
        self.check()?;
        if zero.is_empty() && copies.is_empty() {
            return Err(internal("transfer with nothing to do"));
        }
        Self::validate_transfers(zero, copies)?;
        let mut rec = self.begin()?;
        rec.zero(zero);
        if !zero.is_empty() && !copies.is_empty() {
            rec.queue_uav();
            rec.flush();
        }
        rec.copies(copies);
        drop(rec);
        self.submit_wait(timeout)
    }

    fn frame_ns(&self) -> &[f64] {
        &self.frame_ns
    }

    fn display(&mut self, title: &str, w: u32, h: u32) -> Result<Display, WlError> {
        self.check()?;
        let vm = |what: &str, e: &windows::core::Error| {
            WlError::new(ErrorKind::Unsupported, format!("visible mode: {what}: {e}"))
        };
        if !self.present {
            return Err(WlError::new(ErrorKind::Unsupported, "visible mode: the device was not opened for presentation"));
        }
        // Dropped (and joined) on every error path below.
        let window = window::Window::open(title, w, h)?;
        // SAFETY: plain factory creation.
        let factory: IDXGIFactory5 =
            unsafe { CreateDXGIFactory2(windows::Win32::Graphics::Dxgi::DXGI_CREATE_FACTORY_FLAGS(0)) }
                .map_err(|e| vm("CreateDXGIFactory2", &e))?;
        let mut allow = BOOL::from(false);
        // SAFETY: valid factory; `allow` is a BOOL of exactly the size passed, as DXGI_FEATURE_PRESENT_ALLOW_TEARING
        // requires.
        let tearing = unsafe {
            factory.CheckFeatureSupport(
                DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                (&mut allow as *mut BOOL).cast::<c_void>(),
                std::mem::size_of::<BOOL>() as u32,
            )
        }
        .is_ok()
            && allow.as_bool();
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: w,
            Height: h,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Stereo: BOOL::from(false),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: if tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 } else { 0 },
        };
        // SAFETY: valid factory, a DIRECT command queue of the device (the swapchain presents on it) and a window that
        // outlives the swapchain (`Display` drops the swapchain before the window); `desc` lives across the call.
        let sc1 = unsafe { factory.CreateSwapChainForHwnd(&self.queue, window.hwnd(), &desc, None, None::<&IDXGIOutput>) }
            .map_err(|e| vm("CreateSwapChainForHwnd", &e))?;
        let swapchain: IDXGISwapChain3 = sc1.cast().map_err(|e| vm("IDXGISwapChain3 unavailable", &e))?;
        // SAFETY: valid factory and window; alt-enter fullscreen switching is switched off.
        unsafe { factory.MakeWindowAssociation(window.hwnd(), DXGI_MWA_NO_ALT_ENTER) }
            .map_err(|e| vm("MakeWindowAssociation", &e))?;
        let mut buffers = Vec::with_capacity(2);
        for i in 0..2 {
            // SAFETY: valid swapchain with 2 buffers; i is in range.
            let b: ID3D12Resource = unsafe { swapchain.GetBuffer(i) }.map_err(|e| vm("IDXGISwapChain::GetBuffer", &e))?;
            buffers.push(b);
        }
        Ok(Display { swapchain, buffers, tearing, w, h, window })
    }

    fn present(&mut self, display: &mut Display, frame: &DisplayFrame<'_, Dx>, timeout: Duration) -> Result<bool, WlError> {
        // Never touches frame_ns / the timestamp heap: the display frame is not part of any measurement.
        self.check()?;
        if !display.window.showing() {
            return Ok(false);
        }
        let (dw, dh) = (display.w, display.h);
        match frame {
            DisplayFrame::Gfx { kernel, color, depth, push, vertex_count, instance_count } => {
                if !self.need.graphics() {
                    return Err(internal("a Gfx display frame requires a Dx opened with QueueNeed::Graphics"));
                }
                if color.kind != ImageKind::Color || depth.kind != ImageKind::Depth {
                    return Err(internal("display frame needs a Color image and a Depth image"));
                }
                if [(color.w, color.h), (depth.w, depth.h), (kernel.w, kernel.h)].iter().any(|&e| e != (dw, dh)) {
                    return Err(internal("display frame images and kernel must match the window's frame size"));
                }
                if push.len() != kernel.push_bytes as usize {
                    return Err(internal(format!("push is {} bytes, kernel expects {}", push.len(), kernel.push_bytes)));
                }
                if *vertex_count == 0 || *instance_count == 0 {
                    return Err(internal("display frame with zero vertices or instances"));
                }
            }
            DisplayFrame::Compute { pass, pixels, pitch, width, height } => {
                self.validate_pass(pass)?;
                if pass.dispatches != 1 || pass.frame_times {
                    return Err(internal("a Compute display frame is one untimed dispatch"));
                }
                if (*width, *height) != (dw, dh) || *pitch < *width || !(u64::from(*pitch) * 4).is_multiple_of(256) {
                    return Err(internal("display pixel rows must be 256-byte aligned and match the frame size"));
                }
                if pixels.kind != BufKind::Device || pixels.bytes < u64::from(*pitch) * u64::from(*height) * 4 {
                    return Err(internal("display pixels must be a Device buffer of pitch * height words"));
                }
                if !pass.buffers.iter().any(|b| std::ptr::eq(*b, *pixels)) {
                    return Err(internal("the display pass must bind the pixel buffer"));
                }
            }
        }
        // SAFETY: valid swapchain (plain query).
        let idx = unsafe { display.swapchain.GetCurrentBackBufferIndex() } as usize;
        let back = display.buffers.get(idx).ok_or_else(|| internal("swapchain back buffer index out of range"))?.clone();
        let mut rec = self.begin()?;
        match frame {
            DisplayFrame::Gfx { kernel, color, depth, push, vertex_count, instance_count } => {
                let (color, depth) = (*color, *depth);
                rec.image_to(color, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
                rec.image_to(depth, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                rec.flush();
                let words = push_words(push);
                // SAFETY: the list is recording; the pipeline, root signature and both images belong to this device and
                // outlive the submit (the caller holds them and `submit_wait` completes before returning). `present`
                // checked the image extents against the pipeline and push.len() == push_bytes (<= 128, so <= 32
                // words); the images were transitioned to RENDER_TARGET / DEPTH_WRITE (flushed above), which
                // set_draw_state requires. The clear goes through the UNORM view of the same resource in the same
                // state, like run_gfx's.
                unsafe {
                    let l = &rec.list;
                    set_draw_state(l, kernel, color, depth, &words);
                    l.ClearRenderTargetView(color.cpu[0], &[0.0, 0.0, 0.0, 1.0], None);
                    l.ClearDepthStencilView(depth.cpu[0], D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                    l.DrawInstanced(*vertex_count, *instance_count, 0, 0);
                }
                rec.image_to(color, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                rec.image_to(depth, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COMMON);
                rec.transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
                rec.flush();
                copy_image_to_backbuffer(&rec.list, color, &back);
                rec.transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
                rec.image_to(color, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                rec.flush();
            }
            DisplayFrame::Compute { pass, pixels, pitch, width, height } => {
                rec.pass(pass, None);
                rec.need(pixels, D3D12_RESOURCE_STATE_COPY_SOURCE);
                rec.transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
                rec.flush();
                copy_buffer_to_backbuffer(&rec.list, &pixels.res, pitch * 4, *width, *height, &back);
                rec.transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
                rec.flush();
            }
        }
        drop(rec);
        self.submit_wait(timeout)?;
        let flags = if display.tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) };
        // SAFETY: valid swapchain whose back buffer was just rendered to and left in PRESENT; sync interval 0 never
        // waits for the vertical blank (tearing is allowed when the swapchain was created for it).
        let hr = unsafe { display.swapchain.Present(0, flags) };
        if hr.is_err() {
            // DXGI_STATUS_OCCLUDED (a success code) is not an error; device removal / reset is a hardware fault.
            let e = hr_err("IDXGISwapChain::Present", &windows::core::Error::from(hr));
            let e = self.fail(e);
            return Err(self.with_debug(e));
        }
        if self.debug {
            let m = self.drain_errors();
            if !m.is_empty() {
                return Err(internal(format!("D3D12 debug layer errors: {}", m.join(" | "))));
            }
        }
        Ok(true)
    }

    fn set_display_title(display: &Display, title: &str) {
        display.window.set_title(title);
    }

    #[cfg(test)]
    fn display_request_close(display: &Display) {
        display.window.request_close();
    }

    #[cfg(test)]
    fn display_showing(display: &Display) -> bool {
        display.window.showing()
    }
}

/// Policy mirrors vk::Gpu: leaking a hung device is preferred over blocking forever. A poisoned Dx with a submit in
/// flight waits a bounded time on its fence and, if that times out, leaks the device and queue (extra COM references
/// that are never released). Otherwise it drains the queue before releasing anything. Image / GfxKernel follow the same
/// policy as Buffer / Kernel: they are dropped after the Dx, with no per-object leak.
impl Drop for Dx {
    fn drop(&mut self) {
        if self.poisoned.is_some() && !self.in_flight {
            return;
        }
        let drained = if self.poisoned.is_none() {
            self.fence_value += 1;
            let v = self.fence_value;
            // SAFETY: valid queue and fence.
            unsafe { self.queue.Signal(&self.fence, v) }.is_ok() && self.wait_fence(v, DROP_WAIT).is_ok()
        } else {
            self.wait_fence(self.fence_value, DROP_WAIT).is_ok()
        };
        if !drained {
            std::mem::forget(self.device.clone());
            std::mem::forget(self.queue.clone());
            std::mem::forget(self.list.clone());
            std::mem::forget(self.alloc.clone());
        }
    }
}

/// The visible-mode window: a raw Win32 window on its own message-pump thread (the only Win32 UI code in this crate;
/// `vk` uses it on Windows too). The owner only posts messages to it (`PostMessageW`), never sends, so a busy or stuck
/// pump can never block the worker thread.
pub(crate) mod window {
    use crate::visible;
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, mpsc};
    use std::thread::JoinHandle;
    use std::time::Duration;
    use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows::Win32::Graphics::Gdi::HBRUSH;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect, GetMessageW,
        HCURSOR, IDC_ARROW, LoadCursorW, MSG, PostMessageW, PostQuitMessage, PostThreadMessageW, RegisterClassExW,
        SIZE_MINIMIZED, SPI_GETWORKAREA, SW_HIDE, SW_SHOWNOACTIVATE, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
        SetWindowTextW, ShowWindow, SystemParametersInfoW, TranslateMessage, WINDOW_EX_STYLE, WM_APP, WM_CLOSE,
        WM_DESTROY, WM_ERASEBKGND, WM_QUIT, WM_SIZE, WNDCLASSEXW, WS_CAPTION, WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU,
        CW_USEDEFAULT,
    };
    use windows::core::{PCWSTR, w};
    use workload_api::{ErrorKind, WlError};

    /// Posted by `set_title`: the window thread applies the title stored in `WinState`.
    const WM_SET_TITLE: u32 = WM_APP + 1;
    /// Posted by `Drop`: the window thread destroys the window (-> WM_DESTROY -> WM_QUIT -> the loop ends).
    const WM_DESTROY_NOW: u32 = WM_APP + 2;
    /// How long `open` waits for the window thread to report the created window.
    const OPEN_WAIT: Duration = Duration::from_secs(10);
    /// Work area assumed when SPI_GETWORKAREA fails.
    const FALLBACK_WORK: (u32, u32) = (1920, 1080);

    /// What the window procedure shares with the owner.
    struct WinState {
        /// The user closed the window (it is hidden, not destroyed, until `Drop`).
        closed: AtomicBool,
        minimized: AtomicBool,
        /// Title to apply on the next WM_SET_TITLE.
        title: Mutex<String>,
    }

    thread_local! {
        /// The window thread's state, set before the window is created (no raw pointers in GWLP_USERDATA).
        static STATE: RefCell<Option<Arc<WinState>>> = const { RefCell::new(None) };
    }

    #[cfg(test)]
    static LIVE_WINDOWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Windows opened and not yet dropped (tests assert 0 after teardown; they run with --test-threads=1).
    #[cfg(test)]
    pub(crate) fn live_windows() -> usize {
        LIVE_WINDOWS.load(Ordering::SeqCst)
    }

    pub(crate) struct Window {
        hwnd: HWND,
        hinstance: HINSTANCE,
        /// OS id of the window thread (fallback WM_QUIT target of `Drop`).
        thread_id: u32,
        state: Arc<WinState>,
        thread: Option<JoinHandle<()>>,
    }

    // SAFETY: HWND / HINSTANCE are raw handles without thread affinity for the calls made through `Window`: the owner
    // only uses PostMessageW, PostThreadMessageW and GetClientRect on the handle, and hands it to surface / swapchain
    // creation; the window thread owns the window (creates, pumps and destroys it).
    unsafe impl Send for Window {}

    impl Window {
        /// Spawns the window thread and waits until it reports the created window: a fixed-size, captioned window
        /// (shown without stealing the focus) whose client area is `visible::fit_client(w, h, work area)`.
        pub(crate) fn open(title: &str, w: u32, h: u32) -> Result<Window, WlError> {
            let fail = |m: String| WlError::new(ErrorKind::Unsupported, format!("visible mode: could not create a window: {m}"));
            let state = Arc::new(WinState {
                closed: AtomicBool::new(false),
                minimized: AtomicBool::new(false),
                title: Mutex::new(String::new()),
            });
            let (tx, rx) = mpsc::channel::<Result<(isize, isize, u32), String>>();
            let (t_state, t_title) = (Arc::clone(&state), title.to_string());
            let thread = std::thread::Builder::new()
                .name("visible-window".into())
                .spawn(move || window_main(&t_title, w, h, t_state, tx))
                .map_err(|e| fail(format!("thread: {e}")))?;
            match rx.recv_timeout(OPEN_WAIT) {
                Ok(Ok((hwnd, hinstance, thread_id))) => {
                    #[cfg(test)]
                    LIVE_WINDOWS.fetch_add(1, Ordering::SeqCst);
                    Ok(Window {
                        hwnd: HWND(hwnd as *mut c_void),
                        hinstance: HINSTANCE(hinstance as *mut c_void),
                        thread_id,
                        state,
                        thread: Some(thread),
                    })
                }
                Ok(Err(e)) => {
                    let _ = thread.join();
                    Err(fail(e))
                }
                Err(e) => Err(fail(format!("the window thread did not answer: {e}"))),
            }
        }

        pub(crate) fn hwnd(&self) -> HWND {
            self.hwnd
        }

        pub(crate) fn hinstance(&self) -> HINSTANCE {
            self.hinstance
        }

        /// Client size in pixels (0 x 0 if the query fails).
        pub(crate) fn client_size(&self) -> (u32, u32) {
            let mut r = RECT::default();
            // SAFETY: the HWND stays valid until `Drop` (the window thread only destroys it on WM_DESTROY_NOW); `r` is
            // a valid out struct.
            if unsafe { GetClientRect(self.hwnd, &mut r) }.is_err() {
                return (0, 0);
            }
            (r.right.saturating_sub(r.left).max(0) as u32, r.bottom.saturating_sub(r.top).max(0) as u32)
        }

        /// False once the user closed the window or while it is minimized.
        pub(crate) fn showing(&self) -> bool {
            !self.state.closed.load(Ordering::SeqCst) && !self.state.minimized.load(Ordering::SeqCst)
        }

        /// Sets the window title without blocking: the text is stored and the window thread is asked to apply it.
        pub(crate) fn set_title(&self, title: &str) {
            *self.state.title.lock().unwrap_or_else(|p| p.into_inner()) = title.to_string();
            // SAFETY: PostMessageW is thread-safe and never blocks; a failure (window gone) only skips the update.
            let _ = unsafe { PostMessageW(Some(self.hwnd), WM_SET_TITLE, WPARAM(0), LPARAM(0)) };
        }

        /// As if the user clicked the close button.
        #[cfg(test)]
        pub(crate) fn request_close(&self) {
            // SAFETY: PostMessageW is thread-safe and never blocks.
            let _ = unsafe { PostMessageW(Some(self.hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)) };
        }
    }

    impl Drop for Window {
        fn drop(&mut self) {
            if let Some(t) = self.thread.take() {
                // SAFETY: PostMessageW / PostThreadMessageW are thread-safe and never block. The window thread
                // destroys the window itself; if the post fails (the window is already gone) WM_QUIT ends its loop.
                unsafe {
                    if PostMessageW(Some(self.hwnd), WM_DESTROY_NOW, WPARAM(0), LPARAM(0)).is_err() {
                        let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
                    }
                }
                let _ = t.join();
            }
            #[cfg(test)]
            LIVE_WINDOWS.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// The window thread: create the window, report it, pump messages until WM_QUIT.
    fn window_main(
        title: &str,
        w: u32,
        h: u32,
        state: Arc<WinState>,
        tx: mpsc::Sender<Result<(isize, isize, u32), String>>,
    ) {
        STATE.with(|s| *s.borrow_mut() = Some(state));
        match create(title, w, h) {
            Err(e) => {
                let _ = tx.send(Err(e));
                return;
            }
            Ok((hwnd, hinstance)) => {
                // SAFETY: trivial thread-local query.
                let tid = unsafe { GetCurrentThreadId() };
                if tx.send(Ok((hwnd.0 as isize, hinstance.0 as isize, tid))).is_err() {
                    // The opener gave up waiting: nobody owns this window.
                    // SAFETY: the window was created on this thread, which destroys it.
                    let _ = unsafe { DestroyWindow(hwnd) };
                    return;
                }
            }
        }
        let mut msg = MSG::default();
        loop {
            // SAFETY: `msg` is a valid out struct; the call blocks this thread (which owns the window) until a message
            // arrives. 0 = WM_QUIT, -1 = error: both end the loop.
            if unsafe { GetMessageW(&mut msg, None, 0, 0) }.0 <= 0 {
                break;
            }
            // SAFETY: `msg` was filled by GetMessageW just above.
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        STATE.with(|s| *s.borrow_mut() = None);
    }

    /// Registers the window class once per process.
    fn register_class(hinstance: HINSTANCE) -> Result<(), String> {
        static CLASS: OnceLock<Result<(), String>> = OnceLock::new();
        CLASS
            .get_or_init(|| {
                // SAFETY: plain cursor query on a system cursor id.
                let cursor = unsafe { LoadCursorW(None, IDC_ARROW) }.unwrap_or(HCURSOR(std::ptr::null_mut()));
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(wnd_proc),
                    hInstance: hinstance,
                    hCursor: cursor,
                    hbrBackground: HBRUSH(std::ptr::null_mut()),
                    lpszClassName: w!("StressbenchVisibleWindow"),
                    ..Default::default()
                };
                // SAFETY: `wc` is fully initialised; the class name is a static string and the window procedure
                // is a function of this module.
                if unsafe { RegisterClassExW(&wc) } == 0 {
                    Err(format!("RegisterClassExW: {}", windows::core::Error::from_thread()))
                } else {
                    Ok(())
                }
            })
            .clone()
    }

    /// Size of the primary monitor's work area.
    fn work_area() -> (u32, u32) {
        let mut r = RECT::default();
        // SAFETY: SPI_GETWORKAREA writes one RECT through the pointer, which is valid for the call.
        let ok = unsafe {
            SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                Some((&mut r as *mut RECT).cast::<c_void>()),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            )
        }
        .is_ok();
        let (ww, wh) = (r.right.saturating_sub(r.left), r.bottom.saturating_sub(r.top));
        if ok && ww > 0 && wh > 0 { (ww as u32, wh as u32) } else { FALLBACK_WORK }
    }

    fn create(title: &str, w: u32, h: u32) -> Result<(HWND, HINSTANCE), String> {
        // SAFETY: plain query of this process's module handle.
        let hinstance: HINSTANCE =
            unsafe { GetModuleHandleW(None) }.map_err(|e| format!("GetModuleHandleW: {e}"))?.into();
        register_class(hinstance)?;
        let (work_w, work_h) = work_area();
        let (cw, ch) = visible::fit_client(w, h, work_w, work_h);
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        let mut r = RECT { left: 0, top: 0, right: cw as i32, bottom: ch as i32 };
        // SAFETY: `r` is a valid in/out struct.
        unsafe { AdjustWindowRectEx(&mut r, style, false, WINDOW_EX_STYLE(0)) }
            .map_err(|e| format!("AdjustWindowRectEx: {e}"))?;
        let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: the class was registered above; `wide` is NUL-terminated and lives across the call; no parent, menu
        // or creation parameter. The window procedure finds its state in the thread-local set by `window_main`.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("StressbenchVisibleWindow"),
                PCWSTR(wide.as_ptr()),
                style,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                r.right - r.left,
                r.bottom - r.top,
                None,
                None,
                Some(hinstance),
                None,
            )
        }
        .map_err(|e| format!("CreateWindowExW: {e}"))?;
        // SAFETY: the window was just created on this thread. Shown without activation: it never steals the focus.
        let _ = unsafe { ShowWindow(hwnd, SW_SHOWNOACTIVATE) };
        Ok((hwnd, hinstance))
    }

    /// The window procedure (always runs on the window thread).
    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        let state = STATE.with(|s| s.borrow().clone());
        match msg {
            WM_CLOSE => {
                if let Some(s) = &state {
                    s.closed.store(true, Ordering::SeqCst);
                }
                // The user closed the window: hide it but keep the HWND valid until `Drop` (surfaces / swapchains
                // still reference it).
                // SAFETY: `hwnd` is this thread's window.
                let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
                LRESULT(0)
            }
            WM_SIZE => {
                if let Some(s) = &state {
                    s.minimized.store(wparam.0 as u32 == SIZE_MINIMIZED, Ordering::SeqCst);
                }
                // SAFETY: forwards the arguments of this call unchanged.
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            WM_SET_TITLE => {
                if let Some(s) = &state {
                    let text = s.title.lock().unwrap_or_else(|p| p.into_inner()).clone();
                    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
                    // SAFETY: `hwnd` is this thread's window; `wide` is NUL-terminated and lives across the call.
                    let _ = unsafe { SetWindowTextW(hwnd, PCWSTR(wide.as_ptr())) };
                }
                LRESULT(0)
            }
            WM_DESTROY_NOW => {
                // SAFETY: `hwnd` is this thread's window; DestroyWindow must run on the creating thread.
                let _ = unsafe { DestroyWindow(hwnd) };
                LRESULT(0)
            }
            WM_DESTROY => {
                // SAFETY: plain call on the window thread: ends its message loop.
                unsafe { PostQuitMessage(0) };
                LRESULT(0)
            }
            WM_ERASEBKGND => LRESULT(1),
            // SAFETY: forwards the arguments of this call unchanged.
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::GfxPass;
    use crate::check::{self, EqCheck, Report};

    const T: Duration = Duration::from_secs(10);
    const N: usize = 1000;

    fn open() -> Dx {
        Dx::open_with(None, QueueNeed::Compute).expect("open D3D12 device")
    }

    fn open_gfx() -> Dx {
        Dx::open_with(None, QueueNeed::Graphics).expect("open D3D12 device (graphics)")
    }

    fn gfx_push(w: u32, h: u32) -> [u8; 32] {
        let words = [0u32, 1, 8, 1, w, h, 7, 0];
        let mut b = [0u8; 32];
        for (i, v) in words.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        b
    }

    fn gfx_rig(dx: &Dx, w: u32, h: u32) -> (GfxKernel, Image, Image, Buffer) {
        let vs = Shader { spirv: &[], dxil: crate::raster::VS_DXIL, bindings: &[] };
        let ps = Shader { spirv: &[], dxil: crate::raster::PS_DXIL, bindings: &[] };
        let k = dx.gfx_kernel(&vs, &ps, 32, w, h, true).unwrap();
        let c = dx.image(w, h, ImageKind::Color).unwrap();
        let d = dx.image(w, h, ImageKind::Depth).unwrap();
        let rb = dx.buffer(u64::from(w) * u64::from(h) * 4, BufKind::Device).unwrap();
        (k, c, d, rb)
    }

    fn gfx_job<'a>(
        k: &'a GfxKernel,
        color: &'a Image,
        depth: &'a Image,
        push: &'a [u8],
        readback: &'a Buffer,
        frames: u32,
    ) -> GfxJob<'a, Dx> {
        GfxJob {
            zero: &[],
            stress: GfxPass {
                kernel: k,
                color,
                depth,
                push,
                vertex_count: 6 * 8 * 8,
                instance_count: 1,
                frames,
                frame_times: false,
            },
            readback,
            check: None,
            copies_out: &[],
        }
    }

    fn upload(dx: &Dx, words: &[u32]) -> Buffer {
        let b = dx.buffer(words.len() as u64 * 4, BufKind::Upload).unwrap();
        dx.write(&b, words).unwrap();
        b
    }

    /// Runs one EqCheck job comparing `got` against `expected`; returns the report and the stress time.
    fn run_eq(dx: &mut Dx, eq: &mut EqCheck<Dx>, got: &[u32], expected: &[u32]) -> (Report, Option<f64>) {
        let (gu, eu) = (upload(dx, got), upload(dx, expected));
        let (gd, ed) = (
            dx.buffer(got.len() as u64 * 4, BufKind::Device).unwrap(),
            dx.buffer(expected.len() as u64 * 4, BufKind::Device).unwrap(),
        );
        let ns = {
            let b = eq.bindings(&gd, &ed).unwrap();
            let copies_in = [BufCopy { src: &gu, dst: &gd }, BufCopy { src: &eu, dst: &ed }];
            let copies_out = [eq.readback_copy()];
            let job = Job {
                zero: &[eq.report_buffer()],
                copies_in: &copies_in,
                stress: eq.pass(&b),
                check: None,
                copies_out: &copies_out,
            };
            dx.run(&job, T).unwrap()
        };
        (eq.read(dx).unwrap(), ns)
    }

    fn pattern(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| i.wrapping_mul(0x9e37_79b1) ^ 0x1234_5678).collect()
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_open_and_check_eq_pso() {
        let dx = open();
        dx.kernel(&check::CHECK_EQ, 16).expect("check_eq PSO");
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_open_caps() {
        let dx = open();
        eprintln!("d3d12 debug layer available: {}", dx.debug);
        let c = dx.caps();
        assert_eq!(c.max_storage_buffer_range, 1 << 31);
        assert_eq!(c.max_group_count_x, 65_535);
        assert_eq!(c.max_image_dimension_2d, 16_384);
        assert_eq!((c.max_framebuffer_width, c.max_framebuffer_height), (16_384, 16_384));
        let d = dx.describe();
        eprintln!("describe: {d}");
        assert_eq!(d["api"], "d3d12");
        assert_eq!(d["d3d12_index"], 0);
        assert!(!d["name"].as_str().unwrap().is_empty());
        assert!(d["pci_bus_id"].is_string(), "pci_bus_id missing: {d}");
        assert!(d["luid"].is_string());
        drop(dx);
        Dx::open_with(None, QueueNeed::Graphics).expect("Graphics open");
        Dx::open_with(None, QueueNeed::RayQuery).expect("RayQuery open");
        assert_eq!(Dx::open_with(Some(99), QueueNeed::Compute).err().map(|e| e.kind), Some(ErrorKind::Config));
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_eq_identical() {
        let mut dx = open();
        let mut eq = EqCheck::<Dx>::new(&dx, N as u32, 64).unwrap();
        let p = pattern(N);
        let (r, ns) = run_eq(&mut dx, &mut eq, &p, &p);
        assert_eq!(r.count, 0);
        assert!(r.records.is_empty());
        let ns = ns.expect("timestamps");
        eprintln!("eq run ns: {ns}");
        assert!(ns > 0.0);
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_eq_mismatches_and_rezero() {
        let mut dx = open();
        let mut eq = EqCheck::<Dx>::new(&dx, N as u32, 64).unwrap();
        let exp = pattern(N);
        let mut got = exp.clone();
        let idx = [3usize, 99, 500, 777, 999];
        for &i in &idx {
            got[i] ^= 0xffff_0001;
        }
        for _ in 0..2 {
            let (r, ns) = run_eq(&mut dx, &mut eq, &got, &exp);
            assert!(ns.is_some_and(|n| n > 0.0));
            assert_eq!(r.count, 5);
            assert_eq!(r.records.len(), 5);
            for (m, &i) in r.records.iter().zip(&idx) {
                assert_eq!((m.index as usize, m.got, m.expected), (i, got[i], exp[i]));
            }
        }
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_eq_overflow() {
        let mut dx = open();
        let mut eq = EqCheck::<Dx>::new(&dx, N as u32, 16).unwrap();
        let exp = pattern(N);
        let got: Vec<u32> = exp.iter().map(|w| !w).collect();
        let (r, _) = run_eq(&mut dx, &mut eq, &got, &exp);
        assert_eq!(r.count, N as u32);
        assert_eq!(r.records.len(), 16);
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_eq_grid_stride() {
        let mut dx = open();
        // 3 groups * 256 = stride 768; n = 1000 is not a multiple of it.
        let mut eq = EqCheck::<Dx>::with_groups_cap(&dx, N as u32, 64, 3).unwrap();
        let exp = pattern(N);
        let mut got = exp.clone();
        let idx = [0usize, 767, 768, 999];
        for &i in &idx {
            got[i] = !got[i];
        }
        let (r, _) = run_eq(&mut dx, &mut eq, &got, &exp);
        assert_eq!(r.count, 4);
        let found: Vec<usize> = r.records.iter().map(|m| m.index as usize).collect();
        assert_eq!(found, idx);
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_multi_dispatch() {
        let mut dx = open();
        let mut eq = EqCheck::<Dx>::new(&dx, N as u32, 64).unwrap();
        let exp = pattern(N);
        let mut got = exp.clone();
        for i in [3usize, 99, 500, 777, 999] {
            got[i] ^= 1;
        }
        let (gu, eu) = (upload(&dx, &got), upload(&dx, &exp));
        let gd = dx.buffer(N as u64 * 4, BufKind::Device).unwrap();
        let ed = dx.buffer(N as u64 * 4, BufKind::Device).unwrap();
        let report_bytes = u64::from(check::report_words(64)) * 4;
        let rb = dx.buffer(report_bytes, BufKind::Readback).unwrap();
        {
            let b = eq.bindings(&gd, &ed).unwrap();
            let copies_in = [BufCopy { src: &gu, dst: &gd }, BufCopy { src: &eu, dst: &ed }];
            let copies_out = [BufCopy { src: eq.report_buffer(), dst: &rb }];
            let job = Job {
                zero: &[eq.report_buffer()],
                copies_in: &copies_in,
                stress: Pass { dispatches: 2, ..eq.pass(&b) },
                check: None,
                copies_out: &copies_out,
            };
            dx.run(&job, T).unwrap();
        }
        let mut words = vec![0u32; check::report_words(64) as usize];
        dx.read(&rb, &mut words).unwrap();
        assert_eq!(words[0], 10);
        let _ = &mut eq;
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_transfer_zero() {
        let mut dx = open();
        let words = (9usize << 20) / 4 + 1;
        let fill = vec![0xdead_beefu32; words];
        let up = upload(&dx, &fill);
        let dev = dx.buffer(words as u64 * 4, BufKind::Device).unwrap();
        let rb = dx.buffer(words as u64 * 4, BufKind::Readback).unwrap();
        dx.transfer(&[], &[BufCopy { src: &up, dst: &dev }], T).unwrap();
        dx.transfer(&[], &[BufCopy { src: &dev, dst: &rb }], T).unwrap();
        let mut out = vec![0u32; words];
        dx.read(&rb, &mut out).unwrap();
        assert!(out.iter().all(|&w| w == 0xdead_beef), "fill did not round-trip");
        dx.transfer(&[&dev], &[BufCopy { src: &dev, dst: &rb }], T).unwrap();
        dx.read(&rb, &mut out).unwrap();
        assert!(out.iter().all(|&w| w == 0), "zero did not cover the whole buffer");

        // plain write -> copy -> read roundtrip
        let small = pattern(257);
        let up2 = upload(&dx, &small);
        let dev2 = dx.buffer(257 * 4, BufKind::Device).unwrap();
        let rb2 = dx.buffer(257 * 4, BufKind::Readback).unwrap();
        dx.transfer(&[], &[BufCopy { src: &up2, dst: &dev2 }], T).unwrap();
        dx.transfer(&[], &[BufCopy { src: &dev2, dst: &rb2 }], T).unwrap();
        let mut back = vec![0u32; 257];
        dx.read(&rb2, &mut back).unwrap();
        assert_eq!(back, small);
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_transfer_chain() {
        let mut dx = open();
        let p = pattern(1021);
        let bytes = p.len() as u64 * 4;
        let up = upload(&dx, &p);
        let a = dx.buffer(bytes, BufKind::Device).unwrap();
        let b = dx.buffer(bytes, BufKind::Device).unwrap();
        let rb = dx.buffer(bytes, BufKind::Readback).unwrap();
        let chain = [BufCopy { src: &up, dst: &a }, BufCopy { src: &a, dst: &b }, BufCopy { src: &b, dst: &rb }];
        dx.transfer(&[], &chain, T).unwrap();
        let mut out = vec![0u32; p.len()];
        dx.read(&rb, &mut out).unwrap();
        assert_eq!(out, p);

        // Same 2-step chain inside run(), feeding EqCheck.
        let mut eq = EqCheck::<Dx>::new(&dx, N as u32, 64).unwrap();
        let exp = pattern(N);
        let (gu, eu) = (upload(&dx, &exp), upload(&dx, &exp));
        let mid = dx.buffer(N as u64 * 4, BufKind::Device).unwrap();
        let gd = dx.buffer(N as u64 * 4, BufKind::Device).unwrap();
        let ed = dx.buffer(N as u64 * 4, BufKind::Device).unwrap();
        {
            let bd = eq.bindings(&gd, &ed).unwrap();
            let copies_in = [
                BufCopy { src: &gu, dst: &mid },
                BufCopy { src: &mid, dst: &gd },
                BufCopy { src: &eu, dst: &ed },
            ];
            let copies_out = [eq.readback_copy()];
            let job = Job {
                zero: &[eq.report_buffer()],
                copies_in: &copies_in,
                stress: eq.pass(&bd),
                check: None,
                copies_out: &copies_out,
            };
            dx.run(&job, T).unwrap();
        }
        assert_eq!(eq.read(&dx).unwrap().count, 0);
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_validation_does_not_poison() {
        let mut dx = open();
        let mut eq = EqCheck::<Dx>::new(&dx, N as u32, 64).unwrap();
        let p = pattern(N);
        let (gd, ed) = (dx.buffer(N as u64 * 4, BufKind::Device).unwrap(), dx.buffer(N as u64 * 4, BufKind::Device).unwrap());
        {
            let b = eq.bindings(&gd, &ed).unwrap();
            let bad = Pass { push: &[0u8; 8], ..eq.pass(&b) };
            let job = Job { zero: &[], copies_in: &[], stress: bad, check: None, copies_out: &[] };
            assert!(dx.run(&job, T).is_err());
        }
        let (r, _) = run_eq(&mut dx, &mut eq, &p, &p);
        assert_eq!(r.count, 0);
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_image_staging_and_rejects() {
        let dx = open_gfx();
        let c = dx.image(100, 64, ImageKind::Color).unwrap();
        assert_eq!((c.row_pitch, c.staging.is_some()), (512, true), "100 px = 400 B rows -> staging path");
        let c = dx.image(128, 64, ImageKind::Color).unwrap();
        assert_eq!((c.row_pitch, c.staging.is_some()), (512, false), "128 px = 512 B rows -> direct path");
        let d = dx.image(100, 64, ImageKind::Depth).unwrap();
        assert_eq!((d.row_pitch, d.staging.is_some()), (0, false));
        for (w, h) in [(0, 64), (64, 0), (16_385, 64), (64, 16_385)] {
            for kind in [ImageKind::Color, ImageKind::Depth] {
                assert_eq!(dx.image(w, h, kind).err().expect("reject").kind, ErrorKind::Config, "{w}x{h} {kind:?}");
            }
        }
        let vs = Shader { spirv: &[], dxil: crate::raster::VS_DXIL, bindings: &[] };
        let ps = Shader { spirv: &[], dxil: crate::raster::PS_DXIL, bindings: &[] };
        for pb in [0, 3, 132] {
            assert_eq!(dx.gfx_kernel(&vs, &ps, pb, 64, 64, true).err().expect("reject").kind, ErrorKind::Internal, "{pb}");
        }
        assert_eq!(dx.gfx_kernel(&vs, &ps, 32, 0, 64, true).err().expect("reject").kind, ErrorKind::Internal);
        let bound = Shader { spirv: &[], dxil: crate::raster::VS_DXIL, bindings: &[Bind::Read] };
        assert_eq!(dx.gfx_kernel(&bound, &ps, 32, 64, 64, true).err().expect("reject").kind, ErrorKind::Internal);
        let empty = Shader { spirv: &[], dxil: &[], bindings: &[] };
        assert_eq!(dx.gfx_kernel(&empty, &ps, 32, 64, 64, true).err().expect("reject").kind, ErrorKind::Internal);
        assert!(dx.gfx_kernel(&vs, &ps, 32, 64, 64, true).is_ok());
        assert!(dx.poisoned.is_none());
        // A compute-opened Dx has no graphics objects.
        let cdx = open();
        assert_eq!(cdx.image(64, 64, ImageKind::Color).err().expect("reject").kind, ErrorKind::Internal);
    }

    /// Mismatched / malformed graphics jobs are validation errors: they never poison, a valid job still runs.
    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_gfx_validation_does_not_poison() {
        let mut dx = open_gfx();
        let (k, color, depth, rb) = gfx_rig(&dx, 64, 64);
        let wide = dx.image(128, 64, ImageKind::Color).unwrap();
        let small_rb = dx.buffer(64 * 64 * 4 - 4, BufKind::Device).unwrap();
        let push = gfx_push(64, 64);
        let ok = |dx: &mut Dx| dx.run_gfx(&gfx_job(&k, &color, &depth, &push, &rb, 2), T);
        assert!(ok(&mut dx).is_ok());
        assert_eq!(dx.run_gfx(&gfx_job(&k, &wide, &depth, &push, &rb, 2), T).unwrap_err().kind, ErrorKind::Internal);
        assert_eq!(dx.run_gfx(&gfx_job(&k, &depth, &color, &push, &rb, 2), T).unwrap_err().kind, ErrorKind::Internal);
        assert_eq!(dx.run_gfx(&gfx_job(&k, &color, &depth, &push[..28], &rb, 2), T).unwrap_err().kind, ErrorKind::Internal);
        assert_eq!(dx.run_gfx(&gfx_job(&k, &color, &depth, &push, &small_rb, 2), T).unwrap_err().kind, ErrorKind::Internal);
        assert_eq!(dx.run_gfx(&gfx_job(&k, &color, &depth, &push, &rb, 0), T).unwrap_err().kind, ErrorKind::Internal);
        assert!(dx.poisoned.is_none());
        assert!(ok(&mut dx).is_ok(), "a valid job still runs after rejected ones");
        // submit_wait poisoning after ExecuteCommandLists (Signal / SetEventOnCompletion failure) cannot be injected
        // on a live device; it is covered by review only.
    }

    fn open_rt() -> Dx {
        Dx::open_with(None, QueueNeed::RayQuery).expect("open D3D12 device (ray query)")
    }

    const TRI: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    const IDENT: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    fn two_instances() -> [AccelInstance; 2] {
        let mut moved = IDENT;
        moved[3] = 3.0;
        [AccelInstance { transform: IDENT, custom_index: 0 }, AccelInstance { transform: moved, custom_index: 1 }]
    }

    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_build_accel_and_rt_kernel() {
        let mut dx = open_rt();
        let accel = dx
            .build_accel(&Mesh { vertices: &TRI, indices: &[0, 1, 2] }, &two_instances(), T)
            .expect("build_accel");
        assert_eq!(accel.triangles(), 1);
        dx.rt_kernel(&crate::rt::TRACE, crate::rt::PUSH_BYTES, accel).expect("rt_kernel");
        assert!(dx.poisoned.is_none());
    }

    /// Bad inputs are validation errors (Internal / Config): they never poison, a valid build still works.
    #[test]
    #[ignore = "needs a D3D12 GPU"]
    fn live_build_accel_rejects_without_poison() {
        let mut dx = open_rt();
        let inst = two_instances();
        let good = Mesh { vertices: &TRI, indices: &[0, 1, 2] };
        let bad_custom = [AccelInstance { transform: IDENT, custom_index: 1 << 24 }];
        let cases: [(Mesh<'_>, &[AccelInstance]); 5] = [
            (Mesh { vertices: &TRI, indices: &[0, 1, 2] }, &[]),
            (Mesh { vertices: &TRI, indices: &[0, 1, 3] }, &inst),
            (Mesh { vertices: &TRI[..8], indices: &[0, 1, 2] }, &inst),
            (Mesh { vertices: &TRI, indices: &[0, 1] }, &inst),
            (Mesh { vertices: &TRI, indices: &[0, 1, 2] }, &bad_custom),
        ];
        for (i, (m, insts)) in cases.iter().enumerate() {
            let e = dx.build_accel(m, insts, T).err().unwrap_or_else(|| panic!("case {i} must fail"));
            assert!(matches!(e.kind, ErrorKind::Internal | ErrorKind::Config), "case {i}: {e}");
            assert!(dx.poisoned.is_none(), "case {i} poisoned");
            assert!(dx.build_accel(&good, &inst, T).is_ok(), "valid build after case {i}");
        }
        // A Compute-opened Dx has no ray-tracing support.
        let mut cdx = open();
        assert_eq!(cdx.build_accel(&good, &inst, T).err().expect("reject").kind, ErrorKind::Internal);
        let accel = dx.build_accel(&good, &inst, T).unwrap();
        assert_eq!(
            cdx.rt_kernel(&crate::rt::TRACE, crate::rt::PUSH_BYTES, accel).err().expect("reject").kind,
            ErrorKind::Internal
        );
    }

    fn create_kind(code: windows::core::HRESULT) -> WlError {
        create_err("D3D12CreateDevice", &windows::core::Error::from_hresult(code), "cannot run".to_string())
    }

    #[test]
    fn create_err_keeps_a_gpu_fault_or_out_of_memory() {
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_RESET;
        for code in [DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_RESET] {
            assert_eq!(create_kind(code).kind, ErrorKind::HardwareFault, "{code:?}");
        }
        assert_eq!(create_kind(E_OUTOFMEMORY).kind, ErrorKind::Resource);
    }

    #[test]
    fn create_err_classes_any_other_failure_as_unsupported() {
        use windows::Win32::Foundation::E_NOINTERFACE;
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_UNSUPPORTED;
        for code in [DXGI_ERROR_UNSUPPORTED, E_NOINTERFACE] {
            let e = create_kind(code);
            assert_eq!(e.kind, ErrorKind::Unsupported, "{code:?}");
            assert_eq!(e.message, "cannot run");
        }
    }
}
