//! Minimal Direct3D 12 compute layer (windows crate). With `vk`, the only module in this crate allowed to use
//! `unsafe`. M6c2a: device + identity, buffers, root-signature compute kernels, `run` / `transfer`. Graphics and
//! ray-tracing entry points are stubs until M6c2b.
//!
//! Vulkan-parity contracts (what generic code relies on):
//! * Every submit waits for its fence before returning; a timeout or device removal poisons the `Dx` (all later calls
//!   return the stored error). Validation errors never poison.
//! * Device buffers rest in COMMON between submits (they decay to it when the queue drains); each recording tracks
//!   transitions itself. Upload (GENERIC_READ) and Readback (COPY_DEST) buffers are never transitioned.
//! * `Job::zero` / `GfxJob::zero` / transfer zero are CopyBufferRegion loops from a zeroed upload chunk.
//! * `run` returns the GPU nanoseconds between the two timestamps that bracket the stress pass only; `None` if
//!   timestamps are unavailable or went backwards.
//! * Register convention (see `backend::Bind`): binding i -> SRV t<i> (Read) / UAV u<i> (ReadWrite), push constants
//!   -> root constants at b0; every resource is a root descriptor (no descriptor heaps).
use crate::backend::{
    self, AccelInstance, Bind, BufCopy, BufKind, Caps, GfxJob, GpuAccel, GpuBackend, GpuBuffer, ImageKind, Job, Mesh,
    Pass, QueueNeed, Shader,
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
    CloseHandle, E_OUTOFMEMORY, GetLastError, HANDLE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_DEVICE_HUNG,
    DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET, DXGI_ERROR_NOT_FOUND, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
    IDXGIAdapter1, IDXGIDevice, IDXGIFactory6,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, PCWSTR};
use workload_api::{ErrorKind, WlError};

/// Largest single zero-fill copy; also the size of the zeroed upload chunk.
const ZERO_CHUNK: u64 = 4 << 20;
/// How long `Dx::drop` waits for the queue to drain.
const DROP_WAIT: Duration = Duration::from_secs(10);
/// Mirrors vk::MAX_BINDINGS.
const MAX_BINDINGS: usize = 4;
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

/// An uninhabited type: the D3D12 backend has no images, graphics kernels or acceleration structures until M6c2b.
pub(crate) enum NotYet {}

impl GpuAccel for NotYet {
    fn triangles(&self) -> u64 {
        match *self {}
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
    /// None = timestamps unavailable.
    ts_freq: Option<u64>,
    zero_chunk: Buffer,
    ident: Ident,
    need: QueueNeed,
    debug: bool,
    info_queue: Option<ID3D12InfoQueue>,
    poisoned: Option<WlError>,
    in_flight: bool,
}

const _: fn() = || {
    fn s<T: Send>() {}
    s::<Dx>();
    s::<Buffer>();
    s::<Kernel>();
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

fn create_buffer(device: &ID3D12Device5, bytes: u64, kind: BufKind) -> Result<Buffer, WlError> {
    if bytes == 0 {
        return Err(internal("buffer: zero bytes"));
    }
    let (heap, flags, state) = match kind {
        BufKind::Device => (D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
        BufKind::Upload => (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ),
        BufKind::Readback => (D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST),
    };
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
    let res = res.ok_or_else(|| internal("CreateCommittedResource returned no resource"))?;
    // SAFETY: valid buffer resource.
    let va = unsafe { res.GetGPUVirtualAddress() };
    Ok(Buffer { res, va, bytes, kind })
}

/// Reads the NUL-terminated UTF-16 adapter name.
fn adapter_name(d: &DXGI_ADAPTER_DESC1) -> String {
    let n = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
    String::from_utf16_lossy(&d.Description[..n])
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

    /// Records one Pass. `ts` = (query heap, index of the query written before the first and after the last Dispatch).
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
        // whose state was transitioned above; `words` holds push_bytes/4 <= 32 values.
        unsafe {
            self.list.SetComputeRootSignature(&k.root);
            self.list.SetPipelineState(&k.pso);
            if k.push_bytes > 0 {
                let mut words = [0u32; 32];
                for (w, c) in words.iter_mut().zip(p.push.chunks_exact(4)) {
                    *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                self.list.SetComputeRoot32BitConstants(0, k.push_bytes / 4, words.as_ptr().cast::<c_void>(), 0);
            }
            for (i, b) in p.buffers.iter().enumerate() {
                let param = k.first_binding_param + i as u32;
                match k.bindings[i] {
                    Bind::Read => self.list.SetComputeRootShaderResourceView(param, b.va),
                    Bind::ReadWrite => self.list.SetComputeRootUnorderedAccessView(param, b.va),
                }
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
        }
        if let Some(h) = ts {
            // SAFETY: valid query heap with 2 timestamp slots.
            unsafe { self.list.EndQuery(h, D3D12_QUERY_TYPE_TIMESTAMP, 1) };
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
    /// layer) validation errors. A timeout or device error poisons.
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
        self.fence_value += 1;
        let value = self.fence_value;
        // SAFETY: valid queue and fence.
        unsafe { self.queue.Signal(&self.fence, value) }.map_err(|e| {
            let e = hr_err("ID3D12CommandQueue::Signal", &e);
            self.fail(e)
        })?;
        self.in_flight = true;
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

    fn wait_fence(&mut self, value: u64, timeout: Duration) -> Result<(), WlError> {
        // SAFETY: valid fence.
        if unsafe { self.fence.GetCompletedValue() } >= value {
            return Ok(());
        }
        // SAFETY: valid fence and an event handle owned by `self`; the event outlives the wait.
        unsafe { self.fence.SetEventOnCompletion(value, self.event.0) }.map_err(|e| {
            let e = hr_err("SetEventOnCompletion", &e);
            self.fail(e)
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
                format!("{}", unsafe { GetLastError().to_hresult().message() })
            } else {
                format!("wait result {}", w.0)
            };
            let e = WlError::new(ErrorKind::HardwareFault, format!("WaitForSingleObject failed: {detail}"));
            Err(self.poison(e))
        }
    }

    /// GPU nanoseconds between the two resolved timestamps of the finished submit.
    fn read_timestamps(&mut self) -> Result<Option<f64>, WlError> {
        let Some(freq) = self.ts_freq else { return Ok(None) };
        let mut ts = [0u64; 2];
        let range = D3D12_RANGE { Begin: 0, End: 16 };
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: the readback buffer is 16 bytes and the finished submit resolved two u64s into it; the mapping is
        // read inside [0, 16) and unmapped with an empty written range.
        unsafe {
            self.ts_readback.res.Map(0, Some(&range as *const D3D12_RANGE), Some(&mut p as *mut *mut c_void)).map_err(|e| {
                let e = hr_err("Map(timestamps)", &e);
                self.fail(e)
            })?;
            if p.is_null() {
                return Err(internal("Map(timestamps) returned null"));
            }
            std::ptr::copy_nonoverlapping(p.cast::<u8>(), ts.as_mut_ptr().cast::<u8>(), 16);
            self.ts_readback.res.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 } as *const D3D12_RANGE));
        }
        if ts[1] < ts[0] {
            return Ok(None);
        }
        Ok(Some((ts[1] - ts[0]) as f64 * 1e9 / freq as f64))
    }
}

impl GpuBackend for Dx {
    type Buffer = Buffer;
    type Kernel = Kernel;
    type Image = NotYet;
    type GfxKernel = NotYet;
    type Accel = NotYet;

    fn open_with(device: Option<u32>, need: QueueNeed) -> Result<Dx, WlError> {
        let mut debug = false;
        if std::env::var("STRESSBENCH_D3D12_DEBUG").as_deref() == Ok("1") {
            let mut dbg: Option<ID3D12Debug> = None;
            // SAFETY: valid out pointer; failure (no Graphics Tools) is ignored.
            if unsafe { D3D12GetDebugInterface(&mut dbg) }.is_ok() {
                if let Some(d) = &dbg {
                    // SAFETY: valid debug interface; must run before device creation.
                    unsafe { d.EnableDebugLayer() };
                    debug = true;
                }
            }
        }
        // SAFETY: plain factory creation.
        let factory: IDXGIFactory6 =
            unsafe { CreateDXGIFactory2(windows::Win32::Graphics::Dxgi::DXGI_CREATE_FACTORY_FLAGS(0)) }
                .map_err(|e| hr_err("CreateDXGIFactory2", &e))?;
        let mut adapters: Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = Vec::new();
        for i in 0.. {
            // SAFETY: valid factory; the index is probed until DXGI_ERROR_NOT_FOUND.
            let a = match unsafe {
                factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            } {
                Ok(a) => a,
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(e) => return Err(hr_err("EnumAdapterByGpuPreference", &e)),
            };
            // SAFETY: valid adapter.
            let d = unsafe { a.GetDesc1() }.map_err(|e| hr_err("IDXGIAdapter1::GetDesc1", &e))?;
            if d.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0 {
                adapters.push((a, d));
            }
        }
        if adapters.is_empty() {
            return Err(WlError::new(ErrorKind::Unsupported, "no hardware D3D12 adapter found"));
        }
        let index = device.unwrap_or(0);
        let Some((adapter, desc)) = adapters.get(index as usize) else {
            return Err(WlError::new(
                ErrorKind::Config,
                format!("device {index} out of range ({} D3D12 adapters)", adapters.len()),
            ));
        };
        let missing = |what: &str| {
            let kind = if device.is_some() { ErrorKind::Config } else { ErrorKind::Unsupported };
            WlError::new(kind, format!("D3D12 adapter {index} lacks {what}"))
        };

        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: valid adapter and out pointer.
        unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut dev) }
            .map_err(|e| WlError::new(ErrorKind::Unsupported, format!("D3D12CreateDevice (feature level 12_0): {e}")))?;
        let device5: ID3D12Device5 = dev
            .ok_or_else(|| internal("D3D12CreateDevice returned no device"))?
            .cast()
            .map_err(|e| WlError::new(ErrorKind::Unsupported, format!("ID3D12Device5 unavailable: {e}")))?;

        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        if check_feature(&device5, D3D12_FEATURE_SHADER_MODEL, &mut sm).is_err() || sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return Err(missing("shader model 6.6"));
        }
        if need == QueueNeed::RayQuery {
            let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            if check_feature(&device5, D3D12_FEATURE_D3D12_OPTIONS5, &mut o5).is_err()
                || o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0
            {
                return Err(missing("DXR tier 1.1 (inline ray queries)"));
            }
        }
        if need == QueueNeed::Graphics {
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if check_feature(&device5, D3D12_FEATURE_D3D12_OPTIONS, &mut o).is_err() || !o.OutputMergerLogicOp.as_bool() {
                return Err(missing("output-merger logic ops"));
            }
        }

        let qd = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: 0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY (all calls below): valid device; descriptors and out pointers live across each call.
        let queue: ID3D12CommandQueue =
            unsafe { device5.CreateCommandQueue(&qd) }.map_err(|e| hr_err("CreateCommandQueue", &e))?;
        let alloc: ID3D12CommandAllocator = unsafe { device5.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .map_err(|e| hr_err("CreateCommandAllocator", &e))?;
        let list: ID3D12GraphicsCommandList4 = unsafe {
            device5.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>)
        }
        .map_err(|e| hr_err("CreateCommandList", &e))?;
        unsafe { list.Close() }.map_err(|e| hr_err("ID3D12GraphicsCommandList::Close", &e))?;
        let fence: ID3D12Fence =
            unsafe { device5.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| hr_err("CreateFence", &e))?;
        // SAFETY: plain auto-reset, initially unsignaled, unnamed event.
        let event = Event(
            unsafe { CreateEventW(None, false, false, PCWSTR::null()) }
                .map_err(|e| WlError::new(ErrorKind::Resource, format!("CreateEventW: {e}")))?,
        );
        let qh = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 };
        let mut ts_heap: Option<ID3D12QueryHeap> = None;
        unsafe { device5.CreateQueryHeap(&qh, &mut ts_heap) }.map_err(|e| hr_err("CreateQueryHeap", &e))?;
        let ts_heap = ts_heap.ok_or_else(|| internal("CreateQueryHeap returned no heap"))?;
        let ts_readback = create_buffer(&device5, 16, BufKind::Readback)?;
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

        let luid_b = {
            let mut b = [0u8; 8];
            b[0..4].copy_from_slice(&desc.AdapterLuid.LowPart.to_le_bytes());
            b[4..8].copy_from_slice(&desc.AdapterLuid.HighPart.to_le_bytes());
            b
        };
        // SAFETY: valid adapter; the GUID pointer lives across the call.
        let umd_version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok().map(|v| {
            let v = v as u64;
            format!("{}.{}.{}.{}", v >> 48, (v >> 32) & 0xffff, (v >> 16) & 0xffff, v & 0xffff)
        });
        let ident = Ident {
            index,
            name: adapter_name(desc),
            vendor_id: desc.VendorId,
            device_id: desc.DeviceId,
            luid: luid_b,
            umd_version,
            pci: pci_address(desc.AdapterLuid),
        };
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
            ts_freq,
            zero_chunk,
            ident,
            need,
            debug,
            info_queue,
            poisoned: None,
            in_flight: false,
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
        let i = &self.ident;
        let pci = i.pci.map(|(d, b, dev, f)| format!("{d:08X}:{b:02X}:{dev:02X}.{f:X}"));
        let luid = i.luid.iter().map(|b| format!("{b:02x}")).collect::<String>();
        serde_json::json!({
            "kind": "gpu",
            "api": "d3d12",
            "name": i.name,
            "vendor_id": i.vendor_id,
            "device_id": i.device_id,
            "umd_version": i.umd_version,
            "d3d12_index": i.index,
            "pci_bus_id": pci,
            "luid": luid,
        })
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
        backend::check_dxil(code.dxil)?;
        let n = code.bindings.len();
        if n == 0 || n > MAX_BINDINGS {
            return Err(internal(format!("kernel: {n} bindings, must be 1..={MAX_BINDINGS}")));
        }
        if push_bytes % 4 != 0 || push_bytes > 128 {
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
        let rs = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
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
        let root: ID3D12RootSignature = unsafe { self.device.CreateRootSignature(0, bytes) }
            .map_err(|e| with(hr_err("CreateRootSignature", &e)))?;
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
        })
    }

    fn rt_kernel(&self, _code: &Shader, _push_bytes: u32, accel: Arc<NotYet>) -> Result<Kernel, WlError> {
        match *accel {}
    }

    fn image(&self, _w: u32, _h: u32, _kind: ImageKind) -> Result<NotYet, WlError> {
        Err(WlError::new(ErrorKind::Unsupported, "D3D12 images land in M6c2b"))
    }

    fn gfx_kernel(&self, _vs: &Shader, _ps: &Shader, _push_bytes: u32, _w: u32, _h: u32) -> Result<NotYet, WlError> {
        Err(WlError::new(ErrorKind::Unsupported, "D3D12 graphics kernels land in M6c2b"))
    }

    fn build_accel(
        &mut self,
        _mesh: &Mesh<'_>,
        _instances: &[AccelInstance],
        _timeout: Duration,
    ) -> Result<Arc<NotYet>, WlError> {
        Err(WlError::new(ErrorKind::Unsupported, "D3D12 acceleration structures land in M6c2b"))
    }

    fn run(&mut self, job: &Job<'_, Dx>, timeout: Duration) -> Result<Option<f64>, WlError> {
        self.check()?;
        self.validate_pass(&job.stress)?;
        if let Some(c) = &job.check {
            self.validate_pass(c)?;
            if std::ptr::eq(c.kernel, job.stress.kernel) {
                return Err(internal("check pass must use a different kernel than the stress pass"));
            }
        }
        Self::validate_transfers(job.zero, job.copies_in)?;
        Self::validate_transfers(&[], job.copies_out)?;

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
            // SAFETY: the heap has the two timestamps written above; the readback buffer is 16 bytes in COPY_DEST.
            unsafe {
                rec.list.ResolveQueryData(&self.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.ts_readback.res, 0);
            }
        }
        drop(rec);
        self.submit_wait(timeout)?;
        self.read_timestamps()
    }

    fn run_gfx(&mut self, job: &GfxJob<'_, Dx>, _timeout: Duration) -> Result<Option<f64>, WlError> {
        match *job.stress.color {}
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
}

/// Policy mirrors vk::Gpu: leaking a hung device is preferred over blocking forever. A poisoned Dx with a submit in
/// flight waits a bounded time on its fence and, if that times out, leaks the device and queue (extra COM references
/// that are never released). Otherwise it drains the queue before releasing anything.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{self, EqCheck, Report};

    const T: Duration = Duration::from_secs(10);
    const N: usize = 1000;

    fn open() -> Dx {
        Dx::open_with(None, QueueNeed::Compute).expect("open D3D12 device")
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
}
