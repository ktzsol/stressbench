//! Minimal Vulkan compute layer (ash, runtime-loaded). The only module in this crate allowed to use `unsafe`.
//!
//! Ownership: `Gpu`, `Buffer` and `Kernel` each hold an `Arc<Ctx>` (entry + instance + device), so the device outlives
//! every object created from it whatever the drop order. `Gpu::drop` waits for the device to go idle first; callers that
//! own a `Gpu` next to its buffers/kernels should declare the `Gpu` field first so it drops (and idles) first.
use ash::{Device, Entry, Instance, vk};
use crate::backend::{self, Caps, DisplayFrame, GpuAccel, GpuBackend, GpuBuffer, Shader, check_frame_times};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use workload_api::{ErrorKind, WlError};

pub(crate) use crate::backend::{AccelInstance, BufKind, ImageKind, Mesh, QueueNeed};

/// Maps a Vulkan result to the engine's error kinds.
pub(crate) fn vk_err(what: &str, r: vk::Result) -> WlError {
    match r {
        vk::Result::ERROR_DEVICE_LOST => WlError::new(ErrorKind::HardwareFault, "GPU reset (VK_ERROR_DEVICE_LOST)"),
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
            WlError::new(ErrorKind::Resource, format!("{what}: {r:?}"))
        }
        _ => WlError::new(ErrorKind::Internal, format!("{what}: {r:?}")),
    }
}

/// A failure of vkCreateInstance / vkCreateDevice: device loss and out-of-memory keep their kind (`vk_err`);
/// anything else means Vulkan or this device cannot run the workload (`unsupported` is that message).
fn create_err(what: &str, r: vk::Result, unsupported: String) -> WlError {
    let mapped = vk_err(what, r);
    match mapped.kind {
        ErrorKind::HardwareFault | ErrorKind::Resource => mapped,
        _ => WlError::new(ErrorKind::Unsupported, unsupported),
    }
}

/// Static facts about the chosen device.
#[derive(Debug, Clone)]
pub(crate) struct GpuInfo {
    /// Position in DXGI high-performance order, software adapters skipped (= the `device` param). Off Windows (no
    /// DXGI): position in vkEnumeratePhysicalDevices order.
    pub index: u32,
    /// VK_EXT_pci_bus_info (domain, bus, device, function); None if the extension is unsupported.
    pub pci: Option<(u32, u32, u32, u32)>,
    /// VkPhysicalDeviceIDProperties.deviceLUID when deviceLUIDValid.
    pub luid: Option<[u8; 8]>,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub api_version: u32,
    pub discrete: bool,
    pub timestamp_period_ns: f32,
    pub timestamp_valid_bits: u32,
    pub max_storage_buffer_range: u32,
    pub max_group_count_x: u32,
    /// VkPhysicalDeviceVulkan12Features.shaderFloat16 (enabled on the device when true).
    pub shader_float16: bool,
    /// VkPhysicalDeviceVulkan11Properties.maxMemoryAllocationSize.
    pub max_memory_allocation_size: u64,
    /// The device supports VK_EXT_memory_budget (live heap budget/usage via `Gpu::vram_budget`).
    pub memory_budget: bool,
    /// The chosen queue family has GRAPHICS.
    pub graphics_queue: bool,
    /// Vulkan13Features.dynamicRendering is supported and both the device and the instance are API >= 1.3.
    #[allow(dead_code)] // reported for diagnostics; the Graphics open already requires it
    pub dynamic_rendering: bool,
    /// limits.maxImageDimension2D.
    pub max_image_dimension_2d: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    /// Opened with `QueueNeed::RayQuery` (VK_KHR_ray_query + acceleration structures enabled).
    pub ray_query: bool,
    /// minAccelerationStructureScratchOffsetAlignment (0 unless `ray_query`).
    pub accel_scratch_align: u32,
    /// VkPhysicalDeviceAccelerationStructurePropertiesKHR.maxInstanceCount (0 unless `ray_query`).
    pub max_instance_count: u64,
    /// VkPhysicalDeviceAccelerationStructurePropertiesKHR.maxPrimitiveCount (0 unless `ray_query`).
    pub max_primitive_count: u64,
}

/// Live budget of the DEVICE_LOCAL heap that `Gpu::buffer(.., Device)` allocates from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VramBudget {
    pub heap_bytes: u64,
    /// Driver estimate of how much this process may allocate from the heap.
    pub budget_bytes: u64,
    /// Bytes this process currently uses in the heap.
    pub usage_bytes: u64,
}

/// How many validation messages are stored per drain (the rest are only counted).
const VALIDATION_KEEP: usize = 8;
/// Longest stored validation message, in chars.
const VALIDATION_MSG_CHARS: usize = 600;

/// Collects validation-layer ERROR messages for one instance. Shared by the messenger callback (via user_data) and Ctx.
#[derive(Default)]
struct ValidationSink {
    /// Every ERROR message, including ones not stored. Only modified under the `messages` lock.
    count: AtomicUsize,
    /// The first `VALIDATION_KEEP` messages since the last drain.
    messages: Mutex<Vec<String>>,
}

impl ValidationSink {
    /// Counts the message and stores it while fewer than `VALIDATION_KEEP` are held. Never panics.
    fn push(&self, msg: String) {
        let mut stored = self.messages.lock().unwrap_or_else(|p| p.into_inner());
        self.count.fetch_add(1, Ordering::SeqCst);
        if stored.len() < VALIDATION_KEEP {
            stored.push(msg);
        }
    }

    /// Takes the stored messages and the count since the last drain (resets both). None when the count was 0.
    fn drain(&self) -> Option<String> {
        let mut stored = self.messages.lock().unwrap_or_else(|p| p.into_inner());
        let count = self.count.swap(0, Ordering::SeqCst);
        if count == 0 {
            stored.clear();
            return None;
        }
        let msgs = std::mem::take(&mut *stored);
        let mut text = msgs.join(" | ");
        let more = count.saturating_sub(msgs.len());
        if more > 0 {
            text.push_str(&format!(" (+{more} more)"));
        }
        Some(text)
    }
}

/// Messenger state kept for the instance's lifetime (None unless validation is on).
struct Validation {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    sink: Arc<ValidationSink>,
}

/// VK_EXT_debug_utils callback: records validation ERRORs in the `ValidationSink` behind `user`. Always returns FALSE
/// (never aborts the call that triggered it) and never unwinds into the driver.
unsafe extern "system" fn validation_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    // A panic must never unwind across the FFI boundary; its result is deliberately ignored.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if user.is_null() || data.is_null() {
            return;
        }
        // GENERAL-type loader noise (stale ICD / implicit-layer manifests) must never fail a run.
        if !severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            || !types.contains(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
        {
            return;
        }
        // SAFETY: `data` is non-null and valid for the duration of the callback per the Vulkan spec; its string
        // pointers are null or NUL-terminated.
        let (id, text) = unsafe {
            let d = &*data;
            (d.message_id_name_as_c_str().map(|s| s.to_string_lossy().into_owned()), d.message_as_c_str())
        };
        let text = text.map_or_else(|| String::from("<no message>"), |s| s.to_string_lossy().into_owned());
        let full = match id {
            Some(id) if !id.is_empty() => format!("{id}: {text}"),
            _ => text,
        };
        let msg = match full.char_indices().nth(VALIDATION_MSG_CHARS) {
            Some((end, _)) => full[..end].to_owned(),
            None => full,
        };
        // SAFETY: `user` is the `Arc::as_ptr` of the `ValidationSink` registered with the messenger; the sink is also
        // held by `Validation`/`Ctx`, which outlive the instance and therefore every callback invocation.
        let sink = unsafe { &*(user as *const ValidationSink) };
        sink.push(msg);
    }));
    vk::FALSE
}

/// Dev-only opt-in: `STRESSBENCH_VK_VALIDATION=1` enables the Khronos validation layer plus a debug-utils messenger.
fn validation_requested() -> bool {
    std::env::var("STRESSBENCH_VK_VALIDATION").is_ok_and(|v| v == "1")
}

/// Instance + device, shared by everything created from them. Field order matters only through `Drop` below.
struct Ctx {
    /// Set by `Gpu::drop` when the device is hung: Buffer/Kernel drops then leak their handles instead of destroying
    /// objects the GPU may still be using. (`Ctx::drop` needs no check: the leaked Arc keeps the Ctx alive forever.)
    leak: AtomicBool,
    device: Device,
    instance: Instance,
    /// Validation messenger + sink (None unless validation was requested). Declared before `_entry` so the sink Arc
    /// outlives the instance-destroy callback (fields drop after `Ctx::drop`'s body).
    validation: Option<Validation>,
    _entry: Entry,
}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: the device and instance were created by this Ctx, every child object holds an Arc<Ctx> and has been
        // destroyed (or is being destroyed by its own Drop before this one runs), and they are destroyed once. The
        // messenger (if any) was created on this instance and is destroyed once, before the instance; the sink it
        // points to is held by `self.validation` until the fields drop, after the instance-destroy callback.
        unsafe {
            self.device.destroy_device(None);
            if let Some(v) = &self.validation {
                v.loader.destroy_debug_utils_messenger(v.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
        // Errors raised after the last submit (undestroyed objects etc.) would otherwise vanish.
        if let Some(text) = self.validation.as_ref().and_then(|v| v.sink.drain()) {
            // writeln! (not eprintln!) so a closed stderr cannot panic in a destructor.
            let _ = std::io::Write::write_fmt(
                &mut std::io::stderr(),
                format_args!("Vulkan validation errors at teardown: {text}\n"),
            );
        }
    }
}

pub(crate) struct Buffer {
    ctx: Arc<Ctx>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: u64,
    kind: BufKind,
    device_local: bool,
}

impl Buffer {
    /// True when the chosen memory type is DEVICE_LOCAL.
    pub(crate) fn device_local(&self) -> bool {
        self.device_local
    }

    /// Size the buffer was created with.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ctx.leak.load(Ordering::SeqCst) {
            // Hung device: leak the handles (see Gpu::drop).
            return;
        }
        // SAFETY: the handles belong to this device (kept alive by `ctx`); null handles are valid no-ops. The owner
        // declares its Gpu before its buffers, so Gpu::drop has already waited for the device to go idle (or set the
        // leak flag, handled above).
        unsafe {
            self.ctx.device.destroy_buffer(self.buffer, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

pub(crate) struct Kernel {
    ctx: Arc<Ctx>,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    bindings: u32,
    push_bytes: u32,
    /// The TLAS this kernel's descriptor set points at (kept alive for as long as the kernel).
    _accel: Option<Arc<Accel>>,
}

/// A device-built BLAS + TLAS pair. Handles are declared before the buffers that back them.
pub(crate) struct Accel {
    ctx: Arc<Ctx>,
    loader: ash::khr::acceleration_structure::Device,
    blas: vk::AccelerationStructureKHR,
    tlas: vk::AccelerationStructureKHR,
    #[allow(dead_code)] // owns the memory behind `blas`
    blas_buf: Buffer,
    #[allow(dead_code)] // owns the memory behind `tlas`
    tlas_buf: Buffer,
    triangles: u64,
}

impl Accel {
    /// Triangles in the (single) BLAS.
    pub(crate) fn triangles(&self) -> u64 {
        self.triangles
    }
}

impl Drop for Accel {
    fn drop(&mut self) {
        if self.ctx.leak.load(Ordering::SeqCst) {
            // Hung device: leak the handles (see Gpu::drop).
            return;
        }
        // SAFETY: the handles belong to this device (kept alive by `ctx`); null handles are valid no-ops. Gpu::drop has
        // already idled the device or set the leak flag (see Buffer). The TLAS is destroyed before the BLAS it
        // references; the backing buffers are dropped after this body runs.
        unsafe {
            self.loader.destroy_acceleration_structure(self.tlas, None);
            self.loader.destroy_acceleration_structure(self.blas, None);
        }
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if self.ctx.leak.load(Ordering::SeqCst) {
            // Hung device: leak the handles (see Gpu::drop).
            return;
        }
        // SAFETY: the handles belong to this device (kept alive by `ctx`); null handles are valid no-ops and the pool
        // frees its set. Gpu::drop has already idled the device or set the leak flag (see Buffer).
        unsafe {
            self.ctx.device.destroy_pipeline(self.pipeline, None);
            self.ctx.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.ctx.device.destroy_descriptor_pool(self.pool, None);
            self.ctx.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// A device-local 2D attachment image (1 mip, 1 layer, 1 sample) with its view.
pub(crate) struct Image {
    ctx: Arc<Ctx>,
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    kind: ImageKind,
    w: u32,
    h: u32,
}

impl Drop for Image {
    fn drop(&mut self) {
        if self.ctx.leak.load(Ordering::SeqCst) {
            // Hung device: leak the handles (see Gpu::drop).
            return;
        }
        // SAFETY: the handles belong to this device (kept alive by `ctx`); null handles are valid no-ops. Gpu::drop has
        // already idled the device or set the leak flag (see Buffer).
        unsafe {
            self.ctx.device.destroy_image_view(self.view, None);
            self.ctx.device.destroy_image(self.image, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

/// A graphics pipeline (vertex + fragment, dynamic rendering, no descriptor sets, push constants only).
pub(crate) struct GfxKernel {
    ctx: Arc<Ctx>,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    push_bytes: u32,
    w: u32,
    h: u32,
}

impl Drop for GfxKernel {
    fn drop(&mut self) {
        if self.ctx.leak.load(Ordering::SeqCst) {
            // Hung device: leak the handles (see Gpu::drop).
            return;
        }
        // SAFETY: the handles belong to this device (kept alive by `ctx`); null handles are valid no-ops. Gpu::drop has
        // already idled the device or set the leak flag (see Buffer).
        unsafe {
            self.ctx.device.destroy_pipeline(self.pipeline, None);
            self.ctx.device.destroy_pipeline_layout(self.pipeline_layout, None);
        }
    }
}

/// Most storage-buffer bindings a kernel may declare.
pub(crate) const MAX_BINDINGS: u32 = 4;

// The backend-neutral job types pinned to Vulkan, so `vk::Pass { .. }` / `vk::Job<'_>` keep compiling unchanged.
pub(crate) type BufCopy<'a> = backend::BufCopy<'a, Gpu>;
pub(crate) type Pass<'a> = backend::Pass<'a, Gpu>;
pub(crate) type Job<'a> = backend::Job<'a, Gpu>;
pub(crate) type GfxJob<'a> = backend::GfxJob<'a, Gpu>;

pub(crate) struct Gpu {
    ctx: Arc<Ctx>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    query: vk::QueryPool,
    mem: vk::PhysicalDeviceMemoryProperties,
    /// Physical device (a Copy handle; the instance lives in `ctx`), kept for live memory-budget queries.
    pd: vk::PhysicalDevice,
    info: GpuInfo,
    /// The requirement this device was opened with (graphics features are enabled only for `Graphics`).
    need: QueueNeed,
    /// Queue family of `queue` (the swapchain surface is checked against it).
    #[cfg_attr(not(windows), allow(dead_code))] // read by the Windows-only display code
    family: u32,
    /// Opened with `open_present` (surface + swapchain extensions enabled, Win32-presentation-capable family).
    #[cfg_attr(not(windows), allow(dead_code))] // read by the Windows-only display code
    present: bool,
    /// VK_KHR_acceleration_structure entry points; `Some` only for `QueueNeed::RayQuery`.
    accel: Option<ash::khr::acceleration_structure::Device>,
    timestamps: bool,
    /// Per-frame GPU ns of the last `run` / `run_gfx` that asked for them (see `GpuBackend::frame_ns`).
    frame_ns: Vec<f64>,
    poisoned: Option<WlError>,
    /// True between a successful vkQueueSubmit and a successful fence wait.
    in_flight: bool,
}

/// How long `Gpu::drop` waits for a submit that was in flight when the Gpu was poisoned. Longer than the Windows TDR
/// default (2 s), so a recoverable hang has been reset by then.
const DROP_WAIT: Duration = Duration::from_secs(10);

// SAFETY: every Vulkan handle here is used from one thread at a time (the Gpu is owned by a single workload and all
// mutating calls take &mut self or externally synchronised objects), and the device/instance are only destroyed
// when the last Arc<Ctx> drops.
unsafe impl Send for Gpu {}
// SAFETY: see Gpu; Buffer only holds handles plus an Arc<Ctx> and is never used concurrently by the workload.
unsafe impl Send for Buffer {}
// SAFETY: see Gpu.
unsafe impl Send for Kernel {}
// SAFETY: see Gpu; Accel only holds handles, function pointers and an Arc<Ctx> and is never used concurrently.
unsafe impl Send for Accel {}
// SAFETY: see Gpu; Image only holds handles plus an Arc<Ctx> and is never used concurrently by the workload.
unsafe impl Send for Image {}
// SAFETY: see Gpu.
unsafe impl Send for GfxKernel {}

fn load_entry() -> Result<Entry, WlError> {
    // SAFETY: Entry::load dlopens the system Vulkan loader; the loader is a trusted system component.
    unsafe { Entry::load() }
        .map_err(|e| WlError::new(ErrorKind::Unsupported, format!("Vulkan loader (vulkan-1.dll) not found: {e}")))
}

/// `pd`'s deviceLUID when Vulkan reports it as valid; None for a device without one (never matched to a DXGI adapter).
#[cfg(windows)]
fn physical_device_luid(instance: &Instance, pd: vk::PhysicalDevice, device_api: u32) -> Option<[u8; 8]> {
    // The instance is created with API >= 1.2, so the 1.1 entry point exists; a device below 1.1 has no LUID query.
    if device_api < vk::make_api_version(0, 1, 1, 0) {
        return None;
    }
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
    // SAFETY: `pd` came from enumerate_physical_devices on `instance`, which was created with API >= 1.2, and `pd`
    // reports API >= 1.1 (checked above), so vkGetPhysicalDeviceProperties2 is valid; the chained
    // VkPhysicalDeviceIDProperties has the right sType and outlives the call.
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    (id_props.device_luid_valid != 0).then_some(id_props.device_luid)
}

/// Why `pick_by_luid` found no device.
#[cfg(any(windows, test))]
#[derive(Debug, PartialEq, Eq)]
enum PickErr {
    /// The `device` index is not below the number of DXGI adapters.
    OutOfRange { n: usize },
    /// No Vulkan device matches the adapter(s) (an invalid Vulkan LUID never matches).
    NoVulkan,
    /// The explicitly chosen GPU has Vulkan devices, but none is usable; carries the first matching candidate.
    Unusable(usize),
}

/// Maps the `device` param (an index in DXGI high-performance order; None = the first GPU that works) to a Vulkan
/// candidate. `dxgi` holds the adapter LUIDs in DXGI order; `cands` holds, per Vulkan physical device, its LUID (None
/// when invalid) and whether it is usable for the workload. Several Vulkan devices may share one LUID (a layered ICD):
/// the first usable one wins. Returns (candidate index, unified index = the DXGI index).
#[cfg(any(windows, test))]
fn pick_by_luid(
    dxgi: &[[u8; 8]],
    cands: &[(Option<[u8; 8]>, bool)],
    device: Option<u32>,
) -> Result<(usize, u32), PickErr> {
    // (candidate index, usable) of every Vulkan device with this LUID, in Vulkan order.
    let matching = |luid: &[u8; 8]| -> Vec<(usize, bool)> {
        cands.iter().enumerate().filter(|(_, c)| c.0.as_ref() == Some(luid)).map(|(ci, c)| (ci, c.1)).collect()
    };
    let first_usable = |m: &[(usize, bool)]| m.iter().find(|(_, usable)| *usable).map(|&(ci, _)| ci);
    match device {
        Some(i) => {
            let luid = dxgi.get(i as usize).ok_or(PickErr::OutOfRange { n: dxgi.len() })?;
            let m = matching(luid);
            let first = m.first().ok_or(PickErr::NoVulkan)?.0;
            first_usable(&m).map(|ci| (ci, i)).ok_or(PickErr::Unusable(first))
        }
        None => dxgi
            .iter()
            .enumerate()
            .find_map(|(i, luid)| first_usable(&matching(luid)).map(|ci| (ci, u32::try_from(i).unwrap_or(u32::MAX))))
            .ok_or(PickErr::NoVulkan),
    }
}

fn compute_family(props: &[vk::QueueFamilyProperties]) -> Option<u32> {
    let find = |only_compute: bool| {
        props.iter().position(|p| {
            p.queue_count > 0
                && p.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && (!only_compute || !p.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        })
    };
    find(true).or_else(|| find(false)).and_then(|i| u32::try_from(i).ok())
}

/// First graphics+compute family that can present to a Win32 window (visible mode).
fn present_family(
    entry: &Entry,
    instance: &Instance,
    pd: vk::PhysicalDevice,
    props: &[vk::QueueFamilyProperties],
) -> Option<u32> {
    let win32 = ash::khr::win32_surface::Instance::new(entry, instance);
    props.iter().enumerate().find_map(|(i, p)| {
        let i = u32::try_from(i).ok()?;
        let ok = p.queue_count > 0
            && p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            && p.queue_flags.contains(vk::QueueFlags::COMPUTE)
            // SAFETY: `pd` came from enumerate_physical_devices on `instance`, which has VK_KHR_win32_surface enabled
            // (visible mode only), and `i` is a valid queue family index of `pd`.
            && unsafe { win32.get_physical_device_win32_presentation_support(pd, i) };
        ok.then_some(i)
    })
}

fn graphics_family(props: &[vk::QueueFamilyProperties]) -> Option<u32> {
    props
        .iter()
        .position(|p| {
            p.queue_count > 0
                && p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && p.queue_flags.contains(vk::QueueFlags::COMPUTE)
        })
        .and_then(|i| u32::try_from(i).ok())
}

/// First memory type allowed by `bits` that has all of `want` and none of `avoid`.
fn pick_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    want: vk::MemoryPropertyFlags,
    avoid: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..mem.memory_type_count).find(|&i| {
        let f = mem.memory_types[i as usize].property_flags;
        bits & (1 << i) != 0 && f.contains(want) && !f.intersects(avoid)
    })
}

impl Gpu {
    /// `None` picks the first GPU that can run a compute workload: in Windows high-performance (DXGI) order on
    /// Windows, else the first discrete GPU with a compute queue, else the first device with one.
    pub(crate) fn open(device: Option<u32>) -> Result<Gpu, WlError> {
        Self::open_with(device, QueueNeed::Compute)
    }

    /// Like `open`, with the queue/feature requirement of the workload (see `QueueNeed`).
    pub(crate) fn open_with(device: Option<u32>, need: QueueNeed) -> Result<Gpu, WlError> {
        Self::open_inner(device, need, validation_requested(), false)
    }

    /// Like `open_with`, but the device can present to a Win32 window (visible mode): the instance gets VK_KHR_surface +
    /// VK_KHR_win32_surface, the device VK_KHR_swapchain, and the queue family is a graphics+compute family that
    /// supports Win32 presentation, whatever `need` is. Errors are Unsupported with a "visible mode: " message.
    pub(crate) fn open_present(device: Option<u32>, need: QueueNeed) -> Result<Gpu, WlError> {
        Self::open_inner(device, need, validation_requested(), true)
    }

    /// `open_with` with the validation switch passed in (tests use it instead of the process-wide env var).
    pub(crate) fn open_inner(
        device: Option<u32>,
        need: QueueNeed,
        validate: bool,
        present: bool,
    ) -> Result<Gpu, WlError> {
        if need == QueueNeed::Hybrid {
            return Err(WlError::new(ErrorKind::Unsupported, "this workload needs Direct3D 12"));
        }
        #[cfg(not(windows))]
        if present {
            return Err(WlError::new(ErrorKind::Unsupported, "visible mode needs Windows"));
        }
        let entry = load_entry()?;
        let v12 = vk::make_api_version(0, 1, 2, 0);
        let v13 = vk::make_api_version(0, 1, 3, 0);
        // SAFETY: plain query on a loaded entry; an old loader without vkEnumerateInstanceVersion reports Ok(None).
        let loader_version = unsafe { entry.try_enumerate_instance_version() }.ok().flatten().unwrap_or(v12);
        let inst_version = if loader_version >= v13 { v13 } else { v12 };
        let app = vk::ApplicationInfo::default().api_version(inst_version);
        // Dev-only opt-in (`validate`, normally STRESSBENCH_VK_VALIDATION=1): the Khronos validation layer plus a
        // VK_EXT_debug_utils messenger. Declared before the guard below so the sink drops after the instance.
        let sink = Arc::new(ValidationSink::default());
        let msgr_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
            .pfn_user_callback(Some(validation_callback))
            .user_data(Arc::as_ptr(&sink) as *mut std::ffi::c_void);
        // A copy chained into the InstanceCreateInfo covers vkCreateInstance/vkDestroyInstance.
        let mut msgr_chain = msgr_info;
        let layer_names = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        // Instance extensions to enable: surface + win32_surface (visible mode), debug_utils (validation).
        let mut ext_names: Vec<*const std::ffi::c_char> = Vec::new();
        if present {
            // SAFETY: plain query on a loaded entry; an error is treated as "no extensions".
            let have = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
            for want in [ash::khr::surface::NAME, ash::khr::win32_surface::NAME] {
                if !have.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == want)) {
                    return Err(WlError::new(
                        ErrorKind::Unsupported,
                        format!("visible mode: Vulkan loader lacks {}", want.to_string_lossy()),
                    ));
                }
                ext_names.push(want.as_ptr());
            }
        }
        let mut create = vk::InstanceCreateInfo::default().application_info(&app);
        if validate {
            // SAFETY: plain query on a loaded entry; an error is treated as "no layers".
            let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
            let has_layer =
                layers.iter().any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == c"VK_LAYER_KHRONOS_validation"));
            // SAFETY: plain queries on a loaded entry (the second one names the layer, which may provide the extension
            // itself); an error is treated as "no extensions".
            let (own, from_layer) = unsafe {
                (
                    entry.enumerate_instance_extension_properties(None).unwrap_or_default(),
                    entry
                        .enumerate_instance_extension_properties(Some(c"VK_LAYER_KHRONOS_validation"))
                        .unwrap_or_default(),
                )
            };
            let has_ext = own
                .iter()
                .chain(from_layer.iter())
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ash::ext::debug_utils::NAME));
            if !has_layer || !has_ext {
                // Config, not Unsupported: the suite skips optional steps on Unsupported, which would turn a requested
                // validation run into a silent false pass.
                return Err(WlError::new(
                    ErrorKind::Config,
                    "STRESSBENCH_VK_VALIDATION=1 but VK_LAYER_KHRONOS_validation (with VK_EXT_debug_utils) is not \
                     installed; install the LunarG Vulkan SDK or point VK_ADD_LAYER_PATH at the layer's JSON",
                ));
            }
            ext_names.push(ash::ext::debug_utils::NAME.as_ptr());
            create = create.enabled_layer_names(&layer_names).push_next(&mut msgr_chain);
        }
        create = create.enabled_extension_names(&ext_names);
        // SAFETY: `create` and everything it points to (layer/extension names, the chained messenger info whose
        // user_data is the sink kept alive by `sink`) outlive the call; the only layer and extension requested (when
        // any) were listed as installed above.
        let instance = unsafe { entry.create_instance(&create, None) }.map_err(|e| match e {
            vk::Result::ERROR_INCOMPATIBLE_DRIVER => {
                WlError::new(ErrorKind::Unsupported, "no Vulkan 1.2 driver available (VK_ERROR_INCOMPATIBLE_DRIVER)")
            }
            other => create_err("vkCreateInstance", other, format!("vkCreateInstance: {other:?}")),
        })?;
        let validation = if validate {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            // SAFETY: valid instance created with VK_EXT_debug_utils enabled; `msgr_info` and its user_data (the sink,
            // also held by the returned `Validation`) are valid for the call and the messenger's lifetime.
            match unsafe { loader.create_debug_utils_messenger(&msgr_info, None) } {
                Ok(messenger) => Some(Validation { loader, messenger, sink: Arc::clone(&sink) }),
                Err(e) => {
                    // SAFETY: the instance has no children yet.
                    unsafe { instance.destroy_instance(None) };
                    return Err(vk_err("vkCreateDebugUtilsMessengerEXT", e));
                }
            }
        } else {
            None
        };
        // From here the instance is owned by `ctx_pre` so early returns destroy it.
        struct InstanceGuard(Option<(Entry, Instance, Option<Validation>)>);
        impl Drop for InstanceGuard {
            fn drop(&mut self) {
                if let Some((_, i, v)) = self.0.take() {
                    // SAFETY: the instance has no children left when the guard drops on an error path; the messenger
                    // (if any) belongs to it and is destroyed first.
                    unsafe {
                        if let Some(v) = &v {
                            v.loader.destroy_debug_utils_messenger(v.messenger, None);
                        }
                        i.destroy_instance(None);
                    }
                }
            }
        }
        let entry_for_surface = entry.clone();
        let mut guard = InstanceGuard(Some((entry, instance, validation)));
        let instance =
            guard.0.as_ref().map(|(_, i, _)| i.clone()).ok_or_else(|| WlError::new(ErrorKind::Internal, "instance"))?;

        // SAFETY: valid instance handle.
        let devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| WlError::new(ErrorKind::Unsupported, format!("vkEnumeratePhysicalDevices: {e:?}")))?;
        if devices.is_empty() {
            return Err(WlError::new(ErrorKind::Unsupported, "no Vulkan physical device found"));
        }
        // (physical device, properties, queue family, has the device extensions `need` requires, can present: always
        // true unless `present`, where it needs a Win32-presentation-capable family and VK_KHR_swapchain)
        type Candidate = (vk::PhysicalDevice, vk::PhysicalDeviceProperties, u32, bool, bool);
        let mut candidates: Vec<Candidate> = Vec::new();
        for &pd in &devices {
            // SAFETY: `pd` came from enumerate_physical_devices on this instance.
            let (props, qprops) = unsafe {
                (instance.get_physical_device_properties(pd), instance.get_physical_device_queue_family_properties(pd))
            };
            let win_family = if present { present_family(&entry_for_surface, &instance, pd, &qprops) } else { None };
            let family = if present {
                // Visible mode: graphics+compute family with Win32 presentation (fall back to any graphics+compute
                // family only to tell "no such queue" from "cannot present" in the error).
                win_family.or_else(|| graphics_family(&qprops))
            } else {
                match need {
                    QueueNeed::Compute | QueueNeed::RayQuery => compute_family(&qprops),
                    // Hybrid never gets this far (refused at the top of `open_inner`).
                    QueueNeed::Graphics | QueueNeed::Hybrid => graphics_family(&qprops),
                }
            };
            // SAFETY: `pd` came from enumerate_physical_devices on this instance; an enumeration error is treated as
            // "extensions unsupported".
            let dev_exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let has_dev_ext =
                |want: &std::ffi::CStr| dev_exts.iter().any(|x| x.extension_name_as_c_str().is_ok_and(|n| n == want));
            let exts_ok = need != QueueNeed::RayQuery
                || [
                    ash::khr::acceleration_structure::NAME,
                    ash::khr::ray_query::NAME,
                    ash::khr::deferred_host_operations::NAME,
                ]
                .iter()
                .all(|want| has_dev_ext(want));
            let present_ok = !present || (win_family.is_some() && has_dev_ext(ash::khr::swapchain::NAME));
            candidates.push((pd, props, family.unwrap_or(u32::MAX), exts_ok, present_ok));
        }
        let usable = |c: &Candidate| {
            c.4 && match need {
                QueueNeed::Compute => c.2 != u32::MAX && c.1.api_version >= v12,
                QueueNeed::Graphics => c.2 != u32::MAX && c.1.api_version >= v13 && inst_version >= v13,
                QueueNeed::RayQuery => c.2 != u32::MAX && c.1.api_version >= v12 && c.3,
                QueueNeed::Hybrid => false,
            }
        };
        // Why candidate `c` cannot run `need` (an explicitly chosen device that is unusable).
        let unusable_reason = |i: usize, c: &Candidate| {
            if present {
                if c.2 == u32::MAX {
                    return WlError::new(
                        ErrorKind::Unsupported,
                        format!("visible mode: GPU {i} has no graphics+compute queue"),
                    );
                }
                if !c.4 {
                    return WlError::new(
                        ErrorKind::Unsupported,
                        format!("visible mode: GPU {i} cannot present to a window"),
                    );
                }
            }
            if need == QueueNeed::RayQuery && c.2 != u32::MAX && c.1.api_version >= v12 && !c.3 {
                return WlError::new(
                    ErrorKind::Unsupported,
                    format!("device {i} lacks VK_KHR_ray_query/acceleration_structure"),
                );
            }
            let msg = match need {
                QueueNeed::Compute | QueueNeed::RayQuery => {
                    format!("device {i} has no compute queue or does not support Vulkan 1.2")
                }
                QueueNeed::Graphics => format!("device {i} has no graphics queue or does not support Vulkan 1.3"),
                QueueNeed::Hybrid => "this workload needs Direct3D 12".to_string(),
            };
            WlError::new(ErrorKind::Unsupported, msg)
        };
        let none_usable = || {
            if present {
                return WlError::new(
                    ErrorKind::Unsupported,
                    "visible mode: no Vulkan GPU that can present to a window found",
                );
            }
            WlError::new(
                ErrorKind::Unsupported,
                match need {
                    QueueNeed::Compute => "no Vulkan 1.2 device with a compute queue found",
                    QueueNeed::Graphics => "no Vulkan 1.3 device with a graphics queue found",
                    QueueNeed::RayQuery => "no Vulkan 1.2 device with a compute queue and VK_KHR_ray_query found",
                    QueueNeed::Hybrid => "this workload needs Direct3D 12",
                },
            )
        };
        // The `device` index is the position in Windows high-performance (DXGI) order, the same in both APIs: each
        // DXGI adapter is matched to its Vulkan physical device by LUID.
        #[cfg(windows)]
        let (index, chosen) = {
            let dxgi = crate::d3d12::hw_adapter_luids()?;
            let cands: Vec<(Option<[u8; 8]>, bool)> =
                candidates.iter().map(|c| (physical_device_luid(&instance, c.0, c.1.api_version), usable(c))).collect();
            match pick_by_luid(&dxgi, &cands, device) {
                Ok((ci, unified)) => (unified as usize, candidates[ci]),
                Err(PickErr::OutOfRange { n }) => {
                    let i = device.unwrap_or(0);
                    return Err(WlError::new(ErrorKind::Config, format!("no GPU at index {i} ({n} found)")));
                }
                Err(PickErr::NoVulkan) => {
                    return Err(match device {
                        Some(i) => WlError::new(ErrorKind::Unsupported, format!("GPU {i} has no Vulkan device")),
                        None => none_usable(),
                    });
                }
                Err(PickErr::Unusable(ci)) => {
                    return Err(unusable_reason(device.unwrap_or(0) as usize, &candidates[ci]));
                }
            }
        };
        #[cfg(not(windows))]
        let (index, chosen) = match device {
            Some(i) => {
                let c = candidates.get(i as usize).ok_or_else(|| {
                    WlError::new(ErrorKind::Config, format!("device {i} out of range ({} Vulkan devices)", devices.len()))
                })?;
                if !usable(c) {
                    return Err(unusable_reason(i as usize, c));
                }
                (i as usize, *c)
            }
            None => {
                let i = candidates
                    .iter()
                    .position(|c| usable(c) && c.1.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
                    .or_else(|| candidates.iter().position(usable))
                    .ok_or_else(none_usable)?;
                (i, candidates[i])
            }
        };
        let (pd, props, family, _, _) = chosen;
        // SAFETY: valid physical device of this instance. An enumeration error is treated as "extensions unsupported".
        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
        let has_ext = |name: &std::ffi::CStr| {
            exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let has_pci = has_ext(vk::EXT_PCI_BUS_INFO_NAME);
        let memory_budget = has_ext(vk::EXT_MEMORY_BUDGET_NAME);
        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        let mut v11_props = vk::PhysicalDeviceVulkan11Properties::default();
        let mut pci_props = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props).push_next(&mut v11_props);
        if has_pci {
            // Only chained when the device extension is supported; querying needs no device extension enabled.
            p2 = p2.push_next(&mut pci_props);
        }
        // SAFETY: `pd` belongs to `instance`, which was created with API >= 1.2 and `pd` supports >= 1.2 (filtered by
        // `usable`), so the 1.1 entry point is valid; the chained structs outlive the call and have the right sTypes.
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        let pci = has_pci
            .then_some((pci_props.pci_domain, pci_props.pci_bus, pci_props.pci_device, pci_props.pci_function));
        let luid = (id_props.device_luid_valid != 0).then_some(id_props.device_luid);
        // SAFETY: valid physical device of this instance; the queue family properties are re-read for the chosen one.
        let (qprops, mem) = unsafe {
            (
                instance.get_physical_device_queue_family_properties(pd),
                instance.get_physical_device_memory_properties(pd),
            )
        };
        let has13 = props.api_version >= v13 && inst_version >= v13;
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut f_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
        if has13 {
            // Only chained when both the instance and the device are 1.3 (the struct is a 1.3 core type).
            f2 = f2.push_next(&mut f13);
        }
        if need == QueueNeed::RayQuery {
            // Only chained for RayQuery: `usable` verified the device supports both extensions.
            f2 = f2.push_next(&mut f_as).push_next(&mut f_rq);
        }
        // SAFETY: `pd` belongs to `instance` (API >= 1.2) and supports >= 1.2 (filtered by `usable`), so the 1.1 entry
        // point is valid; the chained Vulkan12Features (Vulkan13Features, only when instance and device are both 1.3;
        // the acceleration-structure and ray-query feature structs, only for RayQuery, whose extensions `usable`
        // verified) outlive the call and have the right sTypes.
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        let logic_op = f2.features.logic_op != 0;
        let shader_float16 = f12.shader_float16 != 0;
        let dynamic_rendering = has13 && f13.dynamic_rendering != 0;
        let mut ray_query = false;
        let mut accel_scratch_align = 0u32;
        let (mut max_instance_count, mut max_primitive_count) = (0u64, 0u64);
        if need == QueueNeed::RayQuery {
            if f_as.acceleration_structure == 0 {
                return Err(WlError::new(ErrorKind::Unsupported, "device lacks accelerationStructure"));
            }
            if f_rq.ray_query == 0 {
                return Err(WlError::new(ErrorKind::Unsupported, "device lacks rayQuery"));
            }
            if f12.buffer_device_address == 0 {
                return Err(WlError::new(ErrorKind::Unsupported, "device lacks bufferDeviceAddress"));
            }
            let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut ap2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
            // SAFETY: as for the features query above; VK_KHR_acceleration_structure is supported (`usable`) and the
            // chained struct has the right sType and outlives the call. Property queries need no enabled extension.
            unsafe { instance.get_physical_device_properties2(pd, &mut ap2) };
            ray_query = true;
            accel_scratch_align = as_props.min_acceleration_structure_scratch_offset_alignment;
            max_instance_count = as_props.max_instance_count;
            max_primitive_count = as_props.max_primitive_count;
        }
        if need == QueueNeed::Graphics {
            if !dynamic_rendering {
                return Err(WlError::new(ErrorKind::Unsupported, "device lacks dynamicRendering"));
            }
            if !logic_op {
                return Err(WlError::new(ErrorKind::Unsupported, "device lacks logicOp"));
            }
        }
        let valid_bits = qprops[family as usize].timestamp_valid_bits;
        let timestamps = valid_bits > 0 && props.limits.timestamp_period > 0.0;
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from("unknown"));
        let info = GpuInfo {
            index: u32::try_from(index).unwrap_or(u32::MAX),
            pci,
            luid,
            name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            api_version: props.api_version,
            discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
            timestamp_period_ns: props.limits.timestamp_period,
            timestamp_valid_bits: valid_bits,
            max_storage_buffer_range: props.limits.max_storage_buffer_range,
            max_group_count_x: props.limits.max_compute_work_group_count[0],
            shader_float16,
            max_memory_allocation_size: v11_props.max_memory_allocation_size,
            memory_budget,
            graphics_queue: qprops[family as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS),
            dynamic_rendering,
            max_image_dimension_2d: props.limits.max_image_dimension2_d,
            max_framebuffer_width: props.limits.max_framebuffer_width,
            max_framebuffer_height: props.limits.max_framebuffer_height,
            ray_query,
            accel_scratch_align,
            max_instance_count,
            max_primitive_count,
        };

        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let mut en12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(shader_float16);
        if need == QueueNeed::RayQuery {
            en12 = en12.buffer_device_address(true);
        }
        let mut en13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let enabled = vk::PhysicalDeviceFeatures::default().logic_op(true);
        let mut en_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut en_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut dev_ext_names: Vec<*const std::ffi::c_char> = Vec::new();
        if need == QueueNeed::RayQuery {
            dev_ext_names.extend([
                ash::khr::acceleration_structure::NAME.as_ptr(),
                ash::khr::ray_query::NAME.as_ptr(),
                ash::khr::deferred_host_operations::NAME.as_ptr(),
            ]);
        }
        if present {
            dev_ext_names.push(ash::khr::swapchain::NAME.as_ptr());
        }
        let mut dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).push_next(&mut en12);
        if need == QueueNeed::Graphics {
            // pEnabledFeatures is valid here because no PhysicalDeviceFeatures2 is chained.
            dinfo = dinfo.push_next(&mut en13).enabled_features(&enabled);
        }
        if need == QueueNeed::RayQuery {
            dinfo = dinfo.push_next(&mut en_as).push_next(&mut en_rq);
        }
        dinfo = dinfo.enabled_extension_names(&dev_ext_names);
        // SAFETY: `pd` is a physical device of `instance`; create info, the chained Vulkan12Features and (Graphics
        // only) Vulkan13Features (dynamicRendering) and logicOp, or (RayQuery only) bufferDeviceAddress,
        // accelerationStructure, rayQuery, the extension names (RayQuery's three, and VK_KHR_swapchain when `present`;
        // all supported, as queried above) and the arrays they point to outlive the call.
        let device_h = unsafe { instance.create_device(pd, &dinfo, None) }
            .map_err(|e| create_err("vkCreateDevice", e, format!("vkCreateDevice: {e:?}")))?;
        let (entry, instance, validation) =
            guard.0.take().ok_or_else(|| WlError::new(ErrorKind::Internal, "instance guard"))?;
        let ctx =
            Arc::new(Ctx { leak: AtomicBool::new(false), device: device_h, instance, validation, _entry: entry });
        let accel = (need == QueueNeed::RayQuery)
            .then(|| ash::khr::acceleration_structure::Device::new(&ctx.instance, &ctx.device));
        // SAFETY: family index was validated to have at least one queue and the device was created with one.
        let queue = unsafe { ctx.device.get_device_queue(family, 0) };
        let mut gpu = Gpu {
            ctx,
            queue,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            query: vk::QueryPool::null(),
            mem,
            pd,
            info,
            need,
            family,
            present,
            accel,
            timestamps,
            frame_ns: Vec::new(),
            poisoned: None,
            in_flight: false,
        };
        let d = gpu.ctx.device.clone();
        let pinfo = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid device; create infos outlive the calls. Handles are stored in `gpu` right away so its Drop
        // cleans up on any later error.
        gpu.pool = unsafe { d.create_command_pool(&pinfo, None) }.map_err(|e| vk_err("vkCreateCommandPool", e))?;
        let ainfo = vk::CommandBufferAllocateInfo::default()
            .command_pool(gpu.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: as above; the pool was just created.
        let cmds = unsafe { d.allocate_command_buffers(&ainfo) }.map_err(|e| vk_err("vkAllocateCommandBuffers", e))?;
        gpu.cmd = cmds[0];
        // SAFETY: as above.
        gpu.fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| vk_err("vkCreateFence", e))?;
        if gpu.timestamps {
            let qinfo = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(backend::MAX_TIMED_FRAMES + 1);
            // SAFETY: as above.
            gpu.query =
                unsafe { d.create_query_pool(&qinfo, None) }.map_err(|e| vk_err("vkCreateQueryPool", e))?;
        }
        Ok(gpu)
    }

    pub(crate) fn info(&self) -> &GpuInfo {
        &self.info
    }

    pub(crate) fn has_timestamps(&self) -> bool {
        self.timestamps
    }

    /// Live budget and usage of the heap behind the first DEVICE_LOCAL memory type, which is the type `buffer(.., Device)`
    /// picks on common drivers (a documented approximation: a buffer whose memory_type_bits exclude that type would
    /// use another one). Queried at every call. `None` when there is no such type or VK_EXT_memory_budget is missing.
    pub(crate) fn vram_budget(&self) -> Option<VramBudget> {
        if !self.info.memory_budget {
            return None;
        }
        let t = pick_type(&self.mem, u32::MAX, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?;
        let h = self.mem.memory_types[t as usize].heap_index as usize;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: `pd` belongs to the instance in `ctx` (API >= 1.2, so the 1.1 entry point is valid); this is a
        // physical-device-level query that needs no enabled device extension, VK_EXT_memory_budget is supported
        // (`info.memory_budget`), and the chained struct has the right sType and outlives the call.
        unsafe { self.ctx.instance.get_physical_device_memory_properties2(self.pd, &mut mp2) };
        let heap_bytes = mp2.memory_properties.memory_heaps[h].size;
        Some(VramBudget { heap_bytes, budget_bytes: budget.heap_budget[h], usage_bytes: budget.heap_usage[h] })
    }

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

    pub(crate) fn buffer(&self, bytes: u64, kind: BufKind) -> Result<Buffer, WlError> {
        self.check()?;
        let usage = match kind {
            BufKind::Device => {
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
            }
            BufKind::Upload => vk::BufferUsageFlags::TRANSFER_SRC,
            BufKind::Readback => vk::BufferUsageFlags::TRANSFER_DST,
        };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let none = vk::MemoryPropertyFlags::empty();
        let cached = host | vk::MemoryPropertyFlags::HOST_CACHED;
        // (want, avoid) pairs, first match wins. Staging buffers prefer memory that is not DEVICE_LOCAL (system
        // memory) so host<->device copies really cross the bus; ReBAR/UMA-style types remain a fallback.
        let wants: &[(vk::MemoryPropertyFlags, vk::MemoryPropertyFlags)] = match kind {
            BufKind::Device => &[(dl, none)],
            BufKind::Upload => &[(host, dl), (host, none)],
            BufKind::Readback => &[(cached, dl), (host, dl), (cached, none), (host, none)],
        };
        let d = &self.ctx.device;
        let bi = vk::BufferCreateInfo::default().size(bytes).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info.
        let handle = unsafe { d.create_buffer(&bi, None) }.map_err(|e| vk_err("vkCreateBuffer", e))?;
        let mut buf = Buffer {
            ctx: self.ctx.clone(),
            buffer: handle,
            memory: vk::DeviceMemory::null(),
            bytes,
            kind,
            device_local: false,
        };
        // SAFETY: `handle` was just created on this device.
        let req = unsafe { d.get_buffer_memory_requirements(handle) };
        let ty = wants.iter().find_map(|&(w, a)| pick_type(&self.mem, req.memory_type_bits, w, a)).ok_or_else(|| {
            WlError::new(ErrorKind::Resource, format!("no suitable Vulkan memory type for a {kind:?} buffer"))
        })?;
        buf.device_local = self.mem.memory_types[ty as usize].property_flags.contains(dl);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: valid device; size and type index come from the buffer's requirements.
        buf.memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| vk_err("vkAllocateMemory", e))?;
        // SAFETY: buffer and memory belong to this device, memory is large enough, offset 0, not yet bound.
        unsafe { d.bind_buffer_memory(handle, buf.memory, 0) }.map_err(|e| vk_err("vkBindBufferMemory", e))?;
        Ok(buf)
    }

    /// `bindings` storage-buffer bindings at set 0, bindings 0..bindings, COMPUTE stage (1..=MAX_BINDINGS).
    pub(crate) fn kernel(&self, spv: &[u8], bindings: u32, push_bytes: u32) -> Result<Kernel, WlError> {
        self.build_kernel(spv, bindings, push_bytes, None)
    }

    /// Like `kernel` with `storage` storage-buffer bindings (1..=MAX_BINDINGS) at set 0 bindings 0..storage, plus the
    /// TLAS of `accel` at binding `storage` (written once). Requires a Gpu opened with `QueueNeed::RayQuery`.
    pub(crate) fn rt_kernel(
        &self,
        spv: &[u8],
        storage: u32,
        push_bytes: u32,
        accel: Arc<Accel>,
    ) -> Result<Kernel, WlError> {
        if self.need != QueueNeed::RayQuery {
            return Err(internal("rt_kernel requires a Gpu opened with QueueNeed::RayQuery"));
        }
        self.build_kernel(spv, storage, push_bytes, Some(accel))
    }

    /// Shared body of `kernel` / `rt_kernel`: `bindings` storage buffers, plus a TLAS binding when `accel` is given.
    fn build_kernel(
        &self,
        spv: &[u8],
        bindings: u32,
        push_bytes: u32,
        accel: Option<Arc<Accel>>,
    ) -> Result<Kernel, WlError> {
        self.check()?;
        if bindings == 0 || bindings > MAX_BINDINGS {
            return Err(WlError::new(
                ErrorKind::Internal,
                format!("kernel: {bindings} bindings, must be 1..={MAX_BINDINGS}"),
            ));
        }
        let words = ash::util::read_spv(&mut Cursor::new(spv))
            .map_err(|e| WlError::new(ErrorKind::Internal, format!("invalid SPIR-V: {e}")))?;
        let d = &self.ctx.device;
        let tlas = accel.as_ref().map(|a| a.tlas);
        let mut k = Kernel {
            ctx: self.ctx.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            bindings,
            push_bytes,
            _accel: accel,
        };
        let mut layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        if tlas.is_some() {
            layout_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(bindings)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
        }
        let li = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        // SAFETY: valid device; create infos and the arrays they point to outlive the calls. Each handle is stored in
        // `k` immediately so its Drop destroys it on any later error.
        k.set_layout = unsafe { d.create_descriptor_set_layout(&li, None) }
            .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))?;
        let layouts = [k.set_layout];
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push_bytes)];
        let pli = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges);
        // SAFETY: as above.
        k.pipeline_layout =
            unsafe { d.create_pipeline_layout(&pli, None) }.map_err(|e| vk_err("vkCreatePipelineLayout", e))?;
        let smi = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is validated SPIR-V words (read_spv) that outlive the call.
        let module = unsafe { d.create_shader_module(&smi, None) }.map_err(|e| vk_err("vkCreateShaderModule", e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pi = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(k.pipeline_layout)];
        // SAFETY: valid device, layout and module; infos outlive the call.
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &pi, None) };
        // SAFETY: the module is no longer needed once pipeline creation has returned.
        unsafe { d.destroy_shader_module(module, None) };
        match made {
            Ok(p) => k.pipeline = p[0],
            Err((_, e)) => return Err(vk_err("vkCreateComputePipelines", e)),
        }
        let mut sizes =
            vec![vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(bindings)];
        if tlas.is_some() {
            sizes.push(
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1),
            );
        }
        let dpi = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
        // SAFETY: as above.
        k.pool = unsafe { d.create_descriptor_pool(&dpi, None) }.map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
        let dai = vk::DescriptorSetAllocateInfo::default().descriptor_pool(k.pool).set_layouts(&layouts);
        // SAFETY: the pool has room for exactly this one set.
        let sets = unsafe { d.allocate_descriptor_sets(&dai) }.map_err(|e| vk_err("vkAllocateDescriptorSets", e))?;
        k.set = sets[0];
        if let Some(tlas) = tlas {
            let handles = [tlas];
            let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&handles);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(k.set)
                .dst_binding(bindings)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .push_next(&mut as_write);
            // SAFETY: the set was just allocated from a layout whose binding `bindings` is an acceleration structure
            // descriptor (count 1); the TLAS handle is valid (kept alive by `k._accel`); `write` and `handles` outlive
            // the call.
            unsafe { d.update_descriptor_sets(&[write], &[]) };
        }
        Ok(k)
    }

    /// Config error unless 1 <= w, h and both fit the image and framebuffer limits.
    fn check_extent(&self, w: u32, h: u32) -> Result<(), WlError> {
        let i = &self.info;
        if w == 0 || h == 0 || w > i.max_image_dimension_2d || h > i.max_image_dimension_2d {
            return Err(WlError::new(
                ErrorKind::Config,
                format!("{w}x{h} is outside the device maxImageDimension2D ({})", i.max_image_dimension_2d),
            ));
        }
        if w > i.max_framebuffer_width || h > i.max_framebuffer_height {
            return Err(WlError::new(
                ErrorKind::Config,
                format!(
                    "{w}x{h} exceeds the device maxFramebufferWidth/Height ({}x{})",
                    i.max_framebuffer_width, i.max_framebuffer_height
                ),
            ));
        }
        Ok(())
    }

    /// A device-local 2D attachment image of `kind` with a view.
    pub(crate) fn image(&self, w: u32, h: u32, kind: ImageKind) -> Result<Image, WlError> {
        self.check()?;
        self.check_extent(w, h)?;
        let (format, usage, feature, aspect) = match kind {
            ImageKind::Color => (
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::FormatFeatureFlags::COLOR_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
            ),
            ImageKind::Depth => (
                vk::Format::D32_SFLOAT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH,
            ),
        };
        // SAFETY: `pd` belongs to the instance in `ctx`; a plain physical-device query.
        let fp = unsafe { self.ctx.instance.get_physical_device_format_properties(self.pd, format) };
        if !fp.optimal_tiling_features.contains(feature) {
            return Err(WlError::new(
                ErrorKind::Unsupported,
                format!("device cannot use the {kind:?} image format as an attachment with optimal tiling"),
            ));
        }
        let d = &self.ctx.device;
        let ii = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid device and create info.
        let handle = unsafe { d.create_image(&ii, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
        // Owned by `img` from here so every error path below destroys what exists (null handles are no-ops).
        let mut img = Image {
            ctx: self.ctx.clone(),
            image: handle,
            view: vk::ImageView::null(),
            memory: vk::DeviceMemory::null(),
            kind,
            w,
            h,
        };
        // SAFETY: `handle` was just created on this device.
        let req = unsafe { d.get_image_memory_requirements(handle) };
        let ty = pick_type(&self.mem, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| {
                WlError::new(ErrorKind::Resource, format!("no suitable Vulkan memory type for a {kind:?} image"))
            })?;
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: valid device; size and type index come from the image's requirements.
        img.memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| vk_err("vkAllocateMemory", e))?;
        // SAFETY: image and memory belong to this device, memory is large enough, offset 0, not yet bound.
        unsafe { d.bind_image_memory(handle, img.memory, 0) }.map_err(|e| vk_err("vkBindImageMemory", e))?;
        let vi = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1),
            );
        // SAFETY: the image is bound to memory and was created with a usage compatible with this view.
        img.view = unsafe { d.create_image_view(&vi, None) }.map_err(|e| vk_err("vkCreateImageView", e))?;
        Ok(img)
    }

    /// A graphics pipeline over `vs_spv`/`ps_spv` (entry `main`): no vertex input, triangle list, static `w` x `h`
    /// viewport, depth test LESS + write, one RGBA8 color attachment with logic op XOR (see `GfxPass` / `run_gfx`),
    /// D32 depth, dynamic rendering, `push_bytes` push constants (VERTEX | FRAGMENT) and no descriptor sets. With `xor`
    /// false the logic op is off and the fragments overwrite the color (the visible-mode display kernel).
    pub(crate) fn gfx_kernel(
        &self,
        vs_spv: &[u8],
        ps_spv: &[u8],
        push_bytes: u32,
        w: u32,
        h: u32,
        xor: bool,
    ) -> Result<GfxKernel, WlError> {
        self.check()?;
        if self.need != QueueNeed::Graphics {
            return Err(internal("gfx_kernel requires a Gpu opened with QueueNeed::Graphics"));
        }
        if push_bytes == 0 || !push_bytes.is_multiple_of(4) || push_bytes > 128 {
            return Err(internal(format!("gfx_kernel: push_bytes {push_bytes} must be a multiple of 4 in 4..=128")));
        }
        self.check_extent(w, h)?;
        let read = |spv: &[u8]| {
            ash::util::read_spv(&mut Cursor::new(spv))
                .map_err(|e| WlError::new(ErrorKind::Internal, format!("invalid SPIR-V: {e}")))
        };
        let vs_words = read(vs_spv)?;
        let ps_words = read(ps_spv)?;
        let d = &self.ctx.device;
        let mut k = GfxKernel {
            ctx: self.ctx.clone(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            push_bytes,
            w,
            h,
        };
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(push_bytes)];
        let pli = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        // SAFETY: valid device; the create info and the array it points to outlive the call. The handle is stored in
        // `k` immediately so its Drop destroys it on any later error.
        k.pipeline_layout =
            unsafe { d.create_pipeline_layout(&pli, None) }.map_err(|e| vk_err("vkCreatePipelineLayout", e))?;
        let vsi = vk::ShaderModuleCreateInfo::default().code(&vs_words);
        // SAFETY: `vs_words` is validated SPIR-V words (read_spv) that outlive the call.
        let vm = unsafe { d.create_shader_module(&vsi, None) }.map_err(|e| vk_err("vkCreateShaderModule", e))?;
        let psi = vk::ShaderModuleCreateInfo::default().code(&ps_words);
        // SAFETY: `ps_words` is validated SPIR-V words (read_spv) that outlive the call.
        let pm = match unsafe { d.create_shader_module(&psi, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: `vm` was created above and is not used by anything.
                unsafe { d.destroy_shader_module(vm, None) };
                return Err(vk_err("vkCreateShaderModule", e));
            }
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(pm).name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: w as f32,
            height: h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }];
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let attachments = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        // The XOR logic op makes the final image the XOR accumulation of every fragment of every frame, so an error in
        // any frame changes the verified image.
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(xor)
            .logic_op(if xor { vk::LogicOp::XOR } else { vk::LogicOp::COPY })
            .attachments(&attachments);
        let color_formats = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(vk::Format::D32_SFLOAT);
        let gi = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .layout(k.pipeline_layout)
            .push_next(&mut rendering)];
        // SAFETY: valid device, layout and modules; the create info and every state struct it points to outlive the
        // call. The device has dynamicRendering and logicOp enabled (QueueNeed::Graphics), which this pipeline needs.
        let made = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &gi, None) };
        // SAFETY: the modules are no longer needed once pipeline creation has returned.
        unsafe {
            d.destroy_shader_module(vm, None);
            d.destroy_shader_module(pm, None);
        }
        match made {
            Ok(p) => k.pipeline = p[0],
            Err((_, e)) => return Err(vk_err("vkCreateGraphicsPipelines", e)),
        }
        Ok(k)
    }

    /// A buffer usable with `get_buffer_device_address` (SHADER_DEVICE_ADDRESS + `usage`), host-visible (`Upload` kind)
    /// or device-local (`Device` kind), plus its device address. Never goes through validate_pass.
    fn addr_buffer(
        &self,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<(Buffer, vk::DeviceAddress), WlError> {
        let want = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let kind = if host { BufKind::Upload } else { BufKind::Device };
        let d = &self.ctx.device;
        let bi = vk::BufferCreateInfo::default()
            .size(bytes.max(16))
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info.
        let handle = unsafe { d.create_buffer(&bi, None) }.map_err(|e| vk_err("vkCreateBuffer", e))?;
        let mut buf = Buffer {
            ctx: self.ctx.clone(),
            buffer: handle,
            memory: vk::DeviceMemory::null(),
            bytes,
            kind,
            device_local: false,
        };
        // SAFETY: `handle` was just created on this device.
        let req = unsafe { d.get_buffer_memory_requirements(handle) };
        let ty = pick_type(&self.mem, req.memory_type_bits, want, vk::MemoryPropertyFlags::empty()).ok_or_else(|| {
            WlError::new(ErrorKind::Resource, "no suitable Vulkan memory type for an acceleration-structure buffer")
        })?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        buf.device_local = self.mem.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
        // SAFETY: valid device; size and type index come from the buffer's requirements; bufferDeviceAddress is
        // enabled (QueueNeed::RayQuery), which the DEVICE_ADDRESS allocate flag requires.
        buf.memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| vk_err("vkAllocateMemory", e))?;
        // SAFETY: buffer and memory belong to this device, memory is large enough, offset 0, not yet bound.
        unsafe { d.bind_buffer_memory(handle, buf.memory, 0) }.map_err(|e| vk_err("vkBindBufferMemory", e))?;
        // SAFETY: the buffer was created with SHADER_DEVICE_ADDRESS usage and is bound to device-address memory.
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle)) };
        Ok((buf, addr))
    }

    /// Builds BLAS(mesh) + TLAS(instances) on the device in one submit; requires a Gpu opened with `RayQuery`.
    pub(crate) fn build_accel(
        &mut self,
        mesh: &Mesh<'_>,
        instances: &[AccelInstance],
        timeout: Duration,
    ) -> Result<Arc<Accel>, WlError> {
        self.check()?;
        let loader = match (&self.accel, self.need) {
            (Some(l), QueueNeed::RayQuery) if self.info.ray_query => l.clone(),
            _ => return Err(internal("build_accel requires a Gpu opened with QueueNeed::RayQuery")),
        };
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
        if instances.len() as u64 > self.info.max_instance_count {
            return Err(cfg(format!(
                "{} instances exceed the device maxInstanceCount ({})",
                instances.len(),
                self.info.max_instance_count
            )));
        }
        if triangles > self.info.max_primitive_count {
            return Err(cfg(format!(
                "{triangles} triangles per object exceed the device maxPrimitiveCount ({})",
                self.info.max_primitive_count
            )));
        }
        let tri_count = u32::try_from(triangles).map_err(|_| cfg("too many triangles".into()))?;
        let inst_count = u32::try_from(instances.len()).map_err(|_| cfg("too many instances".into()))?;
        let vcount_u32 = u32::try_from(vcount).map_err(|_| cfg("too many vertices".into()))?;

        // Host-visible build inputs (freed when this function returns).
        let input_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let vwords: Vec<u32> = mesh.vertices.iter().map(|v| v.to_bits()).collect();
        let mut iwords: Vec<u32> = Vec::with_capacity(instances.len() * 16);
        // The BLAS address is only known after its creation; patch words 14/15 then.
        for inst in instances {
            iwords.extend(inst.transform.iter().map(|v| v.to_bits()));
            let flags = (vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                | vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE)
                .as_raw();
            iwords.extend([inst.custom_index | (0xFF << 24), flags << 24, 0, 0]);
        }
        let (vbuf, vaddr) = self.addr_buffer(vwords.len() as u64 * 4, input_usage, true)?;
        let (ibuf, iaddr) = self.addr_buffer(mesh.indices.len() as u64 * 4, input_usage, true)?;
        let (instbuf, instaddr) = self.addr_buffer(iwords.len() as u64 * 4, input_usage, true)?;
        self.write(&vbuf, &vwords)?;
        self.write(&ibuf, mesh.indices)?;

        let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vaddr })
            .vertex_stride(12)
            .max_vertex(vcount_u32 - 1)
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: iaddr });
        let blas_geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri_data })
            .flags(vk::GeometryFlagsKHR::OPAQUE)];
        let blas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&blas_geom);
        let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: the loader belongs to this device (accelerationStructure enabled); `blas_info` and the geometry it
        // points to outlive the call, and one primitive count is given for its single geometry.
        unsafe {
            loader.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &blas_info,
                &[tri_count],
                &mut blas_sizes,
            );
        }

        let inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: instaddr });
        let tlas_geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: inst_data })
            .flags(vk::GeometryFlagsKHR::OPAQUE)];
        let tlas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&tlas_geom);
        let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: as for the BLAS query.
        unsafe {
            loader.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tlas_info,
                &[inst_count],
                &mut tlas_sizes,
            );
        }

        let storage_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let (blas_buf, _) = self.addr_buffer(blas_sizes.acceleration_structure_size, storage_usage, false)?;
        let (tlas_buf, _) = self.addr_buffer(tlas_sizes.acceleration_structure_size, storage_usage, false)?;
        let align = u64::from(self.info.accel_scratch_align.max(1));
        let scratch_bytes = blas_sizes.build_scratch_size.max(tlas_sizes.build_scratch_size) + align;
        let (scratch, scratch_addr) =
            self.addr_buffer(scratch_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let scratch_addr = scratch_addr.div_ceil(align) * align;

        // From here `acc` owns whatever was created: its Drop destroys non-null handles and the buffers.
        let mut acc = Accel {
            ctx: self.ctx.clone(),
            loader: loader.clone(),
            blas: vk::AccelerationStructureKHR::null(),
            tlas: vk::AccelerationStructureKHR::null(),
            blas_buf,
            tlas_buf,
            triangles,
        };
        let bci = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(acc.blas_buf.buffer)
            .offset(0)
            .size(blas_sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        // SAFETY: the buffer was created with ACCELERATION_STRUCTURE_STORAGE usage on this device and is at least the
        // queried size; offset 0 satisfies the 256-byte alignment.
        acc.blas = unsafe { loader.create_acceleration_structure(&bci, None) }
            .map_err(|e| vk_err("vkCreateAccelerationStructureKHR (BLAS)", e))?;
        let tci = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(acc.tlas_buf.buffer)
            .offset(0)
            .size(tlas_sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        // SAFETY: as for the BLAS.
        acc.tlas = unsafe { loader.create_acceleration_structure(&tci, None) }
            .map_err(|e| vk_err("vkCreateAccelerationStructureKHR (TLAS)", e))?;
        // SAFETY: the BLAS handle was just created on this device.
        let blas_addr = unsafe {
            loader.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(acc.blas),
            )
        };
        for chunk in iwords.as_chunks_mut::<16>().0 {
            chunk[14] = blas_addr as u32;
            chunk[15] = (blas_addr >> 32) as u32;
        }
        self.write(&instbuf, &iwords)?;

        let blas_build = blas_info
            .dst_acceleration_structure(acc.blas)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
        let tlas_build = tlas_info
            .dst_acceleration_structure(acc.tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
        let blas_range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(tri_count)];
        let tlas_range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(inst_count)];

        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmd = self.cmd;
        // SAFETY: the previous submit has completed (every submit waits on its fence; a poisoned Gpu never gets here).
        let rec = unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        };
        rec.map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        let (asb, cs) = (vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR, vk::PipelineStageFlags::COMPUTE_SHADER);
        let (aw, ar) = (
            vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
        );
        // SAFETY: `cmd` is recording; the geometry, scratch and instance buffers, the AS handles and their backing
        // buffers belong to this device and outlive the submit (held by locals / `acc`; the fence wait below completes
        // before returning). The build infos point at live geometry arrays with matching primitive counts, device
        // addresses come from buffers with the required usage, the scratch address is aligned to
        // minAccelerationStructureScratchOffsetAlignment and covers both builds (serialised by the barrier), and the
        // BLAS is complete before the TLAS build reads it.
        let end = unsafe {
            loader.cmd_build_acceleration_structures(cmd, &[blas_build], &[&blas_range]);
            cmd_barrier(d, cmd, asb, asb, aw, ar | aw);
            loader.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&tlas_range]);
            cmd_barrier(d, cmd, asb, cs, aw, ar);
            d.end_command_buffer(cmd)
        };
        end.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        if let Err(e) = self.submit_wait(timeout) {
            // `submit_wait` leaves `in_flight` true only when the fence wait did not complete (timeout, device lost,
            // any other wait error): then the GPU may still be using the temporaries and both AS, so skip all
            // destruction (Gpu is poisoned; Gpu::drop still handles the in-flight submit). A failed vkQueueSubmit
            // (never queued), a failed fence reset or a validation-layer error (work completed) leaves it false, so
            // the locals are destroyed normally.
            if self.in_flight {
                self.ctx.leak.store(true, Ordering::SeqCst);
            }
            return Err(e);
        }
        drop((vbuf, ibuf, instbuf, scratch));
        Ok(Arc::new(acc))
    }

    /// Uploads `data` into an Upload buffer.
    pub(crate) fn write(&self, buf: &Buffer, data: &[u32]) -> Result<(), WlError> {
        self.check()?;
        let bytes = std::mem::size_of_val(data);
        if buf.kind != BufKind::Upload || bytes as u64 > buf.bytes {
            return Err(WlError::new(ErrorKind::Internal, "write: not an upload buffer or data too large"));
        }
        let d = &self.ctx.device;
        // SAFETY: the memory is host-visible and not mapped; the mapped range covers `bytes` <= buffer size, the copy
        // stays inside it and does not overlap `data` (device mapping vs. a Rust slice).
        unsafe {
            let p = d
                .map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("vkMapMemory", e))?;
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), p.cast::<u8>(), bytes);
            d.unmap_memory(buf.memory);
        }
        Ok(())
    }

    /// Reads a Readback buffer into `out`.
    pub(crate) fn read(&self, buf: &Buffer, out: &mut [u32]) -> Result<(), WlError> {
        self.check()?;
        let bytes = std::mem::size_of_val(out);
        if buf.kind != BufKind::Readback || bytes as u64 > buf.bytes {
            return Err(WlError::new(ErrorKind::Internal, "read: not a readback buffer or output too large"));
        }
        let d = &self.ctx.device;
        // SAFETY: the memory is host-visible/coherent and not mapped; the copy of `bytes` <= buffer size stays inside
        // the mapping and `out` is a distinct Rust allocation.
        unsafe {
            let p = d
                .map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("vkMapMemory", e))?;
            std::ptr::copy_nonoverlapping(p.cast::<u8>(), out.as_mut_ptr().cast::<u8>(), bytes);
            d.unmap_memory(buf.memory);
        }
        Ok(())
    }

    /// Copies `out.len()` words starting at word `word_offset` of a Readback buffer into `out`.
    pub(crate) fn read_at(&self, buf: &Buffer, word_offset: u64, out: &mut [u32]) -> Result<(), WlError> {
        self.check()?;
        let bytes = std::mem::size_of_val(out) as u64;
        let end = word_offset.checked_mul(4).and_then(|o| o.checked_add(bytes));
        if buf.kind != BufKind::Readback || end.is_none_or(|e| e > buf.bytes) {
            return Err(WlError::new(ErrorKind::Internal, "read_at: not a readback buffer or range out of bounds"));
        }
        let d = &self.ctx.device;
        // SAFETY: the memory is host-visible/coherent (so no nonCoherentAtomSize alignment is needed) and not mapped;
        // only the range [word_offset*4, +bytes), checked to lie inside the buffer, is mapped, and `out` is a distinct
        // Rust allocation.
        unsafe {
            let p = d
                .map_memory(buf.memory, word_offset * 4, bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("vkMapMemory", e))?;
            std::ptr::copy_nonoverlapping(p.cast::<u8>(), out.as_mut_ptr().cast::<u8>(), bytes as usize);
            d.unmap_memory(buf.memory);
        }
        Ok(())
    }

    /// Host-fills `words` words starting at word `word_offset` with `value` in an Upload or Readback buffer.
    pub(crate) fn fill_at(&self, buf: &Buffer, word_offset: u64, words: u64, value: u32) -> Result<(), WlError> {
        self.check()?;
        let end = word_offset.checked_add(words).and_then(|w| w.checked_mul(4));
        if buf.kind == BufKind::Device || end.is_none_or(|e| e > buf.bytes) {
            return Err(WlError::new(ErrorKind::Internal, "fill_at: device buffer or range out of bounds"));
        }
        let d = &self.ctx.device;
        // SAFETY: the memory is host-visible/coherent (no nonCoherentAtomSize alignment needed) and not mapped; only
        // the word range, checked to lie inside the buffer, is mapped. The returned pointer is aligned to
        // minMemoryMapAlignment relative to offset 0 of the allocation, and the offset is a whole number of words,
        // so the pointer is still 4-byte aligned for u32 writes.
        unsafe {
            let p = d
                .map_memory(buf.memory, word_offset * 4, words * 4, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("vkMapMemory", e))?;
            let dst = p.cast::<u32>();
            for i in 0..words as usize {
                dst.add(i).write(value);
            }
            d.unmap_memory(buf.memory);
        }
        Ok(())
    }

    /// Pass-level validation; never poisons. Descriptors use WHOLE_SIZE, hence the range check.
    fn validate_pass(&self, p: &Pass<'_>) -> Result<(), WlError> {
        if p.push.len() != p.kernel.push_bytes as usize {
            return Err(internal(format!("push is {} bytes, kernel expects {}", p.push.len(), p.kernel.push_bytes)));
        }
        if p.dispatches == 0 || p.groups_x == 0 {
            return Err(internal("pass with zero dispatches or zero groups"));
        }
        if p.buffers.len() != p.kernel.bindings as usize {
            return Err(internal(format!(
                "{} buffers bound to a kernel with {} bindings",
                p.buffers.len(),
                p.kernel.bindings
            )));
        }
        for b in p.buffers {
            if b.kind != BufKind::Device {
                return Err(internal("storage bindings must be Device buffers"));
            }
            if b.bytes > u64::from(self.info.max_storage_buffer_range) {
                return Err(internal(format!(
                    "bound buffer of {} bytes exceeds maxStorageBufferRange ({})",
                    b.bytes, self.info.max_storage_buffer_range
                )));
            }
        }
        Ok(())
    }

    fn validate_transfers(zero: &[&Buffer], copies: &[BufCopy<'_>]) -> Result<(), WlError> {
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

    /// Records and submits one command buffer; returns GPU nanoseconds of the stress pass only, if timestamps work.
    pub(crate) fn run(&mut self, job: &Job<'_>, timeout: Duration) -> Result<Option<f64>, WlError> {
        self.frame_ns.clear();
        self.check()?;
        self.validate_pass(&job.stress)?;
        check_frame_times(job.stress.frame_times, job.stress.dispatches)?;
        if let Some(c) = &job.check {
            self.validate_pass(c)?;
            if std::ptr::eq(c.kernel, job.stress.kernel) {
                return Err(internal("check pass must use a different kernel than the stress pass"));
            }
        }
        Self::validate_transfers(job.zero, job.copies_in)?;
        Self::validate_transfers(&[], job.copies_out)?;

        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmd = self.cmd;
        let use_ts = self.timestamps;
        // One timestamp after every dispatch (slots 1..=n) instead of a single one after the pass (slot 1).
        let per_frame = use_ts && job.stress.frame_times;
        let n = if per_frame { job.stress.dispatches } else { 1 };
        let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
        let tr = vk::PipelineStageFlags::TRANSFER;
        let (sw, sr) = (vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
        let (tw, trd) = (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ);

        let stress_info = buffer_infos(&job.stress);
        let check_info = job.check.as_ref().map(buffer_infos);
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
        push_writes(&mut writes, job.stress.kernel.set, &stress_info);
        if let (Some(c), Some(ci)) = (&job.check, &check_info) {
            push_writes(&mut writes, c.kernel.set, ci);
        }
        // SAFETY: the previous submit on this command buffer / descriptor sets has completed (every submit waits on its
        // fence, and a timed-out Gpu is poisoned and never gets here); all handles belong to this device; `writes`
        // points into `stress_info`/`check_info`, which outlive the call.
        let rec = unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        };
        rec.map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        // SAFETY: `cmd` is recording; the buffers, kernels and query pool belong to this device and outlive the
        // submit (the caller holds them and the fence wait below completes before returning). This meets the
        // contracts of the record helpers: the passes and transfers were validated above (validate_pass /
        // validate_transfers) and each pass's pipeline is bound by record_bind before record_dispatches. When
        // `use_ts` the query pool has MAX_TIMED_FRAMES + 1 slots and `n + 1` of them are reset here; `n` is 1 or the
        // stress pass's dispatch count, which check_frame_times bounded by MAX_TIMED_FRAMES, so every timestamp slot
        // written below (0..=n) is in range and was reset in this command buffer.
        let end = unsafe {
            if use_ts {
                d.cmd_reset_query_pool(cmd, self.query, 0, n + 1);
            }
            record_fills(d, cmd, job.zero);
            if !job.zero.is_empty() && !job.copies_in.is_empty() {
                cmd_barrier(d, cmd, tr, tr, tw, tw | trd);
            }
            record_copies(d, cmd, job.copies_in);
            if !job.zero.is_empty() || !job.copies_in.is_empty() {
                cmd_barrier(d, cmd, tr, cs, tw, sr | sw);
            }
            record_bind(d, cmd, &job.stress);
            if use_ts {
                d.cmd_write_timestamp(cmd, cs, self.query, 0);
            }
            record_dispatches(d, cmd, &job.stress, per_frame.then_some(self.query));
            if use_ts && !per_frame {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.query, 1);
            }
            if let Some(c) = &job.check {
                cmd_barrier(d, cmd, cs, cs, sw, sr | sw);
                record_bind(d, cmd, c);
                record_dispatches(d, cmd, c, None);
            }
            if !job.copies_out.is_empty() {
                cmd_barrier(d, cmd, cs, tr, sw, trd);
                record_copies(d, cmd, job.copies_out);
                cmd_barrier(d, cmd, tr, vk::PipelineStageFlags::HOST, tw, vk::AccessFlags::HOST_READ);
            }
            d.end_command_buffer(cmd)
        };
        end.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        self.submit_and_time(timeout, n, per_frame)
    }

    /// Submits the ended command buffer, waits, and returns the GPU ns between timestamps 0 and `n` (if timestamps
    /// work). With `per_frame` the `n` consecutive deltas also go to `frame_ns`, unless they do not add up to the total
    /// (a timestamp went backwards).
    fn submit_and_time(&mut self, timeout: Duration, n: u32, per_frame: bool) -> Result<Option<f64>, WlError> {
        self.submit_wait(timeout)?;
        if !self.timestamps {
            return Ok(None);
        }
        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let n = n as usize;
        let mut ts = vec![0u64; n + 1];
        // SAFETY: the query pool has MAX_TIMED_FRAMES + 1 slots and `n + 1 <= MAX_TIMED_FRAMES + 1` of them (0..=n)
        // were reset and written by the finished submit (run / run_gfx recorded slot 0 and one slot per timed span).
        unsafe {
            d.get_query_pool_results(
                self.query,
                0,
                &mut ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| {
            let e = vk_err("vkGetQueryPoolResults", e);
            self.poison(e)
        })?;
        let bits = self.info.timestamp_valid_bits;
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let period = f64::from(self.info.timestamp_period_ns);
        let delta = ts[n].wrapping_sub(ts[0]) & mask;
        if per_frame {
            let deltas: Vec<u64> = ts.windows(2).map(|w| w[1].wrapping_sub(w[0]) & mask).collect();
            if deltas.iter().map(|&x| u128::from(x)).sum::<u128>() == u128::from(delta) {
                self.frame_ns = deltas.iter().map(|&x| x as f64 * period).collect();
            }
        }
        Ok(Some(delta as f64 * period))
    }

    /// Pass-level validation of a graphics job; never poisons.
    fn validate_gfx(&self, job: &GfxJob<'_>) -> Result<(), WlError> {
        if self.need != QueueNeed::Graphics {
            return Err(internal("run_gfx requires a Gpu opened with QueueNeed::Graphics"));
        }
        if !self.info.graphics_queue {
            return Err(internal("gpu opened without a graphics queue"));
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
        check_frame_times(p.frame_times, p.frames)?;
        if let Some(c) = &job.check {
            self.validate_pass(c)?;
        }
        Self::validate_transfers(job.zero, &[])?;
        Self::validate_transfers(&[], job.copies_out)?;
        Ok(())
    }

    /// Records and submits one graphics job; returns GPU nanoseconds of the rendered frames only (timestamps), like
    /// `run`. Frame k of the stress pass gets `k` as push-constant word 0.
    pub(crate) fn run_gfx(&mut self, job: &GfxJob<'_>, timeout: Duration) -> Result<Option<f64>, WlError> {
        self.frame_ns.clear();
        self.check()?;
        self.validate_gfx(job)?;

        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmd = self.cmd;
        let use_ts = self.timestamps;
        let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
        let tr = vk::PipelineStageFlags::TRANSFER;
        let (sw, sr) = (vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
        let (tw, trd) = (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ);
        let p = &job.stress;
        // One timestamp after every frame (slots 1..=n) instead of a single one after the last frame (slot 1).
        let per_frame = use_ts && p.frame_times;
        let n = if per_frame { p.frames } else { 1 };
        let (w, h) = (p.kernel.w, p.kernel.h);
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } };

        let check_info = job.check.as_ref().map(buffer_infos);
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
        if let (Some(c), Some(ci)) = (&job.check, &check_info) {
            push_writes(&mut writes, c.kernel.set, ci);
        }
        // SAFETY: the previous submit on this command buffer / descriptor sets has completed (every submit waits on its
        // fence, and a timed-out Gpu is poisoned and never gets here); all handles belong to this device; `writes`
        // points into `check_info`, which outlives the call.
        let rec = unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        };
        rec.map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        // SAFETY: `cmd` is recording; the buffers, images, kernels and query pool belong to this device and outlive
        // the submit (the caller holds them and the fence wait below completes before returning). This meets the
        // contracts of the record helpers: the job was validated above (validate_gfx: image kinds/extents match the
        // pipeline, push size equals the layout's range, readback is a TRANSFER_DST Device buffer; the check pass and
        // transfers via validate_pass / validate_transfers), the images are transitioned to the layouts the rendering
        // and copy commands use, the graphics pipeline is bound before any draw, and the check pass's pipeline is
        // bound by record_bind before record_dispatches. The pipeline's dynamic rendering formats match the images
        // (R8G8B8A8_UNORM color, D32_SFLOAT depth). When `use_ts` the query pool has MAX_TIMED_FRAMES + 1 slots and
        // `n + 1` of them are reset here; `n` is 1 or the frame count, which validate_gfx bounded by MAX_TIMED_FRAMES,
        // so every timestamp slot written below (0..=n) is in range and was reset in this command buffer.
        let end = unsafe {
            if use_ts {
                d.cmd_reset_query_pool(cmd, self.query, 0, n + 1);
            }
            record_fills(d, cmd, job.zero);
            if !job.zero.is_empty() {
                cmd_barrier(d, cmd, tr, cs, tw, sr | sw);
            }
            cmd_image_barrier(
                d,
                cmd,
                p.color.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty()),
                (vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
            );
            cmd_image_barrier(
                d,
                cmd,
                p.depth.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty()),
                (
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p.kernel.pipeline);
            let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
            d.cmd_push_constants(cmd, p.kernel.pipeline_layout, stages, 0, p.push);
            if use_ts {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, self.query, 0);
            }
            for k in 0..p.frames {
                d.cmd_push_constants(cmd, p.kernel.pipeline_layout, stages, 0, &k.to_le_bytes());
                let color_att = [vk::RenderingAttachmentInfo::default()
                    .image_view(p.color.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(if k == 0 { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD })
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(p.depth.view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
                    });
                let ri = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&color_att)
                    .depth_attachment(&depth_att);
                d.cmd_begin_rendering(cmd, &ri);
                d.cmd_draw(cmd, p.vertex_count, p.instance_count, 0, 0);
                d.cmd_end_rendering(cmd);
                if per_frame {
                    d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.query, k + 1);
                }
                if k + 1 < p.frames {
                    cmd_barrier(
                        d,
                        cmd,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    );
                }
            }
            if use_ts && !per_frame {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.query, 1);
            }
            cmd_image_barrier(
                d,
                cmd,
                p.color.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                (vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                (tr, trd),
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
                )
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })];
            d.cmd_copy_image_to_buffer(
                cmd,
                p.color.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                job.readback.buffer,
                &region,
            );
            if let Some(c) = &job.check {
                cmd_barrier(d, cmd, tr, cs, tw, sr);
                record_bind(d, cmd, c);
                record_dispatches(d, cmd, c, None);
            }
            if !job.copies_out.is_empty() {
                if job.check.is_some() {
                    cmd_barrier(d, cmd, cs, tr, sw, trd);
                } else {
                    cmd_barrier(d, cmd, tr, tr, tw, trd);
                }
                record_copies(d, cmd, job.copies_out);
                cmd_barrier(d, cmd, tr, vk::PipelineStageFlags::HOST, tw, vk::AccessFlags::HOST_READ);
            }
            d.end_command_buffer(cmd)
        };
        end.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        self.submit_and_time(timeout, n, per_frame)
    }

    /// Copy/zero-only submit (no dispatch, no timestamps): zero fills, then copies, then a TRANSFER->HOST barrier.
    /// Same poisoning/timeout semantics as `run`. A copy into a Device buffer here is visible to the next `run`
    /// because that submit begins after this fence wait (queue submission order plus the host-side fence wait).
    pub(crate) fn transfer(
        &mut self,
        zero: &[&Buffer],
        copies: &[BufCopy<'_>],
        timeout: Duration,
    ) -> Result<(), WlError> {
        self.check()?;
        if zero.is_empty() && copies.is_empty() {
            return Err(internal("transfer with nothing to do"));
        }
        Self::validate_transfers(zero, copies)?;
        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmd = self.cmd;
        let tr = vk::PipelineStageFlags::TRANSFER;
        let tw = vk::AccessFlags::TRANSFER_WRITE;
        // SAFETY: the previous submit has completed (every submit waits on its fence; a poisoned Gpu never gets here).
        let rec = unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        };
        rec.map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        // SAFETY: `cmd` is recording; the buffers belong to this device and outlive the submit (the fence wait below
        // completes before returning); usage flags were validated above (validate_transfers), which is the contract
        // of record_fills / record_copies / cmd_barrier.
        let end = unsafe {
            record_fills(d, cmd, zero);
            if !zero.is_empty() && !copies.is_empty() {
                cmd_barrier(d, cmd, tr, tr, tw, tw | vk::AccessFlags::TRANSFER_READ);
            }
            record_copies(d, cmd, copies);
            cmd_barrier(d, cmd, tr, vk::PipelineStageFlags::HOST, tw, vk::AccessFlags::HOST_READ);
            d.end_command_buffer(cmd)
        };
        end.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        self.submit_wait(timeout)
    }

    /// Submits the recorded command buffer and waits for its fence; a timeout or device error poisons the Gpu.
    fn submit_wait(&mut self, timeout: Duration) -> Result<(), WlError> {
        self.submit_wait_sync(timeout, None, None)
    }

    /// `submit_wait` that can also wait on a binary semaphore (at the given stage) and signal one (visible mode's
    /// swapchain acquire / present hand-off). Both semaphores belong to this device and are used by nothing else.
    #[cfg_attr(not(windows), allow(dead_code))] // the semaphores are only used by the Windows-only display code
    fn submit_wait_sync(
        &mut self,
        timeout: Duration,
        wait: Option<(vk::Semaphore, vk::PipelineStageFlags)>,
        signal: Option<vk::Semaphore>,
    ) -> Result<(), WlError> {
        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmds = [self.cmd];
        let wait_sems = [wait.map_or(vk::Semaphore::null(), |w| w.0)];
        let wait_stages = [wait.map_or(vk::PipelineStageFlags::empty(), |w| w.1)];
        let signal_sems = [signal.unwrap_or(vk::Semaphore::null())];
        let mut info = vk::SubmitInfo::default().command_buffers(&cmds);
        if wait.is_some() {
            info = info.wait_semaphores(&wait_sems).wait_dst_stage_mask(&wait_stages);
        }
        if signal.is_some() {
            info = info.signal_semaphores(&signal_sems);
        }
        let submit = [info];
        // SAFETY: queue, fence, command buffer and semaphores belong to this device; the fence is unsignaled and
        // unused; a waited semaphore has a pending signal (acquired image) and a signaled one is unused.
        unsafe { d.queue_submit(self.queue, &submit, self.fence) }.map_err(|e| {
            let e = self.with_validation(vk_err("vkQueueSubmit", e));
            self.poison(e)
        })?;
        self.in_flight = true;
        let ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: valid fence of this device.
        let waited = unsafe { d.wait_for_fences(&[self.fence], true, ns) };
        match waited {
            Ok(()) => self.in_flight = false,
            Err(vk::Result::TIMEOUT) => {
                let e = WlError::new(
                    ErrorKind::HardwareFault,
                    format!("GPU hang: submit did not finish within {timeout:?}"),
                );
                let e = self.with_validation(e);
                return Err(self.poison(e));
            }
            Err(e) => {
                let e = self.with_validation(vk_err("vkWaitForFences", e));
                return Err(self.poison(e));
            }
        }
        // SAFETY: the fence is signaled and no work is pending, so it can be reset.
        unsafe { d.reset_fences(&[self.fence]) }.map_err(|e| {
            let e = vk_err("vkResetFences", e);
            self.poison(e)
        })?;
        // Dev-only validation (STRESSBENCH_VK_VALIDATION=1): any layer ERROR since the last check fails this submit.
        // Not poisoned: the GPU work completed, the same as STRESSBENCH_D3D12_DEBUG.
        if let Some(text) = self.ctx.validation.as_ref().and_then(|v| v.sink.drain()) {
            return Err(internal(format!("Vulkan validation errors: {text}")));
        }
        Ok(())
    }

    /// Appends pending validation-layer errors (if validation is on) to an error that is about to poison the Gpu.
    fn with_validation(&self, e: WlError) -> WlError {
        match self.ctx.validation.as_ref().and_then(|v| v.sink.drain()) {
            Some(text) => WlError::new(e.kind, format!("{} [Vulkan validation: {text}]", e.message)),
            None => e,
        }
    }
}

/// Visible mode (Windows): a Win32 window, a surface and a swapchain, and the per-batch display frame. Everything here is
/// untimed and unchecked; it never touches `frame_ns` or the timestamp pool.
#[cfg(windows)]
mod display {
    use super::*;
    use crate::d3d12::window::Window;

    const FRAME_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

    /// An RGBA8 image the compute display frame is copied into before it is blitted: TRANSFER_DST | TRANSFER_SRC, no
    /// view. Holds its own `Arc<Ctx>` and honours the leak flag like every other resource.
    pub(super) struct StagingImage {
        ctx: Arc<Ctx>,
        image: vk::Image,
        memory: vk::DeviceMemory,
        w: u32,
        h: u32,
    }

    impl Drop for StagingImage {
        fn drop(&mut self) {
            if self.ctx.leak.load(Ordering::SeqCst) {
                // Hung device: leak the handles (see Gpu::drop).
                return;
            }
            // SAFETY: the handles belong to this device (kept alive by `ctx`); null handles are valid no-ops. Every
            // submit that used the image completed (each display frame waits on its fence) or the leak flag is set.
            unsafe {
                self.ctx.device.destroy_image(self.image, None);
                self.ctx.device.free_memory(self.memory, None);
            }
        }
    }

    /// The window, surface and swapchain of one visible workload. `window` is the last field so it is destroyed after
    /// the surface (which `Drop` destroys first).
    pub(crate) struct Display {
        ctx: Arc<Ctx>,
        surface_fn: ash::khr::surface::Instance,
        swap_fn: ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        swapchain: vk::SwapchainKHR,
        images: Vec<vk::Image>,
        extent: vk::Extent2D,
        /// Signaled by the acquire, waited by the display submit.
        acquire: vk::Semaphore,
        /// Per swapchain image: signaled by the display submit, waited by the present.
        rendered: Vec<vk::Semaphore>,
        /// The swapchain (and its semaphores) must be rebuilt before the next frame.
        stale: bool,
        staging: Option<StagingImage>,
        /// Frame size the window was opened for.
        w: u32,
        h: u32,
        filter: vk::Filter,
        window: Window,
    }

    // SAFETY: see Gpu: the Display is owned by one workload and used from one thread at a time; the handles it holds
    // are only used through that owner, and the `Window` is Send (see its impl).
    unsafe impl Send for Display {}

    impl Drop for Display {
        fn drop(&mut self) {
            if self.ctx.leak.load(Ordering::SeqCst) {
                // Hung device: leak the handles (see Gpu::drop).
                return;
            }
            let d = &self.ctx.device;
            // SAFETY: the handles belong to this device (kept alive by `ctx`); null handles are no-ops. Waiting for
            // idle first guarantees no submitted work or pending present still uses the semaphores or the swapchain;
            // an idle error (lost device) is ignored. The surface is destroyed after the swapchain created on it.
            unsafe {
                let _ = d.device_wait_idle();
                for &s in &self.rendered {
                    d.destroy_semaphore(s, None);
                }
                d.destroy_semaphore(self.acquire, None);
                self.swap_fn.destroy_swapchain(self.swapchain, None);
                self.surface_fn.destroy_surface(self.surface, None);
            }
        }
    }

    impl Display {
        #[cfg(test)]
        pub(super) fn request_close(&self) {
            self.window.request_close();
        }

        #[cfg(test)]
        pub(super) fn showing(&self) -> bool {
            self.window.showing()
        }

        pub(super) fn set_title(&self, title: &str) {
            self.window.set_title(title);
        }
    }

    fn unsupported(what: &str, e: impl std::fmt::Debug) -> WlError {
        WlError::new(ErrorKind::Unsupported, format!("visible mode: {what}: {e:?}"))
    }

    impl Gpu {
        /// Opens the window and builds the swapchain (see `GpuBackend::display`).
        pub(super) fn make_display(&mut self, title: &str, w: u32, h: u32) -> Result<Display, WlError> {
            self.check()?;
            if !self.present {
                return Err(WlError::new(
                    ErrorKind::Unsupported,
                    "visible mode: the Vulkan device was not opened with open_present",
                ));
            }
            self.check_extent(w, h)?;
            // SAFETY: plain physical-device query.
            let fp = unsafe { self.ctx.instance.get_physical_device_format_properties(self.pd, FRAME_FORMAT) };
            if !fp.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_SRC) {
                return Err(WlError::new(ErrorKind::Unsupported, "visible mode: the device cannot blit RGBA8 images"));
            }
            let filter = if fp.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR) {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            };
            let window = Window::open(title, w, h)?;
            let ctx = self.ctx.clone();
            let win32 = ash::khr::win32_surface::Instance::new(&ctx._entry, &ctx.instance);
            let sci = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(window.hinstance().0 as isize)
                .hwnd(window.hwnd().0 as isize);
            // SAFETY: VK_KHR_win32_surface is enabled (open_present); the HINSTANCE / HWND are those of the live window
            // that `window` keeps alive (and which outlives the surface, see Display).
            let surface = unsafe { win32.create_win32_surface(&sci, None) }
                .map_err(|e| unsupported("vkCreateWin32SurfaceKHR", e))?;
            // From here the Display owns the surface, so every error path below destroys it.
            let mut disp = Display {
                surface_fn: ash::khr::surface::Instance::new(&ctx._entry, &ctx.instance),
                swap_fn: ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device),
                ctx,
                surface,
                swapchain: vk::SwapchainKHR::null(),
                images: Vec::new(),
                extent: vk::Extent2D { width: 0, height: 0 },
                acquire: vk::Semaphore::null(),
                rendered: Vec::new(),
                stale: true,
                staging: None,
                w,
                h,
                filter,
                window,
            };
            // SAFETY: valid physical device, queue family and surface of this instance.
            let supported = unsafe {
                disp.surface_fn.get_physical_device_surface_support(self.pd, self.family, disp.surface)
            }
            .map_err(|e| unsupported("vkGetPhysicalDeviceSurfaceSupportKHR", e))?;
            if !supported {
                return Err(WlError::new(
                    ErrorKind::Unsupported,
                    "visible mode: the GPU's graphics queue cannot present to the window",
                ));
            }
            if !self.rebuild_swapchain(&mut disp)? {
                return Err(WlError::new(ErrorKind::Unsupported, "visible mode: the window has no drawable area"));
            }
            disp.stale = false;
            Ok(disp)
        }

        /// (Re)creates the swapchain and the semaphores after waiting for the device to go idle. Ok(false) when the
        /// surface currently has a zero extent (minimized): nothing is changed and the display stays stale.
        fn rebuild_swapchain(&mut self, d: &mut Display) -> Result<bool, WlError> {
            let (pd, surface) = (self.pd, d.surface);
            // SAFETY: valid physical device and surface of this instance.
            let (caps, formats, modes) = unsafe {
                (
                    d.surface_fn
                        .get_physical_device_surface_capabilities(pd, surface)
                        .map_err(|e| unsupported("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))?,
                    d.surface_fn
                        .get_physical_device_surface_formats(pd, surface)
                        .map_err(|e| unsupported("vkGetPhysicalDeviceSurfaceFormatsKHR", e))?,
                    d.surface_fn
                        .get_physical_device_surface_present_modes(pd, surface)
                        .map_err(|e| unsupported("vkGetPhysicalDeviceSurfacePresentModesKHR", e))?,
                )
            };
            let extent = if caps.current_extent.width == u32::MAX {
                let (cw, ch) = d.window.client_size();
                vk::Extent2D {
                    width: cw.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: ch.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            } else {
                caps.current_extent
            };
            if extent.width == 0 || extent.height == 0 {
                return Ok(false);
            }
            // A UNORM format keeps the blit a plain copy of the pixel values (an sRGB target would re-encode them).
            let format = [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM]
                .iter()
                .find_map(|&f| {
                    formats
                        .iter()
                        .copied()
                        .find(|sfm| sfm.format == f && sfm.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
                })
                .ok_or_else(|| WlError::new(ErrorKind::Unsupported, "visible mode: no UNORM swapchain format"))?;
            if !caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                return Err(WlError::new(ErrorKind::Unsupported, "visible mode: swapchain images cannot be copied to"));
            }
            // SAFETY: plain physical-device query.
            let ffp = unsafe { self.ctx.instance.get_physical_device_format_properties(pd, format.format) };
            if !ffp.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_DST) {
                return Err(WlError::new(
                    ErrorKind::Unsupported,
                    "visible mode: the swapchain format cannot be blitted to",
                ));
            }
            // No vblank wait (FIFO would cap the FPS shown at the refresh rate).
            let present_mode = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
                .into_iter()
                .find(|m| modes.contains(m))
                .ok_or_else(|| {
                    WlError::new(
                        ErrorKind::Unsupported,
                        "visible mode: no IMMEDIATE or MAILBOX present mode (would be vsync-capped)",
                    )
                })?;
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            ]
            .into_iter()
            .find(|a| caps.supported_composite_alpha.contains(*a))
            .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
            let mut count = caps.min_image_count.max(2);
            if caps.max_image_count != 0 {
                count = count.min(caps.max_image_count);
            }
            let dev = &self.ctx.device;
            // SAFETY: valid device; waiting for idle makes the old swapchain and semaphores safe to destroy below. An
            // idle error (lost device) surfaces as the swapchain creation error right after.
            unsafe {
                let _ = dev.device_wait_idle();
            }
            let ci = vk::SwapchainCreateInfoKHR::default()
                .surface(surface)
                .min_image_count(count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(present_mode)
                .clipped(true)
                .old_swapchain(d.swapchain);
            // SAFETY: VK_KHR_swapchain is enabled (open_present); the surface supports presentation from this queue
            // family (checked in make_display); the create info only points to locals that outlive the call; the old
            // swapchain (or null) belongs to this surface.
            let new = unsafe { d.swap_fn.create_swapchain(&ci, None) }.map_err(|e| vk_err("vkCreateSwapchainKHR", e))?;
            // SAFETY: the old swapchain (retired by the create call above) and the semaphores are idle (device idle
            // above); null handles are no-ops.
            unsafe {
                d.swap_fn.destroy_swapchain(d.swapchain, None);
                d.swapchain = new;
                for &s in &d.rendered {
                    dev.destroy_semaphore(s, None);
                }
                dev.destroy_semaphore(d.acquire, None);
            }
            d.rendered.clear();
            d.acquire = vk::Semaphore::null();
            // The stale flag stays set until the whole rebuild succeeded.
            d.stale = true;
            // SAFETY: the swapchain was just created on this device.
            d.images =
                unsafe { d.swap_fn.get_swapchain_images(new) }.map_err(|e| vk_err("vkGetSwapchainImagesKHR", e))?;
            let sinfo = vk::SemaphoreCreateInfo::default();
            // SAFETY: valid device; the handles are stored right away so `Display::drop` destroys them on any error.
            unsafe {
                d.acquire = dev.create_semaphore(&sinfo, None).map_err(|e| vk_err("vkCreateSemaphore", e))?;
                for _ in 0..d.images.len() {
                    let s = dev.create_semaphore(&sinfo, None).map_err(|e| vk_err("vkCreateSemaphore", e))?;
                    d.rendered.push(s);
                }
            }
            d.extent = extent;
            d.stale = false;
            Ok(true)
        }

        /// Makes sure `d.staging` is a `w` x `h` image.
        fn ensure_staging(&self, d: &mut Display, w: u32, h: u32) -> Result<(), WlError> {
            if d.staging.as_ref().is_some_and(|s| (s.w, s.h) == (w, h)) {
                return Ok(());
            }
            d.staging = None;
            self.check_extent(w, h)?;
            let dev = &self.ctx.device;
            let ii = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(FRAME_FORMAT)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: valid device and create info.
            let image = unsafe { dev.create_image(&ii, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
            let mut st = StagingImage { ctx: self.ctx.clone(), image, memory: vk::DeviceMemory::null(), w, h };
            // SAFETY: `image` was just created on this device.
            let req = unsafe { dev.get_image_memory_requirements(image) };
            let ty = pick_type(
                &self.mem,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            )
            .ok_or_else(|| WlError::new(ErrorKind::Resource, "no suitable Vulkan memory type for the display image"))?;
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            // SAFETY: valid device; size and type index come from the image's requirements.
            st.memory = unsafe { dev.allocate_memory(&ai, None) }.map_err(|e| vk_err("vkAllocateMemory", e))?;
            // SAFETY: image and memory belong to this device, memory is large enough, offset 0, not yet bound.
            unsafe { dev.bind_image_memory(image, st.memory, 0) }.map_err(|e| vk_err("vkBindImageMemory", e))?;
            d.staging = Some(st);
            Ok(())
        }

        /// Frame-level checks of `present`; never poisons.
        fn validate_display_frame(&self, d: &Display, frame: &DisplayFrame<'_, Gpu>) -> Result<(), WlError> {
            match frame {
                DisplayFrame::Gfx { kernel, color, depth, push, vertex_count, instance_count } => {
                    if self.need != QueueNeed::Graphics {
                        return Err(internal("a Gfx display frame requires a Gpu opened with QueueNeed::Graphics"));
                    }
                    if color.kind != ImageKind::Color || depth.kind != ImageKind::Depth {
                        return Err(internal("display frame needs a Color image and a Depth image"));
                    }
                    let want = (d.w, d.h);
                    if [(color.w, color.h), (depth.w, depth.h), (kernel.w, kernel.h)].iter().any(|&e| e != want) {
                        return Err(internal("display frame images and kernel must match the window's frame size"));
                    }
                    if push.len() != kernel.push_bytes as usize {
                        return Err(internal(format!(
                            "push is {} bytes, kernel expects {}",
                            push.len(),
                            kernel.push_bytes
                        )));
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
                    if (*width, *height) != (d.w, d.h) || *pitch < *width {
                        return Err(internal("display pixel rows must match the frame size"));
                    }
                    if pixels.kind != BufKind::Device || pixels.bytes < u64::from(*pitch) * u64::from(*height) * 4 {
                        return Err(internal("display pixels must be a Device buffer of pitch * height words"));
                    }
                    if !pass.buffers.iter().any(|b| std::ptr::eq(*b, *pixels)) {
                        return Err(internal("the display pass must bind the pixel buffer"));
                    }
                }
            }
            Ok(())
        }

        /// Records the display frame into `self.cmd` (rendering or compute, then a blit into swapchain image `idx`).
        fn record_display(&self, d: &Display, frame: &DisplayFrame<'_, Gpu>, idx: usize) -> Result<(), WlError> {
            let dev = &self.ctx.device;
            let cmd = self.cmd;
            let (cs, tr) = (vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER);
            let (tw, trd) = (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ);
            let infos = match frame {
                DisplayFrame::Compute { pass, .. } => buffer_infos(pass),
                DisplayFrame::Gfx { .. } => Vec::new(),
            };
            let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
            if let DisplayFrame::Compute { pass, .. } = frame {
                push_writes(&mut writes, pass.kernel.set, &infos);
            }
            // The blit source: (image, width, height).
            let (src, sw, sh) = match frame {
                DisplayFrame::Gfx { color, .. } => (color.image, color.w, color.h),
                DisplayFrame::Compute { width, height, .. } => {
                    let st = d.staging.as_ref().ok_or_else(|| internal("display staging image missing"))?;
                    (st.image, *width, *height)
                }
            };
            let target = *d.images.get(idx).ok_or_else(|| internal("swapchain image index out of range"))?;
            // SAFETY: the previous submit on this command buffer / descriptor sets has completed (every submit waits on
            // its fence, and a timed-out Gpu is poisoned and never gets here); all handles belong to this device;
            // `writes` points into `infos`, which outlives the call.
            let rec = unsafe {
                dev.update_descriptor_sets(&writes, &[]);
                dev.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
            };
            rec.map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
            // SAFETY: `cmd` is recording outside a render pass; the images, kernel, buffers and swapchain image belong
            // to this device and outlive the submit (the caller holds them and the fence wait completes before
            // returning). `validate_display_frame` checked the frame (image kinds and extents match the pipeline, the
            // push size equals the layout's range, the pass is validated), the swapchain image `idx` was acquired and
            // is transitioned from UNDEFINED, the pipeline is bound before the draw and record_bind precedes
            // record_dispatches. The blit regions lie inside both images (source w x h, destination the swapchain
            // extent); the source is in TRANSFER_SRC_OPTIMAL and the destination in TRANSFER_DST_OPTIMAL.
            let end = unsafe {
                match frame {
                    DisplayFrame::Gfx { kernel, color, depth, push, vertex_count, instance_count } => {
                        cmd_image_barrier(
                            dev,
                            cmd,
                            color.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            (vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty()),
                            (vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                        );
                        cmd_image_barrier(
                            dev,
                            cmd,
                            depth.image,
                            vk::ImageAspectFlags::DEPTH,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            (vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty()),
                            (
                                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            ),
                        );
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, kernel.pipeline);
                        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
                        dev.cmd_push_constants(cmd, kernel.pipeline_layout, stages, 0, push);
                        let color_att = [vk::RenderingAttachmentInfo::default()
                            .image_view(color.view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue {
                                color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                            })];
                        let depth_att = vk::RenderingAttachmentInfo::default()
                            .image_view(depth.view)
                            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::DONT_CARE)
                            .clear_value(vk::ClearValue {
                                depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
                            });
                        let area = vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D { width: kernel.w, height: kernel.h },
                        };
                        let ri = vk::RenderingInfo::default()
                            .render_area(area)
                            .layer_count(1)
                            .color_attachments(&color_att)
                            .depth_attachment(&depth_att);
                        dev.cmd_begin_rendering(cmd, &ri);
                        dev.cmd_draw(cmd, *vertex_count, *instance_count, 0, 0);
                        dev.cmd_end_rendering(cmd);
                        cmd_image_barrier(
                            dev,
                            cmd,
                            color.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            (vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                            (tr, trd),
                        );
                    }
                    DisplayFrame::Compute { pass, pixels, pitch, width, height } => {
                        record_bind(dev, cmd, pass);
                        record_dispatches(dev, cmd, pass, None);
                        cmd_barrier(dev, cmd, cs, tr, vk::AccessFlags::SHADER_WRITE, trd);
                        cmd_image_barrier(
                            dev,
                            cmd,
                            src,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            (tr, vk::AccessFlags::empty()),
                            (tr, tw),
                        );
                        let region = [vk::BufferImageCopy::default()
                            .buffer_row_length(*pitch)
                            .image_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .layer_count(1),
                            )
                            .image_extent(vk::Extent3D { width: *width, height: *height, depth: 1 })];
                        dev.cmd_copy_buffer_to_image(
                            cmd,
                            pixels.buffer,
                            src,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &region,
                        );
                        cmd_image_barrier(
                            dev,
                            cmd,
                            src,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            (tr, tw),
                            (tr, trd),
                        );
                    }
                }
                // The acquire semaphore is waited at the TRANSFER stage, so the transition below (stage TRANSFER) is
                // ordered after the swapchain image is available.
                cmd_image_barrier(
                    dev,
                    cmd,
                    target,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    (tr, vk::AccessFlags::empty()),
                    (tr, tw),
                );
                let layers =
                    vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
                let blit = [vk::ImageBlit::default()
                    .src_subresource(layers)
                    .src_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D { x: sw as i32, y: sh as i32, z: 1 },
                    ])
                    .dst_subresource(layers)
                    .dst_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D { x: d.extent.width as i32, y: d.extent.height as i32, z: 1 },
                    ])];
                dev.cmd_blit_image(
                    cmd,
                    src,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &blit,
                    d.filter,
                );
                cmd_image_barrier(
                    dev,
                    cmd,
                    target,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    (tr, tw),
                    (vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::AccessFlags::empty()),
                );
                dev.end_command_buffer(cmd)
            };
            end.map_err(|e| vk_err("vkEndCommandBuffer", e))
        }

        /// See `GpuBackend::present`.
        pub(super) fn present_frame(
            &mut self,
            d: &mut Display,
            frame: &DisplayFrame<'_, Gpu>,
            timeout: Duration,
        ) -> Result<bool, WlError> {
            // Never touches frame_ns / the timestamp pool: the display frame is not part of any measurement.
            self.check()?;
            if !d.window.showing() {
                return Ok(false);
            }
            self.validate_display_frame(d, frame)?;
            if let DisplayFrame::Compute { width, height, .. } = frame {
                self.ensure_staging(d, *width, *height)?;
            }
            // Every `Ok(false)` below is reached before an image was acquired, so no semaphore is left signaled.
            if d.stale && !self.rebuild_swapchain(d)? {
                return Ok(false);
            }
            let wait_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
            // SAFETY: valid swapchain and unsignaled semaphore of this device; the previous use of the semaphore was
            // waited by a submit that completed (each display frame waits on its fence).
            let got = unsafe { d.swap_fn.acquire_next_image(d.swapchain, wait_ns, d.acquire, vk::Fence::null()) };
            let idx = match got {
                Ok((i, suboptimal)) => {
                    d.stale = suboptimal;
                    i as usize
                }
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(false),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    d.stale = true;
                    return Ok(false);
                }
                Err(e) => return Err(self.with_validation(vk_err("vkAcquireNextImageKHR", e))),
            };
            // The image is acquired: from here any error leaves the acquire semaphore in an unknown state, so the next
            // frame rebuilds the swapchain and its semaphores.
            let sent = self.record_display(d, frame, idx).and_then(|()| {
                let wait = Some((d.acquire, vk::PipelineStageFlags::TRANSFER));
                self.submit_wait_sync(timeout, wait, Some(d.rendered[idx]))
            });
            if let Err(e) = sent {
                d.stale = true;
                return Err(e);
            }
            let (swapchains, indices, waits) = ([d.swapchain], [idx as u32], [d.rendered[idx]]);
            let pi =
                vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&swapchains).image_indices(&indices);
            // SAFETY: the queue belongs to this device; the swapchain and the semaphore (signaled by the submit that
            // just completed) are valid, and the image `idx` was acquired and is in PRESENT_SRC_KHR.
            let presented = unsafe { d.swap_fn.queue_present(self.queue, &pi) };
            match presented {
                Ok(suboptimal) => d.stale |= suboptimal,
                // The swapchain is out of date: this frame is lost with it, the next one rebuilds.
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => d.stale = true,
                Err(e) => {
                    d.stale = true;
                    return Err(self.with_validation(vk_err("vkQueuePresentKHR", e)));
                }
            }
            // Dev-only validation: errors raised by the present itself.
            if let Some(text) = self.ctx.validation.as_ref().and_then(|v| v.sink.drain()) {
                d.stale = true;
                return Err(internal(format!("Vulkan validation errors: {text}")));
            }
            Ok(true)
        }
    }
}

#[cfg(windows)]
pub(crate) use display::Display;

/// Visible mode needs the Win32 window code; elsewhere `display` always fails.
#[cfg(not(windows))]
pub(crate) struct Display;

/// Policy: leaking a hung device is preferred over blocking the worker thread forever or destroying objects the GPU
/// may still be using (UB). A poisoned Gpu with a submit still in flight first waits a bounded time on its fence; if
/// that times out the Ctx is leaked (never dropped, so the Vulkan loader stays loaded) and Buffer/Kernel drops leak
/// their handles too.
impl Drop for Gpu {
    fn drop(&mut self) {
        if self.poisoned.is_some() && self.in_flight {
            let ns = u64::try_from(DROP_WAIT.as_nanos()).unwrap_or(u64::MAX);
            // SAFETY: the fence belongs to this device, which is still alive (held by `self.ctx`).
            let waited = unsafe { self.ctx.device.wait_for_fences(&[self.fence], true, ns) };
            if waited == Err(vk::Result::TIMEOUT) {
                self.ctx.leak.store(true, Ordering::SeqCst);
                // Never drop this Ctx: dropping it would destroy the device and (via the Entry) unload the Vulkan
                // loader under a hung GPU.
                std::mem::forget(Arc::clone(&self.ctx));
                return;
            }
        }
        let d = &self.ctx.device;
        // SAFETY: the handles belong to this device (null handles are no-ops); waiting for idle first guarantees no
        // submitted work still uses them (the hung-device case returned above). The idle error is ignored: a lost
        // device cannot be waited on.
        unsafe {
            let _ = d.device_wait_idle();
            d.destroy_query_pool(self.query, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

fn internal(msg: impl Into<String>) -> WlError {
    WlError::new(ErrorKind::Internal, msg.into())
}

fn buffer_infos(p: &Pass<'_>) -> Vec<vk::DescriptorBufferInfo> {
    p.buffers
        .iter()
        .map(|b| vk::DescriptorBufferInfo::default().buffer(b.buffer).offset(0).range(vk::WHOLE_SIZE))
        .collect()
}

fn push_writes<'a>(
    out: &mut Vec<vk::WriteDescriptorSet<'a>>,
    set: vk::DescriptorSet,
    infos: &'a [vk::DescriptorBufferInfo],
) {
    for (i, info) in infos.iter().enumerate() {
        out.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(u32::try_from(i).unwrap_or(u32::MAX))
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(info)),
        );
    }
}

/// Records a global memory barrier.
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state.
unsafe fn cmd_barrier(
    d: &Device,
    cmd: vk::CommandBuffer,
    src: vk::PipelineStageFlags,
    dst: vk::PipelineStageFlags,
    sa: vk::AccessFlags,
    da: vk::AccessFlags,
) {
    let mb = [vk::MemoryBarrier::default().src_access_mask(sa).dst_access_mask(da)];
    // SAFETY: the caller guarantees `cmd` is a recording command buffer of `d`.
    unsafe { d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &mb, &[], &[]) };
}

/// Records an image layout transition with the given (stage, access) pairs for the source and destination scopes.
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state outside a render pass; `image` belongs to `d` and has
/// one mip level and one array layer of the given `aspect`; `old` must match its current layout (or be UNDEFINED).
#[allow(clippy::too_many_arguments)]
unsafe fn cmd_image_barrier(
    d: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: (vk::PipelineStageFlags, vk::AccessFlags),
    dst: (vk::PipelineStageFlags, vk::AccessFlags),
) {
    let ib = [vk::ImageMemoryBarrier::default()
        .src_access_mask(src.1)
        .dst_access_mask(dst.1)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1))];
    // SAFETY: the caller guarantees `cmd` is a recording command buffer of `d` outside a render pass and that `image`
    // is a single-mip, single-layer image of `d` whose current layout is `old`.
    unsafe { d.cmd_pipeline_barrier(cmd, src.0, dst.0, vk::DependencyFlags::empty(), &[], &[], &ib) };
}

/// Records a zero fill of each buffer.
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state; every buffer belongs to `d`, outlives the submit and
/// was validated as a Device buffer (TRANSFER_DST) by `validate_transfers`.
unsafe fn record_fills(d: &Device, cmd: vk::CommandBuffer, zero: &[&Buffer]) {
    for b in zero {
        // SAFETY: per the contract `cmd` is recording and `b` is a TRANSFER_DST buffer of this device.
        unsafe { d.cmd_fill_buffer(cmd, b.buffer, 0, vk::WHOLE_SIZE, 0) };
    }
}

/// Records buffer copies of min(src, dst) bytes.
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state; the buffers belong to `d`, outlive the submit and
/// were validated by `validate_transfers` (src has TRANSFER_SRC, dst TRANSFER_DST usage, src != dst).
unsafe fn record_copies(d: &Device, cmd: vk::CommandBuffer, copies: &[BufCopy<'_>]) {
    for c in copies {
        let region = [vk::BufferCopy::default().size(c.src.bytes.min(c.dst.bytes))];
        // SAFETY: per the contract `cmd` is recording; src is a TRANSFER_SRC and dst a TRANSFER_DST buffer of this
        // device and the region is within both.
        unsafe { d.cmd_copy_buffer(cmd, c.src.buffer, c.dst.buffer, &region) };
    }
}

/// Binds the pipeline, descriptor set and push constants of a pass.
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state; the pass's kernel belongs to `d` and the pass was
/// validated by `validate_pass` (push size equals the layout's push range).
unsafe fn record_bind(d: &Device, cmd: vk::CommandBuffer, p: &Pass<'_>) {
    // SAFETY: per the contract `cmd` is recording and the kernel's handles belong to `d`; the push size equals the
    // layout's range (validate_pass).
    unsafe {
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.kernel.pipeline);
        d.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            p.kernel.pipeline_layout,
            0,
            &[p.kernel.set],
            &[],
        );
        d.cmd_push_constants(cmd, p.kernel.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, p.push);
    }
}

/// Records the dispatches of a pass with a compute barrier between consecutive ones. With `ts`, a BOTTOM_OF_PIPE
/// timestamp is written to slot `i + 1` right after dispatch `i` (before the barrier).
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state with this pass's pipeline bound (`record_bind`). When
/// `ts` is `Some`, the pool must belong to `d` and have >= `p.dispatches + 1` slots, reset in this command buffer.
unsafe fn record_dispatches(d: &Device, cmd: vk::CommandBuffer, p: &Pass<'_>, ts: Option<vk::QueryPool>) {
    let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
    for i in 0..p.dispatches {
        // SAFETY: per the contract `cmd` is recording with this pass's pipeline bound.
        unsafe { d.cmd_dispatch(cmd, p.groups_x, 1, 1) };
        if let Some(pool) = ts {
            // SAFETY: same contract: `cmd` is recording, `pool` has >= dispatches + 1 slots reset in this buffer and
            // slot i + 1 <= dispatches.
            unsafe { d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, i + 1) };
        }
        if i + 1 < p.dispatches {
            // SAFETY: same contract: `cmd` is a recording command buffer of `d`.
            unsafe {
                cmd_barrier(
                    d,
                    cmd,
                    cs,
                    cs,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
            }
        }
    }
}

impl GpuBuffer for Buffer {
    fn bytes(&self) -> u64 {
        Buffer::bytes(self)
    }
}

impl GpuAccel for Accel {
    fn triangles(&self) -> u64 {
        Accel::triangles(self)
    }
}

// Every method delegates to the inherent `Gpu::method` (inherent wins in path resolution), never to itself.
impl GpuBackend for Gpu {
    type Buffer = Buffer;
    type Kernel = Kernel;
    type Image = Image;
    type GfxKernel = GfxKernel;
    type Accel = Accel;
    type Display = Display;

    const API_NAME: &'static str = "Vulkan";
    const DISPLAY_OWN_DEVICE: bool = true;

    fn open_with(device: Option<u32>, need: QueueNeed) -> Result<Gpu, WlError> {
        Gpu::open_with(device, need)
    }

    fn open_present(device: Option<u32>, need: QueueNeed) -> Result<Gpu, WlError> {
        Gpu::open_present(device, need)
    }

    fn caps(&self) -> Caps {
        let i = self.info();
        Caps {
            max_storage_buffer_range: i.max_storage_buffer_range,
            max_group_count_x: i.max_group_count_x,
            max_image_dimension_2d: i.max_image_dimension_2d,
            max_framebuffer_width: i.max_framebuffer_width,
            max_framebuffer_height: i.max_framebuffer_height,
        }
    }

    fn adapter_index(&self) -> Option<u32> {
        Some(self.info().index)
    }

    fn rt_needs_warmup(&self) -> bool {
        self.info().vendor_id == 0x10DE
    }

    fn describe(&self) -> serde_json::Value {
        crate::chain::describe_gpu(self.info())
    }

    fn buffer(&self, bytes: u64, kind: BufKind) -> Result<Buffer, WlError> {
        Gpu::buffer(self, bytes, kind)
    }

    fn write(&self, buf: &Buffer, words: &[u32]) -> Result<(), WlError> {
        Gpu::write(self, buf, words)
    }

    fn read(&self, buf: &Buffer, words: &mut [u32]) -> Result<(), WlError> {
        Gpu::read(self, buf, words)
    }

    fn kernel(&self, code: &Shader, push_bytes: u32) -> Result<Kernel, WlError> {
        Gpu::kernel(self, code.spirv, code.bindings.len() as u32, push_bytes)
    }

    fn rt_kernel(&self, code: &Shader, push_bytes: u32, accel: Arc<Accel>) -> Result<Kernel, WlError> {
        Gpu::rt_kernel(self, code.spirv, code.bindings.len() as u32, push_bytes, accel)
    }

    fn image(&self, w: u32, h: u32, kind: ImageKind) -> Result<Image, WlError> {
        Gpu::image(self, w, h, kind)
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
        Gpu::gfx_kernel(self, vs.spirv, ps.spirv, push_bytes, w, h, xor)
    }

    fn build_accel(
        &mut self,
        mesh: &Mesh<'_>,
        instances: &[AccelInstance],
        timeout: Duration,
    ) -> Result<Arc<Accel>, WlError> {
        Gpu::build_accel(self, mesh, instances, timeout)
    }

    fn run(&mut self, job: &Job<'_>, timeout: Duration) -> Result<Option<f64>, WlError> {
        Gpu::run(self, job, timeout)
    }

    fn run_gfx(&mut self, job: &GfxJob<'_>, timeout: Duration) -> Result<Option<f64>, WlError> {
        Gpu::run_gfx(self, job, timeout)
    }

    fn transfer(&mut self, zero: &[&Buffer], copies: &[BufCopy<'_>], timeout: Duration) -> Result<(), WlError> {
        Gpu::transfer(self, zero, copies, timeout)
    }

    fn frame_ns(&self) -> &[f64] {
        &self.frame_ns
    }

    #[cfg(windows)]
    fn display(&mut self, title: &str, w: u32, h: u32) -> Result<Display, WlError> {
        self.make_display(title, w, h)
    }

    #[cfg(not(windows))]
    fn display(&mut self, _title: &str, _w: u32, _h: u32) -> Result<Display, WlError> {
        Err(WlError::new(ErrorKind::Unsupported, "visible mode needs Windows"))
    }

    #[cfg(windows)]
    fn present(
        &mut self,
        display: &mut Display,
        frame: &DisplayFrame<'_, Gpu>,
        timeout: Duration,
    ) -> Result<bool, WlError> {
        self.present_frame(display, frame, timeout)
    }

    #[cfg(not(windows))]
    fn present(&mut self, _display: &mut Display, _frame: &DisplayFrame<'_, Gpu>, _timeout: Duration) -> Result<bool, WlError> {
        Err(WlError::new(ErrorKind::Unsupported, "visible mode needs Windows"))
    }

    #[cfg(windows)]
    fn set_display_title(display: &Display, title: &str) {
        display.set_title(title);
    }

    #[cfg(not(windows))]
    fn set_display_title(_display: &Display, _title: &str) {}

    #[cfg(all(test, windows))]
    fn display_request_close(display: &Display) {
        display.request_close();
    }

    #[cfg(all(test, not(windows)))]
    fn display_request_close(_display: &Display) {}

    #[cfg(all(test, windows))]
    fn display_showing(display: &Display) -> bool {
        display.showing()
    }

    #[cfg(all(test, not(windows)))]
    fn display_showing(_display: &Display) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Duration = Duration::from_secs(10);
    const WORDS: usize = 1024;

    const A: [u8; 8] = [1, 0, 0, 0, 0, 0, 0, 0];
    const B: [u8; 8] = [2, 0, 0, 0, 0, 0, 0, 0];
    const C: [u8; 8] = [3, 0, 0, 0, 0, 0, 0, 0];

    /// A hybrid (graphics plus rays) workload is Direct3D 12 only: Vulkan refuses it before it loads anything.
    #[test]
    fn hybrid_need_is_unsupported_without_touching_vulkan() {
        let e = Gpu::open_inner(None, QueueNeed::Hybrid, false, false).err().expect("Hybrid must be refused");
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert_eq!(e.message, "this workload needs Direct3D 12");
    }

    #[test]
    fn pick_follows_dxgi_order_not_vulkan_order() {
        // DXGI order A, B, C; Vulkan enumerates C, A, B.
        let dxgi = [A, B, C];
        let cands = [(Some(C), true), (Some(A), true), (Some(B), true)];
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(0)), Ok((1, 0)));
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(1)), Ok((2, 1)));
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(2)), Ok((0, 2)));
        // Auto: the first DXGI adapter, whatever its Vulkan position.
        assert_eq!(pick_by_luid(&dxgi, &cands, None), Ok((1, 0)));
    }

    #[test]
    fn pick_dxgi_luid_without_a_vulkan_match() {
        let dxgi = [A, B];
        let cands = [(Some(B), true)];
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(0)), Err(PickErr::NoVulkan));
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(1)), Ok((0, 1)));
        // Auto skips the adapter with no Vulkan device and reports the unified (DXGI) index.
        assert_eq!(pick_by_luid(&dxgi, &cands, None), Ok((0, 1)));
        assert_eq!(pick_by_luid(&dxgi, &[], None), Err(PickErr::NoVulkan));
    }

    #[test]
    fn pick_duplicate_luid_takes_the_first_usable() {
        let dxgi = [A];
        // A layered ICD exposes the same GPU twice; the first copy is not usable.
        let cands = [(Some(A), false), (Some(A), true), (Some(A), true)];
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(0)), Ok((1, 0)));
        assert_eq!(pick_by_luid(&dxgi, &cands, None), Ok((1, 0)));
        let all_usable = [(Some(A), true), (Some(A), true)];
        assert_eq!(pick_by_luid(&dxgi, &all_usable, Some(0)), Ok((0, 0)));
    }

    #[test]
    fn pick_out_of_range() {
        let dxgi = [A, B];
        let cands = [(Some(A), true), (Some(B), true)];
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(2)), Err(PickErr::OutOfRange { n: 2 }));
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(15)), Err(PickErr::OutOfRange { n: 2 }));
        assert_eq!(pick_by_luid(&[], &cands, Some(0)), Err(PickErr::OutOfRange { n: 0 }));
    }

    #[test]
    fn pick_auto_falls_through_an_unusable_first_gpu() {
        let dxgi = [A, B];
        let cands = [(Some(A), false), (Some(B), true)];
        assert_eq!(pick_by_luid(&dxgi, &cands, None), Ok((1, 1)));
        // An explicit choice does not fall through.
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(0)), Err(PickErr::Unusable(0)));
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(1)), Ok((1, 1)));
        let none_usable = [(Some(A), false), (Some(B), false)];
        assert_eq!(pick_by_luid(&dxgi, &none_usable, None), Err(PickErr::NoVulkan));
    }

    #[test]
    fn pick_never_chooses_a_device_without_a_valid_luid() {
        let dxgi = [A];
        let cands = [(None, true), (Some(A), true)];
        assert_eq!(pick_by_luid(&dxgi, &cands, Some(0)), Ok((1, 0)));
        assert_eq!(pick_by_luid(&dxgi, &cands, None), Ok((1, 0)));
        let only_invalid = [(None, true)];
        assert_eq!(pick_by_luid(&dxgi, &only_invalid, Some(0)), Err(PickErr::NoVulkan));
        assert_eq!(pick_by_luid(&dxgi, &only_invalid, None), Err(PickErr::NoVulkan));
    }

    fn pattern() -> Vec<u32> {
        (0..WORDS as u32).map(|i| i.wrapping_mul(2_654_435_761) | 1).collect()
    }

    /// Fills a new Device buffer with `data` via an Upload buffer.
    fn device_with(gpu: &mut Gpu, data: &[u32]) -> Buffer {
        let up = gpu.buffer(data.len() as u64 * 4, BufKind::Upload).unwrap();
        gpu.write(&up, data).unwrap();
        let dev = gpu.buffer(data.len() as u64 * 4, BufKind::Device).unwrap();
        gpu.transfer(&[], &[BufCopy { src: &up, dst: &dev }], T).unwrap();
        dev
    }

    fn mem_props(types: &[vk::MemoryPropertyFlags]) -> vk::PhysicalDeviceMemoryProperties {
        let mut m =
            vk::PhysicalDeviceMemoryProperties { memory_type_count: types.len() as u32, ..Default::default() };
        for (i, f) in types.iter().enumerate() {
            m.memory_types[i].property_flags = *f;
        }
        m
    }

    #[test]
    fn pick_type_avoid_and_fallback() {
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let none = vk::MemoryPropertyFlags::empty();
        // (a) a ReBAR-style first type is skipped for staging buffers.
        let m = mem_props(&[dl | host, host]);
        assert_eq!(pick_type(&m, u32::MAX, host, dl), Some(1));
        // (b) UMA: only a device-local host type exists; the no-avoid fallback picks it.
        let m = mem_props(&[dl | host]);
        assert_eq!(pick_type(&m, u32::MAX, host, dl), None);
        assert_eq!(pick_type(&m, u32::MAX, host, none), Some(0));
        // (c) empty avoid keeps first-match semantics; `bits` still masks types.
        let m = mem_props(&[dl | host, host]);
        assert_eq!(pick_type(&m, u32::MAX, host, none), Some(0));
        assert_eq!(pick_type(&m, 0b10, host, none), Some(1));
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn gfx_kernel_requires_graphics_open() {
        let gpu = Gpu::open(None).unwrap();
        let e = gpu
            .gfx_kernel(crate::raster::VS_SPIRV, crate::raster::PS_SPIRV, 32, 64, 64, true)
            .err()
            .expect("compute-opened gpu must refuse gfx_kernel");
        assert_eq!(e.kind, ErrorKind::Internal);
        // Not poisoned.
        gpu.buffer(4, BufKind::Device).unwrap();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn transfer_zero_fills() {
        let mut gpu = Gpu::open(None).unwrap();
        let data = pattern();
        let dev = device_with(&mut gpu, &data);
        let rb = gpu.buffer(WORDS as u64 * 4, BufKind::Readback).unwrap();
        // The pattern really arrived.
        gpu.transfer(&[], &[BufCopy { src: &dev, dst: &rb }], T).unwrap();
        let mut got = vec![0u32; WORDS];
        gpu.read(&rb, &mut got).unwrap();
        assert_eq!(got, data);
        // Zero fill followed by a copy in the same submit yields zeros.
        gpu.transfer(&[&dev], &[BufCopy { src: &dev, dst: &rb }], T).unwrap();
        gpu.read(&rb, &mut got).unwrap();
        assert!(got.iter().all(|&w| w == 0), "buffer not zeroed");
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn vram_budget_is_sane() {
        let mut gpu = Gpu::open(None).unwrap();
        let mib = |b: u64| b >> 20;
        let before = gpu.vram_budget().expect("VK_EXT_memory_budget on this GPU");
        assert!(before.usage_bytes <= before.heap_bytes, "{before:?}");
        assert!(before.budget_bytes <= before.heap_bytes, "{before:?}");
        assert!(before.budget_bytes > 0, "{before:?}");
        // A touched 256 MiB Device buffer must show up as usage: proves the heap index is the one buffer(Device)
        // allocates from, and that usage is tracked without enabling the extension on the device.
        let big = gpu.buffer(256 << 20, BufKind::Device).unwrap();
        gpu.transfer(&[&big], &[], T).unwrap();
        let after = gpu.vram_budget().expect("budget");
        println!(
            "vram budget: heap {} MiB, budget {} MiB, usage {} -> {} MiB, max_memory_allocation_size {} MiB",
            mib(before.heap_bytes),
            mib(before.budget_bytes),
            mib(before.usage_bytes),
            mib(after.usage_bytes),
            mib(gpu.info().max_memory_allocation_size)
        );
        assert!(after.usage_bytes >= before.usage_bytes + (128 << 20), "{before:?} -> {after:?}");
        drop(big);
    }

    #[test]
    fn validation_sink_caps_and_counts() {
        let sink = ValidationSink::default();
        assert_eq!(sink.drain(), None);
        for i in 0..10 {
            sink.push(format!("m{i}"));
        }
        assert_eq!(sink.drain().as_deref(), Some("m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7 (+2 more)"));
        assert_eq!(sink.drain(), None);
        sink.push(String::from("again"));
        assert_eq!(sink.drain().as_deref(), Some("again"));
    }

    #[test]
    fn validation_callback_records_errors_only() {
        use vk::{DebugUtilsMessageSeverityFlagsEXT as Sev, DebugUtilsMessageTypeFlagsEXT as Ty};
        let sink = ValidationSink::default();
        let user = &sink as *const ValidationSink as *mut std::ffi::c_void;
        let data = vk::DebugUtilsMessengerCallbackDataEXT::default()
            .message_id_name(c"VUID-test")
            .message(c"something is wrong");
        let call = |sev: Sev, ty: Ty, d: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, u: *mut std::ffi::c_void| {
            // SAFETY: `d` is null or points to `data`, which outlives the call; `u` is null or points to `sink`, which
            // outlives the call; the callback only reads `d` and pushes into the sink.
            unsafe { validation_callback(sev, ty, d, u) }
        };
        assert_eq!(call(Sev::WARNING, Ty::VALIDATION, &data, user), vk::FALSE);
        assert_eq!(sink.drain(), None);
        assert_eq!(call(Sev::ERROR, Ty::GENERAL, &data, user), vk::FALSE);
        assert_eq!(sink.drain(), None);
        assert_eq!(call(Sev::ERROR, Ty::VALIDATION, &data, user), vk::FALSE);
        let text = sink.drain().expect("one ERROR/VALIDATION message");
        assert!(text.contains("VUID-test") && text.contains("something is wrong"), "{text}");
        assert!(!text.contains(" | "), "exactly one message: {text}");
        assert_eq!(call(Sev::ERROR, Ty::VALIDATION, &data, std::ptr::null_mut()), vk::FALSE);
        assert_eq!(call(Sev::ERROR, Ty::VALIDATION, std::ptr::null(), user), vk::FALSE);
        assert_eq!(sink.drain(), None);
    }

    #[test]
    #[ignore = "needs a Vulkan GPU and the Khronos validation layer (LunarG SDK)"]
    fn validation_reports_invalid_usage() {
        let mut gpu = Gpu::open_inner(None, QueueNeed::Compute, true, false).unwrap();
        // An empty usage mask violates VUID-VkBufferCreateInfo-usage-requiredbitmask (the VUID number varies by layer
        // version, so the assertion below only pins the structure name).
        let bad = vk::BufferCreateInfo::default().size(256).usage(vk::BufferUsageFlags::empty());
        let bad = bad.sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info; the call is deliberately invalid to provoke a validation ERROR. If the
        // driver nevertheless returns a buffer, it belongs to this device and is destroyed once.
        unsafe {
            if let Ok(b) = gpu.ctx.device.create_buffer(&bad, None) {
                gpu.ctx.device.destroy_buffer(b, None);
            }
        }
        let up = gpu.buffer(WORDS as u64 * 4, BufKind::Upload).unwrap();
        gpu.write(&up, &pattern()).unwrap();
        let dev = gpu.buffer(WORDS as u64 * 4, BufKind::Device).unwrap();
        let r = gpu.transfer(&[], &[BufCopy { src: &up, dst: &dev }], T);
        let e = r.expect_err("validation error must fail the submit");
        assert_eq!(e.kind, ErrorKind::Internal, "{e}");
        assert!(e.message.contains("Vulkan validation errors"), "{e}");
        assert!(e.message.contains("VkBufferCreateInfo"), "{e}");
        // Drained and not poisoned: the next valid round trip succeeds.
        gpu.transfer(&[], &[BufCopy { src: &up, dst: &dev }], T).unwrap();
    }

    #[test]
    #[ignore = "needs a Vulkan GPU and the Khronos validation layer (LunarG SDK)"]
    fn validation_clean_run() {
        let mut gpu = Gpu::open_inner(None, QueueNeed::Compute, true, false).unwrap();
        let data = pattern();
        let dev = device_with(&mut gpu, &data);
        let rb = gpu.buffer(WORDS as u64 * 4, BufKind::Readback).unwrap();
        gpu.transfer(&[], &[BufCopy { src: &dev, dst: &rb }], T).unwrap();
        let mut got = vec![0u32; WORDS];
        gpu.read(&rb, &mut got).unwrap();
        assert_eq!(got, data);
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn transfer_rejections_do_not_poison() {
        let mut gpu = Gpu::open(None).unwrap();
        let data = pattern();
        let dev = device_with(&mut gpu, &data);
        let other = gpu.buffer(WORDS as u64 * 4, BufKind::Device).unwrap();
        let up = gpu.buffer(WORDS as u64 * 4, BufKind::Upload).unwrap();
        let rb = gpu.buffer(WORDS as u64 * 4, BufKind::Readback).unwrap();
        let internal = |r: Result<(), WlError>, what: &str| {
            let e = r.expect_err(what);
            assert_eq!(e.kind, ErrorKind::Internal, "{what}: {e}");
        };
        internal(gpu.transfer(&[], &[], T), "nothing to do");
        internal(gpu.transfer(&[&up], &[], T), "zero on an Upload buffer");
        internal(gpu.transfer(&[], &[BufCopy { src: &rb, dst: &dev }], T), "copy from a Readback buffer");
        internal(gpu.transfer(&[], &[BufCopy { src: &dev, dst: &up }], T), "copy to an Upload buffer");
        internal(gpu.transfer(&[], &[BufCopy { src: &dev, dst: &dev }], T), "copy src == dst");
        // The same Gpu still works.
        gpu.transfer(&[], &[BufCopy { src: &dev, dst: &other }], T).unwrap();
        gpu.transfer(&[], &[BufCopy { src: &other, dst: &rb }], T).unwrap();
        let mut got = vec![0u32; WORDS];
        gpu.read(&rb, &mut got).unwrap();
        assert_eq!(got, data);
    }

    #[test]
    fn create_err_keeps_device_loss_and_out_of_memory() {
        let kind = |r| create_err("vkCreateDevice", r, "cannot run".to_string()).kind;
        assert_eq!(kind(vk::Result::ERROR_DEVICE_LOST), ErrorKind::HardwareFault);
        assert_eq!(kind(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY), ErrorKind::Resource);
        assert_eq!(kind(vk::Result::ERROR_OUT_OF_HOST_MEMORY), ErrorKind::Resource);
    }

    #[test]
    fn create_err_classes_any_other_failure_as_unsupported() {
        for r in [
            vk::Result::ERROR_FEATURE_NOT_PRESENT,
            vk::Result::ERROR_EXTENSION_NOT_PRESENT,
            vk::Result::ERROR_INITIALIZATION_FAILED,
        ] {
            let e = create_err("vkCreateDevice", r, "cannot run".to_string());
            assert_eq!(e.kind, ErrorKind::Unsupported, "{r:?}");
            assert_eq!(e.message, "cannot run");
        }
    }
}
