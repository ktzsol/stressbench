//! Minimal Vulkan compute layer (ash, runtime-loaded). The only module in this crate allowed to use `unsafe`.
//!
//! Ownership: `Gpu`, `Buffer` and `Kernel` each hold an `Arc<Ctx>` (entry + instance + device), so the device outlives
//! every object created from it whatever the drop order. `Gpu::drop` waits for the device to go idle first; callers that
//! own a `Gpu` next to its buffers/kernels should declare the `Gpu` field first so it drops (and idles) first.
use ash::{Device, Entry, Instance, vk};
use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use workload_api::{ErrorKind, WlError};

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

/// Static facts about the chosen device.
#[derive(Debug, Clone)]
pub(crate) struct GpuInfo {
    /// Position in vkEnumeratePhysicalDevices order (= the `device` param).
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

/// Instance + device, shared by everything created from them. Field order matters only through `Drop` below.
struct Ctx {
    /// Set by `Gpu::drop` when the device is hung: Buffer/Kernel drops then leak their handles instead of destroying
    /// objects the GPU may still be using. (`Ctx::drop` needs no check: the leaked Arc keeps the Ctx alive forever.)
    leak: AtomicBool,
    device: Device,
    instance: Instance,
    _entry: Entry,
}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: the device and instance were created by this Ctx, every child object holds an Arc<Ctx> and has been
        // destroyed (or is being destroyed by its own Drop before this one runs), and they are destroyed once.
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Which memory a buffer lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BufKind {
    /// DEVICE_LOCAL, storage + transfer src/dst.
    Device,
    /// HOST_VISIBLE | HOST_COHERENT, transfer src.
    Upload,
    /// Host-cached if possible, HOST_VISIBLE | HOST_COHERENT, transfer dst.
    Readback,
}

pub(crate) struct Buffer {
    ctx: Arc<Ctx>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: u64,
    kind: BufKind,
}

impl Buffer {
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

/// Most storage-buffer bindings a kernel may declare.
pub(crate) const MAX_BINDINGS: u32 = 4;

/// Buffer-to-buffer copy of min(src.bytes, dst.bytes) bytes at offset 0.
#[derive(Clone, Copy)]
pub(crate) struct BufCopy<'a> {
    pub src: &'a Buffer,
    pub dst: &'a Buffer,
}

/// One kernel bound to `buffers` (buffers[i] -> binding i), dispatched `dispatches` times with a
/// COMPUTE->COMPUTE (SHADER_WRITE -> SHADER_READ|SHADER_WRITE) barrier between consecutive dispatches.
pub(crate) struct Pass<'a> {
    pub kernel: &'a Kernel,
    pub buffers: &'a [&'a Buffer],
    pub push: &'a [u8],
    pub groups_x: u32,
    pub dispatches: u32,
}

/// One submit: zero fills, copies in, a timed stress pass, an optional untimed check pass, copies out.
pub(crate) struct Job<'a> {
    /// vkCmdFillBuffer(WHOLE_SIZE, 0) on each, before `copies_in`.
    pub zero: &'a [&'a Buffer],
    pub copies_in: &'a [BufCopy<'a>],
    /// Timed: the timestamps bracket exactly this pass.
    pub stress: Pass<'a>,
    /// Untimed, after the stress pass.
    pub check: Option<Pass<'a>>,
    pub copies_out: &'a [BufCopy<'a>],
}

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
    timestamps: bool,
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

fn load_entry() -> Result<Entry, WlError> {
    // SAFETY: Entry::load dlopens the system Vulkan loader; the loader is a trusted system component.
    unsafe { Entry::load() }
        .map_err(|e| WlError::new(ErrorKind::Unsupported, format!("Vulkan loader (vulkan-1.dll) not found: {e}")))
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

fn pick_type(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..mem.memory_type_count).find(|&i| {
        bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want)
    })
}

impl Gpu {
    /// `None` picks the first discrete GPU with a compute queue, else the first device with one.
    pub(crate) fn open(device: Option<u32>) -> Result<Gpu, WlError> {
        let entry = load_entry()?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 2, 0));
        let create = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `create` and everything it points to outlive the call; no layers or extensions are requested.
        let instance = unsafe { entry.create_instance(&create, None) }.map_err(|e| match e {
            vk::Result::ERROR_INCOMPATIBLE_DRIVER => {
                WlError::new(ErrorKind::Unsupported, "no Vulkan 1.2 driver available (VK_ERROR_INCOMPATIBLE_DRIVER)")
            }
            other => vk_err("vkCreateInstance", other),
        })?;
        // From here the instance is owned by `ctx_pre` so early returns destroy it.
        struct InstanceGuard(Option<(Entry, Instance)>);
        impl Drop for InstanceGuard {
            fn drop(&mut self) {
                if let Some((_, i)) = self.0.take() {
                    // SAFETY: the instance has no children left when the guard drops on an error path.
                    unsafe { i.destroy_instance(None) };
                }
            }
        }
        let mut guard = InstanceGuard(Some((entry, instance)));
        let instance = guard.0.as_ref().map(|(_, i)| i.clone()).ok_or_else(|| WlError::new(ErrorKind::Internal, "instance"))?;

        // SAFETY: valid instance handle.
        let devices = unsafe { instance.enumerate_physical_devices() }.map_err(|e| vk_err("vkEnumeratePhysicalDevices", e))?;
        if devices.is_empty() {
            return Err(WlError::new(ErrorKind::Unsupported, "no Vulkan physical device found"));
        }
        // (physical device, properties, queue family)
        let mut candidates: Vec<(vk::PhysicalDevice, vk::PhysicalDeviceProperties, u32)> = Vec::new();
        for &pd in &devices {
            // SAFETY: `pd` came from enumerate_physical_devices on this instance.
            let (props, qprops) = unsafe {
                (instance.get_physical_device_properties(pd), instance.get_physical_device_queue_family_properties(pd))
            };
            candidates.push((pd, props, compute_family(&qprops).unwrap_or(u32::MAX)));
        }
        let usable = |c: &(vk::PhysicalDevice, vk::PhysicalDeviceProperties, u32)| {
            c.2 != u32::MAX && c.1.api_version >= vk::make_api_version(0, 1, 2, 0)
        };
        let (index, chosen) = match device {
            Some(i) => {
                let c = candidates.get(i as usize).ok_or_else(|| {
                    WlError::new(ErrorKind::Config, format!("device {i} out of range ({} Vulkan devices)", devices.len()))
                })?;
                if !usable(c) {
                    return Err(WlError::new(
                        ErrorKind::Config,
                        format!("device {i} has no compute queue or does not support Vulkan 1.2"),
                    ));
                }
                (i as usize, *c)
            }
            None => {
                let i = candidates
                    .iter()
                    .position(|c| usable(c) && c.1.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
                    .or_else(|| candidates.iter().position(usable))
                    .ok_or_else(|| {
                        WlError::new(ErrorKind::Unsupported, "no Vulkan 1.2 device with a compute queue found")
                    })?;
                (i, candidates[i])
            }
        };
        let (pd, props, family) = chosen;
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
        // SAFETY: `pd` belongs to `instance`, which was created with API 1.2 and `pd` supports >= 1.2 (filtered by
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
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut v12);
        // SAFETY: `pd` belongs to `instance` (API 1.2) and supports >= 1.2 (filtered by `usable`), so the 1.1 entry
        // point is valid; the chained Vulkan12Features outlives the call and has the right sType.
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        let shader_float16 = v12.shader_float16 != 0;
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
        };

        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let mut en12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(shader_float16);
        let dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).push_next(&mut en12);
        // SAFETY: `pd` is a physical device of `instance`; create info, the chained Vulkan12Features (supported, as
        // queried above) and the arrays it points to outlive the call.
        let device_h = unsafe { instance.create_device(pd, &dinfo, None) }.map_err(|e| vk_err("vkCreateDevice", e))?;
        let (entry, instance) = guard.0.take().ok_or_else(|| WlError::new(ErrorKind::Internal, "instance guard"))?;
        let ctx = Arc::new(Ctx { leak: AtomicBool::new(false), device: device_h, instance, _entry: entry });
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
            timestamps,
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
            let qinfo = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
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
        let t = pick_type(&self.mem, u32::MAX, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let h = self.mem.memory_types[t as usize].heap_index as usize;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: `pd` belongs to the instance in `ctx` (API 1.2, so the 1.1 entry point is valid); this is a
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
        let wants: &[vk::MemoryPropertyFlags] = match kind {
            BufKind::Device => &[vk::MemoryPropertyFlags::DEVICE_LOCAL],
            BufKind::Upload => &[host],
            BufKind::Readback => &[host | vk::MemoryPropertyFlags::HOST_CACHED, host],
        };
        let d = &self.ctx.device;
        let bi = vk::BufferCreateInfo::default().size(bytes).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info.
        let handle = unsafe { d.create_buffer(&bi, None) }.map_err(|e| vk_err("vkCreateBuffer", e))?;
        let mut buf = Buffer { ctx: self.ctx.clone(), buffer: handle, memory: vk::DeviceMemory::null(), bytes, kind };
        // SAFETY: `handle` was just created on this device.
        let req = unsafe { d.get_buffer_memory_requirements(handle) };
        let ty = wants.iter().find_map(|w| pick_type(&self.mem, req.memory_type_bits, *w)).ok_or_else(|| {
            WlError::new(ErrorKind::Resource, format!("no suitable Vulkan memory type for a {kind:?} buffer"))
        })?;
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: valid device; size and type index come from the buffer's requirements.
        buf.memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| vk_err("vkAllocateMemory", e))?;
        // SAFETY: buffer and memory belong to this device, memory is large enough, offset 0, not yet bound.
        unsafe { d.bind_buffer_memory(handle, buf.memory, 0) }.map_err(|e| vk_err("vkBindBufferMemory", e))?;
        Ok(buf)
    }

    /// `bindings` storage-buffer bindings at set 0, bindings 0..bindings, COMPUTE stage (1..=MAX_BINDINGS).
    pub(crate) fn kernel(&self, spv: &[u8], bindings: u32, push_bytes: u32) -> Result<Kernel, WlError> {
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
        let mut k = Kernel {
            ctx: self.ctx.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            bindings,
            push_bytes,
        };
        let layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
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
        let sizes =
            [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(bindings)];
        let dpi = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
        // SAFETY: as above.
        k.pool = unsafe { d.create_descriptor_pool(&dpi, None) }.map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
        let dai = vk::DescriptorSetAllocateInfo::default().descriptor_pool(k.pool).set_layouts(&layouts);
        // SAFETY: the pool has room for exactly this one set.
        let sets = unsafe { d.allocate_descriptor_sets(&dai) }.map_err(|e| vk_err("vkAllocateDescriptorSets", e))?;
        k.set = sets[0];
        Ok(k)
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

        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmd = self.cmd;
        let use_ts = self.timestamps;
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
        // validate_transfers) and each pass's pipeline is bound by record_bind before record_dispatches.
        let end = unsafe {
            if use_ts {
                d.cmd_reset_query_pool(cmd, self.query, 0, 2);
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
            record_dispatches(d, cmd, &job.stress);
            if use_ts {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.query, 1);
            }
            if let Some(c) = &job.check {
                cmd_barrier(d, cmd, cs, cs, sw, sr | sw);
                record_bind(d, cmd, c);
                record_dispatches(d, cmd, c);
            }
            if !job.copies_out.is_empty() {
                cmd_barrier(d, cmd, cs, tr, sw, trd);
                record_copies(d, cmd, job.copies_out);
                cmd_barrier(d, cmd, tr, vk::PipelineStageFlags::HOST, tw, vk::AccessFlags::HOST_READ);
            }
            d.end_command_buffer(cmd)
        };
        end.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        self.submit_wait(timeout)?;
        if !use_ts {
            return Ok(None);
        }
        let mut ts = [0u64; 2];
        // SAFETY: the query pool has two timestamp queries that the finished submit wrote.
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
        let delta = ts[1].wrapping_sub(ts[0]) & mask;
        Ok(Some(delta as f64 * f64::from(self.info.timestamp_period_ns)))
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
        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmds = [self.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        // SAFETY: queue, fence and command buffer belong to this device; the fence is unsignaled and unused.
        unsafe { d.queue_submit(self.queue, &submit, self.fence) }.map_err(|e| {
            let e = vk_err("vkQueueSubmit", e);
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
                return Err(self.poison(e));
            }
            Err(e) => {
                let e = vk_err("vkWaitForFences", e);
                return Err(self.poison(e));
            }
        }
        // SAFETY: the fence is signaled and no work is pending, so it can be reset.
        unsafe { d.reset_fences(&[self.fence]) }.map_err(|e| {
            let e = vk_err("vkResetFences", e);
            self.poison(e)
        })?;
        Ok(())
    }
}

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

/// Records the dispatches of a pass with a compute barrier between consecutive ones.
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state with this pass's pipeline bound (`record_bind`).
unsafe fn record_dispatches(d: &Device, cmd: vk::CommandBuffer, p: &Pass<'_>) {
    let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
    for i in 0..p.dispatches {
        // SAFETY: per the contract `cmd` is recording with this pass's pipeline bound.
        unsafe { d.cmd_dispatch(cmd, p.groups_x, 1, 1) };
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

#[cfg(test)]
mod tests {
    use super::*;

    const T: Duration = Duration::from_secs(10);
    const WORDS: usize = 1024;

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
}
