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

/// One submit: optional copy, `dispatches` dispatches, optional copy back.
pub(crate) struct Job<'a> {
    pub kernel: &'a Kernel,
    pub work: &'a Buffer,
    pub copy_in: Option<&'a Buffer>,
    pub copy_out: Option<&'a Buffer>,
    pub push: &'a [u8],
    pub groups_x: u32,
    pub dispatches: u32,
}

pub(crate) struct Gpu {
    ctx: Arc<Ctx>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    query: vk::QueryPool,
    mem: vk::PhysicalDeviceMemoryProperties,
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
        // SAFETY: valid physical device of this instance. An enumeration error is treated as "extension unsupported".
        let has_pci = unsafe { instance.enumerate_device_extension_properties(pd) }.is_ok_and(|exts| {
            exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == vk::EXT_PCI_BUS_INFO_NAME))
        });
        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        let mut pci_props = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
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
        };

        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo);
        // SAFETY: `pd` is a physical device of `instance`; create info and the arrays it points to outlive the call.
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

    pub(crate) fn kernel(&self, spv: &[u8], push_bytes: u32) -> Result<Kernel, WlError> {
        self.check()?;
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
            push_bytes,
        };
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let li = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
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
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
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

    /// Records and submits one command buffer; returns GPU nanoseconds of the dispatch section if timestamps work.
    pub(crate) fn run(&mut self, job: &Job<'_>, timeout: Duration) -> Result<Option<f64>, WlError> {
        self.check()?;
        if job.push.len() != job.kernel.push_bytes as usize || job.dispatches == 0 {
            return Err(WlError::new(ErrorKind::Internal, "run: bad push size or zero dispatches"));
        }
        let ctx = self.ctx.clone();
        let d = &ctx.device;
        let cmd = self.cmd;
        let use_ts = self.timestamps;
        let barrier = |src: vk::PipelineStageFlags,
                       dst: vk::PipelineStageFlags,
                       sa: vk::AccessFlags,
                       da: vk::AccessFlags| {
            let mb = [vk::MemoryBarrier::default().src_access_mask(sa).dst_access_mask(da)];
            // SAFETY: `cmd` is in the recording state for the whole closure's lifetime (see below).
            unsafe { d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &mb, &[], &[]) };
        };
        let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
        let tr = vk::PipelineStageFlags::TRANSFER;
        let (sw, sr) = (vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
        let (tw, trd) = (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ);

        let binfo = [vk::DescriptorBufferInfo::default().buffer(job.work.buffer).offset(0).range(vk::WHOLE_SIZE)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(job.kernel.set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&binfo)];
        // SAFETY: the previous submit on this command buffer / descriptor set has completed (every run waits on its
        // fence, and a timed-out Gpu is poisoned and never gets here); all handles belong to this device.
        let rec = unsafe {
            d.update_descriptor_sets(&write, &[]);
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        };
        rec.map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        // SAFETY: `cmd` is recording; the buffers, kernel and query pool belong to this device and outlive the
        // submit (the caller holds them and the fence wait below completes before returning); copy regions are within
        // the buffers whose sizes the caller chose (copies use the work buffer size, which every buffer matches).
        let end = unsafe {
            if use_ts {
                d.cmd_reset_query_pool(cmd, self.query, 0, 2);
            }
            if let Some(src) = job.copy_in {
                let region = [vk::BufferCopy::default().size(job.work.bytes.min(src.bytes))];
                d.cmd_copy_buffer(cmd, src.buffer, job.work.buffer, &region);
                barrier(tr, cs, tw, sr | sw);
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, job.kernel.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                job.kernel.pipeline_layout,
                0,
                &[job.kernel.set],
                &[],
            );
            d.cmd_push_constants(cmd, job.kernel.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, job.push);
            if use_ts {
                d.cmd_write_timestamp(cmd, cs, self.query, 0);
            }
            for i in 0..job.dispatches {
                d.cmd_dispatch(cmd, job.groups_x, 1, 1);
                if i + 1 < job.dispatches {
                    barrier(cs, cs, sw, sr | sw);
                }
            }
            if use_ts {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.query, 1);
            }
            if let Some(dst) = job.copy_out {
                barrier(cs, tr, sw, trd);
                let region = [vk::BufferCopy::default().size(job.work.bytes.min(dst.bytes))];
                d.cmd_copy_buffer(cmd, job.work.buffer, dst.buffer, &region);
                barrier(tr, vk::PipelineStageFlags::HOST, tw, vk::AccessFlags::HOST_READ);
            }
            d.end_command_buffer(cmd)
        };
        end.map_err(|e| vk_err("vkEndCommandBuffer", e))?;

        let cmds = [cmd];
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
