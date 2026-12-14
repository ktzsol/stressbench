//! Read-only NVIDIA core voltage through the undocumented NVAPI `NvAPI_GPU_ClientVoltRailsGetStatus` (the call
//! LibreHardwareMonitor uses; NVML has no voltage API). `nvapi64.dll` is loaded by absolute path from the Windows system
//! directory (GetSystemDirectoryW) and only queried: nothing here ever sets or changes a GPU setting. On non-Windows
//! every function returns [`NvapiError::Unsupported`].

/// Why an NVAPI read failed.
#[derive(Debug, Clone, thiserror::Error)]
pub enum NvapiError {
    /// NVAPI exists only on Windows.
    #[error("NVAPI is not supported on this platform")]
    Unsupported,
    /// `nvapi64.dll` could not be loaded or initialised.
    #[error("NVAPI unavailable: {0}")]
    Load(String),
    /// The driver does not export this NVAPI function.
    #[error("NVAPI function not available: {0}")]
    Missing(&'static str),
    /// An NVAPI call returned a non-zero status.
    #[error("NVAPI {call} failed with status {code}")]
    Status {
        /// Call name.
        call: &'static str,
        /// Raw `NvAPI_Status` (negative = error).
        code: i32,
    },
    /// No NVAPI GPU sits on this PCI bus.
    #[error("no NVAPI GPU on PCI bus {0}")]
    NoGpu(u32),
    /// The driver reported 0 V (rail not powered or not reported).
    #[error("the driver reported 0 V")]
    Zero,
}

/// One NVAPI physical GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvapiGpu {
    /// PCI bus number (`NvAPI_GPU_GetBusId`), the same number as the bus in NVML's PCI bus id.
    pub bus: u32,
}

/// `NV_GPU_CLIENT_VOLT_RAILS_STATUS_V1` as LibreHardwareMonitor lays it out: 0x4C bytes, core voltage in microvolts at
/// byte offset 0x28.
#[repr(C)]
#[cfg_attr(not(windows), allow(dead_code))]
struct VoltRails {
    version: u32,
    _r0: [u32; 9],
    core_uv: u32,
    _r1: [u32; 8],
}

const _: () = assert!(core::mem::size_of::<VoltRails>() == 0x4C);

/// Struct version: size in the low 16 bits, structure revision 1 in the high bits.
#[cfg_attr(not(windows), allow(dead_code))]
const VOLT_RAILS_VERSION: u32 = 0x4C | (1 << 16);

impl VoltRails {
    #[cfg_attr(not(windows), allow(dead_code))]
    fn zeroed_v1() -> Self {
        Self { version: VOLT_RAILS_VERSION, _r0: [0; 9], core_uv: 0, _r1: [0; 8] }
    }

    /// The 19 raw words, in memory order.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn words(&self) -> [u32; 19] {
        let mut w = [0u32; 19];
        w[0] = self.version;
        w[1..10].copy_from_slice(&self._r0);
        w[10] = self.core_uv;
        w[11..19].copy_from_slice(&self._r1);
        w
    }
}

/// Microvolts to volts.
#[cfg_attr(not(windows), allow(dead_code))]
fn volts(core_uv: u32) -> f64 {
    f64::from(core_uv) / 1e6
}

/// Physical GPUs NVAPI enumerates, in NVAPI order.
pub fn gpus() -> Result<Vec<NvapiGpu>, NvapiError> {
    imp::gpus()
}

/// The 19 raw u32 words of the ClientVoltRails status of the GPU on PCI bus `bus` (probe and diagnostics).
pub fn raw_volt_rails(bus: u32) -> Result<[u32; 19], NvapiError> {
    imp::rails(bus).map(|r| r.words())
}

/// Driver-reported core voltage in volts of the GPU on PCI bus `bus`; `Err(Zero)` when the driver reports 0.
pub fn core_voltage(bus: u32) -> Result<f64, NvapiError> {
    match imp::rails(bus)?.core_uv {
        0 => Err(NvapiError::Zero),
        uv => Ok(volts(uv)),
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{NvapiError, NvapiGpu, VoltRails};

    pub(super) fn gpus() -> Result<Vec<NvapiGpu>, NvapiError> {
        Err(NvapiError::Unsupported)
    }

    pub(super) fn rails(_bus: u32) -> Result<VoltRails, NvapiError> {
        Err(NvapiError::Unsupported)
    }
}

#[cfg(windows)]
mod imp {
    use super::{NvapiError, NvapiGpu, VoltRails};
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
    use windows::core::{PCWSTR, s};

    const MAX_PHYSICAL_GPUS: usize = 64;
    const ID_INITIALIZE: u32 = 0x0150_E828;
    const ID_ENUM_PHYSICAL_GPUS: u32 = 0xE5AC_921F;
    const ID_GET_BUS_ID: u32 = 0x1BE0_B8E5;
    const ID_VOLT_RAILS_GET_STATUS: u32 = 0x465F_9BCF;

    type QueryFn = unsafe extern "C" fn(u32) -> *mut c_void;
    type InitFn = unsafe extern "C" fn() -> i32;
    type EnumFn = unsafe extern "C" fn(*mut [*mut c_void; MAX_PHYSICAL_GPUS], *mut i32) -> i32;
    type BusIdFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
    type VoltFn = unsafe extern "C" fn(*mut c_void, *mut VoltRails) -> i32;

    /// Loaded and initialised NVAPI. Handles are kept as `usize` so the struct is Send + Sync without unsafe impls.
    struct Api {
        volt: VoltFn,
        /// (PCI bus, physical GPU handle).
        gpus: Vec<(u32, usize)>,
        /// NVAPI is not documented as thread safe: every call goes through this lock.
        lock: Mutex<()>,
    }

    static API: OnceLock<Result<Api, NvapiError>> = OnceLock::new();

    fn api() -> Result<&'static Api, NvapiError> {
        API.get_or_init(load).as_ref().map_err(Clone::clone)
    }

    /// Resolve one NVAPI function by id.
    ///
    /// # Safety
    /// `F` must be the `extern "C"` function-pointer type NVAPI documents for `id`, and `query` must be the loaded
    /// `nvapi_QueryInterface`.
    unsafe fn resolve<F: Copy>(query: QueryFn, id: u32, name: &'static str) -> Result<F, NvapiError> {
        const { assert!(core::mem::size_of::<F>() == core::mem::size_of::<*mut c_void>()) };
        // SAFETY: `query` is the driver's nvapi_QueryInterface; it only looks the id up and returns null when unknown.
        let p = unsafe { query(id) };
        if p.is_null() {
            return Err(NvapiError::Missing(name));
        }
        // SAFETY: `F` is a function-pointer type (pointer-sized, checked above) and `p` is the non-null entry point
        // the driver returned for exactly this id.
        Ok(unsafe { core::mem::transmute_copy::<*mut c_void, F>(&p) })
    }

    fn status(call: &'static str, code: i32) -> Result<(), NvapiError> {
        if code == 0 { Ok(()) } else { Err(NvapiError::Status { call, code }) }
    }

    /// `nvapi64.dll` in the OS-reported system directory (GetSystemDirectoryW), not an environment-derived path.
    pub(super) fn dll_path() -> Option<PathBuf> {
        crate::system_directory().map(|d| d.join("nvapi64.dll"))
    }

    fn load() -> Result<Api, NvapiError> {
        let Some(path) = dll_path() else {
            return Err(NvapiError::Load("Windows system directory unavailable".into()));
        };
        if !path.exists() {
            return Err(NvapiError::Load(format!("{} not found", path.display())));
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 absolute path that outlives the call. The module is never freed
        // (process lifetime), so the function pointers resolved below stay valid.
        let module = unsafe { LoadLibraryExW(PCWSTR(wide.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .map_err(|e| NvapiError::Load(format!("{}: {e}", path.display())))?;
        // SAFETY: `module` is a valid loaded module and the name is a NUL-terminated ASCII literal.
        let Some(q) = (unsafe { GetProcAddress(module, s!("nvapi_QueryInterface")) }) else {
            return Err(NvapiError::Missing("nvapi_QueryInterface"));
        };
        // SAFETY: nvapi_QueryInterface has the signature `void *(unsigned int)`; both sides are plain function pointers.
        let query: QueryFn = unsafe { core::mem::transmute::<unsafe extern "system" fn() -> isize, QueryFn>(q) };
        // SAFETY: the types match NVIDIA's nvapi_interface.h declarations for these ids (ClientVoltRails: LHM layout).
        let (init, enum_gpus, bus_id, volt) = unsafe {
            (
                resolve::<InitFn>(query, ID_INITIALIZE, "NvAPI_Initialize")?,
                resolve::<EnumFn>(query, ID_ENUM_PHYSICAL_GPUS, "NvAPI_EnumPhysicalGPUs")?,
                resolve::<BusIdFn>(query, ID_GET_BUS_ID, "NvAPI_GPU_GetBusId")?,
                resolve::<VoltFn>(query, ID_VOLT_RAILS_GET_STATUS, "NvAPI_GPU_ClientVoltRailsGetStatus")?,
            )
        };
        // SAFETY: NvAPI_Initialize takes no arguments.
        status("Initialize", unsafe { init() })?;
        let mut handles = [std::ptr::null_mut::<c_void>(); MAX_PHYSICAL_GPUS];
        let mut count: i32 = 0;
        // SAFETY: both pointers reference live locals of the sizes the call expects (64 handles and a count).
        status("EnumPhysicalGPUs", unsafe { enum_gpus(&mut handles, &mut count) })?;
        let mut gpus = Vec::new();
        for &h in handles.iter().take(usize::try_from(count).unwrap_or(0).min(MAX_PHYSICAL_GPUS)) {
            let mut bus = 0u32;
            // SAFETY: `h` is a handle NVAPI just enumerated and `bus` is a live u32.
            if unsafe { bus_id(h, &mut bus) } == 0 {
                gpus.push((bus, h as usize));
            }
        }
        Ok(Api { volt, gpus, lock: Mutex::new(()) })
    }

    pub(super) fn gpus() -> Result<Vec<NvapiGpu>, NvapiError> {
        Ok(api()?.gpus.iter().map(|&(bus, _)| NvapiGpu { bus }).collect())
    }

    /// Query the voltage rails of the GPU on `bus`.
    pub(super) fn rails(bus: u32) -> Result<VoltRails, NvapiError> {
        let api = api()?;
        let handle = api.gpus.iter().find(|g| g.0 == bus).map(|g| g.1).ok_or(NvapiError::NoGpu(bus))?;
        let mut rails = VoltRails::zeroed_v1();
        let _guard = api.lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `handle` was enumerated by NVAPI for this process (handles stay valid for the process lifetime) and
        // `rails` is a live, zero-initialised 0x4C-byte struct with its version set; the call only reads GPU state.
        let code = unsafe { (api.volt)(handle as *mut c_void, &mut rails) };
        status("ClientVoltRailsGetStatus", code)?;
        Ok(rails)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvapi_struct_layout_and_version() {
        assert_eq!(core::mem::size_of::<VoltRails>(), 0x4C);
        assert_eq!(core::mem::offset_of!(VoltRails, core_uv), 0x28);
        assert_eq!(VOLT_RAILS_VERSION, 0x0001_004C);
    }

    #[test]
    fn nvapi_core_uv_is_raw_word_10() {
        let mut r = VoltRails::zeroed_v1();
        r.core_uv = 0xDEAD;
        let w = r.words();
        assert_eq!(w.len(), 19);
        assert_eq!(w[0], 0x0001_004C);
        assert_eq!(w[10], 0xDEAD);
        assert_eq!(w.iter().filter(|&&x| x != 0).count(), 2);
    }

    #[test]
    fn nvapi_microvolts_to_volts() {
        assert_eq!(volts(0), 0.0);
        assert!((volts(1_050_000) - 1.05).abs() < 1e-12);
        assert!((volts(712_500) - 0.7125).abs() < 1e-12);
    }

    #[cfg(not(windows))]
    #[test]
    fn nvapi_unsupported_off_windows() {
        assert!(matches!(gpus(), Err(NvapiError::Unsupported)));
        assert!(matches!(core_voltage(1), Err(NvapiError::Unsupported)));
    }

    #[cfg(windows)]
    #[test]
    fn nvapi_dll_path_is_in_system_directory() {
        let p = imp::dll_path().expect("system directory");
        let dir = crate::system_directory().expect("system directory");
        assert_eq!(p.parent(), Some(dir.as_path()));
        assert!(p.file_name().unwrap().eq_ignore_ascii_case("nvapi64.dll"), "{p:?}");
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU + driver"]
    fn nvapi_live_core_voltage_in_range() {
        let gpus = gpus().expect("NVAPI gpus");
        let gpu = gpus.first().expect("at least one NVAPI GPU");
        let v = core_voltage(gpu.bus).expect("core voltage");
        assert!((0.3..1.5).contains(&v), "core voltage {v} V");
    }
}
