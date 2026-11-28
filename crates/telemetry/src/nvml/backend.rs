//! NVML access: the `NvmlBackend` seam and the real `nvml-wrapper` implementation.

use super::NvmlOpenError;
use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, PerformanceState, TemperatureSensor};
use nvml_wrapper::error::NvmlError;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Mutex;

/// One per-device metric the provider may expose. Values are returned already in the channel's unit (see table in mod.rs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuMetric {
    /// MHz, `clock_info(Graphics)`.
    GraphicsClock,
    /// MHz, `clock_info(SM)`.
    SmClock,
    /// MHz, `clock_info(Memory)`.
    MemClock,
    /// W, `power_usage()` (mW / 1000).
    Power,
    /// W, `enforced_power_limit()` (mW / 1000).
    PowerLimit,
    /// Celsius, `temperature(Gpu)`.
    Temperature,
    /// Percent, `utilization_rates().gpu`.
    Utilization,
    /// Percent, `utilization_rates().memory`.
    MemUtilization,
    /// Percent, `memory_info()` used / total.
    VramUsed,
    /// 0..15, `performance_state()`.
    PState,
    /// Percent, `fan_speed(0)`.
    Fan,
    /// Cumulative count, `pcie_replay_counter()`.
    PcieReplay,
    /// Current PCIe generation.
    PcieGen,
    /// Current PCIe lane count.
    PcieWidth,
    /// Raw clock-limit reason bits, `current_throttle_reasons()`.
    ClockReasons,
}

/// Why one metric read failed.
#[derive(Debug, Clone, PartialEq)]
pub enum ReadError {
    /// The device or driver does not support this metric.
    NotSupported,
    /// Any other failure, with the NVML message.
    Failed(String),
}

/// A GPU as the provider sees it. Never carries a UUID, serial or board part number.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuDevice {
    /// NVML device index.
    pub index: u32,
    /// Marketing name.
    pub name: String,
    /// PCI bus id (empty when unavailable).
    pub pci_bus_id: String,
}

/// What the provider needs from NVML.
pub trait NvmlBackend: Send {
    /// Number of NVIDIA devices.
    fn device_count(&mut self) -> Result<u32, NvmlOpenError>;
    /// Identify one device.
    fn device(&mut self, index: u32) -> Result<GpuDevice, NvmlOpenError>;
    /// Read `metrics` on one device, one handle lookup per call. Outer Err = device handle unavailable (e.g. GPU lost);
    /// inner results are per metric, same order/length as `metrics`.
    fn read(&mut self, index: u32, metrics: &[GpuMetric]) -> Result<Vec<Result<f64, ReadError>>, ReadError>;
}

/// The process-wide NVML handle. `Device<'nvml>` borrows `&Nvml`, so the handle is leaked once and lives for the process;
/// a failed init leaves this `None` so a later open (e.g. the GUI's next run) can retry.
static SHARED: Mutex<Option<&'static Nvml>> = Mutex::new(None);

/// Real backend over `nvml-wrapper`.
pub struct WrapperBackend {
    nvml: &'static Nvml,
}

fn candidate_paths() -> Vec<PathBuf> {
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| OsString::from("C:\\Windows"));
    let pf = std::env::var_os("ProgramFiles").unwrap_or_else(|| OsString::from("C:\\Program Files"));
    vec![
        PathBuf::from(root).join("System32").join("nvml.dll"),
        PathBuf::from(pf).join("NVIDIA Corporation").join("NVSMI").join("nvml.dll"),
    ]
}

impl WrapperBackend {
    /// Load NVML from an absolute, known location (never a bare-name DLL search: the process may be elevated).
    pub fn open() -> Result<Self, NvmlOpenError> {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(nvml) = *shared {
            return Ok(Self { nvml });
        }
        let mut last_err = None;
        for path in candidate_paths().into_iter().filter(|p| p.exists()) {
            match Nvml::builder().lib_path(path.as_os_str()).init() {
                Ok(nvml) => {
                    let nvml: &'static Nvml = Box::leak(Box::new(nvml));
                    *shared = Some(nvml);
                    return Ok(Self { nvml });
                }
                Err(e) => last_err = Some(format!("{}: {e}", path.display())),
            }
        }
        Err(match last_err {
            Some(e) => NvmlOpenError::Init(e),
            None => NvmlOpenError::NotInstalled,
        })
    }
}

fn read_err(e: NvmlError) -> ReadError {
    match e {
        NvmlError::NotSupported => ReadError::NotSupported,
        other => ReadError::Failed(other.to_string()),
    }
}

fn pstate_number(p: PerformanceState) -> Result<f64, ReadError> {
    use PerformanceState::*;
    let n = match p {
        Zero => 0,
        One => 1,
        Two => 2,
        Three => 3,
        Four => 4,
        Five => 5,
        Six => 6,
        Seven => 7,
        Eight => 8,
        Nine => 9,
        Ten => 10,
        Eleven => 11,
        Twelve => 12,
        Thirteen => 13,
        Fourteen => 14,
        Fifteen => 15,
        Unknown => return Err(ReadError::Failed("unknown performance state".into())),
    };
    Ok(f64::from(n))
}

fn read_one(dev: &nvml_wrapper::Device<'_>, metric: GpuMetric) -> Result<f64, ReadError> {
    use GpuMetric::*;
    match metric {
        GraphicsClock => dev.clock_info(Clock::Graphics).map(f64::from).map_err(read_err),
        SmClock => dev.clock_info(Clock::SM).map(f64::from).map_err(read_err),
        MemClock => dev.clock_info(Clock::Memory).map(f64::from).map_err(read_err),
        Power => dev.power_usage().map(|mw| f64::from(mw) / 1000.0).map_err(read_err),
        PowerLimit => dev.enforced_power_limit().map(|mw| f64::from(mw) / 1000.0).map_err(read_err),
        Temperature => dev.temperature(TemperatureSensor::Gpu).map(f64::from).map_err(read_err),
        Utilization => dev.utilization_rates().map(|u| f64::from(u.gpu)).map_err(read_err),
        MemUtilization => dev.utilization_rates().map(|u| f64::from(u.memory)).map_err(read_err),
        VramUsed => {
            let m = dev.memory_info().map_err(read_err)?;
            if m.total == 0 {
                return Err(ReadError::Failed("total memory is 0".into()));
            }
            Ok(m.used as f64 / m.total as f64 * 100.0)
        }
        PState => pstate_number(dev.performance_state().map_err(read_err)?),
        Fan => dev.fan_speed(0).map(f64::from).map_err(read_err),
        PcieReplay => dev.pcie_replay_counter().map(f64::from).map_err(read_err),
        PcieGen => dev.current_pcie_link_gen().map(f64::from).map_err(read_err),
        PcieWidth => dev.current_pcie_link_width().map(f64::from).map_err(read_err),
        // Non-strict variant: nvml-wrapper 0.13 `ThrottleReasons` lacks newer reasons that nvidia-smi shows on current
        // drivers (Board Limit, Reliability); `from_bits_truncate` drops them, which is acceptable here.
        ClockReasons => dev.current_throttle_reasons().map(|r| r.bits() as f64).map_err(read_err),
    }
}

impl NvmlBackend for WrapperBackend {
    fn device_count(&mut self) -> Result<u32, NvmlOpenError> {
        self.nvml.device_count().map_err(|e| NvmlOpenError::Call(e.to_string()))
    }

    fn device(&mut self, index: u32) -> Result<GpuDevice, NvmlOpenError> {
        let call = |e: NvmlError| NvmlOpenError::Call(e.to_string());
        let dev = self.nvml.device_by_index(index).map_err(call)?;
        let name = dev.name().map_err(call)?;
        let pci_bus_id = dev.pci_info().map(|p| p.bus_id).unwrap_or_default();
        Ok(GpuDevice { index, name, pci_bus_id })
    }

    fn read(&mut self, index: u32, metrics: &[GpuMetric]) -> Result<Vec<Result<f64, ReadError>>, ReadError> {
        let dev = self.nvml.device_by_index(index).map_err(|e| ReadError::Failed(e.to_string()))?;
        Ok(metrics.iter().map(|&m| read_one(&dev, m)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use nvml_wrapper::bitmasks::device::ThrottleReasons as T;

    #[test]
    fn reason_consts_match_wrapper() {
        assert_eq!(REASON_GPU_IDLE, T::GPU_IDLE.bits());
        assert_eq!(REASON_APPLICATIONS_CLOCKS_SETTING, T::APPLICATIONS_CLOCKS_SETTING.bits());
        assert_eq!(REASON_SW_POWER_CAP, T::SW_POWER_CAP.bits());
        assert_eq!(REASON_HW_SLOWDOWN, T::HW_SLOWDOWN.bits());
        assert_eq!(REASON_SYNC_BOOST, T::SYNC_BOOST.bits());
        assert_eq!(REASON_SW_THERMAL, T::SW_THERMAL_SLOWDOWN.bits());
        assert_eq!(REASON_HW_THERMAL, T::HW_THERMAL_SLOWDOWN.bits());
        assert_eq!(REASON_HW_POWER_BRAKE, T::HW_POWER_BRAKE_SLOWDOWN.bits());
        assert_eq!(REASON_DISPLAY_CLOCK, T::DISPLAY_CLOCK_SETTING.bits());
    }
}
