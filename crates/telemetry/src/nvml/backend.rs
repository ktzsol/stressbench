//! NVML access: the `NvmlBackend` seam and the real `nvml-wrapper` implementation.

use super::NvmlOpenError;
use nvml_wrapper::Nvml;
use nvml_wrapper::bitmasks::device::ThrottleReasons;
use nvml_wrapper::enum_wrappers::device::{Clock, PerformancePolicy, PerformanceState, TemperatureSensor};
use nvml_wrapper::error::{Bits, NvmlError};
use std::collections::HashMap;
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
    /// Volts, driver-reported core voltage through NVAPI (NVML has no voltage API); absent without NVAPI.
    CoreVoltage,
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
    /// Raw clock-limit reason bits, `current_throttle_reasons_strict()` (keeps bits newer than the wrapper knows).
    ClockReasons,
    /// ms, cumulative, `violation_status(PerformancePolicy::Power)`.
    ViolPower,
    /// ms, cumulative, `violation_status(PerformancePolicy::Thermal)`.
    ViolThermal,
    /// ms, cumulative, `violation_status(PerformancePolicy::SyncBoost)`.
    ViolSyncBoost,
    /// ms, cumulative, `violation_status(PerformancePolicy::BoardLimit)`.
    ViolBoardLimit,
    /// ms, cumulative, `violation_status(PerformancePolicy::LowUtilization)`.
    ViolLowUtil,
    /// ms, cumulative, `violation_status(PerformancePolicy::Reliability)`.
    ViolReliability,
    /// ms, cumulative, `violation_status(PerformancePolicy::TotalAppClocks)`.
    ViolTotalAppClocks,
    /// ms, cumulative, `violation_status(PerformancePolicy::TotalBaseClocks)`.
    ViolTotalBaseClocks,
}

impl GpuMetric {
    /// One of the cumulative violation-time counters (consumer GPUs often lack them).
    pub(super) fn is_violation(self) -> bool {
        use GpuMetric::*;
        matches!(
            self,
            ViolPower
                | ViolThermal
                | ViolSyncBoost
                | ViolBoardLimit
                | ViolLowUtil
                | ViolReliability
                | ViolTotalAppClocks
                | ViolTotalBaseClocks
        )
    }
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
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuDevice {
    /// NVML device index.
    pub index: u32,
    /// Marketing name.
    pub name: String,
    /// PCI bus id (empty when unavailable).
    pub pci_bus_id: String,
    /// Best link generation reachable in this slot (NVML max_pcie_link_gen).
    pub pcie_max_gen: Option<u32>,
    /// Best link width reachable in this slot.
    pub pcie_max_width: Option<u32>,
    /// The device's own maximum generation (PnP), when resolvable.
    pub pcie_device_max_gen: Option<u32>,
    /// The device's own maximum width (PnP), when resolvable.
    pub pcie_device_max_width: Option<u32>,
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
    /// NVML device index -> PCI bus number, resolved once per device for the NVAPI voltage read.
    buses: HashMap<u32, u32>,
}

/// The only place nvml.dll is loaded from: `<GetSystemDirectoryW>\nvml.dll`. Windows 11 drivers are DCH and install it
/// to System32 (the old `Program Files\NVIDIA Corporation\NVSMI` copy is the pre-DCH location), and the path comes from
/// the OS, not from an environment variable a caller could redirect.
fn candidate_paths() -> Vec<PathBuf> {
    platform::system_directory().map(|d| d.join("nvml.dll")).into_iter().collect()
}

impl WrapperBackend {
    /// Load NVML from an absolute, known location (never a bare-name DLL search: the process may be elevated).
    pub fn open() -> Result<Self, NvmlOpenError> {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(nvml) = *shared {
            return Ok(Self { nvml, buses: HashMap::new() });
        }
        let mut last_err = None;
        for path in candidate_paths().into_iter().filter(|p| p.exists()) {
            match Nvml::builder().lib_path(path.as_os_str()).init() {
                Ok(nvml) => {
                    let nvml: &'static Nvml = Box::leak(Box::new(nvml));
                    *shared = Some(nvml);
                    return Ok(Self { nvml, buses: HashMap::new() });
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

impl WrapperBackend {
    /// One entry per NVML GPU with current and slot-max link; a device that fails to open is skipped.
    pub(super) fn pcie_links(&self) -> Vec<super::NvmlPcieLink> {
        let Ok(count) = self.nvml.device_count() else { return Vec::new() };
        let mut out = Vec::new();
        for index in 0..count {
            let Ok(dev) = self.nvml.device_by_index(index) else { continue };
            let Ok(name) = dev.name() else { continue };
            out.push(super::NvmlPcieLink {
                index,
                name,
                pci_bus_id: dev.pci_info().map(|p| p.bus_id).unwrap_or_default(),
                cur_gen: dev.current_pcie_link_gen().ok(),
                cur_width: dev.current_pcie_link_width().ok(),
                max_gen: dev.max_pcie_link_gen().ok(),
                max_width: dev.max_pcie_link_width().ok(),
            });
        }
        out
    }
}

fn read_err(e: NvmlError) -> ReadError {
    match e {
        NvmlError::NotSupported => ReadError::NotSupported,
        other => ReadError::Failed(other.to_string()),
    }
}

/// Raw clock-event-reason bits from the strict wrapper call. `ThrottleReasons` (nvml-wrapper 0.13) lacks Board Limit
/// (0x200) and Reliability (0x400); the strict call then reports `IncorrectBits` carrying the whole raw mask.
pub(super) fn reason_bits(r: Result<ThrottleReasons, NvmlError>) -> Result<u64, ReadError> {
    match r {
        Ok(reasons) => Ok(reasons.bits()),
        Err(NvmlError::IncorrectBits(Bits::U64(b))) => Ok(b),
        Err(NvmlError::IncorrectBits(Bits::U32(b))) => Ok(u64::from(b)),
        Err(e) => Err(read_err(e)),
    }
}

/// Violation counter of one policy in ms (NVML reports ns); `reference_time` is not needed.
fn violation_ms(dev: &nvml_wrapper::Device<'_>, policy: PerformancePolicy) -> Result<f64, ReadError> {
    dev.violation_status(policy).map(|v| v.violation_time as f64 / 1e6).map_err(read_err)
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

fn nvapi_err(e: platform::nvapi::NvapiError) -> ReadError {
    match e {
        platform::nvapi::NvapiError::Unsupported => ReadError::NotSupported,
        other => ReadError::Failed(other.to_string()),
    }
}

/// `bus` is the device's PCI bus number, needed only by `CoreVoltage`.
fn read_one(dev: &nvml_wrapper::Device<'_>, bus: Option<u32>, metric: GpuMetric) -> Result<f64, ReadError> {
    use GpuMetric::*;
    match metric {
        GraphicsClock => dev.clock_info(Clock::Graphics).map(f64::from).map_err(read_err),
        SmClock => dev.clock_info(Clock::SM).map(f64::from).map_err(read_err),
        MemClock => dev.clock_info(Clock::Memory).map(f64::from).map_err(read_err),
        Power => dev.power_usage().map(|mw| f64::from(mw) / 1000.0).map_err(read_err),
        PowerLimit => dev.enforced_power_limit().map(|mw| f64::from(mw) / 1000.0).map_err(read_err),
        Temperature => dev.temperature(TemperatureSensor::Gpu).map(f64::from).map_err(read_err),
        CoreVoltage => match bus {
            Some(b) => platform::nvapi::core_voltage(b).map_err(nvapi_err),
            None => Err(ReadError::Failed("PCI bus unavailable".into())),
        },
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
        // Strict variant: its IncorrectBits payload carries the raw mask, so bits newer than nvml-wrapper 0.13's
        // `ThrottleReasons` (Board Limit 0x200, Reliability 0x400) are kept instead of truncated.
        ClockReasons => reason_bits(dev.current_throttle_reasons_strict()).map(|b| b as f64),
        ViolPower => violation_ms(dev, PerformancePolicy::Power),
        ViolThermal => violation_ms(dev, PerformancePolicy::Thermal),
        ViolSyncBoost => violation_ms(dev, PerformancePolicy::SyncBoost),
        ViolBoardLimit => violation_ms(dev, PerformancePolicy::BoardLimit),
        ViolLowUtil => violation_ms(dev, PerformancePolicy::LowUtilization),
        ViolReliability => violation_ms(dev, PerformancePolicy::Reliability),
        ViolTotalAppClocks => violation_ms(dev, PerformancePolicy::TotalAppClocks),
        ViolTotalBaseClocks => violation_ms(dev, PerformancePolicy::TotalBaseClocks),
    }
}

/// The device's own max link (gen, width) from PnP, matched by bus/device/function (PnP has no domain). Any error or
/// no match -> (None, None).
#[cfg(windows)]
fn pnp_device_max(pci_bus_id: &str) -> (Option<u32>, Option<u32>) {
    let Some((_, bus, device, function)) = super::parse_bus_id(pci_bus_id) else { return (None, None) };
    match platform::pcie::find_by_bdf(bus, device, function) {
        Ok(Some(d)) => (d.link.max_speed.and_then(platform::pcie::gen_of), d.link.max_width),
        _ => (None, None),
    }
}

#[cfg(not(windows))]
fn pnp_device_max(_pci_bus_id: &str) -> (Option<u32>, Option<u32>) {
    (None, None)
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
        let pcie_max_gen = dev.max_pcie_link_gen().ok();
        let pcie_max_width = dev.max_pcie_link_width().ok();
        let (pcie_device_max_gen, pcie_device_max_width) = pnp_device_max(&pci_bus_id);
        Ok(GpuDevice {
            index,
            name,
            pci_bus_id,
            pcie_max_gen,
            pcie_max_width,
            pcie_device_max_gen,
            pcie_device_max_width,
        })
    }

    fn read(&mut self, index: u32, metrics: &[GpuMetric]) -> Result<Vec<Result<f64, ReadError>>, ReadError> {
        let dev = self.nvml.device_by_index(index).map_err(|e| ReadError::Failed(e.to_string()))?;
        let bus = if metrics.contains(&GpuMetric::CoreVoltage) {
            match self.buses.get(&index) {
                Some(&b) => Some(b),
                None => {
                    let b = dev.pci_info().ok().map(|p| p.bus);
                    if let Some(b) = b {
                        self.buses.insert(index, b);
                    }
                    b
                }
            }
        } else {
            None
        };
        Ok(metrics.iter().map(|&m| read_one(&dev, bus, m)).collect())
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

    #[test]
    fn new_reason_bits_unknown_to_wrapper() {
        assert_eq!(REASON_BOARD_LIMIT, 0x200);
        assert_eq!(REASON_RELIABILITY, 0x400);
        assert_eq!(T::all().bits() & (REASON_BOARD_LIMIT | REASON_RELIABILITY), 0);
    }

    #[cfg(windows)]
    #[test]
    fn candidate_paths_is_system_directory_only() {
        let paths = super::candidate_paths();
        assert_eq!(paths.len(), 1, "{paths:?}");
        assert!(paths[0].is_absolute());
        assert_eq!(paths[0].file_name().unwrap(), "nvml.dll");
        assert_eq!(paths[0].parent().unwrap(), platform::system_directory().unwrap());
    }
}
