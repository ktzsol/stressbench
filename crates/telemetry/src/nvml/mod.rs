//! NVIDIA GPU telemetry over NVML (loaded at runtime from nvml.dll, so machines without the driver still run).
//!
//! Channel ids are `nvml.gpu{index}_<suffix>`; suffixes are vendor-neutral so a later ADLX/IGCL provider can reuse them
//! under its own prefix. The channel set is fixed at open: a metric that fails its probe read is omitted for the run.
//! A `viol_*` violation counter that is merely not supported (common on consumer GPUs) is omitted without a `skipped`
//! entry.

mod backend;
#[cfg(test)]
mod tests;

pub use backend::{GpuDevice, GpuMetric, NvmlBackend, ReadError, WrapperBackend};

use crate::{ChannelDesc, ChannelKind, PcieCaps, Reading, TelemetryDevice, TelemetryProvider};
use std::time::Instant;

/// One NVML GPU's PCIe link: current state and the best link its slot allows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NvmlPcieLink {
    /// NVML device index.
    pub index: u32,
    /// Marketing name.
    pub name: String,
    /// PCI bus id, e.g. "00000000:0A:00.0".
    pub pci_bus_id: String,
    /// Current link generation.
    pub cur_gen: Option<u32>,
    /// Current link width.
    pub cur_width: Option<u32>,
    /// Best generation reachable in this slot.
    pub max_gen: Option<u32>,
    /// Best width reachable in this slot.
    pub max_width: Option<u32>,
}

/// One entry per NVML GPU; empty when NVML is absent or init fails (never panics, never errors).
pub fn pcie_links() -> Vec<NvmlPcieLink> {
    match WrapperBackend::open() {
        Ok(b) => b.pcie_links(),
        Err(_) => Vec::new(),
    }
}

/// "00000000:0A:00.0" (hex, any case, any domain width) -> (domain, bus, device, function).
fn parse_bus_id(s: &str) -> Option<(u32, u32, u32, u32)> {
    let (rest, function) = s.trim().rsplit_once('.')?;
    let (rest, device) = rest.rsplit_once(':')?;
    let (domain, bus) = rest.rsplit_once(':')?;
    let hex = |t: &str| if t.is_empty() { None } else { u32::from_str_radix(t, 16).ok() };
    Some((hex(domain)?, hex(bus)?, hex(device)?, hex(function)?))
}

/// Same as [`parse_bus_id`] without the domain, for matching against PnP addresses.
pub fn parse_bus_id_bdf(s: &str) -> Option<(u32, u32, u32)> {
    parse_bus_id(s).map(|(_, b, d, f)| (b, d, f))
}

// Clock-event reason bits (nvmlClocksEventReason values).
/// nvmlClocksEventReasonGpuIdle
pub const REASON_GPU_IDLE: u64 = 0x1;
/// nvmlClocksEventReasonApplicationsClocksSetting
pub const REASON_APPLICATIONS_CLOCKS_SETTING: u64 = 0x2;
/// nvmlClocksEventReasonSwPowerCap
pub const REASON_SW_POWER_CAP: u64 = 0x4;
/// nvmlClocksEventReasonHwSlowdown
pub const REASON_HW_SLOWDOWN: u64 = 0x8;
/// nvmlClocksEventReasonSyncBoost
pub const REASON_SYNC_BOOST: u64 = 0x10;
/// nvmlClocksEventReasonSwThermalSlowdown
pub const REASON_SW_THERMAL: u64 = 0x20;
/// nvmlClocksEventReasonHwThermalSlowdown
pub const REASON_HW_THERMAL: u64 = 0x40;
/// nvmlClocksEventReasonHwPowerBrakeSlowdown
pub const REASON_HW_POWER_BRAKE: u64 = 0x80;
/// nvmlClocksEventReasonDisplayClockSetting
pub const REASON_DISPLAY_CLOCK: u64 = 0x100;
/// nvmlClocksEventReasonBoardLimit
pub const REASON_BOARD_LIMIT: u64 = 0x200;
/// nvmlClocksEventReasonReliability
pub const REASON_RELIABILITY: u64 = 0x400;

/// Derived `limit_power` flag: software power cap or hardware power brake.
const LIMIT_POWER_MASK: u64 = REASON_SW_POWER_CAP | REASON_HW_POWER_BRAKE;
/// Derived `limit_thermal` flag: software or hardware thermal slowdown.
const LIMIT_THERMAL_MASK: u64 = REASON_SW_THERMAL | REASON_HW_THERMAL;
/// Derived `limit_hw` flag: hardware slowdown.
const LIMIT_HW_MASK: u64 = REASON_HW_SLOWDOWN;
/// Derived `limit_board` flag: board-level voltage limit (nvidia-smi "Board Limit").
const LIMIT_BOARD_MASK: u64 = REASON_BOARD_LIMIT;
/// Derived `limit_reliability` flag: clocks lowered for part-lifetime reliability (nvidia-smi "Reliability").
const LIMIT_RELIABILITY_MASK: u64 = REASON_RELIABILITY;

/// Why NVML could not be opened.
// Named NvmlOpenError (not NvmlError) so it never collides with nvml_wrapper::error::NvmlError in backend.rs.
#[derive(Debug, thiserror::Error)]
pub enum NvmlOpenError {
    /// No candidate DLL path exists (no NVIDIA driver): callers stay quiet in Auto.
    #[error("nvml.dll not found")]
    NotInstalled,
    /// The DLL is present but load or init failed (driver not loaded, symbol missing, ...).
    #[error("NVML unavailable: {0}")]
    Init(String),
    /// NVML works but no usable GPU was found.
    #[error("no NVIDIA GPU found")]
    NoDevices,
    /// An NVML call failed while probing.
    #[error("NVML call failed: {0}")]
    Call(String),
}

/// What the probe found.
#[derive(Debug, Clone)]
pub struct NvmlInfo {
    /// Devices that are being sampled.
    pub devices: Vec<GpuDevice>,
    /// Channel count, excluding `nvml.sample_ms`.
    pub channels: usize,
    /// Metrics omitted at probe and why, per device index.
    pub skipped: Vec<(u32, GpuMetric, ReadError)>,
    /// Device indices skipped entirely at open, with the message.
    pub skipped_devices: Vec<(u32, String)>,
}

impl NvmlInfo {
    /// `"1 GPU: NVIDIA GeForce RTX 5080, 22 channels"` style summary for the CLI and GUI.
    pub fn summary(&self) -> String {
        let names: Vec<&str> = self.devices.iter().map(|d| d.name.as_str()).collect();
        format!("{} GPU: {}, {} channels", self.devices.len(), names.join(", "), self.channels)
    }

    /// `"gpu0 fan (not supported), ..."` list of omitted metrics and devices; `None` when nothing was skipped.
    pub fn skipped_summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        for (i, m, e) in &self.skipped {
            parts.push(format!("gpu{i} {} ({})", m.suffix(), describe(e)));
        }
        for (i, msg) in &self.skipped_devices {
            parts.push(format!("gpu{i} ({msg})"));
        }
        if parts.is_empty() { None } else { Some(parts.join(", ")) }
    }
}

/// Probe order; also the channel order within a device.
const ALL_METRICS: [GpuMetric; 24] = [
    GpuMetric::GraphicsClock,
    GpuMetric::SmClock,
    GpuMetric::MemClock,
    GpuMetric::Power,
    GpuMetric::PowerLimit,
    GpuMetric::Temperature,
    GpuMetric::CoreVoltage,
    GpuMetric::Utilization,
    GpuMetric::MemUtilization,
    GpuMetric::VramUsed,
    GpuMetric::PState,
    GpuMetric::Fan,
    GpuMetric::PcieReplay,
    GpuMetric::PcieGen,
    GpuMetric::PcieWidth,
    GpuMetric::ClockReasons,
    GpuMetric::ViolPower,
    GpuMetric::ViolThermal,
    GpuMetric::ViolSyncBoost,
    GpuMetric::ViolBoardLimit,
    GpuMetric::ViolLowUtil,
    GpuMetric::ViolReliability,
    GpuMetric::ViolTotalAppClocks,
    GpuMetric::ViolTotalBaseClocks,
];

impl GpuMetric {
    /// Channel id suffix (after `gpu{index}_`).
    pub fn suffix(self) -> &'static str {
        self.table().0
    }

    /// (suffix, name template with `{i}`, unit, kind).
    fn table(self) -> (&'static str, &'static str, &'static str, ChannelKind) {
        use ChannelKind::*;
        match self {
            GpuMetric::GraphicsClock => ("graphics_clock", "GPU{i} graphics clock", "MHz", ClockMhz),
            GpuMetric::SmClock => ("sm_clock", "GPU{i} SM clock", "MHz", ClockMhz),
            GpuMetric::MemClock => ("mem_clock", "GPU{i} memory clock", "MHz", ClockMhz),
            GpuMetric::Power => ("power", "GPU{i} power", "W", PowerW),
            GpuMetric::PowerLimit => ("power_limit", "GPU{i} power limit", "W", PowerW),
            GpuMetric::Temperature => ("temp", "GPU{i} temperature", "C", TemperatureC),
            GpuMetric::CoreVoltage => ("core_voltage", "GPU{i} core voltage (driver-reported)", "V", VoltageV),
            GpuMetric::Utilization => ("util", "GPU{i} utilisation", "%", Percent),
            GpuMetric::MemUtilization => ("mem_util", "GPU{i} memory-controller utilisation", "%", Percent),
            GpuMetric::VramUsed => ("vram_used", "GPU{i} VRAM used", "%", Percent),
            GpuMetric::PState => ("pstate", "GPU{i} P-state", "", Other),
            GpuMetric::Fan => ("fan", "GPU{i} fan", "%", Percent),
            GpuMetric::PcieReplay => ("pcie_replay", "GPU{i} PCIe replays", "count", Counter),
            GpuMetric::PcieGen => ("pcie_gen", "GPU{i} PCIe gen", "", Other),
            GpuMetric::PcieWidth => ("pcie_width", "GPU{i} PCIe width (lanes)", "", Other),
            GpuMetric::ClockReasons => ("clock_reasons", "GPU{i} clock-limit reasons (raw bits)", "bits", Other),
            // Ids must not end in "_limit": the GUI treats those as limit lines (gui/src/monitor.rs).
            GpuMetric::ViolPower => ("viol_power", "GPU{i} power-limited time (cumulative)", "ms", Counter),
            GpuMetric::ViolThermal => ("viol_thermal", "GPU{i} thermal-limited time (cumulative)", "ms", Counter),
            GpuMetric::ViolSyncBoost => ("viol_sync_boost", "GPU{i} sync-boost-limited time (cumulative)", "ms", Counter),
            GpuMetric::ViolBoardLimit => ("viol_board", "GPU{i} board-limited time (cumulative)", "ms", Counter),
            GpuMetric::ViolLowUtil => ("viol_low_util", "GPU{i} low-utilisation-limited time (cumulative)", "ms", Counter),
            GpuMetric::ViolReliability => ("viol_reliability", "GPU{i} reliability-limited time (cumulative)", "ms", Counter),
            GpuMetric::ViolTotalAppClocks => {
                ("viol_total_app_clocks", "GPU{i} time below application clocks (cumulative)", "ms", Counter)
            }
            GpuMetric::ViolTotalBaseClocks => {
                ("viol_total_base_clocks", "GPU{i} time below base clocks (cumulative)", "ms", Counter)
            }
        }
    }
}

/// Derived 0/1 flags from the clock-reason bits: (suffix, name template, mask).
const FLAGS: [(&str, &str, u64); 5] = [
    ("limit_power", "GPU{i} power-limited", LIMIT_POWER_MASK),
    ("limit_thermal", "GPU{i} thermal-limited", LIMIT_THERMAL_MASK),
    ("limit_hw", "GPU{i} hardware slowdown", LIMIT_HW_MASK),
    ("limit_board", "GPU{i} board-limited", LIMIT_BOARD_MASK),
    ("limit_reliability", "GPU{i} reliability-limited", LIMIT_RELIABILITY_MASK),
];

/// What is sampled on one device.
struct DeviceState {
    index: u32,
    metrics: Vec<GpuMetric>,
    /// Channel id per metric, parallel to `metrics`.
    ids: Vec<String>,
    /// Ids of the derived flags, parallel to `FLAGS`.
    flag_ids: [String; 5],
}

/// NVML telemetry provider.
pub struct NvmlProvider<B: NvmlBackend = WrapperBackend> {
    backend: B,
    devices: Vec<DeviceState>,
    channels: Vec<ChannelDesc>,
    info: NvmlInfo,
}

fn desc(id: String, name: String, unit: &str, kind: ChannelKind) -> ChannelDesc {
    ChannelDesc { id, name, unit: unit.to_string(), kind }
}

impl NvmlProvider<WrapperBackend> {
    /// Load NVML and probe every GPU.
    pub fn open() -> Result<Self, NvmlOpenError> {
        Self::with_backend(WrapperBackend::open()?)
    }
}

impl<B: NvmlBackend> NvmlProvider<B> {
    /// Probe the backend and build the channel list.
    pub fn with_backend(mut backend: B) -> Result<Self, NvmlOpenError> {
        let count = backend.device_count()?;
        if count == 0 {
            return Err(NvmlOpenError::NoDevices);
        }
        let mut channels = Vec::new();
        let mut devices = Vec::new();
        let mut infos = Vec::new();
        let mut skipped = Vec::new();
        let mut skipped_devices = Vec::new();
        for index in 0..count {
            let dev = match backend.device(index) {
                Ok(d) => d,
                Err(e) => {
                    skipped_devices.push((index, e.to_string()));
                    continue;
                }
            };
            let probe = match backend.read(index, &ALL_METRICS) {
                Ok(p) => p,
                Err(e) => {
                    skipped_devices.push((index, describe(&e)));
                    continue;
                }
            };
            let mut metrics = Vec::new();
            for (&m, r) in ALL_METRICS.iter().zip(probe) {
                match r {
                    Ok(_) => metrics.push(m),
                    // Consumer GPUs often lack the violation counters: do not flood the skipped list with them.
                    Err(ReadError::NotSupported) if m.is_violation() => {}
                    Err(e) => skipped.push((index, m, e)),
                }
            }
            if metrics.is_empty() {
                skipped_devices.push((index, "no readable metrics".to_string()));
                continue;
            }
            let mut ids = Vec::new();
            for &m in &metrics {
                let (suffix, name, unit, kind) = m.table();
                let id = format!("nvml.gpu{index}_{suffix}");
                channels.push(desc(id.clone(), name.replace("{i}", &index.to_string()), unit, kind));
                ids.push(id);
                if m == GpuMetric::ClockReasons {
                    for (fs, fname, _) in FLAGS {
                        channels.push(desc(
                            format!("nvml.gpu{index}_{fs}"),
                            fname.replace("{i}", &index.to_string()),
                            "",
                            ChannelKind::Other,
                        ));
                    }
                }
            }
            let flag_ids = FLAGS.map(|(fs, _, _)| format!("nvml.gpu{index}_{fs}"));
            devices.push(DeviceState { index, metrics, ids, flag_ids });
            infos.push(dev);
        }
        if devices.is_empty() {
            return Err(NvmlOpenError::NoDevices);
        }
        let info = NvmlInfo { devices: infos, channels: channels.len(), skipped, skipped_devices };
        channels.push(desc("nvml.sample_ms".into(), "NVML sample time".into(), "ms", ChannelKind::Other));
        Ok(Self { backend, devices, channels, info })
    }

    /// What the probe found.
    pub fn info(&self) -> &NvmlInfo {
        &self.info
    }
}

fn describe(e: &ReadError) -> String {
    match e {
        ReadError::NotSupported => "not supported".to_string(),
        ReadError::Failed(msg) => msg.clone(),
    }
}

fn push(out: &mut Vec<Reading>, id: &str, value: f64) {
    if value.is_finite() {
        out.push(Reading { channel: id.to_string(), value });
    }
}

impl<B: NvmlBackend> TelemetryProvider for NvmlProvider<B> {
    fn name(&self) -> &str {
        "nvml"
    }

    fn channels(&self) -> Vec<ChannelDesc> {
        self.channels.clone()
    }

    fn devices(&self) -> Vec<TelemetryDevice> {
        self.info
            .devices
            .iter()
            .map(|d| TelemetryDevice {
                provider: "nvml".to_string(),
                channel_prefix: format!("nvml.gpu{}_", d.index),
                name: d.name.clone(),
                pci_bus_id: Some(d.pci_bus_id.clone()).filter(|s| !s.is_empty()),
                pcie: Some(PcieCaps {
                    max_gen: d.pcie_max_gen,
                    max_width: d.pcie_max_width,
                    device_max_gen: d.pcie_device_max_gen,
                    device_max_width: d.pcie_device_max_width,
                })
                .filter(|c| *c != PcieCaps::default()),
            })
            .collect()
    }

    fn sample(&mut self) -> Vec<Reading> {
        let t0 = Instant::now();
        let mut out = Vec::new();
        for dev in &self.devices {
            let Ok(results) = self.backend.read(dev.index, &dev.metrics) else {
                continue;
            };
            for ((&m, id), r) in dev.metrics.iter().zip(&dev.ids).zip(results) {
                let Ok(v) = r else { continue };
                push(&mut out, id, v);
                if m == GpuMetric::ClockReasons && v.is_finite() && v >= 0.0 {
                    let bits = v as u64;
                    for ((_, _, mask), fid) in FLAGS.iter().zip(&dev.flag_ids) {
                        push(&mut out, fid, if bits & mask != 0 { 1.0 } else { 0.0 });
                    }
                }
            }
        }
        push(&mut out, "nvml.sample_ms", t0.elapsed().as_secs_f64() * 1e3);
        out
    }
}
