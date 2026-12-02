//! Telemetry provider contract.
#![forbid(unsafe_code)]

pub mod amd_zen;
pub mod cpu;
pub mod hwerr;
pub mod intel_msr;
pub mod nvml;
pub mod spd;
pub mod synthetic;

use serde::{Deserialize, Serialize};

/// Kind of a telemetry channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    /// Clock in MHz.
    ClockMhz,
    /// Effective clock in MHz.
    EffectiveClockMhz,
    /// Temperature in Celsius.
    TemperatureC,
    /// Power in watts.
    PowerW,
    /// Voltage in volts.
    VoltageV,
    /// Percentage.
    Percent,
    /// Monotonic counter.
    Counter,
    /// Anything else.
    Other,
}

/// Description of a channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelDesc {
    /// Globally unique id: "<provider>.<channel>".
    pub id: String,
    /// Human name.
    pub name: String,
    /// Unit string.
    pub unit: String,
    /// Channel kind.
    pub kind: ChannelKind,
}

/// One sampled value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reading {
    /// Channel id.
    pub channel: String,
    /// Sampled value.
    pub value: f64,
}

/// A physical device a provider reads, so analysis can tie its channels to a stressed device.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetryDevice {
    /// Provider name, e.g. "nvml".
    pub provider: String,
    /// Prefix of this device's channel ids, e.g. "nvml.gpu0_".
    pub channel_prefix: String,
    /// Human name.
    pub name: String,
    /// PCI address as the provider reports it (NVML: busId "00000000:01:00.0"); None if unknown.
    pub pci_bus_id: Option<String>,
    /// PCIe link capability; None when the provider knows none of it.
    pub pcie: Option<PcieCaps>,
}

/// PCIe link capability of a telemetry device. All fields optional; None = unknown.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PcieCaps {
    /// Best link generation reachable in this slot (NVML max_pcie_link_gen = min(device, host)).
    pub max_gen: Option<u32>,
    /// Best link width reachable in this slot.
    pub max_width: Option<u32>,
    /// The device's own maximum generation (PnP DEVPKEY_PciDevice_MaxLinkSpeed).
    pub device_max_gen: Option<u32>,
    /// The device's own maximum width (PnP DEVPKEY_PciDevice_MaxLinkWidth).
    pub device_max_width: Option<u32>,
}

/// A source of telemetry samples.
pub trait TelemetryProvider: Send {
    /// Provider name.
    fn name(&self) -> &str;
    /// All channels this provider reports.
    fn channels(&self) -> Vec<ChannelDesc>;
    /// Physical devices this provider reads (default: none).
    fn devices(&self) -> Vec<TelemetryDevice> {
        Vec::new()
    }
    /// Called on the sampler thread at the configured interval. Must not block for longer than ~10 ms.
    fn sample(&mut self) -> Vec<Reading>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_device_without_pcie_deserializes() {
        let d: TelemetryDevice =
            serde_json::from_str(r#"{"provider":"nvml","channel_prefix":"nvml.gpu0_","name":"X","pci_bus_id":null}"#)
                .unwrap();
        assert_eq!(d.pcie, None);
        assert_eq!(d.name, "X");
    }
}
