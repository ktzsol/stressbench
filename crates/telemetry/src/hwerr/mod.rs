//! Hardware error detection: WHEA event log subscription and AMD SMCA MCA polling.
pub mod kernel_whea;
pub mod mca;
pub mod postmortem;
#[cfg(test)]
mod tests;
pub mod whea;

use platform::LogicalProcessor;
use serde::{Deserialize, Serialize};

/// Where a detection came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HwErrorOrigin {
    /// Windows Event Log (Microsoft-Windows-WHEA-Logger).
    Whea,
    /// Polled machine-check banks.
    Mca,
    /// Kernel-WHEA/Operational event 42 (WHEA event log entry).
    KernelWhea,
}

/// Severity of a detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HwSeverity {
    /// Informational.
    Info,
    /// Corrected error.
    Corrected,
    /// Deferred error.
    Deferred,
    /// Uncorrected error.
    Uncorrected,
    /// Fatal error.
    Fatal,
}

/// Failing component class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HwComponent {
    /// Processor core.
    ProcessorCore,
    /// AMD northbridge / data fabric.
    Northbridge,
    /// Memory.
    Memory,
    /// PCI Express.
    Pcie,
    /// PCI bus or device.
    Pci,
    /// Generic or unspecified.
    Generic,
    /// Anything else.
    Other,
}

/// One detected hardware error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HwError {
    /// Source of the detection.
    pub origin: HwErrorOrigin,
    /// Severity.
    pub severity: HwSeverity,
    /// Component class.
    pub component: HwComponent,
    /// WHEA EventID.
    #[serde(default)]
    pub event_id: Option<u32>,
    /// WHEA EventRecordID.
    #[serde(default)]
    pub record_id: Option<u64>,
    /// TimeCreated@SystemTime verbatim.
    #[serde(default)]
    pub time_created: Option<String>,
    /// APIC id of the reporting processor.
    #[serde(default)]
    pub apic_id: Option<u32>,
    /// Logical processor, when known.
    #[serde(default)]
    pub lp: Option<LogicalProcessor>,
    /// MCA bank.
    #[serde(default)]
    pub bank: Option<u32>,
    /// MCi_STATUS.
    #[serde(default)]
    pub mci_status: Option<u64>,
    /// MCi_ADDR.
    #[serde(default)]
    pub mci_addr: Option<u64>,
    /// MCi_MISC.
    #[serde(default)]
    pub mci_misc: Option<u64>,
    /// WHEA error type.
    #[serde(default)]
    pub error_type: Option<u32>,
    /// MCA_IPID of the bank, when read.
    #[serde(default)]
    pub mca_ipid: Option<u64>,
    /// MCA_SYND, when STATUS.SyndV was set.
    #[serde(default)]
    pub mci_synd: Option<u64>,
    /// WHEA_EVENT_LOG_ENTRY_ID of a Kernel-WHEA event 42 (0x8000_00xx).
    #[serde(default)]
    pub entry_id: Option<u32>,
    /// MCA baseline hit (taken before the run).
    #[serde(default)]
    pub preexisting: bool,
    /// One human-readable line.
    pub detail: String,
}

impl HwError {
    /// Whether this detection fails the run: not pre-existing, not informational and not a PCIe/PCI AER event
    /// (those are reported but never fail a CPU run).
    pub fn counts(&self) -> bool {
        !self.preexisting && self.severity != HwSeverity::Info && !matches!(self.component, HwComponent::Pcie | HwComponent::Pci)
    }
}

/// A source of hardware error detections.
pub trait HwErrorSource: Send {
    /// Source name.
    fn name(&self) -> &str;
    /// Non-blocking. Returns detections since the previous call (may be empty).
    fn poll(&mut self) -> Vec<HwError>;
    /// Called once after the run stops. Must not skip because of interval gates. Default: `poll()`.
    fn finish(&mut self) -> Vec<HwError> {
        self.poll()
    }
}
