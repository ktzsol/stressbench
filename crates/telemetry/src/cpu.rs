//! Vendor dispatch for the PawnIO CPU telemetry providers (AMD Zen, Intel).
use crate::TelemetryProvider;
use crate::amd_zen::{AmdZenProvider, ZenInfo};
use crate::intel_msr::{IntelInfo, IntelMsrProvider};
use std::path::Path;

/// Failure to open the CPU provider: message plus optional PawnIO install hint.
#[derive(Debug, Clone)]
pub struct CpuOpenError {
    /// Error message.
    pub msg: String,
    /// PawnIO install hint, if the failure was a PawnIO one.
    pub hint: Option<&'static str>,
}

impl std::fmt::Display for CpuOpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for CpuOpenError {}

/// An opened CPU provider and its one-line description.
pub struct CpuProvider {
    /// The provider.
    pub provider: Box<dyn TelemetryProvider>,
    /// One-line description, e.g. "amd via PawnIO (16 cores, ...)".
    pub summary: String,
}

/// Which CPU provider a vendor string selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuVendor {
    /// "AuthenticAMD".
    Amd,
    /// "GenuineIntel".
    Intel,
    /// Anything else.
    Other,
}

/// Pure dispatch on a vendor string.
pub fn cpu_vendor(vendor: &str) -> CpuVendor {
    match vendor {
        "AuthenticAMD" => CpuVendor::Amd,
        "GenuineIntel" => CpuVendor::Intel,
        _ => CpuVendor::Other,
    }
}

/// Open the AMD Zen or Intel provider according to the CPU vendor.
pub fn open_cpu_provider(module_dir: &Path) -> Result<CpuProvider, CpuOpenError> {
    let vendor = platform::cached().cpu.vendor.clone();
    match cpu_vendor(&vendor) {
        CpuVendor::Amd => {
            let p = AmdZenProvider::open(module_dir)
                .map_err(|e| CpuOpenError { msg: e.to_string(), hint: e.hint() })?;
            let summary = amd_summary(p.info());
            Ok(CpuProvider { provider: Box::new(p), summary })
        }
        CpuVendor::Intel => {
            let p = IntelMsrProvider::open(module_dir)
                .map_err(|e| CpuOpenError { msg: e.to_string(), hint: e.hint() })?;
            let summary = intel_summary(p.info());
            Ok(CpuProvider { provider: Box::new(p), summary })
        }
        CpuVendor::Other => Err(CpuOpenError {
            msg: format!(
                "unsupported CPU vendor {vendor} (CPU telemetry needs AMD Zen or Intel Sandy Bridge or later)"
            ),
            hint: None,
        }),
    }
}

/// One-line AMD description.
pub fn amd_summary(i: &ZenInfo) -> String {
    format!(
        "amd via PawnIO ({} cores, P0 {} MHz, tctl {}{})",
        i.cores,
        i.p0_mhz.map_or("n/a".to_string(), |v| format!("{v:.0}")),
        if i.tctl { "on" } else { "off" },
        i.smu_table.map_or(String::new(), |v| format!(", smu {v:#010x}"))
    )
}

/// One-line Intel description.
pub fn intel_summary(i: &IntelInfo) -> String {
    let power = match (i.package_power, i.pp0_power) {
        (true, true) => "pkg+pp0",
        (true, false) => "pkg",
        (false, true) => "pp0",
        (false, false) => "off",
    };
    format!(
        "intel via PawnIO ({} cores{}, base {} MHz, temp {}, power {}, vid {}/{} cores)",
        i.cores,
        if i.hybrid { ", hybrid" } else { "" },
        i.base_mhz.map_or("n/a".to_string(), |v| format!("{v:.0}")),
        if i.core_temp || i.package_temp { "on" } else { "off" },
        power,
        i.vid_cores,
        i.cores
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amd_zen::VidScheme;

    #[test]
    fn vendor_dispatch() {
        assert_eq!(cpu_vendor("AuthenticAMD"), CpuVendor::Amd);
        assert_eq!(cpu_vendor("GenuineIntel"), CpuVendor::Intel);
        assert_eq!(cpu_vendor("Other"), CpuVendor::Other);
    }

    #[test]
    fn amd_text_unchanged() {
        let mut i = ZenInfo {
            family: 0x19,
            cores: 16,
            p0_mhz: Some(4300.0),
            energy_unit_j: 1.0,
            tctl: true,
            hw_pstate: false,
            vid_scheme: VidScheme::Unknown,
            ccds: Vec::new(),
            smu_table: None,
        };
        assert_eq!(amd_summary(&i), "amd via PawnIO (16 cores, P0 4300 MHz, tctl on)");
        i.smu_table = Some(0x0062_0205);
        assert_eq!(amd_summary(&i), "amd via PawnIO (16 cores, P0 4300 MHz, tctl on, smu 0x00620205)");
    }

    fn intel(cores: usize, hybrid: bool, base: Option<f64>, temp: bool, pp0: bool, vid: usize) -> IntelInfo {
        IntelInfo {
            family: 6,
            model: 0x9A,
            cores,
            hybrid,
            base_mhz: base,
            tjmax_c: if temp { Some(100.0) } else { None },
            core_temp: temp,
            temp_cores: if temp { cores } else { 0 },
            package_temp: false,
            energy_unit_j: Some(1.0),
            package_power: true,
            pp0_power: pp0,
            ratio_cores: cores,
            vid_cores: vid,
        }
    }

    #[test]
    fn intel_text() {
        assert_eq!(
            intel_summary(&intel(24, true, Some(3200.0), true, true, 8)),
            "intel via PawnIO (24 cores, hybrid, base 3200 MHz, temp on, power pkg+pp0, vid 8/24 cores)"
        );
        assert_eq!(
            intel_summary(&intel(4, false, None, false, false, 0)),
            "intel via PawnIO (4 cores, base n/a MHz, temp off, power pkg, vid 0/4 cores)"
        );
    }
}
