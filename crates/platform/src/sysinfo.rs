//! Per-run system information.
use crate::Topology;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use windows::Wdk::System::SystemServices::RtlGetVersion;
use windows::Win32::System::Registry::{
    HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ, RRF_SUBKEY_WOW6464KEY, RegGetValueW,
};
use windows::Win32::System::SystemInformation::{
    FIRMWARE_TABLE_PROVIDER, GetSystemFirmwareTable, GlobalMemoryStatusEx, MEMORYSTATUSEX, OSVERSIONINFOW,
};
use windows::core::{PCWSTR, w};

/// Operating system.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OsInfo {
    /// Major version.
    pub major: u32,
    /// Minor version.
    pub minor: u32,
    /// Build number.
    pub build: u32,
    /// Update build revision.
    pub ubr: Option<u32>,
    /// e.g. "25H2".
    pub display_version: Option<String>,
    /// e.g. "Windows 11 Pro".
    pub product_name: Option<String>,
}

/// CPU identification from CPUID.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuInfo {
    /// Vendor string.
    pub vendor: String,
    /// Brand string.
    pub brand: String,
    /// Effective family.
    pub family: u32,
    /// Effective model.
    pub model: u32,
    /// Stepping.
    pub stepping: u32,
    /// CPUID.1:ECX[31]: running under a hypervisor (on Windows with VBS/Hyper-V this is the root partition).
    pub hypervisor: bool,
}

/// Firmware (SMBIOS) identification.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FirmwareInfo {
    /// BIOS vendor.
    pub bios_vendor: Option<String>,
    /// BIOS version.
    pub bios_version: Option<String>,
    /// BIOS release date.
    pub bios_date: Option<String>,
    /// Baseboard manufacturer.
    pub board_manufacturer: Option<String>,
    /// Baseboard product.
    pub board_product: Option<String>,
    /// Populated memory devices (SMBIOS Type 17), in table order.
    pub memory_devices: Vec<MemoryDevice>,
}

/// One populated memory device (SMBIOS Type 17). Every field is optional because the BIOS may omit it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryDevice {
    /// Device locator, e.g. "DIMM_A2".
    pub locator: Option<String>,
    /// Bank locator.
    pub bank_locator: Option<String>,
    /// Size in MiB.
    pub size_mib: Option<u64>,
    /// Decoded memory type, e.g. "DDR5".
    pub memory_type: Option<String>,
    /// Decoded form factor, e.g. "DIMM".
    pub form_factor: Option<String>,
    /// Rated maximum speed in MT/s.
    pub speed_mts: Option<u32>,
    /// Configured speed in MT/s.
    pub configured_speed_mts: Option<u32>,
    /// Module manufacturer.
    pub manufacturer: Option<String>,
    /// Module part number.
    pub part_number: Option<String>,
    /// Rank count.
    pub rank: Option<u8>,
    /// Total width in bits (including ECC).
    pub total_width: Option<u16>,
    /// Data width in bits.
    pub data_width: Option<u16>,
    /// Configured voltage in mV.
    pub configured_voltage_mv: Option<u16>,
}

/// One GPU adapter.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuInfo {
    /// Adapter name.
    pub name: String,
    /// PCI vendor id.
    pub vendor_id: u32,
    /// PCI device id.
    pub device_id: u32,
    /// Dedicated video memory in bytes.
    pub dedicated_vram_bytes: u64,
}

/// Everything captured about the machine at run start.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SystemInfo {
    /// Schema version of this structure (1).
    pub schema: u32,
    /// OS.
    pub os: OsInfo,
    /// CPU.
    pub cpu: CpuInfo,
    /// Topology.
    pub topology: Topology,
    /// Total physical memory in bytes.
    pub memory_total_bytes: u64,
    /// Firmware.
    pub firmware: FirmwareInfo,
    /// GPUs.
    pub gpus: Vec<GpuInfo>,
    /// PawnIO probe.
    pub pawnio: pawnio::Probe,
    /// One line per failed sub-collector.
    pub warnings: Vec<String>,
}

/// Decode (family, model, stepping) from CPUID leaf 1 EAX.
pub fn decode_family_model(eax: u32) -> (u32, u32, u32) {
    let stepping = eax & 0xF;
    let base_model = (eax >> 4) & 0xF;
    let base_family = (eax >> 8) & 0xF;
    let ext_model = (eax >> 16) & 0xF;
    let ext_family = (eax >> 20) & 0xFF;
    let family = if base_family == 0xF { base_family + ext_family } else { base_family };
    let model = if base_family == 0xF || base_family == 6 { (ext_model << 4) | base_model } else { base_model };
    (family, model, stepping)
}

#[cfg(target_arch = "x86_64")]
fn cpu_info() -> Result<CpuInfo, String> {
    use core::arch::x86_64::{__cpuid, __get_cpuid_max};
    let (max_leaf, _) = __get_cpuid_max(0);
    if max_leaf < 1 {
        return Err("CPUID leaf 1 unavailable".into());
    }
    let l0 = __cpuid(0);
    let mut vendor = Vec::with_capacity(12);
    for r in [l0.ebx, l0.edx, l0.ecx] {
        vendor.extend_from_slice(&r.to_le_bytes());
    }
    let l1 = __cpuid(1);
    let (family, model, stepping) = decode_family_model(l1.eax);
    let hypervisor = (l1.ecx >> 31) & 1 == 1;
    let brand = if __cpuid(0x8000_0000).eax >= 0x8000_0004 {
        let mut b = Vec::with_capacity(48);
        for leaf in 0x8000_0002u32..=0x8000_0004 {
            let r = __cpuid(leaf);
            for v in [r.eax, r.ebx, r.ecx, r.edx] {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        String::from_utf8_lossy(&b).trim_matches(|c: char| c == '\0' || c.is_whitespace()).to_string()
    } else {
        String::new()
    };
    Ok(CpuInfo { vendor: String::from_utf8_lossy(&vendor).into_owned(), brand, family, model, stepping, hypervisor })
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_info() -> Result<CpuInfo, String> {
    Err("CPUID requires x86_64".into())
}

const NT_KEY: PCWSTR = w!(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion");

fn reg_dword(name: PCWSTR) -> Option<u32> {
    let mut v = 0u32;
    let mut size = 4u32;
    // SAFETY: `v` and `size` are valid for the call; size matches the buffer.
    let r = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            NT_KEY,
            name,
            RRF_RT_REG_DWORD | RRF_SUBKEY_WOW6464KEY,
            None,
            Some((&mut v as *mut u32).cast()),
            Some(&mut size),
        )
    };
    r.is_ok().then_some(v)
}

fn reg_string(name: PCWSTR) -> Option<String> {
    let mut size = 0u32;
    let flags = RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY;
    // SAFETY: size query with a null data pointer; `size` is valid for the call.
    let r = unsafe { RegGetValueW(HKEY_LOCAL_MACHINE, NT_KEY, name, flags, None, None, Some(&mut size)) };
    if r.is_err() || size == 0 {
        return None;
    }
    let mut buf = vec![0u16; (size as usize).div_ceil(2) + 1];
    let mut size2 = u32::try_from((buf.len() - 1) * 2).unwrap_or(u32::MAX);
    // SAFETY: `buf` holds at least `size2` bytes; `size2` is valid for the call.
    let r = unsafe {
        RegGetValueW(HKEY_LOCAL_MACHINE, NT_KEY, name, flags, None, Some(buf.as_mut_ptr().cast()), Some(&mut size2))
    };
    if r.is_err() {
        return None;
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let s = String::from_utf16_lossy(&buf[..end]);
    let s = s.trim();
    (!s.is_empty()).then(|| s.to_string())
}

fn os_info() -> Result<OsInfo, String> {
    let mut v = OSVERSIONINFOW { dwOSVersionInfoSize: size_of::<OSVERSIONINFOW>() as u32, ..Default::default() };
    // SAFETY: `v` is a valid OSVERSIONINFOW with its size field set.
    let st = unsafe { RtlGetVersion(&mut v) };
    if st.0 < 0 {
        return Err(format!("RtlGetVersion: NTSTATUS 0x{:08X}", st.0 as u32));
    }
    Ok(OsInfo {
        major: v.dwMajorVersion,
        minor: v.dwMinorVersion,
        build: v.dwBuildNumber,
        ubr: reg_dword(w!("UBR")),
        display_version: reg_string(w!("DisplayVersion")),
        product_name: reg_string(w!("ProductName")),
    })
}

fn memory_total() -> Result<u64, String> {
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `m` is a valid MEMORYSTATUSEX with dwLength set.
    unsafe { GlobalMemoryStatusEx(&mut m) }.map_err(|e| format!("GlobalMemoryStatusEx: {e}"))?;
    Ok(m.ullTotalPhys)
}

fn firmware() -> Result<FirmwareInfo, String> {
    const RSMB: FIRMWARE_TABLE_PROVIDER = FIRMWARE_TABLE_PROVIDER(0x5253_4D42);
    // SAFETY: None buffer = size query.
    let n = unsafe { GetSystemFirmwareTable(RSMB, 0, None) } as usize;
    if n == 0 {
        return Err(format!("GetSystemFirmwareTable: {}", std::io::Error::last_os_error()));
    }
    let mut buf = vec![0u8; n];
    // SAFETY: the buffer is `n` bytes long.
    let got = unsafe { GetSystemFirmwareTable(RSMB, 0, Some(&mut buf)) } as usize;
    if got == 0 {
        return Err(format!("GetSystemFirmwareTable: {}", std::io::Error::last_os_error()));
    }
    buf.truncate(got.min(n));
    Ok(crate::parse_smbios(&buf))
}

impl SystemInfo {
    /// Collect everything; never panics or fails. Failures go to `warnings`.
    pub fn collect() -> SystemInfo {
        let mut s = SystemInfo { schema: 1, ..SystemInfo::default() };
        fn take<T: Default>(name: &str, r: Result<T, String>, w: &mut Vec<String>) -> T {
            r.unwrap_or_else(|e| {
                w.push(format!("{name}: {e}"));
                T::default()
            })
        }
        let mut w = Vec::new();
        s.os = take("os", os_info(), &mut w);
        s.cpu = take("cpu", cpu_info(), &mut w);
        s.topology = take("topology", Topology::detect().map_err(|e| e.to_string()), &mut w);
        s.memory_total_bytes = take("memory", memory_total(), &mut w);
        s.firmware = take("firmware", firmware(), &mut w);
        s.gpus = take("gpu", crate::gpu::enumerate(), &mut w);
        s.pawnio = pawnio::probe();
        s.warnings = w;
        s
    }
}

/// System info collected once per process.
pub fn cached() -> &'static SystemInfo {
    static CACHE: OnceLock<SystemInfo> = OnceLock::new();
    CACHE.get_or_init(SystemInfo::collect)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_model_decoding() {
        assert_eq!(decode_family_model(0x00B4_0F40), (0x1A, 0x44, 0));
        assert_eq!(decode_family_model(0x0009_06EA), (6, 0x9E, 0xA));
    }

    #[test]
    fn collect_does_not_panic() {
        let s = SystemInfo::collect();
        assert_eq!(s.schema, 1);
    }

    #[test]
    fn cpu_info_without_hypervisor_field_defaults_false() {
        let c: CpuInfo =
            serde_json::from_str(r#"{"vendor":"AuthenticAMD","brand":"x","family":26,"model":68,"stepping":0}"#).unwrap();
        assert!(!c.hypervisor);
    }
}
