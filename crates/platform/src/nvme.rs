//! Read-only NVMe SMART / Health Information log (page 0x02) through IOCTL_STORAGE_QUERY_PROPERTY.
//!
//! Only standard queries are issued (no Set, no admin commands) on handles opened with access 0, and the device
//! serial number is never read.
use std::ffi::c_void;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Storage::FileSystem::{
    BusTypeNvme, CreateFileW, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE,
    GetVolumeNameForVolumeMountPointW, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS as CRATE_IOCTL_EXTENTS, OPEN_EXISTING,
};
use windows::Win32::System::IO::DeviceIoControl;
use windows::Win32::System::Ioctl::{
    IOCTL_STORAGE_QUERY_PROPERTY as CRATE_IOCTL_QUERY, NVMeDataTypeLogPage, PropertyStandardQuery, ProtocolTypeNvme,
    StorageDeviceProperty, StorageDeviceProtocolSpecificProperty,
};
use windows::core::PCWSTR;

const IOCTL_STORAGE_QUERY_PROPERTY: u32 = CRATE_IOCTL_QUERY;
const IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS: u32 = CRATE_IOCTL_EXTENTS;
const PROP_STORAGE_DEVICE: u32 = StorageDeviceProperty.0 as u32;
const PROP_PROTOCOL_SPECIFIC: u32 = StorageDeviceProtocolSpecificProperty.0 as u32;
const QUERY_STANDARD: u32 = PropertyStandardQuery.0 as u32;
const PROTOCOL_TYPE_NVME: u32 = ProtocolTypeNvme.0 as u32;
const DATA_TYPE_LOG_PAGE: u32 = NVMeDataTypeLogPage.0 as u32;
// The crate has this under Win32_Storage_Nvme (feature not enabled); kept local.
const NVME_LOG_PAGE_HEALTH_INFO: u32 = 0x02;
const BUS_TYPE_NVME: u32 = BusTypeNvme.0 as u32;
const SPECIFIC_DATA_LEN: usize = 40;
const DATA_DESCRIPTOR_LEN: usize = 48;
const QUERY_LEN: usize = 8 + SPECIFIC_DATA_LEN + NvmeHealth::LOG_LEN;
const DESC_BUF_LEN: usize = 1024;
const MAX_DRIVES: u32 = 64;
const EXTENTS_HEADER_LEN: usize = 8;
const EXTENT_LEN: usize = 24;
const EXTENTS_BUF_LEN: usize = EXTENTS_HEADER_LEN + EXTENT_LEN * 16;

/// NVMe query errors.
#[derive(Debug, thiserror::Error)]
pub enum NvmeError {
    /// CreateFileW on the physical drive failed.
    #[error("open \\\\.\\PhysicalDrive{index}: {source}")]
    Open {
        /// Drive index.
        index: u32,
        /// OS error.
        source: windows::core::Error,
    },
    /// DeviceIoControl failed.
    #[error("{op}: {source}")]
    Ioctl {
        /// Failing request.
        op: &'static str,
        /// OS error.
        source: windows::core::Error,
    },
    /// The drive is not on the NVMe bus.
    #[error("not an NVMe device (bus type {bus_type})")]
    NotNvme {
        /// STORAGE_BUS_TYPE value.
        bus_type: u32,
    },
    /// CreateFileW on the volume device failed.
    #[error("open volume {path}: {source}")]
    OpenVolume {
        /// Volume device path.
        path: String,
        /// OS error.
        source: windows::core::Error,
    },
    /// The device returned something malformed.
    #[error("bad response: {0}")]
    BadResponse(String),
}

/// Identity of one physical drive (no serial number).
#[derive(Debug, Clone, PartialEq)]
pub struct DriveInfo {
    /// N in `\\.\PhysicalDriveN`.
    pub index: u32,
    /// Trimmed vendor + " " + product (vendor omitted when empty).
    pub model: String,
    /// Trimmed product revision.
    pub firmware: String,
    /// STORAGE_BUS_TYPE numeric value.
    pub bus_type: u32,
}

impl DriveInfo {
    /// True when the drive is on the NVMe bus.
    pub fn is_nvme(&self) -> bool {
        self.bus_type == BUS_TYPE_NVME
    }
}

/// Short name of a STORAGE_BUS_TYPE value, e.g. 17 -> "NVMe", 11 -> "SATA", 7 -> "USB"; "other" for unknown.
pub fn bus_label(bus_type: u32) -> &'static str {
    match bus_type {
        1 => "SCSI",
        2 => "ATAPI",
        3 => "ATA",
        4 => "1394",
        6 => "Fibre",
        7 => "USB",
        8 => "RAID",
        9 => "iSCSI",
        10 => "SAS",
        11 => "SATA",
        12 => "SD",
        13 => "MMC",
        14 => "Virtual",
        15 => "VHD",
        16 => "Storage Spaces",
        BUS_TYPE_NVME => "NVMe",
        18 => "SCM",
        19 => "UFS",
        _ => "other",
    }
}

/// Decoded SMART / Health Information log.
#[derive(Debug, Clone, PartialEq)]
pub struct NvmeHealth {
    /// Critical warning bit field.
    pub critical_warning: u8,
    /// Composite temperature; None when the raw Kelvin value is 0.
    pub composite_temp_c: Option<f64>,
    /// Available spare, percent.
    pub available_spare_pct: u8,
    /// Available spare threshold, percent.
    pub available_spare_threshold_pct: u8,
    /// Percentage used (may exceed 100).
    pub percentage_used: u8,
    /// Data units read (16-byte field saturated to u64).
    pub data_units_read: u64,
    /// Data units written; 1 unit = 1000 * 512 bytes.
    pub data_units_written: u64,
    /// Host read commands.
    pub host_read_commands: u64,
    /// Host write commands.
    pub host_write_commands: u64,
    /// Controller busy time, minutes.
    pub controller_busy_minutes: u64,
    /// Power cycles.
    pub power_cycles: u64,
    /// Power-on hours.
    pub power_on_hours: u64,
    /// Unsafe shutdowns.
    pub unsafe_shutdowns: u64,
    /// Media and data integrity errors.
    pub media_errors: u64,
    /// Error information log entries.
    pub error_log_entries: u64,
    /// Minutes above the warning composite temperature.
    pub warning_temp_minutes: u32,
    /// Minutes above the critical composite temperature.
    pub critical_temp_minutes: u32,
    /// Temperature sensors 1..=8; None when the raw value is 0.
    pub sensor_temps_c: [Option<f64>; 8],
}

fn le_u16(b: &[u8], at: usize) -> u16 {
    let mut a = [0u8; 2];
    a.copy_from_slice(&b[at..at + 2]);
    u16::from_le_bytes(a)
}

fn le_u32(b: &[u8], at: usize) -> u32 {
    let mut a = [0u8; 4];
    a.copy_from_slice(&b[at..at + 4]);
    u32::from_le_bytes(a)
}

fn le_u128_sat(b: &[u8], at: usize) -> u64 {
    let mut a = [0u8; 16];
    a.copy_from_slice(&b[at..at + 16]);
    u64::try_from(u128::from_le_bytes(a)).unwrap_or(u64::MAX)
}

fn put_u32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Kelvin to Celsius; 0 (unsupported) gives None.
pub fn kelvin_to_c(k: u16) -> Option<f64> {
    if k == 0 { None } else { Some(f64::from(k) - 273.15) }
}

/// Labels for the set bits of the critical warning byte.
pub fn critical_warning_flags(cw: u8) -> Vec<&'static str> {
    const NAMES: [&str; 8] = [
        "available spare below threshold",
        "temperature threshold",
        "reliability degraded",
        "read-only",
        "volatile memory backup failed",
        "persistent memory region read-only",
        "reserved bit 6",
        "reserved bit 7",
    ];
    (0..8).filter(|b| cw & (1 << b) != 0).map(|b| NAMES[b]).collect()
}

impl NvmeHealth {
    /// Length of the SMART / Health log page.
    pub const LOG_LEN: usize = 512;

    /// Decode a 512-byte log page.
    pub fn parse(log: &[u8]) -> Result<NvmeHealth, NvmeError> {
        if log.len() < Self::LOG_LEN {
            return Err(NvmeError::BadResponse(format!("health log is {} bytes, need {}", log.len(), Self::LOG_LEN)));
        }
        let mut sensor_temps_c = [None; 8];
        for (i, s) in sensor_temps_c.iter_mut().enumerate() {
            *s = kelvin_to_c(le_u16(log, 200 + 2 * i));
        }
        Ok(NvmeHealth {
            critical_warning: log[0],
            composite_temp_c: kelvin_to_c(le_u16(log, 1)),
            available_spare_pct: log[3],
            available_spare_threshold_pct: log[4],
            percentage_used: log[5],
            data_units_read: le_u128_sat(log, 32),
            data_units_written: le_u128_sat(log, 48),
            host_read_commands: le_u128_sat(log, 64),
            host_write_commands: le_u128_sat(log, 80),
            controller_busy_minutes: le_u128_sat(log, 96),
            power_cycles: le_u128_sat(log, 112),
            power_on_hours: le_u128_sat(log, 128),
            unsafe_shutdowns: le_u128_sat(log, 144),
            media_errors: le_u128_sat(log, 160),
            error_log_entries: le_u128_sat(log, 176),
            warning_temp_minutes: le_u32(log, 192),
            critical_temp_minutes: le_u32(log, 196),
            sensor_temps_c,
        })
    }

    /// Total bytes read (1 data unit = 512_000 bytes).
    pub fn bytes_read(&self) -> u128 {
        u128::from(self.data_units_read) * 512_000
    }

    /// Total bytes written (1 data unit = 512_000 bytes).
    pub fn bytes_written(&self) -> u128 {
        u128::from(self.data_units_written) * 512_000
    }

    /// Labels for the set critical warning bits.
    pub fn warning_flags(&self) -> Vec<&'static str> {
        critical_warning_flags(self.critical_warning)
    }
}

#[repr(C, align(8))]
struct HealthBuf([u8; QUERY_LEN]);

/// 8-aligned VOLUME_DISK_EXTENTS output buffer (header plus 16 extents).
#[repr(C, align(8))]
struct ExtentsBuf([u8; EXTENTS_BUF_LEN]);

/// u32-aligned descriptor output buffer.
#[repr(C, align(8))]
struct DescBuf([u8; DESC_BUF_LEN]);

fn build_health_query() -> HealthBuf {
    let mut b = HealthBuf([0; QUERY_LEN]);
    put_u32(&mut b.0, 0, PROP_PROTOCOL_SPECIFIC);
    put_u32(&mut b.0, 4, QUERY_STANDARD);
    put_u32(&mut b.0, 8, PROTOCOL_TYPE_NVME);
    put_u32(&mut b.0, 12, DATA_TYPE_LOG_PAGE);
    put_u32(&mut b.0, 16, NVME_LOG_PAGE_HEALTH_INFO);
    put_u32(&mut b.0, 20, 0);
    put_u32(&mut b.0, 24, SPECIFIC_DATA_LEN as u32);
    put_u32(&mut b.0, 28, NvmeHealth::LOG_LEN as u32);
    b
}

fn health_from_response(buf: &[u8], returned: usize) -> Result<NvmeHealth, NvmeError> {
    let bad = |m: &str| NvmeError::BadResponse(m.to_string());
    if buf.len() < 32 {
        return Err(bad("health response shorter than its header"));
    }
    let want = DATA_DESCRIPTOR_LEN as u32;
    if le_u32(buf, 0) != want || le_u32(buf, 4) != want {
        return Err(bad("unexpected protocol data descriptor version/size"));
    }
    let offset = le_u32(buf, 24) as usize;
    let len = le_u32(buf, 28) as usize;
    if offset < SPECIFIC_DATA_LEN {
        return Err(bad("protocol data offset overlaps the header"));
    }
    if len < NvmeHealth::LOG_LEN {
        return Err(bad("protocol data shorter than the health log"));
    }
    let start = 8usize.checked_add(offset).ok_or_else(|| bad("protocol data offset overflow"))?;
    let end = start.checked_add(NvmeHealth::LOG_LEN).ok_or_else(|| bad("protocol data offset overflow"))?;
    if end > returned.min(buf.len()) {
        return Err(bad("health log lies beyond the returned data"));
    }
    NvmeHealth::parse(&buf[start..end])
}

fn desc_string(buf: &[u8], off: usize) -> String {
    if off == 0 || off >= buf.len() {
        return String::new();
    }
    let tail = &buf[off..];
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    let s: String = tail[..end].iter().map(|&c| if c.is_ascii() { c as char } else { '?' }).collect();
    s.trim().to_string()
}

fn parse_device_descriptor(buf: &[u8]) -> Result<(String, String, u32), NvmeError> {
    if buf.len() < 32 {
        return Err(NvmeError::BadResponse(format!("device descriptor is {} bytes", buf.len())));
    }
    let vendor = desc_string(buf, le_u32(buf, 12) as usize);
    let product = desc_string(buf, le_u32(buf, 16) as usize);
    let firmware = desc_string(buf, le_u32(buf, 20) as usize);
    let bus_type = le_u32(buf, 28);
    let model = if vendor.is_empty() { product } else { format!("{vendor} {product}").trim().to_string() };
    Ok((model, firmware, bus_type))
}

struct Device(HANDLE);

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the handle is open and closed exactly once; failure is ignored.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

fn open(index: u32) -> Result<Device, NvmeError> {
    let name: Vec<u16> = format!("\\\\.\\PhysicalDrive{index}").encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `name` is a NUL-terminated wide string that outlives the call; access 0 never opens the disk for I/O;
    // no security attributes or template.
    unsafe {
        CreateFileW(
            PCWSTR(name.as_ptr()),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_FLAGS_AND_ATTRIBUTES(0),
            None,
        )
    }
    .map(Device)
    .map_err(|source| NvmeError::Open { index, source })
}

fn ioctl(dev: &Device, code: u32, op: &'static str, input: &[u8], output: &mut [u8]) -> Result<usize, NvmeError> {
    let mut returned = 0u32;
    let (in_ptr, in_len) =
        if input.is_empty() { (None, 0) } else { (Some(input.as_ptr().cast::<c_void>()), input.len() as u32) };
    // SAFETY: valid open handle; input (when non-empty) and output are distinct live slices and the lengths passed
    // are their lengths; `returned` is a valid out pointer; no overlapped I/O.
    unsafe {
        DeviceIoControl(
            dev.0,
            code,
            in_ptr,
            in_len,
            Some(output.as_mut_ptr().cast::<c_void>()),
            output.len() as u32,
            Some(&mut returned),
            None,
        )
    }
    .map_err(|source| NvmeError::Ioctl { op, source })?;
    Ok(returned as usize)
}

fn descriptor(dev: &Device) -> Result<(String, String, u32), NvmeError> {
    let mut input = [0u8; 12];
    put_u32(&mut input, 0, PROP_STORAGE_DEVICE);
    put_u32(&mut input, 4, QUERY_STANDARD);
    let mut out = DescBuf([0; DESC_BUF_LEN]);
    let n = ioctl(dev, IOCTL_STORAGE_QUERY_PROPERTY, "IOCTL_STORAGE_QUERY_PROPERTY(device descriptor)", &input, &mut out.0)?;
    parse_device_descriptor(&out.0[..n.min(DESC_BUF_LEN)])
}

/// Opens `\\.\PhysicalDrive{index}` and reads its device descriptor (no serial).
pub fn drive_info(index: u32) -> Result<DriveInfo, NvmeError> {
    let dev = open(index)?;
    let (model, firmware, bus_type) = descriptor(&dev)?;
    Ok(DriveInfo { index, model, firmware, bus_type })
}

/// Enumerates `\\.\PhysicalDrive0..=63`; drives that fail to open or describe themselves are skipped.
pub fn list_drives() -> Vec<DriveInfo> {
    (0..MAX_DRIVES).filter_map(|i| drive_info(i).ok()).collect()
}

/// Decodes a VOLUME_DISK_EXTENTS buffer into sorted, de-duplicated disk numbers.
fn parse_disk_extents(buf: &[u8], returned: usize) -> Result<Vec<u32>, NvmeError> {
    let bad = |m: &str| NvmeError::BadResponse(m.to_string());
    if returned < EXTENTS_HEADER_LEN || buf.len() < EXTENTS_HEADER_LEN {
        return Err(bad("disk extents response shorter than its header"));
    }
    let n = le_u32(buf, 0) as usize;
    let need = n
        .checked_mul(EXTENT_LEN)
        .and_then(|b| b.checked_add(EXTENTS_HEADER_LEN))
        .ok_or_else(|| bad("disk extent count overflow"))?;
    if need > returned.min(buf.len()) {
        return Err(bad("disk extents lie beyond the returned data"));
    }
    let mut v: Vec<u32> = (0..n).map(|i| le_u32(buf, EXTENTS_HEADER_LEN + i * EXTENT_LEN)).collect();
    v.sort_unstable();
    v.dedup();
    Ok(v)
}

/// Physical disk numbers backing the volume mounted at `volume_root` (as returned by `volume_info`, trailing
/// backslash required; mount-folder roots work too). Sorted, de-duplicated.
pub fn disks_for_volume(volume_root: &str) -> Result<Vec<u32>, NvmeError> {
    let root: Vec<u16> = volume_root.encode_utf16().chain(std::iter::once(0)).collect();
    let mut name = [0u16; 64];
    // SAFETY: `root` is a NUL-terminated wide string that outlives the call; `name` is a valid writable buffer whose
    // length is passed implicitly by the slice.
    unsafe { GetVolumeNameForVolumeMountPointW(PCWSTR(root.as_ptr()), &mut name) }
        .map_err(|source| NvmeError::Ioctl { op: "GetVolumeNameForVolumeMountPointW", source })?;
    let len = name.iter().position(|&c| c == 0).unwrap_or(name.len());
    let mut path = String::from_utf16_lossy(&name[..len]);
    if path.ends_with('\\') {
        path.pop();
    }
    let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated wide string that outlives the call; access 0 never opens the volume for
    // I/O; no security attributes or template.
    let dev = unsafe {
        CreateFileW(
            PCWSTR(wide.as_ptr()),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_FLAGS_AND_ATTRIBUTES(0),
            None,
        )
    }
    .map(Device)
    .map_err(|source| NvmeError::OpenVolume { path: path.clone(), source })?;
    let mut out = ExtentsBuf([0; EXTENTS_BUF_LEN]);
    let n = ioctl(&dev, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, "IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS", &[], &mut out.0)?;
    parse_disk_extents(&out.0, n)
}

/// Reads the SMART / Health log of `\\.\PhysicalDrive{index}`.
pub fn query_health(index: u32) -> Result<NvmeHealth, NvmeError> {
    let dev = open(index)?;
    let (_, _, bus_type) = descriptor(&dev)?;
    if bus_type != BUS_TYPE_NVME {
        return Err(NvmeError::NotNvme { bus_type });
    }
    let input = build_health_query();
    let mut out = HealthBuf([0; QUERY_LEN]);
    let returned = ioctl(&dev, IOCTL_STORAGE_QUERY_PROPERTY, "IOCTL_STORAGE_QUERY_PROPERTY(NVMe health log)", &input.0, &mut out.0)?;
    health_from_response(&out.0, returned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put16(b: &mut [u8], at: usize, v: u128) {
        b[at..at + 16].copy_from_slice(&v.to_le_bytes());
    }

    fn fixture() -> Vec<u8> {
        let mut l = vec![0u8; 512];
        l[0] = 0b0000_0110;
        l[1..3].copy_from_slice(&318u16.to_le_bytes());
        l[3] = 97;
        l[4] = 10;
        l[5] = 120;
        put16(&mut l, 32, 111);
        put16(&mut l, 48, 1000);
        put16(&mut l, 64, 333);
        put16(&mut l, 80, 444);
        put16(&mut l, 96, 555);
        put16(&mut l, 112, 666);
        put16(&mut l, 128, 777);
        put16(&mut l, 144, 888);
        put16(&mut l, 160, 999);
        put16(&mut l, 176, u128::from(u64::MAX) + 5);
        l[192..196].copy_from_slice(&12u32.to_le_bytes());
        l[196..200].copy_from_slice(&34u32.to_le_bytes());
        l[202..204].copy_from_slice(&330u16.to_le_bytes());
        l
    }

    fn response(version: u32, size: u32, offset: u32, len: u32) -> Vec<u8> {
        let mut r = vec![0u8; QUERY_LEN];
        r[0..4].copy_from_slice(&version.to_le_bytes());
        r[4..8].copy_from_slice(&size.to_le_bytes());
        r[24..28].copy_from_slice(&offset.to_le_bytes());
        r[28..32].copy_from_slice(&len.to_le_bytes());
        r[48..560].copy_from_slice(&fixture());
        r
    }

    #[test]
    fn constants_match_windows_crate() {
        assert_eq!(IOCTL_STORAGE_QUERY_PROPERTY, 0x002D_1400);
        assert_eq!(IOCTL_STORAGE_QUERY_PROPERTY, CRATE_IOCTL_QUERY);
        assert_eq!(PROP_STORAGE_DEVICE, 0);
        assert_eq!(PROP_STORAGE_DEVICE, StorageDeviceProperty.0 as u32);
        assert_eq!(PROP_PROTOCOL_SPECIFIC, 50);
        assert_eq!(PROP_PROTOCOL_SPECIFIC, StorageDeviceProtocolSpecificProperty.0 as u32);
        assert_eq!(QUERY_STANDARD, 0);
        assert_eq!(QUERY_STANDARD, PropertyStandardQuery.0 as u32);
        assert_eq!(PROTOCOL_TYPE_NVME, 3);
        assert_eq!(PROTOCOL_TYPE_NVME, ProtocolTypeNvme.0 as u32);
        assert_eq!(DATA_TYPE_LOG_PAGE, 2);
        assert_eq!(DATA_TYPE_LOG_PAGE, NVMeDataTypeLogPage.0 as u32);
        assert_eq!(IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, 0x0056_0000);
        assert_eq!(IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, CRATE_IOCTL_EXTENTS);
        assert_eq!(BUS_TYPE_NVME, 17);
        assert_eq!(BUS_TYPE_NVME, BusTypeNvme.0 as u32);
        assert_eq!(NVME_LOG_PAGE_HEALTH_INFO, 0x02);
        assert_eq!((SPECIFIC_DATA_LEN, DATA_DESCRIPTOR_LEN, QUERY_LEN), (40, 48, 560));
    }

    #[test]
    fn bus_label_names() {
        assert_eq!(bus_label(17), "NVMe");
        assert_eq!(bus_label(BUS_TYPE_NVME), "NVMe");
        assert_eq!(bus_label(11), "SATA");
        assert_eq!(bus_label(7), "USB");
        assert_eq!(bus_label(999), "other");
    }

    #[test]
    fn bus_label_constants_match_windows_crate() {
        use windows::Win32::Storage::FileSystem::{
            BusType1394, BusTypeAta, BusTypeAtapi, BusTypeFibre, BusTypeFileBackedVirtual, BusTypeMmc, BusTypeRAID,
            BusTypeSCM, BusTypeSas, BusTypeSata, BusTypeScsi, BusTypeSd, BusTypeSpaces, BusTypeUfs, BusTypeUsb,
            BusTypeVirtual, BusTypeiScsi,
        };
        let expect = [
            (BusTypeScsi.0, "SCSI"),
            (BusTypeAtapi.0, "ATAPI"),
            (BusTypeAta.0, "ATA"),
            (BusType1394.0, "1394"),
            (BusTypeFibre.0, "Fibre"),
            (BusTypeUsb.0, "USB"),
            (BusTypeRAID.0, "RAID"),
            (BusTypeiScsi.0, "iSCSI"),
            (BusTypeSas.0, "SAS"),
            (BusTypeSata.0, "SATA"),
            (BusTypeSd.0, "SD"),
            (BusTypeMmc.0, "MMC"),
            (BusTypeVirtual.0, "Virtual"),
            (BusTypeFileBackedVirtual.0, "VHD"),
            (BusTypeSpaces.0, "Storage Spaces"),
            (BusTypeSCM.0, "SCM"),
            (BusTypeUfs.0, "UFS"),
        ];
        for (n, label) in expect {
            assert_eq!(bus_label(n as u32), label, "bus type {n}");
        }
    }

    #[test]
    fn health_query_layout() {
        let q = build_health_query();
        assert_eq!(q.0.len(), 560);
        let f = |at| le_u32(&q.0, at);
        assert_eq!((f(0), f(4), f(8), f(12), f(16), f(20), f(24), f(28)), (50, 0, 3, 2, 2, 0, 40, 512));
        assert!(q.0[32..].iter().all(|&b| b == 0));
    }

    #[test]
    fn parse_all_fields() {
        let h = NvmeHealth::parse(&fixture()).unwrap();
        assert_eq!(h.critical_warning, 6);
        assert!((h.composite_temp_c.unwrap() - 44.85).abs() < 1e-9);
        assert_eq!((h.available_spare_pct, h.available_spare_threshold_pct, h.percentage_used), (97, 10, 120));
        assert_eq!(h.data_units_read, 111);
        assert_eq!(h.data_units_written, 1000);
        assert_eq!(h.bytes_written(), 512_000_000);
        assert_eq!(h.bytes_read(), 111 * 512_000);
        assert_eq!((h.host_read_commands, h.host_write_commands), (333, 444));
        assert_eq!((h.controller_busy_minutes, h.power_cycles, h.power_on_hours), (555, 666, 777));
        assert_eq!((h.unsafe_shutdowns, h.media_errors), (888, 999));
        assert_eq!(h.error_log_entries, u64::MAX);
        assert_eq!((h.warning_temp_minutes, h.critical_temp_minutes), (12, 34));
        for (i, s) in h.sensor_temps_c.iter().enumerate() {
            if i == 1 {
                assert!((s.unwrap() - (330.0 - 273.15)).abs() < 1e-9);
            } else {
                assert_eq!(*s, None);
            }
        }
        assert_eq!(h.warning_flags(), ["temperature threshold", "reliability degraded"]);
        let mut z = fixture();
        z[1] = 0;
        z[2] = 0;
        assert_eq!(NvmeHealth::parse(&z).unwrap().composite_temp_c, None);
    }

    #[test]
    fn parse_short_log() {
        assert!(matches!(NvmeHealth::parse(&[0u8; 511]), Err(NvmeError::BadResponse(_))));
    }

    #[test]
    fn response_cases() {
        let ok = health_from_response(&response(48, 48, 40, 512), 560).unwrap();
        assert_eq!(ok, NvmeHealth::parse(&fixture()).unwrap());
        let bad = |r: Result<NvmeHealth, NvmeError>| assert!(matches!(r, Err(NvmeError::BadResponse(_))));
        bad(health_from_response(&response(47, 48, 40, 512), 560));
        bad(health_from_response(&response(48, 47, 40, 512), 560));
        bad(health_from_response(&response(48, 48, 41, 512), 560));
        bad(health_from_response(&response(48, 48, 40, 512), 559));
        bad(health_from_response(&response(48, 48, u32::MAX, 512), 560));
        bad(health_from_response(&response(48, 48, 39, 512), 560));
        bad(health_from_response(&response(48, 48, 40, 511), 560));
        bad(health_from_response(&[0u8; 8], 8));
    }

    fn descriptor_buf(vendor: &str, product: &str, rev: &str, bus: u32) -> Vec<u8> {
        let mut b = vec![0u8; 128];
        let mut at = 40;
        let mut place = |b: &mut Vec<u8>, s: &str, field: usize| {
            if s.is_empty() {
                return;
            }
            b[field..field + 4].copy_from_slice(&(at as u32).to_le_bytes());
            b[at..at + s.len()].copy_from_slice(s.as_bytes());
            at += s.len() + 1;
        };
        place(&mut b, vendor, 12);
        place(&mut b, product, 16);
        place(&mut b, rev, 20);
        b[28..32].copy_from_slice(&bus.to_le_bytes());
        b
    }

    #[test]
    fn device_descriptor_cases() {
        let b = descriptor_buf("", "Samsung SSD 990 PRO 2TB   ", "4B2QJXD7", 17);
        assert_eq!(parse_device_descriptor(&b).unwrap(), ("Samsung SSD 990 PRO 2TB".into(), "4B2QJXD7".into(), 17));
        let b = descriptor_buf("WDC ", "WDS100T", "1", 17);
        assert_eq!(parse_device_descriptor(&b).unwrap().0, "WDC WDS100T");
        let mut b = descriptor_buf("", "X", "Y", 11);
        b[16..20].copy_from_slice(&9999u32.to_le_bytes());
        let (m, f, bus) = parse_device_descriptor(&b).unwrap();
        assert_eq!((m.as_str(), f.as_str(), bus), ("", "Y", 11));
        assert!(matches!(parse_device_descriptor(&[0u8; 31]), Err(NvmeError::BadResponse(_))));
    }

    fn extents(n: u32, disks: &[u32]) -> Vec<u8> {
        let mut b = vec![0u8; EXTENTS_BUF_LEN];
        b[0..4].copy_from_slice(&n.to_le_bytes());
        for (i, d) in disks.iter().enumerate() {
            let at = EXTENTS_HEADER_LEN + i * EXTENT_LEN;
            b[at..at + 4].copy_from_slice(&d.to_le_bytes());
        }
        b
    }

    #[test]
    fn disk_extents_cases() {
        assert_eq!(parse_disk_extents(&extents(1, &[2]), 32).unwrap(), [2]);
        assert_eq!(parse_disk_extents(&extents(3, &[3, 1, 3]), 80).unwrap(), [1, 3]);
        assert!(parse_disk_extents(&extents(0, &[]), 8).unwrap().is_empty());
        let bad = |r: Result<Vec<u32>, NvmeError>| assert!(matches!(r, Err(NvmeError::BadResponse(_))));
        bad(parse_disk_extents(&extents(2, &[1, 2]), 8 + 24));
        bad(parse_disk_extents(&extents(1, &[2]), 4));
        bad(parse_disk_extents(&extents(u32::MAX, &[]), EXTENTS_BUF_LEN));
        bad(parse_disk_extents(&[0u8; 4], 4));
    }

    #[test]
    fn warning_flags() {
        assert!(critical_warning_flags(0).is_empty());
        assert_eq!(critical_warning_flags(0b0000_0110), ["temperature threshold", "reliability degraded"]);
        assert_eq!(critical_warning_flags(0x80), ["reserved bit 7"]);
    }

    #[test]
    #[ignore = "needs physical drives; run manually"]
    fn live_list_and_query_health() {
        let drives = list_drives();
        for d in &drives {
            println!("PhysicalDrive{} model={:?} fw={:?} bus={}", d.index, d.model, d.firmware, d.bus_type);
            if d.is_nvme() {
                println!("  health: {:#?}", query_health(d.index));
            }
        }
        println!("disks_for_volume(C:\\) = {:?}", disks_for_volume("C:\\"));
        for d in drives.iter().filter(|d| d.is_nvme()) {
            let mut ms = Vec::new();
            for _ in 0..200 {
                let t = std::time::Instant::now();
                let _ = query_health(d.index);
                ms.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let mean = ms.iter().sum::<f64>() / ms.len() as f64;
            let max = ms.iter().cloned().fold(0.0, f64::max);
            println!("query_health PhysicalDrive{} x200: mean {mean:.3} ms max {max:.3} ms", d.index);
        }
        assert!(!drives.is_empty());
    }
}
