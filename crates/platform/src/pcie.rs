//! Read-only PCIe link state from PnP device properties (DEVPKEY_PciDevice_*). No driver, no elevation, no writes.
use std::ffi::c_void;
use windows::Win32::Devices::DeviceAndDriverInstallation::{
    CM_Get_Device_ID_Size, CM_Get_Device_IDW, CM_Get_DevNode_PropertyW, CM_Get_Parent, CM_LOCATE_DEVNODE_NORMAL,
    CM_Locate_DevNodeW, CONFIGRET, CR_BUFFER_SMALL, CR_NO_SUCH_DEVNODE, CR_SUCCESS, DIGCF_ALLCLASSES, DIGCF_DEVICEINTERFACE,
    DIGCF_PRESENT, HDEVINFO, SP_DEVICE_INTERFACE_DATA, SP_DEVICE_INTERFACE_DETAIL_DATA_W, SP_DEVINFO_DATA,
    SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInfo, SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW,
    SetupDiGetDeviceInterfaceDetailW,
};
use windows::Win32::Devices::Properties::DEVPROPTYPE;
use windows::Win32::Foundation::{CloseHandle, DEVPROPKEY, ERROR_NO_MORE_ITEMS, HANDLE};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows::Win32::System::IO::DeviceIoControl;
use windows::Win32::System::Ioctl::IOCTL_STORAGE_GET_DEVICE_NUMBER;
use windows::core::{GUID, PCWSTR, w};

const PCI_FMTID: GUID = GUID::from_u128(0x3ab22e31_8264_4b4e_9af5_a8d2d8e33e62);
const DEV_FMTID: GUID = GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0);
const KEY_CUR_SPEED: DEVPROPKEY = DEVPROPKEY { fmtid: PCI_FMTID, pid: 9 };
const KEY_CUR_WIDTH: DEVPROPKEY = DEVPROPKEY { fmtid: PCI_FMTID, pid: 10 };
const KEY_MAX_SPEED: DEVPROPKEY = DEVPROPKEY { fmtid: PCI_FMTID, pid: 11 };
const KEY_MAX_WIDTH: DEVPROPKEY = DEVPROPKEY { fmtid: PCI_FMTID, pid: 12 };
const KEY_SPEC_VERSION: DEVPROPKEY = DEVPROPKEY { fmtid: PCI_FMTID, pid: 13 };
const KEY_LOCATION_INFO: DEVPROPKEY = DEVPROPKEY { fmtid: DEV_FMTID, pid: 15 };
const KEY_BUS_NUMBER: DEVPROPKEY = DEVPROPKEY { fmtid: DEV_FMTID, pid: 23 };
const KEY_ADDRESS: DEVPROPKEY = DEVPROPKEY { fmtid: DEV_FMTID, pid: 30 };
const GUID_DEVINTERFACE_DISK: GUID = GUID::from_u128(0x53f56307_b6bf_11d0_94f2_00a0c91efb8b);

const DEVPROP_TYPE_BYTE: u32 = 0x3;
const DEVPROP_TYPE_UINT16: u32 = 0x5;
const DEVPROP_TYPE_UINT32: u32 = 0x7;
const DEVPROP_TYPE_STRING: u32 = 0x12;
const MAX_PROP_BYTES: u32 = 4096;
const MAX_HOPS: usize = 16;
const DEVICE_NUMBER_LEN: usize = 12;

/// Errors from cfgmgr32 / SetupAPI / storage queries.
#[derive(Debug, thiserror::Error)]
pub enum PcieError {
    /// A CM_* call returned a CONFIGRET other than CR_SUCCESS.
    #[error("{op}: CONFIGRET {code:#x}")]
    ConfigRet {
        /// Call name.
        op: &'static str,
        /// Raw CONFIGRET.
        code: u32,
    },
    /// A Win32 call (SetupDi*, CreateFileW, DeviceIoControl) failed.
    #[error("{op}: {source}")]
    Win32 {
        /// Call name.
        op: &'static str,
        /// Underlying error.
        source: windows::core::Error,
    },
}

/// Raw property value as returned (type + bytes), kept so the probe can print unexpected types.
#[derive(Debug, Clone, PartialEq)]
pub struct RawProp {
    /// DEVPROPTYPE.
    pub ty: u32,
    /// Value bytes.
    pub bytes: Vec<u8>,
}

/// Link state of one PCIe function. `None` = property absent (not PCIe, or not populated).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PcieLink {
    /// Current link speed, raw enum (see [`speed_gts`]).
    pub cur_speed: Option<u32>,
    /// Current link width in lanes.
    pub cur_width: Option<u32>,
    /// Maximum link speed, raw enum.
    pub max_speed: Option<u32>,
    /// Maximum link width in lanes.
    pub max_width: Option<u32>,
    /// DEVPKEY_PciDevice_ExpressSpecVersion, raw.
    pub spec_version: Option<u32>,
}

impl PcieLink {
    /// True only when all four values are present and (cur_speed < max_speed || cur_width < max_width).
    pub fn degraded(&self) -> bool {
        match (self.cur_speed, self.cur_width, self.max_speed, self.max_width) {
            (Some(cs), Some(cw), Some(ms), Some(mw)) => cs < ms || cw < mw,
            _ => false,
        }
    }

    fn any(&self) -> bool {
        self.cur_speed.is_some()
            || self.cur_width.is_some()
            || self.max_speed.is_some()
            || self.max_width.is_some()
            || self.spec_version.is_some()
    }
}

/// One present device on the "PCI" enumerator.
#[derive(Debug, Clone, PartialEq)]
pub struct PciDevice {
    /// e.g. `PCI\VEN_10DE&DEV_2C02&...`.
    pub instance_id: String,
    /// DEVPKEY_Device_BusNumber.
    pub bus: Option<u32>,
    /// DEVPKEY_Device_Address >> 16.
    pub device: Option<u32>,
    /// DEVPKEY_Device_Address & 0xFFFF.
    pub function: Option<u32>,
    /// DEVPKEY_Device_LocationInfo.
    pub location: Option<String>,
    /// Link state.
    pub link: PcieLink,
    /// Raw (key name, value) for link keys that were present but did not decode to u32. Empty normally.
    pub undecoded: Vec<(&'static str, RawProp)>,
}

impl PciDevice {
    /// True when any link property was present.
    pub fn has_link(&self) -> bool {
        self.link.any() || !self.undecoded.is_empty()
    }
}

/// Raw enum -> GT/s: 1 -> 2.5, 2 -> 5.0, 3 -> 8.0, 4 -> 16.0, 5 -> 32.0, 6 -> 64.0, else None.
/// (3..=6 unconfirmed by a current header; the probe verifies.)
pub fn speed_gts(raw: u32) -> Option<f64> {
    match raw {
        1 => Some(2.5),
        2 => Some(5.0),
        3 => Some(8.0),
        4 => Some(16.0),
        5 => Some(32.0),
        6 => Some(64.0),
        _ => None,
    }
}

/// PCIe generation of a raw DEVPKEY link-speed enum: 1..=6 -> Some(same number), else None.
pub fn gen_of(raw_speed: u32) -> Option<u32> {
    (1..=6).contains(&raw_speed).then_some(raw_speed)
}

/// "Gen5 x16"; unknown parts print "?": (Some(5), None) -> "Gen5 x?", (None, Some(4)) -> "Gen? x4", (None, None) -> "unknown".
pub fn link_text(generation: Option<u32>, width: Option<u32>) -> String {
    match (generation, width) {
        (None, None) => "unknown".to_string(),
        (g, w) => {
            let g = g.map_or("?".to_string(), |v| v.to_string());
            let w = w.map_or("?".to_string(), |v| v.to_string());
            format!("Gen{g} x{w}")
        }
    }
}

/// DEVPROP_TYPE_UINT32 (0x7) with exactly 4 bytes -> LE u32; UINT16 (0x5)/2 bytes and BYTE (0x3)/1 byte are widened;
/// anything else -> None.
pub fn prop_as_u32(p: &RawProp) -> Option<u32> {
    match (p.ty, p.bytes.as_slice()) {
        (DEVPROP_TYPE_UINT32, &[a, b, c, d]) => Some(u32::from_le_bytes([a, b, c, d])),
        (DEVPROP_TYPE_UINT16, &[a, b]) => Some(u32::from(u16::from_le_bytes([a, b]))),
        (DEVPROP_TYPE_BYTE, &[a]) => Some(u32::from(a)),
        _ => None,
    }
}

/// DEVPROP_TYPE_STRING (0x12) UTF-16LE bytes, trailing NULs trimmed.
pub fn prop_as_string(p: &RawProp) -> Option<String> {
    if p.ty != DEVPROP_TYPE_STRING || !p.bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut wide: Vec<u16> = p.bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
    while wide.last() == Some(&0) {
        wide.pop();
    }
    Some(String::from_utf16_lossy(&wide))
}

/// STORAGE_DEVICE_NUMBER {DeviceType, DeviceNumber, PartitionNumber}: bytes 4..8 when at least 12 bytes.
fn parse_device_number(buf: &[u8]) -> Option<u32> {
    if buf.len() < DEVICE_NUMBER_LEN {
        return None;
    }
    Some(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]))
}

fn cr(op: &'static str, r: CONFIGRET) -> Result<(), PcieError> {
    if r == CR_SUCCESS { Ok(()) } else { Err(PcieError::ConfigRet { op, code: r.0 }) }
}

fn win32(op: &'static str) -> impl FnOnce(windows::core::Error) -> PcieError {
    move |source| PcieError::Win32 { op, source }
}

fn get_prop(devinst: u32, key: &DEVPROPKEY) -> Option<RawProp> {
    let mut ty = DEVPROPTYPE(0);
    let mut size = 0u32;
    // SAFETY: `key`, `ty` and `size` are valid for the call; a null buffer with size 0 only queries the size.
    let r = unsafe { CM_Get_DevNode_PropertyW(devinst, key, &mut ty, None, &mut size, 0) };
    if r != CR_BUFFER_SMALL || size == 0 || size > MAX_PROP_BYTES {
        return None;
    }
    let mut bytes = vec![0u8; size as usize];
    // SAFETY: `bytes` is a live buffer of exactly `size` bytes; `ty` and `size` are valid in/out pointers.
    let r = unsafe { CM_Get_DevNode_PropertyW(devinst, key, &mut ty, Some(bytes.as_mut_ptr()), &mut size, 0) };
    if r != CR_SUCCESS {
        return None;
    }
    bytes.truncate(size as usize);
    Some(RawProp { ty: ty.0, bytes })
}

fn instance_id(devinst: u32) -> Result<String, PcieError> {
    let mut len = 0u32;
    // SAFETY: `len` is a valid out pointer.
    cr("CM_Get_Device_ID_Size", unsafe { CM_Get_Device_ID_Size(&mut len, devinst, 0) })?;
    let mut buf = vec![0u16; len as usize + 1];
    // SAFETY: `buf` is a live writable buffer; the API receives its length through the slice.
    cr("CM_Get_Device_IDW", unsafe { CM_Get_Device_IDW(devinst, &mut buf, 0) })?;
    let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Ok(String::from_utf16_lossy(&buf[..n]))
}

fn locate(instance_id: &str) -> Result<u32, PcieError> {
    let wide: Vec<u16> = instance_id.encode_utf16().chain(std::iter::once(0)).collect();
    let mut devinst = 0u32;
    // SAFETY: `wide` is a NUL-terminated wide string that outlives the call; `devinst` is a valid out pointer.
    let r = unsafe { CM_Locate_DevNodeW(&mut devinst, PCWSTR(wide.as_ptr()), CM_LOCATE_DEVNODE_NORMAL) };
    cr("CM_Locate_DevNodeW", r)?;
    Ok(devinst)
}

type LinkKey = (&'static str, &'static DEVPROPKEY, fn(&mut PcieLink) -> &mut Option<u32>);

fn read_link(devinst: u32) -> (PcieLink, Vec<(&'static str, RawProp)>) {
    let mut link = PcieLink::default();
    let mut undecoded = Vec::new();
    let keys: [LinkKey; 5] = [
        ("CurrentLinkSpeed", &KEY_CUR_SPEED, |l| &mut l.cur_speed),
        ("CurrentLinkWidth", &KEY_CUR_WIDTH, |l| &mut l.cur_width),
        ("MaxLinkSpeed", &KEY_MAX_SPEED, |l| &mut l.max_speed),
        ("MaxLinkWidth", &KEY_MAX_WIDTH, |l| &mut l.max_width),
        ("ExpressSpecVersion", &KEY_SPEC_VERSION, |l| &mut l.spec_version),
    ];
    for (name, key, slot) in keys {
        if let Some(p) = get_prop(devinst, key) {
            match prop_as_u32(&p) {
                Some(v) => *slot(&mut link) = Some(v),
                None => undecoded.push((name, p)),
            }
        }
    }
    (link, undecoded)
}

/// RAII wrapper over an HDEVINFO.
struct DevInfoSet(HDEVINFO);

impl Drop for DevInfoSet {
    fn drop(&mut self) {
        // SAFETY: the set is valid and destroyed exactly once; failure is ignored.
        let _ = unsafe { SetupDiDestroyDeviceInfoList(self.0) };
    }
}

/// RAII wrapper over a file handle.
struct Handle(HANDLE);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle is open and closed exactly once; failure is ignored.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

fn new_devinfo() -> SP_DEVINFO_DATA {
    SP_DEVINFO_DATA { cbSize: size_of::<SP_DEVINFO_DATA>() as u32, ..Default::default() }
}

/// Every present device on the "PCI" enumerator, with its link state.
pub fn enumerate_pci() -> Result<Vec<PciDevice>, PcieError> {
    // SAFETY: no class GUID/parent window; the enumerator is a static NUL-terminated wide string.
    let set = unsafe { SetupDiGetClassDevsW(None, w!("PCI"), None, DIGCF_PRESENT | DIGCF_ALLCLASSES) }
        .map_err(win32("SetupDiGetClassDevsW"))?;
    let set = DevInfoSet(set);
    let mut out = Vec::new();
    for idx in 0u32.. {
        let mut data = new_devinfo();
        // SAFETY: valid set; `data` has cbSize set and is a valid out pointer.
        if let Err(e) = unsafe { SetupDiEnumDeviceInfo(set.0, idx, &mut data) } {
            if e.code() == ERROR_NO_MORE_ITEMS.to_hresult() {
                break;
            }
            return Err(PcieError::Win32 { op: "SetupDiEnumDeviceInfo", source: e });
        }
        let devinst = data.DevInst;
        let Ok(id) = instance_id(devinst) else { continue };
        let addr = get_prop(devinst, &KEY_ADDRESS).as_ref().and_then(prop_as_u32);
        let (link, undecoded) = read_link(devinst);
        out.push(PciDevice {
            instance_id: id,
            bus: get_prop(devinst, &KEY_BUS_NUMBER).as_ref().and_then(prop_as_u32),
            device: addr.map(|a| a >> 16),
            function: addr.map(|a| a & 0xFFFF),
            location: get_prop(devinst, &KEY_LOCATION_INFO).as_ref().and_then(prop_as_string),
            link,
            undecoded,
        });
    }
    Ok(out)
}

/// Link state of the devnode with this instance id.
pub fn link_for_instance(instance_id: &str) -> Result<PcieLink, PcieError> {
    Ok(read_link(locate(instance_id)?).0)
}

/// First present PCI device whose bus/device/function equal the arguments.
pub fn find_by_bdf(bus: u32, device: u32, function: u32) -> Result<Option<PciDevice>, PcieError> {
    Ok(enumerate_pci()?
        .into_iter()
        .find(|d| d.bus == Some(bus) && d.device == Some(device) && d.function == Some(function)))
}

/// Instance ids from `instance_id`'s parent up to (excluding) the root devnode, nearest first.
pub fn ancestors(instance_id: &str) -> Result<Vec<String>, PcieError> {
    let mut cur = locate(instance_id)?;
    let mut out = Vec::new();
    for _ in 0..MAX_HOPS {
        let mut parent = 0u32;
        // SAFETY: `parent` is a valid out pointer.
        let r = unsafe { CM_Get_Parent(&mut parent, cur, 0) };
        if r == CR_NO_SUCH_DEVNODE {
            break;
        }
        cr("CM_Get_Parent", r)?;
        // The root devnode has no parent of its own; stop before reporting it.
        let mut grand = 0u32;
        // SAFETY: `grand` is a valid out pointer.
        if unsafe { CM_Get_Parent(&mut grand, parent, 0) } != CR_SUCCESS {
            break;
        }
        out.push(self::instance_id(parent)?);
        cur = parent;
    }
    Ok(out)
}

fn device_number(path: &[u16]) -> Option<u32> {
    // SAFETY: `path` is a NUL-terminated wide string that outlives the call; access 0 never opens the disk for I/O;
    // no security attributes or template.
    let h = unsafe {
        CreateFileW(
            PCWSTR(path.as_ptr()),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_FLAGS_AND_ATTRIBUTES(0),
            None,
        )
    }
    .ok()?;
    let h = Handle(h);
    let mut out = [0u8; DEVICE_NUMBER_LEN];
    let mut returned = 0u32;
    // SAFETY: valid open handle; no input; `out` is a live buffer of the length passed; `returned` is a valid out
    // pointer; no overlapped I/O.
    unsafe {
        DeviceIoControl(
            h.0,
            IOCTL_STORAGE_GET_DEVICE_NUMBER,
            None,
            0,
            Some(out.as_mut_ptr().cast::<c_void>()),
            out.len() as u32,
            Some(&mut returned),
            None,
        )
    }
    .ok()?;
    parse_device_number(&out[..(returned as usize).min(out.len())])
}

/// Instance id of the disk devnode for `\\.\PhysicalDrive{index}`; Ok(None) when no interface matches.
pub fn disk_instance_id(index: u32) -> Result<Option<String>, PcieError> {
    // SAFETY: the class GUID is a live local; no enumerator or parent window.
    let set = unsafe {
        SetupDiGetClassDevsW(Some(&GUID_DEVINTERFACE_DISK), PCWSTR::null(), None, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE)
    }
    .map_err(win32("SetupDiGetClassDevsW"))?;
    let set = DevInfoSet(set);
    for idx in 0u32.. {
        let mut iface = SP_DEVICE_INTERFACE_DATA { cbSize: size_of::<SP_DEVICE_INTERFACE_DATA>() as u32, ..Default::default() };
        // SAFETY: valid set; the GUID is a live local; `iface` has cbSize set and is a valid out pointer.
        if let Err(e) = unsafe { SetupDiEnumDeviceInterfaces(set.0, None, &GUID_DEVINTERFACE_DISK, idx, &mut iface) } {
            if e.code() == ERROR_NO_MORE_ITEMS.to_hresult() {
                break;
            }
            return Err(PcieError::Win32 { op: "SetupDiEnumDeviceInterfaces", source: e });
        }
        let mut required = 0u32;
        // SAFETY: size query only: null detail buffer with size 0; `required` is a valid out pointer. The call is
        // expected to fail with ERROR_INSUFFICIENT_BUFFER, which is ignored.
        let _ = unsafe { SetupDiGetDeviceInterfaceDetailW(set.0, &iface, None, 0, Some(&mut required), None) };
        if (required as usize) < size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() {
            continue;
        }
        let mut buf = vec![0u64; (required as usize).div_ceil(8)];
        let detail = buf.as_mut_ptr().cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
        // SAFETY: `buf` is 8-byte aligned and at least `required` bytes, large enough for the header DWORD.
        unsafe { (*detail).cbSize = size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32 };
        let mut info = new_devinfo();
        // SAFETY: valid set and interface data; `detail` points at `buf` (>= `required` bytes, cbSize set); `info` has
        // cbSize set; `required` is a valid out pointer.
        let ok = unsafe {
            SetupDiGetDeviceInterfaceDetailW(set.0, &iface, Some(detail), required, Some(&mut required), Some(&mut info))
        };
        if ok.is_err() {
            continue;
        }
        // SAFETY: the API wrote a NUL-terminated wide string at byte offset 4 inside `buf`; the slice stays within
        // the `required` bytes the buffer was sized for and `buf` outlives the borrow.
        let path: Vec<u16> = unsafe {
            let base = buf.as_ptr().cast::<u8>().add(4).cast::<u16>();
            let max = (buf.len() * 8 - 4) / 2;
            let mut n = 0;
            while n < max && *base.add(n) != 0 {
                n += 1;
            }
            let mut v = std::slice::from_raw_parts(base, n).to_vec();
            v.push(0);
            v
        };
        if device_number(&path) == Some(index) {
            return Ok(Some(instance_id(info.DevInst)?));
        }
    }
    Ok(None)
}

/// First ancestor of the disk whose instance id starts with `PCI\` (ASCII case-insensitive) = the storage controller.
pub fn pci_controller_for_disk(index: u32) -> Result<Option<String>, PcieError> {
    let Some(disk) = disk_instance_id(index)? else { return Ok(None) };
    Ok(ancestors(&disk)?.into_iter().find(|a| a.len() >= 4 && a[..4].eq_ignore_ascii_case("PCI\\")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(ty: u32, bytes: &[u8]) -> RawProp {
        RawProp { ty, bytes: bytes.to_vec() }
    }

    fn utf16(s: &str, nuls: usize) -> Vec<u8> {
        s.encode_utf16().chain(std::iter::repeat_n(0, nuls)).flat_map(u16::to_le_bytes).collect()
    }

    #[test]
    fn pcie_speed_table() {
        assert_eq!(speed_gts(0), None);
        assert_eq!(speed_gts(1), Some(2.5));
        assert_eq!(speed_gts(2), Some(5.0));
        assert_eq!(speed_gts(3), Some(8.0));
        assert_eq!(speed_gts(4), Some(16.0));
        assert_eq!(speed_gts(5), Some(32.0));
        assert_eq!(speed_gts(6), Some(64.0));
        assert_eq!(speed_gts(7), None);
    }

    #[test]
    fn pcie_prop_as_u32() {
        assert_eq!(prop_as_u32(&raw(0x7, &[4, 0, 0, 0])), Some(4));
        assert_eq!(prop_as_u32(&raw(0x7, &[4, 0, 0])), None);
        assert_eq!(prop_as_u32(&raw(0x5, &[0x10, 0x01])), Some(0x110));
        assert_eq!(prop_as_u32(&raw(0x3, &[16])), Some(16));
        assert_eq!(prop_as_u32(&raw(0x12, &[4, 0, 0, 0])), None);
    }

    #[test]
    fn pcie_prop_as_string() {
        assert_eq!(prop_as_string(&raw(0x12, &utf16("PCI Slot 1", 1))), Some("PCI Slot 1".into()));
        assert_eq!(prop_as_string(&raw(0x12, &utf16("abc", 0))), Some("abc".into()));
        assert_eq!(prop_as_string(&raw(0x12, &utf16("abc", 3))), Some("abc".into()));
        assert_eq!(prop_as_string(&raw(0x12, &[b'a', 0, b'b'])), None);
        assert_eq!(prop_as_string(&raw(0x7, &utf16("abc", 1))), None);
    }

    #[test]
    fn pcie_degraded() {
        let l = |cs, cw, ms, mw| PcieLink {
            cur_speed: cs,
            cur_width: cw,
            max_speed: ms,
            max_width: mw,
            spec_version: None,
        };
        assert!(!l(Some(4), Some(16), Some(4), Some(16)).degraded());
        assert!(l(Some(1), Some(16), Some(4), Some(16)).degraded());
        assert!(l(Some(4), Some(8), Some(4), Some(16)).degraded());
        assert!(!l(None, Some(8), Some(4), Some(16)).degraded());
        assert!(!l(Some(1), None, Some(4), Some(16)).degraded());
        assert!(!l(Some(1), Some(8), None, Some(16)).degraded());
        assert!(!l(Some(1), Some(8), Some(4), None).degraded());
    }

    #[test]
    fn pcie_parse_device_number() {
        assert_eq!(parse_device_number(&[0; 11]), None);
        let mut b = [0u8; 12];
        b[4..8].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(parse_device_number(&b), Some(7));
    }

    #[test]
    fn pcie_gen_of() {
        assert_eq!(gen_of(0), None);
        assert_eq!(gen_of(1), Some(1));
        assert_eq!(gen_of(5), Some(5));
        assert_eq!(gen_of(6), Some(6));
        assert_eq!(gen_of(7), None);
    }

    #[test]
    fn pcie_link_text() {
        assert_eq!(link_text(Some(5), Some(16)), "Gen5 x16");
        assert_eq!(link_text(Some(5), None), "Gen5 x?");
        assert_eq!(link_text(None, Some(4)), "Gen? x4");
        assert_eq!(link_text(None, None), "unknown");
    }

    #[test]
    #[ignore]
    fn live_find_by_bdf_matches_enumerated() {
        let devs = enumerate_pci().unwrap();
        let Some(d) = devs.iter().find(|d| d.bus.is_some() && d.device.is_some() && d.function.is_some()) else {
            return;
        };
        let found = find_by_bdf(d.bus.unwrap(), d.device.unwrap(), d.function.unwrap()).unwrap().expect("device");
        assert_eq!(found.instance_id, d.instance_id);
    }

    #[test]
    #[ignore]
    fn live_enumerate_pci_finds_devices() {
        let devs = enumerate_pci().unwrap();
        assert!(!devs.is_empty());
        assert!(devs.iter().any(|d| d.link.max_width.is_some()));
    }

    #[test]
    #[ignore]
    fn live_disk0_controller() {
        let id = pci_controller_for_disk(0).unwrap().expect("controller");
        assert!(id.to_ascii_uppercase().starts_with("PCI\\"), "{id}");
    }
}
