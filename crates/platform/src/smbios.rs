//! SMBIOS (RSMB firmware table) parsing.
use crate::sysinfo::{FirmwareInfo, MemoryDevice};

/// Parse a whole RSMB buffer (including the 8-byte RawSMBIOSData header). Never panics.
pub fn parse_smbios(raw: &[u8]) -> FirmwareInfo {
    let mut fw = FirmwareInfo::default();
    let Some(mut data) = raw.get(8..) else {
        return fw;
    };
    // The header carries the table length; trust it only if it is smaller than what we have.
    if let Some(len) = raw.get(4..8).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
        && (len as usize) < data.len()
    {
        data = &data[..len as usize];
    }
    let mut off = 0usize;
    while off + 4 <= data.len() {
        let kind = data[off];
        let flen = usize::from(data[off + 1]);
        if flen < 4 || off + flen > data.len() {
            break;
        }
        let formatted = &data[off..off + flen];
        // String set: strings terminated by NUL, set ends with an extra NUL.
        let mut p = off + flen;
        let mut strings: Vec<&[u8]> = Vec::new();
        loop {
            if p >= data.len() {
                break;
            }
            if data[p] == 0 {
                // empty string set is "\0\0"; an end marker is a NUL at the start of a string
                p += 1;
                break;
            }
            let end = data[p..].iter().position(|&b| b == 0).map_or(data.len(), |i| p + i);
            strings.push(&data[p..end]);
            p = (end + 1).min(data.len());
        }
        if strings.is_empty() {
            // no strings: two NULs
            p = (p + 1).min(data.len());
        }
        let s = |idx_off: usize| -> Option<String> {
            let idx = usize::from(*formatted.get(idx_off)?);
            if idx == 0 {
                return None;
            }
            let t = String::from_utf8_lossy(strings.get(idx - 1)?).trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        };
        match kind {
            0 => {
                fw.bios_vendor = s(0x04);
                fw.bios_version = s(0x05);
                fw.bios_date = s(0x08);
            }
            2 => {
                fw.board_manufacturer = s(0x04);
                fw.board_product = s(0x05);
            }
            17 => {
                if let Some(d) = memory_device(formatted, &s) {
                    fw.memory_devices.push(d);
                }
            }
            127 => break,
            _ => {}
        }
        off = p;
    }
    fw
}

/// Decode one Type 17 record (`formatted` includes the 4-byte header). None for an empty slot or a record too short
/// to carry a size.
fn memory_device(formatted: &[u8], s: &dyn Fn(usize) -> Option<String>) -> Option<MemoryDevice> {
    let u8_at = |o: usize| formatted.get(o).copied();
    let u16_at = |o: usize| formatted.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let u32_at = |o: usize| formatted.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let ext = |o: usize| u32_at(o).map(|v| v & 0x7FFF_FFFF).filter(|v| *v != 0);
    let size = u16_at(0x0C)?;
    let size_mib = match size {
        0 => return None,
        0xFFFF => None,
        0x7FFF => ext(0x1C).map(u64::from),
        v if v & 0x8000 != 0 => Some(u64::from(v & 0x7FFF) / 1024).filter(|m| *m != 0),
        v => Some(u64::from(v)),
    };
    let speed = |o: usize, extended: usize| match u16_at(o) {
        None | Some(0) => None,
        Some(0xFFFF) => ext(extended),
        Some(v) => Some(u32::from(v)),
    };
    let width = |o: usize| u16_at(o).filter(|w| *w != 0xFFFF);
    let placeholder = |v: Option<String>| {
        v.filter(|t| {
            !["unknown", "not specified", "no dimm", "undefined"].iter().any(|p| t.eq_ignore_ascii_case(p))
        })
    };
    let memory_type = u8_at(0x12).and_then(|v| match v {
        0x02 => None,
        0x12 => Some("DDR".to_string()),
        0x13 => Some("DDR2".to_string()),
        0x18 => Some("DDR3".to_string()),
        0x1A => Some("DDR4".to_string()),
        0x1B => Some("LPDDR".to_string()),
        0x1C => Some("LPDDR2".to_string()),
        0x1D => Some("LPDDR3".to_string()),
        0x1E => Some("LPDDR4".to_string()),
        0x22 => Some("DDR5".to_string()),
        0x23 => Some("LPDDR5".to_string()),
        v => Some(format!("type {v:#04x}")),
    });
    let form_factor = u8_at(0x0E).and_then(|v| match v {
        0x02 => None,
        0x09 => Some("DIMM".to_string()),
        0x0D => Some("SODIMM".to_string()),
        0x0F => Some("FB-DIMM".to_string()),
        0x10 => Some("Die".to_string()),
        v => Some(format!("form {v:#04x}")),
    });
    Some(MemoryDevice {
        locator: s(0x10),
        bank_locator: s(0x11),
        size_mib,
        memory_type,
        form_factor,
        speed_mts: speed(0x15, 0x54),
        configured_speed_mts: speed(0x20, 0x58),
        manufacturer: placeholder(s(0x17)),
        part_number: placeholder(s(0x1A)),
        rank: u8_at(0x1B).map(|r| r & 0x0F).filter(|r| *r != 0),
        total_width: width(0x08),
        data_width: width(0x0A),
        configured_voltage_mv: u16_at(0x26).filter(|v| *v != 0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn structure(kind: u8, formatted: &[u8], strings: &[&str]) -> Vec<u8> {
        let mut v = vec![kind, (formatted.len() + 4) as u8, 0, 0];
        v.extend_from_slice(formatted);
        if strings.is_empty() {
            v.extend_from_slice(&[0, 0]);
        } else {
            for s in strings {
                v.extend_from_slice(s.as_bytes());
                v.push(0);
            }
            v.push(0);
        }
        v
    }

    fn buffer() -> Vec<u8> {
        let mut t = Vec::new();
        // type 0: vendor@4 version@5 start seg@6-7 date@8
        t.extend(structure(0, &[1, 2, 0, 0, 3, 0, 0, 0], &["AMI", " 1.2.3 ", "11/25/2026"]));
        // type 2: manufacturer@4 product@5
        t.extend(structure(2, &[1, 2, 0, 0], &["ASUS", "   "]));
        t.extend(structure(127, &[], &[]));
        let mut b = vec![0, 3, 6, 0];
        b.extend((t.len() as u32).to_le_bytes());
        b.extend(t);
        b
    }

    #[test]
    fn parses_bios_and_board() {
        let fw = parse_smbios(&buffer());
        assert_eq!(fw.bios_vendor.as_deref(), Some("AMI"));
        assert_eq!(fw.bios_version.as_deref(), Some("1.2.3"));
        assert_eq!(fw.bios_date.as_deref(), Some("11/25/2026"));
        assert_eq!(fw.board_manufacturer.as_deref(), Some("ASUS"));
        assert_eq!(fw.board_product, None); // all-space string
    }

    /// Type 17 record of `total` bytes (header included) with `fields` written at absolute structure offsets.
    fn type17(total: usize, fields: &[(usize, &[u8])], strings: &[&str]) -> Vec<u8> {
        let mut f = vec![0u8; total - 4];
        for (off, bytes) in fields {
            f[off - 4..off - 4 + bytes.len()].copy_from_slice(bytes);
        }
        structure(17, &f, strings)
    }

    fn wrap(t: Vec<u8>) -> Vec<u8> {
        let mut b = vec![0, 3, 6, 0];
        b.extend((t.len() as u32).to_le_bytes());
        b.extend(t);
        b
    }

    fn ddr5_record() -> Vec<u8> {
        type17(
            0x5C,
            &[
                (0x08, &64u16.to_le_bytes()),
                (0x0A, &64u16.to_le_bytes()),
                (0x0C, &0x7FFFu16.to_le_bytes()),
                (0x0E, &[0x09]),
                (0x10, &[1, 2]),
                (0x12, &[0x22]),
                (0x15, &0xFFFFu16.to_le_bytes()),
                (0x17, &[3]),
                (0x1A, &[4]),
                (0x1B, &[2]),
                (0x1C, &32768u32.to_le_bytes()),
                (0x20, &6000u16.to_le_bytes()),
                (0x26, &1100u16.to_le_bytes()),
                (0x54, &6000u32.to_le_bytes()),
                (0x58, &6000u32.to_le_bytes()),
            ],
            &["DIMM_A2", "BANK 0", "G.Skill", "F5-6000J3038F16G"],
        )
    }

    #[test]
    fn parses_ddr5_type17() {
        let fw = parse_smbios(&wrap(ddr5_record()));
        assert_eq!(
            fw.memory_devices,
            vec![MemoryDevice {
                locator: Some("DIMM_A2".into()),
                bank_locator: Some("BANK 0".into()),
                size_mib: Some(32768),
                memory_type: Some("DDR5".into()),
                form_factor: Some("DIMM".into()),
                speed_mts: Some(6000),
                configured_speed_mts: Some(6000),
                manufacturer: Some("G.Skill".into()),
                part_number: Some("F5-6000J3038F16G".into()),
                rank: Some(2),
                total_width: Some(64),
                data_width: Some(64),
                configured_voltage_mv: Some(1100),
            }]
        );
    }

    #[test]
    fn type17_empty_slot_and_short_records() {
        let mut t = type17(0x28, &[(0x0C, &0u16.to_le_bytes()), (0x10, &[1])], &["DIMM_B1"]);
        t.extend(type17(0x0C, &[], &[])); // does not reach Size
        assert!(parse_smbios(&wrap(t)).memory_devices.is_empty());
        // SMBIOS 2.6-era record ending right after Attributes
        let t = type17(
            0x1C,
            &[(0x0C, &8192u16.to_le_bytes()), (0x12, &[0x1A]), (0x15, &2400u16.to_le_bytes()), (0x1B, &[0x81]), (0x10, &[1])],
            &["A1"],
        );
        let d = &parse_smbios(&wrap(t)).memory_devices[0];
        assert_eq!((d.size_mib, d.memory_type.as_deref(), d.speed_mts, d.rank), (Some(8192), Some("DDR4"), Some(2400), Some(1)));
        assert_eq!((d.configured_speed_mts, d.configured_voltage_mv), (None, None));
    }

    #[test]
    fn type17_kib_size_and_placeholders() {
        let t = type17(
            0x28,
            &[(0x0C, &(0x8000u16 | 512).to_le_bytes()), (0x17, &[1]), (0x1A, &[2])],
            &["Not Specified", "UNKNOWN"],
        );
        let d = &parse_smbios(&wrap(t)).memory_devices[0];
        assert_eq!((d.size_mib, d.manufacturer.clone(), d.part_number.clone()), (None, None, None)); // 512 KiB
        let t = type17(0x28, &[(0x0C, &(0x8000u16 | 4096).to_le_bytes())], &[]);
        assert_eq!(parse_smbios(&wrap(t)).memory_devices[0].size_mib, Some(4));
    }

    #[test]
    fn type17_truncation_never_panics() {
        let full = wrap(ddr5_record());
        for cut in 0..full.len() {
            let _ = parse_smbios(&full[..cut]);
        }
    }

    #[test]
    fn truncated_and_empty() {
        let full = buffer();
        for cut in 0..full.len() {
            let _ = parse_smbios(&full[..cut]); // must not panic
        }
        let fw = parse_smbios(&full[..8 + 12]); // header + type 0 formatted area, no strings
        assert_eq!(fw.bios_vendor, None);
        let fw = parse_smbios(&full[..8 + 12 + "AMI\0 1.2.3 \0".len()]);
        assert_eq!(fw.bios_vendor.as_deref(), Some("AMI"));
        assert_eq!(parse_smbios(&[]), FirmwareInfo::default());
    }
}
